from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .base import Forecaster
from .util import (
    REQUESTED_QUANTILES,
    as_horizon,
    as_independent_series_inputs,
    default_models_dir,
    normalize_quantile_levels,
    quantile_key,
    reshape_independent_horizon,
)

_NUM_LAYERS = 25
_DEFAULT_CTSM_MODEL_ID = "cisco-ai/cisco-time-series-model-1.0"

def _resolve_checkpoint(model_path) -> dict[str, str]:
    path = Path(model_path).expanduser()
    if path.exists():
        if path.is_file():
            if path.suffix != ".pt":
                raise ValueError(f"Expected a .pt checkpoint file, got: {path}")
            return {"path": str(path.resolve())}

        if not path.is_dir():
            raise ValueError(
                f"CTSM model path must be a .pt file or a directory, got: {path}"
            )

        candidates = sorted(path.glob("*.pt"))
        if len(candidates) == 1:
            return {"path": str(candidates[0].resolve())}
        if len(candidates) > 1:
            raise ValueError(
                f"Expected exactly one .pt checkpoint in {path}, found {len(candidates)}"
            )

        config_path = path / "config.json"
        weights_path = path / "model.safetensors"
        if config_path.exists() and weights_path.exists():
            if "__" not in path.name:
                raise ValueError(
                    "CTSM Hugging Face snapshot directories must use the download_models.py "
                    f"folder naming convention (expected '__' in {path.name!r})"
                )
            return {
                "huggingface_repo_id": path.name.replace("__", "/"),
                "local_dir": str(path.resolve()),
            }

        raise ValueError(
            f"No .pt checkpoint or Hugging Face snapshot files found in CTSM model directory: {path}"
        )

    repo_id = str(model_path).strip()
    if not repo_id or "/" not in repo_id:
        raise ValueError(
            "CTSM model path must be a local checkpoint path, a downloaded Hugging Face "
            "snapshot directory, or a Hugging Face repo id like "
            f"{_DEFAULT_CTSM_MODEL_ID!r}; got {model_path!r}"
        )
    return {
        "huggingface_repo_id": repo_id,
        "local_dir": str(default_models_dir() / repo_id.replace("/", "__")),
    }


class CTSMForecaster(Forecaster):
    def _load_model(
        self,
        model_path,
        *,
        device: str = "cpu",
        quantile_levels: list[float] | tuple[float, ...] | None = None,
    ):
        from .multi_resolution.modeling import (
            MultiResolutionTsfm,
            TimesFmCheckpoint,
            TimesFmHparams,
        )

        checkpoint = _resolve_checkpoint(model_path)
        use_gpu = str(device).startswith("cuda") and torch.cuda.is_available()
        backend = "gpu" if use_gpu else "cpu"

        self._quantiles = normalize_quantile_levels(
            quantile_levels,
            default=[0.5, *REQUESTED_QUANTILES],
        )
        # CTSM checkpoint heads are shaped against the full training quantile set.
        # Keep the model config checkpoint-compatible, then filter outputs down to
        # the requested subset at inference time.
        self._model_quantiles = normalize_quantile_levels(
            [0.5, *REQUESTED_QUANTILES],
            default=[0.5, *REQUESTED_QUANTILES],
        )
        self._ctsm = MultiResolutionTsfm(
            hparams=TimesFmHparams(
                num_layers=_NUM_LAYERS,
                backend=backend,
                quantiles=self._model_quantiles,
                use_positional_embedding=False,
            ),
            checkpoint=TimesFmCheckpoint(**checkpoint),
            use_resolution_embeddings=True,
            use_special_token=True,
            enable_movable_special_token=True,
            use_rotary_positional_embeddings=True,
            use_bidirectional_coarse_attn=True,
            use_separate_special_token_resolution_embeddings=True,
        )

    @torch.no_grad()
    def forecast(self, context, horizon):
        inputs, batch_size, n_dim = as_independent_series_inputs(context)
        horizon_int = as_horizon(horizon)
        outputs = self._ctsm.forecast(
            inputs,
            horizon_len=horizon_int,
            batch_size=batch_size * n_dim,
        )
        if len(outputs) != batch_size * n_dim:
            raise ValueError(
                f"CTSM returned {len(outputs)} forecasts for batch size {batch_size * n_dim}"
            )

        result = {
            "predictions_mean": reshape_independent_horizon(
                np.stack([np.asarray(item["mean"], dtype=float) for item in outputs], axis=0),
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name="predictions_mean",
            )
        }

        for level in self._quantiles:
            quantile_name = str(level)
            if quantile_name not in outputs[0]["quantiles"]:
                continue
            key = "quantile_0_5" if abs(level - 0.5) < 1e-12 else quantile_key(level)
            result[key] = reshape_independent_horizon(
                np.stack(
                    [
                        np.asarray(item["quantiles"][quantile_name], dtype=float)
                        for item in outputs
                    ],
                    axis=0,
                ),
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name=key,
            )

        return result
