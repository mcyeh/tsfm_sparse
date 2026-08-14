from __future__ import annotations

import numpy as np
import torch

from .base import Forecaster
from .util import (
    REQUESTED_QUANTILES,
    as_optional_mask_list,
    as_context_list,
    as_horizon,
    normalize_quantile_levels,
    quantile_key,
    to_batched_horizon,
)


class ChronosForecaster(Forecaster):
    """Wrapper for the amazon/chronos-2 checkpoint."""

    def _load_model(
        self,
        model_path,
        *,
        device: str = "cpu",
        quantile_levels: list[float] | tuple[float, ...] | None = None,
    ):
        print(f"[chronos] importing Chronos2Pipeline for {model_path}", flush=True)
        from chronos import Chronos2Pipeline

        self._quantile_levels = normalize_quantile_levels(
            quantile_levels,
            default=[0.5, *REQUESTED_QUANTILES],
        )
        print(f"[chronos] calling from_pretrained for {model_path}", flush=True)
        self._pipeline = Chronos2Pipeline.from_pretrained(
            str(model_path),
            device_map=device,
        )
        print(f"[chronos] model ready for {model_path}", flush=True)

    @torch.no_grad()
    def forecast(self, context, horizon, observation_mask=None):
        contexts, batch_size, n_dim = as_context_list(context)
        horizon_int = as_horizon(horizon)
        mask_list = as_optional_mask_list(observation_mask, context=context)
        if mask_list is None:
            inputs = [np.asarray(item, dtype=np.float32) for item in contexts]
        else:
            inputs = [
                np.concatenate(
                    [
                        np.asarray(item, dtype=np.float32),
                        np.asarray(mask_item, dtype=np.float32),
                    ],
                    axis=0,
                )
                for item, mask_item in zip(contexts, mask_list)
            ]

        quantiles, mean = self._pipeline.predict_quantiles(
            inputs,
            prediction_length=horizon_int,
            quantile_levels=self._quantile_levels,
            batch_size=batch_size,
        )

        result = {
            "predictions_mean": to_batched_horizon(
                np.stack([item.detach().cpu().numpy() for item in mean], axis=0)[:, :n_dim, :],
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name="predictions_mean",
            )
        }

        quantile_arr = np.stack(
            [item.detach().cpu().numpy() for item in quantiles],
            axis=0,
        )
        for idx, level in enumerate(self._quantile_levels):
            key = "quantile_0_5" if abs(level - 0.5) < 1e-12 else quantile_key(level)
            result[key] = to_batched_horizon(
                quantile_arr[:, :n_dim, :, idx],
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name=key,
            )

        return result
