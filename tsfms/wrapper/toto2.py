from __future__ import annotations

import sys
import types

import numpy as np
import torch

from .base import Forecaster
from .util import (
    as_horizon,
    as_optional_mask_list,
    normalize_quantile_levels,
    pad_contexts,
    quantile_result_from_levels,
    validate_batched_result,
)


TOTO2_QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _install_gluonts_torch_stub() -> None:
    if "gluonts.torch" in sys.modules:
        return

    module = types.ModuleType("gluonts.torch")

    class _UnusedPyTorchPredictor:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                "Toto2Forecaster uses Toto2Model directly and does not support "
                "Toto2GluonTSModel.create_predictor()."
            )

    module.PyTorchPredictor = _UnusedPyTorchPredictor
    sys.modules["gluonts.torch"] = module


def _forward_fill_observed_values(
    context_arr: np.ndarray,
    target_mask: np.ndarray,
) -> np.ndarray:
    """Fill missing history with the last observed value per variate.

    Toto 2.0 forces the final context patch to observed internally during
    forecast preparation. Forward-fill avoids turning sparse missing positions
    in that patch into artificial zeros.
    """
    observed_values = np.where(target_mask, context_arr, np.nan)
    safe_observed_values = np.nan_to_num(
        observed_values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    positions = np.arange(context_arr.shape[-1], dtype=np.int64)
    latest_observed_positions = np.maximum.accumulate(
        np.where(target_mask, positions, 0),
        axis=2,
    )
    return np.take_along_axis(
        safe_observed_values,
        latest_observed_positions,
        axis=2,
    )


def _resolve_torch_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None or dtype == "auto":
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    normalized = str(dtype).lower()
    if normalized == "float32":
        return torch.float32
    if normalized == "float16":
        return torch.float16
    if normalized == "bfloat16":
        return torch.bfloat16
    raise ValueError(
        f"Unsupported Toto 2 torch dtype {dtype!r}; expected auto, float32, "
        "float16, or bfloat16."
    )


class Toto2Forecaster(Forecaster):
    def _load_model(
        self,
        model_path,
        *,
        device: str = "cpu",
        decode_block_size: int = 768,
        torch_dtype: str | torch.dtype | None = None,
        quantile_levels: list[float] | tuple[float, ...] | None = None,
    ):
        _install_gluonts_torch_stub()
        from toto2 import Toto2Model

        self._device = torch.device(device)
        self._torch_dtype = _resolve_torch_dtype(torch_dtype)
        self._decode_block_size = int(decode_block_size)
        if self._decode_block_size <= 0:
            raise ValueError(
                f"decode_block_size must be positive, got {self._decode_block_size}"
            )
        requested_levels = normalize_quantile_levels(
            quantile_levels,
            default=TOTO2_QUANTILE_LEVELS,
        )
        available = set(TOTO2_QUANTILE_LEVELS)
        self._quantile_levels = [
            level for level in requested_levels if level in available
        ]
        if 0.5 not in self._quantile_levels:
            self._quantile_levels.append(0.5)
            self._quantile_levels = sorted(self._quantile_levels)

        self._model = Toto2Model.from_pretrained(str(model_path))
        if self._torch_dtype is None:
            self._model = self._model.to(self._device)
        else:
            self._model = self._model.to(device=self._device, dtype=self._torch_dtype)
        self._model.eval()
        self._patch_size = int(getattr(self._model.config, "patch_size", 1))
        if self._patch_size <= 0:
            raise ValueError(f"Toto 2 patch_size must be positive, got {self._patch_size}")

    def _pad_to_patch_multiple(
        self,
        context_arr: np.ndarray,
        target_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        remainder = context_arr.shape[-1] % self._patch_size
        if remainder == 0:
            return context_arr, target_mask
        pad_len = self._patch_size - remainder
        return (
            np.pad(context_arr, ((0, 0), (0, 0), (pad_len, 0)), mode="constant"),
            np.pad(
                target_mask,
                ((0, 0), (0, 0), (pad_len, 0)),
                mode="constant",
                constant_values=False,
            ),
        )

    @torch.no_grad()
    def _forecast_batched_context(
        self,
        context_arr: np.ndarray,
        *,
        horizon_int: int,
        target_mask_arr: np.ndarray,
    ) -> dict[str, np.ndarray]:
        batch_size, n_dim, _context_len = context_arr.shape
        target_dtype = self._torch_dtype or torch.float32
        target = torch.as_tensor(context_arr, dtype=target_dtype, device=self._device)
        target_mask = torch.as_tensor(
            target_mask_arr,
            dtype=torch.bool,
            device=self._device,
        )
        series_ids = torch.zeros(
            (batch_size, n_dim),
            dtype=torch.long,
            device=self._device,
        )
        # The official Toto 2.0 minimal example uses a zero series id for each
        # variate; expose an override later if model docs define semantic IDs.
        quantiles = self._model.forecast(
            {
                "target": target,
                "target_mask": target_mask,
                "series_ids": series_ids,
            },
            horizon=horizon_int,
            decode_block_size=self._decode_block_size,
            has_missing_values=not bool(target_mask.all().item()),
        )
        quantile_arr = np.asarray(quantiles.detach().float().cpu().numpy(), dtype=float)
        expected = (len(TOTO2_QUANTILE_LEVELS), batch_size, n_dim, horizon_int)
        if quantile_arr.shape != expected:
            raise ValueError(
                f"Toto 2 quantiles shape mismatch: expected {expected}, "
                f"got {quantile_arr.shape}"
            )
        level_values = {
            level: quantile_arr[index]
            for index, level in enumerate(TOTO2_QUANTILE_LEVELS)
            if level in self._quantile_levels
        }
        return quantile_result_from_levels(
            level_values,
            batch_size=batch_size,
            n_dim=n_dim,
            horizon=horizon_int,
        )

    @torch.no_grad()
    def forecast(self, context, horizon, observation_mask=None):
        context_arr, valid_mask = pad_contexts(context, padding_mode="zero")
        finite_mask = np.isfinite(context_arr)
        mask_list = as_optional_mask_list(observation_mask, context=context)
        if mask_list is not None:
            observation_mask_arr, _ = pad_contexts(mask_list, padding_mode="zero")
            target_mask = np.logical_and.reduce(
                (valid_mask, observation_mask_arr.astype(bool), finite_mask)
            )
        else:
            target_mask = np.logical_and(valid_mask, finite_mask)

        empty_channels = ~target_mask.any(axis=2)
        if np.any(empty_channels):
            target_mask = target_mask.copy()
            for batch_index, dim_index in np.argwhere(empty_channels):
                valid_positions = np.flatnonzero(valid_mask[batch_index, dim_index])
                if valid_positions.size:
                    target_mask[batch_index, dim_index, valid_positions[-1]] = True

        context_arr = _forward_fill_observed_values(context_arr, target_mask)
        context_arr, target_mask = self._pad_to_patch_multiple(context_arr, target_mask)
        batch_size, n_dim, _ = context_arr.shape
        horizon_int = as_horizon(horizon)
        result = self._forecast_batched_context(
            context_arr,
            horizon_int=horizon_int,
            target_mask_arr=target_mask,
        )
        return validate_batched_result(
            result,
            batch_size=batch_size,
            n_dim=n_dim,
            horizon=horizon_int,
        )
