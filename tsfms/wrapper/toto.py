from __future__ import annotations

import numpy as np
import torch

from .base import Forecaster
from .util import (
    REQUESTED_QUANTILES,
    as_optional_mask_list,
    as_horizon,
    normalize_quantile_levels,
    pad_contexts,
    quantile_key,
    to_batched_horizon,
    validate_batched_result,
)


def _forward_fill_observed_values(
    context_arr: np.ndarray,
    padding_mask: np.ndarray,
) -> np.ndarray:
    observed_values = np.where(padding_mask, context_arr, np.nan)
    safe_observed_values = np.nan_to_num(
        observed_values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    positions = np.arange(context_arr.shape[-1], dtype=np.int64)
    latest_observed_positions = np.maximum.accumulate(
        np.where(padding_mask, positions, 0),
        axis=2,
    )
    return np.take_along_axis(
        safe_observed_values,
        latest_observed_positions,
        axis=2,
    )


class TotoForecaster(Forecaster):
    def _load_model(
        self,
        model_path,
        *,
        device: str = "cpu",
        num_samples: int | None = 256,
        samples_per_batch: int | None = None,
        quantile_levels: list[float] | tuple[float, ...] | None = None,
    ):
        from toto.inference.forecaster import TotoForecaster as _TotoInferenceForecaster
        from toto.model.toto import Toto

        self._device = torch.device(device)
        self._num_samples = None if num_samples is None else int(num_samples)
        self._quantile_levels = normalize_quantile_levels(
            quantile_levels,
            default=[0.5, *REQUESTED_QUANTILES],
        )
        resolved_samples_per_batch = samples_per_batch
        if resolved_samples_per_batch is None:
            if self._num_samples is None:
                resolved_samples_per_batch = 1
            else:
                resolved_samples_per_batch = min(self._num_samples, 32)
        self._samples_per_batch = max(1, int(resolved_samples_per_batch))

        model = Toto.from_pretrained(str(model_path)).to(self._device)
        model.eval()

        self._forecaster = _TotoInferenceForecaster(model.model)

    @torch.no_grad()
    def _forecast_batched_context(
        self,
        context_arr,
        *,
        horizon_int: int,
        padding_mask_arr: np.ndarray | None = None,
    ):
        from toto.data.util.dataset import MaskedTimeseries

        batch_size, n_dim, context_len = context_arr.shape

        series = torch.as_tensor(context_arr, dtype=torch.float32, device=self._device)
        if padding_mask_arr is None:
            padding_mask = torch.ones_like(series, dtype=torch.bool)
        else:
            padding_mask = torch.as_tensor(
                padding_mask_arr,
                dtype=torch.bool,
                device=self._device,
            )
        id_mask = torch.zeros(
            (batch_size, n_dim, context_len),
            dtype=torch.int,
            device=self._device,
        )
        timestamp_seconds = (
            torch.arange(context_len, dtype=torch.int64, device=self._device)
            .mul(60)
            .view(1, 1, -1)
            .expand(batch_size, n_dim, -1)
        )
        time_interval_seconds = torch.full(
            (batch_size, n_dim),
            60,
            dtype=torch.int64,
            device=self._device,
        )

        inputs = MaskedTimeseries(
            series=series,
            padding_mask=padding_mask,
            id_mask=id_mask,
            timestamp_seconds=timestamp_seconds,
            time_interval_seconds=time_interval_seconds,
        )
        forecast = self._forecaster.forecast(
            inputs,
            prediction_length=horizon_int,
            num_samples=self._num_samples,
            samples_per_batch=self._samples_per_batch,
        )

        result = {
            "predictions_mean": to_batched_horizon(
                forecast.mean,
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name="predictions_mean",
            )
        }
        if forecast.samples is None:
            return result

        result["quantile_0_5"] = to_batched_horizon(
            forecast.median,
            batch_size=batch_size,
            n_dim=n_dim,
            horizon=horizon_int,
            name="quantile_0_5",
        )
        for level in self._quantile_levels:
            if abs(level - 0.5) < 1e-12:
                continue
            result[quantile_key(level)] = to_batched_horizon(
                forecast.quantile(level),
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name=quantile_key(level),
            )

        return result

    @torch.no_grad()
    def forecast(self, context, horizon, observation_mask=None):
        context_arr, valid_mask = pad_contexts(context, padding_mode="zero")
        finite_mask = np.isfinite(context_arr)
        mask_list = as_optional_mask_list(observation_mask, context=context)
        if mask_list is not None:
            observation_mask_arr, _ = pad_contexts(mask_list, padding_mode="zero")
            padding_mask = np.logical_and.reduce(
                (valid_mask, observation_mask_arr.astype(bool), finite_mask)
            )
            # Toto can emit NaNs when an entire channel is masked out. Preserve the
            # most recent valid timestep so every channel keeps at least one anchor.
            empty_channels = ~padding_mask.any(axis=2)
            if np.any(empty_channels):
                padding_mask = padding_mask.copy()
                for batch_index, dim_index in np.argwhere(empty_channels):
                    valid_positions = np.flatnonzero(valid_mask[batch_index, dim_index])
                    if valid_positions.size:
                        padding_mask[batch_index, dim_index, valid_positions[-1]] = True
        else:
            padding_mask = np.logical_and(valid_mask, finite_mask)
        context_arr = _forward_fill_observed_values(context_arr, padding_mask)
        batch_size, n_dim, _ = context_arr.shape
        horizon_int = as_horizon(horizon)
        if batch_size == 1:
            result = self._forecast_batched_context(
                context_arr,
                horizon_int=horizon_int,
                padding_mask_arr=padding_mask,
            )
        else:
            merged: dict[str, list[np.ndarray]] = {}
            for sample_index in range(batch_size):
                sample_result = self._forecast_batched_context(
                    context_arr[sample_index : sample_index + 1],
                    horizon_int=horizon_int,
                    padding_mask_arr=padding_mask[sample_index : sample_index + 1],
                )
                for key, value in sample_result.items():
                    merged.setdefault(key, []).append(value)
            result = {
                key: np.concatenate(values, axis=0)
                for key, values in merged.items()
            }
        return validate_batched_result(
            result,
            batch_size=batch_size,
            n_dim=n_dim,
            horizon=horizon_int,
        )
