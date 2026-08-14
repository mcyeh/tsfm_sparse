from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .base import Forecaster
from .util import (
    as_horizon,
    as_independent_series_inputs,
    normalize_quantile_levels,
    quantile_key,
    reshape_independent_horizon,
)


class TimesFMForecaster(Forecaster):
    def _load_model(
        self,
        model_path,
        *,
        max_context: int = 1024,
        max_horizon: int = 512,
        per_core_batch_size: int | None = None,
        quantile_levels: list[float] | tuple[float, ...] | None = None,
    ):
        import timesfm

        resolved_model_path = Path(model_path).expanduser()
        self._timesfm = timesfm
        self._max_total_context = int(max_context)
        self._max_horizon = int(max_horizon)
        self._requested_per_core_batch_size = per_core_batch_size
        self._compiled_per_core_batch_size: int | None = None
        self._compiled_max_context: int | None = None
        self._quantile_levels = normalize_quantile_levels(quantile_levels, default=[0.5])
        if per_core_batch_size is not None and int(per_core_batch_size) <= 0:
            raise ValueError(
                f"per_core_batch_size must be positive, got {per_core_batch_size}"
            )
        if resolved_model_path.exists():
            self._model = timesfm.TimesFM_2p5_200M_torch._from_pretrained(
                model_id=str(resolved_model_path),
                revision=None,
                cache_dir=None,
                force_download=False,
                local_files_only=True,
                token=None,
                config=None,
            )
        else:
            self._model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(str(model_path))
        if per_core_batch_size is not None:
            self._compile_model(int(per_core_batch_size))

    def _compile_model(self, per_core_batch_size: int) -> None:
        compiled_max_context = self._max_total_context - self._max_horizon
        if compiled_max_context <= 0:
            raise ValueError(
                "TimesFM max_context must exceed max_horizon, "
                f"got total_context={self._max_total_context} max_horizon={self._max_horizon}"
            )
        self._model.compile(
            self._timesfm.ForecastConfig(
                max_context=compiled_max_context,
                max_horizon=self._max_horizon,
                per_core_batch_size=per_core_batch_size,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=False,
                fix_quantile_crossing=True,
            )
        )
        self._compiled_per_core_batch_size = per_core_batch_size
        self._compiled_max_context = compiled_max_context

    def _ensure_compiled(self, *, batch_size: int, n_dim: int) -> None:
        if self._requested_per_core_batch_size is None:
            per_core_batch_size = min(batch_size * n_dim, 4)
        else:
            per_core_batch_size = int(self._requested_per_core_batch_size)
        if self._compiled_per_core_batch_size != per_core_batch_size:
            self._compile_model(per_core_batch_size)

    def _forecast_chunk(
        self,
        inputs: list[np.ndarray],
        *,
        horizon_int: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        point_forecast, quantile_forecast = self._model.forecast(
            horizon=horizon_int,
            inputs=inputs,
        )
        return np.asarray(point_forecast, dtype=float), np.asarray(quantile_forecast, dtype=float)

    @torch.no_grad()
    def forecast(self, context, horizon):
        inputs, batch_size, n_dim = as_independent_series_inputs(context)
        horizon_int = as_horizon(horizon)
        self._ensure_compiled(batch_size=batch_size, n_dim=n_dim)
        if self._compiled_max_context is None:
            raise RuntimeError("TimesFM model must be compiled before forecasting.")
        inputs = [
            series[-self._compiled_max_context :]
            if series.shape[0] > self._compiled_max_context
            else series
            for series in inputs
        ]
        if self._compiled_per_core_batch_size is None:
            raise RuntimeError("TimesFM model must be compiled before forecasting.")

        point_chunks: list[np.ndarray] = []
        quantile_chunks: list[np.ndarray] = []
        chunk_size = max(1, int(self._compiled_per_core_batch_size))
        for start in range(0, len(inputs), chunk_size):
            chunk_point, chunk_quantile = self._forecast_chunk(
                inputs[start : start + chunk_size],
                horizon_int=horizon_int,
            )
            point_chunks.append(chunk_point)
            quantile_chunks.append(chunk_quantile)
        point_forecast = np.concatenate(point_chunks, axis=0)
        quantile_forecast = np.concatenate(quantile_chunks, axis=0)

        result = {
            "predictions_mean": reshape_independent_horizon(
                point_forecast,
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name="predictions_mean",
            )
        }

        quant_arr = np.asarray(quantile_forecast, dtype=float)
        if quant_arr.ndim != 3 or quant_arr.shape[:2] != (batch_size * n_dim, horizon_int):
            raise ValueError(f"Unexpected TimesFM quantile shape: {quant_arr.shape}")

        if quant_arr.shape[2] >= 10:
            result["quantile_0_5"] = reshape_independent_horizon(
                quant_arr[:, :, 5],
                batch_size=batch_size,
                n_dim=n_dim,
                horizon=horizon_int,
                name="quantile_0_5",
            )

            for idx, level in enumerate(np.arange(0.1, 1.0, 0.1), start=1):
                if level not in self._quantile_levels or abs(level - 0.5) < 1e-12:
                    continue
                result[quantile_key(float(level))] = reshape_independent_horizon(
                    quant_arr[:, :, idx],
                    batch_size=batch_size,
                    n_dim=n_dim,
                    horizon=horizon_int,
                    name=quantile_key(float(level)),
                )

        return result
