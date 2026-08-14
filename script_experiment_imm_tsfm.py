from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from engine.data_io import (
    TimeIMMIrregularNextEventDataset,
    TimeIMMRegularNextEventDataset,
    collate_time_imm_next_event_batch,
    normalize_delta_t_encoding,
)
from tsfms.model_registry import (
    TIME_IMM_DELTA_T_ENCODINGS,
    TIME_IMM_MODES,
    TIME_IMM_REGULAR_MAX_PREDICTION_STEPS,
    TIME_IMM_REGULAR_OUTPUT_BUDGETS,
    TIMESFM_PER_CORE_BATCH_SIZE,
    TOTO_NUM_SAMPLES,
    TOTO2_DECODE_BLOCK_SIZE,
    TOTO2_TORCH_DTYPE,
    TSFM_MODEL_NAMES,
    TSFM_QUANTILE_LEVELS,
    TSFM_REGISTRY,
)
from tsfms.wrapper import (
    CTSMForecaster,
    ChronosForecaster,
    TimesFMForecaster,
    TotoForecaster,
    Toto2Forecaster,
)

ROOT = Path(__file__).resolve().parent
REGULAR_MODE_FILL_STRATEGY = {
    "regular": "hold",
    "regular_zero": "zero",
    "regular_linear": "linear",
    "regular_mask": "hold",
}
OBSERVATION_MASK_REGULAR_MODES = {"regular_mask"}


@dataclass(frozen=True)
class MetricAccumulator:
    sum_absolute_error: float = 0.0
    sum_squared_error: float = 0.0
    count: int = 0

    def update(self, diff: np.ndarray) -> "MetricAccumulator":
        arr = np.asarray(diff, dtype=float)
        return MetricAccumulator(
            sum_absolute_error=self.sum_absolute_error + float(np.abs(arr).sum()),
            sum_squared_error=self.sum_squared_error + float(np.square(arr).sum()),
            count=self.count + int(arr.size),
        )

    def to_metrics(self, prefix: str) -> dict[str, float]:
        if self.count == 0:
            return {
                f"{prefix}_mae": 0.0,
                f"{prefix}_mse": 0.0,
                f"{prefix}_rmse": 0.0,
                f"{prefix}_count": 0,
            }
        mse = self.sum_squared_error / self.count
        return {
            f"{prefix}_mae": self.sum_absolute_error / self.count,
            f"{prefix}_mse": mse,
            f"{prefix}_rmse": float(np.sqrt(mse)),
            f"{prefix}_count": self.count,
        }


@dataclass(frozen=True)
class TSFMModelSpec:
    name: str
    forecaster_cls: type
    model_path: Path
    context_limit: int
    prediction_key: str
    supported_time_imm_modes: tuple[str, ...]
    uses_device: bool
    reserve_horizon_from_context_limit: bool = False


def _is_regular_mode(mode: str) -> bool:
    return mode in REGULAR_MODE_FILL_STRATEGY


def _regular_fill_strategy_for_mode(mode: str) -> str:
    if mode not in REGULAR_MODE_FILL_STRATEGY:
        valid = ", ".join(TIME_IMM_MODES)
        raise ValueError(f"Unknown mode {mode!r}. Expected one of: {valid}")
    return REGULAR_MODE_FILL_STRATEGY[mode]


def _mode_uses_observation_mask(mode: str) -> bool:
    return mode in OBSERVATION_MASK_REGULAR_MODES


FORECASTER_CLASSES = {
    "chronos_2": ChronosForecaster,
    "ctsm": CTSMForecaster,
    "timesfm_2_5": TimesFMForecaster,
    "toto": TotoForecaster,
    "toto2": Toto2Forecaster,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot TSFM experiments on Time-IMM.")
    parser.add_argument("--data-root", required=True, help="Path to Time-IMM data root.")
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "results" / "imm_tsfm"),
        help="Directory to store TSFM experiment outputs.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset name to include. Repeat to include multiple datasets.",
    )
    parser.add_argument(
        "--series",
        action="append",
        dest="series_names",
        help="Series name to include. Repeat to include multiple series.",
    )
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        choices=TSFM_MODEL_NAMES,
        help="TSFM backend to include. Repeat to include multiple backends.",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["validation", "test"],
        help="Dataset split to evaluate. Defaults to test.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Requested TSFM sample-batch budget before scaling down by input channel count.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device string for TSFMs that support it.",
    )
    parser.add_argument(
        "--models-dir",
        default=str(ROOT / "tsfms" / "models"),
        help="Root directory containing local TSFM checkpoints.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on the first experiment failure.",
    )
    return parser.parse_args()


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _save_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _merge_summary_rows(
    summary_path: Path,
    new_rows: pd.DataFrame,
    *,
    key_columns: list[str],
) -> pd.DataFrame:
    for column in key_columns:
        if column not in new_rows.columns:
            new_rows[column] = pd.NA
    if summary_path.exists():
        existing_rows = pd.read_csv(summary_path)
        for column in key_columns:
            if column not in existing_rows.columns:
                existing_rows[column] = pd.NA
        merged = pd.concat([existing_rows, new_rows], ignore_index=True, sort=False)
        merged = merged.drop_duplicates(subset=key_columns, keep="last")
        return merged.sort_values(key_columns).reset_index(drop=True)
    return new_rows.sort_values(key_columns).reset_index(drop=True)


def _build_metric_archive_from_prediction_archive(
    prediction_archive: dict[str, np.ndarray],
    *,
    include_time: bool,
) -> dict[str, np.ndarray]:
    value_error = (
        prediction_archive["prediction_value_final"] - prediction_archive["target_value_final"]
    ).astype(np.float32, copy=False)
    metric_archive = {
        "next_event_value_mae": np.abs(value_error).astype(np.float32, copy=False),
        "next_event_value_mse": np.square(value_error).astype(np.float32, copy=False),
        "next_event_value_rmse": np.sqrt(np.square(value_error)).astype(np.float32, copy=False),
    }
    if include_time:
        time_error = (
            prediction_archive["prediction_delta_seconds"] - prediction_archive["target_delta_seconds"]
        ).astype(np.float32, copy=False)
        metric_archive["next_event_time_mae"] = np.abs(time_error).astype(np.float32, copy=False)
        metric_archive["next_event_time_mse"] = np.square(time_error).astype(np.float32, copy=False)
        metric_archive["next_event_time_rmse"] = np.sqrt(np.square(time_error)).astype(np.float32, copy=False)
    return metric_archive


def _effective_sample_batch_size(requested_batch_size: int, x_channel_count: int) -> int:
    if requested_batch_size < 1:
        raise ValueError(f"requested_batch_size must be positive, got {requested_batch_size}")
    if x_channel_count < 1:
        raise ValueError(f"x_channel_count must be positive, got {x_channel_count}")
    return max(1, requested_batch_size // x_channel_count)


def _effective_input_channel_count(sample: dict[str, Any]) -> int:
    count = len(sample["x_feature_names"])
    count += len(sample.get("x_observation_mask_feature_names", ()))
    return count


def _summarize_metric_archive(
    metric_archive: dict[str, np.ndarray],
    *,
    base_fields: dict[str, Any],
) -> dict[str, Any]:
    summary = dict(base_fields)
    summary["next_event_value_mae"] = float(np.nanmean(metric_archive["next_event_value_mae"]))
    summary["next_event_value_mse"] = float(np.nanmean(metric_archive["next_event_value_mse"]))
    summary["next_event_value_rmse"] = float(np.sqrt(summary["next_event_value_mse"]))

    if "next_event_time_mae" in metric_archive:
        summary["next_event_time_mae"] = float(np.nanmean(metric_archive["next_event_time_mae"]))
        summary["next_event_time_mse"] = float(np.nanmean(metric_archive["next_event_time_mse"]))
        summary["next_event_time_rmse"] = float(np.sqrt(summary["next_event_time_mse"]))
    return summary


def _list_series_pairs(
    data_root: Path,
    *,
    datasets: list[str] | None,
    series_names: list[str] | None,
) -> list[tuple[str, str]]:
    dataset_filter = set(datasets or [])
    series_filter = set(series_names or [])

    pairs: list[tuple[str, str]] = []
    for dataset_dir in sorted(data_root.iterdir()):
        processed_dir = dataset_dir / "processed"
        if not processed_dir.is_dir():
            continue
        if dataset_filter and dataset_dir.name not in dataset_filter:
            continue

        for series_dir in sorted(processed_dir.iterdir()):
            if not series_dir.is_dir():
                continue
            if not (series_dir / "time_series.csv").is_file():
                continue
            if series_filter and series_dir.name not in series_filter:
                continue
            pairs.append((dataset_dir.name, series_dir.name))
    return pairs


def _resolve_model_specs(args: argparse.Namespace) -> dict[str, TSFMModelSpec]:
    models_dir = Path(args.models_dir).expanduser().resolve()
    selected = args.models or list(TSFM_MODEL_NAMES)
    specs: dict[str, TSFMModelSpec] = {}
    for name in selected:
        definition = TSFM_REGISTRY[name]
        specs[name] = TSFMModelSpec(
            name=definition.name,
            forecaster_cls=FORECASTER_CLASSES[name],
            model_path=models_dir / definition.snapshot_directory_name,
            context_limit=definition.context_limit,
            prediction_key=definition.prediction_key,
            supported_time_imm_modes=definition.supported_time_imm_modes,
            uses_device=definition.uses_device,
        )
    return specs


def _build_forecaster(spec: TSFMModelSpec, args: argparse.Namespace):
    kwargs: dict[str, Any] = {
        "quantile_levels": TSFM_QUANTILE_LEVELS,
    }
    if spec.uses_device:
        kwargs["device"] = args.device
    if spec.name == "timesfm_2_5":
        kwargs["max_context"] = spec.context_limit + TIME_IMM_REGULAR_MAX_PREDICTION_STEPS
        kwargs["max_horizon"] = TIME_IMM_REGULAR_MAX_PREDICTION_STEPS
        kwargs["per_core_batch_size"] = TIMESFM_PER_CORE_BATCH_SIZE
    if spec.name == "toto":
        kwargs["num_samples"] = TOTO_NUM_SAMPLES
    if spec.name == "toto2":
        kwargs["decode_block_size"] = TOTO2_DECODE_BLOCK_SIZE
        kwargs["torch_dtype"] = TOTO2_TORCH_DTYPE
    return spec.forecaster_cls(spec.model_path, **kwargs)


def _make_dataset(
    *,
    mode: str,
    dataset_name: str,
    series_name: str,
    split: str,
    data_root: Path,
    irregular_delta_t_encoding: str,
    max_prediction_steps: int | None,
):
    if _is_regular_mode(mode):
        if max_prediction_steps not in TIME_IMM_REGULAR_OUTPUT_BUDGETS:
            raise ValueError(
                f"Regular-grid output budget must be one of {TIME_IMM_REGULAR_OUTPUT_BUDGETS}."
            )
        return TimeIMMRegularNextEventDataset(
            dataset_name=dataset_name,
            series_name=series_name,
            split=split,
            data_root=data_root,
            max_prediction_steps=max_prediction_steps,
            regular_fill_strategy=_regular_fill_strategy_for_mode(mode),
            include_observation_mask=_mode_uses_observation_mask(mode),
            resolution_split="validation",
        )
    if mode == "irregular":
        return TimeIMMIrregularNextEventDataset(
            dataset_name=dataset_name,
            series_name=series_name,
            split=split,
            data_root=data_root,
            delta_t_encoding=irregular_delta_t_encoding,
        )
    valid = ", ".join(TIME_IMM_MODES)
    raise ValueError(f"Unknown mode {mode!r}. Expected one of: {valid}")


def _subset_batch(batch: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, list):
            result[key] = [value[idx] for idx in indices]
        elif isinstance(value, torch.Tensor):
            if value.ndim >= 1 and value.shape[0] == len(batch["target_index"]):
                result[key] = value[indices]
            else:
                result[key] = value
        else:
            result[key] = value
    return result


def _context_with_limit(
    history: torch.Tensor,
    context_limit: int,
    *,
    reserve_horizon: int = 0,
) -> np.ndarray:
    array = history.detach().cpu().numpy().T.astype(np.float32, copy=False)
    effective_context_limit = max(1, context_limit - max(int(reserve_horizon), 0))
    if array.shape[1] > effective_context_limit:
        array = array[:, -effective_context_limit:]
    return np.ascontiguousarray(array)


def _encode_delta_t_seconds(delta_t_seconds: float, *, delta_t_encoding: str) -> float:
    encoding = normalize_delta_t_encoding(delta_t_encoding)
    if encoding == "raw":
        return float(delta_t_seconds)
    return float(np.log1p(delta_t_seconds))


def _decode_delta_t_value(delta_t_value: float, *, delta_t_encoding: str) -> float:
    encoding = normalize_delta_t_encoding(delta_t_encoding)
    if encoding == "raw":
        return float(delta_t_value)
    return float(np.expm1(delta_t_value))


def _build_irregular_target(
    batch: dict[str, Any],
    index: int,
    *,
    delta_t_encoding: str,
) -> np.ndarray:
    target_values = batch["y"][index].detach().cpu().numpy().astype(np.float32, copy=False)
    last_timestamp = batch["x_tp"][index][-1]
    target_timestamp = batch["y_tp"][index]
    next_delta_seconds = float((target_timestamp - last_timestamp).item()) / 1_000_000_000.0
    return np.concatenate(
        [
            target_values,
            np.asarray(
                [_encode_delta_t_seconds(next_delta_seconds, delta_t_encoding=delta_t_encoding)],
                dtype=np.float32,
            ),
        ],
        axis=0,
    )[:, None]


def _select_prediction_array(result: dict[str, np.ndarray], spec: TSFMModelSpec) -> np.ndarray:
    if spec.prediction_key in result:
        return np.asarray(result[spec.prediction_key], dtype=float)
    if "predictions_mean" in result:
        return np.asarray(result["predictions_mean"], dtype=float)
    if "quantile_0_5" in result:
        return np.asarray(result["quantile_0_5"], dtype=float)
    raise KeyError(f"No supported prediction key found in TSFM result keys: {sorted(result)}")


def _pad_value_paths(paths: list[np.ndarray], *, fill_value: float = np.nan) -> tuple[np.ndarray, np.ndarray]:
    if not paths:
        return (
            np.zeros((0, 0, 0), dtype=np.float32),
            np.zeros((0, 0), dtype=bool),
        )
    max_horizon = max(path.shape[0] for path in paths)
    n_features = paths[0].shape[1]
    padded = np.full((len(paths), max_horizon, n_features), fill_value, dtype=np.float32)
    mask = np.zeros((len(paths), max_horizon), dtype=bool)
    for index, path in enumerate(paths):
        horizon = path.shape[0]
        padded[index, :horizon, :] = path
        mask[index, :horizon] = True
    return padded, mask


def _pad_timestamp_paths(paths: list[np.ndarray]) -> np.ndarray:
    if not paths:
        return np.zeros((0, 0), dtype=np.int64)
    max_horizon = max(path.shape[0] for path in paths)
    padded = np.zeros((len(paths), max_horizon), dtype=np.int64)
    for index, path in enumerate(paths):
        padded[index, : path.shape[0]] = path
    return padded


def _evaluate_tsfm_mode(
    forecaster,
    spec: TSFMModelSpec,
    dataset,
    *,
    mode: str,
    batch_size: int,
    split: str,
    delta_t_encoding: str | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_time_imm_next_event_batch,
    )

    next_event_value_metric = MetricAccumulator()
    next_event_time_metric = MetricAccumulator()

    n_value_channels = len(dataset.feature_names)
    feature_names = np.asarray(dataset.feature_names, dtype=str)

    target_indices: list[int] = []
    target_timestamp_ns: list[int] = []
    last_history_timestamp_ns: list[int] = []
    context_length_raw: list[int] = []
    context_length_used: list[int] = []
    horizon_steps_all: list[int] = []

    prediction_value_final: list[np.ndarray] = []
    target_value_final: list[np.ndarray] = []
    prediction_value_path: list[np.ndarray] = []
    target_value_path: list[np.ndarray] = []
    path_timestamp_ns: list[np.ndarray] = []

    prediction_delta_seconds_all: list[float] = []
    target_delta_seconds_all: list[float] = []
    prediction_timestamp_ns_all: list[int] = []

    for raw_batch in loader:
        if _is_regular_mode(mode):
            horizons = raw_batch["horizon_steps"].tolist()
            grouped_indices: dict[int, list[int]] = {}
            for idx, horizon in enumerate(horizons):
                grouped_indices.setdefault(int(horizon), []).append(idx)
        else:
            grouped_indices = {1: list(range(len(raw_batch["x"])))}

        for horizon, indices in grouped_indices.items():
            batch = _subset_batch(raw_batch, indices)
            reserve_horizon = horizon if spec.reserve_horizon_from_context_limit else 0
            contexts = [
                _context_with_limit(
                    history,
                    spec.context_limit,
                    reserve_horizon=reserve_horizon,
                )
                for history in batch["x"]
            ]
            forecast_kwargs: dict[str, Any] = {}
            if _mode_uses_observation_mask(mode):
                forecast_kwargs["observation_mask"] = [
                    _context_with_limit(
                        item,
                        spec.context_limit,
                        reserve_horizon=reserve_horizon,
                    )
                    for item in batch["x_observation_mask"]
                ]
            prediction = _select_prediction_array(
                forecaster.forecast(contexts, horizon, **forecast_kwargs),
                spec,
            )

            if _is_regular_mode(mode):
                targets = [
                    item.detach().cpu().numpy().T.astype(np.float32, copy=False)
                    for item in batch["y_regular"]
                ]
            else:
                targets = [
                    _build_irregular_target(
                        batch,
                        idx,
                        delta_t_encoding=normalize_delta_t_encoding(delta_t_encoding or "raw"),
                    )
                    for idx in range(len(batch["x"]))
                ]

            for local_index, target in enumerate(targets):
                context_raw_len = int(batch["x"][local_index].shape[0])
                context_used_len = int(contexts[local_index].shape[1])
                target_index = int(batch["target_index"][local_index].item())
                target_timestamp_value_ns = int(batch["y_tp"][local_index].item())
                last_history_timestamp_value_ns = int(batch["x_tp"][local_index][-1].item())
                prediction_array = prediction[local_index]
                sample_diff = prediction_array - target
                value_prediction = prediction_array[:n_value_channels].T.astype(np.float32, copy=False)
                value_target = target[:n_value_channels].T.astype(np.float32, copy=False)

                target_indices.append(target_index)
                target_timestamp_ns.append(target_timestamp_value_ns)
                last_history_timestamp_ns.append(last_history_timestamp_value_ns)
                context_length_raw.append(context_raw_len)
                context_length_used.append(context_used_len)
                horizon_steps_all.append(horizon)

                if _is_regular_mode(mode):
                    next_event_value_metric = next_event_value_metric.update(sample_diff[:n_value_channels, -1])
                    prediction_value_final.append(value_prediction[-1])
                    target_value_final.append(value_target[-1])
                    prediction_value_path.append(value_prediction)
                    target_value_path.append(value_target)
                    path_timestamp_ns.append(
                        batch["y_regular_tp"][local_index].detach().cpu().numpy().astype(np.int64, copy=False)
                    )
                else:
                    next_event_value_metric = next_event_value_metric.update(sample_diff[:n_value_channels, 0])
                    predicted_delta_seconds = _decode_delta_t_value(
                        float(prediction_array[n_value_channels, 0]),
                        delta_t_encoding=delta_t_encoding or "raw",
                    )
                    target_delta_seconds = _decode_delta_t_value(
                        float(target[n_value_channels, 0]),
                        delta_t_encoding=delta_t_encoding or "raw",
                    )
                    next_event_time_metric = next_event_time_metric.update(
                        np.asarray([predicted_delta_seconds - target_delta_seconds], dtype=float)
                    )
                    prediction_value_final.append(value_prediction[0])
                    target_value_final.append(value_target[0])
                    prediction_delta_seconds_all.append(predicted_delta_seconds)
                    target_delta_seconds_all.append(target_delta_seconds)
                    prediction_timestamp_ns_all.append(
                        last_history_timestamp_value_ns + int(round(predicted_delta_seconds * 1_000_000_000.0))
                    )

    metrics = {
        "dataset_name": dataset.dataset_name,
        "series_name": dataset.series_name,
        "split": split,
        "mode": mode,
        "model": spec.name,
        "delta_t_encoding": delta_t_encoding if mode == "irregular" else "none",
        "context_limit": spec.context_limit,
        "prediction_key": spec.prediction_key,
        "n_samples": len(dataset),
        "uses_observation_mask": _mode_uses_observation_mask(mode),
    }
    metrics.update(next_event_value_metric.to_metrics("next_event_value"))
    if _is_regular_mode(mode):
        metrics["regular_resolution"] = str(dataset.regular_resolution)
        metrics["regular_resolution_ns"] = int(dataset.regular_resolution_ns)
        metrics["regular_fill_strategy"] = dataset.regular_fill_strategy
    else:
        metrics.update(next_event_time_metric.to_metrics("next_event_time"))

    archive: dict[str, np.ndarray] = {
        "feature_names": feature_names,
        "target_index": np.asarray(target_indices, dtype=np.int64),
        "target_timestamp_ns": np.asarray(target_timestamp_ns, dtype=np.int64),
        "last_history_timestamp_ns": np.asarray(last_history_timestamp_ns, dtype=np.int64),
        "context_length_raw": np.asarray(context_length_raw, dtype=np.int64),
        "context_length_used": np.asarray(context_length_used, dtype=np.int64),
        "horizon_steps": np.asarray(horizon_steps_all, dtype=np.int64),
        "prediction_value_final": np.asarray(prediction_value_final, dtype=np.float32),
        "target_value_final": np.asarray(target_value_final, dtype=np.float32),
    }
    if _is_regular_mode(mode):
        padded_prediction_path, path_valid_mask = _pad_value_paths(prediction_value_path)
        padded_target_path, _ = _pad_value_paths(target_value_path)
        archive.update(
            {
                "prediction_value_path": padded_prediction_path,
                "target_value_path": padded_target_path,
                "path_timestamp_ns": _pad_timestamp_paths(path_timestamp_ns),
                "path_valid_mask": path_valid_mask,
                "regular_resolution_ns": np.asarray(dataset.regular_resolution_ns, dtype=np.int64),
            }
        )
    else:
        archive.update(
            {
                "prediction_delta_seconds": np.asarray(prediction_delta_seconds_all, dtype=np.float32),
                "target_delta_seconds": np.asarray(target_delta_seconds_all, dtype=np.float32),
                "prediction_timestamp_ns": np.asarray(prediction_timestamp_ns_all, dtype=np.int64),
            }
        )

    return archive, metrics


def run_tsfm_experiment(args: argparse.Namespace) -> pd.DataFrame:
    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    selected_modes = TIME_IMM_MODES
    irregular_delta_t_encodings = TIME_IMM_DELTA_T_ENCODINGS
    model_specs = _resolve_model_specs(args)
    dataset_series_pairs = _list_series_pairs(
        data_root,
        datasets=args.datasets,
        series_names=args.series_names,
    )
    if not dataset_series_pairs:
        raise ValueError("No dataset/series pairs matched the requested filters.")

    summary_rows: list[dict[str, Any]] = []
    for dataset_name, series_name in dataset_series_pairs:
        for mode in selected_modes:
            output_budgets: tuple[int | None, ...] = (
                tuple(TIME_IMM_REGULAR_OUTPUT_BUDGETS)
                if _is_regular_mode(mode)
                else (None,)
            )
            for max_prediction_steps in output_budgets:
                mode_delta_encodings = ["none"] if _is_regular_mode(mode) else irregular_delta_t_encodings
                for delta_t_encoding in mode_delta_encodings:
                    dataset = _make_dataset(
                        mode=mode,
                        dataset_name=dataset_name,
                        series_name=series_name,
                        split=args.split,
                        data_root=data_root,
                        irregular_delta_t_encoding=delta_t_encoding,
                        max_prediction_steps=max_prediction_steps,
                    )
                    if len(dataset) == 0:
                        continue
                    x_channel_count = _effective_input_channel_count(dataset[0])
                    effective_batch_size = _effective_sample_batch_size(
                        args.batch_size,
                        x_channel_count,
                    )

                    for model_name, spec in model_specs.items():
                        if mode not in spec.supported_time_imm_modes:
                            continue
                        result_dir = (
                            output_root
                            / dataset_name
                            / series_name
                            / mode
                            / f"steps{max_prediction_steps}"
                            / model_name
                            if _is_regular_mode(mode)
                            else output_root / dataset_name / series_name / mode / delta_t_encoding / model_name
                        )
                        metrics_path = result_dir / f"metrics_{args.split}.npz"
                        predictions_path = result_dir / f"prediction_{args.split}.npz"
                        config_path = result_dir / "config.json"

                        if metrics_path.exists() and predictions_path.exists() and not args.overwrite:
                            metric_archive = dict(np.load(metrics_path))
                            summary_rows.append(
                                _summarize_metric_archive(
                                    metric_archive,
                                    base_fields={
                                        "dataset_name": dataset_name,
                                        "series_name": series_name,
                                        "split": args.split,
                                        "mode": mode,
                                        "model": model_name,
                                        "delta_t_encoding": (
                                            delta_t_encoding if mode == "irregular" else "none"
                                        ),
                                        "max_prediction_steps": max_prediction_steps,
                                        "context_limit": spec.context_limit,
                                        "prediction_key": spec.prediction_key,
                                        "batch_size_requested": args.batch_size,
                                        "batch_size_effective": effective_batch_size,
                                        "x_channel_count": x_channel_count,
                                        "regular_fill_strategy": (
                                            dataset.regular_fill_strategy
                                            if _is_regular_mode(mode)
                                            else "none"
                                        ),
                                        "uses_observation_mask": _mode_uses_observation_mask(mode),
                                        **(
                                            {
                                                "regular_resolution": str(dataset.regular_resolution),
                                                "regular_resolution_ns": int(
                                                    dataset.regular_resolution_ns
                                                ),
                                            }
                                            if _is_regular_mode(mode)
                                            else {}
                                        ),
                                    },
                                )
                            )
                            continue

                        try:
                            forecaster = _build_forecaster(spec, args)
                            prediction_archive, metrics = _evaluate_tsfm_mode(
                                forecaster,
                                spec,
                                dataset,
                                mode=mode,
                                batch_size=effective_batch_size,
                                split=args.split,
                                delta_t_encoding=(
                                    None if _is_regular_mode(mode) else delta_t_encoding
                                ),
                            )

                            result_dir.mkdir(parents=True, exist_ok=True)
                            _save_npz(predictions_path, prediction_archive)
                            metric_archive = _build_metric_archive_from_prediction_archive(
                                prediction_archive,
                                include_time=(mode == "irregular"),
                            )
                            _save_npz(metrics_path, metric_archive)
                            _save_json(
                                config_path,
                                {
                                    "dataset_name": dataset_name,
                                    "series_name": series_name,
                                    "split": args.split,
                                    "mode": mode,
                                    "delta_t_encoding": (
                                        delta_t_encoding if mode == "irregular" else "none"
                                    ),
                                    "model": model_name,
                                    "max_prediction_steps": max_prediction_steps,
                                    "model_path": str(spec.model_path),
                                    "context_limit": spec.context_limit,
                                    "prediction_key": spec.prediction_key,
                                    "batch_size_requested": args.batch_size,
                                    "batch_size_effective": effective_batch_size,
                                    "x_channel_count": x_channel_count,
                                    "regular_fill_strategy": (
                                        dataset.regular_fill_strategy
                                        if _is_regular_mode(mode)
                                        else "none"
                                    ),
                                    "uses_observation_mask": _mode_uses_observation_mask(mode),
                                    **(
                                        {
                                            "regular_resolution": str(dataset.regular_resolution),
                                            "regular_resolution_ns": int(
                                                dataset.regular_resolution_ns
                                            ),
                                        }
                                        if _is_regular_mode(mode)
                                        else {}
                                    ),
                                },
                            )
                            summary_rows.append(
                                _summarize_metric_archive(
                                    metric_archive,
                                    base_fields={
                                        "dataset_name": dataset_name,
                                        "series_name": series_name,
                                        "split": args.split,
                                        "mode": mode,
                                        "model": model_name,
                                        "delta_t_encoding": (
                                            delta_t_encoding if mode == "irregular" else "none"
                                        ),
                                        "max_prediction_steps": max_prediction_steps,
                                        "context_limit": spec.context_limit,
                                        "prediction_key": spec.prediction_key,
                                        "batch_size_requested": args.batch_size,
                                        "batch_size_effective": effective_batch_size,
                                        "x_channel_count": x_channel_count,
                                        "regular_fill_strategy": (
                                            dataset.regular_fill_strategy
                                            if _is_regular_mode(mode)
                                            else "none"
                                        ),
                                        "uses_observation_mask": _mode_uses_observation_mask(mode),
                                        **(
                                            {
                                                "regular_resolution": str(dataset.regular_resolution),
                                                "regular_resolution_ns": int(
                                                    dataset.regular_resolution_ns
                                                ),
                                            }
                                            if _is_regular_mode(mode)
                                            else {}
                                        ),
                                    },
                                )
                            )
                            del forecaster
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception as exc:
                            failure = {
                                "dataset_name": dataset_name,
                                "series_name": series_name,
                                "split": args.split,
                                "mode": mode,
                                "delta_t_encoding": (
                                    delta_t_encoding if mode == "irregular" else "none"
                                ),
                                "model": model_name,
                                "max_prediction_steps": max_prediction_steps,
                                "regular_fill_strategy": (
                                    _regular_fill_strategy_for_mode(mode)
                                    if _is_regular_mode(mode)
                                    else "none"
                                ),
                                "uses_observation_mask": _mode_uses_observation_mask(mode),
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                            _save_json(result_dir / "failure.json", failure)
                            if args.fail_fast:
                                raise

    summary_path = output_root / "summary.csv"
    summary_df = _merge_summary_rows(
        summary_path,
        pd.DataFrame(summary_rows),
        key_columns=[
            "dataset_name",
            "series_name",
            "split",
            "mode",
            "model",
            "delta_t_encoding",
            "max_prediction_steps",
        ],
    )
    summary_df.to_csv(summary_path, index=False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary_df


def main() -> None:
    args = _parse_args()
    run_tsfm_experiment(args)


if __name__ == "__main__":
    main()
