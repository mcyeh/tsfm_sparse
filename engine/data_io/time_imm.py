from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

_VALID_SPLITS = {"train", "validation", "val", "test"}
_NS_PER_SECOND = 1_000_000_000
DELTA_T_ENCODINGS = ("raw", "log")
REGULAR_FILL_STRATEGIES = ("hold", "zero", "linear")


@dataclass(frozen=True)
class TimeIMMSplitBoundaries:
    train_stop: int
    validation_stop: int


@dataclass(frozen=True)
class TimeIMMSeriesNormalizationStats:
    series_path: Path
    feature_names: tuple[str, ...]
    value_mean: np.ndarray
    value_std: np.ndarray


def _normalize_split(split: str) -> str:
    split_normalized = split.strip().lower()
    if split_normalized not in _VALID_SPLITS:
        valid = ", ".join(sorted(_VALID_SPLITS))
        raise ValueError(f"Unknown split '{split}'. Expected one of: {valid}")
    if split_normalized == "val":
        return "validation"
    return split_normalized


def normalize_delta_t_encoding(delta_t_encoding: str) -> str:
    value = delta_t_encoding.strip().lower()
    if value not in DELTA_T_ENCODINGS:
        valid = ", ".join(DELTA_T_ENCODINGS)
        raise ValueError(
            f"Unknown delta_t_encoding {delta_t_encoding!r}. Expected one of: {valid}"
        )
    return value


def normalize_regular_fill_strategy(regular_fill_strategy: str) -> str:
    value = regular_fill_strategy.strip().lower()
    if value not in REGULAR_FILL_STRATEGIES:
        valid = ", ".join(REGULAR_FILL_STRATEGIES)
        raise ValueError(
            f"Unknown regular_fill_strategy {regular_fill_strategy!r}. Expected one of: {valid}"
        )
    return value


def _compute_split_boundaries(n_events: int) -> TimeIMMSplitBoundaries:
    return TimeIMMSplitBoundaries(
        train_stop=int(n_events * 0.6),
        validation_stop=int(n_events * 0.8),
    )


def _resolve_series_path(data_root: Path, dataset_name: str, series_name: str) -> Path:
    return data_root / dataset_name / "processed" / series_name / "time_series.csv"


def _load_ordered_series(
    data_root: Path,
    dataset_name: str,
    series_name: str,
) -> tuple[Path, tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    series_path = _resolve_series_path(data_root, dataset_name, series_name)
    if not series_path.is_file():
        raise FileNotFoundError(f"Time series file does not exist: {series_path}")

    frame = pd.read_csv(series_path)
    required_cols = {"date_time", "record_id"}
    missing_cols = required_cols - set(frame.columns)
    if missing_cols:
        missing = ", ".join(sorted(missing_cols))
        raise ValueError(f"Missing required columns in {series_path}: {missing}")

    feature_names = tuple(col for col in frame.columns if col not in {"date_time", "record_id"})
    if not feature_names:
        raise ValueError(f"No feature columns found in {series_path}")

    timestamps = pd.to_datetime(frame["date_time"], errors="raise")
    timestamps_ns = timestamps.to_numpy(dtype="datetime64[ns]").astype(np.int64, copy=False)
    order = np.argsort(timestamps_ns, kind="mergesort")

    ordered_frame = frame.iloc[order].reset_index(drop=True)
    ordered_timestamps_ns = timestamps_ns[order].copy()
    feature_frame = ordered_frame[list(feature_names)].apply(pd.to_numeric, errors="raise")
    features = feature_frame.to_numpy(dtype=np.float32, copy=True)
    record_ids = ordered_frame["record_id"].astype(str).to_numpy(copy=True)
    return series_path, feature_names, features, ordered_timestamps_ns, record_ids


def compute_time_imm_series_normalization_stats(
    dataset_name: str,
    series_name: str,
    *,
    data_root: str | Path,
    minimum_std: float = 1e-6,
) -> TimeIMMSeriesNormalizationStats:
    if minimum_std <= 0:
        raise ValueError(f"minimum_std must be positive, got {minimum_std}")

    resolved_data_root = Path(data_root).expanduser().resolve()
    series_path, feature_names, features, _, _ = _load_ordered_series(
        resolved_data_root,
        dataset_name,
        series_name,
    )

    finite = np.isfinite(features)
    safe_values = np.where(finite, features, 0.0)
    counts = np.clip(finite.sum(axis=0), a_min=1, a_max=None).astype(np.float64, copy=False)
    value_mean = (safe_values.sum(axis=0, dtype=np.float64) / counts).astype(
        np.float32,
        copy=False,
    )
    centered = np.where(finite, features - value_mean, 0.0).astype(np.float64, copy=False)
    value_variance = np.square(centered).sum(axis=0) / counts
    value_std = np.sqrt(value_variance).astype(np.float32, copy=False)
    value_std = np.maximum(value_std, np.float32(minimum_std))


    return TimeIMMSeriesNormalizationStats(
        series_path=series_path,
        feature_names=feature_names,
        value_mean=np.ascontiguousarray(value_mean),
        value_std=np.ascontiguousarray(value_std),
    )


def _infer_series_base_resolution_ns(timestamps_ns: np.ndarray) -> int:
    deltas = np.diff(timestamps_ns)
    positive_deltas = deltas[deltas > 0]
    if positive_deltas.size == 0:
        raise ValueError("Cannot infer a regular resolution from fewer than two timestamps.")

    resolution_ns = int(positive_deltas[0])
    for delta in positive_deltas[1:]:
        resolution_ns = math.gcd(resolution_ns, int(delta))
        if resolution_ns == 1:
            break
    return resolution_ns


def _coerce_resolution_ns(value: str | pd.Timedelta | np.timedelta64 | int) -> int:
    if isinstance(value, pd.Timedelta):
        resolution_ns = int(value.value)
    elif isinstance(value, np.timedelta64):
        resolution_ns = int(pd.Timedelta(value).value)
    elif isinstance(value, str):
        resolution_ns = int(pd.to_timedelta(value).value)
    elif isinstance(value, (int, np.integer)):
        resolution_ns = int(value)
    else:
        raise TypeError(
            "regular_resolution must be a pandas Timedelta, numpy timedelta64, "
            "timedelta string, or integer nanoseconds."
        )

    if resolution_ns <= 0:
        raise ValueError("regular_resolution must be positive.")
    return resolution_ns


def _append_shared_delta_t(
    values: np.ndarray,
    delta_t_seconds: np.ndarray,
) -> np.ndarray:
    return np.concatenate(
        [values, delta_t_seconds[:, None].astype(np.float32, copy=False)],
        axis=1,
    )


def _encode_delta_t_seconds(
    delta_t_seconds: np.ndarray,
    *,
    delta_t_encoding: str,
) -> np.ndarray:
    encoding = normalize_delta_t_encoding(delta_t_encoding)
    delta_t_seconds = np.asarray(delta_t_seconds, dtype=np.float32)
    if encoding == "raw":
        return delta_t_seconds
    return np.log1p(delta_t_seconds, dtype=np.float32)


def _build_backward_regular_grid_ns(
    first_timestamp_ns: int,
    last_timestamp_ns: int,
    resolution_ns: int,
) -> np.ndarray:
    history_span_ns = last_timestamp_ns - first_timestamp_ns
    n_steps = int(history_span_ns // resolution_ns) + 1
    start_ns = last_timestamp_ns - (n_steps - 1) * resolution_ns
    return start_ns + np.arange(n_steps, dtype=np.int64) * resolution_ns


def _sample_hold_values(
    query_timestamps_ns: np.ndarray,
    event_timestamps_ns: np.ndarray,
    event_values: np.ndarray,
) -> np.ndarray:
    indices = np.searchsorted(event_timestamps_ns, query_timestamps_ns, side="right") - 1
    indices = np.clip(indices, 0, len(event_timestamps_ns) - 1)
    return event_values[indices]


def _sample_zero_fill_values(
    query_timestamps_ns: np.ndarray,
    event_timestamps_ns: np.ndarray,
    event_values: np.ndarray,
) -> np.ndarray:
    positions = np.searchsorted(event_timestamps_ns, query_timestamps_ns, side="left")
    exact_match = positions < len(event_timestamps_ns)
    exact_match &= event_timestamps_ns[np.clip(positions, 0, len(event_timestamps_ns) - 1)] == query_timestamps_ns

    output = np.zeros((len(query_timestamps_ns), event_values.shape[1]), dtype=event_values.dtype)
    if np.any(exact_match):
        output[exact_match] = event_values[positions[exact_match]]
    return output


def _sample_linear_interpolated_values(
    query_timestamps_ns: np.ndarray,
    event_timestamps_ns: np.ndarray,
    event_values: np.ndarray,
) -> np.ndarray:
    query = np.asarray(query_timestamps_ns, dtype=np.float64)
    event_times = np.asarray(event_timestamps_ns, dtype=np.float64)
    output = np.empty((len(query_timestamps_ns), event_values.shape[1]), dtype=event_values.dtype)
    for feature_index in range(event_values.shape[1]):
        output[:, feature_index] = np.interp(
            query,
            event_times,
            event_values[:, feature_index].astype(np.float64, copy=False),
        ).astype(event_values.dtype, copy=False)
    return output


def _build_regular_history_values(
    query_timestamps_ns: np.ndarray,
    event_timestamps_ns: np.ndarray,
    event_values: np.ndarray,
    *,
    regular_fill_strategy: str,
) -> np.ndarray:
    fill_strategy = normalize_regular_fill_strategy(regular_fill_strategy)
    if fill_strategy == "hold":
        return _sample_hold_values(query_timestamps_ns, event_timestamps_ns, event_values)
    if fill_strategy == "zero":
        return _sample_zero_fill_values(query_timestamps_ns, event_timestamps_ns, event_values)
    if fill_strategy == "linear":
        return _sample_linear_interpolated_values(
            query_timestamps_ns,
            event_timestamps_ns,
            event_values,
    )
    raise AssertionError(f"Unhandled regular_fill_strategy: {fill_strategy}")


def _build_regular_observation_mask(
    query_timestamps_ns: np.ndarray,
    event_timestamps_ns: np.ndarray,
    *,
    n_features: int,
) -> np.ndarray:
    positions = np.searchsorted(event_timestamps_ns, query_timestamps_ns, side="left")
    exact_match = positions < len(event_timestamps_ns)
    exact_match &= (
        event_timestamps_ns[np.clip(positions, 0, len(event_timestamps_ns) - 1)]
        == query_timestamps_ns
    )
    observation_mask = np.repeat(exact_match[:, None], n_features, axis=1)
    return observation_mask.astype(np.float32, copy=False)


def _build_regular_future_values(
    last_history_value: np.ndarray,
    target_value: np.ndarray,
    horizon_steps: int,
    *,
    regular_fill_strategy: str,
) -> np.ndarray:
    fill_strategy = normalize_regular_fill_strategy(regular_fill_strategy)
    last_history_value = np.asarray(last_history_value, dtype=np.float32)
    target_value = np.asarray(target_value, dtype=np.float32)

    if fill_strategy == "hold":
        future_values = np.repeat(last_history_value[None, :], horizon_steps, axis=0)
        future_values[-1] = target_value
        return future_values

    if fill_strategy == "zero":
        future_values = np.zeros((horizon_steps, last_history_value.shape[0]), dtype=np.float32)
        future_values[-1] = target_value
        return future_values

    if fill_strategy == "linear":
        if horizon_steps == 1:
            return target_value[None, :].astype(np.float32, copy=False)
        alpha = (
            np.arange(1, horizon_steps + 1, dtype=np.float32) / np.float32(horizon_steps)
        )[:, None]
        delta = target_value - last_history_value
        future_values = last_history_value[None, :] + alpha * delta[None, :]
        future_values[-1] = target_value
        return future_values.astype(np.float32, copy=False)

    raise AssertionError(f"Unhandled regular_fill_strategy: {fill_strategy}")


def choose_regular_resolution(
    dataset_name: str,
    series_name: str,
    *,
    data_root: str | Path,
    split: str = "test",
    max_prediction_steps: int = 128,
) -> pd.Timedelta:
    if max_prediction_steps < 1:
        raise ValueError("max_prediction_steps must be at least 1.")

    dataset = TimeIMMNextEventDataset(
        dataset_name=dataset_name,
        series_name=series_name,
        split=split,
        data_root=data_root,
    )
    if not dataset.target_indices:
        raise ValueError(
            f"Split '{dataset.split}' for {dataset_name}/{series_name} has no target events."
        )

    target_indices = np.asarray(dataset.target_indices, dtype=np.int64)
    gap_ns = dataset.timestamps_ns[target_indices] - dataset.timestamps_ns[target_indices - 1]
    base_resolution_ns = _infer_series_base_resolution_ns(dataset.timestamps_ns)
    max_gap_ns = int(gap_ns.max())

    multiplier = 1
    while math.ceil(max_gap_ns / (base_resolution_ns * multiplier)) > max_prediction_steps:
        multiplier *= 2

    return pd.to_timedelta(base_resolution_ns * multiplier, unit="ns")


class TimeIMMNextEventDataset(Dataset[dict[str, Any]]):
    """Chronological next-event dataset for one Time-IMM series."""

    def __init__(
        self,
        dataset_name: str,
        series_name: str,
        split: str,
        *,
        data_root: str | Path,
        value_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dataset_name = dataset_name
        self.series_name = series_name
        self.split = _normalize_split(split)
        self.data_root = Path(data_root).expanduser().resolve()
        self.value_dtype = value_dtype

        (
            self.series_path,
            self.feature_names,
            self.features,
            self.timestamps_ns,
            self.record_ids,
        ) = _load_ordered_series(self.data_root, dataset_name, series_name)

        n_events = len(self.features)
        boundaries = _compute_split_boundaries(n_events)
        self.target_indices = self._build_target_indices(
            n_events=n_events,
            split=self.split,
            boundaries=boundaries,
        )

    @staticmethod
    def _build_target_indices(
        *,
        n_events: int,
        split: str,
        boundaries: TimeIMMSplitBoundaries,
    ) -> list[int]:
        if n_events < 2:
            return []

        if split == "train":
            start, stop = 1, boundaries.train_stop
        elif split == "validation":
            start, stop = boundaries.train_stop, boundaries.validation_stop
        else:
            start, stop = boundaries.validation_stop, n_events

        start = max(1, start)
        stop = min(stop, n_events)
        if stop <= start:
            return []
        return list(range(start, stop))

    def __len__(self) -> int:
        return len(self.target_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        target_index = self.target_indices[index]
        x = torch.as_tensor(self.features[:target_index], dtype=self.value_dtype)
        x_tp = torch.as_tensor(self.timestamps_ns[:target_index], dtype=torch.int64)
        y = torch.as_tensor(self.features[target_index], dtype=self.value_dtype)
        y_tp = torch.as_tensor(self.timestamps_ns[target_index], dtype=torch.int64)

        return {
            "dataset_name": self.dataset_name,
            "series_name": self.series_name,
            "feature_names": self.feature_names,
            "x_feature_names": self.feature_names,
            "target_index": target_index,
            "x": x,
            "x_tp": x_tp,
            "y": y,
            "y_tp": y_tp,
        }


class TimeIMMIrregularNextEventDataset(TimeIMMNextEventDataset):
    """Next-event dataset with history encoded as feature channels plus one delta_t channel."""

    def __init__(
        self,
        dataset_name: str,
        series_name: str,
        split: str,
        *,
        data_root: str | Path,
        delta_t_encoding: str = "raw",
        value_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            dataset_name=dataset_name,
            series_name=series_name,
            split=split,
            data_root=data_root,
            value_dtype=value_dtype,
        )
        self.delta_t_encoding = normalize_delta_t_encoding(delta_t_encoding)
        delta_feature_name = "delta_t" if self.delta_t_encoding == "raw" else "log_delta_t"
        self.irregular_feature_names = tuple(self.feature_names) + (delta_feature_name,)

    def __getitem__(self, index: int) -> dict[str, Any]:
        target_index = self.target_indices[index]
        history_values = self.features[:target_index]
        history_timestamps_ns = self.timestamps_ns[:target_index]

        delta_t_seconds = np.zeros(target_index, dtype=np.float32)
        if target_index > 1:
            delta_t_seconds[1:] = (
                history_timestamps_ns[1:] - history_timestamps_ns[:-1]
            ) / _NS_PER_SECOND

        encoded_delta_t = _encode_delta_t_seconds(
            delta_t_seconds,
            delta_t_encoding=self.delta_t_encoding,
        )

        x = torch.as_tensor(
            _append_shared_delta_t(history_values, encoded_delta_t),
            dtype=self.value_dtype,
        )
        x_tp = torch.as_tensor(history_timestamps_ns, dtype=torch.int64)
        y = torch.as_tensor(self.features[target_index], dtype=self.value_dtype)
        y_tp = torch.as_tensor(self.timestamps_ns[target_index], dtype=torch.int64)

        return {
            "dataset_name": self.dataset_name,
            "series_name": self.series_name,
            "feature_names": self.feature_names,
            "x_feature_names": self.irregular_feature_names,
            "target_index": target_index,
            "delta_t_encoding": self.delta_t_encoding,
            "x": x,
            "x_tp": x_tp,
            "y": y,
            "y_tp": y_tp,
        }


class TimeIMMRegularNextEventDataset(TimeIMMNextEventDataset):
    """Next-event dataset with history and future path converted to a regular grid."""

    def __init__(
        self,
        dataset_name: str,
        series_name: str,
        split: str,
        *,
        data_root: str | Path,
        regular_resolution: str | pd.Timedelta | np.timedelta64 | int | None = None,
        regular_fill_strategy: str = "hold",
        include_observation_mask: bool = False,
        resolution_split: str = "test",
        max_prediction_steps: int = 128,
        value_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            dataset_name=dataset_name,
            series_name=series_name,
            split=split,
            data_root=data_root,
            value_dtype=value_dtype,
        )
        if regular_resolution is None:
            regular_resolution = choose_regular_resolution(
                dataset_name=dataset_name,
                series_name=series_name,
                data_root=data_root,
                split=resolution_split,
                max_prediction_steps=max_prediction_steps,
            )

        self.regular_resolution_ns = _coerce_resolution_ns(regular_resolution)
        self.regular_resolution = pd.to_timedelta(self.regular_resolution_ns, unit="ns")
        self.regular_fill_strategy = normalize_regular_fill_strategy(regular_fill_strategy)
        self.include_observation_mask = bool(include_observation_mask)
        self.observation_mask_feature_names = tuple(
            f"{name}__observed" for name in self.feature_names
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        target_index = self.target_indices[index]
        history_values = self.features[:target_index]
        history_timestamps_ns = self.timestamps_ns[:target_index]
        target_value = self.features[target_index]
        target_timestamp_ns = int(self.timestamps_ns[target_index])

        history_grid_ns = _build_backward_regular_grid_ns(
            int(history_timestamps_ns[0]),
            int(history_timestamps_ns[-1]),
            self.regular_resolution_ns,
        )
        history_grid_values = _build_regular_history_values(
            history_grid_ns,
            history_timestamps_ns,
            history_values,
            regular_fill_strategy=self.regular_fill_strategy,
        )
        history_observation_mask = _build_regular_observation_mask(
            history_grid_ns,
            history_timestamps_ns,
            n_features=history_values.shape[1],
        )

        gap_ns = target_timestamp_ns - int(history_timestamps_ns[-1])
        horizon_steps = max(1, int(math.ceil(gap_ns / self.regular_resolution_ns)))
        future_grid_ns = int(history_timestamps_ns[-1]) + (
            np.arange(1, horizon_steps + 1, dtype=np.int64) * self.regular_resolution_ns
        )
        future_grid_values = _build_regular_future_values(
            history_values[-1],
            target_value,
            horizon_steps,
            regular_fill_strategy=self.regular_fill_strategy,
        )

        sample = {
            "dataset_name": self.dataset_name,
            "series_name": self.series_name,
            "feature_names": self.feature_names,
            "x_feature_names": self.feature_names,
            "target_index": target_index,
            "x": torch.as_tensor(history_grid_values, dtype=self.value_dtype),
            "x_tp": torch.as_tensor(history_grid_ns, dtype=torch.int64),
            "y": torch.as_tensor(target_value, dtype=self.value_dtype),
            "y_tp": torch.as_tensor(target_timestamp_ns, dtype=torch.int64),
            "y_regular": torch.as_tensor(future_grid_values, dtype=self.value_dtype),
            "y_regular_tp": torch.as_tensor(future_grid_ns, dtype=torch.int64),
            "horizon_steps": horizon_steps,
            "regular_resolution_ns": self.regular_resolution_ns,
        }
        if self.include_observation_mask:
            sample["x_observation_mask"] = torch.as_tensor(
                history_observation_mask,
                dtype=self.value_dtype,
            )
            sample["x_observation_mask_feature_names"] = self.observation_mask_feature_names
        return sample


def _collate_optional_values(values: list[Any]) -> Any:
    first = values[0]
    if isinstance(first, torch.Tensor):
        same_shape = all(value.shape == first.shape for value in values)
        same_dtype = all(value.dtype == first.dtype for value in values)
        if same_shape and same_dtype:
            return torch.stack(values)
        return values
    if isinstance(first, (int, np.integer)):
        return torch.as_tensor(values, dtype=torch.long)
    if isinstance(first, (float, np.floating)):
        return torch.as_tensor(values, dtype=torch.float32)
    return values


def collate_time_imm_next_event_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    result = {
        "dataset_name": batch[0]["dataset_name"],
        "series_name": batch[0]["series_name"],
        "feature_names": batch[0]["feature_names"],
        "x_feature_names": batch[0].get("x_feature_names", batch[0]["feature_names"]),
        "target_index": torch.as_tensor([item["target_index"] for item in batch], dtype=torch.long),
        "x": [item["x"] for item in batch],
        "x_tp": [item["x_tp"] for item in batch],
        "y": torch.stack([item["y"] for item in batch]),
        "y_tp": torch.stack([item["y_tp"] for item in batch]),
    }

    reserved_keys = set(result)
    for key in batch[0]:
        if key in reserved_keys:
            continue
        result[key] = _collate_optional_values([item[key] for item in batch])

    return result


def create_time_imm_next_event_loader(
    dataset_name: str,
    series_name: str,
    split: str,
    *,
    data_root: str | Path,
    batch_size: int = 1,
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    value_dtype: torch.dtype = torch.float32,
) -> DataLoader[dict[str, Any]]:
    dataset = TimeIMMNextEventDataset(
        dataset_name=dataset_name,
        series_name=series_name,
        split=split,
        data_root=data_root,
        value_dtype=value_dtype,
    )
    if shuffle is None:
        shuffle = dataset.split == "train"

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_time_imm_next_event_batch,
    )
