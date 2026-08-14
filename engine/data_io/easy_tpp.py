from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

DEFAULT_EASYTPP_DATA_ROOT = Path("data") / "EasyTPP"
DELTA_T_ENCODINGS = ("raw", "log")
EASYTPP_EVENT_TYPE_ENCODINGS = ("freq_rank", "one_hot")
_VALID_EASYTPP_SPLITS = {
    "train": "train",
    "dev": "dev",
    "valid": "dev",
    "validation": "dev",
    "test": "test",
}
_TIME_TOLERANCE = 1e-6


def normalize_easytpp_split(split: str) -> str:
    normalized = split.strip().lower()
    if normalized not in _VALID_EASYTPP_SPLITS:
        valid = ", ".join(sorted(_VALID_EASYTPP_SPLITS))
        raise ValueError(f"Unknown EasyTPP split {split!r}. Expected one of: {valid}")
    return _VALID_EASYTPP_SPLITS[normalized]


def normalize_event_type_encoding(event_type_encoding: str) -> str:
    normalized = event_type_encoding.strip().lower()
    if normalized not in EASYTPP_EVENT_TYPE_ENCODINGS:
        valid = ", ".join(EASYTPP_EVENT_TYPE_ENCODINGS)
        raise ValueError(
            f"Unknown event_type_encoding {event_type_encoding!r}. Expected one of: {valid}"
        )
    return normalized


def normalize_delta_t_encoding(delta_t_encoding: str) -> str:
    normalized = delta_t_encoding.strip().lower()
    if normalized not in DELTA_T_ENCODINGS:
        valid = ", ".join(DELTA_T_ENCODINGS)
        raise ValueError(
            f"Unknown delta_t_encoding {delta_t_encoding!r}. Expected one of: {valid}"
        )
    return normalized


@dataclass(frozen=True)
class EasyTPPSequence:
    dataset_name: str
    split: str
    seq_idx: int
    dim_process: int
    time_since_start: np.ndarray
    time_since_last_event: np.ndarray
    type_event: np.ndarray

    @property
    def seq_len(self) -> int:
        return int(self.time_since_start.shape[0])

    def validate(self) -> None:
        if self.seq_len < 1:
            raise ValueError(
                f"{self.dataset_name}/{self.split} sequence {self.seq_idx} is empty."
            )
        if (
            self.time_since_last_event.shape != self.time_since_start.shape
            or self.type_event.shape != self.time_since_start.shape
        ):
            raise ValueError(
                f"{self.dataset_name}/{self.split} sequence {self.seq_idx} has inconsistent field lengths."
            )
        if np.any(self.type_event < 0) or np.any(self.type_event >= self.dim_process):
            raise ValueError(
                f"{self.dataset_name}/{self.split} sequence {self.seq_idx} contains out-of-range event ids."
            )
        if not np.all(np.diff(self.time_since_start) >= -_TIME_TOLERANCE):
            raise ValueError(
                f"{self.dataset_name}/{self.split} sequence {self.seq_idx} is not time-ordered."
            )

        recomputed_delta = np.zeros_like(self.time_since_start, dtype=np.float64)
        if self.seq_len > 1:
            recomputed_delta[1:] = np.diff(self.time_since_start)
        if not np.allclose(
            recomputed_delta,
            self.time_since_last_event.astype(np.float64, copy=False),
            atol=_TIME_TOLERANCE,
            rtol=0.0,
        ):
            raise ValueError(
                f"{self.dataset_name}/{self.split} sequence {self.seq_idx} has inconsistent delta_t values."
            )


@dataclass(frozen=True)
class EasyTPPDatasetInfo:
    dataset_name: str
    num_event_types: int
    split_counts: dict[str, int]
    max_sequence_length: int


@dataclass(frozen=True)
class EventTypeEncodingState:
    encoding: str
    num_event_types: int
    original_to_encoded: dict[int, int]
    encoded_to_original: dict[int, int]

    @property
    def channel_count(self) -> int:
        if self.encoding == "freq_rank":
            return 1
        return self.num_event_types

    @property
    def channel_names(self) -> tuple[str, ...]:
        if self.encoding == "freq_rank":
            return ("type_freq_rank",)
        return tuple(f"type_{event_id}" for event_id in range(self.num_event_types))


class EasyTPPTSFMNextEventDataset:
    def __init__(
        self,
        *,
        dataset_name: str,
        split: str,
        data_root: str | Path,
        delta_t_encoding: str,
        event_type_encoding_state: EventTypeEncodingState,
    ) -> None:
        self.dataset_name = dataset_name
        self.split = normalize_easytpp_split(split)
        self.data_root = Path(data_root).expanduser().resolve()
        self.delta_t_encoding = normalize_delta_t_encoding(delta_t_encoding)
        self.event_type_encoding_state = event_type_encoding_state
        self.sequences = load_easytpp_split(
            dataset_name,
            split=self.split,
            data_root=self.data_root,
        )
        self._prefix_counts = np.asarray(
            [max(sequence.seq_len - 1, 0) for sequence in self.sequences],
            dtype=np.int64,
        )
        self._prefix_offsets = np.concatenate(
            [np.asarray([0], dtype=np.int64), np.cumsum(self._prefix_counts, dtype=np.int64)]
        )
        time_feature_name = "delta_t" if self.delta_t_encoding == "raw" else "log_delta_t"
        self.x_feature_names = (time_feature_name,) + event_type_encoding_state.channel_names

    def __len__(self) -> int:
        return int(self._prefix_offsets[-1])

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self):
            raise IndexError(index)

        sequence_position = int(np.searchsorted(self._prefix_offsets, index, side="right") - 1)
        sequence = self.sequences[sequence_position]
        example_index = int(index - self._prefix_offsets[sequence_position])
        target_index = example_index + 1

        history_delta_seconds = sequence.time_since_last_event[:target_index].astype(
            np.float32,
            copy=False,
        )
        history_delta_encoded = encode_delta_t_values(
            history_delta_seconds,
            delta_t_encoding=self.delta_t_encoding,
        )
        history_type_ids = sequence.type_event[:target_index]
        history_type_features = encode_event_type_history(
            history_type_ids,
            event_type_encoding_state=self.event_type_encoding_state,
        )
        history_feature_matrix = np.concatenate(
            [history_delta_encoded[:, None], history_type_features],
            axis=1,
        ).T.astype(np.float32, copy=False)

        target_event_type_id = int(sequence.type_event[target_index])
        target_delta_seconds = float(sequence.time_since_last_event[target_index])
        target_delta_encoded = float(
            encode_delta_t_values(
                np.asarray([target_delta_seconds], dtype=np.float32),
                delta_t_encoding=self.delta_t_encoding,
            )[0]
        )

        return {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "seq_idx": int(sequence.seq_idx),
            "target_index": target_index,
            "x": np.ascontiguousarray(history_feature_matrix),
            "x_feature_names": self.x_feature_names,
            "context_length_raw": target_index,
            "last_history_time_since_start_seconds": float(sequence.time_since_start[target_index - 1]),
            "target_time_since_start_seconds": float(sequence.time_since_start[target_index]),
            "target_delta_seconds": target_delta_seconds,
            "target_delta_encoded": target_delta_encoded,
            "target_event_type_id": target_event_type_id,
            "target_event_type_encoded_id": encode_event_type_id(
                target_event_type_id,
                event_type_encoding_state=self.event_type_encoding_state,
            ),
        }


def resolve_easytpp_split_path(
    data_root: str | Path,
    dataset_name: str,
    split: str,
) -> Path:
    normalized_split = normalize_easytpp_split(split)
    return Path(data_root).expanduser().resolve() / dataset_name / f"{normalized_split}.json"


def list_easytpp_datasets(
    data_root: str | Path = DEFAULT_EASYTPP_DATA_ROOT,
    *,
    datasets: Sequence[str] | None = None,
) -> list[str]:
    root = Path(data_root).expanduser().resolve()
    dataset_filter = set(datasets or [])
    names: list[str] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if dataset_filter and child.name not in dataset_filter:
            continue
        if all((child / f"{split}.json").is_file() for split in ("train", "dev", "test")):
            names.append(child.name)
    return names


def load_easytpp_split(
    dataset_name: str,
    *,
    split: str,
    data_root: str | Path = DEFAULT_EASYTPP_DATA_ROOT,
) -> list[EasyTPPSequence]:
    split_path = resolve_easytpp_split_path(data_root, dataset_name, split)
    if not split_path.is_file():
        raise FileNotFoundError(f"EasyTPP split file does not exist: {split_path}")

    with split_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    sequences: list[EasyTPPSequence] = []
    normalized_split = normalize_easytpp_split(split)
    for item in payload:
        if len(item["time_since_start"]) == 0:
            continue
        sequence = EasyTPPSequence(
            dataset_name=dataset_name,
            split=normalized_split,
            seq_idx=int(item["seq_idx"]),
            dim_process=int(item["dim_process"]),
            time_since_start=np.asarray(item["time_since_start"], dtype=np.float64),
            time_since_last_event=np.asarray(item["time_since_last_event"], dtype=np.float64),
            type_event=np.asarray(item["type_event"], dtype=np.int64),
        )
        sequence.validate()
        sequences.append(sequence)

    if not sequences:
        raise ValueError(f"EasyTPP split {split_path} did not contain any sequences.")

    dim_process = sequences[0].dim_process
    if any(sequence.dim_process != dim_process for sequence in sequences):
        raise ValueError(f"EasyTPP split {split_path} has inconsistent dim_process values.")
    return sequences


def load_easytpp_dataset_info(
    dataset_name: str,
    *,
    data_root: str | Path = DEFAULT_EASYTPP_DATA_ROOT,
) -> EasyTPPDatasetInfo:
    split_counts: dict[str, int] = {}
    max_sequence_length = 0
    num_event_types: int | None = None
    for split in ("train", "dev", "test"):
        sequences = load_easytpp_split(dataset_name, split=split, data_root=data_root)
        split_counts[split] = len(sequences)
        max_sequence_length = max(max_sequence_length, *(sequence.seq_len for sequence in sequences))
        split_num_event_types = sequences[0].dim_process
        if num_event_types is None:
            num_event_types = split_num_event_types
        elif num_event_types != split_num_event_types:
            raise ValueError(f"{dataset_name} has inconsistent num_event_types across splits.")

    if num_event_types is None:
        raise ValueError(f"Unable to determine num_event_types for dataset {dataset_name}.")

    return EasyTPPDatasetInfo(
        dataset_name=dataset_name,
        num_event_types=num_event_types,
        split_counts=split_counts,
        max_sequence_length=max_sequence_length,
    )


def encode_delta_t_values(
    delta_t_seconds: np.ndarray | Sequence[float],
    *,
    delta_t_encoding: str,
) -> np.ndarray:
    normalized_encoding = normalize_delta_t_encoding(delta_t_encoding)
    values = np.asarray(delta_t_seconds, dtype=np.float32)
    if normalized_encoding == "raw":
        return values.astype(np.float32, copy=False)
    return np.log1p(values, dtype=np.float32)


def decode_delta_t_values(
    encoded_delta_t_values: np.ndarray | Sequence[float],
    *,
    delta_t_encoding: str,
) -> np.ndarray:
    normalized_encoding = normalize_delta_t_encoding(delta_t_encoding)
    values = np.asarray(encoded_delta_t_values, dtype=np.float32)
    if normalized_encoding == "raw":
        return np.maximum(values, np.float32(0.0))
    return np.maximum(np.expm1(values), np.float32(0.0))


def fit_event_type_encoding(
    sequences: Sequence[EasyTPPSequence],
    *,
    event_type_encoding: str,
    num_event_types: int | None = None,
) -> EventTypeEncodingState:
    encoding = normalize_event_type_encoding(event_type_encoding)
    inferred_num_event_types = num_event_types
    if inferred_num_event_types is None:
        if not sequences:
            raise ValueError("Cannot infer num_event_types from an empty sequence set.")
        inferred_num_event_types = sequences[0].dim_process

    if encoding == "one_hot":
        mapping = {event_id: event_id for event_id in range(inferred_num_event_types)}
        return EventTypeEncodingState(
            encoding=encoding,
            num_event_types=inferred_num_event_types,
            original_to_encoded=mapping,
            encoded_to_original=mapping,
        )

    counts = np.zeros(inferred_num_event_types, dtype=np.int64)
    for sequence in sequences:
        sequence_counts = np.bincount(sequence.type_event, minlength=inferred_num_event_types)
        counts += sequence_counts.astype(np.int64, copy=False)

    order = sorted(range(inferred_num_event_types), key=lambda event_id: (-counts[event_id], event_id))
    original_to_encoded = {event_id: rank for rank, event_id in enumerate(order)}
    encoded_to_original = {rank: event_id for event_id, rank in original_to_encoded.items()}
    return EventTypeEncodingState(
        encoding=encoding,
        num_event_types=inferred_num_event_types,
        original_to_encoded=original_to_encoded,
        encoded_to_original=encoded_to_original,
    )


def encode_event_type_id(
    event_type_id: int,
    *,
    event_type_encoding_state: EventTypeEncodingState,
) -> int:
    try:
        return int(event_type_encoding_state.original_to_encoded[int(event_type_id)])
    except KeyError as exc:
        raise ValueError(f"Unknown event type id {event_type_id}") from exc


def encode_event_type_history(
    event_type_ids: np.ndarray | Sequence[int],
    *,
    event_type_encoding_state: EventTypeEncodingState,
) -> np.ndarray:
    ids = np.asarray(event_type_ids, dtype=np.int64)
    if event_type_encoding_state.encoding == "freq_rank":
        encoded = np.asarray(
            [
                encode_event_type_id(
                    int(event_id),
                    event_type_encoding_state=event_type_encoding_state,
                )
                for event_id in ids
            ],
            dtype=np.float32,
        )
        return encoded[:, None]

    encoded = np.zeros((ids.shape[0], event_type_encoding_state.num_event_types), dtype=np.float32)
    if ids.size:
        encoded[np.arange(ids.shape[0]), ids] = 1.0
    return encoded


def decode_event_type_predictions(
    prediction_channels: np.ndarray,
    *,
    event_type_encoding_state: EventTypeEncodingState,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.asarray(prediction_channels, dtype=np.float32)
    if predictions.ndim == 0:
        predictions = predictions.reshape(1)

    if event_type_encoding_state.encoding == "freq_rank":
        encoded_ids = np.rint(predictions.reshape(-1)).astype(np.int64, copy=False)
        encoded_ids = np.clip(encoded_ids, 0, event_type_encoding_state.num_event_types - 1)
        original_ids = np.asarray(
            [event_type_encoding_state.encoded_to_original[int(encoded_id)] for encoded_id in encoded_ids],
            dtype=np.int64,
        )
        return original_ids, encoded_ids

    if predictions.ndim == 1:
        predictions = predictions[None, :]
    encoded_ids = np.argmax(predictions, axis=1).astype(np.int64, copy=False)
    return encoded_ids, encoded_ids.copy()


def build_joint_metric_archive(
    *,
    target_delta_seconds: np.ndarray,
    prediction_delta_seconds: np.ndarray,
    target_event_type_id: np.ndarray,
    prediction_event_type_id: np.ndarray,
) -> dict[str, np.ndarray]:
    target_delta = np.asarray(target_delta_seconds, dtype=np.float32)
    prediction_delta = np.asarray(prediction_delta_seconds, dtype=np.float32)
    target_type = np.asarray(target_event_type_id, dtype=np.int64)
    prediction_type = np.asarray(prediction_event_type_id, dtype=np.int64)

    delta_error = (prediction_delta - target_delta).astype(np.float32, copy=False)
    type_correct = (prediction_type == target_type).astype(np.float32, copy=False)
    type_error = 1.0 - type_correct

    return {
        "next_event_time_mae": np.abs(delta_error).astype(np.float32, copy=False),
        "next_event_time_mse": np.square(delta_error).astype(np.float32, copy=False),
        "next_event_time_rmse": np.abs(delta_error).astype(np.float32, copy=False),
        "next_event_type_accuracy": type_correct,
        "next_event_type_error_rate": type_error.astype(np.float32, copy=False),
    }


def summarize_joint_metric_archive(
    metric_archive: dict[str, np.ndarray],
    *,
    base_fields: dict[str, Any],
) -> dict[str, Any]:
    summary = dict(base_fields)
    time_mse = float(np.nanmean(metric_archive["next_event_time_mse"]))
    summary["next_event_time_mae"] = float(np.nanmean(metric_archive["next_event_time_mae"]))
    summary["next_event_time_mse"] = time_mse
    summary["next_event_time_rmse"] = float(np.sqrt(time_mse))
    summary["next_event_type_accuracy"] = float(np.nanmean(metric_archive["next_event_type_accuracy"]))
    summary["next_event_type_error_rate"] = float(
        np.nanmean(metric_archive["next_event_type_error_rate"])
    )
    return summary


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def save_npz(path: Path, payload: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def merge_summary_rows(
    summary_path: Path,
    new_rows: pd.DataFrame,
    *,
    key_columns: Sequence[str],
) -> pd.DataFrame:
    if summary_path.exists():
        existing = pd.read_csv(summary_path)
        merged = pd.concat([existing, new_rows], ignore_index=True, sort=False)
        merged = merged.drop_duplicates(subset=list(key_columns), keep="last")
        return merged.sort_values(list(key_columns)).reset_index(drop=True)
    return new_rows.sort_values(list(key_columns)).reset_index(drop=True)


__all__ = [
    "DEFAULT_EASYTPP_DATA_ROOT",
    "DELTA_T_ENCODINGS",
    "EASYTPP_EVENT_TYPE_ENCODINGS",
    "EasyTPPDatasetInfo",
    "EasyTPPSequence",
    "EasyTPPTSFMNextEventDataset",
    "EventTypeEncodingState",
    "build_joint_metric_archive",
    "decode_delta_t_values",
    "decode_event_type_predictions",
    "encode_delta_t_values",
    "encode_event_type_history",
    "encode_event_type_id",
    "fit_event_type_encoding",
    "list_easytpp_datasets",
    "load_easytpp_dataset_info",
    "load_easytpp_split",
    "merge_summary_rows",
    "normalize_easytpp_split",
    "normalize_delta_t_encoding",
    "normalize_event_type_encoding",
    "resolve_easytpp_split_path",
    "save_json",
    "save_npz",
    "summarize_joint_metric_archive",
]
