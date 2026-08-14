from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from engine.data_io.easy_tpp import (
    DEFAULT_EASYTPP_DATA_ROOT,
    EasyTPPTSFMNextEventDataset,
    build_joint_metric_archive,
    decode_delta_t_values,
    decode_event_type_predictions,
    fit_event_type_encoding,
    list_easytpp_datasets,
    load_easytpp_dataset_info,
    load_easytpp_split,
    merge_summary_rows,
    normalize_event_type_encoding,
    save_json,
    save_npz,
    summarize_joint_metric_archive,
)
from tsfms.model_registry import (
    EASYTPP_DELTA_T_ENCODINGS,
    EASYTPP_EVENT_TYPE_ENCODINGS,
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
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "tpp" / "tsfm"


@dataclass(frozen=True)
class TSFMModelSpec:
    name: str
    forecaster_cls: type
    model_path: Path
    context_limit: int
    prediction_key: str
    uses_device: bool
    reserve_horizon_from_context_limit: bool = False


FORECASTER_CLASSES = {
    "chronos_2": ChronosForecaster,
    "ctsm": CTSMForecaster,
    "timesfm_2_5": TimesFMForecaster,
    "toto": TotoForecaster,
    "toto2": Toto2Forecaster,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot TSFM experiments on EasyTPP.")
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_EASYTPP_DATA_ROOT),
        help="Path to the EasyTPP dataset root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Directory to store EasyTPP TSFM outputs.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset name to include. Repeat to include multiple EasyTPP datasets.",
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
        help="EasyTPP split to evaluate. validation maps to dev.json. Defaults to test.",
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


def _resolve_model_specs(args: argparse.Namespace) -> dict[str, TSFMModelSpec]:
    models_dir = Path(args.models_dir).expanduser().resolve()
    selected_models = args.models or list(TSFM_MODEL_NAMES)
    resolved: dict[str, TSFMModelSpec] = {}
    for name in selected_models:
        definition = TSFM_REGISTRY[name]
        resolved[name] = TSFMModelSpec(
            name=definition.name,
            forecaster_cls=FORECASTER_CLASSES[name],
            model_path=models_dir / definition.snapshot_directory_name,
            context_limit=definition.context_limit,
            prediction_key=definition.prediction_key,
            uses_device=definition.uses_device,
        )
    return resolved


def _build_forecaster(spec: TSFMModelSpec, args: argparse.Namespace):
    kwargs: dict[str, Any] = {"quantile_levels": TSFM_QUANTILE_LEVELS}
    if spec.uses_device:
        kwargs["device"] = args.device
    if spec.name == "timesfm_2_5":
        kwargs["max_context"] = spec.context_limit + 1
        kwargs["max_horizon"] = 1
        kwargs["per_core_batch_size"] = TIMESFM_PER_CORE_BATCH_SIZE
    if spec.name == "toto":
        kwargs["num_samples"] = TOTO_NUM_SAMPLES
    if spec.name == "toto2":
        kwargs["decode_block_size"] = TOTO2_DECODE_BLOCK_SIZE
        kwargs["torch_dtype"] = TOTO2_TORCH_DTYPE
    return spec.forecaster_cls(spec.model_path, **kwargs)


def _effective_sample_batch_size(requested_batch_size: int, x_channel_count: int) -> int:
    if requested_batch_size < 1:
        raise ValueError(f"requested_batch_size must be positive, got {requested_batch_size}")
    if x_channel_count < 1:
        raise ValueError(f"x_channel_count must be positive, got {x_channel_count}")
    return max(1, requested_batch_size // x_channel_count)


def _select_prediction_array(result: dict[str, np.ndarray], spec: TSFMModelSpec) -> np.ndarray:
    if spec.prediction_key in result:
        return np.asarray(result[spec.prediction_key], dtype=np.float32)
    if "predictions_mean" in result:
        return np.asarray(result["predictions_mean"], dtype=np.float32)
    if "quantile_0_5" in result:
        return np.asarray(result["quantile_0_5"], dtype=np.float32)
    raise KeyError(f"No supported prediction key found in TSFM result keys: {sorted(result)}")


def _context_with_limit(
    history: np.ndarray,
    *,
    context_limit: int,
    reserve_horizon: int = 0,
) -> np.ndarray:
    array = np.asarray(history, dtype=np.float32)
    effective_context_limit = max(1, int(context_limit) - max(int(reserve_horizon), 0))
    if array.shape[1] > effective_context_limit:
        array = array[:, -effective_context_limit:]
    return np.ascontiguousarray(array)


def _evaluate_zero_shot_tsfm(
    forecaster,
    spec: TSFMModelSpec,
    dataset: EasyTPPTSFMNextEventDataset,
    *,
    batch_size: int,
    delta_t_encoding: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    seq_idx: list[int] = []
    target_index: list[int] = []
    context_length_raw: list[int] = []
    context_length_used: list[int] = []
    last_history_time_since_start_seconds: list[float] = []
    target_time_since_start_seconds: list[float] = []
    prediction_delta_seconds: list[float] = []
    target_delta_seconds: list[float] = []
    prediction_event_type_id: list[int] = []
    target_event_type_id: list[int] = []
    prediction_event_type_encoded_id: list[int] = []
    target_event_type_encoded_id: list[int] = []

    for start in range(0, len(dataset), batch_size):
        items = [dataset[index] for index in range(start, min(len(dataset), start + batch_size))]
        reserve_horizon = 1 if spec.reserve_horizon_from_context_limit else 0
        contexts = [
            _context_with_limit(
                item["x"],
                context_limit=spec.context_limit,
                reserve_horizon=reserve_horizon,
            )
            for item in items
        ]
        prediction = _select_prediction_array(forecaster.forecast(contexts, 1), spec)
        prediction_delta_encoded = prediction[:, 0, 0]
        prediction_delta_batch = decode_delta_t_values(
            prediction_delta_encoded,
            delta_t_encoding=delta_t_encoding,
        )
        prediction_type_batch, prediction_type_encoded_batch = decode_event_type_predictions(
            prediction[:, 1:, 0],
            event_type_encoding_state=dataset.event_type_encoding_state,
        )

        for batch_index, item in enumerate(items):
            seq_idx.append(int(item["seq_idx"]))
            target_index.append(int(item["target_index"]))
            context_length_raw.append(int(item["context_length_raw"]))
            context_length_used.append(int(contexts[batch_index].shape[1]))
            last_history_time_since_start_seconds.append(
                float(item["last_history_time_since_start_seconds"])
            )
            target_time_since_start_seconds.append(float(item["target_time_since_start_seconds"]))
            prediction_delta_seconds.append(float(prediction_delta_batch[batch_index]))
            target_delta_seconds.append(float(item["target_delta_seconds"]))
            prediction_event_type_id.append(int(prediction_type_batch[batch_index]))
            target_event_type_id.append(int(item["target_event_type_id"]))
            prediction_event_type_encoded_id.append(int(prediction_type_encoded_batch[batch_index]))
            target_event_type_encoded_id.append(int(item["target_event_type_encoded_id"]))

    prediction_archive = {
        "x_feature_names": np.asarray(dataset.x_feature_names, dtype=str),
        "seq_idx": np.asarray(seq_idx, dtype=np.int64),
        "target_index": np.asarray(target_index, dtype=np.int64),
        "context_length_raw": np.asarray(context_length_raw, dtype=np.int64),
        "context_length_used": np.asarray(context_length_used, dtype=np.int64),
        "last_history_time_since_start_seconds": np.asarray(
            last_history_time_since_start_seconds,
            dtype=np.float32,
        ),
        "target_time_since_start_seconds": np.asarray(
            target_time_since_start_seconds,
            dtype=np.float32,
        ),
        "prediction_delta_seconds": np.asarray(prediction_delta_seconds, dtype=np.float32),
        "target_delta_seconds": np.asarray(target_delta_seconds, dtype=np.float32),
        "prediction_event_type_id": np.asarray(prediction_event_type_id, dtype=np.int64),
        "target_event_type_id": np.asarray(target_event_type_id, dtype=np.int64),
        "prediction_event_type_encoded_id": np.asarray(
            prediction_event_type_encoded_id,
            dtype=np.int64,
        ),
        "target_event_type_encoded_id": np.asarray(target_event_type_encoded_id, dtype=np.int64),
    }
    metric_archive = build_joint_metric_archive(
        target_delta_seconds=prediction_archive["target_delta_seconds"],
        prediction_delta_seconds=prediction_archive["prediction_delta_seconds"],
        target_event_type_id=prediction_archive["target_event_type_id"],
        prediction_event_type_id=prediction_archive["prediction_event_type_id"],
    )
    return prediction_archive, metric_archive


def _build_summary_row(
    *,
    dataset_name: str,
    split: str,
    model_name: str,
    delta_t_encoding: str,
    event_type_encoding: str,
    spec: TSFMModelSpec,
    batch_size_requested: int,
    batch_size_effective: int,
    x_channel_count: int,
    n_samples: int,
    metric_archive: dict[str, np.ndarray],
) -> dict[str, Any]:
    return summarize_joint_metric_archive(
        metric_archive,
        base_fields={
            "dataset_name": dataset_name,
            "split": split,
            "model_family": "tsfm",
            "model": model_name,
            "delta_t_encoding": delta_t_encoding,
            "event_type_encoding": event_type_encoding,
            "context_limit": spec.context_limit,
            "prediction_key": spec.prediction_key,
            "batch_size_requested": batch_size_requested,
            "batch_size_effective": batch_size_effective,
            "x_channel_count": x_channel_count,
            "n_samples": n_samples,
        },
    )


def run_tpp_experiment(args: argparse.Namespace) -> pd.DataFrame:
    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_names = list_easytpp_datasets(data_root, datasets=args.datasets)
    if not dataset_names:
        raise ValueError("No EasyTPP datasets matched the requested filters.")

    delta_t_encodings = EASYTPP_DELTA_T_ENCODINGS
    event_type_encodings = [
        normalize_event_type_encoding(value)
        for value in EASYTPP_EVENT_TYPE_ENCODINGS
    ]
    model_specs = _resolve_model_specs(args)

    summary_rows: list[dict[str, Any]] = []
    summary_path = output_root / "summary.csv"
    for dataset_name in dataset_names:
        print(f"[tpp-tsfm] dataset={dataset_name} start", flush=True)
        dataset_info = load_easytpp_dataset_info(dataset_name, data_root=data_root)
        train_sequences = load_easytpp_split(dataset_name, split="train", data_root=data_root)

        for delta_t_encoding in delta_t_encodings:
            for event_type_encoding in event_type_encodings:
                print(
                    "[tpp-tsfm] dataset=%s delta_t=%s event_type=%s prepare"
                    % (dataset_name, delta_t_encoding, event_type_encoding),
                    flush=True,
                )
                event_type_state = fit_event_type_encoding(
                    train_sequences,
                    event_type_encoding=event_type_encoding,
                    num_event_types=dataset_info.num_event_types,
                )
                dataset = EasyTPPTSFMNextEventDataset(
                    dataset_name=dataset_name,
                    split=args.split,
                    data_root=data_root,
                    delta_t_encoding=delta_t_encoding,
                    event_type_encoding_state=event_type_state,
                )
                if len(dataset) == 0:
                    continue

                x_channel_count = len(dataset.x_feature_names)
                batch_size_effective = _effective_sample_batch_size(
                    args.batch_size,
                    x_channel_count,
                )

                for model_name, spec in model_specs.items():
                    started_at = time.time()
                    print(
                        "[tpp-tsfm] dataset=%s delta_t=%s event_type=%s model=%s start"
                        % (dataset_name, delta_t_encoding, event_type_encoding, model_name),
                        flush=True,
                    )
                    result_dir = (
                        output_root
                        / dataset_name
                        / delta_t_encoding
                        / event_type_encoding
                        / model_name
                    )
                    prediction_path = result_dir / f"prediction_{args.split}.npz"
                    metrics_path = result_dir / f"metrics_{args.split}.npz"
                    config_path = result_dir / "config.json"

                    if prediction_path.exists() and metrics_path.exists() and not args.overwrite:
                        metric_archive = dict(np.load(metrics_path))
                        summary_rows.append(
                            _build_summary_row(
                                dataset_name=dataset_name,
                                split=args.split,
                                model_name=model_name,
                                delta_t_encoding=delta_t_encoding,
                                event_type_encoding=event_type_encoding,
                                spec=spec,
                                batch_size_requested=args.batch_size,
                                batch_size_effective=batch_size_effective,
                                x_channel_count=x_channel_count,
                                n_samples=len(dataset),
                                metric_archive=metric_archive,
                            )
                        )
                        print(
                            "[tpp-tsfm] dataset=%s delta_t=%s event_type=%s model=%s cached elapsed=%.1fs"
                            % (
                                dataset_name,
                                delta_t_encoding,
                                event_type_encoding,
                                model_name,
                                time.time() - started_at,
                            ),
                            flush=True,
                        )
                        continue

                    try:
                        forecaster = _build_forecaster(spec, args)
                        prediction_archive, metric_archive = _evaluate_zero_shot_tsfm(
                            forecaster,
                            spec,
                            dataset,
                            batch_size=batch_size_effective,
                            delta_t_encoding=delta_t_encoding,
                        )
                        save_npz(prediction_path, prediction_archive)
                        save_npz(metrics_path, metric_archive)
                        save_json(
                            config_path,
                            {
                                "dataset_name": dataset_name,
                                "split": args.split,
                                "model_family": "tsfm",
                                "model": model_name,
                                "model_path": str(spec.model_path),
                                "delta_t_encoding": delta_t_encoding,
                                "event_type_encoding": event_type_encoding,
                                "num_event_types": dataset_info.num_event_types,
                                "context_limit": spec.context_limit,
                                "prediction_key": spec.prediction_key,
                                "batch_size_requested": args.batch_size,
                                "batch_size_effective": batch_size_effective,
                                "x_channel_count": x_channel_count,
                                "n_samples": len(dataset),
                            },
                        )
                        summary_rows.append(
                            _build_summary_row(
                                dataset_name=dataset_name,
                                split=args.split,
                                model_name=model_name,
                                delta_t_encoding=delta_t_encoding,
                                event_type_encoding=event_type_encoding,
                                spec=spec,
                                batch_size_requested=args.batch_size,
                                batch_size_effective=batch_size_effective,
                                x_channel_count=x_channel_count,
                                n_samples=len(dataset),
                                metric_archive=metric_archive,
                            )
                        )
                        print(
                            "[tpp-tsfm] dataset=%s delta_t=%s event_type=%s model=%s done elapsed=%.1fs"
                            % (
                                dataset_name,
                                delta_t_encoding,
                                event_type_encoding,
                                model_name,
                                time.time() - started_at,
                            ),
                            flush=True,
                        )
                        del forecaster
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as exc:
                        save_json(
                            result_dir / "failure.json",
                            {
                                "dataset_name": dataset_name,
                                "split": args.split,
                                "model_family": "tsfm",
                                "model": model_name,
                                "delta_t_encoding": delta_t_encoding,
                                "event_type_encoding": event_type_encoding,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                        print(
                            "[tpp-tsfm] dataset=%s delta_t=%s event_type=%s model=%s failed error=%s"
                            % (
                                dataset_name,
                                delta_t_encoding,
                                event_type_encoding,
                                model_name,
                                exc,
                            ),
                            flush=True,
                        )
                        if args.fail_fast:
                            raise

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not summary_rows:
        raise RuntimeError("No EasyTPP TSFM summary rows were produced.")

    summary_df = merge_summary_rows(
        summary_path,
        pd.DataFrame(summary_rows),
        key_columns=[
            "dataset_name",
            "split",
            "model_family",
            "model",
            "delta_t_encoding",
            "event_type_encoding",
        ],
    )
    summary_df.to_csv(summary_path, index=False)
    return summary_df


def main() -> None:
    args = _parse_args()
    run_tpp_experiment(args)


if __name__ == "__main__":
    main()
