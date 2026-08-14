#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tsfms.model_registry import TIME_IMM_REGULAR_OUTPUT_BUDGETS, TSFM_MODEL_NAMES


ROOT = Path(__file__).resolve().parent
EPSILON = 1e-6
VALUE_STD_FLOOR = 1e-6
DOC_FAMILIES = ("imm_tsfm", "easytpp_tsfm")
RAW_TIMEIMM_METRIC_COLUMNS = [
    "next_event_value_mae",
    "next_event_value_mse",
    "next_event_value_rmse",
    "next_event_time_mae",
    "next_event_time_mse",
    "next_event_time_rmse",
]
NORMALIZED_TIMEIMM_METRIC_COLUMNS = [
    "next_event_value_mae_normalized",
    "next_event_value_mse_normalized",
    "next_event_value_rmse_normalized",
    "next_event_time_mae_relative",
    "next_event_time_mse_relative",
    "next_event_time_rmse_relative",
]


@dataclass
class TimeIMMNormalizationStats:
    value_std: np.ndarray


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export experiment results to "
            "docs/<family>/<dataset>_<split>.csv."
        )
    )
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--docs-root", default=str(ROOT / "docs"))
    parser.add_argument(
        "--time-imm-data-root",
        default=str(ROOT / "data" / "Time-IMM"),
        help="Time-IMM data root used to compute normalized Time-IMM metrics.",
    )
    return parser.parse_args()


def _dataset_slug(name: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    slug = re.sub(r"_+", "_", slug)
    return slug.strip("_")


def _read_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _filter_supported_tsfms(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    if "model" not in frame.columns:
        raise ValueError("TSFM summary is missing the required 'model' column.")
    return frame[frame["model"].isin(TSFM_MODEL_NAMES)].reset_index(drop=True)


def _filter_supported_time_imm_tsfms(frame: pd.DataFrame) -> pd.DataFrame:
    out = _filter_supported_tsfms(frame)
    if out.empty:
        return out
    if "mode" not in out.columns:
        raise ValueError("Time-IMM TSFM summary is missing the required 'mode' column.")
    if "max_prediction_steps" not in out.columns:
        out["max_prediction_steps"] = pd.NA
    budgets = pd.to_numeric(out["max_prediction_steps"], errors="coerce")
    keep = out["mode"].eq("irregular") | budgets.isin(TIME_IMM_REGULAR_OUTPUT_BUDGETS)
    return out.loc[keep].reset_index(drop=True)


def _write_csv(frame: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.15g", na_rep="")
    return len(frame)


def _clean_docs(docs_root: Path) -> None:
    docs_root.mkdir(parents=True, exist_ok=True)
    for family in DOC_FAMILIES:
        family_root = docs_root / family
        if family_root.exists():
            shutil.rmtree(family_root)
        family_root.mkdir(parents=True, exist_ok=True)
    manifest = docs_root / "manifest.csv"
    if manifest.exists():
        manifest.unlink()


def _write_family_split_files(frame: pd.DataFrame, docs_root: Path, family: str) -> None:
    if frame.empty or "dataset_name" not in frame.columns or "split" not in frame.columns:
        return
    for (dataset_name, split), part in frame.groupby(["dataset_name", "split"], sort=False):
        filename = f"{_dataset_slug(dataset_name)}_{split}.csv"
        _write_csv(part.reset_index(drop=True), docs_root / family / filename)


def _finite_mean(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(finite.mean())


def _aggregate_mae_mse(mae_values: np.ndarray, mse_values: np.ndarray) -> tuple[float, float, float]:
    mae = _finite_mean(mae_values)
    mse = _finite_mean(mse_values)
    rmse = math.sqrt(mse) if math.isfinite(mse) else float("nan")
    return mae, mse, rmse


def _compute_time_imm_series_normalization_stats(
    dataset_name: str,
    series_name: str,
    data_root: Path,
) -> TimeIMMNormalizationStats:
    series_path = data_root / dataset_name / "processed" / series_name / "time_series.csv"
    if not series_path.exists():
        raise FileNotFoundError(f"Missing Time-IMM series file: {series_path}")
    frame = pd.read_csv(series_path)
    value_columns = [column for column in frame.columns if column not in {"date_time", "record_id"}]
    if not value_columns:
        raise ValueError(f"No value columns found in {series_path}")
    features = frame[value_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    finite = np.isfinite(features)
    safe_values = np.where(finite, features, 0.0)
    counts = np.clip(finite.sum(axis=0), a_min=1, a_max=None).astype(np.float64, copy=False)
    value_mean = safe_values.sum(axis=0, dtype=np.float64) / counts
    centered = np.where(finite, features - value_mean, 0.0)
    value_variance = np.square(centered).sum(axis=0) / counts
    value_std = np.maximum(np.sqrt(value_variance), VALUE_STD_FLOOR)
    return TimeIMMNormalizationStats(value_std=np.ascontiguousarray(value_std, dtype=np.float64))


def _apply_feature_mask(values: np.ndarray, feature_mask: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if feature_mask is None:
        return arr
    mask = np.asarray(feature_mask, dtype=bool)
    if mask.ndim != 1 or arr.ndim == 0 or arr.shape[-1] != mask.shape[0]:
        return arr
    arr = arr.copy()
    arr[..., mask] = np.nan
    return arr


def _load_prediction_value_arrays(
    prediction_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    if not prediction_path.exists():
        return None
    with np.load(prediction_path, allow_pickle=True) as data:
        if "prediction_value" in data.files and "target_value" in data.files:
            mask = np.asarray(data["target_value_mask"], dtype=bool) if "target_value_mask" in data.files else None
            return (
                np.asarray(data["prediction_value"], dtype=np.float64),
                np.asarray(data["target_value"], dtype=np.float64),
                mask,
            )
        if "prediction_value_final" in data.files and "target_value_final" in data.files:
            return (
                np.asarray(data["prediction_value_final"], dtype=np.float64),
                np.asarray(data["target_value_final"], dtype=np.float64),
                None,
            )
    return None


def _normalized_imm_value_metrics(prediction_path: Path, value_std: np.ndarray) -> tuple[float, float, float]:
    arrays = _load_prediction_value_arrays(prediction_path)
    if arrays is None:
        return float("nan"), float("nan"), float("nan")

    prediction, target, mask = arrays
    std = np.asarray(value_std, dtype=np.float64)
    if prediction.shape[-1] != std.shape[0]:
        raise ValueError(
            f"Prediction feature dimension {prediction.shape[-1]} does not match normalization stats length {std.shape[0]} for {prediction_path}."
        )

    error = (prediction - target) / std
    if mask is not None:
        error = np.where(mask, error, np.nan)
    floor_mask = std <= VALUE_STD_FLOOR
    if np.any(floor_mask):
        error = _apply_feature_mask(error, floor_mask)
    return _aggregate_mae_mse(np.abs(error), np.square(error))


def _relative_time_metrics(prediction_path: Path) -> tuple[float, float, float]:
    if not prediction_path.exists():
        return float("nan"), float("nan"), float("nan")
    with np.load(prediction_path, allow_pickle=True) as data:
        if "prediction_delta_seconds" not in data.files or "target_delta_seconds" not in data.files:
            return float("nan"), float("nan"), float("nan")
        prediction = np.asarray(data["prediction_delta_seconds"], dtype=np.float64)
        target = np.asarray(data["target_delta_seconds"], dtype=np.float64)
        finite_target = target[np.isfinite(target)]
        if finite_target.size == 0:
            return float("nan"), float("nan"), float("nan")
        denom = max(float(np.nanmedian(np.abs(finite_target))), EPSILON)
        valid = np.isfinite(prediction) & np.isfinite(target)
        if not np.any(valid):
            return float("nan"), float("nan"), float("nan")
        rel_error = (prediction[valid] - target[valid]) / denom
        mae = float(np.mean(np.abs(rel_error)))
        mse = float(np.mean(np.square(rel_error)))
        return mae, mse, math.sqrt(mse)


def _get_time_imm_stats(
    stats_cache: dict[tuple[str, str], TimeIMMNormalizationStats],
    data_root: Path,
    dataset_name: str,
    series_name: str,
) -> TimeIMMNormalizationStats:
    key = (dataset_name, series_name)
    if key not in stats_cache:
        stats_cache[key] = _compute_time_imm_series_normalization_stats(
            dataset_name,
            series_name,
            data_root=data_root,
        )
    return stats_cache[key]


def _imm_tsfm_prediction_path(results_root: Path, row: pd.Series) -> Path:
    base = results_root / str(row["dataset_name"]) / str(row["series_name"]) / str(row["mode"])
    if str(row["mode"]) == "irregular":
        base = base / str(row["delta_t_encoding"])
    else:
        base = base / f"steps{int(row['max_prediction_steps'])}"
    return base / str(row["model"]) / f"prediction_{row['split']}.npz"


def _with_normalized_timeimm_metrics(
    summary: pd.DataFrame,
    *,
    results_root: Path,
    time_imm_data_root: Path,
    prediction_path_for_row,
) -> pd.DataFrame:
    if summary.empty:
        return summary.copy()

    out = summary.drop(columns=RAW_TIMEIMM_METRIC_COLUMNS + NORMALIZED_TIMEIMM_METRIC_COLUMNS, errors="ignore").copy()
    stats_cache: dict[tuple[str, str], TimeIMMNormalizationStats] = {}
    metric_rows: list[dict[str, float]] = []
    for _, row in summary.iterrows():
        prediction_path = prediction_path_for_row(results_root, row)
        if prediction_path.exists():
            stats = _get_time_imm_stats(
                stats_cache,
                time_imm_data_root,
                str(row["dataset_name"]),
                str(row["series_name"]),
            )
            value_mae, value_mse, value_rmse = _normalized_imm_value_metrics(prediction_path, stats.value_std)
        else:
            value_mae = value_mse = value_rmse = float("nan")
        time_mae, time_mse, time_rmse = _relative_time_metrics(prediction_path)
        metric_rows.append(
            {
                "next_event_value_mae_normalized": value_mae,
                "next_event_value_mse_normalized": value_mse,
                "next_event_value_rmse_normalized": value_rmse,
                "next_event_time_mae_relative": time_mae,
                "next_event_time_mse_relative": time_mse,
                "next_event_time_rmse_relative": time_rmse,
            }
        )
    return pd.concat([out.reset_index(drop=True), pd.DataFrame(metric_rows)], axis=1)


def run_export_docs(args: argparse.Namespace) -> None:
    results_root = Path(args.results_root).expanduser().resolve()
    docs_root = Path(args.docs_root).expanduser().resolve()
    time_imm_data_root = Path(args.time_imm_data_root).expanduser().resolve()
    imm_tsfm_root = results_root / "imm_tsfm"
    tpp_tsfm_root = results_root / "tpp" / "tsfm"

    _clean_docs(docs_root)
    _write_family_split_files(
        _with_normalized_timeimm_metrics(
            _filter_supported_time_imm_tsfms(_read_summary(imm_tsfm_root / "summary.csv")),
            results_root=imm_tsfm_root,
            time_imm_data_root=time_imm_data_root,
            prediction_path_for_row=_imm_tsfm_prediction_path,
        ),
        docs_root,
        "imm_tsfm",
    )
    _write_family_split_files(
        _filter_supported_tsfms(_read_summary(tpp_tsfm_root / "summary.csv")),
        docs_root,
        "easytpp_tsfm",
    )


def main() -> None:
    run_export_docs(_parse_args())


if __name__ == "__main__":
    main()
