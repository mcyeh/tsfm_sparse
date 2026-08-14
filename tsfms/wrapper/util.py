from __future__ import annotations

from pathlib import Path

import numpy as np

REQUESTED_QUANTILES = [
    0.01,
    0.05,
    0.1,
    0.2,
    0.25,
    0.3,
    0.4,
    0.6,
    0.7,
    0.75,
    0.8,
    0.9,
    0.95,
    0.99,
]


def normalize_quantile_levels(
    quantile_levels: list[float] | tuple[float, ...] | None,
    *,
    default: list[float] | tuple[float, ...] = REQUESTED_QUANTILES,
) -> list[float]:
    levels = list(default if quantile_levels is None else quantile_levels)
    normalized = sorted({float(level) for level in levels})
    if any(level <= 0.0 or level >= 1.0 for level in normalized):
        raise ValueError(f"quantile levels must lie strictly between 0 and 1, got {normalized}")
    return normalized


def quantile_key(level: float) -> str:
    text = f"{level:.2f}".rstrip("0").rstrip(".")
    return f"quantile_{text.replace('.', '_')}"


def as_context_list(context) -> tuple[list[np.ndarray], int, int]:
    message = (
        "context must be a non-empty list of 2D numpy arrays "
        "with shape (n_dim, context_len_i)"
    )

    if not isinstance(context, list):
        raise ValueError(message)
    if len(context) == 0:
        raise ValueError(message)

    contexts: list[np.ndarray] = []
    expected_n_dim: int | None = None
    for idx, item in enumerate(context):
        if not isinstance(item, np.ndarray):
            raise ValueError(
                f"context[{idx}] must be a 2D numpy array with shape "
                f"(n_dim, context_len_i)"
            )
        arr = np.asarray(item, dtype=float)
        if arr.ndim != 2:
            raise ValueError(
                f"context[{idx}] must be a 2D numpy array with shape "
                f"(n_dim, context_len_i), got shape {arr.shape}"
            )
        if any(size <= 0 for size in arr.shape):
            raise ValueError(f"context[{idx}] must be non-empty, got shape {arr.shape}")

        item_n_dim, _context_len = arr.shape
        if expected_n_dim is None:
            expected_n_dim = item_n_dim
        elif item_n_dim != expected_n_dim:
            raise ValueError(
                f"all context items must have the same n_dim, got {item_n_dim} at index {idx} "
                f"and {expected_n_dim} at index 0"
            )
        contexts.append(arr)

    if expected_n_dim is None:
        raise ValueError(message)

    return contexts, len(contexts), expected_n_dim


def as_optional_mask_list(
    mask,
    *,
    context: list[np.ndarray],
) -> list[np.ndarray] | None:
    if mask is None:
        return None

    contexts, batch_size, n_dim = as_context_list(context)
    mask_list, mask_batch_size, mask_n_dim = as_context_list(mask)
    if mask_batch_size != batch_size or mask_n_dim != n_dim:
        raise ValueError(
            "observation_mask must match context batch and channel dimensions, "
            f"got batch/n_dim {(mask_batch_size, mask_n_dim)} "
            f"for context {(batch_size, n_dim)}"
        )

    normalized_mask: list[np.ndarray] = []
    for idx, (ctx, mask_item) in enumerate(zip(contexts, mask_list)):
        if mask_item.shape != ctx.shape:
            raise ValueError(
                f"observation_mask[{idx}] must match context[{idx}] shape {ctx.shape}, "
                f"got {mask_item.shape}"
            )
        normalized_mask.append(np.asarray(mask_item, dtype=bool))
    return normalized_mask

def as_independent_series_inputs(context) -> tuple[list[np.ndarray], int, int]:
    contexts, batch_size, n_dim = as_context_list(context)
    inputs = [
        np.asarray(series, dtype=np.float32)
        for context_item in contexts
        for series in context_item
    ]
    return inputs, batch_size, n_dim


def pad_contexts(context, *, padding_mode: str) -> tuple[np.ndarray, np.ndarray]:
    contexts, batch_size, n_dim = as_context_list(context)
    context_len = max(item.shape[1] for item in contexts)
    if padding_mode not in {"zero", "edge"}:
        raise ValueError(
            f"padding_mode must be 'zero' or 'edge', got {padding_mode!r}"
        )

    padded = np.zeros((batch_size, n_dim, context_len), dtype=float)
    valid_mask = np.zeros((batch_size, n_dim, context_len), dtype=bool)

    for idx, item in enumerate(contexts):
        item_len = item.shape[1]
        start = context_len - item_len
        padded[idx, :, start:] = item
        valid_mask[idx, :, start:] = True
        if padding_mode == "edge" and start > 0:
            padded[idx, :, :start] = item[:, :1]

    return padded, valid_mask


def as_horizon(horizon: int) -> int:
    value = int(horizon)
    if value <= 0:
        raise ValueError(f"horizon must be positive, got {value}")
    return value


def to_batched_horizon(
    array_like,
    *,
    batch_size: int,
    n_dim: int,
    horizon: int,
    name: str,
) -> np.ndarray:
    if hasattr(array_like, "detach") and hasattr(array_like, "cpu"):
        array_like = array_like.detach().cpu().numpy()
    arr = np.asarray(array_like, dtype=float)
    expected = (batch_size, n_dim, horizon)
    if arr.shape != expected:
        raise ValueError(
            f"{name} shape mismatch: expected {expected}, got {arr.shape}"
        )
    return arr


def quantile_result_from_levels(
    level_values: dict[float, object],
    *,
    batch_size: int,
    n_dim: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    if not level_values:
        raise ValueError("level_values must be non-empty")

    normalized = {
        float(level): to_batched_horizon(
            values,
            batch_size=batch_size,
            n_dim=n_dim,
            horizon=horizon,
            name=f"quantile_{level}",
        )
        for level, values in level_values.items()
    }
    mean_level = 0.5 if 0.5 in normalized else min(
        normalized, key=lambda value: abs(value - 0.5)
    )
    mean_values = normalized[mean_level]

    result = {
        "predictions_mean": mean_values,
        "quantile_0_5": mean_values,
    }
    for level, values in normalized.items():
        if abs(level - 0.5) < 1e-12:
            continue
        result[quantile_key(level)] = values
    return result


def validate_batched_result(
    result: dict[str, np.ndarray],
    *,
    batch_size: int,
    n_dim: int,
    horizon: int,
) -> dict[str, np.ndarray]:
    expected = (batch_size, n_dim, horizon)
    for key, values in result.items():
        if values.shape != expected:
            raise ValueError(
                f"{key} shape mismatch: expected {expected}, got {values.shape}"
            )
    return result


def reshape_independent_horizon(
    array_like,
    *,
    batch_size: int,
    n_dim: int,
    horizon: int,
    name: str,
) -> np.ndarray:
    if hasattr(array_like, "detach") and hasattr(array_like, "cpu"):
        array_like = array_like.detach().cpu().numpy()
    arr = np.asarray(array_like, dtype=float)
    expected = (batch_size * n_dim, horizon)
    if arr.shape != expected:
        raise ValueError(
            f"{name} shape mismatch: expected {expected}, got {arr.shape}"
        )
    return arr.reshape(batch_size, n_dim, horizon)


def default_models_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "models"
