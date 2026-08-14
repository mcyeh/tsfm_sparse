from __future__ import annotations

from .model_registry import TSFM_MODEL_NAMES, TSFM_REGISTRY

_WRAPPER_EXPORTS = (
    "Forecaster",
    "CTSMForecaster",
    "ChronosForecaster",
    "TimesFMForecaster",
    "TotoForecaster",
    "Toto2Forecaster",
    "default_models_dir",
)


def __getattr__(name: str):
    if name in _WRAPPER_EXPORTS:
        from . import wrapper

        return getattr(wrapper, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TSFM_MODEL_NAMES",
    "TSFM_REGISTRY",
    *_WRAPPER_EXPORTS,
]
