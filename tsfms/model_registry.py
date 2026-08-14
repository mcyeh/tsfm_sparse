from __future__ import annotations

from dataclasses import dataclass


TIME_IMM_REGULAR_OUTPUT_BUDGETS = (64, 128, 256)
TIME_IMM_REGULAR_MAX_PREDICTION_STEPS = max(TIME_IMM_REGULAR_OUTPUT_BUDGETS)
TIMESFM_PER_CORE_BATCH_SIZE = 256
TSFM_QUANTILE_LEVELS = (0.5,)
TOTO_NUM_SAMPLES = None
TOTO2_DECODE_BLOCK_SIZE = 768
TOTO2_TORCH_DTYPE = "auto"

TIME_IMM_REGULAR_MODES = (
    "regular",
    "regular_linear",
    "regular_zero",
    "regular_mask",
)
TIME_IMM_MODES = (*TIME_IMM_REGULAR_MODES, "irregular")
TIME_IMM_DELTA_T_ENCODINGS = ("raw", "log")
EASYTPP_DELTA_T_ENCODINGS = ("raw", "log")
EASYTPP_EVENT_TYPE_ENCODINGS = ("freq_rank", "one_hot")


@dataclass(frozen=True)
class TSFMDefinition:
    name: str
    checkpoint_id: str
    context_limit: int
    prediction_key: str
    supported_time_imm_modes: tuple[str, ...]
    uses_device: bool

    @property
    def snapshot_directory_name(self) -> str:
        return self.checkpoint_id.replace("/", "__")


_STANDARD_TIME_IMM_MODES = tuple(
    mode for mode in TIME_IMM_MODES if mode != "regular_mask"
)

TSFM_REGISTRY: dict[str, TSFMDefinition] = {
    "chronos_2": TSFMDefinition(
        name="chronos_2",
        checkpoint_id="amazon/chronos-2",
        context_limit=1024,
        prediction_key="predictions_mean",
        supported_time_imm_modes=TIME_IMM_MODES,
        uses_device=True,
    ),
    "ctsm": TSFMDefinition(
        name="ctsm",
        checkpoint_id="cisco-ai/cisco-time-series-model-1.0",
        context_limit=512 * 60,
        prediction_key="predictions_mean",
        supported_time_imm_modes=_STANDARD_TIME_IMM_MODES,
        uses_device=True,
    ),
    "timesfm_2_5": TSFMDefinition(
        name="timesfm_2_5",
        checkpoint_id="google/timesfm-2.5-200m-pytorch",
        context_limit=1024,
        prediction_key="predictions_mean",
        supported_time_imm_modes=_STANDARD_TIME_IMM_MODES,
        uses_device=False,
    ),
    "toto": TSFMDefinition(
        name="toto",
        checkpoint_id="Datadog/Toto-Open-Base-1.0",
        context_limit=1024,
        prediction_key="predictions_mean",
        supported_time_imm_modes=TIME_IMM_MODES,
        uses_device=True,
    ),
    "toto2": TSFMDefinition(
        name="toto2",
        checkpoint_id="Datadog/Toto-2.0-313m",
        context_limit=1024,
        prediction_key="quantile_0_5",
        supported_time_imm_modes=TIME_IMM_MODES,
        uses_device=True,
    ),
}

TSFM_MODEL_NAMES = tuple(TSFM_REGISTRY)


__all__ = [
    "EASYTPP_DELTA_T_ENCODINGS",
    "EASYTPP_EVENT_TYPE_ENCODINGS",
    "TIME_IMM_DELTA_T_ENCODINGS",
    "TIME_IMM_MODES",
    "TIME_IMM_REGULAR_MAX_PREDICTION_STEPS",
    "TIME_IMM_REGULAR_OUTPUT_BUDGETS",
    "TIME_IMM_REGULAR_MODES",
    "TIMESFM_PER_CORE_BATCH_SIZE",
    "TOTO_NUM_SAMPLES",
    "TOTO2_DECODE_BLOCK_SIZE",
    "TOTO2_TORCH_DTYPE",
    "TSFMDefinition",
    "TSFM_MODEL_NAMES",
    "TSFM_QUANTILE_LEVELS",
    "TSFM_REGISTRY",
]
