from enum import Enum


class Constants(Enum):
    # checkpoint details
    CHECKPOINT_NAME = "torch_model.pt"

    # modeling constants
    EPS = 1e-8
    CONTEXT_LEN_FINE = 512
    CONTEXT_LEN_COARSE = 512
    AGG_FACTOR = 60

    # state saving/loading
    EPOCH = "epoch"
    FRACTION = "fraction"
    GLOBAL_STEP = "global_step"
    BATCH_IDX = "batch_idx"
    BEST_VAL_LOSS = "best_val_loss"
    MODEL = "model"
    OPTIMIZER = "optimizer"
    SCHEDULER = "scheduler"
    CONFIG = "config"
    EPOCH_FRACTION = "epoch_fraction"
    CHECKPOINT_DIRS = ["checkpoints", "best_models", "tensorboard"]
    TYPE = "type"
    CHECKPOINT = "checkpoint"
    BEST_CKPT = "best"
    
    # random state and environment details
    RNG_STATE = "rng_state"
    PYTHON = "python"
    NUMPY = "numpy"
    TORCH = "torch"
    CUDA = "cuda"
    TORCH_VERSION = "torch_version"
    HF_DATASETS_VERSION = "hf_datasets_version"
    CUDA_AVAILABLE = "cuda_available"
    CUDA_VERSION = "cuda_version"
    DEVICE = "device"
    WORLD_SIZE = "world_size"
    RANK = "rank"
    NUMPY_RNG_STATE_TYPE = "numpy_rng_state"

    # important configs
    QUANTILES = "quantiles"
    QUANTILE_LOSS_WEIGHTS = "quantile_loss_weights"
