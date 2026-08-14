from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

try:
    from numpy.core.multiarray import _reconstruct as numpy_reconstruct
    from .constants import Constants
except ImportError:
    numpy_reconstruct = None
    from constants import Constants


def _legacy_checkpoint_safe_globals() -> list[Any]:
    """
        Return a list of global objects that should be considered safe when loading legacy checkpoints with weights-only semantics.
    """
    safe_globals: list[Any] = [np.ndarray, np.dtype, type(np.dtype(np.uint32))]
    if numpy_reconstruct is not None:
        safe_globals.append(numpy_reconstruct)
    return safe_globals


def _safe_globals_context():
    """
        Context manager that provides a safe_globals list for torch.load to enable weights-only loading of legacy checkpoints containing NumPy RNG states.
    """
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        return nullcontext()
    return safe_globals(_legacy_checkpoint_safe_globals())


def load_torch_checkpoint(checkpoint_path: str, map_location: str | torch.device = "cpu") -> Any:
    """Load a project checkpoint while preserving weights-only semantics.
    Args:
        checkpoint_path: Path to the checkpoint file.
        map_location: Device to map the loaded tensors to.
    Returns:
        The loaded checkpoint data.
    """

    with _safe_globals_context():
        try:
            return torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        except TypeError:
            return torch.load(checkpoint_path, map_location=map_location)


def serialize_numpy_rng_state(state: Any) -> Any:
    """Convert NumPy RNG state into a weights-only-safe structure.
    Args:
        state: The original NumPy RNG state, typically a tuple like (bit_generator, keys, pos, has_gauss, cached_gaussian).
    Returns:
        A dictionary containing the RNG state in a format that can be safely loaded with weights-only semantics, or the original state if it doesn't match the expected structure.
    """

    if (
        isinstance(state, tuple)
        and len(state) == 5
        and isinstance(state[0], str)
    ):
        return {
            "type": Constants.NUMPY_RNG_STATE_TYPE.value,
            "bit_generator": state[0],
            "keys": state[1].tolist(),
            "pos": int(state[2]),
            "has_gauss": int(state[3]),
            "cached_gaussian": float(state[4]),
        }

    return state


def deserialize_numpy_rng_state(state: Any) -> Any:
    """Restore NumPy RNG state from the weights-only-safe structure.
    Args:
        state: The weights-only-safe structure containing the RNG state.
    Returns:
        The original NumPy RNG state tuple, or the input state if it doesn't match the expected structure.
    """

    if isinstance(state, dict) and state.get("type") == Constants.NUMPY_RNG_STATE_TYPE.value:
        keys = state["keys"]
        if isinstance(keys, torch.Tensor):
            keys = keys.cpu().numpy()
        else:
            keys = np.asarray(keys, dtype=np.uint32)

        return (
            state["bit_generator"],
            keys.astype(np.uint32, copy=False),
            int(state["pos"]),
            int(state["has_gauss"]),
            float(state["cached_gaussian"]),
        )

    return state
