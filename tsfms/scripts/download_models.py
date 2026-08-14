#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from tsfms.model_registry import TSFM_REGISTRY

CTSM_MODEL_ID = TSFM_REGISTRY["ctsm"].checkpoint_id
MAX_DOWNLOAD_WORKERS = 8

ALLOW_PATTERNS = {
    # The CTSM wrapper consumes only the torch checkpoint plus basic metadata.
    CTSM_MODEL_ID: [".gitattributes", "README.md", "config.json", "torch_model.pt"],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the supported TSFM checkpoints from Hugging Face."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models",
        help="Directory where full model snapshots will be stored.",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    args.models_dir.mkdir(parents=True, exist_ok=True)

    for definition in TSFM_REGISTRY.values():
        model_id = definition.checkpoint_id
        target = args.models_dir / definition.snapshot_directory_name
        target.mkdir(parents=True, exist_ok=True)
        print(f"[download] {model_id} -> {target}")
        snapshot_kwargs = {}
        allow_patterns = ALLOW_PATTERNS.get(model_id)
        if allow_patterns is not None:
            snapshot_kwargs["allow_patterns"] = allow_patterns
        snapshot_download(
            repo_id=model_id,
            local_dir=target,
            max_workers=MAX_DOWNLOAD_WORKERS,
            **snapshot_kwargs,
        )

    print("[download] all requested model snapshots are present")


if __name__ == "__main__":
    main()
