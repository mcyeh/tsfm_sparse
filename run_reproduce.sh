#!/usr/bin/env bash

set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
MODELS_DIR="${MODELS_DIR:-tsfms/models}"
RESULTS_DIR="${RESULTS_DIR:-results}"
DOCS_DIR="${DOCS_DIR:-docs}"
TIME_IMM_DATA_ROOT="${TIME_IMM_DATA_ROOT:-data/Time-IMM}"
EASYTPP_DATA_ROOT="${EASYTPP_DATA_ROOT:-data/EasyTPP}"

usage() {
  cat <<'EOF'
Usage: bash run_reproduce.sh <stage>

Stages:
  download-models              Download the five supported TSFM checkpoints.
  imm-tsfm-test                Run the fixed Time-IMM TSFM test grid.
  imm-tsfm-validation          Run the fixed Time-IMM TSFM validation grid.
  easytpp-tsfm-test            Run the fixed EasyTPP TSFM test grid.
  easytpp-tsfm-validation      Run the fixed EasyTPP TSFM validation grid.
  export-docs                  Export the Time-IMM and EasyTPP CSV files.
  all-csvs                     Run all experiments and export the CSV files.

Configuration:
  DEVICE                       Torch device. Default: cuda
  TIME_IMM_DATA_ROOT           Time-IMM dataset root. Default: data/Time-IMM
  EASYTPP_DATA_ROOT            EasyTPP dataset root. Default: data/EasyTPP
EOF
}

stage="${1:-}"
case "$stage" in
  download-models)
    "$PYTHON_BIN" -m tsfms.scripts.download_models --models-dir "$MODELS_DIR"
    ;;
  imm-tsfm-test)
    "$PYTHON_BIN" script_experiment_imm_tsfm.py \
      --data-root "$TIME_IMM_DATA_ROOT" \
      --output-root "$RESULTS_DIR/imm_tsfm" \
      --models-dir "$MODELS_DIR" \
      --device "$DEVICE" \
      --split test
    ;;
  imm-tsfm-validation)
    "$PYTHON_BIN" script_experiment_imm_tsfm.py \
      --data-root "$TIME_IMM_DATA_ROOT" \
      --output-root "$RESULTS_DIR/imm_tsfm" \
      --models-dir "$MODELS_DIR" \
      --device "$DEVICE" \
      --split validation
    ;;
  easytpp-tsfm-test)
    "$PYTHON_BIN" script_experiment_tpp_tsfm.py \
      --data-root "$EASYTPP_DATA_ROOT" \
      --output-root "$RESULTS_DIR/tpp/tsfm" \
      --models-dir "$MODELS_DIR" \
      --device "$DEVICE" \
      --split test
    ;;
  easytpp-tsfm-validation)
    "$PYTHON_BIN" script_experiment_tpp_tsfm.py \
      --data-root "$EASYTPP_DATA_ROOT" \
      --output-root "$RESULTS_DIR/tpp/tsfm" \
      --models-dir "$MODELS_DIR" \
      --device "$DEVICE" \
      --split validation
    ;;
  export-docs)
    "$PYTHON_BIN" script_export_docs_csv.py \
      --results-root "$RESULTS_DIR" \
      --docs-root "$DOCS_DIR" \
      --time-imm-data-root "$TIME_IMM_DATA_ROOT"
    ;;
  all-csvs)
    bash "$0" download-models
    bash "$0" imm-tsfm-test
    bash "$0" imm-tsfm-validation
    bash "$0" easytpp-tsfm-test
    bash "$0" easytpp-tsfm-validation
    bash "$0" export-docs
    ;;
  ""|help|-h|--help)
    usage
    ;;
  *)
    echo "Unknown stage: $stage" >&2
    usage >&2
    exit 2
    ;;
esac
