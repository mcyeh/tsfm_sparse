# Time Series Foundation Models for Irregular Time Series

This is the repository for the paper "Time Series Foundation Models Can Be
Effective Forecasters for Irregular Time Series."

## Outputs

The `docs/` directory contains the experiment results, grouped by dataset and
split:

```text
docs/
  imm_tsfm/<dataset>_{validation,test}.csv
  easytpp_tsfm/<dataset>_{validation,test}.csv
```

The exported results are:

| Family | Files | Data rows | Splits |
| --- | ---: | ---: | --- |
| `imm_tsfm` | 18 | 10,880 | validation, test |
| `easytpp_tsfm` | 14 | 280 | validation, test |
| **Total** | **32** | **11,160** | |

The repository supports the following checkpoints:

- Chronos-2 (`amazon/chronos-2`)
- CTSM 1.0 (`cisco-ai/cisco-time-series-model-1.0`)
- TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`)
- Toto 1.0 (`Datadog/Toto-Open-Base-1.0`)
- Toto 2.0 313m (`Datadog/Toto-2.0-313m`)

## Environment

Use Python 3.12 or newer; the Toto 2 dependency declares Python 3.12 as its
minimum version. A CUDA-enabled PyTorch build is recommended for full runs,
but every experiment also supports CPU execution. Installing the Toto 2 VCS
dependency and downloading checkpoints require Git and network access.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash run_reproduce.sh download-models
```

Download and unpack the datasets outside the repository, then set:

```bash
export TIME_IMM_DATA_ROOT=/path/to/Time-IMM
export EASYTPP_DATA_ROOT=/path/to/EasyTPP
```

Expected Time-IMM layout:

```text
/path/to/Time-IMM/<dataset>/processed/<series>/time_series.csv
```

Each series CSV must contain `date_time`, `record_id`, and numeric value
columns.

Expected EasyTPP layout:

```text
/path/to/EasyTPP/<dataset>/{train,dev,test}.json
```

Each JSON file contains a list of sequences using the standard EasyTPP fields
`seq_idx`, `dim_process`, `time_since_start`, `time_since_last_event`, and
`type_event`.

## Reproduce All CSVs

```bash
bash run_reproduce.sh all-csvs
```

The runner stages are:

```bash
bash run_reproduce.sh download-models
bash run_reproduce.sh imm-tsfm-test
bash run_reproduce.sh imm-tsfm-validation
bash run_reproduce.sh easytpp-tsfm-test
bash run_reproduce.sh easytpp-tsfm-validation
bash run_reproduce.sh export-docs
```

The runner defaults to `DEVICE=cuda`. To keep every experiment on CPU, set:

```bash
DEVICE=cpu bash run_reproduce.sh all-csvs
```

The experiment scripts execute fixed grids. Time-IMM runs raw/log irregular
encodings and the model-supported hold, linear, zero, and observation-mask
regular modes. Every supported regular mode is evaluated with 64-, 128-, and
256-step output budgets. Grid spacing is derived from validation gaps for both
validation and held-out test evaluation. EasyTPP crosses raw/log interval
encoding with frequency-rank and one-hot event-type encoding.

Existing experiment outputs are reused unless `--overwrite` is passed to an
experiment script. Use the direct commands below to run selected datasets,
series, or models.

`export-docs` regenerates the CSV files in `docs/` from the experiment outputs
in `results/`.

## Direct Commands

For example, run one model on one dataset:

```bash
python script_experiment_imm_tsfm.py \
  --data-root "$TIME_IMM_DATA_ROOT" \
  --dataset RepoHealth \
  --series facebook_react \
  --model chronos_2 \
  --split test \
  --device cuda

python script_experiment_tpp_tsfm.py \
  --data-root "$EASYTPP_DATA_ROOT" \
  --dataset volcano \
  --model chronos_2 \
  --split validation \
  --device cuda
```

Run either script with `--help` to see all available options.

The final exporter uses the standard result layout:

```bash
python script_export_docs_csv.py \
  --results-root results \
  --docs-root docs \
  --time-imm-data-root "$TIME_IMM_DATA_ROOT"
```

Time-IMM value metrics are normalized at export time using full-series,
feature-wise standard deviations. Time metrics are relative errors normalized
by the median absolute target inter-event interval. EasyTPP metrics retain each
dataset's native time scale.

## License

Except where otherwise noted, this project is licensed under the MIT License.
Vendored components retain their original copyright and license notices.
