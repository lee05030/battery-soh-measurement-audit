# Measurement error propagation in partial-charge battery SOH estimation

Code-only repository containing data preprocessing, sensor perturbation, curve reconstruction, model training, cross-conformal calibration, verification, and figure/table generation scripts for studying measurement error propagation in partial-charge lithium-ion battery state-of-health (SOH) estimation.

Raw cycling datasets and generated experimental output CSVs are intentionally excluded from version control to keep this repository lightweight and reproducible solely from the public raw datasets.

## 1. Environment setup

Reference environment: Python 3.10.22, NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, scikit-learn 1.6.1, PyTorch 2.8.0+cu128, Matplotlib 3.8+, XGBoost 2.0+, openpyxl 3.1+.

```bash
python -m pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch wheel matching your hardware before running GPU training under `replay/`.

## 2. Raw datasets (download externally)

Download the two public cycling datasets from their original providers and place them under `datasets/` (keep the CALCE ZIP archives compressed):

| Dataset | Source | Expected local path | Notes |
|---|---|---|---|
| **Oxford Battery Degradation Dataset 1** | [Bodleian Repository (DOI: 10.5287/BODLEIAN:KO2KDMYGG)](https://doi.org/10.5287/BODLEIAN:KO2KDMYGG) | `datasets/Oxford_Battery_Degradation_Dataset_1.mat` | 8 cells (`Cell1`–`Cell8`), 1 Hz, 1C CC characterization |
| **CALCE CS2 Dataset** | [CALCE Battery Data](https://calce.umd.edu/battery-data) | `datasets/CS2_33.zip` – `datasets/CS2_38.zip` | `CS2_35`–`CS2_38` (1C development); `CS2_33`–`CS2_34` (0.5C external transfer only) |

Checksums for verifying downloaded raw files are recorded in `raw_sha256.json`; cell splits and voltage-window definitions are in `cohort.json`. Raw dataset licensing remains with the original providers.

## 3. Repository layout and preprocessing

| Path | Contents |
|---|---|
| `src/` | Core preprocessing and modeling modules (`data.py`, `features.py`, `sensor.py`, `measure.py`, `net.py`, `engine.py`, `study.py`, `verify.py`). Handles Oxford/CALCE parsing, Arbin pre-discharge counter extraction, duplicate-sheet filtering, partial-CC voltage windowing (`[3.70, 4.00]` V and `[3.80, 4.10]` V), sensor error injection, curve reconstruction (sorting, cubic Savitzky–Golay, PAVA, window-local PAVA), and uniform-grid resampling (`L = 100`). |
| `replay/` | Self-contained, frozen code snapshots for all six experiment suites (`exp01`, `exp02`, `calce_reference`, `calce_baselines`, `exp03`, `exp04`), each with its own `run.py`, `src/`, and input-lock metadata. |
| `scripts/` | Control-audit runners, archive verifier, and downstream figure/table rendering scripts. |
| `cohort.json` | Cell identifiers, sampling intervals, and voltage-window configuration. |
| `raw_sha256.json` | SHA-256 digests of the raw Oxford and CALCE files. |

## 4. Reproduce end-to-end preprocessing, training, and evaluation

Run from the repository root with the raw files placed in `datasets/`. Replace `full` with `smoke` first to verify your environment quickly.

```bash
python replay/exp01/run.py full --id exp01 --data datasets --device cuda
python replay/exp02/run.py full --data datasets --external datasets --device cuda
python replay/calce_reference/run.py full --data datasets --external datasets --device cuda
python replay/calce_baselines/run.py full --data datasets --device cuda
python replay/exp03/run.py full --data datasets --device cuda
python replay/exp04/run.py full --data datasets --device cuda
```

| Suite | Scope |
|---|---|
| `exp01` | Initial benchmark and Oxford comparison (superseded on CALCE by `calce_reference` and `calce_baselines`). |
| `exp02` | Oxford frozen, clean-retrained, and noise-augmented LightTCN ensembles with the $2\times 4$ calibration factorial. |
| `calce_reference` | Pre-discharge capacity-reference alignment, multi-window routing, and held-out external 0.5C transfer. |
| `calce_baselines` | Lower-window estimator and ablation benchmarks on the corrected CALCE reference. |
| `exp03` | Frozen sensor perturbation sweeps, multi-stride decimation, window-local PAVA, and CALCE $2\times 4$ factorial (`scripts/run_full_pipeline.py` wraps `exp03`). |
| `exp04` | Matched reconstruction-specific clean and noise-augmented refits across Oxford 1 Hz, Oxford 15x, and CALCE 30 s, including the 121-record late-life Protocol-QC and 120-record Jump-QC analyses. |

Each suite writes to its own output directory without overwriting other runs. Exact floating-point reproducibility can vary slightly across GPU architectures, CUDA/PyTorch builds, and driver versions.

## 5. Control audits and diagnostics (from raw data)

```bash
python scripts/run_cross_estimator_and_protocol_qc.py
python scripts/run_lighttcn_e3_controls.py
python scripts/run_lighttcn_p1_p2_controls.py
```

- `run_cross_estimator_and_protocol_qc.py` and `run_lighttcn_e3_controls.py` run Ridge/GPR and single outer-LOCO LightTCN controls for SG duration sweeps, multi-stride decimation, block averaging, AR(1) noise, and three-cohort CALCE screening (writing to `outputs/control_audits/`).
- `run_lighttcn_p1_p2_controls.py` replays variance-matched decimation, voltage tie-handling, analytical two-peak IC, and three-cohort CALCE controls from raw records (shared-sensor checks require `exp03_COMPLETE.zip` at the repository root and skip cleanly if absent).
- The Oxford mechanism controls use single outer-LOCO networks (`seed = s` in `lighttcn_e3_e7_*`; `seed = s + 100 * cell_index` in `oxford_p1_p2_*`), whereas the main Oxford suites use 7-network inner-LOCO ensembles; compare reconstruction methods strictly within the same predictor suite.

Optional archive-level verification and zero-retraining diagnostics (these require the locally generated result archives at repository root alongside `datasets/`):

```bash
python replay/exp04/verify.py exp04_COMPLETE.zip
python scripts/audit_exp04.py
python scripts/run_fast_p1_p2_audits.py
python scripts/run_zero_retrain_audits.py
```

## 6. Downstream figure and LaTeX table scripts

To keep this repository code-only, precomputed result CSVs (`evidence/`, `control_audits/`, and `data/real_curves.npz`) are not stored in Git. The rendering scripts (`scripts/check_tables.py`, `scripts/build_figures.py`, `scripts/build_summary_tables.py`, `scripts/build_extended_tables.py`, `scripts/build_exp04.py`) are included for full transparency and write to `outputs/` when those consolidated CSV summaries are placed in the expected local directories.

## 7. Scoring conventions

- RMSE, MAE, signed bias, MPIW, and Winkler score use SOH percentage points (pp); extraction yield, PICP, worst-cell Min PICP, and operational coverage (`C_op`) use percent.
- Metrics are computed per cell, seed, and perturbation draw, averaged across draws, weighted equally across cells, and summarized across three training seeds. Worst-cell Min PICP averages draws and seeds within each cell before taking the minimum across cells.
- Historical machine column names containing `true` denote the unperturbed recorded laboratory reference rather than an independently calibrated coulomb standard.
- In `fig4_mechanism` panel b, the 300 s span-matched SG curve terminates at stride 15 (coinciding with SG-21); at stride 20, SG-21 spans 400 s.

## License

Code is released under the MIT License ([LICENSE](LICENSE)). Raw datasets remain governed by the terms of the University of Oxford and CALCE.
