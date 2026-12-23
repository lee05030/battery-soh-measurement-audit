# Measurement Error Propagation in Partial-Charge Battery SOH Estimation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Consolidated experimental evidence, control-experiment audits, core estimation/conformal prediction modules, and standalone reproduction scripts for studying how raw voltage and current measurement errors, sampling density, curve reconstruction, and discharge-capacity reference conventions affect partial-charge lithium-ion battery state-of-health (SOH) point accuracy and nominal 95% cross-conformal prediction intervals.

## Project Highlights

This repository packages all consolidated summary CSVs, cell-level evaluation logs, paired method contrasts, control-experiment tables, core Python source modules, and three-tier reproduction scripts generating **5 multi-panel analytical figures**, **3 summary statistical tables**, and **24 extended breakdown tables**:

1. **Sampling-dependent curve reconstruction crossover & mechanism controls**: Under frozen LightTCN ensembles at 5 mV Gaussian voltage noise, order-preserving isotonic regression (PAVA) eliminates voltage-sorting charge reversals and outperforms fixed 21-point cubic Savitzky–Golay (SG) smoothing on 8/8 densely sampled 1 Hz Oxford cells (`0.436` vs. `0.508` pp RMSE), whereas 15× decimation reverses the ranking on 8/8 cells (`0.616` vs. `1.026` pp), matching sparse 30 s CALCE traces (`4/4` cells: `1.187` vs. `1.310` pp). Equal-time SG controls (`300 s` and `600 s`), `2×2` noise-variance-matched `15×` block averaging, duplicate-voltage tie-handling ablations (`sort_first`, `sort_mean`, `pava_mean`), IC integral conservation checks, `AR(1)` correlated noise, known-ground-truth analytical curve validation, and three-cohort nested-LOCO CALCE audits (`Eligible`, post-CV `Protocol-QC`, `Jump-QC`, plus `SOH < 80%`) isolate fixed-index physical-bandwidth mismatch (`20 s` at 1 Hz, `300 s` at 15×, `600 s` on CALCE), `sqrt(15)` noise-variance reduction, and late-life operational attrition of wide SG windows.
2. **Single-factor and shared-channel sensor & reference sensitivity**: 1–5 mV uniform ADC quantization preserves >90% coverage via midpoint tie-averaging (`sort_mean` ≈ `pava_mean`), whereas −2% current-gain error collapses true coverage to `7.88%` (Oxford) and `18.16%` (CALCE) while partially masking itself under a shared sensor (`87.8%–91.1%` apparent coverage), a shared −10 mA bipolar shunt zero-point offset compounds additively (`1.05%–1.58%` apparent coverage), an unaligned CALCE pre-discharge capacity counter (`+0.83` pp, integral-verified across both 1C and 0.5C cells) drops lower-window coverage from `95.41%` to `59.10%`, and held-out 0.5C transfer yields `50.16%` dual-window coverage.
3. **Complete 2×4 training–calibration decoupling & reliability safeguards**: Calibration-only quality-grouped CQR-r on clean-retrained CALCE models inflates interval width to `13.02` and `13.63` pp, whereas noise-augmented training cuts both RMSE (`1.319 -> 0.823` pp at 5 mV) and required width (`3.60` and `4.74` pp; `3.62×` and `2.88×` narrower). Per-cell coverage profiles across all 12 development cells document finite-cell dispersion (`K = 7` Oxford, `K = 3` CALCE); one-sided clamping $\hat{\alpha}_+ = \max(\hat{\alpha}, 0)$ acts as an empirical safeguard against finite-sample interval shrinkage on Oxford, and debounced window-local PAVA closure ($m = 2$ consecutive crossings of `4.05 V`) eliminates premature noise-triggered closure.

## Repository Structure

```text
battery-soh-measurement-audit/
├── LICENSE                         # MIT License
├── requirements.txt                # Python package dependencies
├── raw_sha256.json                 # SHA-256 integrity locks for raw Oxford & CALCE downloads
├── cohort.json                     # SHA-256 record & target locks for all 12 development cells
├── data/
│   └── real_curves.npz             # Extracted example voltage/IC/PI traces for plotting
├── evidence/                       # 21 consolidated SHA-256-verified summary & cell-level CSVs
│   ├── all_results.csv             # 834 unified summary rows
│   ├── cell_results.csv            # 4,807 cell-level rows
│   ├── baselines.csv               # 15-method clean benchmarks (Oxford & CALCE)
│   ├── contrasts.csv               # Paired method contrasts
│   ├── contrasts_by_cell.csv       # Per-cell paired contrasts
│   ├── measurement.csv             # Reconstruction & fixed-record sensitivity
│   ├── training.csv                # Complete 2x4 training x calibration factorial
│   ├── sensor_sensitivity.csv      # Frozen single-factor sensor perturbations
│   ├── reference_only.csv          # CALCE pre-discharge reference sensitivity
│   ├── windows.csv                 # Multi-window & external 0.5C transfer
│   ├── local_summary.csv           # Window-local [3.65, 4.05] V isotonic audit
│   └── sources.csv                 # SHA-256 provenance registry of experiment archives
├── control_audits/                 # 26 causal control, diagnostic, and synthetic audit CSVs
│   ├── e1_calce_integral_check.csv
│   ├── e1_external_05c_integral_check.csv
│   ├── e2_e6_calce_three_cohorts_ridge_gpr.csv
│   ├── e3a_ridge_gpr_sg_span_oxford.csv
│   ├── e3b_ridge_gpr_multistride_antialias_ar1.csv
│   ├── e5_sensitivities.csv
│   ├── lighttcn_e3_e7_summary.csv
│   ├── oxford_p1_p2_lighttcn_summary.csv
│   ├── calce_p1_p2_lighttcn_summary.csv
│   ├── ic_integral_and_tie_ablation_signal.csv
│   ├── synthetic_ground_truth_audit.csv
│   ├── shared_sensor_current_audit.csv
│   ├── per_cell_coverage_matrix.csv
│   ├── augmentation_fallback_counts.csv
│   ├── cqr_margins_summary.csv
│   ├── oxford_nonneg_cqr.csv
│   ├── noise_proxy_validation.csv
│   └── local_pava_debounce.csv
├── src/                            # Core LightTCN, reconstruction, sensor, & cross-conformal code
└── scripts/                        # Three-tier reproduction & end-to-end training scripts
    ├── build_figures.py            # Tier 1: Generates 5 analytical figures -> outputs/figures/
    ├── build_summary_tables.py     # Tier 1: Generates 3 summary LaTeX tables -> outputs/tables/
    ├── build_extended_tables.py    # Tier 1: Generates 24 extended LaTeX tables -> outputs/extended_tables/
    ├── run_cross_estimator_and_protocol_qc.py  # Tier 2: Raw-data Ridge/GPR & cohort replay
    ├── run_lighttcn_e3_controls.py             # Tier 2: Raw-data LightTCN mechanism controls
    └── run_full_pipeline.py                    # Tier 3: End-to-end LOCO training & calibration CLI
```

## Three-Tier Reproducibility Guide

Install dependencies first (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

### Tier 1: Reproduce Figures and Tables (No Raw Dataset Download Required)

All 5 analytical figures, 3 summary tables, and 24 extended breakdown tables reproduce directly from the included `evidence/`, `control_audits/`, and `data/real_curves.npz` files:

```bash
python scripts/build_figures.py          # Exports outputs/figures/fig1..5.{pdf,svg,png}
python scripts/build_summary_tables.py   # Exports outputs/tables/table1..3.tex
python scripts/build_extended_tables.py  # Exports outputs/extended_tables/t01..24_*.tex
```

### Tier 2: Replay Raw-Data Mechanism and Cross-Estimator Controls

Raw public cycling datasets are not redistributed in this repository due to file size and upstream access terms. To replay raw signal processing and causal controls from scratch:

1. Download **Oxford Battery Degradation Dataset 1** (`Oxford_Battery_Degradation_Dataset_1.mat`) from the University of Oxford Bodleian Repository: [https://doi.org/10.5287/BODLEIAN:KO2KDMYGG](https://doi.org/10.5287/BODLEIAN:KO2KDMYGG)
2. Download **CALCE CS2** raw cell archives (`CS2_33.zip`–`CS2_38.zip`) from the Center for Advanced Life Cycle Engineering: [https://calce.umd.edu/battery-data](https://calce.umd.edu/battery-data)
3. Place the files under `datasets/` and run:

```bash
python scripts/run_cross_estimator_and_protocol_qc.py
python scripts/run_lighttcn_e3_controls.py
```

### Tier 3: Full End-to-End Model Training & Nested LOCO Cross-Conformal Calibration

`scripts/run_full_pipeline.py` runs the complete end-to-end training and nested outer/inner LOCO cross-conformal pipeline (`src/study.py`, `src/engine.py`, `src/sensor.py`, `src/net.py`) with SHA-256 dataset verification (`raw_sha256.json`), locked cell cohorts (`cohort.json`), deterministic seeds (`42, 43, 44`), `250` epochs on CALCE (`200` on Oxford), and integrity-verified archive sealing (`src/verify.py`):

```bash
# Fast end-to-end verification (1 epoch, 3 cells/dataset, CPU)
python scripts/run_full_pipeline.py smoke --data datasets --output outputs/runs --device cpu

# Complete 3-seed nested LOCO training and conformal calibration (GPU recommended)
python scripts/run_full_pipeline.py full --data datasets --output outputs/runs --device cuda
```

## License

Released under the [MIT License](LICENSE).
