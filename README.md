# Diesel EGR Condition Monitoring

A reproducible Python project for multi-sensor analytics, fault classification and early-warning signals on a high-pressure exhaust-gas-recirculation (HP-EGR) diesel-engine workflow.

## What is implemented

- A deterministic, physics-motivated synthetic telemetry generator for development and tests.
- A strict CSV schema adapter so external engine datasets can be analysed without silently guessing column meanings.
- Causal rolling features and interpretable ratios for EGR flow, boost, exhaust temperature and emissions.
- Group-aware train/test splitting by engine run (not random sensor rows).
- Random Forest fault classification and an Isolation Forest trained only on healthy training runs.
- Macro-F1, per-class precision/recall, confusion matrix and anomaly metrics.
- Permutation feature importance, serialized model bundle and a small Streamlit review interface.
- Unit tests and a GitHub Actions workflow.

## Dataset scope and scientific integrity

The built-in demo data are **synthetic**, generated from explicit operating-condition and fault perturbations. They are useful for checking the pipeline, not for claiming real-engine accuracy. No Rolls-Royce telemetry or proprietary engine calibration is included.

For the published Automotive Diesel Engine Dataset Including Faults, obtain the source data from the dataset record at https://doi.org/10.5281/zenodo.18467558 and follow its attribution and licence conditions. The project does not bundle third-party raw data. Map its columns to the documented schema before running the model; do not assume its variable names or units match the demo schema.

## Quick start

~~~bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"
python -m diesel_egr.pipeline --demo --output artifacts
pytest -q
streamlit run app.py
~~~

Analyse a prepared CSV:

~~~bash
python -m diesel_egr.pipeline --input data/engine_runs.csv --output artifacts
~~~

## CSV schema

Required columns: run_id, timestamp_s, engine_speed_rpm, load_pct, coolant_temp_c, exhaust_temp_c, boost_pressure_kpa, intake_pressure_kpa, egr_command_pct, egr_position_pct, egr_flow_g_s, nox_ppm, pm_mg_m3, fuel_rate_g_s, ambient_temp_c, fault_type, severity.

Rows must be ordered by run_id and timestamp_s. Each run should represent one independent engine trajectory or test. Labels are used only as targets and are excluded from model features. The example generator creates the schema above. Units and sensor definitions must be verified before mapping another dataset.

## Evaluation design

1. Split unique run identifiers with stratification by run-level fault label.
2. Fit all transformations and estimators using training runs only.
3. Train the classifier on training-run sensor windows.
4. Fit the unsupervised baseline using only healthy windows from the training partition.
5. Evaluate once on unseen runs; report macro-F1 and class-wise metrics rather than accuracy alone.

The demo contains repeated windows per run; the run-level split prevents adjacent observations from the same simulated run leaking into both partitions. A real deployment would additionally need validation across engine variants, ambient conditions, loads and sensor installations.

## Project layout

- src/diesel_egr/data.py — demo generator and schema validation
- src/diesel_egr/features.py — causal feature engineering
- src/diesel_egr/modeling.py — group split, supervised and unsupervised models
- src/diesel_egr/pipeline.py — CLI experiment and artifacts
- app.py — Streamlit review app
- tests/ — deterministic unit and pipeline checks
- docs/methodology.md — assumptions, limitations and extension plan

## Limitations and next experiments

This is a research prototype, not a certified engine protection or emissions-compliance system. Simulated fault signatures are deliberately transparent and should not be mistaken for physical validation. Before making claims, evaluate on a source dataset with documented labels and independent runs. Recommended next steps: calibration by engine family, temporal drift checks, operating-condition stratification, confidence intervals, cost-weighted alert thresholds, sensor dropout tests and deployment profiling.
