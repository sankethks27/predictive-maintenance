# Phase 21 · Project 17 — Predictive Maintenance

## Project Results

### Predictive Maintenance Dashboard

![Predictive Maintenance](reports/figures/13_predictive_maintenance_overview.png)

### Problem 1: Equipment Failure Prediction

Classification of equipment failure risk using
historical industrial sensor measurements.

### Problem 2: Temperature Forecasting

Regression and time series forecasting of
equipment temperature measurements.

Advanced educational portfolio project using **real industrial air-compressor sensor measurements** from an operational metro train, machine learning, time series analysis and robust evaluation. The original source archive and all derived datasets are included.

## Quick start (Windows PowerShell)
Extract the entire ZIP and open PowerShell in the directory containing run_project.py. Install 64-bit Python 3.12 if needed. Allow at least 1 GB free disk and several GB RAM. No source-data download, Kaggle account or API keys required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```
Open `notebooks/Predictive_Maintenance.ipynb`. Saved execution outputs are provided; choose Kernel → Restart Kernel and Run All Cells to reproduce. Direct virtual environment Python invocation avoids PATH issues such as "jupyter is not recognized." Open reports/Predictive_Maintenance.html in a browser without Python.

Rebuild all processed data, classification/forecast models, reports and figures:
```powershell
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.predict
```
Rebuild the executed notebook and HTML:
```powershell
.\.venv\Scripts\python.exe -m src.build_notebook --execute
```
If kernel sockets are restricted, add --in-process. Linux/macOS: create environment with python3.12 -m venv .venv and use ./.venv/bin/python. Install dependencies with network access. Data and modeling are fully local. Never load unknown joblib files.

## Dataset
MetroPT-3, Davari, Veloso, Ribeiro and Gama, UCI DOI 10.24432/C5VW3R, CC BY 4.0. Original CSV: 1,516,948 chronological readings, 15 sensor signals, timestamp and source index; 2020-02-01 00:00 to 2020-09-01 03:59:50, one operational compressor. No missing values or duplicate timestamps, median 10s spacing, substantial gaps. Four reported air-leak incidents are transcribed from the UCI repository description. No raw per-row target supplied.

- data/original/metropt3.zip — original unaltered archive; original sensor CSV and primary description PDF included.
- data/failure_reports.csv — four event intervals and source notes; license/attribution via data/ATTRIBUTION.md.
- data/processed/sensor_15min_aggregates.csv.gz — full 20,464 bin grid including gaps and validity; 16,842 bins valid by minimum readings.
- data/processed/window_audit.csv — all bin eligibility/split statuses and label for eligible windows.
- data/processed/maintenance_modeling.csv.gz — complete 13,821 eligible windows, 88 predictors, derived target and split.
- data/processed/oil_temperature_forecasting.csv.gz — full auxiliary regression dataset (14,020 windows).
Read compressed CSV directly with pandas.read_csv(path); use 7-Zip for manual decompression. Raw source accessible with pandas via zipfile.ZipFile because the archive includes both source CSV and PDF.

## Task 1 – reported incident within 24 hours
Trailing four hours of valid 15-minute bins, 88 sensor features. No time/row IDs, event metadata or future label used as inputs. Active-report and 24h recovery rows removed; no gap filling. Train 7,869 windows (128 positive, 2 reports), validation 1,881 (96 positive, 1 report), later test 4,071 (52 positive, 1 report). Label boundary embargo. Model selected by validation AP; cutoff by validation F2. 7 methods including normal-reference isolation forest, weighted/unweighted logistic and tree ensembles, prior baseline. Only four real incidents, repeated overlapping windows not independent.

| Test metric | Selected model | Prior baseline |
|---|---:|---:|
| Average precision | 0.0070 | 0.0128 |
| ROC-AUC | 0.0738 | 0.5000 |
| Accuracy | 42.35% | 98.72% |
| Precision / recall / F1 | 0 / 0 / 0 | 0 / 0 / 0 |
| Positive alerts | 0 | 0 |
| No-report alert windows | 2,295 | 0 |
| Positive windows missed | 52 | 52 |
| Held-out reports detected | 0/1 | 0/1 |

This is a negative result: validation-selected balanced histogram gradient boosting (validation AP .07856) did not generalize. Never invert or retune test predictions. No-report alerts are not confirmed erroneous alarms; report completeness unknown. No generalized incident recall rate from one report.

## Task 2 – exploratory sensor forecasting
Separate 1-hour future mean oil temperature task, added transparently after initial failure forecast evaluation. Models selected independently by validation MAE. Both the best ML regressor and simple persistence are evaluated; temperature forecast is not failure prediction.

| Test metric | Random forest regressor | Trailing-hour persistence |
|---|---:|---:|
| MAE °C | 0.8810 | 0.7270 |
| RMSE °C | 1.3187 | 1.1052 |
| R² | 0.7203 | 0.8035 |

Persistence is the better validation and test forecasting baseline. Do not assume a more complex model is better. Forecast labels are valid future windows; future measurements are never predictors.

## Files
- notebooks/: executed notebook, genuine tables and figures; reports/: HTML, all model selection, validation threshold, test metrics/predictions, incident/episode workload, forecast comparison, source QA, findings and 15 figures.
- models/: fitted classification/majority and best ML temperature models, hashes, versions, schemas and selection notes.
- src/: data integrity, feature/label construction, modeling, normal-reference anomaly estimator, regression, charts, replay and notebook builder.
- tests/: automated checks; requirements, analysis_config, run_project, detailed data dictionary, methodology, model card and learning guide; MANIFEST.sha256 for all delivered files.

## Responsible use
One asset, four listed incidents, unknown true fault onset and label-release time, incomplete observation, strongly correlated windows and unreported events. No operational decisions, maintenance scheduling, equipment control, safety alerts or RUL forecasts. A successful regression forecast is not a reliable incident warning. Prospective multi-asset research, engineering review and safety validation needed. Preserve dataset attribution under CC BY 4.0.

## 🚀 Live Application — Streamlit Community Cloud

Explore the interactive Predictive Maintenance Analytics Dashboard.

**[Launch Live Dashboard](https://sanketh-predictive-maintenance.streamlit.app/)**

### Dashboard Features

- 📊 Industrial sensor data overview
- ⚙️ Equipment failure classification evaluation
- 🌡️ Temperature forecasting comparison
- 📈 Incident and alert workload analysis
- 🔍 Data quality assessment
- 📋 Model card and responsible AI limitations
- 📥 Historical evaluation report downloads

### Technology Stack

Python · Pandas · Streamlit · Machine Learning · Time Series Analysis

**Important:** This is a historical research dashboard. It does not provide live equipment monitoring, operational failure predictions or maintenance recommendations.
