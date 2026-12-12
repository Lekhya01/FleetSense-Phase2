
# FleetSense Phase 2 — Forecasting Models and Prediction Service

**Release:** v2.0.0  
**Project period:** 7 Dec 2026 – 7 Jan 2027  
**Client scenario:** Bluecrest Arena Transit, Brooklyn, NY

FleetSense Phase 2 is a seven-day hourly demand forecasting system that predicts shuttle demand by zone. It includes event-calendar features, a seasonal-naive baseline, two machine-learning models, rolling-origin backtesting, MLflow experiment tracking, a FastAPI prediction service, API monitoring, prediction-quality reporting, and PSI-based demand drift detection.

> **Important data note:** The included CSV files contain synthetic demo data for development and testing. They are not real NYC TLC observations or actual Bluecrest shuttle passenger counts. Configure the real historical data window before making operational performance claims.

## Business question

For Bluecrest Arena Transit:

**How accurately can we forecast hourly shuttle demand by zone over the next seven days, and how does forecast error differ between known event days and ordinary days, so operations can plan vehicles and drivers before demand spikes?**

Every forecast row includes `known_event` and `event_names`, sourced from the event calendar.

## Technology stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Forecasting API:** FastAPI
- **Dashboard:** Streamlit
- **Experiment tracking and tracing:** MLflow
- **Testing:** Pytest
- **Code quality:** Ruff
- **Data storage:** DuckDB
- **Automation:** GitHub Actions, Prefect
- **Visualization:** Matplotlib, Plotly

## Quick start

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Copy the environment template:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS/Linux
cp .env.example .env
```

Run tests and lint:

```bash
python -m pytest -v
python -m ruff check .
```

Run the synthetic demo:

```bash
python -m pipeline.train --demo
```

## Forecasting methodology

The project uses historical hourly demand and calendar-based features to generate seven-day forecasts.

### Feature engineering

- Hour of day
- Day of week and day of month
- Month
- Weekend indicator
- Lag features: 1, 24, and 168 hours
- Rolling averages: 24 and 168 hours
- Known event indicators

### Models evaluated

1. Seasonal Naive baseline
2. Random Forest Regressor
3. HistGradientBoosting Regressor

### Evaluation approach

- Rolling-origin backtesting with three evaluation folds.
- MAE, RMSE, and WAPE metrics.
- Comparisons against the seasonal-naive baseline.
- Evaluation by zone, hour band, and event segment.

## Model evaluation results

The following results are from the synthetic demo backtest, averaged across three folds.

| Model | Average MAE | Average RMSE | Average WAPE |
|---|---:|---:|---:|
| Seasonal Naive | 1.9539 | 2.7192 | 0.1984 |
| Random Forest | 1.9671 | 2.7086 | 0.1996 |
| Hist Gradient Boosting | 2.0791 | 2.7982 | 0.2109 |

**Observations:**

- Seasonal Naive achieved the lowest average MAE and WAPE.
- Random Forest achieved the lowest average RMSE.
- The trained models did not outperform the baseline across all metrics.

These results are preliminary synthetic-demo results, not production or client-performance measurements.

## Run the FastAPI prediction service

Start the API:

```bash
python -m uvicorn service.main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation:

http://127.0.0.1:8000/docs

Health endpoint:

http://127.0.0.1:8000/health

Example forecast:

http://127.0.0.1:8000/forecast?zone_id=132

The forecast endpoint returns 168 hourly predictions for the selected zone. It uses the trained local model when available and otherwise uses the seasonal-naive fallback.

## API monitoring

The FastAPI service includes request monitoring through an in-memory metrics endpoint.

Open:

http://127.0.0.1:8000/metrics

The endpoint reports:

- Total API requests
- Failed API requests
- Average request latency in milliseconds
- Maximum request latency in milliseconds

The `/metrics` endpoint is excluded from its own request counters. Metrics are held in memory and reset when the API restarts.

## MLflow experiment tracking and tracing

FleetSense uses MLflow to track model experiments, API traces, and prediction-quality evaluation results.

Start the MLflow UI in a separate terminal:

```bash
python -m mlflow ui --host 127.0.0.1 --port 5000
```

Open:

http://127.0.0.1:5000

Experiment name:

`FleetSense-Phase2`

### MLflow capabilities implemented

**1. Experiment tracking**

- Logs model evaluation metrics.
- Records model parameters and available artifacts.
- Tracks the backtest results.

**2. API tracing**

- Captures forecast API executions.
- Records request and response information.
- Supports inspection of local forecast traces.

**3. Prediction-quality monitoring**

Run:

```bash
python -m pipeline.monitor_quality
```

This script:

- Reads `reports/demo_backtest.csv`.
- Calculates average MAE, RMSE, and WAPE across evaluation folds.
- Identifies the best model by average MAE.
- Compares candidate models against the Seasonal Naive baseline.
- Generates `reports/prediction_quality_monitor.csv`.
- Logs evaluation metrics and report artifacts to MLflow.

The model comparison identifies the best model separately for MAE, RMSE, and WAPE.

**Note:** MLflow traces and API metrics currently reflect local executions. This implementation is not a persistent production-monitoring deployment.

## Demand drift monitoring

FleetSense includes PSI (Population Stability Index)-based demand drift detection to compare historical reference demand distributions with recent demand distributions.

Run the drift monitor:

```bash
python -m pipeline.drift_monitor
```

The script:

- Reads the synthetic hourly demand dataset.
- Splits demand data chronologically into reference and current periods.
- Calculates PSI separately for each zone.
- Classifies drift as low, moderate, or high.
- Generates `reports/demand_drift_report.csv`.
- Logs drift-monitoring metrics and report artifacts to MLflow.

### PSI drift thresholds

| PSI value | Drift classification |
|---|---|
| Below 0.10 | Low |
| 0.10 to below 0.20 | Moderate |
| 0.20 or above | High |

### Demo results

The latest synthetic demo evaluation produced:

| Zone | PSI | Drift status |
|---|---:|---|
| 132 | 0.0857 | Low |
| 138 | 0.1408 | Moderate |
| 140 | 0.0978 | Low |
| 141 | 0.1256 | Moderate |

**Drift summary:**

- Zones evaluated: 4
- Low drift: 2
- Moderate drift: 2
- High drift: 0

The generated report is saved at:

`reports/demand_drift_report.csv`

**Important:** These results use synthetic demo data and demonstrate the monitoring implementation. They do not establish real-world production drift or model degradation.

## Automated testing and code quality

Run the complete test suite:

```bash
python -m pytest -v
```

Run Ruff:

```bash
python -m ruff check .
```

### Latest validation

- 15 automated tests passed.
- Full-project Ruff check passed.
- MLflow quality evaluation logged successfully for all three models.
- PSI-based demand drift monitoring executed successfully for all four zones.
- Drift report generated at `reports/demand_drift_report.csv`.
- Drift-monitoring unit tests passed (7 tests).

The test run may display dependency deprecation warnings; these did not prevent the tests from passing.

## Streamlit dashboard

Run locally:

```bash
python -m streamlit run pipeline/dashboard.py
```

Live dashboard:

https://lekhya01-fleetsense-phase2-pipelinedashboard-xdkb4f.streamlit.app/

**Note:** The dashboard currently uses committed synthetic demo reports, not live API responses.

## Project structure

```text
FleetSense_Phase2/
├── data/
│   ├── demo/
│   │   └── hourly_demand_demo.csv
│   ├── events/
│   │   └── event_calendar.csv
│   └── raw/                     # Real Parquet data; ignored by Git
├── docs/
│   ├── phase2_one_page_summary.md
│   ├── design_document.md
│   ├── api_contract.md
│   └── model_card.md
├── fleet/
│   ├── config.py
│   ├── data.py
│   ├── events.py
│   ├── features.py
│   ├── models.py
│   ├── backtest.py
│   └── tracking.py
├── pipeline/
│   ├── train.py
│   ├── monitor_quality.py
│   ├── drift_monitor.py
│   └── dashboard.py
├── service/
│   └── main.py
├── tests/
│   ├── test_api.py
│   ├── test_features.py
│   └── test_drift_monitor.py
├── reports/
│   ├── demo_backtest.csv
│   ├── prediction_quality_monitor.csv
│   └── demand_drift_report.csv
├── notebooks/
├── Makefile
├── Dockerfile
├── requirements.txt
└── .github/
    └── workflows/
        └── ci.yml
```

## Real data setup

1. Download the required NYC TLC monthly Yellow Taxi Parquet files and zone lookup from the NYC TLC Trip Record Data source.
2. Place the Parquet files under `data/raw/`. Do not commit large raw data files.
3. Confirm the historical start and end months with the team.
4. Configure `DATA_START` and `DATA_END` in the environment.
5. Confirm the pickup-to-zone mapping used as a shuttle-demand proxy.
6. Run ingestion, training, and backtesting after the real-data configuration is complete.

TLC taxi pickup counts are only a proxy for shuttle demand, not direct Bluecrest shuttle passenger counts.

## Main commands

| Command | Purpose |
|---|---|
| `python -m pytest -v` | Run automated tests |
| `python -m ruff check .` | Check code quality |
| `python -m pipeline.train --demo` | Run synthetic demo backtesting |
| `python -m pipeline.monitor_quality` | Generate prediction-quality report and log to MLflow |
| `python -m pipeline.drift_monitor` | Run PSI-based demand drift detection |
| `python -m uvicorn service.main:app --reload` | Start FastAPI |
| `python -m streamlit run pipeline/dashboard.py` | Start dashboard |
| `python -m mlflow ui --host 127.0.0.1 --port 5000` | Start MLflow UI |

Other project commands are available through the Makefile.

## Honest evaluation principles

- Use chronological rolling-origin evaluation rather than random train/test splitting.
- Use only information available at each forecast origin.
- Compare candidate models against the seasonal-naive baseline.
- Report event and non-event performance separately when the evaluation data supports it.
- Clearly distinguish synthetic demo results from real-world performance.
- Treat local API metrics and traces as development monitoring, not production service-level guarantees.
- Treat PSI-based distribution changes as drift indicators, not automatic proof of model performance degradation.

## GitHub repository

https://github.com/Lekhya01/FleetSense-Phase2

## Future improvements

- Validate models using the confirmed real historical dataset.
- Improve model performance relative to the seasonal-naive baseline.
- Add persistent API monitoring and alerting.
- Expand prediction-quality checks and automated regression thresholds.
- Improve event-day evaluation using representative event observations.
- Deploy the API and dashboard with production-ready configuration.
- Integrate forecasting, prediction-quality monitoring, and drift detection into an automated pipeline.
