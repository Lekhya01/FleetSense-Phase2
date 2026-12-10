# FleetSense Phase 2 — Forecasting Models and Prediction Service

**Release:** v2.0.0  
**Project period:** 7 Dec 2026 – 7 Jan 2027  
**Client scenario:** Bluecrest Arena Transit, Brooklyn, NY

FleetSense Phase 2 is a starter implementation for hourly demand forecasting by zone for the next seven days. It includes event-calendar features, a seasonal-naive baseline, two candidate model families, rolling-origin backtesting, optional MLflow tracking, and a FastAPI prediction service.

> **Important data note:** The brief identifies NYC TLC monthly Parquet trip records but does not specify the team's exact historical data window. Set `DATA_START` and `DATA_END` in `.env`/environment variables after confirming the team's selected months in Team Workspace. The included CSV files are clearly marked as small synthetic demo data and are only for local smoke tests.

## Business question

For Bluecrest Arena Transit: **How accurately can we forecast hourly shuttle demand by zone over the next seven days, and how does forecast error differ between known event days and ordinary days, so operations can plan vehicles and drivers before demand spikes?**

Every forecast row carries `known_event` and `event_names`, sourced from the dated event calendar. The backtest reports event-day and non-event-day metrics separately.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
make test
make demo
```

If `make` is unavailable, run the commands shown in the Makefile manually.

## Run the API

```bash
uvicorn service.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive OpenAPI documentation.

Example:
```bash
curl "http://127.0.0.1:8000/forecast?zone_id=132"
```

The demo service uses a trained local model when one is available; otherwise it returns a transparent seasonal-naive fallback so the API can be explored before real TLC data is configured.

## Project structure

```text
FleetSense_Phase2/
├── data/
│   ├── demo/hourly_demand_demo.csv
│   ├── events/event_calendar.csv
│   └── raw/                 # real Parquet data; ignored by Git
├── docs/
│   ├── phase2_one_page_summary.md
│   ├── design_document.md
│   ├── api_contract.md
│   └── model_card.md
├── fleet/                   # reusable forecasting package
│   ├── config.py
│   ├── data.py
│   ├── events.py
│   ├── features.py
│   ├── models.py
│   ├── backtest.py
│   └── tracking.py
├── pipeline/
│   └── train.py
├── service/
│   └── main.py
├── tests/
├── notebooks/               # exploration only; keep outputs cleared
├── Makefile
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

## Real data setup

1. Download the required NYC TLC monthly Yellow Taxi Parquet files and zone lookup from the NYC TLC Trip Record Data source.
2. Put Parquet files under `data/raw/` (do not commit them).
3. Confirm the exact start/end months with the team and record them in `DATA_START` and `DATA_END`.
4. Implement/confirm the pickup-to-zone mapping appropriate to the team's shuttle-demand proxy. TLC taxi pickup counts are a proxy, not direct Bluecrest shuttle passenger counts.
5. Run `make ingest`, then `make train` and `make backtest`.

## Main commands

| Command | Purpose |
|---|---|
| `make test` | Run pytest |
| `make lint` | Run Ruff |
| `make demo` | Run a local synthetic-data training/backtest smoke test |
| `make train` | Train candidate models on configured data |
| `make backtest` | Rolling-origin evaluation |
| `make api` | Start FastAPI |
| `make ingest` | Build hourly zone demand from configured Parquet files |

## Honest evaluation rules

- Features at forecast origin use only information available at that time.
- The event calendar is joined by forecast timestamp/date; event flags are known only for events already published in the calendar.
- Backtesting uses chronological rolling-origin folds, never random train/test splitting.
- Every candidate is compared with seasonal-naive.
- Results are segmented by event/non-event day, zone group, and hour band.
- Synthetic demo results are not client-performance claims.

## Run the Streamlit Dashboard

Run locally with: `python -m streamlit run pipeline/dashboard.py`

Live dashboard: https://lekhya01-fleetsense-phase2-pipelinedashboard-xdkb4f.streamlit.app/

Note: The dashboard uses synthetic demo data.
