# FleetSense Phase 2 — One-page brief

## Goal

Build a forecasting and prediction service that estimates hourly demand for each operating zone for the next seven days. The system will create time-based features, compare at least two model families against a seasonal-naive baseline, evaluate forecasts through chronological rolling-origin backtesting, and expose validated predictions through a documented FastAPI endpoint. The forecast must include a known-event flag and event name from the client's dated event calendar.

## Data window

The source described in the Phase 2 brief is the NYC Taxi and Limousine Commission (TLC) monthly trip-record Parquet data, with zone lookup data. **The exact historical start and end months are not specified in the brief supplied to this project.** Confirm the team's selected months in Team Workspace and record them as `DATA_START` and `DATA_END` before training or reporting final metrics. Raw files belong in `data/raw/` and must not be committed. The included `data/demo/hourly_demand_demo.csv` is synthetic smoke-test data only; it is not the official training window or client data.

## Business question

For Bluecrest Arena Transit, how accurately can we forecast hourly demand by zone for the next seven days, and how does forecast error differ between known event days and ordinary days, so the logistics coordinator can plan shuttles and drivers ahead of demand spikes? Success means the event flag on every forecast matches the dated client calendar and the backtest reports event-day and non-event-day error separately.

**Client rule:** Every forecast carries a known-event flag sourced from the dated event calendar. Do not infer or fabricate events.
