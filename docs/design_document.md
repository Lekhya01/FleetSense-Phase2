# Phase 2 Design Document

## Forecast target
`demand` = number of observed pickups/trips for a zone in one hourly bucket, used as a demand proxy. For the Bluecrest scenario, this is a proxy derived from the agreed dataset and must not be described as actual shuttle boardings unless the team receives shuttle data.

## Features
- Calendar: hour, day of week, day of month, month, weekend flag.
- Lags: 1, 24, 168 hours.
- Rolling statistics: 24-hour and 168-hour rolling means, shifted by one hour to prevent leakage.
- Public holiday flag: reserved input feature; populate from an approved dated holiday source before final training.
- Client event features: `known_event`, event names, and event type from the dated event calendar.

## Models
1. Seasonal-naive: same zone/hour demand from 168 hours earlier.
2. Random Forest regressor.
3. HistGradientBoosting regressor.

The two ML model families are compared with the seasonal-naive baseline. LightGBM may replace/add a candidate if the team installs and pins it.

## Validation plan
- Chronological rolling-origin evaluation, at least three folds.
- No random split.
- For every fold, train only on observations before the forecast origin and score the following horizon.
- Report MAE, RMSE and WAPE overall, by zone group, hour band, and event/non-event day.
- Seasonal-naive is reported beside every model.
- Do not claim a model beats baseline unless the measured backtest confirms it.

## Leakage controls
All lag and rolling features are shifted. Event calendar data is allowed only if the event was already published/known at forecast time. No future observed demand, target-derived future values, or post-origin data may enter features.

## Experiment tracking
When MLflow is available, log model name, hyperparameters, data-window metadata, fold metrics and serialized model artifact. Keep synthetic demo runs labelled as demo.

## API
`GET /forecast?zone_id=<integer>&start=<ISO-8601 optional>` returns 168 hourly rows with demand prediction and event metadata. Validate zone IDs and timestamps. See `api_contract.md`.
