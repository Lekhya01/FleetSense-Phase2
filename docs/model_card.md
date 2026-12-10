# Model Card — FleetSense Phase 2

## Intended use
Seven-day hourly zone-level demand planning support for a simulated arena shuttle operator. Forecasts are decision support, not an automated dispatch instruction.

## Training data
NYC TLC monthly trip-record Parquet files and zone lookup are specified by the project brief. The team's exact start/end months must be confirmed in Team Workspace. Included demo data is synthetic and must not be used for production claims.

## Target
Hourly trip/pickup count by zone, treated as a demand proxy.

## Evaluation
Use at least three chronological rolling-origin folds. Report MAE, RMSE and WAPE overall, by zone group, hour band, and event/non-event day. Compare every candidate with seasonal-naive. Populate this section with measured results after real-data backtesting.

## Known weaknesses
- TLC taxi activity is not the same as arena shuttle ridership.
- Event calendar completeness and publication timing affect event flags.
- Sparse zones and unusual one-off events may produce high error.
- Holidays/weather/traffic/venue capacity may not be represented unless approved data is added.
- Synthetic demo metrics are not representative of production performance.

## Responsible use
Show event flags and forecast uncertainty/limitations to the operator. Keep a human in the dispatch decision loop.
