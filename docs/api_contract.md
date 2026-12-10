# Prediction API contract

## GET `/forecast`

Query parameters:
- `zone_id` (required integer): positive operating zone identifier.
- `start` (optional ISO-8601 datetime): first forecast hour; defaults to current UTC hour rounded down.

Response:
```json
{
  "zone_id": 132,
  "forecast_start": "2026-12-10T09:00:00+00:00",
  "horizon_hours": 168,
  "model": "seasonal_naive_fallback",
  "forecasts": [
    {
      "timestamp": "2026-12-10T09:00:00+00:00",
      "predicted_demand": 12.4,
      "known_event": false,
      "event_names": []
    }
  ]
}
```

Errors:
- `422`: invalid query parameter.
- `404`: unknown zone when a trained zone list is configured.
- `503`: model/data unavailable and fallback disabled.

The API returns event flags from `data/events/event_calendar.csv`. Replace the sample calendar with the client's approved dated calendar before acceptance testing.
