
import os
import time
from datetime import UTC, datetime

import joblib
import mlflow
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query, Request

from fleet.config import DATA_DIR, EVENT_CALENDAR, HORIZON_HOURS, MODEL_DIR
from fleet.events import add_event_flags, load_event_calendar
from fleet.features import feature_columns

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

MLFLOW_EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "FleetSense-Phase2",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Disable tracing in GitHub Actions unless explicitly configured otherwise.
MLFLOW_TRACING_ENABLED = (
    os.getenv("GITHUB_ACTIONS", "").lower() != "true"
    and os.getenv("MLFLOW_TRACING_ENABLED", "true").lower() == "true"
)


def configure_mlflow():
    """Configure MLflow lazily without blocking API startup."""
    if not MLFLOW_TRACING_ENABLED:
        return False

    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        return True
    except (
        mlflow.exceptions.MlflowException,
        requests.exceptions.RequestException,
    ):
        return False


def forecast_trace(func):
    """Enable forecast tracing outside GitHub Actions."""
    if MLFLOW_TRACING_ENABLED:
        return mlflow.trace(name="fleet_forecast")(func)

    return func


# FastAPI application
app = FastAPI(
    title="FleetSense Forecast API",
    version="2.0.0",
    description="Seven-day hourly zone demand forecast with event flags.",
)


# In-memory API monitoring metrics
api_metrics = {
    "total_requests": 0,
    "failed_requests": 0,
    "total_latency_ms": 0.0,
    "max_latency_ms": 0.0,
}


@app.middleware("http")
async def monitor_api_requests(request: Request, call_next):
    """Track API request counts, failures, and response latency."""
    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency_ms = (time.perf_counter() - start_time) * 1000

        api_metrics["total_requests"] += 1

        if status_code >= 400:
            api_metrics["failed_requests"] += 1

        api_metrics["total_latency_ms"] += latency_ms
        api_metrics["max_latency_ms"] = max(
            api_metrics["max_latency_ms"],
            latency_ms,
        )


@app.get("/metrics")
def get_metrics():
    """Return API request and latency metrics."""
    total = api_metrics["total_requests"]

    average_latency = (
        api_metrics["total_latency_ms"] / total
        if total > 0
        else 0.0
    )

    return {
        "total_requests": total,
        "failed_requests": api_metrics["failed_requests"],
        "average_latency_ms": round(average_latency, 2),
        "max_latency_ms": round(api_metrics["max_latency_ms"], 2),
    }


def _load_history():
    """Load clean demand history or fall back to demo data."""
    clean = DATA_DIR / "clean" / "hourly_demand.csv"
    demo = DATA_DIR / "demo" / "hourly_demand_demo.csv"

    path = clean if clean.exists() else demo

    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail="No hourly demand history configured",
        )

    return pd.read_csv(path, parse_dates=["timestamp"])


@app.get("/health")
def health():
    """Return API health status."""
    return {
        "status": "ok",
        "version": "2.0.0",
    }


@app.get("/forecast")
@forecast_trace
def forecast(
    zone_id: int = Query(..., gt=0),
    start: datetime | None = None,
):
    """Generate a recursive 168-hour demand forecast."""
    configure_mlflow()

    history = _load_history()
    zone = history[history.zone_id == zone_id].copy()

    if zone.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown zone_id: {zone_id}",
        )

    zone["timestamp"] = pd.to_datetime(
        zone["timestamp"],
        utc=True,
    )
    zone = zone.sort_values("timestamp")

    start_ts = pd.Timestamp(start or datetime.now(UTC))

    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")

    start_ts = start_ts.floor("h")

    calendar = load_event_calendar(EVENT_CALENDAR)

    model_path = MODEL_DIR / "hist_gradient_boosting.joblib"

    model_name = "seasonal_naive_fallback"
    model = joblib.load(model_path) if model_path.exists() else None

    # Generate future timestamps and event flags.
    future = pd.DataFrame(
        {
            "zone_id": zone_id,
            "timestamp": [
                start_ts + pd.Timedelta(hours=i)
                for i in range(HORIZON_HOURS)
            ],
        }
    )

    future = add_event_flags(future, calendar)

    event_flags = dict(
        zip(
            future["timestamp"],
            future["known_event"].astype(int),
        )
    )

    # Store historical and predicted demand together.
    history_values = (
        zone.set_index("timestamp")["demand"]
        .astype(float)
        .to_dict()
    )

    initial_values = list(zone["demand"].astype(float))

    rows = []
    feature_names = feature_columns()

    for step in range(HORIZON_HOURS):
        ts = start_ts + pd.Timedelta(hours=step)

        # Lag features.
        lag1 = history_values.get(
            ts - pd.Timedelta(hours=1),
            initial_values[-1],
        )

        lag24 = history_values.get(
            ts - pd.Timedelta(hours=24),
            lag1,
        )

        lag168 = history_values.get(
            ts - pd.Timedelta(hours=168),
            float(np.mean(initial_values[-168:])),
        )

        # Rolling averages.
        previous_values = [
            history_values[t]
            for t in sorted(history_values)
            if t < ts
        ]

        rolling24 = float(np.mean(previous_values[-24:]))
        rolling168 = float(np.mean(previous_values[-168:]))

        known_event = event_flags.get(ts, 0)

        feature_row = {
            "hour": ts.hour,
            "dayofweek": ts.dayofweek,
            "dayofmonth": ts.day,
            "month": ts.month,
            "is_weekend": int(ts.dayofweek >= 5),
            "lag_1": lag1,
            "lag_24": lag24,
            "lag_168": lag168,
            "rolling_mean_24": rolling24,
            "rolling_mean_168": rolling168,
            "known_event": known_event,
        }

        features = pd.DataFrame(
            [[feature_row[name] for name in feature_names]],
            columns=feature_names,
        )

        if model is not None:
            prediction = float(model.predict(features)[0])
        else:
            prediction = float(lag168)

        prediction = max(0.0, prediction)

        rows.append(
            {
                "zone_id": zone_id,
                "timestamp": ts,
                "demand": prediction,
            }
        )

        # Use prediction for the next forecast hour.
        history_values[ts] = prediction

    if model is not None:
        model_name = "hist_gradient_boosting"

    result = pd.DataFrame(rows)
    result = add_event_flags(result, calendar)

    forecasts = [
        {
            "timestamp": pd.Timestamp(r.timestamp).isoformat(),
            "predicted_demand": round(float(r.demand), 2),
            "known_event": bool(r.known_event),
            "event_names": [
                x for x in str(r.event_names).split("|") if x
            ],
        }
        for r in result.itertuples()
    ]

    return {
        "zone_id": zone_id,
        "forecast_start": start_ts.isoformat(),
        "horizon_hours": HORIZON_HOURS,
        "model": model_name,
        "forecasts": forecasts,
    }
