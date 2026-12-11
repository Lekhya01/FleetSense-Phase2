
from datetime import datetime, timedelta
from itertools import pairwise

from fastapi.testclient import TestClient

from service.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["version"] == "2.0.0"


def test_forecast_returns_168_hours():
    response = client.get(
        "/forecast",
        params={
            "zone_id": 132,
            "start": "2026-12-11T12:00:00+00:00",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["zone_id"] == 132
    assert data["horizon_hours"] == 168
    assert len(data["forecasts"]) == 168


def test_forecast_demand_is_non_negative():
    response = client.get(
        "/forecast",
        params={
            "zone_id": 132,
            "start": "2026-12-11T12:00:00+00:00",
        },
    )

    assert response.status_code == 200

    forecasts = response.json()["forecasts"]

    for item in forecasts:
        assert item["predicted_demand"] >= 0


def test_forecast_timestamps_are_hourly():
    response = client.get(
        "/forecast",
        params={
            "zone_id": 132,
            "start": "2026-12-11T12:00:00+00:00",
        },
    )

    assert response.status_code == 200

    forecasts = response.json()["forecasts"]

    timestamps = [
        datetime.fromisoformat(item["timestamp"])
        for item in forecasts
    ]

    assert len(timestamps) == 168

    for current, following in pairwise(timestamps):
        assert following - current == timedelta(hours=1)


def test_forecast_detects_demo_event():
    response = client.get(
        "/forecast",
        params={
            "zone_id": 132,
            "start": "2026-12-11T12:00:00+00:00",
        },
    )

    assert response.status_code == 200

    forecasts = response.json()["forecasts"]

    event_forecasts = [
        item
        for item in forecasts
        if item["timestamp"].startswith("2026-12-12")
    ]

    assert len(event_forecasts) == 24

    for item in event_forecasts:
        assert item["known_event"] is True
        assert "Demo Arena Concert" in item["event_names"]


def test_invalid_zone_returns_404():
    response = client.get(
        "/forecast",
        params={"zone_id": 999999},
    )

    assert response.status_code == 404
