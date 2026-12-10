import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / os.getenv("DATA_DIR", "data")
DEMO_DATA = DATA_DIR / "demo" / "hourly_demand_demo.csv"
EVENT_CALENDAR = ROOT / os.getenv("EVENT_CALENDAR", "data/events/event_calendar.csv")
MODEL_DIR = ROOT / os.getenv("MODEL_DIR", "artifacts")
RAW_DIR = DATA_DIR / "raw"
HORIZON_HOURS = 7 * 24
