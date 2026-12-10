from pathlib import Path

import pandas as pd

REQUIRED_EVENT_COLUMNS = {"event_date", "event_name"}

def load_event_calendar(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=["event_date", "event_name", "event_type"])
    events = pd.read_csv(path)
    missing = REQUIRED_EVENT_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Event calendar missing columns: {sorted(missing)}")
    events["event_date"] = pd.to_datetime(events["event_date"], errors="raise").dt.date
    if "event_type" not in events:
        events["event_type"] = "scheduled"
    return events

def add_event_flags(frame: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["timestamp"]).dt.date
    if calendar.empty:
        result["known_event"] = False
        result["event_names"] = ""
        result["event_type"] = ""
        return result
    daily = (calendar.groupby("event_date")
             .agg(event_names=("event_name", lambda s: "|".join(sorted(set(map(str, s))))),
                  event_type=("event_type", lambda s: "|".join(sorted(set(map(str, s))))))
             .reset_index())
    daily = daily.rename(columns={"event_date": "date"})
    result = result.merge(daily, on="date", how="left")
    result["known_event"] = result["event_names"].notna()
    result["event_names"] = result["event_names"].fillna("")
    result["event_type"] = result["event_type"].fillna("")
    return result
