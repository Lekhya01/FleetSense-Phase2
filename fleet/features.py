import pandas as pd

TARGET = "demand"
FEATURES = [
    "hour", "dayofweek", "dayofmonth", "month", "is_weekend",
    "lag_1", "lag_24", "lag_168", "rolling_mean_24", "rolling_mean_168",
    "known_event",
]

def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe per-zone time features. Input must be hourly and sorted."""
    df = frame.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["dayofweek"] = ts.dt.dayofweek
    df["dayofmonth"] = ts.dt.day
    df["month"] = ts.dt.month
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)
    if "known_event" not in df:
        df["known_event"] = False
    df["known_event"] = df["known_event"].astype(int)
    grouped = df.groupby("zone_id", sort=False)[TARGET]
    for lag in (1, 24, 168):
        df[f"lag_{lag}"] = grouped.shift(lag)
    shifted = df.groupby("zone_id", sort=False)[TARGET].shift(1)
    df["rolling_mean_24"] = shifted.groupby(df["zone_id"]).transform(
        lambda s: s.rolling(24, min_periods=1).mean()
    )
    df["rolling_mean_168"] = shifted.groupby(df["zone_id"]).transform(
        lambda s: s.rolling(168, min_periods=1).mean()
    )
    return df

def feature_columns() -> list[str]:
    return FEATURES.copy()
