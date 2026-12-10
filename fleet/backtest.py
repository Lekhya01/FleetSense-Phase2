import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from fleet.features import build_features, feature_columns
from fleet.models import candidate_models, seasonal_naive


def score(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(0, np.asarray(y_pred, dtype=float))
    denom = np.abs(y_true).sum()
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "wape": float(np.abs(y_true - y_pred).sum() / denom) if denom else None,
    }

def rolling_origin_splits(frame: pd.DataFrame, folds: int = 3, horizon_hours: int = 168):
    """Global chronological folds; train is strictly before each test interval."""
    timestamps = sorted(pd.to_datetime(frame.timestamp, utc=True).unique())
    if len(timestamps) <= folds * horizon_hours:
        raise ValueError("Not enough hourly history for requested folds and horizon")
    first_origin_idx = len(timestamps) - folds * horizon_hours
    for fold in range(folds):
        origin_idx = first_origin_idx + fold * horizon_hours
        origin = timestamps[origin_idx]
        end_idx = min(origin_idx + horizon_hours, len(timestamps))
        end = timestamps[end_idx] if end_idx < len(timestamps) else timestamps[-1] + pd.Timedelta(hours=1)
        train = frame[pd.to_datetime(frame.timestamp, utc=True) < origin].copy()
        test = frame[(pd.to_datetime(frame.timestamp, utc=True) >= origin) &
                     (pd.to_datetime(frame.timestamp, utc=True) < end)].copy()
        if not train.empty and not test.empty:
            yield fold + 1, train, test

def segmented_metrics(test: pd.DataFrame, prediction: np.ndarray, model_name: str, fold: int):
    scored = test.copy()
    scored["prediction"] = np.maximum(0, prediction)
    scored["event_segment"] = np.where(scored.get("known_event", False), "event_day", "non_event_day")
    scored["hour_band"] = pd.cut(pd.to_datetime(scored.timestamp, utc=True).dt.hour,
                                 bins=[-1, 5, 11, 17, 23],
                                 labels=["overnight", "morning", "afternoon", "evening"])
    rows = []
    for segment_col in ["event_segment", "hour_band", "zone_id"]:
        for key, part in scored.groupby(segment_col, observed=True):
            rows.append({"model": model_name, "fold": fold, "segment": segment_col,
                         "segment_value": str(key), **score(part.demand, part.prediction)})
    rows.append({"model": model_name, "fold": fold, "segment": "overall",
                 "segment_value": "all", **score(scored.demand, scored.prediction)})
    return rows

def run_backtest(frame: pd.DataFrame, folds: int = 3, horizon_hours: int = 168):
    enriched = build_features(frame)
    results = []
    for fold, train_raw, test_raw in rolling_origin_splits(frame, folds, horizon_hours):
        train_feat = enriched.loc[train_raw.index].dropna(subset=["lag_168"])
        test_feat = enriched.loc[test_raw.index].copy()
        # Model features at each test timestamp are based only on historical observed values.
        # For a strict multi-step deployment backtest, recursively update lags with predictions.
        test_feat = test_feat.dropna(subset=["lag_168"])
        if train_feat.empty or test_feat.empty:
            continue
        base_pred = seasonal_naive(train_raw, test_feat)
        results += segmented_metrics(test_feat, base_pred, "seasonal_naive", fold)
        X_train = train_feat[feature_columns()]
        y_train = train_feat["demand"]
        X_test = test_feat[feature_columns()]
        for candidate in candidate_models():
            candidate.estimator.fit(X_train, y_train)
            pred = candidate.estimator.predict(X_test)
            results += segmented_metrics(test_feat, pred, candidate.name, fold)
    return pd.DataFrame(results)
