from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline


@dataclass
class Candidate:
    name: str
    estimator: object

def candidate_models(random_state: int = 42) -> list[Candidate]:
    return [
        Candidate("random_forest", make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=120, max_depth=12, min_samples_leaf=2,
                                  random_state=random_state, n_jobs=-1)
        )),
        Candidate("hist_gradient_boosting", make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08,
                                          l2_regularization=1.0, random_state=random_state)
        )),
    ]

def seasonal_naive(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Use the value 168 hours before each test timestamp for the same zone."""
    history = train.set_index(["zone_id", "timestamp"])["demand"]
    values = []
    for row in test.itertuples():
        prior = pd.Timestamp(row.timestamp) - pd.Timedelta(hours=168)
        value = history.get((row.zone_id, prior), np.nan)
        if pd.isna(value):
            zone_values = train.loc[train.zone_id == row.zone_id, "demand"]
            value = zone_values.tail(168).mean() if not zone_values.empty else 0.0
        values.append(max(0.0, float(value)))
    return np.asarray(values)
