import pandas as pd

from fleet.features import build_features


def test_rolling_feature_is_shifted_no_current_target_leakage():
    rows = []
    for i in range(180):
        rows.append({"zone_id": 1, "timestamp": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=i),
                     "demand": i + 1, "known_event": False})
    out = build_features(pd.DataFrame(rows))
    # At hour 25, rolling 24-hour mean uses hours 1..24, not current hour 25.
    assert out.loc[24, "rolling_mean_24"] == sum(range(1, 25)) / 24
