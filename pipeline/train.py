
import argparse
from pathlib import Path

import joblib

from fleet.backtest import run_backtest
from fleet.config import DATA_DIR, EVENT_CALENDAR, MODEL_DIR
from fleet.data import ingest_tlc, load_demo
from fleet.events import add_event_flags, load_event_calendar
from fleet.features import build_features, feature_columns
from fleet.models import candidate_models
from fleet.tracking import log_run


def get_data(demo: bool):
    if demo:
        frame = load_demo()
    else:
        clean = DATA_DIR / "clean" / "hourly_demand.csv"
        frame = (
            __import__("pandas").read_csv(clean, parse_dates=["timestamp"])
            if clean.exists()
            else ingest_tlc()
        )

    calendar = load_event_calendar(EVENT_CALENDAR)
    return add_event_flags(frame, calendar).drop(
        columns=["date"], errors="ignore"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--demo", action="store_true",
                        help="Run demo backtesting")

    parser.add_argument("--backtest", action="store_true",
                        help="Run production-data backtesting")

    parser.add_argument("--train-demo", action="store_true",
                        help="Train models using synthetic demo data")

    args = parser.parse_args()

    if args.demo and args.train_demo:
        parser.error("Choose either --demo or --train-demo")

    demo_mode = args.demo or args.train_demo
    frame = get_data(demo_mode)

    # Backtesting
    if args.backtest or args.demo:
        results = run_backtest(
            frame,
            folds=3,
            horizon_hours=168
        )

        out = Path("reports")
        out.mkdir(exist_ok=True)

        filename = "demo_backtest.csv" if args.demo else "backtest.csv"
        results.to_csv(out / filename, index=False)

        print(
            results.groupby(
                ["model", "segment", "segment_value"]
            )[["mae", "rmse", "wape"]].mean().to_string()
        )
        return

    # Model training
    features = build_features(frame).dropna(
        subset=["lag_168"]
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for candidate in candidate_models():
        candidate.estimator.fit(
            features[feature_columns()],
            features["demand"]
        )

        path = MODEL_DIR / f"{candidate.name}.joblib"
        joblib.dump(candidate.estimator, path)

        log_run(
            candidate.name,
            {"rows": len(features), "demo": demo_mode},
            {},
            [str(path)]
        )

        print(f"Saved {path}")


if __name__ == "__main__":
    main()
