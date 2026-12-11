

import argparse
import hashlib
from pathlib import Path

import joblib
import pandas as pd

from fleet.backtest import run_backtest
from fleet.config import DATA_DIR, DEMO_DATA, EVENT_CALENDAR, MODEL_DIR
from fleet.data import ingest_tlc, load_demo
from fleet.events import add_event_flags, load_event_calendar
from fleet.features import build_features, feature_columns
from fleet.models import candidate_models
from fleet.tracking import log_run


def get_data(demo: bool):
    """Load demand data and add event flags."""

    if demo:
        frame = load_demo()
    else:
        clean = DATA_DIR / "clean" / "hourly_demand.csv"

        if clean.exists():
            frame = pd.read_csv(
                clean,
                parse_dates=["timestamp"]
            )
        else:
            frame = ingest_tlc()

    calendar = load_event_calendar(EVENT_CALENDAR)

    return add_event_flags(
        frame,
        calendar
    ).drop(columns=["date"], errors="ignore")


def get_dataset_version(demo: bool) -> str:
    """Generate a SHA-256 fingerprint for the source dataset."""

    if demo:
        dataset_path = DEMO_DATA
    else:
        clean = DATA_DIR / "clean" / "hourly_demand.csv"
        dataset_path = clean if clean.exists() else None

    if dataset_path is None or not dataset_path.exists():
        return "dataset-file-not-available"

    sha256 = hashlib.sha256()

    with open(dataset_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def log_backtest_results(results, dataset_version, demo_mode, report_path):
    """Log overall evaluation metrics for every backtested model."""

    overall = results[
        results["segment"] == "overall"
    ]

    if overall.empty:
        print("No overall backtest results available for MLflow.")
        return

    for model_name, model_results in overall.groupby("model"):

        metrics = {
            f"mean_{metric}": model_results[metric].mean()
            for metric in ["mae", "rmse", "wape"]
        }

        params = {
            "model_name": model_name,
            "folds": 3,
            "horizon_hours": 168,
            "dataset_version": dataset_version,
            "dataset_mode": "demo" if demo_mode else "production",
        }

        log_run(
            model_name=model_name,
            params=params,
            metrics=metrics,
            artifacts=[str(report_path)]
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo backtesting"
    )

    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Run production-data backtesting"
    )

    parser.add_argument(
        "--train-demo",
        action="store_true",
        help="Train models using synthetic demo data"
    )

    args = parser.parse_args()

    if args.demo and args.train_demo:
        parser.error("Choose either --demo or --train-demo")

    if not (args.demo or args.backtest or args.train_demo):
        parser.error(
            "Choose --demo, --backtest or --train-demo"
        )

    demo_mode = args.demo or args.train_demo

    frame = get_data(demo_mode)

    dataset_version = get_dataset_version(demo_mode)

    print("Dataset version:", dataset_version)

    # Backtesting
    if args.backtest or args.demo:

        results = run_backtest(
            frame,
            folds=3,
            horizon_hours=168
        )

        output_dir = Path("reports")
        output_dir.mkdir(exist_ok=True)

        filename = (
            "demo_backtest.csv"
            if args.demo
            else "backtest.csv"
        )

        report_path = output_dir / filename

        results.to_csv(
            report_path,
            index=False
        )

        print("\nBacktest results:")

        if not results.empty:
            print(
                results.groupby(
                    ["model", "segment", "segment_value"]
                )[["mae", "rmse", "wape"]]
                .mean()
                .to_string()
            )

            log_backtest_results(
                results,
                dataset_version,
                demo_mode,
                report_path
            )

        print("\nBacktest and MLflow logging completed.")

        return

    # Model training
    features = build_features(frame).dropna(
        subset=["lag_168"]
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for candidate in candidate_models():

        candidate.estimator.fit(
            features[feature_columns()],
            features["demand"]
        )

        model_path = MODEL_DIR / f"{candidate.name}.joblib"

        joblib.dump(
            candidate.estimator,
            model_path
        )

        params = {
            "model_name": candidate.name,
            "training_rows": len(features),
            "demo_mode": demo_mode,
            "dataset_version": dataset_version,
            "feature_count": len(feature_columns()),
            "features": ",".join(feature_columns()),
        }

        log_run(
            model_name=candidate.name,
            params=params,
            metrics={},
            artifacts=[str(model_path)]
        )

        print(f"Saved model: {model_path}")

    print("\nModel training completed.")


if __name__ == "__main__":
    main()
