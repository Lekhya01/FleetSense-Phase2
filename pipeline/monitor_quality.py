
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

BACKTEST_FILE = REPORT_DIR / "demo_backtest.csv"
OUTPUT_FILE = REPORT_DIR / "prediction_quality_monitor.csv"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_NAME = "FleetSense-Phase2"


def main():
    if not BACKTEST_FILE.exists():
        raise FileNotFoundError(
            f"Backtest report not found: {BACKTEST_FILE}"
        )

    df = pd.read_csv(BACKTEST_FILE)

    required_columns = {
        "model",
        "fold",
        "segment",
        "segment_value",
        "mae",
        "rmse",
        "wape",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Select overall results from every model and fold.
    overall = df[
        (df["segment"] == "overall")
        & (df["segment_value"] == "all")
    ].copy()

    if overall.empty:
        raise ValueError("No overall backtest metrics found.")

    # Calculate average evaluation metrics across folds.
    summary = (
        overall.groupby("model", as_index=False)
        .agg(
            folds_evaluated=("fold", "nunique"),
            average_mae=("mae", "mean"),
            average_rmse=("rmse", "mean"),
            average_wape=("wape", "mean"),
        )
    )

    # Identify the best model by average MAE.
    best_model = summary.loc[
        summary["average_mae"].idxmin(),
        "model",
    ]

    summary["best_by_mae"] = (
        summary["model"] == best_model
    )

    summary["evaluation_type"] = "synthetic_demo_backtest"
    summary["status"] = "evaluated"

    metric_columns = [
        "average_mae",
        "average_rmse",
        "average_wape",
    ]

    summary[metric_columns] = summary[
        metric_columns
    ].round(4)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save prediction quality report.
    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nPrediction Quality Monitoring Report")
    print("------------------------------------")
    print(summary.to_string(index=False))

    print(f"\nBest model by average MAE: {best_model}")
    print(f"Report saved to: {OUTPUT_FILE}")

    # Configure MLflow.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Log evaluation results for every model.
    for _, row in summary.iterrows():
        with mlflow.start_run(
            run_name=f"quality_monitor_{row['model']}"
        ):
            mlflow.set_tags({
                "task": "prediction_quality_monitoring",
                "evaluation_type": "synthetic_demo_backtest",
                "model": str(row["model"]),
                "best_by_mae": str(bool(row["best_by_mae"])),
            })

            mlflow.log_metrics({
                "average_mae": float(row["average_mae"]),
                "average_rmse": float(row["average_rmse"]),
                "average_wape": float(row["average_wape"]),
                "folds_evaluated": float(row["folds_evaluated"]),
            })

            mlflow.log_artifact(str(OUTPUT_FILE))

            print(
                f"MLflow logged successfully: {row['model']}"
            )

    print("\nPrediction quality monitoring completed.")


if __name__ == "__main__":
    main()
