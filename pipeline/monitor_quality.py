
from pathlib import Path

import mlflow
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

BACKTEST_FILE = REPORT_DIR / "demo_backtest.csv"
OUTPUT_FILE = REPORT_DIR / "prediction_quality_monitor.csv"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_NAME = "FleetSense-Phase2"

BASELINE_MODEL = "seasonal_naive"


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

    # Calculate average metrics across evaluation folds.
    summary = (
        overall.groupby("model", as_index=False)
        .agg(
            folds_evaluated=("fold", "nunique"),
            average_mae=("mae", "mean"),
            average_rmse=("rmse", "mean"),
            average_wape=("wape", "mean"),
        )
    )

    # Rank every model. Lower error means a better rank.
    summary["rank_by_mae"] = (
        summary["average_mae"]
        .rank(method="min")
        .astype(int)
    )

    summary["rank_by_rmse"] = (
        summary["average_rmse"]
        .rank(method="min")
        .astype(int)
    )

    summary["rank_by_wape"] = (
        summary["average_wape"]
        .rank(method="min")
        .astype(int)
    )

    # Identify the best model for each metric.
    best_mae = summary.loc[
        summary["average_mae"].idxmin(), "model"
    ]

    best_rmse = summary.loc[
        summary["average_rmse"].idxmin(), "model"
    ]

    best_wape = summary.loc[
        summary["average_wape"].idxmin(), "model"
    ]

    summary["best_by_mae"] = summary["model"] == best_mae
    summary["best_by_rmse"] = summary["model"] == best_rmse
    summary["best_by_wape"] = summary["model"] == best_wape

    # Select the recommended model using MAE.
    summary["recommended_model"] = (
        summary["model"] == best_mae
    )

    # Compare all models against the Seasonal Naive baseline.
    baseline_rows = summary[
        summary["model"] == BASELINE_MODEL
    ]

    if not baseline_rows.empty:
        baseline_mae = float(
            baseline_rows.iloc[0]["average_mae"]
        )

        baseline_rmse = float(
            baseline_rows.iloc[0]["average_rmse"]
        )

        baseline_wape = float(
            baseline_rows.iloc[0]["average_wape"]
        )

        if baseline_mae != 0:
            summary["mae_change_vs_baseline_pct"] = (
                (summary["average_mae"] - baseline_mae)
                / baseline_mae
                * 100
            )
        else:
            summary["mae_change_vs_baseline_pct"] = float("nan")

        if baseline_rmse != 0:
            summary["rmse_change_vs_baseline_pct"] = (
                (summary["average_rmse"] - baseline_rmse)
                / baseline_rmse
                * 100
            )
        else:
            summary["rmse_change_vs_baseline_pct"] = float("nan")

        if baseline_wape != 0:
            summary["wape_change_vs_baseline_pct"] = (
                (summary["average_wape"] - baseline_wape)
                / baseline_wape
                * 100
            )
        else:
            summary["wape_change_vs_baseline_pct"] = float("nan")

        summary["baseline_comparison"] = "compared_with_seasonal_naive"

    else:
        summary["mae_change_vs_baseline_pct"] = float("nan")
        summary["rmse_change_vs_baseline_pct"] = float("nan")
        summary["wape_change_vs_baseline_pct"] = float("nan")
        summary["baseline_comparison"] = "baseline_not_available"

    # Mark this as a synthetic-data evaluation.
    summary["evaluation_type"] = "synthetic_demo_backtest"
    summary["status"] = "evaluated"

    metric_columns = [
        "average_mae",
        "average_rmse",
        "average_wape",
        "mae_change_vs_baseline_pct",
        "rmse_change_vs_baseline_pct",
        "wape_change_vs_baseline_pct",
    ]

    summary[metric_columns] = summary[
        metric_columns
    ].round(4)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the automated comparison report.
    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nAutomated Model Comparison Report")
    print("---------------------------------")
    print(summary.to_string(index=False))

    print("\nModel selection results")
    print("-----------------------")
    print(f"Best model by MAE:  {best_mae}")
    print(f"Best model by RMSE: {best_rmse}")
    print(f"Best model by WAPE: {best_wape}")
    print(f"Recommended model:  {best_mae}")

    if not baseline_rows.empty:
        trained_models = summary[
            summary["model"] != BASELINE_MODEL
        ]

        if not trained_models.empty:
            best_trained = trained_models.loc[
                trained_models["average_mae"].idxmin()
            ]

            improvement = (
                (baseline_mae - float(best_trained["average_mae"]))
                / baseline_mae
                * 100
                if baseline_mae != 0
                else 0.0
            )

            if improvement > 0:
                print(
                    f"\nBest trained model {best_trained['model']} "
                    f"improves MAE over the baseline by "
                    f"{improvement:.2f}%."
                )
            else:
                print(
                    f"\nNo trained model beats the Seasonal Naive "
                    f"baseline on MAE. Best trained model: "
                    f"{best_trained['model']}."
                )

    print(f"\nReport saved to: {OUTPUT_FILE}")

    # Configure MLflow tracking.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Log comparison results for every model.
    for _, row in summary.iterrows():
        with mlflow.start_run(
            run_name=f"automated_comparison_{row['model']}"
        ):
            mlflow.set_tags({
                "task": "automated_model_comparison",
                "evaluation_type": "synthetic_demo_backtest",
                "model": str(row["model"]),
                "recommended_model": str(
                    bool(row["recommended_model"])
                ),
                "baseline_model": BASELINE_MODEL,
            })

            mlflow.log_metrics({
                "average_mae": float(row["average_mae"]),
                "average_rmse": float(row["average_rmse"]),
                "average_wape": float(row["average_wape"]),
                "rank_by_mae": float(row["rank_by_mae"]),
                "rank_by_rmse": float(row["rank_by_rmse"]),
                "rank_by_wape": float(row["rank_by_wape"]),
                "folds_evaluated": float(row["folds_evaluated"]),
            })

            mlflow.log_artifact(str(OUTPUT_FILE))

            print(
                f"MLflow comparison logged: {row['model']}"
            )

    print("\nAutomated model comparison completed.")


if __name__ == "__main__":
    main()
