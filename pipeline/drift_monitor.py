
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "demo" / "hourly_demand_demo.csv"
REPORT_DIR = ROOT / "reports"
OUTPUT_FILE = REPORT_DIR / "demand_drift_report.csv"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MLFLOW_EXPERIMENT_NAME = "FleetSense-Phase2"

PSI_LOW_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.20
REFERENCE_QUANTILES = 10


def calculate_psi(reference, current):
    """Calculate Population Stability Index using reference quantiles."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Both datasets must contain observations.")

    quantiles = np.linspace(
        0,
        1,
        REFERENCE_QUANTILES + 1,
    )

    internal_edges = np.unique(
        np.quantile(reference, quantiles)
    )

    bins = np.concatenate(
        (
            [-np.inf],
            internal_edges[1:-1],
            [np.inf],
        )
    )

    reference_counts, _ = np.histogram(reference, bins=bins)
    current_counts, _ = np.histogram(current, bins=bins)

    epsilon = 1e-6

    reference_pct = (
        reference_counts / len(reference)
    )

    current_pct = (
        current_counts / len(current)
    )

    reference_pct = np.where(
        reference_pct == 0,
        epsilon,
        reference_pct,
    )

    current_pct = np.where(
        current_pct == 0,
        epsilon,
        current_pct,
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def classify_drift(psi):
    """Classify drift based on PSI thresholds."""

    if psi < PSI_LOW_THRESHOLD:
        return "low"

    if psi < PSI_HIGH_THRESHOLD:
        return "moderate"

    return "high"


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Demand dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["timestamp"],
    )

    required_columns = {
        "zone_id",
        "timestamp",
        "demand",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        utc=True,
        errors="coerce",
    )

    df["demand"] = pd.to_numeric(
        df["demand"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["zone_id", "timestamp", "demand"]
    ).sort_values("timestamp")

    if df.empty:
        raise ValueError("No valid demand observations found.")

    if not np.isfinite(df["demand"]).all():
        raise ValueError("Demand contains non-finite values.")

    if (df["demand"] < 0).any():
        raise ValueError("Demand cannot contain negative values.")

    # Use the latest seven calendar days as the comparison period.
    latest_date = df["timestamp"].max().normalize()
    current_start = latest_date - pd.Timedelta(days=6)

    reference = df[
        df["timestamp"] < current_start
    ].copy()

    current = df[
        df["timestamp"] >= current_start
    ].copy()

    if reference.empty or current.empty:
        raise ValueError(
            "Insufficient data for reference/current comparison."
        )

    print("Demand Drift Detection")
    print("----------------------")
    print(f"Reference period: {reference['timestamp'].min()} to "
          f"{reference['timestamp'].max()}")
    print(f"Current period:   {current['timestamp'].min()} to "
          f"{current['timestamp'].max()}")

    results = []

    for zone_id in sorted(df["zone_id"].unique()):
        reference_zone = reference[
            reference["zone_id"] == zone_id
        ]

        current_zone = current[
            current["zone_id"] == zone_id
        ]

        if reference_zone.empty or current_zone.empty:
            print(f"Skipping zone {zone_id}: insufficient observations.")
            continue

        psi = calculate_psi(
            reference_zone["demand"],
            current_zone["demand"],
        )

        status = classify_drift(psi)

        results.append({
            "zone_id": int(zone_id),
            "reference_rows": len(reference_zone),
            "current_rows": len(current_zone),
            "reference_mean_demand": reference_zone["demand"].mean(),
            "current_mean_demand": current_zone["demand"].mean(),
            "psi": psi,
            "drift_status": status,
            "evaluation_type": "synthetic_demo_data",
        })

    if not results:
        raise ValueError("No zones could be evaluated.")

    report = pd.DataFrame(results)

    report["reference_mean_demand"] = report[
        "reference_mean_demand"
    ].round(3)

    report["current_mean_demand"] = report[
        "current_mean_demand"
    ].round(3)

    report["psi"] = report["psi"].round(4)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDrift Monitoring Report")
    print("-----------------------")
    print(report.to_string(index=False))

    print("\nDrift Summary")
    print("-------------")
    print(f"Zones evaluated: {len(report)}")
    print(
        f"Low drift: {(report['drift_status'] == 'low').sum()}"
    )
    print(
        f"Moderate drift: "
        f"{(report['drift_status'] == 'moderate').sum()}"
    )
    print(
        f"High drift: {(report['drift_status'] == 'high').sum()}"
    )

    print(f"\nReport saved to: {OUTPUT_FILE}")

    # Log drift monitoring results to MLflow.
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(
        run_name="demand_drift_monitoring"
    ):
        mlflow.set_tags({
            "task": "demand_drift_detection",
            "method": "population_stability_index",
            "evaluation_type": "synthetic_demo_data",
        })

        mlflow.log_metrics({
            "zones_evaluated": float(len(report)),
            "average_psi": float(report["psi"].mean()),
            "maximum_psi": float(report["psi"].max()),
            "high_drift_zones": float(
                (report["drift_status"] == "high").sum()
            ),
            "moderate_drift_zones": float(
                (report["drift_status"] == "moderate").sum()
            ),
            "low_drift_zones": float(
                (report["drift_status"] == "low").sum()
            ),
        })

        mlflow.log_artifact(str(OUTPUT_FILE))

    print("\nMLflow drift monitoring logged successfully.")


if __name__ == "__main__":
    main()
