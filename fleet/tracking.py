
import math
from pathlib import Path


def log_run(
    model_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[str] | None = None,
):
    """Log model parameters, evaluation metrics and artifacts to MLflow."""

    try:
        import mlflow
    except ImportError as exc:
        print(f"MLflow logging skipped: {exc}")
        return

    try:
        mlflow.set_experiment("FleetSense-Phase2")

        with mlflow.start_run(run_name=model_name):
            mlflow.log_params({
                key: str(value)
                for key, value in params.items()
                if value is not None
            })

            valid_metrics = {
                key: float(value)
                for key, value in metrics.items()
                if value is not None and math.isfinite(float(value))
            }

            if valid_metrics:
                mlflow.log_metrics(valid_metrics)

            for artifact in artifacts or []:
                artifact_path = Path(artifact)

                if artifact_path.exists():
                    mlflow.log_artifact(str(artifact_path))
                else:
                    print(f"Artifact not found: {artifact}")

            print(f"MLflow run logged: {model_name}")

    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"MLflow logging skipped: {exc}")
