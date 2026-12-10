
def log_run(
    model_name: str,
    params: dict,
    metrics: dict,
    artifacts: list[str] | None = None,
):
    """Log to MLflow if configured; training remains usable without a tracking server."""

    try:
        import mlflow
    except ImportError as exc:
        print(f"MLflow logging skipped: {exc}")
        return

    try:
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(params)

            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if value is not None
                }
            )

            for artifact in artifacts or []:
                mlflow.log_artifact(artifact)

    except (OSError, RuntimeError, ValueError) as exc:
        print(f"MLflow logging skipped: {exc}")
