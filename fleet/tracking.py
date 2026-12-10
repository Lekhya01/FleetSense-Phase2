def log_run(model_name: str, params: dict, metrics: dict, artifacts: list[str] | None = None):
    """Log to MLflow if configured; training remains usable without a tracking server."""
    try:
        import mlflow
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(params)
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
            for artifact in artifacts or []:
                mlflow.log_artifact(artifact)
    except (ImportError, Exception) as exc:
        print(f"MLflow logging skipped: {exc}")
