"""Train the arrival forecaster and log the staffing baseline to MLflow.

Usage:
    python -m queuewise.models.train
"""

from __future__ import annotations

import logging
import pickle

import mlflow
import pandas as pd

from queuewise.models.staffing import train_forecaster
from queuewise.settings import get_config, get_settings, resolve_path

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = get_config()
    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    mlflow.set_experiment(cfg["eval"]["experiment_name"])

    df = pd.read_parquet(resolve_path(cfg["data"]["processed_dir"]) / "calls.parquet")
    model, metrics = train_forecaster(df)
    with mlflow.start_run(run_name="arrival-forecast"):
        mlflow.log_params({"n_hours": len(df)})
        mlflow.log_metrics(metrics)
    logger.info(
        "busy-hour MAPE %.1f%% (weekly-profile naive %.1f%%)",
        100 * metrics["mape_busy_hours"],
        100 * metrics["naive_mape"],
    )

    artifacts = resolve_path(cfg["data"]["artifacts_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    with open(artifacts / "forecaster.pkl", "wb") as f:
        pickle.dump({"model": model, "last_week": int(df["week"].max()), "metrics": metrics}, f)
    logger.info("Saved forecaster -> %s", artifacts)


if __name__ == "__main__":
    main()
