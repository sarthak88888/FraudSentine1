"""src/config.py — one place that loads config/config.yaml."""

import os
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG_PATH = "config/config.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML config. `FRAUD_CONFIG` overrides the default path; `MLFLOW_TRACKING_URI` overrides mlflow.tracking_uri
    (so a container can use the compose MLflow server while the same file works unchanged on the host)."""
    path = path or os.environ.get("FRAUD_CONFIG", DEFAULT_CONFIG_PATH)
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    if os.environ.get("MLFLOW_TRACKING_URI") and "mlflow" in config:
        config["mlflow"]["tracking_uri"] = os.environ["MLFLOW_TRACKING_URI"]
    return config
