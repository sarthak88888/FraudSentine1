"""
src/monitoring/registry.py
--------------------------
MLflow Model Registry helpers. The registry is the SYSTEM OF RECORD for which model version is the
champion (the one in production) and which is the candidate (trained, not promoted). The file the
services serve (models/model_bundle.joblib) is a deployment of the champion: see model_store.py.

Aliases (not the deprecated "stages"): "champion", "candidate". An alias points at exactly one version.
"""

from typing import Dict, Optional

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

CHAMPION, CANDIDATE = "champion", "candidate"


def _client(tracking_uri: str) -> MlflowClient:
    return MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)


def register_version(tracking_uri: str, name: str, run_id: str, artifact_path: str = "model",
                     alias: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> int:
    """Register the model logged under runs:/<run_id>/<artifact_path> as the next version of `name`
    (creating the registered model on first use) and optionally point `alias` at it. Returns the version."""
    client = _client(tracking_uri)
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name)
    mv = client.create_model_version(name, source=f"runs:/{run_id}/{artifact_path}", run_id=run_id, tags=tags)
    version = int(mv.version)
    if alias:
        client.set_registered_model_alias(name, alias, str(version))
    return version


def set_alias(tracking_uri: str, name: str, alias: str, version: int) -> None:
    _client(tracking_uri).set_registered_model_alias(name, alias, str(int(version)))


def get_alias_version(tracking_uri: str, name: str, alias: str) -> Optional[int]:
    """The version an alias points to, or None if the model or the alias does not exist."""
    try:
        return int(_client(tracking_uri).get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def latest_version(tracking_uri: str, name: str) -> int:
    """Highest registered version number (0 if the model has no versions yet)."""
    try:
        versions = _client(tracking_uri).search_model_versions(f"name = '{name}'")
    except MlflowException:
        return 0
    return max((int(v.version) for v in versions), default=0)


def promote(tracking_uri: str, name: str, version: int) -> None:
    """Make `version` the champion; if it was the candidate, the candidate alias is released."""
    client = _client(tracking_uri)
    client.set_registered_model_alias(name, CHAMPION, str(int(version)))
    if get_alias_version(tracking_uri, name, CANDIDATE) == int(version):
        client.delete_registered_model_alias(name, CANDIDATE)


def describe(tracking_uri: str, name: str) -> Dict[str, Optional[int]]:
    return {"champion": get_alias_version(tracking_uri, name, CHAMPION),
            "candidate": get_alias_version(tracking_uri, name, CANDIDATE),
            "latest": latest_version(tracking_uri, name)}


__all__ = ["register_version", "set_alias", "get_alias_version", "latest_version", "promote",
           "describe", "CHAMPION", "CANDIDATE", "mlflow"]
