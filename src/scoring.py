"""
src/scoring.py
--------------
Model artifact I/O and the one scoring path shared by the API and the consumer.

The artifact is a single joblib file holding a dict:
  pipeline         fitted sklearn Pipeline (scaler + XGBoost)
  feature_columns  the schema it was trained with (checked on load)
  calibrator       None, or {"method", "model"} mapping raw scores to probabilities
  decision         {"threshold", "high_probability", ...}: THE alert threshold and risk-tier
                   cut-off, chosen at training time. API, consumer and evaluation all read
                   these from here, so there is exactly one copy.
  explainer        None, or the SHAP explainer built from THIS pipeline's classifier (stored inside
                   the bundle so an explainer can never belong to a different model version)
  reference        None, or the drift reference (src/monitoring/reference.py) for THIS model
  metadata         free-form dict (selected model, model_version, CV summary, split info, ...)
"""

import os
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.calibration import apply_calibrator
from src.monitoring.reference import validate_reference
from src.schema import FEATURE_COLUMNS, RawInput, SchemaError, enforce_schema


def make_bundle(pipeline, decision: Dict[str, Any], metadata: Dict[str, Any] | None = None,
                calibrator=None, explainer=None, reference=None) -> Dict[str, Any]:
    """The one place that defines the bundle layout (trainer, retraining and tests all use it)."""
    return {"pipeline": pipeline, "feature_columns": FEATURE_COLUMNS, "calibrator": calibrator,
            "decision": decision, "explainer": explainer, "reference": reference,
            "metadata": dict(metadata or {})}


def save_bundle(pipeline, path: str, decision: Dict[str, Any], metadata: Dict[str, Any] | None = None,
                calibrator=None, explainer=None, reference=None) -> None:
    write_bundle(make_bundle(pipeline, decision, metadata, calibrator, explainer, reference), path)


def write_bundle(bundle: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: str) -> Dict[str, Any]:
    bundle = joblib.load(path)
    if bundle["feature_columns"] != FEATURE_COLUMNS:
        raise SchemaError(
            "Model was trained with a different feature schema than src/schema.py. Retrain."
        )
    if "decision" not in bundle:
        raise SchemaError("Model artifact has no decision threshold (older format). Retrain.")
    bundle.setdefault("explainer", None)           # bundles written before Phase 5 have neither
    bundle.setdefault("reference", None)
    if bundle["reference"] is not None:
        try:
            validate_reference(bundle["reference"])
        except ValueError as exc:
            raise SchemaError(f"Model artifact has an unusable drift reference: {exc}. Retrain.") from exc
    return bundle


def score_frame(pipeline, data: RawInput, calibrator=None, validated: bool = False) -> np.ndarray:
    """Fraud probabilities for a dict, list of dicts, or DataFrame (schema enforced).
    If a calibrator is given, raw model scores are mapped to calibrated probabilities.
    validated=True means `data` is already the output of enforce_schema (skips a second pass)."""
    raw = pipeline.predict_proba(data if validated else enforce_schema(data))[:, 1]
    return apply_calibrator(calibrator, raw)


def to_model_input(pipeline, data: RawInput) -> pd.DataFrame:
    """Preprocessed features as the classifier sees them (used by SHAP)."""
    return pipeline[:-1].transform(enforce_schema(data))


def decide(proba: float, decision: Dict[str, Any]) -> Tuple[bool, str]:
    """
    The ONE place that turns a calibrated probability into (alert?, risk tier).
      p <  threshold                -> LOW,    no alert
      threshold <= p < high cut-off -> MEDIUM, alert
      p >= high cut-off             -> HIGH,   alert
    The high cut-off can never be below the threshold, so "alert" always means MEDIUM or HIGH.
    """
    threshold = decision["threshold"]
    high = max(decision["high_probability"], threshold)
    if proba >= high:                       # high >= threshold, so HIGH is always an alert
        return True, "HIGH"
    if proba >= threshold:
        return True, "MEDIUM"
    return False, "LOW"
