"""
src/monitoring/reference.py
---------------------------
The reference a live window is compared with. It travels INSIDE the model bundle, so a model and its
reference can never be out of step (the original project had a drift detector that never received a
reference at all).

THE RULE: a reference is rows the model did NOT train on, scored by the model that will be serving.
  * a freshly trained model: the held-out test block, scored by the final model (trainer.py)
  * a retrained model: the frozen evaluation set, scored by the new model (retrain.py)
Never out-of-fold scores (they come from smaller, earlier models, so their distribution differs from what
the deployed model produces: score PSI 1.9 on data with NO drift) and never in-sample scores (too good,
which would make every live window look "degraded").

Reference dict (what drift.evaluate_window expects):
  features    DataFrame[FEATURE_COLUMNS]  a random sample of <= n_rows of those rows
  scores      ndarray                     the serving model's calibrated scores for them
  labels      ndarray                     0/1, same length
  threshold   float                       the alert threshold stored with the model
  alert_rate  float                       share of ALL given rows with score >= threshold
  pr_auc_ci   [lo, hi]                    bootstrap CI of the PR-AUC over ALL given rows (a 20k-row
                                          sample holds only ~35 frauds; the full set holds more)
  meta        dict                        n_total, n_positives_total, n_rows, source, created_at
"""

from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation import bootstrap_ci
from src.schema import FEATURE_COLUMNS

REQUIRED_KEYS = ("features", "scores", "labels", "threshold", "alert_rate", "pr_auc_ci", "meta")


def build_reference(X: pd.DataFrame, scores, labels, threshold: float, n_rows: int = 20000,
                    seed: int = 42, n_boot: int = 300, source: str = "held-out rows scored by the serving model"
                    ) -> Dict[str, Any]:
    X = X[FEATURE_COLUMNS]
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels).astype(int)
    if not (len(X) == len(scores) == len(labels)):
        raise ValueError(f"X ({len(X)}), scores ({len(scores)}) and labels ({len(labels)}) differ in length")
    if len(X) == 0:
        raise ValueError("cannot build a reference from zero rows")

    n_pos = int(labels.sum())
    # With fewer than 2 frauds a CI is meaningless: use [0, 1], which can never read as "degraded".
    ci = (list(bootstrap_ci(labels, scores, average_precision_score, n_boot)) if n_pos >= 2 else [0.0, 1.0])

    take = np.sort(np.random.default_rng(seed).choice(len(X), size=min(n_rows, len(X)), replace=False))
    return {
        "features": X.iloc[take].reset_index(drop=True),
        "scores": scores[take],
        "labels": labels[take],
        "threshold": float(threshold),
        "alert_rate": float((scores >= threshold).mean()),
        "pr_auc_ci": [float(ci[0]), float(ci[1])],
        "meta": {"n_total": int(len(X)), "n_positives_total": n_pos, "n_rows": int(len(take)),
                 "source": source, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }


def validate_reference(ref: Any) -> None:
    """Raise ValueError if `ref` cannot be used by drift.evaluate_window (checked on every model load)."""
    if not isinstance(ref, dict):
        raise ValueError("reference is not a dict")
    missing = [k for k in REQUIRED_KEYS if k not in ref]
    if missing:
        raise ValueError(f"reference is missing keys: {missing}")
    feats = ref["features"]
    if list(feats.columns) != FEATURE_COLUMNS:
        raise ValueError("reference features do not match the feature schema")
    n = len(feats)
    if n == 0 or len(ref["scores"]) != n or len(ref["labels"]) != n:
        raise ValueError("reference features, scores and labels must be non-empty and equally long")
    if not np.isfinite(feats.to_numpy()).all() or not np.isfinite(np.asarray(ref["scores"])).all():
        raise ValueError("reference contains non-finite values")
    if not 0.0 <= ref["alert_rate"] <= 1.0:
        raise ValueError(f"alert_rate {ref['alert_rate']} outside [0, 1]")
    lo, hi = ref["pr_auc_ci"]
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"pr_auc_ci {ref['pr_auc_ci']} is not an interval inside [0, 1]")
