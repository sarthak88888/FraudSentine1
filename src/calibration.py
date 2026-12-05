"""
src/calibration.py
------------------
Probability calibration. Resampling (SMOTE, class weights) shifts a model's
scores away from real fraud probabilities; Phase 3's cost-based threshold needs
real probabilities, so we map scores back with a small monotone calibrator.

The calibrator is stored as a plain dict of sklearn objects (not a custom
class), so the saved model artifact has no dependency on this module.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method: str, p, y) -> Dict:
    """isotonic = free-form monotone step function; sigmoid = Platt scaling
    (logistic regression on the logit of the score; C is huge, i.e. unregularised)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    if method == "isotonic":
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    elif method == "sigmoid":
        model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
    else:
        raise ValueError(f"Unknown calibration method: {method}")
    return {"method": method, "model": model}


def apply_calibrator(cal: Optional[Dict], p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    if cal is None:
        return p
    if cal["method"] == "isotonic":
        return np.asarray(cal["model"].predict(p))
    return cal["model"].predict_proba(_logit(p))[:, 1]


def select_calibration_method(
    p, y, fold_ids, methods: Sequence[str] = ("isotonic", "sigmoid")
) -> Tuple[str, Dict[str, float], Dict[str, np.ndarray]]:
    """
    Pick the method (or "none") with the lowest out-of-fold log loss.
    Leave-one-fold-out: each fold is calibrated by a calibrator fit on the OTHER
    folds, so no row is scored by a calibrator that saw it. Uses all out-of-fold
    predictions (many more frauds than any single validation split has).
    """
    p, y, fold_ids = np.asarray(p, dtype=float), np.asarray(y), np.asarray(fold_ids)
    outs: Dict[str, np.ndarray] = {"none": p.copy()}
    for m in methods:
        out = np.empty_like(p)
        for f in np.unique(fold_ids):
            te = fold_ids == f
            out[te] = apply_calibrator(fit_calibrator(m, p[~te], y[~te]), p[te])
        outs[m] = out
    losses = {m: float(log_loss(y, np.clip(o, _EPS, 1 - _EPS), labels=[0, 1])) for m, o in outs.items()}
    best = min(losses, key=losses.get)
    return best, losses, outs
