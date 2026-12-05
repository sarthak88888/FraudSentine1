"""
src/models/candidates.py
------------------------
The models we compare. Every candidate is an sklearn Pipeline
[preprocessor -> classifier]; the preprocessor (and SMOTE, when used) is fit on
the training rows passed in, never on validation/test rows.

How each candidate handles the 0.17% class imbalance:
  xgb_none              nothing (the baseline for the other two)
  xgb_scale_pos_weight  XGBoost up-weights fraud rows by (#legit / #fraud)
  xgb_smote             synthetic fraud rows are added to the TRAINING rows only
  logreg                logistic regression, class_weight="balanced"  (simple baseline)
  random_forest         class_weight="balanced_subsample"             (comparison model)
"""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data.preprocessor import apply_smote, build_preprocessor

CANDIDATES = {                       # name -> (model family, imbalance handling)
    "xgb_none": ("xgb", "none"),
    "xgb_scale_pos_weight": ("xgb", "scale_pos_weight"),
    "xgb_smote": ("xgb", "smote"),
    "logreg": ("logreg", "class_weight"),
    "random_forest": ("rf", "class_weight"),
}


def fit_candidate(name: str, X: pd.DataFrame, y: pd.Series, config: Dict[str, Any],
                  sample_weight: Optional[np.ndarray] = None) -> Pipeline:
    """Fit one candidate on (X, y) and return a deployable Pipeline.
    sample_weight (one weight per row, used by retraining to make recent rows count more) is passed to the
    classifier. SMOTE invents rows that have no weight, so the two cannot be combined."""
    family, imbalance = CANDIDATES[name]
    if sample_weight is not None and imbalance == "smote":
        raise ValueError("sample_weight cannot be combined with SMOTE (synthetic rows have no weight)")

    prep = build_preprocessor()
    Xt = prep.fit_transform(X)                         # scaler learns from X only
    yt = y
    if imbalance == "smote":
        Xt, yt = apply_smote(Xt, y, config["data"]["random_state"])

    if family == "xgb":
        params = dict(config["model"]["params"])
        if imbalance == "scale_pos_weight":
            params["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        clf = xgb.XGBClassifier(**params, tree_method="hist")
    elif family == "logreg":
        clf = LogisticRegression(**config["model"]["logreg"], class_weight="balanced")
    else:
        clf = RandomForestClassifier(**config["model"]["rf"], class_weight="balanced_subsample")

    clf.fit(Xt, yt) if sample_weight is None else clf.fit(Xt, yt, sample_weight=np.asarray(sample_weight, float))
    return Pipeline([("prep", prep), ("clf", clf)])
