"""
src/models/fraud_detector.py
----------------------------
Thin wrapper: fit one named candidate and score with the shared feature schema.
Metrics live in src/evaluation.py.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.candidates import fit_candidate
from src.schema import enforce_schema


class FraudDetector:
    def __init__(self, config: dict, candidate: str = "xgb_smote"):
        self.config = config
        self.candidate = candidate
        self.pipeline: Pipeline | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FraudDetector":
        self.pipeline = fit_candidate(self.candidate, enforce_schema(X), y.reset_index(drop=True), self.config)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Raw (uncalibrated) fraud score per row; schema enforced."""
        return self.pipeline.predict_proba(enforce_schema(X))[:, 1]
