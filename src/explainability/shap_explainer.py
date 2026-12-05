"""
src/explainability/shap_explainer.py
--------------------------------------
SHAP-based explainability for FraudSentinel.
Provides:
  - Per-transaction waterfall plots
  - Global beeswarm (feature importance) plots
  - Serialisable feature contribution dicts for the REST API
"""

import logging
import os
import pickle
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    Wraps shap.TreeExplainer to provide fast, exact SHAP values
    for XGBoost models.
    """

    def __init__(self, model=None):
        self.model = model
        self.explainer: Optional[shap.TreeExplainer] = None
        self.feature_names: Optional[List[str]] = None

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_background: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
        background_samples: int = 100,
    ) -> "SHAPExplainer":
        """
        Fit a TreeExplainer using a small background sample.
        background_samples: how many rows to use as the SHAP background.
        """
        logger.info("Fitting SHAP TreeExplainer ...")
        self.feature_names = feature_names or list(X_background.columns)
        background = shap.sample(X_background, background_samples, random_state=42)
        self.explainer = shap.TreeExplainer(
            self.model,
            background,
            model_output="probability",
        )
        logger.info("SHAP explainer ready.")
        return self

    # ── Per-transaction explanation ───────────────────────────────────────────

    def explain_transaction(self, transaction: pd.DataFrame) -> Dict:
        """
        Return a serialisable dict of SHAP contributions for one transaction.
        Sorted by absolute contribution (most impactful feature first).
        Units: contributions are in raw-model-probability units and add up to `model_score`.
        """
        shap_values = self.explainer.shap_values(transaction)

        # For binary output TreeExplainer returns a 2-D array; take row 0
        if isinstance(shap_values, list):
            sv = shap_values[1][0]   # fraud class
        else:
            sv = shap_values[0]

        contributions = {
            feat: round(float(sv[i]), 5)
            for i, feat in enumerate(self.feature_names)
        }
        # Sort by |contribution|
        sorted_contribs = dict(
            sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
        )

        expected = self.explainer.expected_value
        base_val = float(expected[1] if isinstance(expected, (list, np.ndarray)) else expected)

        return {
            "base_value":        round(base_val, 5),
            # base_value + sum(contributions). These explain the RAW model score, which is NOT the
            # same number as a calibrated fraud_probability shown next to it.
            "model_score":       round(base_val + float(np.sum(sv)), 5),
            "top_features":      dict(list(sorted_contribs.items())[:10]),
            "all_contributions": sorted_contribs,
        }

    # ── Plots ─────────────────────────────────────────────────────────────────

    def plot_waterfall(
        self,
        transaction: pd.DataFrame,
        save_path: Optional[str] = None,
        max_display: int = 15,
    ) -> plt.Figure:
        """Waterfall plot — shows how each feature pushes the score up/down."""
        shap_values = self.explainer(transaction)
        fig, _ = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(shap_values[0], max_display=max_display, show=False)
        plt.title("SHAP Waterfall — Transaction Explanation", fontsize=13, pad=10)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Waterfall plot saved → {save_path}")
        return fig

    def plot_beeswarm(
        self,
        X_sample: pd.DataFrame,
        save_path: Optional[str] = None,
        max_display: int = 20,
    ) -> plt.Figure:
        """
        Beeswarm plot — global feature importance over a sample.
        Shows both direction and magnitude of each feature's effect.
        """
        shap_values = self.explainer(X_sample)
        fig, _ = plt.subplots(figsize=(10, 8))
        shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
        plt.title("SHAP Beeswarm — Global Feature Importance", fontsize=13, pad=10)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Beeswarm plot saved → {save_path}")
        return fig

    def plot_summary_bar(
        self,
        X_sample: pd.DataFrame,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """Bar chart of mean absolute SHAP values — quick feature ranking."""
        shap_values = self.explainer.shap_values(X_sample)
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values
        fig, _ = plt.subplots(figsize=(8, 6))
        shap.summary_plot(sv, X_sample, plot_type="bar", show=False)
        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "models/shap_explainer.pkl") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"SHAP explainer saved → {path}")

    @staticmethod
    def load(path: str = "models/shap_explainer.pkl") -> "SHAPExplainer":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info(f"SHAP explainer loaded ← {path}")
        return obj
