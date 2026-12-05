"""
src/models/cross_validation.py
------------------------------
Compare candidates on IDENTICAL time-ordered expanding-window folds and pool the
out-of-fold (OOF) predictions. Pooling gives one score per development row from
a model that never saw it or anything after it, so metrics rest on all the
frauds in the validated period (not on one small validation split).
"""

import logging
import time
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation import bootstrap_ci, expanding_window_folds, summarize
from src.models.candidates import fit_candidate

logger = logging.getLogger(__name__)


def cross_validate(
    names: Sequence[str],
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    n_chunks: int,
    target_precision: float,
    n_boot: int,
    sample_weight=None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], np.ndarray]:
    """
    X, y must be sorted by time with a clean 0..n-1 index.
    Returns (comparison table sorted by pooled PR-AUC, {name: OOF scores}, fold id per row;
    fold id is -1 for rows in the first chunk, which are never validated).
    sample_weight (optional, one per row) weights the TRAINING rows of every fold; validation metrics are
    always computed on the real, unweighted rows.
    """
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if w is not None and len(w) != len(X):
        raise ValueError(f"sample_weight has {len(w)} entries for {len(X)} rows")
    folds = expanding_window_folds(len(X), n_chunks)
    fold_id = np.full(len(X), -1)
    for k, (tr, va) in enumerate(folds):
        fold_id[va] = k
        if y.iloc[tr].sum() < 6 or y.iloc[va].sum() == 0:
            raise ValueError(f"Fold {k}: needs >=6 fraud in train and >=1 in validation.")
        logger.info("fold %d: train=%s rows/%d fraud | val=%s rows/%d fraud",
                    k, f"{len(tr):,}", y.iloc[tr].sum(), f"{len(va):,}", y.iloc[va].sum())

    scored = fold_id >= 0
    y_arr = y.to_numpy()
    oof: Dict[str, np.ndarray] = {}
    rows = []
    for name in names:
        t0 = time.time()
        p = np.full(len(X), np.nan)
        fold_pr = []
        for k, (tr, va) in enumerate(folds):
            pipe = fit_candidate(name, X.iloc[tr], y.iloc[tr], config, None if w is None else w[tr])
            p[va] = pipe.predict_proba(X.iloc[va])[:, 1]
            fold_pr.append(average_precision_score(y_arr[va], p[va]))
        seconds = time.time() - t0
        m = summarize(y_arr[scored], p[scored], target_precision)
        lo, hi = bootstrap_ci(y_arr[scored], p[scored], average_precision_score, n_boot)
        oof[name] = p
        rows.append({
            "model": name, **m, "pr_auc_ci_lo": lo, "pr_auc_ci_hi": hi,
            "fold_pr_auc_mean": float(np.mean(fold_pr)), "fold_pr_auc_std": float(np.std(fold_pr)),
            "fold_pr_aucs": [round(float(v), 4) for v in fold_pr], "fit_seconds": round(seconds, 1),
        })
        logger.info("%-22s pooled PR-AUC %.4f [%.4f, %.4f] | %.0fs", name, m["pr_auc"], lo, hi, seconds)

    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return table, oof, fold_id


def select_model(table: pd.DataFrame, simplicity_order: Sequence[str]) -> Tuple[str, str]:
    """
    "One-standard-error" rule. Take the candidate with the best pooled PR-AUC, estimate
    its standard error from its bootstrap CI, and treat every candidate within one SE of
    it as tied. Among the tied, pick the SIMPLEST by `simplicity_order`: simpler models
    are cheaper, easier to explain and less likely to be fitting noise.
    `table` must be sorted best-first (as cross_validate returns it).
    """
    top = table.iloc[0]
    se = (top["pr_auc_ci_hi"] - top["pr_auc_ci_lo"]) / (2 * 1.96)
    tied = table.loc[table["pr_auc"] >= top["pr_auc"] - se, "model"].tolist()
    rank = lambda m: simplicity_order.index(m) if m in simplicity_order else len(simplicity_order)  # noqa: E731
    chosen = min(tied, key=rank)
    why = (f"best PR-AUC: {top['model']} ({top['pr_auc']:.4f}, bootstrap SE {se:.4f}); "
           f"within one SE: {tied}; chose the simplest: {chosen}")
    return chosen, why
