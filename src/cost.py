"""
src/cost.py
-----------
Business cost model and cost-based threshold selection.

Assumptions (all configurable in config/config.yaml, none measured):
  * Every alert is reviewed by a person and costs `review_cost`.
  * An alerted fraud is stopped, so it costs only the review.
  * A fraud that is NOT alerted costs its own transaction Amount (+ an optional fixed fee).
  * Legitimate transactions that are not alerted cost nothing.
Savings are measured against the "flag nothing" policy, whose cost is the total
amount of all fraud.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

# Candidate thresholds: fine below 0.05 (where cost-optimal thresholds for rare fraud
# usually are), coarser above. The last value flags nothing (probabilities are <= 1).
THRESHOLD_GRID = np.unique(np.concatenate([
    np.round(np.arange(0.001, 0.05, 0.001), 3),
    np.round(np.arange(0.05, 1.0, 0.005), 3),
    [1.01],
]))


def confusion_and_cost(y, p, amount, threshold: float, review_cost: float, fixed_fn_cost: float = 0.0) -> Dict[str, float]:
    """Confusion matrix and cost of alerting when p >= threshold."""
    y, p, amount = np.asarray(y), np.asarray(p, dtype=float), np.asarray(amount, dtype=float)
    flag = p >= threshold
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    cost_no_model = float((amount[y == 1] + fixed_fn_cost).sum())
    cost_model = float(review_cost * flag.sum() + (amount[~flag & (y == 1)] + fixed_fn_cost).sum())
    savings = cost_no_model - cost_model
    return {
        "threshold": float(threshold), "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "cost_no_model": cost_no_model, "cost_model": cost_model, "savings": savings,
        "savings_pct": savings / cost_no_model if cost_no_model else 0.0,
    }


def savings_curve(y, p, amount, thresholds, review_cost: float, fixed_fn_cost: float = 0.0) -> np.ndarray:
    """Savings (vs flagging nothing) at every threshold, computed in one sort."""
    y, p, amount = np.asarray(y), np.asarray(p, dtype=float), np.asarray(amount, dtype=float)
    order = np.argsort(p, kind="stable")
    p_sorted = p[order]
    fraud_cost = ((amount + fixed_fn_cost) * (y == 1))[order]
    suffix = np.append(np.cumsum(fraud_cost[::-1])[::-1], 0.0)       # suffix[i] = fraud cost of rows i..end
    idx = np.searchsorted(p_sorted, thresholds, side="left")           # rows idx.. have p >= threshold
    alerts = len(p) - idx
    caught = suffix[idx]                                               # fraud cost prevented
    return caught - review_cost * alerts                               # = cost_no_model - cost_model


def choose_threshold(y, p, amount, review_cost: float, fixed_fn_cost: float = 0.0,
                     thresholds: Sequence[float] = THRESHOLD_GRID) -> Tuple[float, np.ndarray]:
    """
    Threshold with the highest savings. Ties go to the HIGHER threshold (fewer alerts).
    Returns (threshold, savings at each grid threshold). If no threshold saves money,
    the result is above 1.0, i.e. "never alert".
    """
    thresholds = np.asarray(thresholds)
    s = savings_curve(y, p, amount, thresholds, review_cost, fixed_fn_cost)
    best = len(s) - 1 - int(np.argmax(s[::-1]))                        # last (highest) index of the max
    return float(thresholds[best]), s


def sensitivity_table(y_sel, p_sel, a_sel, y_eval, p_eval, a_eval,
                      review_costs: Sequence[float], fixed_fn_cost: float = 0.0) -> List[Dict[str, float]]:
    """For each review cost: choose the threshold on the SELECTION data, report on the EVAL data."""
    rows = []
    for rc in review_costs:
        t, _ = choose_threshold(y_sel, p_sel, a_sel, rc, fixed_fn_cost)
        rows.append({"review_cost": float(rc), **confusion_and_cost(y_eval, p_eval, a_eval, t, rc, fixed_fn_cost)})
    return rows


def bootstrap_savings_ci(y, p, amount, threshold: float, review_cost: float, fixed_fn_cost: float = 0.0,
                         n_boot: int = 500, seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap CI for savings at a FIXED threshold (rows resampled independently;
    savings depend on a few large frauds, so expect this interval to be wide)."""
    y, p, amount = np.asarray(y), np.asarray(p, dtype=float), np.asarray(amount, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(confusion_and_cost(y[i], p[i], amount[i], threshold, review_cost, fixed_fn_cost)["savings"])
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def plot_savings_curves(path: str, curves: Dict[str, Tuple[np.ndarray, np.ndarray]], threshold: float) -> None:
    import os

    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, (t, s) in curves.items():
        m = t <= 1.0
        ax.plot(t[m], s[m], label=name)
    peak = max(float(np.max(sv[t <= 1.0])) for t, sv in curves.values())
    if peak > 0:                      # zoom on the useful region; alerting on everything loses far more
        ax.set_ylim(-0.6 * peak, 1.25 * peak)
    ax.axvline(threshold, color="k", ls="--", lw=1, label=f"chosen threshold {threshold:.3f}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("alert threshold (calibrated probability, log scale)")
    ax.set_ylabel("savings vs flagging nothing (currency units)"); ax.legend(); ax.set_title("Cost-based threshold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
