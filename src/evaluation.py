"""
src/evaluation.py
-----------------
Metrics and validation helpers.

Primary metric is PR-AUC (average precision): with 0.17% fraud, ROC-AUC is
dominated by the huge number of easy legitimate rows and looks good even for a
model that is useless in practice.
"""

from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)


def recall_at_precision(y, p, target: float = 0.9) -> Tuple[float, float]:
    """
    Best recall achievable while keeping precision >= target.
    Returns (recall, score threshold that achieves it); (0.0, nan) if never reachable.
    """
    precision, recall, thresholds = precision_recall_curve(y, p)
    ok = precision[:-1] >= target                  # last PR point has no threshold
    if not ok.any():
        return 0.0, float("nan")
    i = int(np.argmax(np.where(ok, recall[:-1], -1.0)))
    return float(recall[i]), float(thresholds[i])


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """
    Quantile-binned ECE: sort by score, cut into equal-count bins, and average
    |observed fraud rate - mean predicted probability| weighted by bin size.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.array_split(np.argsort(p, kind="stable"), n_bins)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in bins if len(b)))


def summarize(y, p, target_precision: float = 0.9) -> Dict[str, float]:
    """All reported metrics for one set of scores."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    rec, thr = recall_at_precision(y, p, target_precision)
    tag = int(round(target_precision * 100))
    return {
        "pr_auc": float(average_precision_score(y, p)),
        f"recall_at_p{tag}": rec,
        f"score_thr_at_p{tag}": thr,
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "ece": expected_calibration_error(y, p),
    }


def bootstrap_ci(
    y, p, metric: Callable, n_boot: int = 500, seed: int = 0, alpha: float = 0.05
) -> Tuple[float, float]:
    """
    Percentile bootstrap CI: resample rows with replacement, recompute the metric.
    Caveat: rows are resampled independently, but fraud arrives in bursts over
    time, so these intervals are probably somewhat too narrow.
    """
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_bootstrap_better(y, p_a, p_b, metric: Callable, n_boot: int = 500, seed: int = 0, alpha: float = 0.05
                            ) -> Dict[str, float]:
    """
    Is model B better than model A on THIS evaluation set, or is the difference noise?
    The SAME resampled rows are scored for both models, so the comparison is paired (far less noisy than two
    separate confidence intervals). Returns
      diff                 metric(B) - metric(A) on the full set
      diff_ci_lo / _hi     percentile interval of that difference over the resamples
      p_b_better           share of resamples in which B is STRICTLY better (ties count against B)
    Resamples that contain no positive row are skipped, as in bootstrap_ci.
    """
    y, p_a, p_b = np.asarray(y), np.asarray(p_a, dtype=float), np.asarray(p_b, dtype=float)
    if not (len(y) == len(p_a) == len(p_b)):
        raise ValueError("y, p_a and p_b must have the same length")
    rng = np.random.default_rng(seed)
    diffs: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        diffs.append(metric(y[idx], p_b[idx]) - metric(y[idx], p_a[idx]))
    if not diffs:
        raise ValueError("no bootstrap resample contained a positive row")
    d = np.asarray(diffs)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"diff": float(metric(y, p_b) - metric(y, p_a)), "diff_ci_lo": float(lo), "diff_ci_hi": float(hi),
            "p_b_better": float((d > 0).mean())}


def expanding_window_folds(n: int, n_chunks: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Time-ordered expanding-window CV over n rows that are ALREADY sorted by time.
    Cut into n_chunks equal pieces; fold k trains on chunks 0..k and validates on
    chunk k+1. The model never sees the future, and the first chunk is only ever
    training data (it has no OOF prediction).
    """
    edges = np.linspace(0, n, n_chunks + 1).astype(int)
    return [
        (np.arange(0, edges[k]), np.arange(edges[k], edges[k + 1]))
        for k in range(1, n_chunks)
    ]


def plot_calibration(path: str, curves: Dict[str, Tuple[np.ndarray, np.ndarray]], n_bins: int = 10) -> None:
    """Reliability diagram (quantile bins). Left: linear axes. Right: log-log, which is
    the readable view when almost every probability is tiny."""
    import os

    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    floor = 1e-5
    for name, (y, p) in curves.items():
        y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
        bins = [b for b in np.array_split(np.argsort(p, kind="stable"), n_bins) if len(b)]
        pred = np.array([p[b].mean() for b in bins])
        obs = np.array([y[b].mean() for b in bins])
        axes[0].plot(pred, obs, "o-", label=name)
        axes[1].plot(np.maximum(pred, floor), np.maximum(obs, floor), "o-", label=name)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].plot([floor, 1], [floor, 1], "k--", lw=1)
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    for ax, title in zip(axes, ("linear", f"log-log (zeros drawn at {floor:g})")):
        ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraud rate")
        ax.set_title(f"Calibration, {n_bins} quantile bins - {title}"); ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
