"""
src/monitoring/drift.py
-----------------------
Pure drift logic: numbers in, a report dict out. No I/O, no threads, no clock (see monitor.py).

Why not the usual "PSI or KS p-value" rule: with thousands of rows a KS test rejects for shifts
far too small to matter (the original detector flagged 77 of 100 windows drawn from the SAME
distribution). A feature counts as drifted only if BOTH hold:
  * PSI          >= psi_threshold     (the shape of the distribution changed enough), and
  * Wasserstein-1 / reference std >= effect_threshold   (and it moved by a meaningful amount)
Window-level drift (any one is enough):
  * >= min_features_drifted features drifted
  * the model's score distribution moved (score PSI >= score_psi_threshold)
  * the alert rate left [lo, hi] x reference rate AND a two-sided Poisson test says it is not chance
Performance degradation is separate and needs labels: the live PR-AUC bootstrap CI must lie
entirely BELOW the reference CI, with at least min_positives_for_performance labelled frauds.

Reference (dict, built by src/monitoring/reference.py):
  features   DataFrame[FEATURE_COLUMNS]   rows from the data the model was trained on
  scores     ndarray                      calibrated, out-of-fold (honest) scores of those rows
  labels     ndarray                      0/1, same length
  threshold  float                        the alert threshold stored with the model
  alert_rate float                        share of reference scores >= threshold
  pr_auc_ci  [lo, hi]                     bootstrap CI of the reference PR-AUC
"""

from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

from src.evaluation import bootstrap_ci
from src.schema import FEATURE_COLUMNS


@dataclass(frozen=True)
class DriftConfig:
    psi_threshold: float = 0.2
    effect_threshold: float = 0.1
    n_bins: int = 10
    min_features_drifted: int = 3
    score_psi_threshold: float = 0.2
    alert_rate_ratio_bounds: Tuple[float, float] = (0.5, 2.0)
    alert_rate_alpha: float = 0.001
    min_positives_for_performance: int = 30
    bootstrap_resamples: int = 300
    min_window_rows: int = 500

    @classmethod
    def from_config(cls, monitoring: Dict[str, Any]) -> "DriftConfig":
        """Take the keys we know from config['monitoring']; ignore the rest; default the missing."""
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in monitoring.items() if k in known}
        if "alert_rate_ratio_bounds" in kw:
            kw["alert_rate_ratio_bounds"] = tuple(kw["alert_rate_ratio_bounds"])
        return cls(**kw)


# ── building blocks ──────────────────────────────────────────────────────────
def psi(reference, live, n_bins: int = 10, eps: float = 1e-4) -> float:
    """
    Population Stability Index with bins cut at the REFERENCE quantiles.
    Bins are right-closed ((a, b]); np.unique collapses cuts that coincide, so a variable with a
    big point mass (e.g. many exact zeros) gets fewer, correctly weighted bins instead of
    several bins that split the tie arbitrarily. Live values outside the reference range fall
    into the first/last bin. eps floors empty bins so the log is finite.
    """
    reference, live = np.asarray(reference, float), np.asarray(live, float)
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)[1:-1]))
    ref_p = np.bincount(np.searchsorted(cuts, reference, side="left"), minlength=len(cuts) + 1) / len(reference)
    live_p = np.bincount(np.searchsorted(cuts, live, side="left"), minlength=len(cuts) + 1) / len(live)
    ref_p, live_p = np.maximum(ref_p, eps), np.maximum(live_p, eps)
    return float(np.sum((live_p - ref_p) * np.log(live_p / ref_p)))


def effect_size(reference, live) -> float:
    """Wasserstein-1 distance in units of the reference standard deviation."""
    reference, live = np.asarray(reference, float), np.asarray(live, float)
    w1 = float(stats.wasserstein_distance(reference, live))
    sd = float(reference.std())
    if sd == 0.0:
        return 0.0 if w1 == 0.0 else float("inf")
    return w1 / sd


def alert_rate_test(n_alerts: int, n_rows: int, ref_rate: float) -> Tuple[float, float]:
    """
    (ratio live/reference, two-sided Poisson p-value) for observing n_alerts in n_rows when the
    reference alert rate is ref_rate. Two-sided = 2 * the smaller tail, capped at 1.
    """
    live_rate = n_alerts / n_rows
    lam = ref_rate * n_rows
    ratio = live_rate / ref_rate if ref_rate > 0 else (float("inf") if n_alerts > 0 else 1.0)
    p = 2.0 * min(stats.poisson.cdf(n_alerts, lam), stats.poisson.sf(n_alerts - 1, lam))
    return float(ratio), float(min(1.0, p))


def _to_frame(features) -> pd.DataFrame:
    return features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)


# ── one window ───────────────────────────────────────────────────────────────
def evaluate_window(reference: Dict[str, Any], features, scores: Sequence[float],
                    labels: Optional[Sequence[float]], cfg: DriftConfig) -> Dict[str, Any]:
    """
    Compare one window of live rows with the reference. `labels` may be None, or contain NaN for
    rows whose outcome is not known yet. Returns a JSON-serialisable report:
      evaluated, n_rows, drift_detected, reasons[], performance_degraded, trigger_retrain,
      features[{name, psi, effect, drifted}], score{psi, drifted}, alert_rate{...}, performance{...}
    """
    X = _to_frame(features)
    scores = np.asarray(scores, dtype=float)
    n = len(X)
    report: Dict[str, Any] = {"evaluated": False, "n_rows": n, "drift_detected": False, "reasons": [],
                              "performance_degraded": False, "trigger_retrain": False,
                              "features": [], "score": {}, "alert_rate": {}, "performance": {}}
    if len(scores) != n:
        raise ValueError(f"features ({n} rows) and scores ({len(scores)}) differ in length")
    if n < cfg.min_window_rows:
        report["reasons"].append(f"window too small ({n} < {cfg.min_window_rows} rows): not evaluated")
        return report
    report["evaluated"] = True
    reasons = []

    # 1. per-feature drift: PSI AND effect size
    ref_X = reference["features"]
    drifted = []
    for col in FEATURE_COLUMNS:
        p = psi(ref_X[col], X[col], cfg.n_bins)
        e = effect_size(ref_X[col], X[col])
        is_drifted = bool(p >= cfg.psi_threshold and e >= cfg.effect_threshold)
        report["features"].append({"name": col, "psi": p, "effect": e, "drifted": is_drifted})
        if is_drifted:
            drifted.append(col)
    if len(drifted) >= cfg.min_features_drifted:
        reasons.append(f"{len(drifted)} features drifted (>= {cfg.min_features_drifted}): {drifted}")

    # 2. the model's own score distribution
    s_psi = psi(reference["scores"], scores, cfg.n_bins)
    s_drift = bool(s_psi >= cfg.score_psi_threshold)
    report["score"] = {"psi": s_psi, "drifted": s_drift}
    if s_drift:
        reasons.append(f"score distribution moved (PSI {s_psi:.3f} >= {cfg.score_psi_threshold})")

    # 3. alert rate
    n_alerts = int((scores >= reference["threshold"]).sum())
    ratio, p_val = alert_rate_test(n_alerts, n, reference["alert_rate"])
    lo, hi = cfg.alert_rate_ratio_bounds
    rate_drift = bool((ratio < lo or ratio > hi) and p_val < cfg.alert_rate_alpha)
    report["alert_rate"] = {"live": n_alerts / n, "reference": reference["alert_rate"], "ratio": ratio,
                            "p_value": p_val, "n_alerts": n_alerts, "drifted": rate_drift}
    if rate_drift:
        reasons.append(f"alert rate {n_alerts / n:.4f} vs reference {reference['alert_rate']:.4f} "
                       f"(x{ratio:.2f}, Poisson p={p_val:.2g})")

    report["drift_detected"] = bool(reasons)

    # 4. performance, only when enough labelled frauds exist
    degraded = False
    perf: Dict[str, Any] = {"evaluated": False, "n_labeled": 0, "n_positives": 0}
    if labels is not None:
        y = np.asarray(labels, dtype=float)
        known = ~np.isnan(y)
        y_k, s_k = y[known].astype(int), scores[known]
        perf.update(n_labeled=int(known.sum()), n_positives=int(y_k.sum()))
        if perf["n_positives"] >= cfg.min_positives_for_performance:
            ap = float(average_precision_score(y_k, s_k))
            ci_lo, ci_hi = bootstrap_ci(y_k, s_k, average_precision_score, cfg.bootstrap_resamples)
            ref_lo = float(reference["pr_auc_ci"][0])
            degraded = bool(ci_hi < ref_lo)
            perf.update(evaluated=True, pr_auc=ap, ci=[ci_lo, ci_hi], reference_ci_lo=ref_lo, degraded=degraded)
            if degraded:
                reasons.append(f"live PR-AUC CI [{ci_lo:.3f}, {ci_hi:.3f}] is entirely below the "
                               f"reference lower bound {ref_lo:.3f}")
        else:
            perf["reason"] = (f"{perf['n_positives']} labelled frauds < {cfg.min_positives_for_performance}: "
                              "performance not evaluated")
    else:
        perf["reason"] = "no labels"
    report["performance"] = perf
    report["performance_degraded"] = degraded
    report["trigger_retrain"] = bool(report["drift_detected"] or degraded)
    report["reasons"] = reasons
    return report
