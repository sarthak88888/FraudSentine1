"""Drift logic on SYNTHETIC data with known ground truth (no real data, no model)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import average_precision_score

from src.evaluation import bootstrap_ci
from src.monitoring.drift import (
    DriftConfig,
    alert_rate_test,
    effect_size,
    evaluate_window,
    psi,
)
from src.schema import FEATURE_COLUMNS

CFG = DriftConfig(bootstrap_resamples=100)


# ── a second, deliberately naive PSI (loops, no searchsorted/bincount) ───────
def naive_psi(ref, live, n_bins=10, eps=1e-4):
    ref, live = [float(v) for v in ref], [float(v) for v in live]
    cuts = sorted(set(float(c) for c in np.percentile(ref, [100 * k / n_bins for k in range(1, n_bins)])))
    edges = [-np.inf] + cuts + [np.inf]                      # bins are (edge_i, edge_{i+1}]
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        a = max(sum(1 for v in ref if lo < v <= hi) / len(ref), eps)
        b = max(sum(1 for v in live if lo < v <= hi) / len(live), eps)
        total += (b - a) * np.log(b / a)
    return total


# ── synthetic reference / windows ────────────────────────────────────────────
def window(n, seed, shift=None, scale_scores=None):
    """Features ~ N(0,1) (+shift per column); score depends on V14/V4; labels drawn from the score."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, 29)), columns=FEATURE_COLUMNS)
    for col, d in (shift or {}).items():
        X[col] += d
    logit = -5.0 - 1.2 * X["V14"] + 0.8 * X["V4"]
    s = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < s).astype(float)
    return X, s.to_numpy(), y


def make_reference(n=10000, seed=0, q=0.98):
    X, s, y = window(n, seed)
    thr = float(np.quantile(s, q))
    ci = bootstrap_ci(y.astype(int), s, average_precision_score, 100)
    return {"features": X, "scores": s, "labels": y, "threshold": thr,
            "alert_rate": float((s >= thr).mean()), "pr_auc_ci": list(ci)}


@pytest.fixture(scope="module")
def ref():
    return make_reference()


# ── psi ──────────────────────────────────────────────────────────────────────
def test_psi_of_identical_samples_is_zero():
    x = np.random.default_rng(0).standard_normal(5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("shift", [0.0, 0.1, 0.5, 1.0, 2.0])
def test_psi_matches_independent_naive_implementation(shift):
    rng = np.random.default_rng(1)
    ref, live = rng.standard_normal(2000), rng.standard_normal(1500) + shift
    assert psi(ref, live) == pytest.approx(naive_psi(ref, live), rel=1e-9, abs=1e-12)


def test_psi_matches_naive_on_data_with_a_point_mass():
    rng = np.random.default_rng(2)
    ref = np.where(rng.uniform(size=3000) < 0.6, 0.0, rng.exponential(1.0, 3000))     # 60% exact zeros
    live = np.where(rng.uniform(size=2000) < 0.3, 0.0, rng.exponential(1.0, 2000))
    assert psi(ref, live) == pytest.approx(naive_psi(ref, live), rel=1e-9)


def test_psi_does_not_flag_a_tie_heavy_variable_when_nothing_changed():
    """Regression: splitting a point mass across bins used to make identical data look drifted."""
    rng = np.random.default_rng(3)
    draw = lambda n: np.where(rng.uniform(size=n) < 0.7, 0.0, rng.exponential(1.0, n))   # noqa: E731
    assert psi(draw(20000), draw(5000)) < 0.02


def test_psi_grows_with_the_size_of_the_shift():
    rng = np.random.default_rng(4)
    ref = rng.standard_normal(20000)
    vals = [psi(ref, rng.standard_normal(5000) + d) for d in (0.0, 0.1, 0.3, 0.6, 1.0)]
    assert vals == sorted(vals) and vals[0] < 0.02 and 0.05 < vals[2] < 0.15 and vals[-1] > 0.5   # PSI ~ shift^2 for a mean shift


def test_psi_is_invariant_to_a_monotone_transform():
    rng = np.random.default_rng(5)
    ref, live = rng.standard_normal(4000), rng.standard_normal(4000) + 0.4
    assert psi(np.exp(ref), np.exp(live)) == pytest.approx(psi(ref, live), rel=1e-9)


def test_psi_is_finite_when_live_data_misses_whole_bins():
    ref = np.random.default_rng(6).standard_normal(5000)
    live = np.full(1000, 10.0)                                   # far outside the reference range
    v = psi(ref, live)
    assert np.isfinite(v) and v > 1.0


def test_psi_of_a_constant_reference():
    assert psi(np.zeros(100), np.zeros(50)) == pytest.approx(0.0)
    v = psi(np.zeros(100), np.ones(50))              # always 0 before, always 1 now: that IS drift
    assert np.isfinite(v) and v > 5.0


def test_psi_bin_count_is_respected():
    rng = np.random.default_rng(7)
    ref, live = rng.standard_normal(5000), rng.standard_normal(5000) * 1.3
    assert psi(ref, live, n_bins=3) != pytest.approx(psi(ref, live, n_bins=20))
    assert psi(ref, live, n_bins=20) == pytest.approx(naive_psi(ref, live, n_bins=20), rel=1e-9)


# ── effect size ──────────────────────────────────────────────────────────────
def test_effect_size_is_the_shift_in_reference_standard_deviations():
    rng = np.random.default_rng(8)
    ref = rng.normal(0, 2.0, 50000)
    assert effect_size(ref, ref + 1.0) == pytest.approx(0.5, abs=0.01)        # shift 1 = 0.5 sd
    assert effect_size(ref, ref) == 0.0


def test_effect_size_with_zero_variance_reference():
    assert effect_size(np.zeros(10), np.zeros(10)) == 0.0
    assert effect_size(np.zeros(10), np.ones(10)) == float("inf")


# ── alert-rate test ──────────────────────────────────────────────────────────
def test_alert_rate_same_rate_is_not_significant():
    ratio, p = alert_rate_test(100, 5000, 0.02)
    assert ratio == pytest.approx(1.0) and p > 0.9


def naive_poisson_two_sided(k, lam):
    """Independent implementation: sum the pmf with math.lgamma (no scipy)."""
    import math
    pmf = lambda i: math.exp(-lam + i * math.log(lam) - math.lgamma(i + 1))   # noqa: E731
    lower = sum(pmf(i) for i in range(0, k + 1))                              # P(X <= k)
    upper = sum(pmf(i) for i in range(k, int(lam + 40 * math.sqrt(lam) + 100)))   # P(X >= k)
    return min(1.0, 2 * min(lower, upper))


@pytest.mark.parametrize("k", [60, 85, 100, 115, 130, 160])
def test_alert_rate_p_value_matches_independent_poisson_sum(k):
    _, p = alert_rate_test(k, 5000, 0.02)                       # lam = 100
    assert p == pytest.approx(naive_poisson_two_sided(k, 100.0), rel=1e-6)


def test_alert_rate_p_value_is_close_to_the_exact_binomial_test():
    k, n, rate = 130, 5000, 0.02
    _, p = alert_rate_test(k, n, rate)
    assert 0.5 < p / stats.binomtest(k, n, rate).pvalue < 2.0   # different two-sided definitions, same order


def test_alert_rate_triple_is_overwhelming_and_small_counts_are_not():
    assert alert_rate_test(300, 5000, 0.02)[1] < 1e-20
    ratio, p = alert_rate_test(5, 500, 0.01)                    # 1 alert expected 5 -> x5 on tiny counts? lam=5
    assert ratio == pytest.approx(1.0)
    ratio, p = alert_rate_test(2, 100, 0.005)                   # expected 0.5, saw 2 -> x4 but p not tiny
    assert ratio == pytest.approx(4.0) and p > 0.05


def test_alert_rate_zero_reference_rate():
    assert alert_rate_test(0, 1000, 0.0) == (1.0, 1.0)
    ratio, p = alert_rate_test(3, 1000, 0.0)
    assert ratio == float("inf") and p == 0.0


def test_alert_rate_drop_is_detected_two_sided():
    ratio, p = alert_rate_test(10, 5000, 0.02)                  # expected 100, saw 10
    assert ratio == pytest.approx(0.1) and p < 1e-15


# ── evaluate_window ──────────────────────────────────────────────────────────
def test_same_distribution_windows_are_not_flagged(ref):
    flagged = [evaluate_window(ref, *window(2000, 100 + s)[:2], None, CFG)["drift_detected"] for s in range(60)]
    assert sum(flagged) == 0


def test_shift_in_three_features_is_detected_with_reason(ref):
    X, s, _ = window(2000, 1, shift={"V1": 1.5, "V2": -1.5, "V3": 1.5})
    r = evaluate_window(ref, X, s, None, CFG)
    assert r["drift_detected"] and r["trigger_retrain"]
    assert {f["name"] for f in r["features"] if f["drifted"]} == {"V1", "V2", "V3"}
    assert any("3 features drifted" in why for why in r["reasons"])


def test_shift_in_only_two_features_is_not_enough(ref):
    X, s, _ = window(2000, 2, shift={"V1": 1.5, "V2": -1.5})
    r = evaluate_window(ref, X, s, None, CFG)
    assert sum(f["drifted"] for f in r["features"]) == 2 and not r["drift_detected"]
    r1 = evaluate_window(ref, X, s, None, DriftConfig(min_features_drifted=2, bootstrap_resamples=100))
    assert r1["drift_detected"]                                  # the threshold is what decides


def test_a_tiny_shift_with_huge_n_is_not_flagged_by_the_and_rule():
    """The KS test would reject here; PSI and effect size say the change is immaterial."""
    big = make_reference(n=200000, seed=11)
    X, s, _ = window(100000, 12, shift={c: 0.03 for c in FEATURE_COLUMNS})
    assert stats.ks_2samp(big["features"]["V5"], X["V5"]).pvalue < 0.05          # what the old rule would do
    r = evaluate_window(big, X, s, None, CFG)
    assert not r["drift_detected"] and not any(f["drifted"] for f in r["features"])


def test_effect_threshold_is_a_real_second_condition(ref):
    X, s, _ = window(2000, 3, shift={"V1": 1.5, "V2": -1.5, "V3": 1.5})
    strict = DriftConfig(effect_threshold=50.0, bootstrap_resamples=100)         # PSI passes, effect size cannot
    r = evaluate_window(ref, X, s, None, strict)
    assert any(f["psi"] >= 0.2 for f in r["features"]) and not any(f["drifted"] for f in r["features"])


def test_score_shift_alone_is_detected(ref):
    X, s, _ = window(2000, 4)
    r = evaluate_window(ref, X, np.clip(s * 8, 0, 1), None, CFG)
    assert r["score"]["drifted"] and r["drift_detected"]
    assert not any(f["drifted"] for f in r["features"])


def test_alert_rate_shift_alone_is_detected(ref):
    X, s, _ = window(2000, 5)
    s2 = s.copy()
    s2[:200] = 0.99                                              # 10% alerts instead of ~2%, features untouched
    r = evaluate_window(ref, X, s2, None, DriftConfig(score_psi_threshold=1e9, bootstrap_resamples=100))
    assert r["alert_rate"]["drifted"] and r["drift_detected"] and any("alert rate" in w for w in r["reasons"])


def test_alert_rate_drop_alone_is_detected(ref):
    X, s, _ = window(2000, 6)
    r = evaluate_window(ref, X, np.minimum(s, ref["threshold"] * 0.5), None,
                        DriftConfig(score_psi_threshold=1e9, bootstrap_resamples=100))
    assert r["alert_rate"]["n_alerts"] == 0 and r["alert_rate"]["drifted"]


def test_window_below_minimum_rows_is_not_evaluated(ref):
    X, s, _ = window(100, 7, shift={"V1": 5.0, "V2": 5.0, "V3": 5.0})
    r = evaluate_window(ref, X, s, None, CFG)
    assert not r["evaluated"] and not r["drift_detected"] and not r["trigger_retrain"]
    assert "too small" in r["reasons"][0]


def test_length_mismatch_raises(ref):
    X, s, _ = window(1000, 8)
    with pytest.raises(ValueError, match="differ in length"):
        evaluate_window(ref, X, s[:-1], None, CFG)


def test_one_extreme_outlier_is_not_flagged_by_design(ref):
    X, s, _ = window(2000, 9)
    X.loc[0, "V1"] = 1e6
    assert not evaluate_window(ref, X, s, None, CFG)["drift_detected"]


# ── performance degradation ──────────────────────────────────────────────────
def degraded_window(n, seed):
    """Same features and scores distribution, but the labels no longer follow the scores."""
    X, s, _ = window(n, seed)
    rng = np.random.default_rng(seed + 999)
    return X, s, (rng.uniform(size=n) < 0.02).astype(float)


def test_performance_needs_enough_labelled_frauds(ref):
    X, s, y = degraded_window(2000, 10)
    y[:] = np.nan                                                # nobody has labels yet
    r = evaluate_window(ref, X, s, y, CFG)
    assert not r["performance"]["evaluated"] and "no labelled" not in r["performance"].get("reason", "x")
    X2, s2, y2 = window(2000, 11)
    few = np.full(2000, np.nan); few[:200] = y2[:200]
    r2 = evaluate_window(ref, X2, s2, few, DriftConfig(min_positives_for_performance=10_000, bootstrap_resamples=100))
    assert not r2["performance"]["evaluated"] and not r2["performance_degraded"]
    assert evaluate_window(ref, X2, s2, None, CFG)["performance"]["reason"] == "no labels"


def test_healthy_labels_do_not_degrade(ref):
    X, s, y = window(20000, 12)
    r = evaluate_window(ref, X, s, y, CFG)
    assert r["performance"]["evaluated"] and not r["performance_degraded"] and not r["trigger_retrain"]


def test_performance_collapse_triggers_retraining_even_without_drift(ref):
    X, s, y = degraded_window(20000, 13)
    r = evaluate_window(ref, X, s, y, CFG)
    assert r["performance"]["evaluated"] and r["performance"]["n_positives"] >= 30
    assert r["performance_degraded"] and r["trigger_retrain"] and not r["drift_detected"]
    assert r["performance"]["ci"][1] < r["performance"]["reference_ci_lo"]


def test_overlapping_confidence_intervals_do_not_count_as_degradation(ref):
    X, s, y = window(20000, 14)
    shaky = dict(ref, pr_auc_ci=[ref["pr_auc_ci"][0] + 0.5, ref["pr_auc_ci"][1] + 0.5])   # reference CI far above...
    r_far = evaluate_window(shaky, X, s, y, CFG)
    assert r_far["performance_degraded"]                         # ...so live CI is below it
    near = dict(ref, pr_auc_ci=[r_far["performance"]["ci"][1] - 0.001, 1.0])              # lower bound just under live upper
    assert not evaluate_window(near, X, s, y, CFG)["performance_degraded"]


def test_unlabelled_rows_are_ignored_in_the_performance_estimate(ref):
    X, s, y = window(20000, 15)
    partial = y.copy(); partial[::2] = np.nan
    r = evaluate_window(ref, X, s, partial, CFG)
    assert r["performance"]["n_labeled"] == 10000


# ── config ───────────────────────────────────────────────────────────────────
def test_config_from_yaml_section_ignores_unknown_keys_and_defaults_missing():
    cfg = DriftConfig.from_config({"psi_threshold": 0.3, "alert_rate_ratio_bounds": [0.4, 3.0],
                                   "reports_dir": "reports/drift", "use_stream_labels": True})
    assert cfg.psi_threshold == 0.3 and cfg.alert_rate_ratio_bounds == (0.4, 3.0)
    assert cfg.effect_threshold == 0.1 and cfg.min_features_drifted == 3


# ── gaps found by mutation testing ───────────────────────────────────────────
def test_large_effect_size_alone_without_psi_is_not_drift(ref):
    """Effect size passes (0.25 sd) but PSI stays under 0.2: the PSI condition must still veto."""
    X, s, _ = window(4000, 21, shift={"V1": 0.25, "V2": 0.25, "V3": 0.25})
    r = evaluate_window(ref, X, s, None, CFG)
    f = {x["name"]: x for x in r["features"]}
    assert all(f[c]["effect"] >= 0.1 and f[c]["psi"] < 0.2 for c in ("V1", "V2", "V3"))
    assert not r["drift_detected"]


def alert_window(n, n_alerts, ref, seed):
    """Features/score shape untouched except that exactly n_alerts scores sit above the threshold."""
    X, s, _ = window(n, seed)
    s = np.minimum(s, ref["threshold"] * 0.99)                   # nobody alerts ...
    s[:n_alerts] = ref["threshold"] * 1.01                       # ... except exactly n_alerts rows
    return X, s


def test_small_but_significant_alert_rate_change_inside_the_ratio_bounds_is_ignored(ref):
    """x1.1 of the reference rate with n = 100,000: p ~ 1e-5, but the ratio is within [0.5, 2]."""
    n = 100_000
    X, s = alert_window(n, int(round(1.1 * ref["alert_rate"] * n)), ref, 31)
    r = evaluate_window(ref, X, s, None, DriftConfig(score_psi_threshold=1e9, bootstrap_resamples=10))
    assert r["alert_rate"]["p_value"] < 0.001 and 0.5 <= r["alert_rate"]["ratio"] <= 2.0
    assert not r["alert_rate"]["drifted"]


def test_big_alert_rate_ratio_on_small_counts_that_could_be_chance_is_ignored(ref):
    X, s = alert_window(500, 22, ref, 32)                        # expected ~10, saw 22: x2.2 but p ~ 0.003
    r = evaluate_window(ref, X, s, None, DriftConfig(score_psi_threshold=1e9, bootstrap_resamples=10))
    assert r["alert_rate"]["ratio"] > 2.0 and r["alert_rate"]["p_value"] > 0.001
    assert not r["alert_rate"]["drifted"]


def test_n_bins_from_the_config_reaches_feature_and_score_psi(ref):
    X, s, _ = window(3000, 33, shift={"V1": 0.6, "V4": 0.6})
    cfg3 = DriftConfig(n_bins=3, bootstrap_resamples=10)
    r = evaluate_window(ref, X, s, None, cfg3)
    v1 = next(f for f in r["features"] if f["name"] == "V1")
    assert v1["psi"] == pytest.approx(psi(ref["features"]["V1"], X["V1"], 3))
    assert v1["psi"] != pytest.approx(psi(ref["features"]["V1"], X["V1"], 10))
    assert r["score"]["psi"] == pytest.approx(psi(ref["scores"], s, 3))
    assert r["score"]["psi"] != pytest.approx(psi(ref["scores"], s, 10))


def test_performance_degradation_is_listed_among_the_reasons(ref):
    X, s, y = degraded_window(20000, 34)
    r = evaluate_window(ref, X, s, y, CFG)
    assert any("PR-AUC" in why for why in r["reasons"])
    assert evaluate_window(ref, *window(20000, 35), CFG)["reasons"] == []
