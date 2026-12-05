import numpy as np
import pytest

from src.cost import (
    THRESHOLD_GRID,
    bootstrap_savings_ci,
    choose_threshold,
    confusion_and_cost,
    savings_curve,
    sensitivity_table,
)
from src.scoring import decide


def test_confusion_and_cost_hand_computed():
    y = np.array([1, 1, 0, 0]); amount = np.array([100.0, 50.0, 10.0, 10.0]); p = np.array([0.9, 0.1, 0.8, 0.2])
    r = confusion_and_cost(y, p, amount, threshold=0.5, review_cost=5.0)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1)
    assert r["cost_no_model"] == 150.0                      # all fraud missed
    assert r["cost_model"] == 5 * 2 + 50.0                  # 2 reviews + the missed 50
    assert r["savings"] == 90.0 and r["savings_pct"] == pytest.approx(0.6)
    assert r["precision"] == 0.5 and r["recall"] == 0.5


def test_fixed_missed_fraud_cost_is_charged_per_missed_fraud_only():
    y = np.array([1, 1]); amount = np.array([100.0, 50.0]); p = np.array([0.9, 0.1])
    r = confusion_and_cost(y, p, amount, 0.5, review_cost=0.0, fixed_fn_cost=20.0)
    assert r["cost_no_model"] == 190.0 and r["cost_model"] == 70.0      # only the missed one pays 50+20


def test_savings_curve_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=2000) < 0.05).astype(int); p = np.clip(y * 0.4 + rng.uniform(size=2000) * 0.6, 0, 1)
    amount = rng.lognormal(3, 1, 2000)
    ts = np.array([0.01, 0.2, 0.5, 0.7, 0.99, 1.01])
    fast = savings_curve(y, p, amount, ts, review_cost=5.0, fixed_fn_cost=1.0)
    slow = [confusion_and_cost(y, p, amount, t, 5.0, 1.0)["savings"] for t in ts]
    np.testing.assert_allclose(fast, slow)


def test_choose_threshold_finds_the_obvious_optimum():
    # frauds (amount 100) score 0.6, legit score 0.1: any threshold in (0.1, 0.6] is perfect
    y = np.array([1] * 20 + [0] * 980); p = np.array([0.6] * 20 + [0.1] * 980); amount = np.full(1000, 100.0)
    t, s = choose_threshold(y, p, amount, review_cost=5.0)
    assert 0.1 < t <= 0.6 and s.max() == 20 * 100 - 20 * 5


def test_ties_go_to_the_higher_threshold():
    y = np.array([1] * 20 + [0] * 980); p = np.array([0.6] * 20 + [0.1] * 980); amount = np.full(1000, 100.0)
    t, _ = choose_threshold(y, p, amount, review_cost=5.0)
    assert t == 0.6                                        # largest threshold that still catches everything


def test_never_alerts_when_reviews_cost_more_than_fraud():
    y = np.array([1] * 5 + [0] * 995); p = np.array([0.6] * 5 + [0.1] * 995); amount = np.full(1000, 10.0)
    t, s = choose_threshold(y, p, amount, review_cost=1e6)
    assert t > 1.0 and s.max() == 0.0                      # "flag nothing" is the best policy


def test_alerts_never_increase_as_review_cost_rises():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=20000) < 0.03).astype(int)
    p = np.clip(0.02 + y * 0.5 * rng.uniform(size=20000) + rng.uniform(size=20000) * 0.3, 0, 1)
    amount = rng.lognormal(3.5, 1.2, 20000)
    rows = sensitivity_table(y, p, amount, y, p, amount, [0.5, 2, 5, 20, 100, 500])
    alerts = [r["alerts"] for r in rows]
    assert all(a >= b for a, b in zip(alerts, alerts[1:]))


def test_bootstrap_savings_ci_brackets_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(2)
    y = (rng.uniform(size=5000) < 0.05).astype(int); p = np.clip(y * 0.5 + rng.uniform(size=5000) * 0.5, 0, 1)
    amount = rng.lognormal(3, 1, 5000)
    point = confusion_and_cost(y, p, amount, 0.6, 5.0)["savings"]
    lo, hi = bootstrap_savings_ci(y, p, amount, 0.6, 5.0, n_boot=200, seed=1)
    assert lo < point < hi and (lo, hi) == bootstrap_savings_ci(y, p, amount, 0.6, 5.0, n_boot=200, seed=1)


def test_grid_is_sorted_unique_and_ends_with_flag_nothing():
    assert (np.diff(THRESHOLD_GRID) > 0).all() and THRESHOLD_GRID[-1] > 1.0 and THRESHOLD_GRID[0] < 0.01


@pytest.mark.parametrize("p,expected", [(0.1, (False, "LOW")), (0.5, (True, "MEDIUM")), (0.89, (True, "MEDIUM")),
                                        (0.9, (True, "HIGH")), (1.0, (True, "HIGH"))])
def test_decide_tiers(p, expected):
    assert decide(p, {"threshold": 0.5, "high_probability": 0.9}) == expected


def test_decide_high_cutoff_can_never_be_below_threshold():
    d = {"threshold": 0.7, "high_probability": 0.5}
    assert decide(0.6, d) == (False, "LOW") and decide(0.7, d) == (True, "HIGH")
