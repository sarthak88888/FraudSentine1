import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.evaluation import (
    bootstrap_ci,
    expanding_window_folds,
    expected_calibration_error,
    recall_at_precision,
)


def test_recall_at_precision_known_case():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    # at threshold 0.8: 2 TP, 0 FP -> precision 1.0, recall 2/3; at 0.6: 3 TP 1 FP -> 0.75
    rec, thr = recall_at_precision(y, p, target=0.9)
    assert rec == pytest.approx(2 / 3) and thr == pytest.approx(0.8)
    assert recall_at_precision(y, p, target=0.7)[0] == pytest.approx(1.0)


def test_recall_at_precision_unreachable_returns_zero():
    rec, thr = recall_at_precision(np.array([0, 0, 1]), np.array([0.9, 0.8, 0.1]), target=0.9)
    assert rec == 0.0 and np.isnan(thr)


def test_ece_zero_for_perfectly_calibrated_and_large_for_miscalibrated():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 0.1, 0, 1)) > 0.2


def test_bootstrap_ci_brackets_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=5000) < 0.05).astype(int)
    p = np.clip(y * 0.3 + rng.uniform(size=5000) * 0.7, 0, 1)
    point = average_precision_score(y, p)
    lo, hi = bootstrap_ci(y, p, average_precision_score, n_boot=200, seed=3)
    assert lo < point < hi
    assert (lo, hi) == bootstrap_ci(y, p, average_precision_score, n_boot=200, seed=3)


def test_expanding_window_folds_never_look_ahead():
    folds = expanding_window_folds(1000, n_chunks=5)
    assert len(folds) == 4
    for tr, va in folds:
        assert tr.max() < va.min()                       # validation is strictly after training
        assert tr[0] == 0
    assert folds[0][0].size == 200                        # first chunk is only ever training data
    assert all(folds[i][0].size < folds[i + 1][0].size for i in range(3))   # windows expand
    assert np.concatenate([va for _, va in folds]).tolist() == list(range(200, 1000))  # no gaps/overlap


# ── paired bootstrap (Phase 5: is the candidate really better?) ──────────────
def _scores(seed, n=3000, rate=0.05, sep=2.0):
    rng = np.random.default_rng(seed)
    y = (rng.uniform(size=n) < rate).astype(int)
    return y, rng.standard_normal(n) + sep * y


def test_paired_bootstrap_clearly_better_model():
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, good = _scores(0, sep=3.0)
    rng = np.random.default_rng(1)
    weak = rng.standard_normal(len(y)) + 0.3 * y
    r = paired_bootstrap_better(y, weak, good, ap, n_boot=200)
    assert r["p_b_better"] > 0.99 and r["diff"] > 0.2 and r["diff_ci_lo"] > 0
    assert r["diff"] == pytest.approx(ap(y, good) - ap(y, weak))


def test_paired_bootstrap_swapped_models_give_the_mirror_image():
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, good = _scores(2, sep=3.0)
    weak = np.random.default_rng(3).standard_normal(len(y))
    r = paired_bootstrap_better(y, good, weak, ap, n_boot=200)
    assert r["p_b_better"] < 0.01 and r["diff"] < 0 and r["diff_ci_hi"] < 0


def test_paired_bootstrap_identical_models_never_count_as_better():
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, s = _scores(4)
    r = paired_bootstrap_better(y, s, s.copy(), ap, n_boot=100)
    assert r["p_b_better"] == 0.0 and r["diff"] == 0.0 and r["diff_ci_lo"] == r["diff_ci_hi"] == 0.0


def test_paired_bootstrap_is_reproducible_and_seed_dependent():
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, a = _scores(5)
    b = a + np.random.default_rng(6).normal(0, 0.8, len(a))
    r1 = paired_bootstrap_better(y, a, b, ap, 100, seed=1)
    assert r1 == paired_bootstrap_better(y, a, b, ap, 100, seed=1)
    assert r1["diff_ci_lo"] != paired_bootstrap_better(y, a, b, ap, 100, seed=2)["diff_ci_lo"]


def test_paired_bootstrap_uses_the_same_rows_for_both_models():
    """If rows were resampled separately the difference of two identical-quality models would be noisy;
    with a shared resample, a model that is B = A + tiny constant has diff exactly 0 in every resample."""
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, a = _scores(7)
    r = paired_bootstrap_better(y, a, a + 1e-3, ap, 100)
    assert r["diff"] == 0.0 and r["diff_ci_lo"] == r["diff_ci_hi"] == 0.0


def test_paired_bootstrap_input_checks():
    from sklearn.metrics import average_precision_score as ap
    from src.evaluation import paired_bootstrap_better
    y, a = _scores(8)
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_better(y, a, a[:-1], ap)
    with pytest.raises(ValueError, match="no bootstrap resample"):
        paired_bootstrap_better(np.zeros(50, int), np.zeros(50), np.zeros(50), ap, n_boot=10)
