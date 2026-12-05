import numpy as np
import pytest

from src.calibration import apply_calibrator, fit_calibrator, select_calibration_method


@pytest.fixture()
def miscalibrated():
    """True fraud rate = 0.05, but the model's scores are inflated (as after SMOTE)."""
    rng = np.random.default_rng(0)
    true_p = rng.beta(0.5, 8, 30000)
    y = (rng.uniform(size=30000) < true_p).astype(int)
    score = 1 / (1 + np.exp(-(np.log(true_p / (1 - true_p)) + 3.0)))     # shifted up by 3 logits
    folds = np.repeat(np.arange(4), 7500)
    return score, y, folds


@pytest.mark.parametrize("method", ["isotonic", "sigmoid"])
def test_calibrators_are_monotone_and_in_unit_interval(miscalibrated, method):
    score, y, _ = miscalibrated
    cal = fit_calibrator(method, score, y)
    grid = np.linspace(0, 1, 200)
    out = apply_calibrator(cal, grid)
    assert (np.diff(out) >= -1e-12).all() and out.min() >= 0 and out.max() <= 1


def test_calibration_fixes_inflated_scores(miscalibrated):
    score, y, folds = miscalibrated
    best, losses, outs = select_calibration_method(score, y, folds)
    assert best in ("isotonic", "sigmoid") and losses[best] < losses["none"]
    assert outs[best].mean() == pytest.approx(y.mean(), rel=0.1)         # mean prob ~ real fraud rate
    assert score.mean() > 3 * y.mean()                                   # (raw scores were far too high)


def test_none_calibrator_is_identity():
    p = np.array([0.1, 0.9])
    assert (apply_calibrator(None, p) == p).all()


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        fit_calibrator("magic", np.array([0.1, 0.9]), np.array([0, 1]))
