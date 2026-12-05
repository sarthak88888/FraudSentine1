import numpy as np
import pandas as pd
import pytest

from src.evaluation import bootstrap_ci
from src.monitoring.reference import REQUIRED_KEYS, build_reference, validate_reference
from src.schema import FEATURE_COLUMNS
from sklearn.metrics import average_precision_score


def data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, 29)), columns=FEATURE_COLUMNS)
    s = 1 / (1 + np.exp(-(-5 - X["V14"])))
    y = (rng.uniform(size=n) < s).astype(int)
    return X, s.to_numpy(), y


def test_reference_has_every_key_and_validates():
    X, s, y = data()
    ref = build_reference(X, s, y, threshold=0.05, n_rows=1000, n_boot=50)
    assert set(REQUIRED_KEYS) <= set(ref)
    validate_reference(ref)
    assert len(ref["features"]) == len(ref["scores"]) == len(ref["labels"]) == 1000
    assert list(ref["features"].columns) == FEATURE_COLUMNS


def test_sample_rows_keep_their_scores_and_labels_aligned():
    X, s, y = data()
    ref = build_reference(X, s, y, 0.05, n_rows=500, n_boot=10)
    # every sampled row must exist in the source with the SAME score and label
    key = {tuple(np.round(r, 12)): (sc, lb) for r, sc, lb in zip(X.to_numpy(), s, y)}
    for r, sc, lb in zip(ref["features"].to_numpy(), ref["scores"], ref["labels"]):
        assert key[tuple(np.round(r, 12))] == (sc, lb)


def test_alert_rate_and_ci_use_ALL_rows_not_the_sample():
    X, s, y = data(4000)
    ref = build_reference(X, s, y, threshold=0.02, n_rows=200, n_boot=60)
    assert ref["alert_rate"] == pytest.approx(float((s >= 0.02).mean()))
    assert ref["pr_auc_ci"] == pytest.approx(list(bootstrap_ci(y, s, average_precision_score, 60)))
    assert ref["meta"]["n_total"] == 4000 and ref["meta"]["n_positives_total"] == int(y.sum())
    assert ref["meta"]["n_rows"] == 200


def test_n_rows_larger_than_data_keeps_everything():
    X, s, y = data(300)
    assert len(build_reference(X, s, y, 0.05, n_rows=20000, n_boot=10)["features"]) == 300


def test_same_seed_same_sample_different_seed_different_sample():
    X, s, y = data()
    a = build_reference(X, s, y, 0.05, 500, seed=1, n_boot=5)["scores"]
    b = build_reference(X, s, y, 0.05, 500, seed=1, n_boot=5)["scores"]
    c = build_reference(X, s, y, 0.05, 500, seed=2, n_boot=5)["scores"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_extra_columns_such_as_time_are_dropped_and_order_is_the_schema_order():
    X, s, y = data(500)
    X = X[list(reversed(FEATURE_COLUMNS))].assign(Time=1.0)
    assert list(build_reference(X, s, y, 0.05, 100, n_boot=5)["features"].columns) == FEATURE_COLUMNS


def test_fewer_than_two_frauds_gives_an_interval_that_can_never_mean_degraded():
    X, s, _ = data(500)
    ref = build_reference(X, s, np.zeros(500, int), 0.05, 100)
    assert ref["pr_auc_ci"] == [0.0, 1.0]
    validate_reference(ref)


def test_length_mismatch_and_empty_input_raise():
    X, s, y = data(100)
    with pytest.raises(ValueError, match="differ in length"):
        build_reference(X, s[:-1], y, 0.05)
    with pytest.raises(ValueError, match="zero rows"):
        build_reference(X.iloc[:0], s[:0], y[:0], 0.05)


@pytest.mark.parametrize("breakage, match", [
    (lambda r: r.pop("pr_auc_ci"), "missing keys"),
    (lambda r: r.update(features=r["features"].iloc[:, :5]), "schema"),
    (lambda r: r.update(scores=r["scores"][:-1]), "equally long"),
    (lambda r: r["scores"].__setitem__(0, np.nan), "non-finite"),
    (lambda r: r["features"].__setitem__("V1", np.inf), "non-finite"),
    (lambda r: r.update(alert_rate=1.5), "alert_rate"),
    (lambda r: r.update(pr_auc_ci=[0.9, 0.1]), "pr_auc_ci"),
    (lambda r: r.update(pr_auc_ci=[0.1, 1.5]), "pr_auc_ci"),
])
def test_validate_rejects_damaged_references(breakage, match):
    X, s, y = data(500)
    ref = build_reference(X, s, y, 0.05, 200, n_boot=5)
    breakage(ref)
    with pytest.raises(ValueError, match=match):
        validate_reference(ref)


def test_validate_rejects_non_dict():
    with pytest.raises(ValueError, match="not a dict"):
        validate_reference(None)


def test_a_score_exactly_at_the_threshold_counts_as_an_alert():
    """decide() alerts on p >= threshold, so the reference alert rate must use the same rule."""
    X, _, y = data(200)
    ref = build_reference(X, np.full(200, 0.1), y, threshold=0.1, n_rows=50, n_boot=5)
    assert ref["alert_rate"] == 1.0


def test_the_sample_has_no_duplicate_rows():
    X, s, y = data(3000)
    ref = build_reference(X, s, y, 0.05, n_rows=2500, n_boot=5)          # a large share of the data: replacement would repeat rows
    assert ref["features"].duplicated().sum() == 0 and len(ref["features"]) == 2500


def test_input_with_a_shuffled_or_filtered_index_gives_a_clean_zero_based_reference():
    X, s, y = data(1000)
    mask = np.arange(1000) % 3 != 0                                       # what the trainer does: X_dev[scored]
    ref = build_reference(X[mask], s[mask], y[mask], 0.05, 100, n_boot=5)
    assert list(ref["features"].index) == list(range(len(ref["features"])))
