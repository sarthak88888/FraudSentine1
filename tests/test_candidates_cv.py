import numpy as np
import pytest

from src.data.preprocessor import apply_smote
from src.models.candidates import CANDIDATES, fit_candidate
from src.models.cross_validation import cross_validate, select_model
from src.schema import enforce_schema


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_every_candidate_fits_and_scores_in_unit_interval(name, config, trained):
    _, parts = trained
    X, y = parts["dev"]
    pipe = fit_candidate(name, X, y, config)
    p = pipe.predict_proba(enforce_schema(parts["test"][0]))[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert pipe.named_steps["clf"].__class__.__name__ in {"XGBClassifier", "LogisticRegression", "RandomForestClassifier"}


def test_scale_pos_weight_is_computed_from_training_rows_only(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    pipe = fit_candidate("xgb_scale_pos_weight", X, y, config)
    expected = (y == 0).sum() / (y == 1).sum()
    assert float(pipe.named_steps["clf"].get_params()["scale_pos_weight"]) == pytest.approx(expected)


def test_smote_only_changes_what_it_is_given(trained):
    """apply_smote is a pure function of the training rows it receives; evaluation rows never pass through it."""
    _, parts = trained
    X, y = parts["dev"]
    X_test_before = parts["test"][0].copy()
    Xr, yr = apply_smote(X, y)
    assert len(Xr) > len(X) and (yr == 1).sum() == (yr == 0).sum()
    assert parts["test"][0].equals(X_test_before)


def test_cross_validate_oof_structure_and_ranking(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    table, oof, fold_id = cross_validate(["xgb_none", "logreg"], X, y, config,
                                         n_chunks=4, target_precision=0.9, n_boot=20)
    n = len(X)
    assert set(table["model"]) == {"xgb_none", "logreg"}
    assert table["pr_auc"].is_monotonic_decreasing                        # sorted best-first
    assert (fold_id[: n // 4] == -1).all() and (fold_id[n // 4:] >= 0).all()
    for p in oof.values():
        assert np.isnan(p[fold_id == -1]).all() and not np.isnan(p[fold_id >= 0]).any()
    assert (table["pr_auc_ci_lo"] <= table["pr_auc"]).all() and (table["pr_auc"] <= table["pr_auc_ci_hi"]).all()


def test_cross_validate_rejects_fold_without_fraud(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    y2 = y.copy(); y2.iloc[len(y2) // 2:] = 0                              # later folds have no fraud
    with pytest.raises(ValueError, match="Fold"):
        cross_validate(["logreg"], X, y2, config, 4, 0.9, 5)


def _table(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["model", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi"])


ORDER = ["logreg", "xgb_none", "xgb_smote", "random_forest"]


def test_select_model_prefers_simplest_within_one_se():
    # best = random_forest, SE = (0.82-0.71)/3.92 = 0.028; xgb_none is 0.007 behind -> tied -> simpler wins
    t = _table([("random_forest", 0.77, 0.71, 0.82), ("xgb_none", 0.763, 0.70, 0.81), ("logreg", 0.69, 0.63, 0.74)])
    chosen, why = select_model(t, ORDER)
    assert chosen == "xgb_none" and "within one SE" in why


def test_select_model_keeps_clear_winner():
    t = _table([("random_forest", 0.90, 0.88, 0.92), ("xgb_none", 0.70, 0.68, 0.72)])   # SE ~0.01, gap 0.20
    assert select_model(t, ORDER)[0] == "random_forest"


def test_select_model_unlisted_candidate_ranks_last():
    t = _table([("mystery", 0.80, 0.75, 0.85), ("random_forest", 0.79, 0.74, 0.84)])
    assert select_model(t, ORDER)[0] == "random_forest"


# ── Phase 5: sample weights (recent rows count more when retraining) ─────────
@pytest.mark.parametrize("name", ["xgb_none", "xgb_scale_pos_weight", "logreg", "random_forest"])
def test_sample_weights_reach_every_supported_classifier(name, config, trained):
    _, parts = trained
    X, y = parts["dev"]
    plain = fit_candidate(name, X, y, config).predict_proba(X)[:, 1]
    w = np.where(y.to_numpy() == 1, 25.0, 1.0)                         # fraud rows count 25x
    weighted = fit_candidate(name, X, y, config, sample_weight=w).predict_proba(X)[:, 1]
    assert not np.allclose(plain, weighted)
    assert weighted[y.to_numpy() == 1].mean() > plain[y.to_numpy() == 1].mean()


def test_unit_weights_give_the_same_model_as_no_weights(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    a = fit_candidate("logreg", X, y, config).predict_proba(X)[:, 1]
    b = fit_candidate("logreg", X, y, config, sample_weight=np.ones(len(X))).predict_proba(X)[:, 1]
    assert np.allclose(a, b)


def test_weights_with_smote_are_refused(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    with pytest.raises(ValueError, match="SMOTE"):
        fit_candidate("xgb_smote", X, y, config, sample_weight=np.ones(len(X)))


def test_cross_validate_weights_training_but_not_validation(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    base = dict(n_chunks=4, target_precision=0.9, n_boot=10)
    t0, o0, f0 = cross_validate(["logreg"], X, y, config, **base)
    t1, o1, f1 = cross_validate(["logreg"], X, y, config, sample_weight=np.where(y.to_numpy() == 1, 25.0, 1.0), **base)
    assert (f0 == f1).all()                                             # same folds
    assert not np.allclose(o0["logreg"][f0 >= 0], o1["logreg"][f1 >= 0])
    # validation metrics are computed from the OOF scores of the real rows (no weights): recompute and compare
    from sklearn.metrics import average_precision_score
    scored = f1 >= 0
    assert t1["pr_auc"].iloc[0] == pytest.approx(average_precision_score(y.to_numpy()[scored], o1["logreg"][scored]))


def test_cross_validate_unit_weights_equal_no_weights_and_length_is_checked(config, trained):
    _, parts = trained
    X, y = parts["dev"]
    base = dict(n_chunks=4, target_precision=0.9, n_boot=10)
    _, o0, _ = cross_validate(["logreg"], X, y, config, **base)
    _, o1, _ = cross_validate(["logreg"], X, y, config, sample_weight=np.ones(len(X)), **base)
    assert np.allclose(o0["logreg"], o1["logreg"], equal_nan=True)
    with pytest.raises(ValueError, match="sample_weight has"):
        cross_validate(["logreg"], X, y, config, sample_weight=np.ones(len(X) - 1), **base)


def test_only_the_training_rows_of_each_fold_receive_their_weights(config, trained, monkeypatch):
    import src.models.cross_validation as cv
    _, parts = trained
    X, y = parts["dev"]
    seen = []
    real = cv.fit_candidate
    monkeypatch.setattr(cv, "fit_candidate", lambda name, Xt, yt, cfg, w=None: (seen.append((len(Xt), w)), real(name, Xt, yt, cfg, w))[1])
    w = np.arange(len(X), dtype=float)
    cross_validate(["logreg"], X, y, config, n_chunks=4, target_precision=0.9, n_boot=5, sample_weight=w)
    for n_train, got in seen:
        assert len(got) == n_train and np.array_equal(got, w[:n_train])      # the weights of exactly the training prefix
