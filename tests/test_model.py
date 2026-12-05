import numpy as np
import pytest

from src.schema import FEATURE_COLUMNS, SchemaError
from src.scoring import load_bundle, save_bundle, score_frame


def test_pipeline_contains_fitted_scaler_and_xgboost(trained):
    import xgboost as xgb
    det, parts = trained
    X_dev, _ = parts["dev"]
    scaler = det.pipeline.named_steps["prep"].named_transformers_["amount"]
    assert scaler.mean_[0] == pytest.approx(X_dev["Amount"].mean())      # fit on dev only
    assert isinstance(det.pipeline.named_steps["clf"], xgb.XGBClassifier)


def test_predict_proba_shape_and_range(trained):
    det, parts = trained
    X_test, _ = parts["test"]
    p = det.predict_proba(X_test)
    assert p.shape == (len(X_test),) and ((p >= 0) & (p <= 1)).all()


def test_model_rejects_missing_feature(trained):
    det, parts = trained
    X_test, _ = parts["test"]
    with pytest.raises(SchemaError):
        det.predict_proba(X_test.drop(columns=["V14"]))


def test_column_order_does_not_change_prediction(trained):
    det, parts = trained
    X_test, _ = parts["test"]
    a = det.predict_proba(X_test)
    b = det.predict_proba(X_test[FEATURE_COLUMNS[::-1]])
    np.testing.assert_allclose(a, b)


def test_summary_metrics_are_complete_and_consistent(trained):
    from src.evaluation import summarize
    det, parts = trained
    X, y = parts["test"]
    m = summarize(y, det.predict_proba(X), 0.9)
    assert {"pr_auc", "roc_auc", "recall_at_p90", "brier", "log_loss", "ece"} <= m.keys()
    assert all(0.0 <= m[k] <= 1.0 for k in ("pr_auc", "roc_auc", "recall_at_p90", "brier", "ece"))


def test_model_beats_chance_on_test(trained):
    from src.evaluation import summarize
    det, parts = trained
    X, y = parts["test"]
    m = summarize(y, det.predict_proba(X), 0.9)
    assert m["roc_auc"] > 0.9 and m["pr_auc"] > 10 * y.mean()


def test_bundle_roundtrip_gives_identical_scores(trained, tmp_path, valid_features, decision):
    det, _ = trained
    path = str(tmp_path / "bundle.joblib")
    save_bundle(det.pipeline, path, decision, {"note": "test"})
    bundle = load_bundle(path)
    assert bundle["metadata"] == {"note": "test"} and bundle["decision"] == decision
    np.testing.assert_allclose(score_frame(bundle["pipeline"], valid_features),
                               score_frame(det.pipeline, valid_features))


def test_shap_explains_pipeline_output_with_schema_feature_names(trained, valid_features):
    """SHAP must work on the preprocessed features of the new Pipeline."""
    from src.explainability.shap_explainer import SHAPExplainer
    from src.scoring import to_model_input

    det, parts = trained
    X_dev, _ = parts["dev"]
    bg = to_model_input(det.pipeline, X_dev.sample(50, random_state=0))
    ex = SHAPExplainer(model=det.pipeline.named_steps["clf"]).fit(bg, list(bg.columns), background_samples=50)
    out = ex.explain_transaction(to_model_input(det.pipeline, valid_features))
    assert set(out["all_contributions"]) == set(FEATURE_COLUMNS)
    assert len(out["top_features"]) == 10


def test_calibrator_is_applied_by_score_frame(trained, valid_features):
    from src.calibration import fit_calibrator
    det, _ = trained
    raw = score_frame(det.pipeline, valid_features)
    cal = fit_calibrator("sigmoid", np.array([0.1, 0.5, 0.9] * 20), np.array([0, 0, 1] * 20))
    out = score_frame(det.pipeline, valid_features, cal)
    assert out.shape == raw.shape and 0.0 <= out[0] <= 1.0


def test_loading_an_artifact_without_a_threshold_fails_loudly(trained, tmp_path):
    import joblib
    det, _ = trained
    path = str(tmp_path / "old.joblib")
    joblib.dump({"pipeline": det.pipeline, "feature_columns": FEATURE_COLUMNS, "calibrator": None, "metadata": {}}, path)
    with pytest.raises(SchemaError, match="Retrain"):
        load_bundle(path)


def test_shap_contributions_add_up_to_the_raw_model_score_not_the_calibrated_probability(trained, valid_features):
    """Local accuracy: base_value + sum(contributions) == the model's raw score. A calibrated
    probability is a different number, so the explanation must say which one it explains."""
    from src.calibration import fit_calibrator
    from src.explainability.shap_explainer import SHAPExplainer
    from src.scoring import to_model_input

    det, parts = trained
    X_dev, _ = parts["dev"]
    bg = to_model_input(det.pipeline, X_dev.sample(50, random_state=0))
    ex = SHAPExplainer(model=det.pipeline.named_steps["clf"]).fit(bg, list(bg.columns), background_samples=50)
    out = ex.explain_transaction(to_model_input(det.pipeline, valid_features))

    raw = float(score_frame(det.pipeline, valid_features)[0])
    assert out["model_score"] == pytest.approx(raw, abs=1e-3)
    assert out["base_value"] + sum(out["all_contributions"].values()) == pytest.approx(raw, abs=1e-3)

    squeezed = fit_calibrator("sigmoid", np.array([0.1, 0.5, 0.9] * 30), np.array([0, 0, 0] * 15 + [1, 1, 1] * 15))
    calibrated = float(score_frame(det.pipeline, valid_features, squeezed)[0])
    assert abs(calibrated - raw) > 1e-4                       # the two scores really do differ


# ── Phase 5: bundle layout ──────────────────────────────────────────────────
def _explainer_for(det, parts):
    from src.explainability.shap_explainer import SHAPExplainer
    from src.scoring import to_model_input
    bg = to_model_input(det.pipeline, parts["dev"][0].sample(50, random_state=0))
    return SHAPExplainer(model=det.pipeline.named_steps["clf"]).fit(bg, list(bg.columns), background_samples=50)


def _reference(parts):
    from src.monitoring.reference import build_reference
    X, y = parts["dev"]
    return build_reference(X, np.linspace(0, 1, len(X)), y, 0.5, n_rows=200, n_boot=5)


def test_bundle_roundtrip_keeps_explainer_and_reference(trained, tmp_path, valid_features, decision):
    from src.scoring import to_model_input
    det, parts = trained
    ex, ref = _explainer_for(det, parts), _reference(parts)
    path = str(tmp_path / "b.joblib")
    save_bundle(det.pipeline, path, decision, {"model_version": 3}, explainer=ex, reference=ref)
    b = load_bundle(path)
    assert b["metadata"]["model_version"] == 3 and b["reference"]["meta"] == ref["meta"]
    x = to_model_input(b["pipeline"], valid_features)
    assert b["explainer"].explain_transaction(x) == ex.explain_transaction(x)      # the pickled explainer still works


def test_bundle_without_explainer_or_reference_loads_with_none(trained, tmp_path, decision):
    import joblib
    det, _ = trained
    path = str(tmp_path / "old.joblib")
    joblib.dump({"pipeline": det.pipeline, "feature_columns": FEATURE_COLUMNS, "calibrator": None,
                 "decision": decision, "metadata": {}}, path)                   # a Phase 2-4 bundle
    b = load_bundle(path)
    assert b["explainer"] is None and b["reference"] is None


def test_bundle_with_a_corrupt_reference_fails_loudly(trained, tmp_path, decision):
    det, parts = trained
    ref = _reference(parts)
    ref["alert_rate"] = 7.0
    path = str(tmp_path / "bad.joblib")
    save_bundle(det.pipeline, path, decision, reference=ref)
    with pytest.raises(SchemaError, match="drift reference"):
        load_bundle(path)


def test_make_bundle_is_the_single_layout(trained, decision):
    from src.scoring import make_bundle
    det, _ = trained
    b = make_bundle(det.pipeline, decision)
    assert set(b) == {"pipeline", "feature_columns", "calibrator", "decision", "explainer", "reference", "metadata"}


def test_make_bundle_copies_the_metadata_dict(trained, decision):
    from src.scoring import make_bundle
    det, _ = trained
    meta = {"model_version": 1}
    b = make_bundle(det.pipeline, decision, meta)
    b["metadata"]["model_version"] = 99
    assert meta == {"model_version": 1}                 # editing a bundle never edits the caller's dict


def test_save_bundle_keeps_the_calibrator(trained, tmp_path, decision):
    from src.calibration import fit_calibrator
    det, _ = trained
    cal = fit_calibrator("sigmoid", np.array([0.1, 0.5, 0.9] * 20), np.array([0, 0, 1] * 20))
    path = str(tmp_path / "c.joblib")
    save_bundle(det.pipeline, path, decision, calibrator=cal)
    assert load_bundle(path)["calibrator"]["method"] == "sigmoid"


def test_loading_a_bundle_trained_on_another_feature_schema_fails_loudly(trained, tmp_path, decision):
    import joblib
    det, _ = trained
    path = str(tmp_path / "other.joblib")
    joblib.dump({"pipeline": det.pipeline, "feature_columns": ["V1", "Amount"], "calibrator": None,
                 "decision": decision, "metadata": {}}, path)
    with pytest.raises(SchemaError, match="different feature schema"):
        load_bundle(path)
