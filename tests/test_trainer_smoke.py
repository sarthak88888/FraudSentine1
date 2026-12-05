"""End-to-end smoke test of the training pipeline on a tiny synthetic CSV."""
import json
from pathlib import Path

import pytest
import yaml

from src.models.trainer import run_training_pipeline
from src.scoring import load_bundle, score_frame
from src.schema import FEATURE_COLUMNS
from tests.conftest import make_synthetic


def test_training_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # MLflow's default artifact root (./mlruns) must not land in the repo
    csv = tmp_path / "creditcard.csv"
    make_synthetic(n=3000, fraud_every=30).to_csv(csv, index=False)

    with open(Path(__file__).resolve().parents[1] / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["params"].update(n_estimators=30, max_depth=3)
    cfg["training"].update(candidates=["xgb_none", "logreg"], n_cv_chunks=4, bootstrap_resamples=20)
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg["artifacts"] = {"model_path": str(tmp_path / "bundle.joblib"),
                        "reports_dir": str(tmp_path / "reports")}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    out = run_training_pipeline(config_path=str(cfg_path), raw_path=str(csv))

    assert out["selected_model"] in {"xgb_none", "logreg"}
    row = out["table"].set_index("model").loc[out["selected_model"]]
    reports = tmp_path / "reports"
    for fname in ("model_comparison.csv", "calibration.png", "cost_curve.png", "cost_sensitivity.csv", "phase2_summary.json"):
        assert (reports / fname).exists(), fname
    summary = json.loads((reports / "phase2_summary.json").read_text())
    assert summary["test_calibrated"]["pr_auc_ci_lo"] <= summary["test_calibrated"]["pr_auc"] <= summary["test_calibrated"]["pr_auc_ci_hi"]

    assert summary["metadata"]["cv_pr_auc"] == row["pr_auc"]          # metadata describes the SELECTED model

    bundle = load_bundle(str(tmp_path / "bundle.joblib"))
    assert bundle["decision"]["threshold"] == summary["threshold"]      # ONE threshold, stored with the model
    assert {"alert_rate_oof", "alert_rate_test"} <= summary.keys()
    t = summary["test_at_threshold"]
    assert t["tp"] + t["fn"] == 20                       # the synthetic test block holds exactly 20 frauds
    assert t["tp"] + t["fp"] + t["fn"] + t["tn"] == 600   # and 600 rows (20% of 3000)
    assert t["savings"] == pytest.approx(t["cost_no_model"] - t["cost_model"])
    assert t["savings_ci_lo"] <= t["savings"] <= t["savings_ci_hi"]
    row = make_synthetic(n=3000, fraud_every=30).iloc[[5]][FEATURE_COLUMNS]
    p = score_frame(bundle["pipeline"], row, bundle["calibrator"])
    assert p.shape == (1,) and 0 <= p[0] <= 1


    # ── Phase 5: the bundle carries everything that must match the model ──
    from src.monitoring import registry
    from src.monitoring.reference import validate_reference
    validate_reference(bundle["reference"])
    assert bundle["reference"]["threshold"] == bundle["decision"]["threshold"]
    t = summary["test_at_threshold"]
    assert bundle["reference"]["meta"]["source"] == "held-out test block scored by the final model"
    assert bundle["reference"]["meta"]["n_total"] == t["tn"] + t["fp"] + t["fn"] + t["tp"]       # the whole test block
    assert bundle["reference"]["alert_rate"] == pytest.approx((t["tp"] + t["fp"]) / bundle["reference"]["meta"]["n_total"])
    assert bundle["reference"]["alert_rate"] == pytest.approx(summary["alert_rate_test"])
    assert bundle["reference"]["pr_auc_ci"] == pytest.approx([summary["test_calibrated"]["pr_auc_ci_lo"],
                                                              summary["test_calibrated"]["pr_auc_ci_hi"]])    # the reported test CI
    assert (bundle["explainer"] is not None) == (out["selected_model"] == "xgb_none")      # SHAP only for XGBoost
    assert bundle["metadata"]["model_version"] == 1
    assert registry.get_alias_version(cfg["mlflow"]["tracking_uri"], "fraud_sentinel", "champion") == 1
    assert (tmp_path / "versions" / "v1.joblib").exists()
    assert not (tmp_path / "shap.pkl").exists()
