"""
src/models/trainer.py
---------------------
Phase 2 training pipeline.   Run:  python -m src.models.trainer [--candidates a,b] [--n-boot N]

 1. load -> de-duplicate -> chronological split: development (earliest 80%) / test (latest 20%)
 2. compare candidates with expanding-window time-ordered CV on development data only
 3. pick the simplest candidate within one standard error of the best pooled out-of-fold PR-AUC
    (the test set is NOT used to choose)
 4. choose a probability calibrator from out-of-fold predictions (leave-one-fold-out)
 5. choose the alert threshold that maximises savings under the cost model, on the
    calibrated out-of-fold predictions (the "validation" set: 257 frauds, not 33)
 6. refit the chosen candidate on all development data
 7. report ONCE on the test set at that threshold (with bootstrap CIs); save one model
    artifact containing model + calibrator + threshold + SHAP explainer + drift reference;
    log to MLflow and register the model there (alias "champion")
"""

import argparse
import json
import logging
import os
import shutil
from typing import Dict, Optional, Sequence

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.calibration import apply_calibrator, fit_calibrator, select_calibration_method
from src.config import load_config
from src.cost import (
    THRESHOLD_GRID,
    bootstrap_savings_ci,
    choose_threshold,
    confusion_and_cost,
    plot_savings_curves,
    savings_curve,
    sensitivity_table,
)
from src.data.preprocessor import deduplicate, dev_test_split, load_raw
from src.evaluation import bootstrap_ci, plot_calibration, summarize
from src.explainability.shap_explainer import SHAPExplainer
from src.models.cross_validation import cross_validate, select_model
from src.models.fraud_detector import FraudDetector
from src.monitoring import registry
from src.monitoring.reference import build_reference
from src.schema import AMOUNT_COLUMN, TARGET_COLUMN, TIME_COLUMN, enforce_schema
from src.scoring import make_bundle, to_model_input, write_bundle

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
logger = logging.getLogger(__name__)


def _finite(d: Dict[str, float]) -> Dict[str, float]:
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and np.isfinite(v)}


def _register(config: Dict, run_id: str) -> int:
    """Register the logged model as the next version and make it the champion. The registry is the
    system of record for versions; if it is unreachable we fall back to version 1 and say so."""
    name = config.get("retraining", {}).get("registry_name", "fraud_sentinel")
    try:
        v = registry.register_version(config["mlflow"]["tracking_uri"], name, run_id, alias=registry.CHAMPION)
        logger.info("Registered %s version %d (alias champion).", name, v)
        return v
    except Exception as exc:                      # broad on purpose: a registry problem must not lose the trained model
        logger.warning("Model registry unavailable (%s): bundle saved as version 1, NOT registered.", exc)
        return 1


def run_training_pipeline(
    config_path: Optional[str] = None,
    raw_path: Optional[str] = None,
    model_path: Optional[str] = None,
    candidates: Optional[Sequence[str]] = None,
    n_boot: Optional[int] = None,
) -> Dict:
    config = load_config(config_path)
    cfg_t = config["training"]
    raw_path = raw_path or config["data"]["raw_path"]
    model_path = model_path or config["artifacts"]["model_path"]
    reports = config["artifacts"]["reports_dir"]
    names = list(candidates or cfg_t["candidates"])
    n_boot = n_boot or cfg_t["bootstrap_resamples"]
    target = cfg_t["target_precision"]
    tag = int(round(target * 100))
    os.makedirs(reports, exist_ok=True)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    # MLflow's DB migration (Alembic) resets the root logger to WARNING, which would
    # silently hide every INFO line below. Re-apply our config after it has run.
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, force=True)

    with mlflow.start_run(run_name=f"{config['model']['name']}-v{config['model']['version']}") as run:
        # ── 1. data ──────────────────────────────────────────────────────────
        df, n_dups = deduplicate(load_raw(raw_path))
        dev, test = dev_test_split(df, config["data"]["test_frac"])
        X_dev, y_dev = enforce_schema(dev), dev[TARGET_COLUMN].reset_index(drop=True)
        X_test, y_test = enforce_schema(test), test[TARGET_COLUMN].reset_index(drop=True)

        # ── 2. compare candidates (development data only) ────────────────────
        table, oof, fold_id = cross_validate(
            names, X_dev, y_dev, config, cfg_t["n_cv_chunks"], target, n_boot
        )
        table.to_csv(os.path.join(reports, "model_comparison.csv"), index=False)
        show = ["model", "pr_auc", "pr_auc_ci_lo", "pr_auc_ci_hi", f"recall_at_p{tag}", "roc_auc",
                "fold_pr_auc_mean", "fold_pr_auc_std", "fit_seconds"]
        logger.info("CV COMPARISON (pooled out-of-fold, development data)\n%s",
                    table[show].round(4).to_string(index=False))
        for _, row in table.iterrows():
            with mlflow.start_run(run_name=f"cv-{row['model']}", nested=True):
                mlflow.log_param("candidate", row["model"])
                mlflow.log_metrics(_finite({k: float(v) for k, v in row.items()
                                            if k not in ("model", "fold_pr_aucs")}))

        # ── 3. select by CV (never by test): simplest model within 1 SE of the best ─
        best, why = select_model(table, cfg_t["simplicity_order"])
        logger.info("Selected %s | %s", best, why)

        # ── 4. calibration, chosen from out-of-fold predictions ──────────────
        scored = fold_id >= 0
        y_oof, p_oof = y_dev.to_numpy()[scored], oof[best][scored]
        method, cal_losses, cal_oof = select_calibration_method(
            p_oof, y_oof, fold_id[scored], cfg_t["calibration_methods"]
        )
        logger.info("Calibration out-of-fold log loss: %s -> using '%s'",
                    {k: round(v, 5) for k, v in cal_losses.items()}, method)
        calibrator = None if method == "none" else fit_calibrator(method, p_oof, y_oof)

        # ── 5. cost-based threshold, chosen on calibrated OUT-OF-FOLD predictions ─
        cfg_d = config["decision"]
        review, fixed = cfg_d["review_cost"], cfg_d["missed_fraud_fixed_cost"]
        a_oof = X_dev[AMOUNT_COLUMN].to_numpy()[scored]
        p_oof_cal = cal_oof[method]
        threshold, oof_savings = choose_threshold(y_oof, p_oof_cal, a_oof, review, fixed)
        oof_at_t = confusion_and_cost(y_oof, p_oof_cal, a_oof, threshold, review, fixed)
        logger.info("Threshold %.3f (review cost %s): out-of-fold savings %.0f of %.0f (%.1f%%), "
                    "%d alerts, precision %.3f, recall %.3f", threshold, review, oof_at_t["savings"],
                    oof_at_t["cost_no_model"], 100 * oof_at_t["savings_pct"], oof_at_t["alerts"],
                    oof_at_t["precision"], oof_at_t["recall"])
        if threshold > 1.0:
            logger.warning("No threshold saves money under this cost model: the model would never alert.")
        decision = {"threshold": threshold, "high_probability": cfg_d["high_probability"],
                    "review_cost": review, "missed_fraud_fixed_cost": fixed,
                    "selected_on": "calibrated cross-validated out-of-fold predictions"}

        # ── 6. final model on all development data ───────────────────────────
        detector = FraudDetector(config, best).fit(X_dev, y_dev)

        # ── 7. one-time test report ──────────────────────────────────────────
        raw_test = detector.predict_proba(X_test)
        cal_test = apply_calibrator(calibrator, raw_test)
        y_t = y_test.to_numpy()
        # The drift reference is the HELD-OUT test block as the FINAL model scores it. Two reasons it is not the
        # development rows with their out-of-fold scores: (1) out-of-fold scores come from smaller, earlier models, so
        # their distribution differs from what the deployed model produces on normal traffic (measured: score PSI 1.9
        # on a world with no drift at all); (2) the latest data is what live traffic will resemble. Features, scores,
        # alert rate and the PR-AUC interval all describe the same rows, scored by the model that will be serving.
        reference = build_reference(X_test, cal_test, y_t, threshold,
                                    n_rows=config.get("monitoring", {}).get("reference_rows", 20000), n_boot=n_boot,
                                    source="held-out test block scored by the final model")
        logger.info("Drift reference: %d rows kept of %d, alert rate %.4f%%, PR-AUC CI [%.3f, %.3f]",
                    reference["meta"]["n_rows"], reference["meta"]["n_total"], 100 * reference["alert_rate"],
                    *reference["pr_auc_ci"])
        report = {"selected_model": best, "calibration": method, "calibration_cv_log_loss": cal_losses}
        for label, p in (("raw", raw_test), ("calibrated", cal_test)):
            m = summarize(y_t, p, target)
            m["pr_auc_ci_lo"], m["pr_auc_ci_hi"] = bootstrap_ci(y_t, p, average_precision_score, n_boot)
            report[f"test_{label}"] = m
            logger.info("TEST (%s, %d frauds in %s rows): %s", label, y_t.sum(), f"{len(y_t):,}",
                        {k: round(v, 4) for k, v in m.items()})
        # decision-level results: ONE stored threshold, applied to calibrated test probabilities
        a_t = X_test[AMOUNT_COLUMN].to_numpy()
        at_t = confusion_and_cost(y_t, cal_test, a_t, threshold, review, fixed)
        at_t["savings_ci_lo"], at_t["savings_ci_hi"] = bootstrap_savings_ci(
            y_t, cal_test, a_t, threshold, review, fixed, n_boot)
        report["threshold"] = threshold
        report["oof_at_threshold"] = oof_at_t
        report["test_at_threshold"] = at_t
        logger.info("TEST at threshold %.3f: TN=%d FP=%d FN=%d TP=%d | precision %.3f recall %.3f | savings %.0f "
                    "[%.0f, %.0f] = %.1f%% of fraud cost %.0f", threshold, at_t["tn"], at_t["fp"], at_t["fn"],
                    at_t["tp"], at_t["precision"], at_t["recall"], at_t["savings"], at_t["savings_ci_lo"],
                    at_t["savings_ci_hi"], 100 * at_t["savings_pct"], at_t["cost_no_model"])
        # Does the threshold transfer? Compare alert volume out-of-fold vs test.
        oof_rate, test_rate = oof_at_t["alerts"] / len(y_oof), at_t["alerts"] / len(y_t)
        report["alert_rate_oof"], report["alert_rate_test"] = oof_rate, test_rate
        logger.info("Alert rate: out-of-fold %.4f%% vs test %.4f%%", 100 * oof_rate, 100 * test_rate)
        if oof_rate > 0 and not 0.5 <= test_rate / oof_rate <= 2.0:
            logger.warning("Test alert rate differs from the out-of-fold rate by more than 2x: the threshold may "
                           "not transfer to the final model (calibration shift or too few frauds). Treat the "
                           "savings estimate with caution.")
        sens = sensitivity_table(y_oof, p_oof_cal, a_oof, y_t, cal_test, a_t, cfg_d["review_cost_sensitivity"], fixed)
        report["sensitivity_to_review_cost"] = sens
        pd.DataFrame(sens).to_csv(os.path.join(reports, "cost_sensitivity.csv"), index=False)
        logger.info("SENSITIVITY (threshold chosen on out-of-fold data, reported on test)\n%s",
                    pd.DataFrame(sens)[["review_cost", "threshold", "alerts", "tp", "fp", "fn", "precision", "recall",
                                        "savings", "savings_pct"]].round(3).to_string(index=False))
        plot_savings_curves(os.path.join(reports, "cost_curve.png"),
                            {"out-of-fold (dev, used to choose)": (THRESHOLD_GRID, oof_savings),
                             "test (for display only)": (THRESHOLD_GRID, savings_curve(y_t, cal_test, a_t, THRESHOLD_GRID, review, fixed))},
                            threshold)
        plot_calibration(os.path.join(reports, "calibration.png"),
                         {"raw (test)": (y_t, raw_test), "calibrated (test)": (y_t, cal_test),
                          "raw (CV out-of-fold)": (y_oof, p_oof)})

        # ── SHAP (tree explainer is only wired for XGBoost) ──────────────────
        clf = detector.pipeline.named_steps["clf"]
        explainer = None
        if isinstance(clf, xgb.XGBClassifier):
            bg = to_model_input(detector.pipeline, X_dev.sample(min(1000, len(X_dev)), random_state=42))
            explainer = SHAPExplainer(model=clf).fit(X_background=bg, feature_names=list(bg.columns))
            explainer.plot_beeswarm(
                X_sample=to_model_input(detector.pipeline, X_test.sample(min(500, len(X_test)), random_state=42)),
                save_path=os.path.join(reports, "shap_beeswarm.png"),
            )
        else:
            logger.info("Selected model is not XGBoost: skipping SHAP explainer.")

        # ── artifact + MLflow ────────────────────────────────────────────────
        metadata = {
            "selected_model": best, "calibration": method, "n_duplicates_removed": n_dups,
            "n_dev": len(dev), "n_test": len(test),
            "dev_time_range": [float(dev[TIME_COLUMN].min()), float(dev[TIME_COLUMN].max())],
            "test_time_range": [float(test[TIME_COLUMN].min()), float(test[TIME_COLUMN].max())],
            "cv_pr_auc": float(table.loc[table["model"] == best, "pr_auc"].iloc[0]),   # the SELECTED model's CV score
        }
        mlflow.sklearn.log_model(detector.pipeline, artifact_path="model")
        version = _register(config, run.info.run_id)
        metadata["model_version"] = version
        bundle = make_bundle(detector.pipeline, decision, metadata, calibrator, explainer, reference)
        write_bundle(bundle, model_path)
        versions_dir = os.path.join(os.path.dirname(model_path) or ".", "versions")
        os.makedirs(versions_dir, exist_ok=True)
        shutil.copy2(model_path, os.path.join(versions_dir, f"v{version}.joblib"))
        with open(os.path.join(reports, "phase2_summary.json"), "w") as f:
            json.dump({"cv_table": table.to_dict("records"), **report, "metadata": metadata}, f, indent=2, default=float)

        mlflow.log_metrics(_finite({f"test_decision_{k}": float(v) for k, v in at_t.items()}))
        mlflow.log_params({"threshold": threshold, "review_cost": review, "selected_model": best, "calibration": method, "n_cv_chunks": cfg_t["n_cv_chunks"],
                           "n_dev": len(dev), "n_test": len(test), "n_duplicates_removed": n_dups})
        for label in ("raw", "calibrated"):
            mlflow.log_metrics(_finite({f"test_{label}_{k}": v for k, v in report[f"test_{label}"].items()}))
        mlflow.log_artifacts(reports, artifact_path="reports")
        mlflow.log_artifact(config_path or os.environ.get("FRAUD_CONFIG", "config/config.yaml"), artifact_path="config")
        mlflow.log_artifact(model_path, artifact_path="bundle")
        logger.info("Run ID: %s | model v%s saved -> %s", run.info.run_id, version, model_path)

    return {"table": table, **report}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", help="comma-separated subset, e.g. xgb_smote,logreg")
    ap.add_argument("--n-boot", type=int, help="bootstrap resamples (default from config)")
    a = ap.parse_args()
    run_training_pipeline(candidates=a.candidates.split(",") if a.candidates else None, n_boot=a.n_boot)
