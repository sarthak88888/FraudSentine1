"""
src/monitoring/retrain.py
-------------------------
Challenger retraining. It runs in its OWN process (the stream and the API never wait for it), started by
the drift monitor through launch_retraining(), or by hand:

    python -m src.monitoring.retrain --recent data/live/recent_labeled_<ts>.csv

What it does, in order, and why:
  1. LOCK          one retraining at a time (retrain.lock; a dead or very old lock is taken over).
  2. GATE          refuse to train on too few labelled rows or frauds (a model fitted on 5 frauds is noise).
  3. SPLIT         the NEWEST share (holdout_frac) of the recent labelled rows becomes the FIXED EVALUATION
                   SET. It is written to disk with a content hash and is never trained on.
  4. TRAIN         the champion's own recipe (same model family, same params) on development rows (weight 1)
                   plus the older recent rows (weight recent_weight). Calibration and the alert threshold are
                   re-derived from time-ordered out-of-fold predictions, exactly as the trainer does.
  5. COMPARE       candidate vs champion on the fixed evaluation set with a PAIRED bootstrap, and a guard on
                   the ORIGINAL test block (a candidate that "forgets" the old world is refused).
  6. DECIDE        promotion_decision(): all three conditions must hold.
  7. REGISTER      the candidate is registered in MLflow (alias "candidate") whatever the outcome.
  8. PUBLISH       only if promoted: atomic swap of the served file (model_store.publish_bundle), and ONLY THEN
                   does the registry alias "champion" move, so the registry never names a model that is not
                   deployed.
The new model's drift reference is the fixed evaluation set scored by the new model: rows it never trained
on, so its scores and PR-AUC interval are honest (in-sample scores would be too good and would make every
live window look "degraded", i.e. an endless retraining loop).
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import psutil
import xgboost as xgb
from sklearn.metrics import average_precision_score

from src.calibration import apply_calibrator, fit_calibrator, select_calibration_method
from src.config import load_config
from src.cost import choose_threshold, confusion_and_cost
from src.data.preprocessor import deduplicate, dev_test_split, load_raw
from src.evaluation import bootstrap_ci, paired_bootstrap_better
from src.explainability.shap_explainer import SHAPExplainer
from src.models.candidates import CANDIDATES, fit_candidate
from src.models.cross_validation import cross_validate
from src.monitoring import registry
from src.monitoring.model_store import publish_bundle
from src.monitoring.reference import build_reference
from src.schema import AMOUNT_COLUMN, FEATURE_COLUMNS, TARGET_COLUMN, enforce_schema
from src.scoring import load_bundle, make_bundle, score_frame, to_model_input, write_bundle

logger = logging.getLogger(__name__)

RECENT_COLUMNS = ["id"] + FEATURE_COLUMNS + ["score", "label"]


# ── lock ─────────────────────────────────────────────────────────────────────
class LockHeld(Exception):
    pass


class RetrainLock:
    """
    A lock FILE shared by processes. Created atomically (O_EXCL). A lock whose owner process is gone, or that
    is older than max_age_s, is stale and is taken over; a lock that is merely being written (unreadable,
    but young) is respected. release() removes the file only if it is still OURS.
    """

    def __init__(self, path: str, max_age_s: float = 6 * 3600.0, pid_exists: Callable[[int], bool] = psutil.pid_exists,
                 clock: Callable[[], float] = time.time):
        self.path, self.max_age_s, self.pid_exists, self.clock = path, max_age_s, pid_exists, clock
        self._mine = False

    def _read(self) -> Optional[Dict[str, Any]]:
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _is_stale(self) -> bool:
        info = self._read()
        try:
            age = self.clock() - os.path.getmtime(self.path)
        except OSError:
            return False                                   # it vanished: the next create attempt decides
        if info is None:                                   # half-written or damaged: only old ones are stale
            return age > self.max_age_s
        return (not self.pid_exists(int(info.get("pid", -1)))) or (self.clock() - float(info.get("started", 0))) > self.max_age_s

    def acquire(self) -> bool:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self._is_stale():
                    logger.warning("Taking over a stale retraining lock: %s", self.path)
                    try:
                        os.remove(self.path)
                    except OSError:
                        pass
                    continue
                return False
            with os.fdopen(fd, "w") as f:
                json.dump({"pid": os.getpid(), "started": self.clock()}, f)
            self._mine = True
            return True
        return False

    def is_held(self) -> bool:
        """True if another live process currently holds this lock (without trying to take it)."""
        return os.path.exists(self.path) and not self._is_stale()

    def release(self) -> None:
        if not self._mine:
            return
        info = self._read()
        if info is not None and info.get("pid") == os.getpid():
            try:
                os.remove(self.path)
            except OSError:
                pass
        self._mine = False

    def __enter__(self) -> "RetrainLock":
        if not self.acquire():
            raise LockHeld(self.path)
        return self

    def __exit__(self, *exc) -> None:
        self.release()


# ── data ─────────────────────────────────────────────────────────────────────
def load_recent(path: str) -> pd.DataFrame:
    """The labelled rows the drift monitor saved: validated, in arrival order, one row per id (the last wins)."""
    df = pd.read_csv(path)
    missing = [c for c in RECENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    df = df[RECENT_COLUMNS]
    ok = np.isfinite(df[FEATURE_COLUMNS + ["score", "label"]].to_numpy(dtype=float)).all(axis=1)
    df = df[ok]
    df = df[df["label"].isin([0, 1])]
    df = df.drop_duplicates("id", keep="last").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


def check_gate(recent: pd.DataFrame, rcfg: Dict[str, Any]) -> Tuple[bool, str]:
    n, pos = len(recent), int(recent["label"].sum())
    if n < rcfg["min_labeled_rows"]:
        return False, f"only {n} labelled rows (need >= {rcfg['min_labeled_rows']})"
    if pos < rcfg["min_labeled_positives"]:
        return False, f"only {pos} labelled frauds (need >= {rcfg['min_labeled_positives']})"
    return True, "ok"


def split_recent(recent: pd.DataFrame, holdout_frac: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(older rows for training, NEWEST rows for the fixed evaluation set); rows are in arrival order."""
    n_eval = int(round(len(recent) * holdout_frac))
    if n_eval < 1 or n_eval >= len(recent):
        raise ValueError(f"holdout_frac {holdout_frac} leaves no rows on one side ({len(recent)} rows)")
    return recent.iloc[: len(recent) - n_eval], recent.iloc[len(recent) - n_eval:].reset_index(drop=True)   # the prefix already starts at 0


def freeze_eval(eval_rows: pd.DataFrame, live_dir: str) -> Tuple[str, str]:
    """Write the evaluation rows to data/live/eval/fixed_eval_<sha>.csv. The name carries a hash of the content,
    so the exact set a decision was based on can always be identified (and re-checked)."""
    payload = eval_rows.to_csv(index=False).encode("utf-8")
    sha = hashlib.sha256(payload).hexdigest()[:12]
    folder = os.path.join(live_dir, "eval")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"fixed_eval_{sha}.csv")
    if not os.path.exists(path):
        with open(path + ".tmp", "wb") as f:
            f.write(payload)
        os.replace(path + ".tmp", path)
    return path, sha


# ── the decision ─────────────────────────────────────────────────────────────
def promotion_decision(eval_cmp: Dict[str, float], pr_champ_test: float, pr_cand_test: float,
                       rcfg: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Promote only if ALL hold: (1) the candidate beats the champion on the fixed evaluation set in at least
    min_p_better of the paired resamples, (2) it is above the champion there on the full set, (3) it has not
    regressed by more than regression_tolerance on the ORIGINAL test block. Returns (promote, failed reasons)."""
    failed: List[str] = []
    if eval_cmp["p_b_better"] < rcfg["min_p_better"]:
        failed.append("P(candidate better) too low")
    if not eval_cmp["diff"] > 0:
        failed.append("candidate not above champion on fixed eval set")
    if pr_cand_test < pr_champ_test - rcfg["regression_tolerance"]:
        failed.append("regression on original test block")
    return (not failed), failed


# ── the pipeline ─────────────────────────────────────────────────────────────
def _finite(d: Dict[str, Any]) -> Dict[str, float]:
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float)) and np.isfinite(v)}


def _write_report(report: Dict[str, Any], reports_dir: str) -> str:
    folder = os.path.join(reports_dir, "retrain")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"retrain_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json")
    with open(path + ".tmp", "w") as f:
        json.dump(report, f, indent=2, default=float)
    os.replace(path + ".tmp", path)
    return path


def run_retraining(config: Dict[str, Any], recent_csv: str, raw_path: Optional[str] = None,
                   model_path: Optional[str] = None, live_dir: Optional[str] = None,
                   reports_dir: Optional[str] = None, n_boot: Optional[int] = None) -> Dict[str, Any]:
    """Run one retraining attempt and return (and save) its report. Never raises for an expected outcome:
    status is one of skipped_locked, skipped_gate, skipped_eval, rejected, promoted, publish_failed, failed."""
    rcfg, cfg_t = config["retraining"], config["training"]
    mon = config.get("monitoring", {})
    raw_path = raw_path or config["data"]["raw_path"]
    model_path = model_path or config["artifacts"]["model_path"]
    live_dir = live_dir or mon.get("live_dir", "data/live")
    reports_dir = reports_dir or config["artifacts"]["reports_dir"]
    n_boot = n_boot or cfg_t["bootstrap_resamples"]
    started = time.time()
    report: Dict[str, Any] = {"status": None, "reasons": [], "recent_file": recent_csv,
                              "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    lock = RetrainLock(os.path.join(live_dir, "retrain.lock"))
    if not lock.acquire():
        report.update(status="skipped_locked", reasons=["another retraining is running"])
        return report
    try:
        report = _run(config, rcfg, cfg_t, recent_csv, raw_path, model_path, live_dir, reports_dir, n_boot, report)
    except Exception as exc:
        logger.exception("Retraining failed")
        report.update(status="failed", reasons=[f"{type(exc).__name__}: {exc}"])
    finally:
        lock.release()
    report["seconds"] = round(time.time() - started, 1)
    report["report_file"] = _write_report(report, reports_dir)
    logger.info("Retraining finished: %s %s", report["status"], report["reasons"])
    return report


def _run(config, rcfg, cfg_t, recent_csv, raw_path, model_path, live_dir, reports_dir, n_boot, report):
    champ = load_bundle(model_path)
    champ_version = champ["metadata"].get("model_version")
    selected = champ["metadata"].get("selected_model")
    if selected not in CANDIDATES:
        raise ValueError(f"the champion does not name a known model recipe (selected_model={selected!r})")
    report.update(champion_version=champ_version, recipe=selected)

    # 2. gate
    recent = load_recent(recent_csv)
    ok, why = check_gate(recent, rcfg)
    report.update(n_recent=len(recent), n_recent_frauds=int(recent["label"].sum()))
    if not ok:
        report.update(status="skipped_gate", reasons=[why])
        return report

    # 3. split + frozen evaluation set
    recent_train, recent_eval = split_recent(recent, rcfg["holdout_frac"])
    eval_frauds = int(recent_eval["label"].sum())
    report.update(n_recent_train=len(recent_train), n_eval=len(recent_eval), n_eval_frauds=eval_frauds)
    if eval_frauds < rcfg["min_eval_positives"]:
        report.update(status="skipped_eval", reasons=[f"only {eval_frauds} frauds in the evaluation set "
                                                      f"(need >= {rcfg['min_eval_positives']})"])
        return report
    eval_path, sha = freeze_eval(recent_eval, live_dir)
    report.update(eval_file=eval_path, eval_sha=sha)

    # 4. training data: development rows (weight 1) then older recent rows (weight recent_weight); time order kept
    df, _ = deduplicate(load_raw(raw_path))
    dev, test = dev_test_split(df, config["data"]["test_frac"])
    X_dev, y_dev = enforce_schema(dev), dev[TARGET_COLUMN].reset_index(drop=True)
    X_test, y_test = enforce_schema(test), test[TARGET_COLUMN].to_numpy()
    X_rt, y_rt = enforce_schema(recent_train[FEATURE_COLUMNS]), recent_train["label"]
    X_all = pd.concat([X_dev, X_rt], ignore_index=True)
    y_all = pd.concat([y_dev, y_rt.reset_index(drop=True)], ignore_index=True)
    w_all = np.r_[np.ones(len(X_dev)), np.full(len(X_rt), float(rcfg["recent_weight"]))]
    if CANDIDATES[selected][1] == "smote":
        raise ValueError("the champion's recipe uses SMOTE, which cannot be combined with sample weights")

    table, oof, fold_id = cross_validate([selected], X_all, y_all, config, cfg_t["n_cv_chunks"],
                                         cfg_t["target_precision"], n_boot, sample_weight=w_all)
    cv_pr = float(table["pr_auc"].iloc[0])

    # calibration + threshold from out-of-fold predictions (the trainer's procedure)
    scored = fold_id >= 0
    y_oof, p_oof = y_all.to_numpy()[scored], oof[selected][scored]
    method, cal_losses, cal_oof = select_calibration_method(p_oof, y_oof, fold_id[scored], cfg_t["calibration_methods"])
    calibrator = None if method == "none" else fit_calibrator(method, p_oof, y_oof)
    cfg_d = config["decision"]
    review, fixed = cfg_d["review_cost"], cfg_d["missed_fraud_fixed_cost"]
    threshold, _ = choose_threshold(y_oof, cal_oof[method], X_all[AMOUNT_COLUMN].to_numpy()[scored], review, fixed)
    decision = {"threshold": threshold, "high_probability": cfg_d["high_probability"], "review_cost": review,
                "missed_fraud_fixed_cost": fixed, "selected_on": "calibrated out-of-fold predictions (retraining)"}

    cand = fit_candidate(selected, X_all, y_all, config, sample_weight=w_all)
    cand_score = lambda X: apply_calibrator(calibrator, cand.predict_proba(X)[:, 1])          # noqa: E731
    champ_score = lambda X: score_frame(champ["pipeline"], X, champ["calibrator"], validated=True)   # noqa: E731

    # 5. compare on the fixed evaluation set and on the original test block
    X_ev, y_ev = enforce_schema(recent_eval[FEATURE_COLUMNS]), recent_eval["label"].to_numpy()
    p_champ_ev, p_cand_ev = champ_score(X_ev), cand_score(X_ev)
    cmp_ = paired_bootstrap_better(y_ev, p_champ_ev, p_cand_ev, average_precision_score, rcfg["eval_bootstrap"])
    pr_ch_test = float(average_precision_score(y_test, champ_score(X_test)))
    pr_ca_test = float(average_precision_score(y_test, cand_score(X_test)))
    promote, failed = promotion_decision(cmp_, pr_ch_test, pr_ca_test, rcfg)

    a_ev = X_ev[AMOUNT_COLUMN].to_numpy()
    cost_champ = confusion_and_cost(y_ev, p_champ_ev, a_ev, champ["decision"]["threshold"], review, fixed)
    cost_cand = confusion_and_cost(y_ev, p_cand_ev, a_ev, threshold, review, fixed)
    report["evaluation"] = {
        "champion_pr_auc": float(average_precision_score(y_ev, p_champ_ev)),
        "candidate_pr_auc": float(average_precision_score(y_ev, p_cand_ev)),
        "champion_pr_auc_ci": list(bootstrap_ci(y_ev, p_champ_ev, average_precision_score, rcfg["eval_bootstrap"])),
        "candidate_pr_auc_ci": list(bootstrap_ci(y_ev, p_cand_ev, average_precision_score, rcfg["eval_bootstrap"])),
        **{f"paired_{k}": v for k, v in cmp_.items()},
        "champion_pr_auc_original_test": pr_ch_test, "candidate_pr_auc_original_test": pr_ca_test,
        "champion_alert_rate_eval": cost_champ["alerts"] / len(y_ev), "candidate_alert_rate_eval": cost_cand["alerts"] / len(y_ev),
        "champion_savings_eval": cost_champ["savings"], "candidate_savings_eval": cost_cand["savings"],   # report only, not a gate
        "candidate_cv_pr_auc": cv_pr, "calibration": method, "candidate_threshold": threshold,
        "champion_threshold": champ["decision"]["threshold"],
    }
    report["reasons"] = failed

    # 6. the candidate bundle: reference = the fixed evaluation rows scored by the NEW model (honest, never trained on)
    explainer = None
    clf = cand.named_steps["clf"]
    if isinstance(clf, xgb.XGBClassifier):
        bg = to_model_input(cand, X_all.sample(min(1000, len(X_all)), random_state=42))
        explainer = SHAPExplainer(model=clf).fit(X_background=bg, feature_names=list(bg.columns))
    reference = build_reference(X_ev, p_cand_ev, y_ev, threshold, n_rows=config.get("monitoring", {}).get("reference_rows", 20000),
                                n_boot=n_boot, source=f"fixed evaluation set {sha} scored by the retrained model")

    # 7. register the candidate (always), then publish and promote (only if it won)
    uri, name = config["mlflow"]["tracking_uri"], rcfg["registry_name"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=f"retrain-from-v{champ_version}") as run:
        mlflow.sklearn.log_model(cand, artifact_path="model")
        version = registry.register_version(uri, name, run.info.run_id, alias=registry.CANDIDATE,
                                            tags={"outcome": "promoted" if promote else "rejected", "eval_sha": sha})
        metadata = {**champ["metadata"], "model_version": version, "retrained_from": champ_version, "eval_sha": sha,
                    "calibration": method, "trained_on_recent_rows": len(X_rt), "recent_weight": rcfg["recent_weight"],
                    "cv_pr_auc": cv_pr}
        bundle = make_bundle(cand, decision, metadata, calibrator, explainer, reference)
        report.update(candidate_version=version)
        mlflow.log_params({"champion_version": champ_version, "candidate_version": version, "recipe": selected,
                           "eval_sha": sha, "outcome": "promoted" if promote else "rejected"})
        mlflow.log_metrics(_finite({k: v for k, v in report["evaluation"].items() if not isinstance(v, (list, str))}))
        versions_dir = os.path.join(os.path.dirname(model_path) or ".", "versions")
        if promote:
            try:
                archived = publish_bundle(bundle, model_path, version, versions_dir)
                registry.promote(uri, name, version)
                report.update(status="promoted")
            except Exception as exc:
                logger.exception("Publishing the promoted model failed; the champion is unchanged")
                report.update(status="publish_failed", reasons=[f"{type(exc).__name__}: {exc}"])
                archived = os.path.join(versions_dir, f"v{version}.joblib")
                write_bundle(bundle, archived)
        else:
            archived = os.path.join(versions_dir, f"v{version}.joblib")
            write_bundle(bundle, archived)
            report.update(status="rejected")
        mlflow.log_artifact(archived, artifact_path="bundle")
        report["archived_bundle"] = archived
    report["registry"] = registry.describe(uri, name)
    return report


# ── starting it from the monitor ─────────────────────────────────────────────
def launch_retraining(recent_csv: str, config_path: Optional[str] = None, extra_args: Sequence[str] = (),
                      log_dir: str = "reports/retrain", popen: Callable[..., Any] = subprocess.Popen,
                      python: str = sys.executable, windows: bool = os.name == "nt",
                      cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> Any:
    """Start retraining as a SEPARATE, detached process so the stream and the API are never blocked by it.
    Its output goes to a log file. This is the `on_trigger` callback of DriftMonitor.
    cwd / env (default: inherit) let a caller run it from another directory or with another environment."""
    os.makedirs(log_dir, exist_ok=True)
    cmd = [python, "-m", "src.monitoring.retrain", "--recent", recent_csv, *extra_args]
    if config_path:
        cmd += ["--config", config_path]
    log = open(os.path.join(log_dir, f"retrain_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log"), "ab")
    kwargs: Dict[str, Any] = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    if cwd is not None:
        kwargs["cwd"] = cwd
    if env is not None:
        kwargs["env"] = env
    if windows:                                                          # Windows: do not die with the parent's console
        kwargs["creationflags"] = 0x00000200 | 0x00000008                # CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    logger.info("Launching retraining: %s", " ".join(cmd))
    try:
        return popen(cmd, **kwargs)
    finally:
        log.close()                                                      # the child has its own copy of the handle


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Retrain a challenger model and promote it only if it is better.")
    ap.add_argument("--recent", required=True, help="recent_labeled_<ts>.csv written by the drift monitor")
    ap.add_argument("--config", help="config file (default: config/config.yaml)")
    ap.add_argument("--raw-path", help="development/test data CSV (default: data.raw_path)")
    ap.add_argument("--model-path", help="the served model bundle (default: artifacts.model_path)")
    ap.add_argument("--n-boot", type=int)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s", force=True)
    report = run_retraining(load_config(a.config), a.recent, raw_path=a.raw_path, model_path=a.model_path, n_boot=a.n_boot)
    print(json.dumps({k: report.get(k) for k in ("status", "reasons", "champion_version", "candidate_version", "report_file")}))
    return 2 if report["status"] in ("failed", "publish_failed") else 0


if __name__ == "__main__":
    sys.exit(main())
