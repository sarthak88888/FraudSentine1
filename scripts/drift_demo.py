"""
scripts/drift_demo.py
---------------------
A reproducible, end-to-end demonstration of drift detection and challenger retraining, in its OWN
workspace (it never touches your models/, reports/ or mlruns). No Kafka or Docker needed.

    python -m scripts.drift_demo                      # the story + the analysis (a few minutes)
    python -m scripts.drift_demo --quick              # smaller, faster (about a minute)
    python -m scripts.drift_demo --skip-analysis      # only the story
    python -m scripts.drift_demo --source kaggle      # real data: drift flags on disjoint chunks of the test block

THE STORY (synthetic world, known truth):
  1. train a baseline champion on an old world (the real trainer, the real registry)
  2. stream normal traffic through the real scoring service (the producer's own message format)
  3. the world drifts; the monitor flags it; retraining starts in a SEPARATE process while the stream keeps flowing
  4. the candidate is compared with the champion; if it wins it is published and the service hot-reloads it
  5. a timeline of what happened, and the effect on alerts / recall / precision, is printed and saved

THE ANALYSIS:
  * false alarms: how often each rule flags a window that has NOT drifted (the original project's rule vs. this one)
  * detection power: how large a drift must be, and how large the window, before it is detected, next to how
    much the champion's PR-AUC actually suffers (a detected drift is not always a harmful one)

Everything printed comes from running this code; nothing is typed in by hand. The synthetic world is a test
bench: its numbers say how the mechanism behaves, not how real fraud behaves.
"""

import argparse
import json
import logging
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import average_precision_score

from src.monitoring.drift import DriftConfig, evaluate_window
from src.monitoring.retrain import launch_retraining
from src.monitoring.simulate import DEFAULT_DRIFT, synthetic_world
from src.schema import FEATURE_COLUMNS, enforce_schema
from src.scoring import load_bundle, score_frame
from src.streaming.cards import assign_card_ids
from src.streaming.producer import build_message
from src.streaming.service import FraudScoringService, RawMessage

REPO = Path(__file__).resolve().parents[1]
TOPICS = {"transactions": "tx", "alerts": "alerts", "explanations": "expl", "dead_letter": "dlq"}
logger = logging.getLogger("drift_demo")


# ═════════════════════════════ small, testable helpers ════════════════════════
def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (well behaved at 0 and n, unlike the normal approximation)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)            # exactly 0 at k = 0 (the formula leaves rounding dust)
    hi = min(1.0, centre + half)
    return float(lo), float(hi)


def legacy_rule(reference: pd.DataFrame, window: pd.DataFrame, alpha: float = 0.05, psi_threshold: float = 0.2) -> bool:
    """
    The ORIGINAL project's decision, reproduced: a window has drifted if ANY feature has PSI > 0.2 (equal-width
    bins) or a KS-test p-value < 0.05. With 29 features and alpha = 0.05, a window that did not change at all is
    flagged with probability about 1 - 0.95**29 = 77%.
    """
    for col in FEATURE_COLUMNS:
        ref, cur = reference[col].to_numpy(float), window[col].to_numpy(float)
        edges = np.histogram_bin_edges(ref, bins=10)
        exp_c, _ = np.histogram(ref, bins=edges)
        act_c, _ = np.histogram(np.clip(cur, edges[0], edges[-1]), bins=edges)
        e = np.where(exp_c == 0, 1e-6, exp_c) / len(ref)
        a = np.where(act_c == 0, 1e-6, act_c) / len(cur)
        if float(np.sum((a - e) * np.log(a / e))) > psi_threshold or stats.ks_2samp(ref, cur).pvalue < alpha:
            return True
    return False


Draw = Callable[[int, int], Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]]     # (n_rows, seed) -> (X, scores, labels)


def false_alarm_study(reference: Dict[str, Any], draw: Draw, n_windows: int, window_rows: int, cfg: DriftConfig,
                      seed: int = 0) -> Dict[str, Any]:
    """Flag rates of the new rule and of the original rule on windows that come from the SAME distribution as the reference."""
    new_flags = legacy_flags = 0
    reasons: Dict[str, int] = {}
    for k in range(n_windows):
        X, scores, _ = draw(window_rows, seed + k)
        r = evaluate_window(reference, X, scores, None, cfg)
        new_flags += int(r["drift_detected"])
        for why in r["reasons"]:
            key = why.split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
        legacy_flags += int(legacy_rule(reference["features"], X))
    return {"n_windows": n_windows, "window_rows": window_rows,
            "new_flagged": new_flags, "new_rate": new_flags / n_windows, "new_ci": wilson_interval(new_flags, n_windows),
            "legacy_flagged": legacy_flags, "legacy_rate": legacy_flags / n_windows,
            "legacy_ci": wilson_interval(legacy_flags, n_windows), "new_reasons": reasons}


DrawDrift = Callable[[float, int, int], Tuple[pd.DataFrame, np.ndarray, Optional[np.ndarray]]]   # (scale, n, seed)


def power_table(reference: Dict[str, Any], draw_drift: DrawDrift, scales: Sequence[float], window_sizes: Sequence[int],
                n_windows: int, cfg: DriftConfig, damage_rows: int = 20000, seed: int = 1000) -> List[Dict[str, Any]]:
    """For each drift strength and window size: how often the drift is detected, next to the champion's real PR-AUC
    under that drift (measured once on `damage_rows` labelled rows), so detection can be read against harm."""
    rows = []
    for scale in scales:
        X, scores, y = draw_drift(scale, damage_rows, seed - 1)
        pr = float(average_precision_score(y, scores)) if y is not None and y.sum() > 0 else float("nan")
        thr = reference["threshold"]
        for n in window_sizes:
            det = legacy = n_feat = 0
            for k in range(n_windows):
                Xw, sw, _ = draw_drift(scale, n, seed + 17 * k)
                r = evaluate_window(reference, Xw, sw, None, cfg)
                det += int(r["drift_detected"])
                legacy += int(legacy_rule(reference["features"], Xw))
                n_feat += sum(f["drifted"] for f in r["features"])
            rows.append({"drift_scale": scale, "window_rows": n, "n_windows": n_windows,
                         "detected": det, "detection_rate": det / n_windows, "detection_ci": wilson_interval(det, n_windows),
                         "legacy_rate": legacy / n_windows, "mean_features_drifted": n_feat / n_windows,
                         "champion_pr_auc": pr, "champion_alert_rate": float((scores >= thr).mean())})
    return rows


def phase_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Group scored rows by phase and report rows, alert rate, recall, precision and PR-AUC. Each record has
    phase, label (0/1), alert (bool), score."""
    out: Dict[str, Dict[str, Any]] = {}
    for phase in dict.fromkeys(r["phase"] for r in records):
        rec = [r for r in records if r["phase"] == phase]
        y = np.array([r["label"] for r in rec])
        a = np.array([r["alert"] for r in rec], dtype=bool)
        s = np.array([r["score"] for r in rec])
        tp = int((a & (y == 1)).sum())
        out[phase] = {"rows": len(rec), "frauds": int(y.sum()), "alerts": int(a.sum()),
                      "alert_rate": float(a.mean()), "recall": tp / y.sum() if y.sum() else float("nan"),
                      "precision": tp / a.sum() if a.sum() else float("nan"),
                      "pr_auc": float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")}
    return out


def format_timeline(events: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for e in events:
        extra = "  " + ", ".join(f"{k}={v}" for k, v in e.get("detail", {}).items()) if e.get("detail") else ""
        lines.append(f"[{e['t_s']:7.1f}s | row {e['rows']:>6}] {e['event']}{extra}")
    return "\n".join(lines)


# ═════════════════════════════ workspace and baseline ═════════════════════════
def demo_config(workdir: Path, quick: bool = False) -> Dict[str, Any]:
    cfg = yaml.safe_load((REPO / "config" / "config.yaml").read_text())
    cfg["model"]["params"].update(n_estimators=100, max_depth=4)                 # sized for a demo, not for production
    cfg["training"].update(candidates=["xgb_none"], bootstrap_resamples=30 if quick else 100)
    cfg["data"]["raw_path"] = str(workdir / "raw.csv")
    cfg["artifacts"] = {"model_path": str(workdir / "models" / "model_bundle.joblib"), "reports_dir": str(workdir / "reports")}
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{workdir / 'mlflow.db'}"
    cfg["monitoring"].update(window_rows=6000, check_interval_s=0, min_window_rows=500, bootstrap_resamples=100,
                             reports_dir=str(workdir / "reports" / "drift"), live_dir=str(workdir / "live"),
                             model_reload_check_s=0, use_stream_labels=True)
    cfg["retraining"].update(cooldown_s=30, eval_bootstrap=100 if quick else 300)    # real default: 3600 s
    return cfg


def build_baseline(workdir: Path, cfg: Dict[str, Any], seed: int, n_rows: int) -> None:
    """Write the old world to disk and train the real baseline on it (real trainer, real registry)."""
    from src.models.trainer import run_training_pipeline
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "config.yaml").write_text(yaml.safe_dump(cfg))
    synthetic_world(n_rows, 0.015, seed=seed * 10).to_csv(workdir / "raw.csv", index=False)
    here = os.getcwd()
    os.chdir(workdir)
    try:
        run_training_pipeline(config_path=str(workdir / "config.yaml"))
    finally:
        os.chdir(here)


def champion_draw(bundle: Dict[str, Any], base_seed: int) -> DrawDrift:
    """Windows of the synthetic world scored by `bundle`'s model: drift scale 0 means no drift."""
    def draw(scale: float, n: int, seed: int):
        drift = {k: v * scale for k, v in DEFAULT_DRIFT.items()} if scale else None
        world = synthetic_world(n, 0.015, seed=base_seed * 1000 + seed, drift=drift)
        X = enforce_schema(world)
        return X, score_frame(bundle["pipeline"], X, bundle["calibrator"], validated=True), world["Class"].to_numpy()
    return draw


# ═════════════════════════════ the story ══════════════════════════════════════
class _Recorder:
    """Thread-safe event log (the monitor's launcher runs on the monitor's background thread)."""

    def __init__(self, t0: float):
        self.t0, self.events, self.rows, self.lock = t0, [], 0, threading.Lock()

    def add(self, event: str, **detail) -> None:
        with self.lock:
            self.events.append({"t_s": round(time.time() - self.t0, 1), "rows": self.rows, "event": event, "detail": detail})
            logger.info("%s %s", event, detail or "")


class _Sink:
    """A producer that keeps nothing: alerts are counted from the batch results instead."""
    def send(self, topic, value, key=None): pass
    def flush(self, timeout_s=10.0): pass


def _messages(world: pd.DataFrame, offset: int, cards: np.ndarray) -> List[RawMessage]:
    out = []
    for k, (_, row) in enumerate(world.iterrows()):
        i = offset + k
        rec = build_message(row, cards[i % len(cards)], f"demo-{i}", 1_700_000_000.0 + i)
        out.append(RawMessage("transactions", 0, i, json.dumps(rec).encode(), str(rec["card_id"]).encode()))
    return out


def _latest_retrain_report(workdir: Path) -> Optional[Dict[str, Any]]:
    files = sorted((workdir / "reports" / "retrain").glob("retrain_*.json"))
    return json.loads(files[-1].read_text()) if files else None


def run_story(workdir: Path, quick: bool = False, seed: int = 1, drift_scale: float = 0.6, rate: float = 1000.0,
              time_budget_s: float = 300.0, stable_rows: int = 3000, post_rows: int = 3000) -> Dict[str, Any]:
    """Run the whole story in `workdir` and return the events, per-phase metrics and the registry state."""
    from src.streaming import consumer
    workdir, here = workdir.resolve(), os.getcwd()
    shutil.rmtree(workdir, ignore_errors=True)
    cfg = demo_config(workdir, quick)
    t0 = time.time()
    rec = _Recorder(t0)
    build_baseline(workdir, cfg, seed, 8000 if quick else 16000)
    bundle = load_bundle(cfg["artifacts"]["model_path"])
    rec.add("baseline_trained", version=bundle["metadata"]["model_version"], threshold=round(bundle["decision"]["threshold"], 4),
            reference_alert_rate=round(bundle["reference"]["alert_rate"], 5), reference_rows=bundle["reference"]["meta"]["n_rows"])

    procs: List[Any] = []

    def launcher(csv: str, **kw):
        rec.add("retraining_launched", recent_file=os.path.basename(csv))
        p = launch_retraining(csv, config_path=str(workdir / "config.yaml"), log_dir=kw["log_dir"],
                              extra_args=(*kw["extra_args"], "--n-boot", "30" if quick else "100"),
                              cwd=str(workdir), env={**os.environ, "PYTHONPATH": str(REPO)})
        procs.append(p)
        return p

    os.chdir(workdir)
    state = {"phase": "stable", "reload_row": None, "onset": None, "finished": set(), "version": bundle["metadata"]["model_version"]}
    watcher, monitor = consumer.build_monitoring(cfg, bundle, cfg["artifacts"]["model_path"], launcher=launcher)
    launch = monitor.on_trigger

    def announce(csv: str, report: Dict[str, Any]):
        """Log the detection at the moment the monitor decides (a decision before the drift begins is a FALSE ALARM)."""
        rec.add("drift_detected",
                rows_into_drift=(rec.rows - state["onset"]) if state["onset"] is not None else "none: FALSE ALARM, the world has not drifted",
                fired=[w.split(" (")[0] for w in report["reasons"]],
                features_drifted=sum(f["drifted"] for f in report["features"]), score_psi=round(report["score"]["psi"], 2),
                alert_rate=f"{report['alert_rate']['live']:.4f} (reference {report['alert_rate']['reference']:.4f})")
        return launch(csv, report)

    monitor.on_trigger = announce
    svc = FraudScoringService(bundle, None, _Sink(), TOPICS, watcher=watcher, monitor=monitor, use_stream_labels=True,
                              batch_size=100)
    cards = assign_card_ids(200_000, seed=seed)
    records: List[Dict[str, Any]] = []
    scale = {k: v * drift_scale for k, v in DEFAULT_DRIFT.items()}
    rec.add("stream_started", rows_per_second=rate)

    def push(world: pd.DataFrame, offset: int) -> None:
        for b in range(0, len(world), 100):
            out = svc.process_batch(_messages(world.iloc[b:b + 100], offset + b, cards))
            rec.rows += out.n_messages
            for r in out.results:
                records.append({"phase": state["phase"] + f" (model v{r['model_version']})", "label": r["ground_truth"],
                                "alert": r["is_fraud"], "score": r["fraud_probability"]})
            _observe(svc, monitor, procs, rec, state, workdir)
            if rate > 0:
                time.sleep(100 / rate)

    offset, chunk, drift_onset = 0, 1000, None
    try:
        for k in range(stable_rows // chunk):                                       # normal traffic
            push(synthetic_world(chunk, 0.015, seed=seed * 100 + k, time_start=20000 + k * chunk), offset)
            offset += chunk
        state["phase"], drift_onset = "drifted", rec.rows
        state["onset"] = rec.rows
        rec.add("drift_begins", scale=drift_scale, features=sorted(scale))
        k = 0
        while time.time() - t0 < time_budget_s:                                     # drifted traffic, until the story is over
            push(synthetic_world(chunk, 0.015, seed=seed * 100 + 50 + k, time_start=40000 + k * chunk, drift=scale), offset)
            offset, k = offset + chunk, k + 1
            if state["reload_row"] is not None and rec.rows - state["reload_row"] >= post_rows:
                break                                                               # the new model has served enough traffic
    finally:
        for p in procs:                                                             # never leave a retraining process behind
            try:
                p.wait(timeout=120)
            except Exception:                                                       # pragma: no cover
                p.kill()
        _observe(svc, monitor, procs, rec, state, workdir)
        monitor.wait(30)
        os.chdir(here)                                                              # the caller's directory, always

    from src.monitoring import registry
    result = {"events": rec.events, "phases": phase_metrics(records), "rows_streamed": rec.rows,
              "drift_onset_row": drift_onset, "registry": registry.describe(cfg["mlflow"]["tracking_uri"],
                                                                            cfg["retraining"]["registry_name"]),
              "service": {"model_version": svc.model_version, "reloads": svc.metrics["model_reloads"],
                          "monitor_errors": svc.metrics["monitor_errors"], "dead_letters": svc.metrics["dead_letters"]},
              "retrain_reports": [json.loads(p.read_text()) for p in sorted((workdir / "reports" / "retrain").glob("retrain_*.json"))],
              "workdir": str(workdir), "seconds": round(time.time() - t0, 1)}
    return result


def _observe(svc, monitor, procs, rec: _Recorder, state: Dict[str, Any], workdir: Path) -> None:
    """Turn what the retraining processes and the service did into timeline events (each once)."""
    for i, p in enumerate(procs):
        if p.poll() is not None and i not in state["finished"]:
            state["finished"].add(i)
            rep = _latest_retrain_report(workdir)
            ev = (rep or {}).get("evaluation", {})
            rec.add("retraining_finished", status=(rep or {}).get("status"), reasons=(rep or {}).get("reasons"),
                    champion_pr_auc=round(ev.get("champion_pr_auc", float("nan")), 3),
                    candidate_pr_auc=round(ev.get("candidate_pr_auc", float("nan")), 3),
                    p_candidate_better=round(ev.get("paired_p_b_better", float("nan")), 3),
                    original_test_champion=round(ev.get("champion_pr_auc_original_test", float("nan")), 3),
                    original_test_candidate=round(ev.get("candidate_pr_auc_original_test", float("nan")), 3))
    if svc.model_version != state["version"]:
        rec.add("model_hot_reloaded", old_version=state["version"], new_version=svc.model_version,
                threshold=round(svc.decision["threshold"], 4))
        state["version"], state["reload_row"] = svc.model_version, rec.rows


# ═════════════════════════════ analysis ═══════════════════════════════════════
def run_analysis(workdir: Path, bundle: Dict[str, Any], quick: bool, seed: int = 1) -> Dict[str, Any]:
    cfg = DriftConfig(bootstrap_resamples=50)
    draw = champion_draw(bundle, seed)
    ref = bundle["reference"]
    n_fa, n_pow = (100, 12) if quick else (500, 40)
    fa = {}
    for rows in (1000, 5000):
        logger.info("False-alarm study: %d windows of %d rows ...", n_fa, rows)
        fa[rows] = false_alarm_study(ref, lambda n, s: draw(0.0, n, s)[:2] + (None,), n_fa, rows, cfg, seed=5000 + rows)
    logger.info("Detection-power table ...")
    pt = power_table(ref, draw, scales=(0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0), window_sizes=(1000, 5000), n_windows=n_pow, cfg=cfg)
    return {"false_alarms": fa, "power": pt}


def format_analysis(a: Dict[str, Any]) -> str:
    lines = ["FALSE ALARMS on windows that did NOT drift (lower is better):"]
    for rows, r in a["false_alarms"].items():
        lines.append(f"  window {rows:>5} rows, {r['n_windows']} windows: this project's rule {r['new_flagged']:>3}/{r['n_windows']}"
                     f" = {100 * r['new_rate']:.1f}% (95% CI {100 * r['new_ci'][0]:.1f}-{100 * r['new_ci'][1]:.1f}%)"
                     f"   |  original rule {r['legacy_flagged']:>3}/{r['n_windows']} = {100 * r['legacy_rate']:.1f}%")
    lines += ["", "DETECTION POWER (share of drifted windows flagged) vs HARM (champion PR-AUC under that drift; scale 0 = no drift):",
              "  drift  window  detected   95% CI        features   original   champion  champion",
              "  scale  rows                             drifted    rule       PR-AUC    alert rate"]
    for r in a["power"]:
        lines.append(f"  {r['drift_scale']:>4}  {r['window_rows']:>6}  {100 * r['detection_rate']:6.1f}%  "
                     f"{100 * r['detection_ci'][0]:4.0f}-{100 * r['detection_ci'][1]:<4.0f}%   {r['mean_features_drifted']:>6.1f}   "
                     f"{100 * r['legacy_rate']:6.1f}%   {r['champion_pr_auc']:.3f}    {100 * r['champion_alert_rate']:.1f}%")
    return "\n".join(lines)


# ═════════════════════════════ real data ══════════════════════════════════════
def run_kaggle(chunk_rows: int = 5000, n_boot: int = 100) -> Dict[str, Any]:
    """
    Natural drift inside the REAL held-out data. The model bundle's own reference IS the test block, so comparing
    test chunks with it would be circular. Instead: a reference is built from the FIRST HALF of the test block
    (scored by the real champion) and the SECOND HALF is cut into disjoint chunks, each compared with it. No
    retraining: the test block is also the retraining guard, so using it as 'recent' data would be circular too.
    """
    from src.config import load_config
    from src.data.preprocessor import deduplicate, dev_test_split, load_raw
    from src.monitoring.reference import build_reference
    cfg = load_config()
    bundle = load_bundle(cfg["artifacts"]["model_path"])
    df, _ = deduplicate(load_raw(cfg["data"]["raw_path"]))
    _, test = dev_test_split(df, cfg["data"]["test_frac"])
    X, y = enforce_schema(test), test["Class"].to_numpy()
    s = score_frame(bundle["pipeline"], X, bundle["calibrator"], validated=True)
    half = len(test) // 2
    ref = build_reference(X.iloc[:half], s[:half], y[:half], bundle["decision"]["threshold"],
                          n_rows=cfg["monitoring"]["reference_rows"], n_boot=n_boot, source="first half of the test block")
    # The shipped min_window_rows equals the full window (5000). Each chunk here IS the window, so cap the minimum at the
    # chunk size; otherwise any --chunk-rows below it would be "too small to evaluate" and the demo would crash.
    dcfg = DriftConfig.from_config({**cfg["monitoring"], "min_window_rows": min(cfg["monitoring"]["min_window_rows"], chunk_rows)})
    rows = []
    for k in range(half, len(test) - chunk_rows + 1, chunk_rows):
        r = evaluate_window(ref, X.iloc[k:k + chunk_rows], s[k:k + chunk_rows], y[k:k + chunk_rows].astype(float), dcfg)
        rows.append({"chunk": len(rows), "rows": chunk_rows, "frauds": int(y[k:k + chunk_rows].sum()),
                     "drift_detected": r["drift_detected"], "features_drifted": sum(f["drifted"] for f in r["features"]),
                     "score_psi": round(r["score"]["psi"], 3), "alert_rate_ratio": round(r["alert_rate"]["ratio"], 2),
                     "performance_evaluated": r["performance"]["evaluated"],
                     "legacy_rule_flags": legacy_rule(ref["features"], X.iloc[k:k + chunk_rows]),
                     "reasons": [w.split(" (")[0] for w in r["reasons"]]})
    return {"chunk_rows": chunk_rows, "reference_rows": half, "reference_frauds": int(y[:half].sum()), "chunks": rows,
            "flagged": sum(r["drift_detected"] for r in rows), "legacy_flagged": sum(r["legacy_rule_flags"] for r in rows),
            "n_chunks": len(rows)}


# ═════════════════════════════ command line ═══════════════════════════════════
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Drift detection + retraining demo (own workspace, no Kafka/Docker).")
    ap.add_argument("--source", choices=("synthetic", "kaggle"), default="synthetic")
    ap.add_argument("--workdir", default="drift_demo_workspace")
    ap.add_argument("--quick", action="store_true", help="smaller worlds and fewer windows")
    ap.add_argument("--skip-story", action="store_true")
    ap.add_argument("--skip-analysis", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--drift-scale", type=float, default=0.6, help="1.0 = the full DEFAULT_DRIFT (try 1.0 to see the regression guard refuse)")
    ap.add_argument("--rate", type=float, default=1000.0, help="rows per second streamed (0 = as fast as possible)")
    ap.add_argument("--time-budget", type=float, default=300.0, help="seconds before the story gives up waiting")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S", force=True)
    for noisy in ("src", "mlflow", "alembic", "urllib3", "shap"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    logging.getLogger("drift_demo").setLevel(logging.INFO)

    if a.source == "kaggle":
        res = run_kaggle()
        print(f"\nREAL DATA: reference = first half of the test block ({res['reference_rows']} rows, {res['reference_frauds']} frauds).")
        print(f"{res['flagged']}/{res['n_chunks']} disjoint chunks of {res['chunk_rows']} rows from the second half were flagged by this "
              f"project's rule; {res['legacy_flagged']}/{res['n_chunks']} by the original rule.")
        for r in res["chunks"]:
            print(f"  chunk {r['chunk']:>2}: frauds {r['frauds']:>2} drifted features {r['features_drifted']:>2} score PSI {r['score_psi']:<6}"
                  f" alert-rate ratio {r['alert_rate_ratio']:<5} flagged={r['drift_detected']}  performance evaluated={r['performance_evaluated']}")
        print("\nA flag here is a natural change within the held-out period. With so few frauds per chunk the performance check "
              "usually cannot run, so a flag says the INPUTS moved, not that the model got worse.")
        return 0

    workdir = Path(a.workdir)
    out: Dict[str, Any] = {}
    if not a.skip_story:
        story = run_story(workdir, a.quick, a.seed, a.drift_scale, a.rate, a.time_budget)
        out["story"] = story
        print("\n" + "=" * 78 + "\nTIMELINE\n" + "=" * 78)
        print(format_timeline(story["events"]))
        print("\nWHAT THE SERVICE DID, by phase (rows scored with the model named in brackets):")
        for name, m in story["phases"].items():
            print(f"  {name:<28} rows {m['rows']:>6}  alert rate {100 * m['alert_rate']:5.1f}%  recall {m['recall']:.2f}  "
                  f"precision {m['precision']:.2f}  PR-AUC {m['pr_auc']:.3f}")
        print(f"\nregistry: {story['registry']}   service: {story['service']}   total {story['seconds']}s")
    if not a.skip_analysis:
        bundle = load_bundle(str(workdir / "models" / "model_bundle.joblib")) if a.skip_story else None
        if bundle is None:                                            # the story promoted a new model; analyse the ORIGINAL champion
            bundle = load_bundle(str(workdir / "models" / "versions" / "v1.joblib"))
        analysis = run_analysis(workdir, bundle, a.quick, a.seed)
        out["analysis"] = analysis
        print("\n" + "=" * 78 + "\nANALYSIS\n" + "=" * 78)
        print(format_analysis(analysis))
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "drift_demo_results.json").write_text(json.dumps(out, indent=2, default=float))
    if "story" in out:
        (workdir / "drift_demo_timeline.txt").write_text(format_timeline(out["story"]["events"]))
    print(f"\nSaved: {workdir / 'drift_demo_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
