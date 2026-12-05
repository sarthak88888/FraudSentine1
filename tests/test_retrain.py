"""
retrain.py: unit tests for each rule, then end-to-end runs on the SYNTHETIC world (known truth).

Scenarios (measured on this code with scripts run before the tests were written; the key k builds the raw world
with seed 10*k and the "recent" world with seed 10*k+1):
  promoted        key 1, drift 0.6x  -> champion 0.738 vs candidate 0.882 on the new world; old test 0.984 -> 0.980
  guard refusal   key 2, drift 1.0x  -> candidate far better now (0.871 vs 0.694) but loses 0.094 on the original
                                         test block (tolerance 0.05)
  not better      key 1, no drift    -> champion 0.939 vs candidate 0.915 (P(better) = 0.06)
"""
import filecmp
import json
import os
import shutil
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
import yaml

import src.monitoring.retrain as retrain
from src.config import load_config
from src.models.trainer import run_training_pipeline
from src.monitoring import registry
from src.monitoring.drift import DriftConfig, evaluate_window
from src.monitoring.model_store import ModelWatcher
from src.monitoring.reference import validate_reference
from src.monitoring.retrain import (
    LockHeld,
    RetrainLock,
    check_gate,
    freeze_eval,
    launch_retraining,
    load_recent,
    promotion_decision,
    run_retraining,
    split_recent,
)
from src.monitoring.simulate import DEFAULT_DRIFT, synthetic_world, to_recent_frame
from src.schema import FEATURE_COLUMNS, enforce_schema
from src.scoring import load_bundle, score_frame, write_bundle

ROOT = Path(__file__).resolve().parents[1]
RCFG = dict(min_labeled_rows=2000, min_labeled_positives=40, holdout_frac=0.35, min_eval_positives=15,
            recent_weight=3.0, eval_bootstrap=200, min_p_better=0.95, regression_tolerance=0.05)


# ═══════════════════════════ unit tests ═══════════════════════════════════════
def recent_frame(n=3000, frauds=60, seed=0, fraud_at=None):
    world = synthetic_world(n, frauds / n, seed=seed)
    if fraud_at is not None:                                     # force WHERE the frauds are (positions)
        world["Class"] = 0
        world.loc[fraud_at, "Class"] = 1
    return to_recent_frame(world, np.zeros(len(world)), "r")


# ── gate ─────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n, frauds, ok, fragment", [
    (3000, 60, True, "ok"),
    (2000, 40, True, "ok"),                                      # exactly at both minimums passes
    (1999, 60, False, "1999 labelled rows"),
    (3000, 39, False, "39 labelled frauds"),
    (500, 5, False, "500 labelled rows"),                        # rows are checked first
])
def test_gate(n, frauds, ok, fragment):
    got_ok, why = check_gate(recent_frame(n, frauds), RCFG)
    assert got_ok is ok and fragment in why


# ── split ────────────────────────────────────────────────────────────────────
def test_split_puts_the_newest_rows_in_the_evaluation_set_and_keeps_order():
    df = recent_frame(1000, 20)
    train, ev = split_recent(df, 0.35)
    assert len(ev) == 350 and len(train) == 650
    assert train["id"].tolist() == df["id"].tolist()[:650] and ev["id"].tolist() == df["id"].tolist()[650:]
    assert list(train.index) == list(range(650)) and list(ev.index) == list(range(350))


@pytest.mark.parametrize("frac", [0.0, 1.0, 0.0001, 0.9999])
def test_split_refuses_fractions_that_leave_a_side_empty(frac):
    with pytest.raises(ValueError, match="leaves no rows"):
        split_recent(recent_frame(100, 5), frac)


# ── frozen evaluation set ────────────────────────────────────────────────────
def test_freeze_eval_names_the_file_by_content_and_is_idempotent(tmp_path):
    ev = recent_frame(400, 10)
    path, sha = freeze_eval(ev, str(tmp_path))
    assert os.path.basename(path) == f"fixed_eval_{sha}.csv" and len(sha) == 12
    assert pd.read_csv(path).shape == ev.shape and pd.read_csv(path)["id"].tolist() == ev["id"].tolist()
    mtime = os.stat(path).st_mtime_ns
    path2, sha2 = freeze_eval(ev.copy(), str(tmp_path))
    assert (path2, sha2) == (path, sha) and os.stat(path).st_mtime_ns == mtime
    assert not [f for f in os.listdir(tmp_path / "eval") if f.endswith(".tmp")]


def test_a_different_evaluation_set_gets_a_different_hash(tmp_path):
    a, b = recent_frame(400, 10, seed=1), recent_frame(400, 10, seed=2)
    assert freeze_eval(a, str(tmp_path))[1] != freeze_eval(b, str(tmp_path))[1]
    b2 = b.copy()
    b2.loc[0, "label"] = 1 - b2.loc[0, "label"]                  # ONE flipped label changes the hash
    assert freeze_eval(b2, str(tmp_path))[1] != freeze_eval(b, str(tmp_path))[1]


# ── load_recent ──────────────────────────────────────────────────────────────
def test_load_recent_validates_cleans_and_keeps_arrival_order(tmp_path):
    df = recent_frame(200, 10)
    df.loc[3, "V1"] = np.nan
    df.loc[4, "V2"] = np.inf
    df.loc[5, "score"] = np.nan
    df.loc[6, "label"] = 2                                       # not a label
    df.loc[7, "label"] = np.nan                                  # an unknown label makes pandas read the whole column as float
    df = df[list(reversed(df.columns))].assign(extra="x")        # shuffled column order and a column nobody asked for
    dup = df.iloc[[10]].copy()
    dup["V1"] = 99.0                                             # a later duplicate of id r-10: the LAST one wins
    df = pd.concat([df, dup], ignore_index=True)
    path = tmp_path / "r.csv"
    df.to_csv(path, index=False)
    out = load_recent(str(path))
    assert len(out) == 200 - 5 and not {"r-3", "r-4", "r-5", "r-6", "r-7"} & set(out["id"])
    assert out["id"].is_unique and out.loc[out["id"] == "r-10", "V1"].iloc[0] == 99.0
    assert out["label"].dtype.kind == "i" and list(out.columns) == ["id"] + FEATURE_COLUMNS + ["score", "label"]
    ids = [int(i.split("-")[1]) for i in out["id"] if i != "r-10"]
    assert ids == sorted(ids)


def test_load_recent_rejects_a_file_with_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    recent_frame(50, 5).drop(columns=["label", "V3"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"missing columns: \['V3', 'label'\]"):
        load_recent(str(path))


# ── promotion decision ───────────────────────────────────────────────────────
def cmp_(p=0.99, d=0.1):
    return {"p_b_better": p, "diff": d}


@pytest.mark.parametrize("p, d, champ_t, cand_t, promote, reasons", [
    (0.99, 0.10, 0.90, 0.90, True, []),
    (0.95, 0.10, 0.90, 0.90, True, []),                                            # exactly min_p_better passes
    (0.949, 0.10, 0.90, 0.90, False, ["P(candidate better) too low"]),
    (1.00, 0.00, 0.90, 0.90, False, ["candidate not above champion on fixed eval set"]),
    (1.00, -0.02, 0.90, 0.90, False, ["candidate not above champion on fixed eval set"]),
    (0.99, 0.10, 0.90, 0.86, True, []),                                            # a 0.04 loss is tolerated
    (0.99, 0.10, 0.90, 0.84, False, ["regression on original test block"]),
    (0.50, -0.10, 0.90, 0.50, False, ["P(candidate better) too low", "candidate not above champion on fixed eval set",
                                      "regression on original test block"]),
])
def test_promotion_decision(p, d, champ_t, cand_t, promote, reasons):
    assert promotion_decision(cmp_(p, d), champ_t, cand_t, RCFG) == (promote, reasons)


def test_regression_boundary_is_exact_and_strict():
    cfg = {**RCFG, "regression_tolerance": 0.25}                                   # 0.25 is exact in binary
    assert promotion_decision(cmp_(), 0.75, 0.5, cfg) == (True, [])                # exactly at the tolerance
    assert promotion_decision(cmp_(), 0.75, 0.4999, cfg)[0] is False


def test_promotion_decision_reads_every_threshold_from_the_config():
    strict = {**RCFG, "min_p_better": 0.999}
    assert promotion_decision(cmp_(0.99), 0.9, 0.9, strict)[0] is False
    assert promotion_decision(cmp_(0.99), 0.9, 0.7, {**RCFG, "regression_tolerance": 0.5})[0] is True


# ── lock ─────────────────────────────────────────────────────────────────────
class Clock:
    def __init__(self, t=1_000_000.0): self.t = t
    def __call__(self): return self.t


def test_lock_acquire_release_and_exclusion(tmp_path):
    path = str(tmp_path / "retrain.lock")
    a, b = RetrainLock(path), RetrainLock(path)
    assert a.acquire() and os.path.exists(path)
    assert not b.acquire()                                       # held by a live process (us)
    a.release()
    assert not os.path.exists(path) and b.acquire()
    b.release()


def test_a_failed_acquire_in_the_same_process_never_removes_the_holders_lock(tmp_path):
    path = str(tmp_path / "retrain.lock")
    holder, loser = RetrainLock(path), RetrainLock(path)
    assert holder.acquire() and not loser.acquire()
    loser.release()                                              # the pid in the file is OURS too: ownership must be per instance
    assert os.path.exists(path)
    holder.release()
    assert not os.path.exists(path)


def test_lock_context_manager_raises_when_held_and_releases_on_exception(tmp_path):
    path = str(tmp_path / "l.lock")
    with RetrainLock(path):
        with pytest.raises(LockHeld):
            with RetrainLock(path):
                pass
        assert os.path.exists(path)                              # the failed attempt did not remove OUR lock
    assert not os.path.exists(path)
    with pytest.raises(RuntimeError):
        with RetrainLock(path):
            raise RuntimeError("boom")
    assert not os.path.exists(path)


def test_lock_of_a_dead_process_is_taken_over(tmp_path):
    path = tmp_path / "l.lock"
    path.write_text(json.dumps({"pid": 999999, "started": 1_000_000.0}))
    lock = RetrainLock(str(path), pid_exists=lambda pid: False, clock=Clock())
    assert lock.acquire() and json.loads(path.read_text())["pid"] == os.getpid()


def test_lock_of_a_live_process_is_respected_unless_it_is_very_old(tmp_path):
    path, clock = tmp_path / "l.lock", Clock()
    path.write_text(json.dumps({"pid": 4242, "started": clock.t - 100}))
    os.utime(path, (clock.t, clock.t))
    assert not RetrainLock(str(path), pid_exists=lambda p: True, clock=clock, max_age_s=3600).acquire()
    clock.t += 7200                                              # now older than max_age_s
    assert RetrainLock(str(path), pid_exists=lambda p: True, clock=clock, max_age_s=3600).acquire()


def test_a_damaged_lock_file_is_respected_while_young_and_replaced_when_old(tmp_path):
    path, clock = tmp_path / "l.lock", Clock()
    path.write_text("{not json")
    os.utime(path, (clock.t - 10, clock.t - 10))
    assert not RetrainLock(str(path), clock=clock, max_age_s=3600).acquire()       # maybe being written right now
    os.utime(path, (clock.t - 7200, clock.t - 7200))
    assert RetrainLock(str(path), clock=clock, max_age_s=3600).acquire()


def test_is_held_inspects_the_lock_without_taking_it(tmp_path):
    path, clock = tmp_path / "l.lock", Clock()
    assert not RetrainLock(str(path)).is_held()                                       # no file: nobody holds it
    path.write_text(json.dumps({"pid": 4242, "started": clock.t - 10}))
    os.utime(path, (clock.t, clock.t))
    assert RetrainLock(str(path), pid_exists=lambda p: True, clock=clock).is_held()   # a live owner
    assert not RetrainLock(str(path), pid_exists=lambda p: False, clock=clock).is_held()   # a dead owner: stale
    assert not RetrainLock(str(path), pid_exists=lambda p: True, clock=Clock(clock.t + 7 * 3600)).is_held()   # very old
    assert path.exists()                                                              # looking never changes anything


def test_is_held_is_true_for_a_lock_this_process_holds_and_false_after_release(tmp_path):
    path = str(tmp_path / "l.lock")
    lock = RetrainLock(path)
    assert lock.acquire() and RetrainLock(path).is_held()
    lock.release()
    assert not RetrainLock(path).is_held()


def test_release_never_removes_someone_elses_lock(tmp_path):
    path = tmp_path / "l.lock"
    lock = RetrainLock(str(path))
    assert lock.acquire()
    path.write_text(json.dumps({"pid": os.getpid() + 1, "started": 1.0}))          # taken over by another process
    lock.release()
    assert path.exists()
    RetrainLock(str(path)).release()                                               # never acquired: a no-op
    assert path.exists()


# ── launching from the monitor ───────────────────────────────────────────────
class FakePopen:
    calls = []

    def __init__(self, cmd, **kw):
        FakePopen.calls.append((cmd, kw))


def test_launch_starts_a_detached_module_run_and_logs_to_a_file(tmp_path):
    FakePopen.calls = []
    launch_retraining("data/live/recent.csv", config_path="cfg.yaml", extra_args=("--n-boot", "50"),
                      log_dir=str(tmp_path / "logs"), popen=FakePopen, python="PY", windows=False)
    (cmd, kw), = FakePopen.calls
    assert cmd == ["PY", "-m", "src.monitoring.retrain", "--recent", "data/live/recent.csv", "--n-boot", "50",
                   "--config", "cfg.yaml"]
    assert kw["start_new_session"] is True and "creationflags" not in kw and kw["stdin"] is not None
    logs = [f for f in os.listdir(tmp_path / "logs") if f.startswith("retrain_") and f.endswith(".log")]
    assert len(logs) == 1 and os.path.basename(kw["stdout"].name) == logs[0]            # the child's output goes INTO that file
    assert kw["stderr"] == subprocess.STDOUT
    assert kw["stdout"].closed                                                           # the parent keeps no handle per launch


def test_launch_passes_cwd_and_env_only_when_given(tmp_path):
    FakePopen.calls = []
    launch_retraining("r.csv", log_dir=str(tmp_path), popen=FakePopen, python="PY", windows=False)
    launch_retraining("r.csv", log_dir=str(tmp_path), popen=FakePopen, python="PY", windows=False,
                      cwd="/work", env={"PYTHONPATH": "/repo"})
    (_, plain), (_, custom) = FakePopen.calls
    assert "cwd" not in plain and "env" not in plain                       # inherit by default
    assert custom["cwd"] == "/work" and custom["env"] == {"PYTHONPATH": "/repo"}


def test_launch_on_windows_uses_detached_process_flags(tmp_path):
    FakePopen.calls = []
    launch_retraining("r.csv", log_dir=str(tmp_path), popen=FakePopen, python="PY", windows=True)
    (cmd, kw), = FakePopen.calls
    assert kw["creationflags"] == 0x00000200 | 0x00000008 and "start_new_session" not in kw and "--config" not in cmd


# ── command line ─────────────────────────────────────────────────────────────
@pytest.mark.parametrize("status, code", [("promoted", 0), ("rejected", 0), ("skipped_gate", 0), ("skipped_eval", 0),
                                          ("skipped_locked", 0), ("failed", 2), ("publish_failed", 2)])
def test_cli_exit_codes_and_summary_line(monkeypatch, capsys, status, code):
    seen = {}
    monkeypatch.setattr(retrain, "load_config", lambda p: {"cfg": p})
    monkeypatch.setattr(retrain, "run_retraining", lambda cfg, recent, **kw: seen.update(cfg=cfg, recent=recent, **kw) or
                        {"status": status, "reasons": ["x"], "champion_version": 1, "candidate_version": 2, "report_file": "f.json"})
    assert retrain.main(["--recent", "r.csv", "--config", "c.yaml", "--raw-path", "raw.csv", "--model-path", "m.joblib",
                         "--n-boot", "7"]) == code
    assert seen == {"cfg": {"cfg": "c.yaml"}, "recent": "r.csv", "raw_path": "raw.csv", "model_path": "m.joblib", "n_boot": 7}
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == status


# ═══════════════════════ end to end on the synthetic world ═════════════════════
class WS:
    """One isolated workspace: raw data, config, a served champion (v1) and its own MLflow registry."""

    def __init__(self, root: Path, baseline: Path, world_seed: int, register: bool = True):
        self.root, self.world_seed = root, world_seed
        shutil.copytree(baseline / "models", root / "models")
        shutil.copy2(baseline / "raw.csv", root / "raw.csv")
        self.cfg = yaml.safe_load((baseline / "config.yaml").read_text())
        self.cfg["data"]["raw_path"] = str(root / "raw.csv")
        self.cfg["artifacts"] = {"model_path": str(root / "models" / "model_bundle.joblib"), "reports_dir": str(root / "reports")}
        self.cfg["mlflow"]["tracking_uri"] = f"sqlite:///{root / 'mlflow.db'}"
        self.cfg["monitoring"]["live_dir"] = str(root / "live")
        (root / "config.yaml").write_text(yaml.safe_dump(self.cfg))
        self.model_path, self.live = self.cfg["artifacts"]["model_path"], str(root / "live")
        self.uri, self.name = self.cfg["mlflow"]["tracking_uri"], self.cfg["retraining"]["registry_name"]
        os.chdir(root)
        if register:                                                       # recreate "v1 is the champion" in this registry
            mlflow.set_tracking_uri(self.uri)
            mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])
            with mlflow.start_run() as run:
                mlflow.sklearn.log_model(self.champion["pipeline"], "model")
            assert registry.register_version(self.uri, self.name, run.info.run_id, alias=registry.CHAMPION) == 1

    @property
    def champion(self):
        return load_bundle(self.model_path)

    def recent_csv(self, scale=None, n=6000, seed_offset=1, frauds=None, name="recent.csv"):
        drift = None if scale is None else {k: v * scale for k, v in DEFAULT_DRIFT.items()}
        world = synthetic_world(n, 0.015, seed=self.world_seed * 10 + seed_offset, time_start=20000, drift=drift)
        champ = self.champion
        df = to_recent_frame(world, score_frame(champ["pipeline"], enforce_schema(world), champ["calibrator"]), "live")
        path = str(self.root / name)
        df.to_csv(path, index=False)
        return path

    def run(self, recent, **kw):
        return run_retraining(load_config(str(self.root / "config.yaml")), recent, n_boot=30, **kw)


def build_baseline(root: Path, world_seed: int) -> Path:
    root.mkdir(parents=True)
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text())
    cfg["model"]["params"].update(n_estimators=100, max_depth=4)
    cfg["training"].update(candidates=["xgb_none"], bootstrap_resamples=30)
    cfg["retraining"]["eval_bootstrap"] = 200
    cfg["data"]["raw_path"] = str(root / "raw.csv")
    cfg["artifacts"] = {"model_path": str(root / "models" / "model_bundle.joblib"), "reports_dir": str(root / "reports")}
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{root / 'mlflow.db'}"
    cfg["monitoring"]["live_dir"] = str(root / "live")
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    synthetic_world(16000, 0.015, seed=world_seed * 10).to_csv(root / "raw.csv", index=False)
    here = os.getcwd()
    os.chdir(root)
    try:
        run_training_pipeline(config_path=str(root / "config.yaml"))
    finally:
        os.chdir(here)
    return root


@pytest.fixture(scope="module")
def baselines(tmp_path_factory):
    here = os.getcwd()
    cache = os.environ.get("FS_TEST_CACHE")                      # only used by the mutation-testing runs, to skip retraining the baselines
    if cache:
        made = {}
        for s in (1, 2):
            root = Path(cache) / f"base{s}"
            if not (root / "models" / "model_bundle.joblib").exists():
                shutil.rmtree(root, ignore_errors=True)
                build_baseline(root, s)
            made[s] = root
    else:
        made = {s: build_baseline(tmp_path_factory.mktemp(f"base{s}") / "b", s) for s in (1, 2)}
    yield made
    os.chdir(here)


@pytest.fixture()
def ws(baselines, tmp_path):
    here = os.getcwd()
    yield lambda seed=1, register=True: WS(tmp_path / f"ws{seed}", baselines[seed], seed, register)
    os.chdir(here)


class Outcome:
    """A retraining that really ran once; many cheap tests read from it."""
    pass


def run_scenario(baselines, tmp_path_factory, seed, scale):
    here = os.getcwd()
    try:
        w = WS(tmp_path_factory.mktemp("sc") / "w", baselines[seed], seed)
        o = Outcome()
        o.ws, o.before = w, Path(w.model_path).read_bytes()
        o.champion = w.champion
        o.recent = w.recent_csv(scale)
        o.watcher = ModelWatcher(w.model_path, 0)
        o.report = w.run(o.recent)
        o.new_bundle = o.watcher.poll(force=True)
        o.served = w.champion
        return o
    finally:
        os.chdir(here)


@pytest.fixture(scope="module")
def promoted(baselines, tmp_path_factory):
    return run_scenario(baselines, tmp_path_factory, 1, 0.6)


@pytest.fixture(scope="module")
def not_better(baselines, tmp_path_factory):
    return run_scenario(baselines, tmp_path_factory, 1, None)


@pytest.fixture(scope="module")
def guard(baselines, tmp_path_factory):
    return run_scenario(baselines, tmp_path_factory, 2, 1.0)


# ── promoted ─────────────────────────────────────────────────────────────────
def test_a_clearly_better_candidate_is_promoted(promoted):
    r = promoted.report
    assert r["status"] == "promoted" and r["reasons"] == []
    ev = r["evaluation"]
    assert ev["candidate_pr_auc"] > ev["champion_pr_auc"] + 0.1 and ev["paired_p_b_better"] >= 0.95
    assert ev["candidate_pr_auc_original_test"] >= ev["champion_pr_auc_original_test"] - 0.05
    assert ev["champion_alert_rate_eval"] > 5 * ev["candidate_alert_rate_eval"]       # the old model alerts on a quarter of traffic


def test_the_served_file_is_now_the_new_version_and_knows_its_parent(promoted):
    meta = promoted.served["metadata"]
    assert meta["model_version"] == 2 and meta["retrained_from"] == 1 and meta["eval_sha"] == promoted.report["eval_sha"]
    assert promoted.served["pipeline"] is not None and Path(promoted.ws.model_path).read_bytes() != promoted.before


def test_registry_champion_moved_and_the_candidate_alias_was_released(promoted):
    w = promoted.ws
    assert registry.describe(w.uri, w.name) == {"champion": 2, "candidate": None, "latest": 2}
    assert promoted.report["registry"] == {"champion": 2, "candidate": None, "latest": 2}


def test_every_version_is_archived_and_the_served_file_is_the_archived_copy(promoted):
    versions = Path(promoted.ws.model_path).parent / "versions"
    assert sorted(os.listdir(versions)) == ["v1.joblib", "v2.joblib"]
    assert filecmp.cmp(versions / "v2.joblib", promoted.ws.model_path, shallow=False)
    assert promoted.report["archived_bundle"] == str(versions / "v2.joblib")


def test_the_publish_was_atomic_a_watcher_sees_exactly_one_new_verified_model(promoted):
    assert promoted.new_bundle is not None and promoted.new_bundle["metadata"]["model_version"] == 2
    assert promoted.watcher.poll(force=True) is None and promoted.watcher.rejected_count == 0
    assert not list(Path(promoted.ws.model_path).parent.glob("*.tmp"))


def test_the_new_reference_is_the_frozen_evaluation_set_scored_by_the_new_model(promoted):
    ref, r = promoted.served["reference"], promoted.report
    validate_reference(ref)
    assert ref["meta"]["n_rows"] == r["n_eval"] == 2100 and r["eval_sha"] in ref["meta"]["source"]
    assert ref["threshold"] == promoted.served["decision"]["threshold"]
    ev = pd.read_csv(r["eval_file"])
    assert ref["alert_rate"] == pytest.approx(float((np.asarray(ref["scores"]) >= ref["threshold"]).mean()), abs=1e-12)
    new_scores = score_frame(promoted.served["pipeline"], enforce_schema(ev[FEATURE_COLUMNS]), promoted.served["calibrator"])
    assert np.allclose(np.sort(ref["scores"]), np.sort(new_scores)) and ref["labels"].sum() == ev["label"].sum()


def test_the_frozen_evaluation_file_matches_its_hash_and_holds_the_newest_rows(promoted):
    r = promoted.report
    recent = load_recent(promoted.recent)
    ev = pd.read_csv(r["eval_file"])
    assert os.path.basename(r["eval_file"]) == f"fixed_eval_{r['eval_sha']}.csv"
    assert ev["id"].tolist() == recent["id"].tolist()[-len(ev):] and len(ev) == round(len(recent) * 0.35)
    assert r["n_recent"] == 6000 and r["n_recent_train"] == 3900 and r["n_eval"] == 2100


def test_after_promotion_the_same_new_world_no_longer_triggers_retraining(promoted):
    """The endless-loop property: with the NEW reference the drifted traffic looks normal; with the OLD one it alarms."""
    fresh = synthetic_world(4000, 0.015, seed=999, time_start=40000, drift={k: v * 0.6 for k, v in DEFAULT_DRIFT.items()})
    X, y = enforce_schema(fresh), fresh["Class"].to_numpy().astype(float)
    cfg = DriftConfig(bootstrap_resamples=100)
    new = promoted.served
    r_new = evaluate_window(new["reference"], X, score_frame(new["pipeline"], X, new["calibrator"]), y, cfg)
    old = promoted.champion
    r_old = evaluate_window(old["reference"], X, score_frame(old["pipeline"], X, old["calibrator"]), y, cfg)
    assert r_old["trigger_retrain"] and r_old["drift_detected"]
    assert not r_new["drift_detected"], r_new["reasons"]
    assert not r_new["performance_degraded"], r_new["performance"]


def test_the_report_is_saved_and_the_lock_is_released(promoted):
    r, w = promoted.report, promoted.ws
    assert json.load(open(r["report_file"]))["status"] == "promoted" and r["seconds"] > 0
    assert not os.path.exists(os.path.join(w.live, "retrain.lock"))
    assert promoted.new_bundle["explainer"] is not None                   # xgb: the explainer travels with the model


# ── not better ───────────────────────────────────────────────────────────────
def test_a_candidate_that_is_not_better_is_refused_and_nothing_changes(not_better):
    r, w = not_better.report, not_better.ws
    assert r["status"] == "rejected" and "P(candidate better) too low" in r["reasons"]
    assert Path(w.model_path).read_bytes() == not_better.before and not_better.new_bundle is None
    assert registry.describe(w.uri, w.name) == {"champion": 1, "candidate": 2, "latest": 2}      # parked for review


def test_a_rejected_candidate_is_still_archived_but_not_served(not_better):
    versions = Path(not_better.ws.model_path).parent / "versions"
    assert sorted(os.listdir(versions)) == ["v1.joblib", "v2.joblib"]
    assert not filecmp.cmp(versions / "v2.joblib", not_better.ws.model_path, shallow=False)
    assert load_bundle(str(versions / "v2.joblib"))["metadata"]["model_version"] == 2


# ── guard ────────────────────────────────────────────────────────────────────
def test_the_regression_guard_refuses_a_candidate_that_forgot_the_old_world(guard):
    r, ev = guard.report, guard.report["evaluation"]
    assert r["status"] == "rejected" and r["reasons"] == ["regression on original test block"]
    assert ev["candidate_pr_auc"] > ev["champion_pr_auc"] + 0.1 and ev["paired_p_b_better"] >= 0.95     # better NOW ...
    assert ev["candidate_pr_auc_original_test"] < ev["champion_pr_auc_original_test"] - 0.05           # ... worse BEFORE
    assert Path(guard.ws.model_path).read_bytes() == guard.before
    assert registry.describe(guard.ws.uri, guard.ws.name) == {"champion": 1, "candidate": 2, "latest": 2}


# ── skipped outcomes (no training happens) ───────────────────────────────────
def snapshot(w):
    return Path(w.model_path).read_bytes(), sorted(os.listdir(Path(w.model_path).parent / "versions"))


def test_too_few_rows_skips_and_touches_nothing(ws):
    w = ws(register=False)
    before = snapshot(w)
    csv = str(w.root / "tiny.csv")
    recent_frame(500, 20).to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "skipped_gate" and "500 labelled rows" in r["reasons"][0] and r["n_recent"] == 500
    assert snapshot(w) == before and not os.path.exists(os.path.join(w.live, "retrain.lock"))
    assert not os.path.exists(os.path.join(w.live, "eval")) and not os.path.exists(w.root / "mlflow.db")


def test_too_few_frauds_skips(ws):
    w = ws(register=False)
    csv = str(w.root / "few.csv")
    recent_frame(3000, 10).to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "skipped_gate" and "10 labelled frauds" in r["reasons"][0]


def test_frauds_only_in_the_old_part_leave_the_evaluation_set_unusable(ws):
    w = ws(register=False)
    csv = str(w.root / "old_frauds.csv")
    recent_frame(3000, 60, fraud_at=list(range(0, 1500, 25))).to_csv(csv, index=False)      # 60 frauds, all in the first half
    r = w.run(csv)
    assert r["status"] == "skipped_eval" and "0 frauds in the evaluation set" in r["reasons"][0] and r["n_eval_frauds"] == 0
    assert not os.path.exists(os.path.join(w.live, "eval"))


def test_a_running_retraining_makes_a_second_one_skip_and_keeps_the_lock(ws):
    w = ws(register=False)
    csv = str(w.root / "r.csv")
    recent_frame(3000, 60).to_csv(csv, index=False)
    with RetrainLock(os.path.join(w.live, "retrain.lock")):
        r = w.run(csv)
        assert r["status"] == "skipped_locked" and "report_file" not in r
        assert os.path.exists(os.path.join(w.live, "retrain.lock"))                     # it did not steal or delete it
    assert not os.path.exists(os.path.join(w.live, "retrain.lock"))


# ── failures ─────────────────────────────────────────────────────────────────
def test_a_missing_champion_fails_cleanly_with_a_report_and_no_stale_lock(ws):
    w = ws(register=False)
    os.remove(w.model_path)
    csv = str(w.root / "r.csv")
    recent_frame(3000, 60).to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "failed" and "FileNotFoundError" in r["reasons"][0]
    assert os.path.exists(r["report_file"]) and not os.path.exists(os.path.join(w.live, "retrain.lock"))


def test_a_recent_file_with_the_wrong_columns_fails_cleanly(ws):
    w = ws(register=False)
    csv = str(w.root / "bad.csv")
    pd.DataFrame({"id": ["a"], "label": [1]}).to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "failed" and "missing columns" in r["reasons"][0]
    assert not os.path.exists(os.path.join(w.live, "retrain.lock"))


@pytest.mark.parametrize("recipe, fragment", [("xgb_smote", "recipe uses SMOTE"), ("something_else", "known model recipe"), (None, "known model recipe")])
def test_a_champion_whose_recipe_cannot_be_retrained_fails_instead_of_guessing(ws, recipe, fragment):
    w = ws(register=False)
    b = w.champion
    b["metadata"]["selected_model"] = recipe
    write_bundle(b, w.model_path)
    csv = str(w.root / "r.csv")
    recent_frame(3000, 60).to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "failed" and fragment in r["reasons"][0]


def test_a_failed_publish_leaves_the_champion_and_the_registry_alone(ws, monkeypatch):
    w = ws()
    before = snapshot(w)
    monkeypatch.setattr(retrain, "publish_bundle", lambda *a, **k: (_ for _ in ()).throw(PermissionError("locked")))
    r = w.run(w.recent_csv(0.6))
    assert r["status"] == "publish_failed" and "PermissionError" in r["reasons"][0] and r["evaluation"]["paired_p_b_better"] >= 0.95
    assert snapshot(w)[0] == before[0]                                                  # the served file is untouched
    assert registry.describe(w.uri, w.name) == {"champion": 1, "candidate": 2, "latest": 2}   # NOT promoted in the registry
    assert os.path.exists(r["archived_bundle"]) and not os.path.exists(os.path.join(w.live, "retrain.lock"))


# ── what the candidate was trained on ────────────────────────────────────────
def test_training_uses_dev_rows_and_older_recent_rows_with_weights_and_never_the_evaluation_rows(ws, monkeypatch):
    w = ws()
    csv = w.recent_csv(0.6)
    recent = load_recent(csv)
    seen = {}
    real_cv, real_fit = retrain.cross_validate, retrain.fit_candidate
    monkeypatch.setattr(retrain, "cross_validate", lambda names, X, y, *a, **k: (seen.update(cv=(names, len(X), k["sample_weight"])), real_cv(names, X, y, *a, **k))[1])
    monkeypatch.setattr(retrain, "fit_candidate", lambda name, X, y, cfg, sample_weight=None: (seen.update(fit=(name, X.copy(), y.copy(), sample_weight)), real_fit(name, X, y, cfg, sample_weight))[1])
    r = w.run(csv)
    names, n_cv, w_cv = seen["cv"]
    name, X, y, w_fit = seen["fit"]
    n_dev = len(X) - 3900
    assert names == [name] == ["xgb_none"] == [w.champion["metadata"]["selected_model"]] and n_cv == len(X) == n_dev + 3900
    assert np.array_equal(w_cv, w_fit) and (w_fit[:n_dev] == 1.0).all() and (w_fit[n_dev:] == 3.0).all()
    assert np.array_equal(X[FEATURE_COLUMNS].to_numpy()[n_dev:], recent[FEATURE_COLUMNS].to_numpy()[:3900])   # the OLDER 65%, in order
    ev_rows = {tuple(np.round(row, 9)) for row in recent[FEATURE_COLUMNS].to_numpy()[3900:]}
    assert not ev_rows & {tuple(np.round(row, 9)) for row in X[FEATURE_COLUMNS].to_numpy()}   # evaluation rows never trained on
    assert r["status"] in ("promoted", "rejected") and len(y) == len(X)


# ── the report can be re-derived independently from the saved files ──────────
def test_every_number_in_the_evaluation_report_is_reproduced_from_the_saved_files(promoted):
    from sklearn.metrics import average_precision_score as ap
    from src.cost import confusion_and_cost
    from src.data.preprocessor import deduplicate, dev_test_split, load_raw
    r, ev = promoted.report, promoted.report["evaluation"]
    champ, new = promoted.champion, promoted.served
    frame = pd.read_csv(r["eval_file"])
    X, y = enforce_schema(frame[FEATURE_COLUMNS]), frame["label"].to_numpy()
    pc = score_frame(champ["pipeline"], X, champ["calibrator"])
    pn = score_frame(new["pipeline"], X, new["calibrator"])
    assert ev["champion_pr_auc"] == pytest.approx(ap(y, pc)) and ev["candidate_pr_auc"] == pytest.approx(ap(y, pn))
    assert ev["paired_diff"] == pytest.approx(ap(y, pn) - ap(y, pc))
    assert ev["champion_threshold"] == champ["decision"]["threshold"] and ev["candidate_threshold"] == new["decision"]["threshold"]
    assert ev["champion_alert_rate_eval"] == pytest.approx((pc >= champ["decision"]["threshold"]).mean())
    assert ev["candidate_alert_rate_eval"] == pytest.approx((pn >= new["decision"]["threshold"]).mean())
    review = promoted.ws.cfg["decision"]["review_cost"]
    amount = X["Amount"].to_numpy()
    assert ev["champion_savings_eval"] == pytest.approx(confusion_and_cost(y, pc, amount, champ["decision"]["threshold"], review, 0.0)["savings"])
    assert ev["candidate_savings_eval"] == pytest.approx(confusion_and_cost(y, pn, amount, new["decision"]["threshold"], review, 0.0)["savings"])
    lo, hi = ev["champion_pr_auc_ci"]; assert lo <= ev["champion_pr_auc"] <= hi
    lo, hi = ev["candidate_pr_auc_ci"]; assert lo <= ev["candidate_pr_auc"] <= hi
    df, _ = deduplicate(load_raw(promoted.ws.cfg["data"]["raw_path"]))
    _, test = dev_test_split(df, promoted.ws.cfg["data"]["test_frac"])
    Xt, yt = enforce_schema(test), test["Class"].to_numpy()
    assert ev["champion_pr_auc_original_test"] == pytest.approx(ap(yt, score_frame(champ["pipeline"], Xt, champ["calibrator"])))
    assert ev["candidate_pr_auc_original_test"] == pytest.approx(ap(yt, score_frame(new["pipeline"], Xt, new["calibrator"])))
    assert ev["calibration"] == new["metadata"]["calibration"]


def test_the_new_bundle_can_itself_be_retrained_later(promoted):
    meta, dec = promoted.served["metadata"], promoted.served["decision"]
    assert meta["selected_model"] == "xgb_none" and meta["trained_on_recent_rows"] == 3900 and meta["recent_weight"] == 3.0
    assert set(dec) >= {"threshold", "high_probability", "review_cost", "missed_fraud_fixed_cost"}
    assert dec["high_probability"] == promoted.ws.cfg["decision"]["high_probability"]
    assert dec["threshold"] != promoted.champion["decision"]["threshold"]                 # re-derived, not copied


def test_the_candidate_is_registered_with_its_outcome_and_evaluation_hash(promoted, not_better):
    from mlflow.tracking import MlflowClient
    for o, outcome in ((promoted, "promoted"), (not_better, "rejected")):
        client = MlflowClient(tracking_uri=o.ws.uri, registry_uri=o.ws.uri)
        mv = client.get_model_version(o.ws.name, "2")
        assert mv.tags == {"outcome": outcome, "eval_sha": o.report["eval_sha"]}
        run = client.get_run(mv.run_id)
        assert run.data.params["outcome"] == outcome and run.data.params["champion_version"] == "1"
        assert run.data.metrics["candidate_pr_auc"] == pytest.approx(o.report["evaluation"]["candidate_pr_auc"])


def test_exactly_the_minimum_number_of_frauds_in_the_evaluation_set_is_enough(ws):
    w = ws()
    csv = w.recent_csv(0.6, n=3000)                                      # 3000 rows -> the newest 1050 are the evaluation set
    df = pd.read_csv(csv)
    df.loc[1950:, "label"] = 0
    df.loc[1950 + np.arange(15) * 70, "label"] = 1                       # exactly min_eval_positives = 15 frauds there
    assert df["label"].sum() >= 40                                       # the overall gate is not what we are testing
    df.to_csv(csv, index=False)
    r = w.run(csv)
    assert r["n_eval_frauds"] == 15 and r["status"] in ("promoted", "rejected"), r["reasons"]


def test_one_fraud_fewer_in_the_evaluation_set_is_not_enough(ws):
    w = ws(register=False)
    csv = w.recent_csv(0.6, n=3000)
    df = pd.read_csv(csv)
    df.loc[1950:, "label"] = 0
    df.loc[1950 + np.arange(14) * 70, "label"] = 1
    df.to_csv(csv, index=False)
    r = w.run(csv)
    assert r["status"] == "skipped_eval" and r["n_eval_frauds"] == 14


def test_the_threshold_is_chosen_on_calibrated_out_of_fold_predictions(ws, monkeypatch):
    from src.calibration import select_calibration_method
    from src.cost import choose_threshold
    w = ws()
    seen = {}
    real_cv, real_ct = retrain.cross_validate, retrain.choose_threshold

    def cv(names, X, y, *a, **k):
        out = real_cv(names, X, y, *a, **k)
        seen.update(oof=out[1][names[0]].copy(), fold=out[2].copy(), y=y.to_numpy().copy(), amount=X["Amount"].to_numpy().copy())
        return out

    def ct(y, p, amount, *a, **k):
        seen.update(ct_y=np.asarray(y).copy(), ct_p=np.asarray(p).copy(), ct_amount=np.asarray(amount).copy())
        return real_ct(y, p, amount, *a, **k)

    monkeypatch.setattr(retrain, "cross_validate", cv)
    monkeypatch.setattr(retrain, "choose_threshold", ct)
    r = w.run(w.recent_csv(0.6))
    scored = seen["fold"] >= 0
    method, _, outs = select_calibration_method(seen["oof"][scored], seen["y"][scored], seen["fold"][scored],
                                                w.cfg["training"]["calibration_methods"])
    assert r["evaluation"]["calibration"] == method != "none"             # (measured: sigmoid on this scenario)
    assert np.allclose(seen["ct_p"], outs[method]) and not np.allclose(seen["ct_p"], seen["oof"][scored])
    assert np.array_equal(seen["ct_y"], seen["y"][scored]) and np.array_equal(seen["ct_amount"], seen["amount"][scored])
    expected, _ = choose_threshold(seen["y"][scored], outs[method], seen["amount"][scored],
                                   w.cfg["decision"]["review_cost"], w.cfg["decision"]["missed_fraud_fixed_cost"])
    assert r["evaluation"]["candidate_threshold"] == expected


def test_the_stored_calibrator_is_the_one_that_was_reported(promoted, not_better):
    for o in (promoted, not_better):
        cal, method = load_bundle(o.report["archived_bundle"])["calibrator"], o.report["evaluation"]["calibration"]
        assert (cal is None) == (method == "none")
        if cal is not None:
            assert cal["method"] == method
