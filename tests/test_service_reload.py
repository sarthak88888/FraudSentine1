import math
import threading

import numpy as np
import pytest

from src.monitoring.drift import DriftConfig
from src.monitoring.model_store import ModelWatcher, publish_bundle
from src.monitoring.monitor import DriftMonitor
from src.monitoring.reference import build_reference
from src.scoring import make_bundle
from src.streaming.service import ExplanationWorker, FraudScoringService
from tests.test_drift import window
from tests.test_service import TOPICS, FakeProducer, msg, txn

LOW = {"threshold": 0.5, "high_probability": 0.9}
ALL = {"threshold": 0.0, "high_probability": 0.9}


class ConstPipeline:
    """Scores every row with the same probability (picklable, so it can be published)."""
    def __init__(self, p): self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class Mark:
    """An explainer that stamps its name on the explanation."""
    def __init__(self, name, gate=None): self.name, self.gate = name, gate

    def explain_transaction(self, frame):
        if self.gate is not None:
            self.gate.wait(5)
        return {"marker": self.name, "model_score": 0.0, "top_features": {}}


class RecordingMonitor:
    def __init__(self, fail=False):
        self.observed, self.checks, self.references, self.fail = [], 0, [], fail

    def observe(self, ids, X, scores, labels=None):
        if self.fail:
            raise RuntimeError("monitor bug")
        self.observed.append((list(ids), len(X), list(scores), None if labels is None else list(labels)))

    def maybe_check(self):
        self.checks += 1

    def set_reference(self, reference, version=None):
        self.references.append((reference, version))


@pytest.fixture()
def det(trained):
    return trained[0]


def bundle_of(pipeline, version, decision=LOW, **kw):
    return make_bundle(pipeline, decision, {"model_version": version}, **kw)


def svc_of(bundle, **kw):
    return FraudScoringService(bundle, None, kw.pop("producer", None) or FakeProducer(), TOPICS, **kw)


def run(svc, df, rows, start=0):
    return svc.process_batch([msg(txn(df, i, ground_truth=int(df["Class"].iloc[i])), i) for i in range(start, start + rows)])


def reference_for(n=600, seed=0):
    X, s, y = window(n, seed)
    return build_reference(X, s, y, 0.5, n_rows=n, n_boot=5)


# ── hot reload ───────────────────────────────────────────────────────────────
def test_without_a_watcher_nothing_reloads_and_the_version_comes_from_the_bundle(det, synthetic_df):
    svc = svc_of(bundle_of(det.pipeline, 4))
    assert svc.maybe_reload() is False and svc.model_version == 4
    assert {r["model_version"] for r in run(svc, synthetic_df, 5).results} == {4}


def test_a_bundle_without_metadata_gets_version_none(det):
    svc = svc_of({"pipeline": det.pipeline, "calibrator": None, "decision": LOW})
    assert svc.model_version is None


def test_a_published_model_is_used_from_the_next_batch_and_only_from_then(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    prod = FakeProducer()
    svc = svc_of(bundle_of(det.pipeline, 1), producer=prod, watcher=ModelWatcher(champ, 0))
    first = run(svc, synthetic_df, 10)
    publish_bundle(bundle_of(ConstPipeline(0.9), 2, decision={"threshold": 0.8, "high_probability": 0.95}), champ, 2)
    second = run(svc, synthetic_df, 10, start=10)
    assert {r["model_version"] for r in first.results} == {1}
    assert {r["model_version"] for r in second.results} == {2}              # one batch, one model
    assert all(r["fraud_probability"] == 0.9 and r["is_fraud"] and r["risk_level"] == "MEDIUM" for r in second.results)
    assert svc.metrics["model_reloads"] == 1 and svc.model_version == 2
    alerts = {a["transaction_id"]: a["model_version"] for a in prod.topic("alerts")}
    assert all(alerts[r["transaction_id"]] == 2 for r in second.results)       # all 10 new alerts: model 2
    assert all(v == 1 for t, v in alerts.items() if t in {r["transaction_id"] for r in first.results})


def test_an_unchanged_file_is_not_reloaded_again(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    svc = svc_of(bundle_of(det.pipeline, 1), watcher=ModelWatcher(champ, 0))
    for k in range(3):
        run(svc, synthetic_df, 5, start=5 * k)
    assert svc.metrics["model_reloads"] == 0


def test_a_corrupt_file_never_replaces_the_working_model(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    svc = svc_of(bundle_of(det.pipeline, 1), watcher=ModelWatcher(champ, 0))
    with open(champ, "wb") as f:
        f.write(b"garbage")
    out = run(svc, synthetic_df, 10)
    assert out.n_messages == 10 and len(out.results) == 10 and svc.model_version == 1
    assert svc.metrics["model_reloads"] == 0 and svc.watcher.rejected_count == 1


def test_a_failing_watcher_does_not_stop_scoring(det, synthetic_df):
    class Boom:
        def poll(self):
            raise RuntimeError("disk on fire")

    svc = svc_of(bundle_of(det.pipeline, 1), watcher=Boom())
    assert len(run(svc, synthetic_df, 10).results) == 10 and svc.model_version == 1


def test_reload_time_is_accounted_separately_from_the_batch(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    svc = svc_of(bundle_of(det.pipeline, 1), watcher=ModelWatcher(champ, 0))
    publish_bundle(bundle_of(det.pipeline, 2), champ, 2)
    out = run(svc, synthetic_df, 10)
    assert svc.timing["reload_s"] > 0
    parts = svc.timing["score_s"] + svc.timing["features_s"] + svc.timing["emit_s"] + svc.timing["monitor_s"]
    assert parts == pytest.approx(out.seconds, rel=0.02)                      # the batch clock excludes the reload


# ── monitor wiring ───────────────────────────────────────────────────────────
def test_every_scored_row_is_observed_with_its_probability_and_stream_label(det, synthetic_df):
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, use_stream_labels=True)
    out = run(svc, synthetic_df, 20)
    (ids, n, scores, labels), = mon.observed
    assert ids == [r["transaction_id"] for r in out.results] and n == 20
    assert scores == pytest.approx([r["fraud_probability"] for r in out.results], abs=1e-6)
    assert labels == [float(synthetic_df["Class"].iloc[i]) for i in range(20)]
    assert mon.checks == 1


def test_labels_are_not_passed_unless_stream_labels_are_enabled(det, synthetic_df):
    mon = RecordingMonitor()
    run(svc_of(bundle_of(det.pipeline, 1), monitor=mon, use_stream_labels=False), synthetic_df, 10)
    assert mon.observed[0][3] is None


def test_a_missing_ground_truth_becomes_nan(det, synthetic_df):
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, use_stream_labels=True)
    svc.process_batch([msg(txn(synthetic_df, 0), 0), msg(txn(synthetic_df, 1, ground_truth=1), 1)])
    labels = mon.observed[0][3]
    assert math.isnan(labels[0]) and labels[1] == 1.0


def test_dead_lettered_rows_are_not_observed(det, synthetic_df):
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, use_stream_labels=True)
    bad = {"transaction_id": "bad", "features": {"V1": 1.0}}
    svc.process_batch([msg(txn(synthetic_df, 0), 0), msg(bad, 1), msg(b"not json", 2)])
    assert mon.observed[0][0] == ["t0"]


def test_a_batch_with_nothing_scored_does_not_call_the_monitor(det):
    mon = RecordingMonitor()
    svc_of(bundle_of(det.pipeline, 1), monitor=mon).process_batch([msg(b"junk", 0)])
    assert mon.observed == [] and mon.checks == 0


def test_a_monitor_failure_never_affects_scoring_and_is_counted(det, synthetic_df):
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=RecordingMonitor(fail=True))
    out = run(svc, synthetic_df, 10)
    assert len(out.results) == 10 and svc.metrics["monitor_errors"] == 1


def test_a_new_model_resets_the_monitor_to_its_reference_and_version(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    ref2 = reference_for(seed=2)
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, watcher=ModelWatcher(champ, 0))
    publish_bundle(bundle_of(det.pipeline, 2, reference=ref2), champ, 2)
    run(svc, synthetic_df, 5)
    (ref, version), = mon.references
    assert version == 2 and ref["meta"] == ref2["meta"]


def test_a_new_model_without_a_reference_leaves_the_monitor_alone(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, watcher=ModelWatcher(champ, 0))
    publish_bundle(bundle_of(det.pipeline, 2), champ, 2)
    run(svc, synthetic_df, 5)
    assert mon.references == [] and svc.model_version == 2


def test_with_a_real_monitor_the_window_restarts_after_a_reload(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    ref1, ref2 = reference_for(seed=1), reference_for(seed=2)
    publish_bundle(bundle_of(det.pipeline, 1, reference=ref1), champ, 1)
    mon = DriftMonitor(ref1, DriftConfig(), window_rows=1000, reports_dir=str(tmp_path / "r"),
                       live_dir=str(tmp_path / "l"), background=False, model_version=1)
    svc = svc_of(bundle_of(det.pipeline, 1, reference=ref1), monitor=mon, watcher=ModelWatcher(champ, 0))
    run(svc, synthetic_df, 50)
    assert mon.rows_in_window == 50
    publish_bundle(bundle_of(det.pipeline, 2, reference=ref2), champ, 2)
    run(svc, synthetic_df, 30, start=50)
    assert mon.rows_in_window == 30 and mon.model_version == 2             # only rows scored by the new model


def test_monitor_time_is_measured_separately(det, synthetic_df, tmp_path):
    mon = DriftMonitor(reference_for(), DriftConfig(), window_rows=500, reports_dir=str(tmp_path / "r"),
                       live_dir=str(tmp_path / "l"), background=False)
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon)
    run(svc, synthetic_df, 50)
    assert svc.timing["monitor_s"] > 0 and mon.rows_in_window == 50


# ── SHAP worker follows the model ────────────────────────────────────────────
def test_queued_explanations_keep_the_explainer_of_the_model_that_scored_them(det, synthetic_df):
    prod, gate = FakeProducer(), threading.Event()
    worker = ExplanationWorker(Mark("A", gate), det.pipeline, prod, "expl", max_queue=10)
    worker.start()
    frame = synthetic_df.drop(columns="Class").iloc[:3]
    assert worker.submit("t0", frame.iloc[[0]], 0.9, 1)                     # being explained (blocked inside A)
    assert worker.submit("t1", frame.iloc[[1]], 0.9, 1)                     # queued, scored by model 1
    worker.update(Mark("B"), det.pipeline)                                  # model 2 arrives
    assert worker.submit("t2", frame.iloc[[2]], 0.9, 2)
    gate.set()
    worker.stop(drain_timeout_s=5)
    got = {e["transaction_id"]: (e["explanation"]["marker"], e["model_version"]) for e in prod.topic("expl")}
    assert got == {"t0": ("A", 1), "t1": ("A", 1), "t2": ("B", 2)}


def test_the_explanation_thread_starts_lazily_when_a_reload_brings_the_first_explainer(det, synthetic_df):
    prod = FakeProducer()
    worker = ExplanationWorker(None, det.pipeline, prod, "expl")
    worker.start()
    assert not worker._thread.is_alive() and not worker.submit("x", synthetic_df.drop(columns="Class").iloc[[0]], 0.9)
    worker.update(Mark("B"), det.pipeline)
    assert worker._thread.is_alive()
    assert worker.submit("t0", synthetic_df.drop(columns="Class").iloc[[0]], 0.9, 2)
    worker.stop(drain_timeout_s=5)
    assert [e["explanation"]["marker"] for e in prod.topic("expl")] == ["B"]


def test_update_does_not_start_a_thread_before_start_was_requested(det):
    worker = ExplanationWorker(None, det.pipeline, FakeProducer(), "expl")
    worker.update(Mark("B"), det.pipeline)
    assert not worker._thread.is_alive()
    worker.start()
    assert worker._thread.is_alive()
    worker.stop(drain_timeout_s=2)


def test_update_to_no_explainer_disables_new_submissions(det, synthetic_df):
    prod = FakeProducer()
    worker = ExplanationWorker(Mark("A"), det.pipeline, prod, "expl")
    worker.start()
    worker.update(None, det.pipeline)
    assert not worker.enabled and not worker.submit("t0", synthetic_df.drop(columns="Class").iloc[[0]], 0.9)
    worker.stop(drain_timeout_s=2)


def test_a_reload_updates_the_worker_through_the_service(det, synthetic_df, tmp_path):
    champ, prod = str(tmp_path / "m.joblib"), FakeProducer()
    publish_bundle(bundle_of(det.pipeline, 1, decision=ALL), champ, 1)
    worker = ExplanationWorker(Mark("A"), det.pipeline, prod, "expl")
    svc = svc_of(bundle_of(det.pipeline, 1, decision=ALL, explainer=worker.explainer), producer=prod,
                 explainer_worker=worker, watcher=ModelWatcher(champ, 0))
    worker.start()
    run(svc, synthetic_df, 3)
    publish_bundle(bundle_of(det.pipeline, 2, decision=ALL, explainer=Mark("B")), champ, 2)
    run(svc, synthetic_df, 3, start=3)
    worker.stop(drain_timeout_s=5)
    got = sorted((e["transaction_id"], e["explanation"]["marker"], e["model_version"]) for e in prod.topic("expl"))
    assert got == [(f"t{i}", "A" if i < 3 else "B", 1 if i < 3 else 2) for i in range(6)]
    assert prod.topic("alerts")[-1]["model_version"] == 2


# ── gaps closed after mutation testing ───────────────────────────────────────
def test_an_invalid_ground_truth_is_treated_as_unknown_not_as_a_label(det, synthetic_df):
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon, use_stream_labels=True)
    svc.process_batch([msg(txn(synthetic_df, 0, ground_truth=2), 0), msg(txn(synthetic_df, 1, ground_truth="fraud"), 1),
                       msg(txn(synthetic_df, 2, ground_truth=0), 2)])
    labels = mon.observed[0][3]
    assert math.isnan(labels[0]) and math.isnan(labels[1]) and labels[2] == 0.0


def test_a_row_that_fails_per_row_scoring_is_not_shown_to_the_monitor(det, synthetic_df):
    from tests.test_service import SpyPipeline
    df = synthetic_df.copy()
    df.loc[2, "Amount"] = 12345.0
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(SpyPipeline(det.pipeline, fail_on_amount=12345.0), 1), monitor=mon, use_stream_labels=True)
    out = svc.process_batch([msg(txn(df, i, ground_truth=0), i) for i in range(6)])
    ids, n, scores, labels = mon.observed[0]
    assert len(out.results) == 5 and ids == ["t0", "t1", "t3", "t4", "t5"] and n == 5 and len(scores) == len(labels) == 5


# ── which PIPELINE explains a row (the second pipeline must be distinguishable) ──────────────
class _Stamp:
    def __init__(self, tag): self.tag = tag

    def transform(self, X):
        return X.assign(stamped_by=self.tag)


class TagPipeline:
    """pipeline[:-1].transform(X) stamps its tag on the rows; predict_proba is constant."""
    def __init__(self, tag, p=0.9): self.tag, self.p = tag, p

    def __getitem__(self, _):
        return _Stamp(self.tag)

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class TagExplainer:
    def __init__(self, gate=None): self.gate = gate

    def explain_transaction(self, frame):
        if self.gate is not None:
            self.gate.wait(5)
        return {"stamped_by": frame["stamped_by"].iloc[0], "model_score": 0.0, "top_features": {}}


def test_each_queued_explanation_is_transformed_by_the_pipeline_that_scored_it(synthetic_df):
    prod, gate = FakeProducer(), threading.Event()
    worker = ExplanationWorker(TagExplainer(gate), TagPipeline("old"), prod, "expl")
    worker.start()
    frame = synthetic_df.drop(columns="Class")
    worker.submit("t0", frame.iloc[[0]], 0.9, 1)                         # blocks inside the explainer
    worker.submit("t1", frame.iloc[[1]], 0.9, 1)                         # queued behind it
    worker.update(TagExplainer(), TagPipeline("new"))
    worker.submit("t2", frame.iloc[[2]], 0.9, 2)
    gate.set()
    worker.stop(drain_timeout_s=5)
    got = {e["transaction_id"]: e["explanation"]["stamped_by"] for e in prod.topic("expl")}
    assert got == {"t0": "old", "t1": "old", "t2": "new"}


def test_a_reload_gives_the_worker_the_new_pipeline_not_the_old_one(synthetic_df, tmp_path):
    champ, prod = str(tmp_path / "m.joblib"), FakeProducer()
    old = bundle_of(TagPipeline("old"), 1, decision=ALL, explainer=TagExplainer())
    publish_bundle(old, champ, 1)
    worker = ExplanationWorker(old["explainer"], old["pipeline"], prod, "expl")
    svc = svc_of(old, producer=prod, explainer_worker=worker, watcher=ModelWatcher(champ, 0))
    worker.start()
    run(svc, synthetic_df, 2)
    publish_bundle(bundle_of(TagPipeline("new"), 2, decision=ALL, explainer=TagExplainer()), champ, 2)
    run(svc, synthetic_df, 2, start=2)
    worker.stop(drain_timeout_s=5)
    got = {e["transaction_id"]: e["explanation"]["stamped_by"] for e in prod.topic("expl")}
    assert got == {"t0": "old", "t1": "old", "t2": "new", "t3": "new"}


# ── remaining gaps ───────────────────────────────────────────────────────────
def test_maybe_reload_reports_whether_it_switched(det, synthetic_df, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(det.pipeline, 1), champ, 1)
    svc = svc_of(bundle_of(det.pipeline, 1), watcher=ModelWatcher(champ, 0))
    assert svc.maybe_reload() is False
    publish_bundle(bundle_of(det.pipeline, 2), champ, 2)
    assert svc.maybe_reload() is True and svc.model_version == 2
    assert svc.maybe_reload() is False


def test_a_service_without_a_watcher_spends_no_time_and_logs_no_errors_on_reload_checks(det, synthetic_df, caplog):
    svc = svc_of(bundle_of(det.pipeline, 1))
    with caplog.at_level("ERROR"):
        run(svc, synthetic_df, 5)
    assert svc.timing["reload_s"] == 0.0 and not caplog.records


def test_the_calibrator_of_the_new_model_is_applied(synthetic_df, tmp_path):
    from src.calibration import fit_calibrator
    from src.scoring import score_frame
    cal = fit_calibrator("sigmoid", np.array([0.1, 0.5, 0.9] * 30), np.array([0, 0, 1] * 30))
    champ = str(tmp_path / "m.joblib")
    publish_bundle(bundle_of(ConstPipeline(0.5), 1), champ, 1)
    svc = svc_of(bundle_of(ConstPipeline(0.5), 1), watcher=ModelWatcher(champ, 0))
    before = run(svc, synthetic_df, 3).results[0]["fraud_probability"]
    publish_bundle(bundle_of(ConstPipeline(0.5), 2, calibrator=cal), champ, 2)
    after = run(svc, synthetic_df, 3, start=3).results[0]["fraud_probability"]
    expected = round(float(score_frame(ConstPipeline(0.5), synthetic_df.drop(columns=["Class", "Time"]).iloc[[0]], cal)[0]), 6)
    assert before == 0.5 and after == expected and after != before


def test_a_batch_with_nothing_scored_is_not_a_monitor_error(det):
    mon = RecordingMonitor()
    svc = svc_of(bundle_of(det.pipeline, 1), monitor=mon)
    svc.process_batch([msg(b"junk", 0)])
    assert mon.observed == [] and svc.metrics["monitor_errors"] == 0


def test_monitor_time_is_not_counted_as_emit_time(det, synthetic_df):
    import time as _t

    class SlowMonitor(RecordingMonitor):
        def observe(self, *a, **k):
            _t.sleep(0.05)
            super().observe(*a, **k)

    svc = svc_of(bundle_of(det.pipeline, 1), monitor=SlowMonitor())
    out = run(svc, synthetic_df, 10)
    assert svc.timing["monitor_s"] >= 0.05 and svc.timing["emit_s"] < 0.05
    assert out.seconds == pytest.approx(svc.timing["score_s"] + svc.timing["features_s"] + svc.timing["emit_s"]
                                        + svc.timing["monitor_s"], rel=0.02)


def test_a_slow_model_check_is_not_part_of_the_batch_time(det, synthetic_df):
    import time as _t

    class SlowWatcher:
        def poll(self):
            _t.sleep(0.15)

    svc = svc_of(bundle_of(det.pipeline, 1), watcher=SlowWatcher())
    out = run(svc, synthetic_df, 10)
    assert svc.timing["reload_s"] >= 0.15 and out.seconds < 0.15


# ── stop() really abandons the queue (it used to log "abandoning" and keep draining in the background) ──────
def test_stop_after_the_timeout_abandons_the_rest_of_the_queue_and_the_thread_exits(det, synthetic_df):
    prod, gate = FakeProducer(), threading.Event()
    worker = ExplanationWorker(Mark("A", gate), det.pipeline, prod, "expl", max_queue=10)
    worker.start()
    frame = synthetic_df.drop(columns="Class")
    for i in range(5):
        assert worker.submit(f"t{i}", frame.iloc[[i]], 0.9, 1)          # t0 blocks inside the explainer, t1..t4 are queued
    worker.stop(drain_timeout_s=0.1)
    assert worker._thread.is_alive()                                     # still inside t0 ...
    gate.set()                                                           # ... which now finishes
    worker._thread.join(5)
    assert not worker._thread.is_alive()                                 # and the thread leaves instead of draining t1..t4
    assert [e["transaction_id"] for e in prod.topic("expl")] == ["t0"] and worker.q.qsize() == 4


def test_stop_with_enough_time_still_drains_everything(det, synthetic_df):
    prod = FakeProducer()
    worker = ExplanationWorker(Mark("A"), det.pipeline, prod, "expl", max_queue=10)
    worker.start()
    frame = synthetic_df.drop(columns="Class")
    for i in range(5):
        worker.submit(f"t{i}", frame.iloc[[i]], 0.9, 1)
    worker.stop(drain_timeout_s=5)
    assert sorted(e["transaction_id"] for e in prod.topic("expl")) == [f"t{i}" for i in range(5)]
    assert not worker._thread.is_alive() and not worker._abandon.is_set()          # nothing was abandoned


def test_stop_on_a_worker_that_never_started_is_harmless(det):
    worker = ExplanationWorker(Mark("A"), det.pipeline, FakeProducer(), "expl")
    worker.stop(drain_timeout_s=0.1)
    assert not worker._abandon.is_set()


def test_the_abandon_warning_is_logged_only_when_something_is_really_abandoned(det, synthetic_df, caplog):
    gate = threading.Event()
    worker = ExplanationWorker(Mark("A", gate), det.pipeline, FakeProducer(), "expl", max_queue=10)
    worker.start()
    frame = synthetic_df.drop(columns="Class")
    for i in range(3):
        worker.submit(f"t{i}", frame.iloc[[i]], 0.9, 1)
    with caplog.at_level("WARNING"):
        worker.stop(drain_timeout_s=0.1)
    assert "abandoning 2 queued explanation(s)" in caplog.text
    gate.set()
    worker._thread.join(5)
    caplog.clear()
    quiet = ExplanationWorker(Mark("A"), det.pipeline, FakeProducer(), "expl")
    quiet.start()
    with caplog.at_level("WARNING"):
        quiet.stop(drain_timeout_s=5)
    assert "abandoning" not in caplog.text
