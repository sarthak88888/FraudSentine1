"""
Wiring tests for the two command-line entry points (consumer / producer), with the Kafka client,
Redis and the model replaced by fakes. These catch argument mismatches that unit tests of the
pieces cannot (a real one slipped through before: ensure_topics was called with the wrong arguments).
"""
import json
import os
import sys

import pytest

from src.config import load_config as real_load_config
from src.monitoring.drift import DriftConfig
from src.monitoring.model_store import ModelWatcher
from src.monitoring.monitor import DriftMonitor
from src.monitoring.reference import build_reference
from src.monitoring.simulate import DEFAULT_DRIFT, synthetic_world
from src.schema import enforce_schema
from src.scoring import make_bundle
from src.streaming import consumer, producer
from src.streaming.service import FraudScoringService
from tests.conftest import make_synthetic
from tests.test_service import TOPICS, FakeProducer, msg, txn


class FakeAdmin:
    pass


def test_consumer_main_creates_all_four_topics_before_consuming(monkeypatch, trained):
    det, _ = trained
    calls = {}
    sentinel = object()
    bundle = {"pipeline": det.pipeline, "calibrator": None, "decision": {"threshold": 0.5, "high_probability": 0.9},
              "explainer": sentinel}
    monkeypatch.setattr(consumer, "load_bundle", lambda path: bundle)
    monkeypatch.setattr(consumer, "ExplanationWorker",
                        lambda explainer, *a, **k: calls.update(explainer=explainer) or object())
    monkeypatch.setattr(consumer, "make_admin", lambda bootstrap: FakeAdmin())
    monkeypatch.setattr(consumer, "ensure_topics", lambda admin, names, parts, repl: calls.update(admin=admin, names=list(names), parts=parts, repl=repl))
    monkeypatch.setattr(consumer, "KafkaProducerAdapter", lambda bootstrap: object())
    monkeypatch.setattr(consumer, "KafkaConsumerAdapter", lambda *a, **k: object())
    monkeypatch.setattr(consumer, "build_feature_store", lambda cfg: None)
    monkeypatch.setattr(consumer.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(consumer.FraudScoringService, "run", lambda self, stop: calls.update(ran=True))
    consumer.main()
    assert isinstance(calls["admin"], FakeAdmin) and calls["ran"] is True
    assert set(calls["names"]) == {"transactions", "fraud_alerts", "fraud_explanations", "transactions_dlq"}
    assert (calls["parts"], calls["repl"]) == (1, 1)
    assert calls["explainer"] is sentinel                      # the explainer comes from the bundle, not from a file


def test_producer_main_creates_topic_then_sends_transactions_and_bad_messages(monkeypatch, tmp_path):
    csv = tmp_path / "cc.csv"
    make_synthetic(n=200, fraud_every=20).to_csv(csv, index=False)
    sent, created = [], {}

    class FakeProducer:
        def __init__(self, bootstrap): pass
        def send(self, topic, value, key=None): sent.append((topic, value))
        def flush(self, timeout_s=10.0): pass

    monkeypatch.setattr(producer, "make_admin", lambda bootstrap: FakeAdmin())
    monkeypatch.setattr(producer, "ensure_topics", lambda admin, names, parts, repl: created.update(names=list(names)))
    monkeypatch.setattr(producer, "KafkaProducerAdapter", FakeProducer)
    monkeypatch.setattr(sys, "argv", ["producer", "--csv", str(csv), "--rate", "0", "--limit", "50", "--inject-bad", "4"])
    producer.main()
    assert created["names"] == ["transactions"]
    good = [json.loads(v) for t, v in sent if v.startswith(b"{") and b"features" in v and b"card_id" in v]
    assert len(good) == 50 and all("Time" in g["features"] and "Class" not in g["features"] for g in good)
    assert len(sent) > 50                                            # the injected malformed messages went out too
    assert all(t == "transactions" for t, _ in sent)


# ── Phase 5: monitoring wiring ───────────────────────────────────────────────
MON = {"reference_rows": 20000, "window_rows": 1000, "check_interval_s": 0, "min_window_rows": 500, "psi_threshold": 0.2,
       "effect_threshold": 0.1, "n_bins": 10, "min_features_drifted": 3, "score_psi_threshold": 0.2,
       "alert_rate_ratio_bounds": [0.5, 2.0], "alert_rate_alpha": 0.001, "min_positives_for_performance": 30,
       "bootstrap_resamples": 50, "use_stream_labels": True, "reports_dir": "reports/drift", "live_dir": "data/live",
       "model_reload_check_s": 7}
RT = {"registry_name": "fraud_sentinel", "cooldown_s": 3600}


def cfg(tmp_path, **over):
    mon = {**MON, "reports_dir": str(tmp_path / "drift"), "live_dir": str(tmp_path / "live"), **over}
    return {"monitoring": mon, "retraining": RT, "artifacts": {"reports_dir": str(tmp_path / "reports")}}


def world_bundle(pipeline, seed=0, version=3):
    world = synthetic_world(4000, 0.015, seed=seed)
    X, y = enforce_schema(world), world["Class"].to_numpy()
    scores = pipeline.predict_proba(X)[:, 1]
    ref = build_reference(X, scores, y, 0.5, n_rows=4000, n_boot=20)
    return make_bundle(pipeline, {"threshold": 0.5, "high_probability": 0.9}, {"model_version": version}, reference=ref)


def test_build_monitoring_creates_a_watcher_and_a_monitor_from_the_config(tmp_path, trained):
    det, _ = trained
    bundle = world_bundle(det.pipeline)
    watcher, monitor = consumer.build_monitoring(cfg(tmp_path), bundle, str(tmp_path / "m.joblib"))
    assert isinstance(watcher, ModelWatcher) and watcher.interval == 7 and watcher.path == str(tmp_path / "m.joblib")
    assert isinstance(monitor, DriftMonitor) and monitor.reference is bundle["reference"] and monitor.model_version == 3
    assert (monitor.window_rows, monitor.interval, monitor.cooldown_s) == (1000, 0, 3600)
    assert (monitor.reports_dir, monitor.live_dir) == (str(tmp_path / "drift"), str(tmp_path / "live"))
    assert monitor.cfg == DriftConfig.from_config(MON) and monitor.background is True


def test_a_model_without_a_reference_keeps_hot_reload_but_not_drift_monitoring(tmp_path, trained, caplog):
    det, _ = trained
    bundle = make_bundle(det.pipeline, {"threshold": 0.5, "high_probability": 0.9}, {"model_version": 1})
    with caplog.at_level("WARNING"):
        watcher, monitor = consumer.build_monitoring(cfg(tmp_path), bundle, "m.joblib")
    assert isinstance(watcher, ModelWatcher) and monitor is None and "no drift reference" in caplog.text


def test_an_old_config_without_the_new_sections_turns_both_off_instead_of_crashing(tmp_path, trained, caplog):
    det, _ = trained
    with caplog.at_level("WARNING"):
        assert consumer.build_monitoring({"artifacts": {}}, world_bundle(det.pipeline), "m.joblib") == (None, None)
    assert "hot reload and drift monitoring are OFF" in caplog.text
    assert consumer.build_monitoring({"monitoring": MON, "artifacts": {}}, world_bundle(det.pipeline), "m") == (None, None)


def test_retraining_is_launched_for_the_file_this_service_serves(tmp_path, trained, monkeypatch):
    det, _ = trained
    calls = []
    monkeypatch.setenv("FRAUD_CONFIG", "my/config.yaml")
    _, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline), "/srv/models/served.joblib",
                                           launcher=lambda csv, **kw: calls.append((csv, kw)) or "proc")
    assert monitor.on_trigger("data/live/recent.csv", {"x": 1}) == "proc"
    (csv, kw), = calls
    assert csv == "data/live/recent.csv" and kw["config_path"] == "my/config.yaml"
    assert kw["extra_args"] == ("--model-path", "/srv/models/served.joblib")          # NOT the config's default path
    assert kw["log_dir"] == os.path.join(str(tmp_path / "reports"), "retrain")


def test_without_a_config_env_var_no_config_flag_is_passed(tmp_path, trained, monkeypatch):
    det, _ = trained
    calls = []
    monkeypatch.delenv("FRAUD_CONFIG", raising=False)
    _, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline), "m.joblib",
                                           launcher=lambda csv, **kw: calls.append(kw))
    monitor.on_trigger("r.csv", {})
    assert calls[0]["config_path"] is None


@pytest.mark.parametrize("labels_in_stream", [True, False])
def test_consumer_main_hands_the_watcher_the_monitor_and_the_label_setting_to_the_service(monkeypatch, trained, tmp_path,
                                                                                         labels_in_stream):
    det, _ = trained
    seen = {}
    bundle = world_bundle(det.pipeline, version=5)
    monkeypatch.setattr(consumer, "load_config", lambda: {**real_load_config(), **cfg(tmp_path, use_stream_labels=labels_in_stream),
                                                          "artifacts": {"model_path": "models/m.joblib", "reports_dir": str(tmp_path)}})
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "served.joblib"))
    monkeypatch.setattr(consumer, "load_bundle", lambda path: seen.update(path=path) or bundle)
    monkeypatch.setattr(consumer, "ExplanationWorker", lambda *a, **k: object())
    for name in ("make_admin", "ensure_topics"):
        monkeypatch.setattr(consumer, name, lambda *a, **k: None)
    monkeypatch.setattr(consumer, "KafkaProducerAdapter", lambda b: object())
    monkeypatch.setattr(consumer, "KafkaConsumerAdapter", lambda *a, **k: object())
    monkeypatch.setattr(consumer, "build_feature_store", lambda c: None)
    monkeypatch.setattr(consumer.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(consumer.FraudScoringService, "run", lambda self, stop: seen.update(service=self))
    consumer.main()
    svc = seen["service"]
    assert seen["path"] == str(tmp_path / "served.joblib") and svc.watcher.path == str(tmp_path / "served.joblib")
    assert isinstance(svc.monitor, DriftMonitor) and svc.use_stream_labels is labels_in_stream and svc.model_version == 5


def drifted_rows(n, seed, drift):
    world = synthetic_world(n, 0.02, seed=seed, drift=drift)
    return world


def stream(svc, world, start=0, batch=100):
    for b in range(start, start + len(world), batch):
        svc.process_batch([msg(txn(world, i - start, ground_truth=int(world["Class"].iloc[i - start])), i)
                           for i in range(b, min(b + batch, start + len(world)))])


def test_end_to_end_inside_the_process_drifted_traffic_launches_retraining_with_labelled_rows(tmp_path, trained):
    det, _ = trained
    calls = []
    watcher, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline, seed=1), str(tmp_path / "m.joblib"),
                                                 launcher=lambda csv, **kw: calls.append(csv))
    monitor.background = False                                                      # deterministic: check inside the batch
    svc = FraudScoringService(world_bundle(det.pipeline, seed=1), None, FakeProducer(), TOPICS, watcher=watcher,
                              monitor=monitor, use_stream_labels=True)
    stream(svc, drifted_rows(1200, seed=2, drift=DEFAULT_DRIFT))
    assert len(calls) == 1                                                          # one launch; the cooldown holds the rest
    import pandas as pd
    recent = pd.read_csv(calls[0])
    assert list(recent.columns)[0] == "id" and recent["label"].isin([0, 1]).all() and 500 <= len(recent) <= 1000
    report = json.load(open(tmp_path / "drift" / "latest.json"))
    assert report["drift_detected"] and report["action"] in ("retraining_launched", "cooldown") and report["model_version"] == 3
    assert svc.metrics["monitor_errors"] == 0


def test_end_to_end_inside_the_process_normal_traffic_launches_nothing(tmp_path, trained):
    det, _ = trained
    calls = []
    watcher, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline, seed=1), str(tmp_path / "m.joblib"),
                                                 launcher=lambda csv, **kw: calls.append(csv))
    monitor.background = False
    svc = FraudScoringService(world_bundle(det.pipeline, seed=1), None, FakeProducer(), TOPICS, watcher=watcher,
                              monitor=monitor, use_stream_labels=True)
    stream(svc, drifted_rows(1200, seed=3, drift=None))
    assert calls == [] and not json.load(open(tmp_path / "drift" / "latest.json"))["drift_detected"]


def test_no_second_retraining_process_is_started_while_one_is_running(tmp_path, trained):
    from src.monitoring.retrain import RetrainLock
    det, _ = trained
    calls = []
    _, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline), str(tmp_path / "m.joblib"),
                                           launcher=lambda csv, **kw: calls.append(csv) or "proc")
    with RetrainLock(str(tmp_path / "live" / "retrain.lock")):                         # a retraining is running
        assert monitor.on_trigger("r.csv", {}) is False and calls == []
    assert monitor.on_trigger("r.csv", {}) == "proc" and calls == ["r.csv"]            # and once it is over, launching works


def test_a_busy_retraining_leaves_the_monitors_cooldown_unspent(tmp_path, trained):
    from src.monitoring.retrain import RetrainLock
    det, _ = trained
    watcher, monitor = consumer.build_monitoring(cfg(tmp_path), world_bundle(det.pipeline, seed=1), str(tmp_path / "m.joblib"),
                                                 launcher=lambda csv, **kw: "proc")
    monitor.background = False
    svc = FraudScoringService(world_bundle(det.pipeline, seed=1), None, FakeProducer(), TOPICS, watcher=watcher,
                              monitor=monitor, use_stream_labels=True)
    with RetrainLock(str(tmp_path / "live" / "retrain.lock")):
        stream(svc, drifted_rows(1200, seed=2, drift=DEFAULT_DRIFT))
    assert monitor.retrains_launched == 0 and monitor._last_launch is None
    assert json.load(open(tmp_path / "drift" / "latest.json"))["action"] == "skipped_busy"


# ── Phase 6: the consumer serves metrics ─────────────────────────────────────
def _run_consumer_main(monkeypatch, trained, tmp_path, metrics_port=None):
    det, _ = trained
    seen = {}
    bundle = world_bundle(det.pipeline, version=5)
    real = real_load_config()
    if metrics_port is not None:
        real["streaming"] = {**real["streaming"], "metrics_port": metrics_port}
    monkeypatch.setattr(consumer, "load_config", lambda: {**real, **cfg(tmp_path),
                                                          "artifacts": {"model_path": "models/m.joblib", "reports_dir": str(tmp_path)}})
    monkeypatch.setattr(consumer, "load_bundle", lambda path: bundle)
    monkeypatch.setattr(consumer, "ExplanationWorker", lambda *a, **k: object())
    for name in ("make_admin", "ensure_topics"):
        monkeypatch.setattr(consumer, name, lambda *a, **k: None)
    monkeypatch.setattr(consumer, "KafkaProducerAdapter", lambda b: object())
    monkeypatch.setattr(consumer, "KafkaConsumerAdapter", lambda *a, **k: object())
    monkeypatch.setattr(consumer, "build_feature_store", lambda c: None)
    monkeypatch.setattr(consumer.signal, "signal", lambda *a, **k: None)
    seen["order"] = []
    monkeypatch.setattr(consumer, "start_consumer_metrics_server",
                        lambda port, svc, mon: (seen["order"].append("metrics"), seen.update(port=port, service=svc, monitor=mon)))
    monkeypatch.setattr(consumer.FraudScoringService, "run", lambda self, stop: (seen["order"].append("run"), seen.update(ran=self)))
    consumer.main()
    return seen


def test_consumer_main_starts_the_metrics_server_before_the_loop_with_the_service_and_monitor(monkeypatch, trained, tmp_path):
    monkeypatch.delenv("METRICS_PORT", raising=False)
    seen = _run_consumer_main(monkeypatch, trained, tmp_path)
    assert seen["port"] == 8001                                                   # streaming.metrics_port from the config
    assert seen["service"] is seen["ran"] and isinstance(seen["monitor"], DriftMonitor)


def test_the_metrics_port_can_be_set_from_the_environment(monkeypatch, trained, tmp_path):
    monkeypatch.setenv("METRICS_PORT", "9190")
    assert _run_consumer_main(monkeypatch, trained, tmp_path)["port"] == 9190


def test_the_metrics_port_comes_from_the_streaming_config_when_the_environment_is_silent(monkeypatch, trained, tmp_path):
    monkeypatch.delenv("METRICS_PORT", raising=False)
    assert _run_consumer_main(monkeypatch, trained, tmp_path, metrics_port=9300)["port"] == 9300


def test_the_environment_beats_the_config_for_the_metrics_port(monkeypatch, trained, tmp_path):
    monkeypatch.setenv("METRICS_PORT", "9400")
    assert _run_consumer_main(monkeypatch, trained, tmp_path, metrics_port=9300)["port"] == 9400


def test_the_metrics_server_is_up_before_the_loop_starts(monkeypatch, trained, tmp_path):
    monkeypatch.delenv("METRICS_PORT", raising=False)
    assert _run_consumer_main(monkeypatch, trained, tmp_path)["order"] == ["metrics", "run"]


def test_build_monitoring_refuses_a_minimum_window_larger_than_the_window(tmp_path, trained):
    det, _ = trained
    with pytest.raises(ValueError, match="no check could ever run"):
        consumer.build_monitoring(cfg(tmp_path, min_window_rows=5000), world_bundle(det.pipeline), str(tmp_path / "m.joblib"))
