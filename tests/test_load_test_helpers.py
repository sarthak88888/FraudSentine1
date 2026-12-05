import numpy as np

from scripts.load_test import NullProducer, machine_specs, percentiles


def test_percentiles_are_in_milliseconds_and_ordered():
    p = percentiles(np.array([0.001] * 90 + [0.010] * 9 + [0.100]))
    assert p["p50_ms"] == 1.0 and p["p50_ms"] <= p["p95_ms"] <= p["p99_ms"] <= 100.0


def test_machine_specs_reports_what_a_reader_needs_to_judge_the_numbers():
    s = machine_specs()
    assert {"platform", "logical_cpus", "python", "ram_gb"} <= s.keys()


def test_null_producer_counts_without_storing():
    p = NullProducer(); p.send("t", b"x"); p.send("t", b"y")
    assert p.n == 2


def test_time_budget_stops_a_run_early_but_always_measures_something(trained, synthetic_df):
    import json
    from scripts.load_test import run_inprocess
    from src.config import load_config
    from src.streaming.producer import build_message
    det, _ = trained
    bundle = {"pipeline": det.pipeline, "calibrator": None, "decision": {"threshold": 0.5, "high_probability": 0.9}}
    raw = [json.dumps(build_message(synthetic_df.iloc[i], 1, f"t{i}", 1.0)).encode() for i in range(400)]
    r = run_inprocess(bundle, raw, batch_size=10, store=None, with_shap=False, config=load_config("config/config.yaml"),
                      time_budget_s=0.0)
    assert 0 < r["messages_measured"] < 400 - 30            # stopped early, after at least one batch
    assert r["n_batches"] >= 1 and r["percentiles_reliable"] is False      # <100 batches is flagged


class FakeBroker:
    def __init__(self):
        self.topics = {}


def test_kafka_mode_uses_separate_producers_and_measures_every_message(monkeypatch, trained, synthetic_df):
    """run_kafka against an in-memory broker: all messages are scored, and the service and the load
    generator each have their OWN producer (sharing one made flush() wait on the generator's traffic)."""
    import json
    import time

    import scripts.load_test as lt
    from src.config import load_config
    from src.streaming import kafka_io
    from src.streaming.producer import build_message
    from src.streaming.service import RawMessage

    broker, instances = FakeBroker(), []

    class FakeProducerAdapter:
        def __init__(self, bootstrap):
            self.flushes = 0
            instances.append(self)
        def send(self, topic, value, key=None):
            broker.topics.setdefault(topic, []).append((value, key))
        def flush(self, timeout_s=10.0):
            self.flushes += 1

    class FakeConsumerAdapter:
        def __init__(self, bootstrap, group, topic, reset="earliest"):
            self.topic, self.pos = topic, 0
        def poll_batch(self, max_messages, timeout_s):
            msgs = broker.topics.get(self.topic, [])[self.pos:self.pos + max_messages]
            self.pos += len(msgs)
            if not msgs:
                time.sleep(0.001)
            return [RawMessage(self.topic, 0, self.pos - len(msgs) + i, v, k) for i, (v, k) in enumerate(msgs)]
        def commit(self, offsets): pass
        def close(self): pass

    monkeypatch.setattr(kafka_io, "KafkaProducerAdapter", FakeProducerAdapter)
    monkeypatch.setattr(kafka_io, "KafkaConsumerAdapter", FakeConsumerAdapter)
    monkeypatch.setattr(kafka_io, "ensure_topics", lambda *a, **k: None)
    monkeypatch.setattr(kafka_io, "make_admin", lambda b: None)
    monkeypatch.setattr(lt, "build_messages", lambda n, cfg: [
        json.dumps(build_message(synthetic_df.iloc[i % len(synthetic_df)], 1, f"t{i}", time.time())).encode() for i in range(n)])

    det, _ = trained
    bundle = {"pipeline": det.pipeline, "calibrator": None, "decision": {"threshold": 0.5, "high_probability": 0.9}}
    r = lt.run_kafka(bundle, load_config("config/config.yaml"), n=300, rate=0, batch_size=50, redis_spec="none", with_shap=False)

    assert r["messages_measured"] == 300 and r["metrics"]["dead_letters"] == 0
    assert len(instances) == 2                                  # one producer for the service, one for the generator
    service_producer, generator = instances
    assert service_producer.flushes > 0 and generator.flushes >= 1
    assert set(r["consumer_time_s"]) >= {"score_s", "features_s", "emit_s", "flush_s", "commit_s"}
    assert r["end_to_end_latency_to_scored"]["p50_ms"] >= 0
