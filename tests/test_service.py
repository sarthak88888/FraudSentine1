import base64
import json
import threading
import time

import fakeredis
import numpy as np
import pytest

from src.scoring import score_frame
from src.schema import FEATURE_COLUMNS, enforce_schema
from src.streaming.features import RedisFeatureStore
from src.streaming.producer import BAD_MESSAGES, build_message
from src.streaming.service import ExplanationWorker, FraudScoringService, RawMessage, offsets_to_commit

TOPICS = {"transactions": "tx", "alerts": "alerts", "explanations": "expl", "dead_letter": "dlq"}


class FakeProducer:
    def __init__(self, log=None):
        self.sent, self.log, self.fail_flush = [], log if log is not None else [], False

    def send(self, topic, value, key=None):
        self.sent.append((topic, value, key))

    def flush(self, timeout_s=10.0):
        self.log.append("flush")
        if self.fail_flush:
            raise RuntimeError("delivery failed")

    def topic(self, name):
        return [json.loads(v) for t, v, _ in self.sent if t == name]


class FakeConsumer:
    def __init__(self, batches, log=None, stop_after=None, stop=None):
        self.batches, self.commits, self.closed = list(batches), [], False
        self.log, self.stop_after, self.stop = log if log is not None else [], stop_after, stop
        self.polls = 0

    def poll_batch(self, max_messages, timeout_s):
        self.polls += 1
        if self.stop_after and self.polls >= self.stop_after:
            self.stop.set()                                  # SIGTERM arrives while a batch is in hand
        return self.batches.pop(0) if self.batches else []

    def commit(self, offsets):
        self.log.append("commit")
        self.commits.append(offsets)

    def close(self):
        self.closed = True


def msg(rec, offset, partition=0):
    return RawMessage("tx", partition, offset, rec if isinstance(rec, bytes) else json.dumps(rec).encode(), b"k")


def txn(df, i, **extra):
    return {"transaction_id": f"t{i}", "card_id": i % 3, "timestamp": 1000.0 + i,
            "features": df.iloc[i].drop("Class").to_dict(), **extra}


@pytest.fixture()
def bundle(trained):
    det, _ = trained
    return {"pipeline": det.pipeline, "calibrator": None, "decision": {"threshold": 0.5, "high_probability": 0.9}}


def service(bundle, producer=None, consumer=None, **kw):
    return FraudScoringService(bundle, consumer, producer or FakeProducer(), TOPICS, **kw)


class SpyPipeline:
    """Counts predict_proba calls and can fail on demand."""
    def __init__(self, real, fail_on_amount=None):
        self.real, self.calls, self.fail_on_amount = real, [], fail_on_amount

    def predict_proba(self, X):
        self.calls.append(len(X))
        if self.fail_on_amount is not None and (X["Amount"] == self.fail_on_amount).any():
            raise ValueError("model exploded on this input")
        return self.real.predict_proba(X)


def test_whole_batch_is_scored_in_one_dataframe(bundle, synthetic_df):
    spy = SpyPipeline(bundle["pipeline"])
    svc = service({**bundle, "pipeline": spy})
    out = svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(50)])
    assert spy.calls == [50] and len(out.results) == 50


def test_batch_scores_equal_row_by_row_scores(bundle, synthetic_df):
    svc = service(bundle)
    out = svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(30)])
    direct = score_frame(bundle["pipeline"], enforce_schema(synthetic_df.iloc[:30][FEATURE_COLUMNS]))
    np.testing.assert_allclose([r["fraud_probability"] for r in out.results], direct, atol=1e-6)


def test_bad_messages_go_to_dead_letter_and_good_neighbours_are_unaffected(bundle, synthetic_df):
    good = [msg(txn(synthetic_df, i), i) for i in range(10)]
    clean = [r["fraud_probability"] for r in service(bundle).process_batch(good).results]

    prod = FakeProducer()
    mixed = good[:5] + [msg(b, 100 + j) for j, b in enumerate(BAD_MESSAGES)] + good[5:]
    out = service(bundle, prod).process_batch(mixed)

    assert [r["fraud_probability"] for r in out.results] == clean         # poison messages did not disturb anyone
    assert out.n_dead_letters == len(BAD_MESSAGES)
    dlq = prod.topic("dlq")
    assert {d["reason"] for d in dlq} == {"malformed_message", "invalid_features"}
    first = dlq[0]
    assert first["source_topic"] == "tx" and first["offset"] == 100
    assert base64.b64decode(first["payload_b64"]) == BAD_MESSAGES[0]     # original bytes preserved


def test_extra_time_column_in_producer_payload_is_accepted(bundle, synthetic_df):
    rec = build_message(synthetic_df.iloc[3], card_id=7, txn_id="x", ts=5.0)
    assert "Time" in rec["features"] and "Class" not in rec["features"] and rec["ground_truth"] in (0, 1)
    out = service(bundle).process_batch([msg(rec, 0)])
    assert len(out.results) == 1 and out.n_dead_letters == 0


@pytest.mark.parametrize("threshold,expect_alerts", [(0.0, 10), (1.01, 0)])
def test_alerts_follow_the_artifact_threshold(bundle, synthetic_df, threshold, expect_alerts):
    prod = FakeProducer()
    svc = service({**bundle, "decision": {"threshold": threshold, "high_probability": 0.9}}, prod)
    out = svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(10)])
    assert out.n_alerts == expect_alerts and len(prod.topic("alerts")) == expect_alerts
    assert all(r["is_fraud"] == (r["risk_level"] != "LOW") for r in out.results)


def test_offsets_to_commit_is_highest_offset_plus_one_per_partition():
    ms = [RawMessage("tx", 0, 5, b""), RawMessage("tx", 0, 9, b""), RawMessage("tx", 1, 3, b""), RawMessage("tx", 0, 7, b"")]
    assert offsets_to_commit(ms) == {("tx", 0): 10, ("tx", 1): 4}


def test_offsets_are_committed_only_after_flush_and_include_dead_lettered_messages(bundle, synthetic_df):
    log = []
    prod, cons = FakeProducer(log), FakeConsumer([], log)
    svc = service(bundle, prod, cons)
    svc.handle_batch([msg(txn(synthetic_df, 0), 10), msg(b"garbage", 11)])
    assert log == ["flush", "commit"]
    assert cons.commits == [{("tx", 0): 12}]            # the poison message is committed too: no infinite re-delivery


def test_failed_flush_means_no_commit(bundle, synthetic_df):
    log = []
    prod, cons = FakeProducer(log), FakeConsumer([], log)
    prod.fail_flush = True
    with pytest.raises(RuntimeError):
        service(bundle, prod, cons).handle_batch([msg(txn(synthetic_df, 0), 0)])
    assert cons.commits == []                            # not committed -> will be re-delivered


def test_scoring_failure_falls_back_to_per_row_and_isolates_the_culprit(bundle, synthetic_df):
    df = synthetic_df.copy()
    df.loc[2, "Amount"] = 12345.0
    prod = FakeProducer()
    svc = service({**bundle, "pipeline": SpyPipeline(bundle["pipeline"], fail_on_amount=12345.0)}, prod)
    out = svc.process_batch([msg(txn(df, i), i) for i in range(6)])
    assert len(out.results) == 5 and out.n_dead_letters == 1
    assert prod.topic("dlq")[0]["reason"] == "scoring_error" and prod.topic("dlq")[0]["offset"] == 2


def test_if_every_row_fails_the_service_raises_instead_of_dead_lettering_everything(bundle, synthetic_df):
    svc = service({**bundle, "pipeline": SpyPipeline(bundle["pipeline"], fail_on_amount=float(synthetic_df.iloc[0]["Amount"]))})
    one = [msg(txn(synthetic_df, 0), 0)]
    with pytest.raises(RuntimeError, match="every row"):
        svc.process_batch(one)


# ── Redis features ───────────────────────────────────────────────────────────
def test_streaming_features_are_attached_and_see_earlier_transactions_of_the_card(bundle, synthetic_df):
    store = RedisFeatureStore(fakeredis.FakeRedis(), [60, 3600])
    svc = service(bundle, feature_store=store)
    ms = [msg({**txn(synthetic_df, i), "card_id": 1}, i) for i in range(3)]       # same card, 1 s apart
    out = svc.process_batch(ms)
    counts = [r["streaming_features"]["card_txn_count_60s"] for r in out.results]
    assert counts == [0, 1, 2]


class BrokenStore:
    calls = 0
    def update_and_get(self, events):
        BrokenStore.calls += 1
        raise ConnectionError("redis down")


def test_redis_outage_does_not_stop_scoring_and_is_retried_later_not_every_batch(bundle, synthetic_df):
    BrokenStore.calls = 0
    svc = service(bundle, feature_store=BrokenStore(), feature_retry_s=60)
    for k in range(3):
        out = svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(5)])
        assert len(out.results) == 5 and "streaming_features" not in out.results[0]
    assert BrokenStore.calls == 1 and svc.metrics["feature_errors"] == 1          # backed off after the first failure


# ── SHAP off the hot path ────────────────────────────────────────────────────
class SlowExplainer:
    def __init__(self):
        self.release, self.calls = threading.Event(), 0

    def explain_transaction(self, frame):
        self.release.wait(5)
        self.calls += 1
        return {"top_features": {"V14": -1.0}}


def test_scoring_does_not_wait_for_shap_and_explanations_arrive_later(bundle, synthetic_df):
    prod, slow = FakeProducer(), SlowExplainer()
    worker = ExplanationWorker(slow, bundle["pipeline"], prod, "expl", max_queue=10)
    worker.start()
    svc = service({**bundle, "decision": {"threshold": 0.0, "high_probability": 0.9}}, prod, explainer_worker=worker)
    t0 = time.perf_counter()
    out = svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(5)])
    assert time.perf_counter() - t0 < 1.0 and slow.calls == 0                      # returned while SHAP is still blocked
    assert all(a["explanation_pending"] for a in prod.topic("alerts"))
    slow.release.set()
    worker.stop(drain_timeout_s=5)
    expl = prod.topic("expl")
    assert len(expl) == 5 and {e["transaction_id"] for e in expl} == {f"t{i}" for i in range(5)}
    assert out.n_alerts == 5


def test_full_explanation_queue_drops_instead_of_blocking(bundle, synthetic_df):
    prod, slow = FakeProducer(), SlowExplainer()
    worker = ExplanationWorker(slow, bundle["pipeline"], prod, "expl", max_queue=1)
    worker.start()
    svc = service({**bundle, "decision": {"threshold": 0.0, "high_probability": 0.9}}, prod, explainer_worker=worker)
    t0 = time.perf_counter()
    svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(20)])
    assert time.perf_counter() - t0 < 2.0 and worker.dropped >= 15
    assert len(prod.topic("alerts")) == 20                                         # every alert still went out
    slow.release.set(); worker.stop()


def test_explanation_failure_is_counted_not_raised(bundle, synthetic_df):
    class Boom:
        def explain_transaction(self, frame):
            raise ValueError("shap broke")
    prod = FakeProducer()
    worker = ExplanationWorker(Boom(), bundle["pipeline"], prod, "expl")
    worker.start()
    svc = service({**bundle, "decision": {"threshold": 0.0, "high_probability": 0.9}}, prod, explainer_worker=worker)
    assert svc.process_batch([msg(txn(synthetic_df, 0), 0)]).n_alerts == 1
    worker.stop()
    assert worker.failed == 1


# ── the loop and graceful shutdown ───────────────────────────────────────────
def test_run_commits_every_batch_and_shuts_down_cleanly(bundle, synthetic_df):
    stop, log = threading.Event(), []
    batches = [[msg(txn(synthetic_df, i), i + 10 * b) for i in range(3)] for b in range(3)]
    prod, cons = FakeProducer(log), FakeConsumer(batches, log, stop_after=4, stop=stop)
    service(bundle, prod, cons).run(stop)
    assert len(cons.commits) == 3 and cons.closed
    assert log.count("flush") >= 4                                                   # one per batch + the final flush


def test_signal_during_a_batch_still_processes_and_commits_that_batch(bundle, synthetic_df):
    stop = threading.Event()
    cons = FakeConsumer([[msg(txn(synthetic_df, i), i) for i in range(4)]], stop_after=1, stop=stop)  # stop is set while polling
    service(bundle, FakeProducer(), cons).run(stop)
    assert cons.commits == [{("tx", 0): 4}] and cons.closed


def test_stopping_never_hangs_even_if_shap_is_stuck_and_the_queue_is_full(bundle, synthetic_df):
    prod, slow = FakeProducer(), SlowExplainer()                 # explainer blocks for up to 5 s
    worker = ExplanationWorker(slow, bundle["pipeline"], prod, "expl", max_queue=1)
    worker.start()
    svc = service({**bundle, "decision": {"threshold": 0.0, "high_probability": 0.9}}, prod, explainer_worker=worker)
    svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(5)])      # one in flight, one queued, rest dropped
    t0 = time.perf_counter()
    worker.stop(drain_timeout_s=0.5)
    assert time.perf_counter() - t0 < 2.0
    slow.release.set()


def test_service_validates_once_per_batch(bundle, synthetic_df, monkeypatch):
    import src.scoring as scoring_mod
    import src.streaming.service as service_mod
    calls = []
    real = scoring_mod.enforce_schema
    monkeypatch.setattr(service_mod, "enforce_schema", lambda d: (calls.append(1), real(d))[1])
    monkeypatch.setattr(scoring_mod, "enforce_schema", lambda d: (calls.append(1), real(d))[1])
    service(bundle).process_batch([msg(txn(synthetic_df, i), i) for i in range(20)])
    assert len(calls) == 1                                   # was 2 (validate + score) before the fix


def test_worker_reports_time_spent_per_explanation(bundle, synthetic_df):
    prod = FakeProducer()
    slow = SlowExplainer(); slow.release.set()
    worker = ExplanationWorker(slow, bundle["pipeline"], prod, "expl")
    worker.start()
    svc = service({**bundle, "decision": {"threshold": 0.0, "high_probability": 0.9}}, prod, explainer_worker=worker)
    svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(3)])
    worker.stop(drain_timeout_s=5)
    st = worker.stats()
    assert st["done"] == 3 and st["dropped"] == 0 and st["failed"] == 0
    assert st["mean_explain_ms"] >= 0 and st["max_explain_ms"] >= st["mean_explain_ms"]


def test_timing_breakdown_accumulates_for_each_phase(bundle, synthetic_df):
    prod, cons = FakeProducer(), FakeConsumer([])
    svc = service(bundle, prod, cons)
    assert set(svc.timing) == {"poll_s", "process_s", "score_s", "features_s", "emit_s", "monitor_s", "reload_s",
                               "flush_s", "commit_s"}
    assert sum(svc.timing.values()) == 0
    svc.handle_batch([msg(txn(synthetic_df, i), i) for i in range(10)])
    assert svc.timing["process_s"] > 0 and svc.timing["flush_s"] >= 0 and svc.timing["commit_s"] >= 0
    parts = svc.timing["score_s"] + svc.timing["features_s"] + svc.timing["emit_s"] + svc.timing["monitor_s"]
    assert parts == pytest.approx(svc.timing["process_s"], rel=0.02)          # the three parts add up to process_s
    stop = threading.Event()
    svc2 = service(bundle, FakeProducer(), FakeConsumer([[msg(txn(synthetic_df, 0), 0)]], stop_after=2, stop=stop))
    svc2.run(stop)
    assert svc2.timing["poll_s"] > 0


# ── Phase 6: liveness heartbeat ─────────────────────────────────────────────
class _IdleConsumer:
    def __init__(self, stop, polls):
        self.stop, self.polls, self.seen = stop, polls, 0
    def poll_batch(self, n, timeout):
        self.seen += 1
        if self.seen >= self.polls:
            self.stop.set()
        return []
    def close(self):
        pass


def test_the_poll_loop_leaves_a_heartbeat_even_when_there_is_no_traffic(bundle):
    import threading
    import time as _time
    stop = threading.Event()
    svc = FraudScoringService(bundle, _IdleConsumer(stop, 3), FakeProducer(), TOPICS)
    assert svc.last_poll_at is None and svc.last_batch_at is None
    t0 = _time.time()
    svc.run(stop)
    assert t0 <= svc.last_poll_at <= _time.time() and svc.last_batch_at is None        # alive, but nothing to score


def test_finishing_a_batch_records_when(bundle, synthetic_df):
    import time as _time
    svc = FraudScoringService(bundle, None, FakeProducer(), TOPICS)
    t0 = _time.time()
    svc.process_batch([msg(txn(synthetic_df, i), i) for i in range(3)])
    assert t0 <= svc.last_batch_at <= _time.time()
