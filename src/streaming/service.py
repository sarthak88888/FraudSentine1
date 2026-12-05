"""
src/streaming/service.py
------------------------
Micro-batch fraud scoring service. Kafka-agnostic: it talks to a tiny consumer/producer
interface (see kafka_io.py for the real one; tests use in-memory fakes), so all the
logic below can be tested without a broker.

Per batch:  parse -> validate -> score ALL valid rows in ONE DataFrame -> decide ->
            (optional) Redis features -> send alerts / dead letters -> flush -> commit offsets.

Delivery semantics: AT-LEAST-ONCE. Offsets are committed only after alerts and dead
letters are flushed to Kafka. A crash between flush and commit re-delivers the batch, so
alert consumers must de-duplicate on transaction_id (Redis updates are idempotent).

Model hot reload (Phase 5): at the START of every batch the service asks its ModelWatcher whether a
new, verified model file has been published. One batch is always scored, decided and explained with
ONE model; the swap happens between batches. A broken file never gets this far (the watcher probes it).
"""

import base64
import json
import logging
import queue
import threading
import time
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

from src.schema import SchemaError, enforce_schema
from src.scoring import decide, score_frame, to_model_input

logger = logging.getLogger(__name__)


@dataclass
class RawMessage:
    """A Kafka message, independent of the client library."""
    topic: str
    partition: int
    offset: int
    value: bytes
    key: Optional[bytes] = None


class ConsumerLike(Protocol):
    def poll_batch(self, max_messages: int, timeout_s: float) -> List[RawMessage]: ...
    def commit(self, offsets: Dict[Tuple[str, int], int]) -> None: ...
    def close(self) -> None: ...


class ProducerLike(Protocol):
    def send(self, topic: str, value: bytes, key: Optional[bytes] = None) -> None: ...
    def flush(self, timeout_s: float = 10.0) -> None: ...      # raises if anything was not delivered


def offsets_to_commit(msgs: List[RawMessage]) -> Dict[Tuple[str, int], int]:
    """Kafka commits the NEXT offset to read: highest processed offset + 1, per partition."""
    out: Dict[Tuple[str, int], int] = {}
    for m in msgs:
        k = (m.topic, m.partition)
        out[k] = max(out.get(k, -1), m.offset + 1)
    return out


def dead_letter(msg: RawMessage, reason: str, error: str) -> bytes:
    """Lossless envelope: the original bytes are kept (base64) with where they came from and why."""
    return json.dumps({
        "reason": reason, "error": error, "failed_at": time.time(),
        "source_topic": msg.topic, "partition": msg.partition, "offset": msg.offset,
        "key": msg.key.decode("utf-8", "replace") if msg.key else None,
        "payload_b64": base64.b64encode(msg.value or b"").decode("ascii"),
    }).encode("utf-8")


class ExplanationWorker:
    """
    SHAP explanations for ALERTED transactions only, computed on a background thread.

    Trade-off: scoring (milliseconds) never waits for SHAP (much slower), so alerts go out
    immediately with "explanation_pending": true and the explanation follows on a separate
    topic, keyed by transaction_id. The queue is bounded: if SHAP cannot keep up, new
    explanations are DROPPED (and counted) rather than delaying fraud decisions.
    It is a thread, not a process, so it still shares the CPU/GIL with scoring; how much that
    costs is measured by scripts/load_test.py, not assumed.
    """

    def __init__(self, explainer, pipeline, producer: ProducerLike, topic: str, max_queue: int = 100):
        self.explainer, self.pipeline, self.producer, self.topic = explainer, pipeline, producer, topic
        self.q: "queue.Queue" = queue.Queue(maxsize=max_queue)
        self.submitted = self.dropped = self.done = self.failed = 0
        self.busy_s = self.max_s = 0.0                    # time spent inside SHAP (total / slowest single call)
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="shap-worker", daemon=True)
        self._wanted = self._started = False
        self._abandon = threading.Event()                  # set when stop() gives up on the rest of the queue

    @property
    def enabled(self) -> bool:
        return self.explainer is not None

    def start(self) -> None:
        self._wanted = True
        self._ensure_thread()

    def _ensure_thread(self) -> None:
        if self._wanted and self.enabled and not self._started:
            self._started = True
            self._thread.start()

    def update(self, explainer, pipeline) -> None:
        """A new model was loaded. Items already queued keep the explainer/pipeline they were
        submitted with (they were scored by the OLD model); new submissions use the new ones."""
        self.explainer, self.pipeline = explainer, pipeline
        self._ensure_thread()

    def submit(self, transaction_id: str, frame, proba: float, model_version=None) -> bool:
        """Non-blocking. Returns False if disabled or dropped because the queue is full."""
        if not self.enabled:
            return False
        try:
            self.q.put_nowait((transaction_id, frame, proba, self.explainer, self.pipeline, model_version))
            self.submitted += 1
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _loop(self) -> None:
        while True:
            if self._abandon.is_set():                    # stop() gave up: finish nothing more, leave the queue
                return
            try:
                txn_id, frame, proba, explainer, pipeline, version = self.q.get(timeout=0.2)
            except queue.Empty:
                if self._stopping.is_set():              # asked to stop and nothing left to do
                    return
                continue
            t0 = time.perf_counter()
            try:
                expl = explainer.explain_transaction(to_model_input(pipeline, frame))
                self.producer.send(self.topic, json.dumps(
                    {"transaction_id": txn_id, "fraud_probability": proba, "model_version": version,
                     "explanation": expl}).encode("utf-8"),
                    key=txn_id.encode("utf-8"))
                self.done += 1
            except Exception as exc:                      # an explanation failure must never hurt scoring
                self.failed += 1
                logger.warning("Explanation failed for %s: %s", txn_id, exc)
            finally:
                spent = time.perf_counter() - t0
                self.busy_s += spent
                self.max_s = max(self.max_s, spent)

    def stats(self) -> Dict[str, float]:
        n = self.done + self.failed
        return {"submitted": self.submitted, "dropped": self.dropped, "done": self.done, "failed": self.failed,
                "mean_explain_ms": round(1000 * self.busy_s / n, 2) if n else 0.0,
                "max_explain_ms": round(1000 * self.max_s, 2)}

    def stop(self, drain_timeout_s: float = 5.0) -> None:
        """Finish queued explanations if they complete within the timeout, then give up.
        Never blocks longer than the timeout, even if SHAP is stuck (the thread is a daemon)."""
        self._stopping.set()
        if self._thread.is_alive():
            self._thread.join(timeout=drain_timeout_s)
            if self._thread.is_alive():
                self._abandon.set()                       # the thread leaves after the item it is explaining right now
                if self.q.qsize() > 0:
                    logger.warning("Explanation worker still busy after %.1fs; abandoning %d queued explanation(s).",
                                   drain_timeout_s, self.q.qsize())


@dataclass
class BatchResult:
    results: List[Dict[str, Any]] = field(default_factory=list)
    n_messages: int = 0
    n_alerts: int = 0
    n_dead_letters: int = 0
    seconds: float = 0.0


class FraudScoringService:
    def __init__(self, bundle: Dict[str, Any], consumer: Optional[ConsumerLike], producer: ProducerLike,
                 topics: Dict[str, str], feature_store=None, explainer_worker: Optional[ExplanationWorker] = None,
                 batch_size: int = 100, poll_timeout_s: float = 0.5, feature_retry_s: float = 10.0,
                 watcher=None, monitor=None, use_stream_labels: bool = False):
        self.pipeline, self.calibrator, self.decision = bundle["pipeline"], bundle["calibrator"], bundle["decision"]
        self.model_version = bundle.get("metadata", {}).get("model_version")
        self.watcher, self.monitor, self.use_stream_labels = watcher, monitor, use_stream_labels
        self.last_batch_at: Optional[float] = None         # wall-clock time the last batch finished
        self.last_poll_at: Optional[float] = None          # wall-clock time of the last pass through the poll loop (liveness)
        self.consumer, self.producer, self.topics = consumer, producer, topics
        self.features, self.explainer = feature_store, explainer_worker
        self.batch_size, self.poll_timeout_s, self.feature_retry_s = batch_size, poll_timeout_s, feature_retry_s
        self._features_ok_after = 0.0
        self.metrics = {"batches": 0, "messages": 0, "scored": 0, "alerts": 0, "dead_letters": 0, "feature_errors": 0,
                        "model_reloads": 0, "monitor_errors": 0}
        self.on_batch = None            # optional hook(BatchResult), used by the load test
        # Where the consumer's time goes (seconds, cumulative). poll_s includes waiting for messages.
        # process_s = score_s (parse + validate + score) + features_s (Redis) + emit_s (decide + alerts + dead letters)
        # process_s = score_s + features_s + emit_s + monitor_s (drift bookkeeping). reload_s (checking for and
        # applying a new model) happens before the batch clock starts and is reported separately.
        self.timing = {"poll_s": 0.0, "process_s": 0.0, "score_s": 0.0, "features_s": 0.0, "emit_s": 0.0,
                       "monitor_s": 0.0, "reload_s": 0.0, "flush_s": 0.0, "commit_s": 0.0}

    # ── model hot reload ─────────────────────────────────────────────────────
    def apply_bundle(self, bundle: Dict[str, Any]) -> None:
        """Switch to a new (already verified) bundle. Call between batches only."""
        version = bundle.get("metadata", {}).get("model_version")
        if self.monitor is not None:
            if bundle.get("reference") is not None:
                self.monitor.set_reference(bundle["reference"], version)      # also empties the window
            else:
                logger.warning("New model has no drift reference: monitoring keeps the previous one.")
        if self.explainer is not None:
            self.explainer.update(bundle.get("explainer"), bundle["pipeline"])
        self.pipeline, self.calibrator, self.decision = bundle["pipeline"], bundle["calibrator"], bundle["decision"]
        old, self.model_version = self.model_version, version
        self.metrics["model_reloads"] += 1
        logger.info("Model switched: version %s -> %s (threshold %.4f)", old, version, self.decision["threshold"])

    def maybe_reload(self) -> bool:
        if self.watcher is None:
            return False
        t0 = time.perf_counter()
        try:
            new = self.watcher.poll()
            if new is not None:
                self.apply_bundle(new)
        except Exception:                                  # reloading must never stop scoring
            logger.exception("Model reload failed; continuing with the current model.")
            new = None
        self.timing["reload_s"] += time.perf_counter() - t0
        return new is not None

    # ── one micro-batch ──────────────────────────────────────────────────────
    def process_batch(self, msgs: List[RawMessage]) -> BatchResult:
        self.maybe_reload()                                  # the swap point: never in the middle of a batch
        t0 = time.perf_counter()
        dead: List[Tuple[RawMessage, str, str]] = []

        # 1. parse
        parsed: List[Tuple[RawMessage, Dict[str, Any]]] = []
        for m in msgs:
            try:
                rec = json.loads(m.value)
                if not isinstance(rec, dict) or "transaction_id" not in rec or not isinstance(rec.get("features"), dict):
                    raise ValueError("expected a JSON object with 'transaction_id' and a 'features' object")
                parsed.append((m, rec))
            except Exception as exc:
                dead.append((m, "malformed_message", str(exc)))

        # 2. validate features; 3. score all valid rows as ONE DataFrame
        good, frame = self._validate(parsed, dead)
        probas = self._score(good, frame, dead) if good else []
        scored_at = time.time()
        t_scored = time.perf_counter()

        # 4. streaming features (optional; must never stop scoring)
        stream_feats = self._stream_features(good, frame)
        t_features = time.perf_counter()

        # 5. decide + emit
        out = BatchResult(n_messages=len(msgs))
        kept: List[int] = []                                  # rows that were scored (for the drift monitor)
        for i, ((m, rec), p) in enumerate(zip(good, probas)):
            if p is None:                                     # failed in per-row fallback (already dead-lettered)
                continue
            is_alert, risk = decide(float(p), self.decision)
            result = {
                "transaction_id": rec["transaction_id"], "card_id": rec.get("card_id"),
                "timestamp": rec.get("timestamp"), "scored_at": scored_at,
                "fraud_probability": round(float(p), 6), "is_fraud": is_alert, "risk_level": risk,
                "ground_truth": rec.get("ground_truth"), "model_version": self.model_version,
            }
            if stream_feats is not None:
                result["streaming_features"] = stream_feats[i]
            out.results.append(result)
            kept.append(i)
            if is_alert:
                out.n_alerts += 1
                queued = self.explainer.submit(rec["transaction_id"], frame.iloc[[i]], float(p), self.model_version) if self.explainer else False
                alert = {**result, "explanation_pending": queued}
                self.producer.send(self.topics["alerts"], json.dumps(alert).encode("utf-8"),
                                   key=str(rec.get("card_id", rec["transaction_id"])).encode("utf-8"))
        for m, reason, err in dead:
            self.producer.send(self.topics["dead_letter"], dead_letter(m, reason, err), key=m.key)
        out.n_dead_letters = len(dead)
        t_emitted = time.perf_counter()

        # 6. drift bookkeeping (after the alerts are out; a monitoring problem never affects a decision)
        self._observe(good, frame, probas, kept)
        t_end = time.perf_counter()

        out.seconds = t_end - t0
        self.last_batch_at = time.time()
        self.timing["score_s"] += t_scored - t0
        self.timing["features_s"] += t_features - t_scored
        self.timing["emit_s"] += t_emitted - t_features
        self.timing["monitor_s"] += t_end - t_emitted
        self.metrics["batches"] += 1
        self.metrics["messages"] += len(msgs)
        self.metrics["scored"] += len(out.results)
        self.metrics["alerts"] += out.n_alerts
        self.metrics["dead_letters"] += len(dead)
        if self.on_batch:
            self.on_batch(out)
        return out

    def _observe(self, good, frame, probas, kept: List[int]) -> None:
        if self.monitor is None or not kept:
            return
        try:
            ids = [good[i][1]["transaction_id"] for i in kept]
            labels = None
            if self.use_stream_labels:                         # SIMULATION: the producer attaches the true label
                labels = [float(good[i][1]["ground_truth"]) if good[i][1].get("ground_truth") in (0, 1) else math.nan
                          for i in kept]
            self.monitor.observe(ids, frame.iloc[kept], [float(probas[i]) for i in kept], labels)
            self.monitor.maybe_check()
        except Exception:
            self.metrics["monitor_errors"] += 1
            logger.exception("Drift monitoring failed for this batch (scoring is unaffected).")

    def _validate(self, parsed, dead):
        """Fast path: validate the whole batch at once. If any row is bad, validate row by row
        so one poison message cannot take its neighbours down with it."""
        if not parsed:
            return [], None
        try:
            return parsed, enforce_schema([rec["features"] for _, rec in parsed])
        except SchemaError:
            good = []
            for m, rec in parsed:
                try:
                    enforce_schema(rec["features"])
                    good.append((m, rec))
                except SchemaError as exc:
                    dead.append((m, "invalid_features", str(exc)))
            return good, (enforce_schema([rec["features"] for _, rec in good]) if good else None)

    def _score(self, good, frame, dead):
        try:
            return list(score_frame(self.pipeline, frame, self.calibrator, validated=True))
        except Exception as exc:
            # Batch scoring failed unexpectedly: isolate the offending rows one by one.
            logger.error("Batch scoring failed (%s); falling back to per-row scoring.", exc)
            probas, failures = [], 0
            for i, (m, _) in enumerate(good):
                try:
                    probas.append(float(score_frame(self.pipeline, frame.iloc[[i]], self.calibrator, validated=True)[0]))
                except Exception as row_exc:
                    probas.append(None)
                    failures += 1
                    dead.append((m, "scoring_error", str(row_exc)))
            if failures == len(good):                       # every row fails = the model is broken, not the data
                raise RuntimeError("Scoring failed for every row in the batch; refusing to dead-letter everything.") from exc
            return probas

    def _stream_features(self, good, frame):
        if self.features is None or not good or time.time() < self._features_ok_after:
            return None
        try:
            events = [(rec.get("card_id", "unknown"), rec["transaction_id"],
                       float(rec.get("timestamp") or time.time()), float(frame["Amount"].iloc[i]))
                      for i, (_, rec) in enumerate(good)]
            return self.features.update_and_get(events)
        except Exception as exc:                            # Redis down/slow: score without features, retry later
            self.metrics["feature_errors"] += 1
            self._features_ok_after = time.time() + self.feature_retry_s
            logger.warning("Streaming features unavailable (%s); retrying in %.0fs.", exc, self.feature_retry_s)
            return None

    # ── the loop ─────────────────────────────────────────────────────────────
    def handle_batch(self, msgs: List[RawMessage]) -> BatchResult:
        result = self.process_batch(msgs)
        t0 = time.perf_counter()
        self.producer.flush()                               # alerts + dead letters are in Kafka ...
        t1 = time.perf_counter()
        self.consumer.commit(offsets_to_commit(msgs))       # ... only now do we move the offset
        t2 = time.perf_counter()
        self.timing["process_s"] += result.seconds
        self.timing["flush_s"] += t1 - t0
        self.timing["commit_s"] += t2 - t1
        return result

    def run(self, stop: threading.Event) -> None:
        """Poll -> process -> flush -> commit until `stop` is set. The current batch always
        finishes (and is committed) before shutdown."""
        if self.explainer:
            self.explainer.start()
        logger.info("Service started: batch_size=%d, poll_timeout=%.2fs", self.batch_size, self.poll_timeout_s)
        try:
            while not stop.is_set():
                self.last_poll_at = time.time()                  # a heartbeat even when no traffic arrives
                t_poll = time.perf_counter()
                msgs = self.consumer.poll_batch(self.batch_size, self.poll_timeout_s)
                self.timing["poll_s"] += time.perf_counter() - t_poll
                if msgs:
                    r = self.handle_batch(msgs)
                    if self.metrics["batches"] % 20 == 0:
                        logger.info("batch=%d msgs=%d alerts=%d dead=%d %.1fms | totals %s",
                                    self.metrics["batches"], r.n_messages, r.n_alerts, r.n_dead_letters,
                                    r.seconds * 1000, self.metrics)
        finally:
            logger.info("Shutting down: %s | time spent (s): %s", self.metrics,
                        {k: round(v, 2) for k, v in self.timing.items()})
            if self.explainer:
                self.explainer.stop()
            try:
                self.producer.flush()
            finally:
                self.consumer.close()
