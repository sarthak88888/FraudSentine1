"""
src/streaming/kafka_io.py
-------------------------
Thin adapters over confluent-kafka (librdkafka) implementing the small interface that
service.py expects. Kept deliberately tiny: no business logic lives here.
NOTE: written against the confluent-kafka documentation and NOT yet run against a real
broker in the environment where this was authored; see the verification steps in the docs.
"""

import logging
import os
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

from confluent_kafka import Consumer, KafkaError, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, NewTopic

from src.streaming.service import RawMessage

logger = logging.getLogger(__name__)


def make_admin(bootstrap: str) -> AdminClient:
    return AdminClient({"bootstrap.servers": bootstrap})


def ensure_topics(admin, topic_names: Sequence[str], partitions: int = 1, replication: int = 1,
                  timeout_s: float = 15.0) -> None:
    """
    Create any missing topics. Kafka only auto-creates a topic when something PRODUCES to it,
    so a consumer that starts first would see "Unknown topic". Creating them explicitly at
    startup removes that ordering dependency. Already-existing topics are fine.
    """
    futures = admin.create_topics([NewTopic(t, num_partitions=partitions, replication_factor=replication)
                                   for t in topic_names])
    for topic, fut in futures.items():
        try:
            fut.result(timeout_s)
            logger.info("Created topic '%s'", topic)
        except TimeoutError as exc:
            raise RuntimeError(
                "Timed out creating Kafka topics: the broker is not reachable. Check that Kafka is running "
                "(docker ps), is ready (give it ~20 s after starting), and that streaming.bootstrap_servers / "
                "KAFKA_BOOTSTRAP_SERVERS is correct.") from exc
        except KafkaException as exc:
            if exc.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
                raise


def bootstrap_servers(config: dict) -> str:
    """Env var wins over config, so the same code works on the host and inside Docker."""
    return os.environ.get("KAFKA_BOOTSTRAP_SERVERS", config["streaming"]["bootstrap_servers"])


class KafkaConsumerAdapter:
    def __init__(self, bootstrap: str, group_id: str, topic: str, auto_offset_reset: str = "earliest", client=None):
        self._c = client or Consumer({
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "enable.auto.commit": False,            # we commit explicitly, after processing
            "auto.offset.reset": auto_offset_reset,
        })
        self._c.subscribe([topic])
        self._last_warning = 0.0

    def poll_batch(self, max_messages: int, timeout_s: float) -> List[RawMessage]:
        """Up to max_messages, waiting at most timeout_s: this is the micro-batch."""
        out = []
        for m in self._c.consume(num_messages=max_messages, timeout=timeout_s):
            err = m.error()
            if err is not None:
                if err.code() == KafkaError._PARTITION_EOF:
                    continue
                if err.fatal():                      # the client is unusable: stop (nothing was committed)
                    raise KafkaException(err)
                # Anything else (e.g. topic not created yet) is transient: warn, back off, keep polling.
                if time.time() - self._last_warning > 10:
                    self._last_warning = time.time()
                    logger.warning("Kafka reported a transient error and will retry: %s", err)
                time.sleep(0.5)
                continue
            out.append(RawMessage(m.topic(), m.partition(), m.offset(), m.value(), m.key()))
        return out

    def commit(self, offsets: Dict[Tuple[str, int], int]) -> None:
        self._c.commit(offsets=[TopicPartition(t, p, o) for (t, p), o in offsets.items()], asynchronous=False)

    def close(self) -> None:
        self._c.close()


class KafkaProducerAdapter:
    def __init__(self, bootstrap: str, linger_ms: int = 5):
        self._p = Producer({"bootstrap.servers": bootstrap, "linger.ms": linger_ms, "acks": "all"})
        self._failures: List[str] = []
        self._lock = threading.Lock()

    def _on_delivery(self, err, msg) -> None:
        if err is not None:
            with self._lock:
                self._failures.append(f"{msg.topic()}: {err}")

    def send(self, topic: str, value: bytes, key: Optional[bytes] = None) -> None:
        while True:
            try:
                self._p.produce(topic, value=value, key=key, on_delivery=self._on_delivery)
                break
            except BufferError:                      # local queue full: let librdkafka drain, then retry
                self._p.poll(0.1)
        self._p.poll(0)                              # serve delivery callbacks

    def flush(self, timeout_s: float = 10.0) -> None:
        remaining = self._p.flush(timeout_s)
        with self._lock:
            failures, self._failures = self._failures, []
        if remaining or failures:
            raise RuntimeError(f"Kafka delivery problem: {remaining} undelivered, failures={failures[:3]}")

    def close(self) -> None:
        self.flush()
