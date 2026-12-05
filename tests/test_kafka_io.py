"""Adapter behaviour with a fake confluent-kafka client (no broker needed)."""
import pytest
from confluent_kafka import KafkaError, KafkaException

from src.streaming import kafka_io


class FakeErr:
    def __init__(self, code, fatal=False):
        self._code, self._fatal = code, fatal
    def code(self): return self._code
    def fatal(self): return self._fatal
    def __str__(self): return f"err {self._code}"


class FakeMsg:
    def __init__(self, error=None, offset=0):
        self._e, self._o = error, offset
    def error(self): return self._e
    def topic(self): return "tx"
    def partition(self): return 0
    def offset(self): return self._o
    def value(self): return b"{}"
    def key(self): return b"k"


class FakeConfluentConsumer:
    next_batch = []
    committed = []
    def __init__(self, conf): self.conf = conf
    def subscribe(self, topics): self.topics = topics
    def consume(self, num_messages, timeout): return list(FakeConfluentConsumer.next_batch)
    def commit(self, offsets, asynchronous): FakeConfluentConsumer.committed.append((offsets, asynchronous))
    def close(self): pass


@pytest.fixture()
def adapter(monkeypatch):
    monkeypatch.setattr(kafka_io, "Consumer", FakeConfluentConsumer)
    monkeypatch.setattr(kafka_io.time, "sleep", lambda s: None)
    FakeConfluentConsumer.committed = []
    return kafka_io.KafkaConsumerAdapter("b:9092", "g", "tx")


def test_auto_commit_is_off_so_offsets_move_only_when_we_say(adapter):
    assert adapter._c.conf["enable.auto.commit"] is False


def test_messages_are_converted_to_raw_messages(adapter):
    FakeConfluentConsumer.next_batch = [FakeMsg(offset=7)]
    m = adapter.poll_batch(10, 0.1)[0]
    assert (m.topic, m.partition, m.offset, m.value, m.key) == ("tx", 0, 7, b"{}", b"k")


def test_unknown_topic_error_is_not_fatal_and_does_not_crash(adapter):
    """The exact error from the first real run: consumer started before the topic existed."""
    FakeConfluentConsumer.next_batch = [FakeMsg(FakeErr(KafkaError.UNKNOWN_TOPIC_OR_PART)), FakeMsg(offset=3)]
    out = adapter.poll_batch(10, 0.1)
    assert [m.offset for m in out] == [3]                    # the error was skipped, the real message kept


def test_partition_eof_is_ignored(adapter):
    FakeConfluentConsumer.next_batch = [FakeMsg(FakeErr(KafkaError._PARTITION_EOF))]
    assert adapter.poll_batch(10, 0.1) == []


def test_fatal_error_still_raises(adapter):
    FakeConfluentConsumer.next_batch = [FakeMsg(FakeErr(KafkaError._FATAL, fatal=True))]
    with pytest.raises(KafkaException):
        adapter.poll_batch(10, 0.1)


def test_commit_is_synchronous_and_uses_next_offsets(adapter):
    adapter.commit({("tx", 0): 10, ("tx", 1): 4})
    offsets, asynchronous = FakeConfluentConsumer.committed[0]
    assert asynchronous is False and {(o.topic, o.partition): o.offset for o in offsets} == {("tx", 0): 10, ("tx", 1): 4}


class FakeFuture:
    def __init__(self, exc=None): self.exc = exc
    def result(self, timeout=None):
        if self.exc:
            raise self.exc


class FakeAdmin:
    def __init__(self, outcomes): self.outcomes, self.requested = outcomes, []
    def create_topics(self, new_topics):
        self.requested = [(t.topic, t.num_partitions, t.replication_factor) for t in new_topics]
        return {t.topic: FakeFuture(self.outcomes.get(t.topic)) for t in new_topics}


def test_ensure_topics_creates_and_tolerates_existing_topics():
    exists = KafkaException(KafkaError(KafkaError.TOPIC_ALREADY_EXISTS))
    admin = FakeAdmin({"b": exists})
    kafka_io.ensure_topics(admin, ["a", "b"], partitions=2, replication=1)
    assert admin.requested == [("a", 2, 1), ("b", 2, 1)]


def test_ensure_topics_raises_on_real_errors():
    denied = KafkaException(KafkaError(KafkaError.TOPIC_AUTHORIZATION_FAILED))
    with pytest.raises(KafkaException):
        kafka_io.ensure_topics(FakeAdmin({"a": denied}), ["a"])


def test_ensure_topics_explains_an_unreachable_broker_instead_of_a_bare_timeout():
    with pytest.raises(RuntimeError, match="not reachable"):
        kafka_io.ensure_topics(FakeAdmin({"a": TimeoutError()}), ["a"])
