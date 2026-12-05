"""
src/streaming/features.py
-------------------------
Online per-card "velocity" features kept in Redis: how many transactions, and how much
money, this card has seen in the last N seconds (before the current transaction).

Data structure: one sorted set per card. Score = event timestamp, member = "txn_id|amount".
  * Old entries are trimmed on every write and the key has a TTL, so memory stays bounded.
  * Re-adding the same member just overwrites it, and the current txn_id is excluded
    when reading, so Kafka re-delivery (at-least-once) does not double count.
  * Reads happen BEFORE the current transaction is added (no self-leakage), and commands
    are pipelined in order, so two transactions of one card in the same micro-batch see
    each other correctly.
Assumes event time is roughly ordered (true for this replay).
"""

from typing import Dict, List, Sequence, Tuple

# (card_id, transaction_id, event_timestamp_seconds, amount)
Event = Tuple[object, str, float, float]


class RedisFeatureStore:
    def __init__(self, client, windows: Sequence[int] = (60, 3600), key_prefix: str = "card"):
        self.r = client
        self.windows = sorted(windows)
        self.max_window = self.windows[-1]
        self.prefix = key_prefix

    def feature_names(self) -> List[str]:
        return [n for w in self.windows for n in (f"card_txn_count_{w}s", f"card_amount_sum_{w}s")]

    def update_and_get(self, events: Sequence[Event]) -> List[Dict[str, float]]:
        """Features for each event (history only), then record the events. One Redis round trip."""
        pipe = self.r.pipeline(transaction=False)
        for card, txn_id, ts, amount in events:
            key = f"{self.prefix}:{card}:txns"
            pipe.zremrangebyscore(key, "-inf", ts - self.max_window)           # trim expired
            pipe.zrangebyscore(key, ts - self.max_window, ts, withscores=True)  # history
            pipe.zadd(key, {f"{txn_id}|{amount}": ts})                         # record this txn
            pipe.expire(key, int(self.max_window * 2))
        results = pipe.execute()

        out = []
        for i, (card, txn_id, ts, amount) in enumerate(events):
            history = []
            for member, score in results[4 * i + 1]:
                member = member.decode() if isinstance(member, bytes) else member
                prev_id, prev_amount = member.rsplit("|", 1)
                if prev_id != txn_id:                                           # ignore itself (re-delivery)
                    history.append((score, float(prev_amount)))
            feats = {}
            for w in self.windows:
                inside = [a for s, a in history if s >= ts - w]
                feats[f"card_txn_count_{w}s"] = len(inside)
                feats[f"card_amount_sum_{w}s"] = round(sum(inside), 2)
            out.append(feats)
        return out
