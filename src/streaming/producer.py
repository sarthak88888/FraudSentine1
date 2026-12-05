"""
src/streaming/producer.py
-------------------------
Replays the Kaggle CSV as a live transaction stream.
  python -m src.streaming.producer --rate 200 --limit 5000
  python -m src.streaming.producer --rate 200 --limit 5000 --inject-bad 5     # also send 5 bad messages

Each message carries a SIMULATED card_id (the dataset has none; see cards.py) and the
current wall-clock time as its event timestamp. `ground_truth` is only there for evaluation.
"""

import argparse
import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

import pandas as pd

from src.config import load_config
from src.streaming.cards import assign_card_ids
from src.streaming.kafka_io import KafkaProducerAdapter, bootstrap_servers, ensure_topics, make_admin

logger = logging.getLogger(__name__)


def build_message(row: pd.Series, card_id: int, txn_id: str, ts: float) -> Dict[str, Any]:
    """One transaction event. All CSV columns except Class (incl. Time) are sent as features,
    like a real upstream system would; the scoring side selects what the model needs."""
    return {"transaction_id": txn_id, "card_id": int(card_id), "timestamp": ts,
            "features": row.drop("Class", errors="ignore").to_dict(), "ground_truth": int(row["Class"])}


BAD_MESSAGES = [
    b"this is not json",
    b'{"transaction_id": "bad_no_features"}',
    json.dumps({"transaction_id": "bad_missing_v1", "features": {"Amount": 10.0}}).encode(),
    json.dumps({"transaction_id": "bad_nonnumeric", "features": {f"V{i}": "x" for i in range(1, 29)} | {"Amount": 1}}).encode(),
]


def select_rows(df: pd.DataFrame, start_fraction: float = 0.0, limit: Optional[int] = None) -> pd.DataFrame:
    """Rows to replay, in Time order: skip the first `start_fraction` of them, then keep at most `limit`.
    start_fraction=0.8 replays roughly the latest 20% of the file, i.e. the period AFTER the one the model's drift
    reference was built from. (Replaying the file from the start sends the oldest rows first, which differ from that
    reference: measured 12-15 of 29 features flagged, so it is a drift scenario, not normal traffic.)"""
    if not 0.0 <= start_fraction < 1.0:
        raise ValueError(f"start_fraction must be in [0, 1), got {start_fraction}")
    df = df.sort_values("Time", kind="stable")
    df = df.iloc[int(len(df) * start_fraction):]
    return df.head(limit) if limit else df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--rate", type=float, default=100.0, help="messages per second; 0 = as fast as possible")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start-fraction", type=float, default=0.0,
                    help="skip this fraction of the file (by Time) first; 0.8 = replay about the latest 20%%, the normal-traffic case")
    ap.add_argument("--inject-bad", type=int, default=0, help="also send N malformed messages (to see the dead-letter topic)")
    a = ap.parse_args()

    config = load_config()
    cfg = config["streaming"]
    df = select_rows(pd.read_csv(a.csv or config["data"]["raw_path"]), a.start_fraction, a.limit)
    cards = assign_card_ids(len(df), cfg["n_cards"])
    bootstrap = bootstrap_servers(config)
    topic = cfg["topic_transactions"]
    ensure_topics(make_admin(bootstrap), [topic], cfg["topic_partitions"], cfg["topic_replication"])
    producer = KafkaProducerAdapter(bootstrap)
    logger.info("Sending %s transactions to '%s' at %s msg/s", f"{len(df):,}", topic, a.rate or "max")

    bad_every = max(1, len(df) // a.inject_bad) if a.inject_bad else 0
    t0 = time.time()
    for i, (_, row) in enumerate(df.iterrows()):
        txn_id = f"txn_{uuid.uuid4().hex[:12]}"
        producer.send(topic, json.dumps(build_message(row, cards[i], txn_id, time.time())).encode(), key=txn_id.encode())
        if bad_every and i % bad_every == 0:
            producer.send(topic, BAD_MESSAGES[(i // bad_every) % len(BAD_MESSAGES)])
        if a.rate:
            time.sleep(max(0.0, t0 + (i + 1) / a.rate - time.time()))       # pace against a fixed schedule
        if (i + 1) % 5000 == 0:
            producer.flush()
            logger.info("sent %s (%.0f msg/s)", f"{i + 1:,}", (i + 1) / (time.time() - t0))
    producer.flush()
    logger.info("Done: %s messages in %.1fs", f"{len(df):,}", time.time() - t0)


if __name__ == "__main__":
    main()
