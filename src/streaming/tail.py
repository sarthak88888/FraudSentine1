"""
Print messages from a topic so you can SEE alerts / explanations / dead letters.
  python -m src.streaming.tail --topic fraud_alerts --max 5
  python -m src.streaming.tail --topic transactions_dlq --max 10
Uses a throw-away consumer group and reads from the beginning; never commits.
"""

import argparse
import json
import time
import uuid

from confluent_kafka import Consumer

from src.config import load_config
from src.streaming.kafka_io import bootstrap_servers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--wait", type=float, default=10.0, help="stop after this many seconds without messages")
    a = ap.parse_args()
    c = Consumer({"bootstrap.servers": bootstrap_servers(load_config()), "group.id": f"tail-{uuid.uuid4().hex[:8]}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    c.subscribe([a.topic])
    n, last = 0, time.time()
    while n < a.max and time.time() - last < a.wait:
        m = c.poll(1.0)
        if m is None or m.error():
            continue
        last, n = time.time(), n + 1
        try:
            text = json.dumps(json.loads(m.value()), indent=1)[:1200]
        except Exception:
            text = repr(m.value()[:300])
        print(f"--- {a.topic} partition={m.partition()} offset={m.offset()}\n{text}")
    c.close()
    print(f"({n} message(s) shown)")


if __name__ == "__main__":
    main()
