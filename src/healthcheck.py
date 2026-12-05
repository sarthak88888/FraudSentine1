"""
src/healthcheck.py
------------------
What Docker (or any orchestrator) runs to ask "is this container healthy?". Exit code 0 = healthy, 1 = not.

  python -m src.healthcheck api       GET /health            -> 200 and a model loaded
  python -m src.healthcheck consumer  GET the metrics port   -> the poll loop ran within --max-age seconds

Why the consumer check reads the poll-loop heartbeat instead of just "does the port answer": the metrics server is a
separate thread, so it keeps answering even if the loop that reads Kafka is stuck. The heartbeat is updated on every
pass of the loop, with or without traffic, so a quiet consumer is healthy and a stuck one is not.
It uses only the standard library, so the image needs no extra tools (no curl).
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, Sequence, Tuple

POLL_METRIC = "fraudsentinel_consumer_last_poll_timestamp_seconds"


def _fetch(url: str, timeout: float) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:          # nosec: the URL is local config, not user input
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        return resp.read().decode("utf-8")


def check_api(url: str, timeout: float = 3.0, fetch: Callable[[str, float], str] = _fetch) -> Tuple[bool, str]:
    try:
        body = json.loads(fetch(url, timeout))
    except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
        return False, f"unreachable: {exc}"
    if body.get("status") != "healthy":
        return False, f"status is {body.get('status')!r}"
    if not body.get("model_loaded"):
        return False, "no model loaded"
    return True, f"healthy, model v{body.get('model_version')}"


def check_consumer(url: str, max_age_s: float = 60.0, timeout: float = 3.0, fetch: Callable[[str, float], str] = _fetch,
                   now: Callable[[], float] = time.time) -> Tuple[bool, str]:
    try:
        text = fetch(url, timeout)
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        return False, f"unreachable: {exc}"
    beat: Optional[float] = None
    for line in text.splitlines():
        if line.startswith(POLL_METRIC + " "):
            beat = float(line.split()[1])
    if beat is None:
        return False, f"{POLL_METRIC} not exposed"
    if beat == 0.0:
        return False, "the poll loop has not started yet"
    age = now() - beat
    if age > max_age_s:
        return False, f"poll loop stalled: last ran {age:.0f}s ago (limit {max_age_s:.0f}s)"
    return True, f"poll loop ran {age:.1f}s ago"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Container health check (exit 0 = healthy).")
    ap.add_argument("target", choices=("api", "consumer"))
    ap.add_argument("--url", help="default: http://localhost:8000/health (api) or http://localhost:8001/metrics (consumer)")
    ap.add_argument("--max-age", type=float, default=60.0, help="consumer: seconds the poll loop may be silent")
    a = ap.parse_args(argv)
    if a.target == "api":
        ok, why = check_api(a.url or "http://localhost:8000/health")
    else:
        ok, why = check_consumer(a.url or "http://localhost:8001/metrics", a.max_age)
    print(("healthy: " if ok else "UNHEALTHY: ") + why)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
