"""
scripts/check_windows_replace.py
--------------------------------
Checks, on YOUR machine, the one thing that cannot be verified on Linux: swapping in a new model file while another
process still has the old one open.

    python -m scripts.check_windows_replace

On Windows, os.replace() onto a file that is open elsewhere fails with PermissionError (WinError 5 or 32). The API
and the consumer read the model file, so a swap can collide with them; publish_bundle() therefore retries for a few
seconds. This script holds the served file open for a moment (like a reader would), publishes a new version through the
real publish_bundle(), and reports how many attempts were blocked.

  Windows : expect blocked_attempts > 0 (the retries are what make the swap work) and exit code 0
  Linux/macOS : expect blocked_attempts == 0 (a rename over an open file is allowed) and exit code 0
Exit code 1 means the swap failed or the watcher did not pick the new model up.
"""

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.monitoring.model_store import ModelWatcher, publish_bundle
from src.scoring import load_bundle, make_bundle, write_bundle

DECISION = {"threshold": 0.5, "high_probability": 0.9}


class _Const:
    """A tiny picklable model that scores every row with the same probability."""
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def run(hold_s: float = 1.5, retries: int = 20, delay_s: float = 0.25) -> Dict[str, Any]:
    """Hold the served file open for `hold_s` seconds while publishing version 2 over it."""
    with tempfile.TemporaryDirectory() as folder:
        champ = os.path.join(folder, "model_bundle.joblib")
        write_bundle(make_bundle(_Const(0.1), DECISION, {"model_version": 1}), champ)
        watcher = ModelWatcher(champ, 0)
        counts = {"attempts": 0, "blocked": 0}

        def counting_replace(src: str, dst: str) -> None:
            counts["attempts"] += 1
            try:
                os.replace(src, dst)
            except PermissionError:
                counts["blocked"] += 1
                raise

        opened = threading.Event()

        def reader() -> None:
            with open(champ, "rb"):                      # an open handle, as the API or the consumer would have
                opened.set()
                time.sleep(hold_s)

        thread = threading.Thread(target=reader)
        thread.start()
        opened.wait(5)
        started = time.time()
        error: Optional[str] = None
        try:
            publish_bundle(make_bundle(_Const(0.9), DECISION, {}), champ, 2, replace=counting_replace,
                           retries=retries, delay_s=delay_s)
        except PermissionError as exc:
            error = str(exc)
        elapsed = time.time() - started
        thread.join()
        new = watcher.poll(force=True)
        return {"os": os.name, "replace_attempts": counts["attempts"], "blocked_attempts": counts["blocked"],
                "seconds": round(elapsed, 2), "error": error,
                "served_version": load_bundle(champ)["metadata"]["model_version"],
                "watcher_saw_version": new["metadata"]["model_version"] if new else None}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check the model swap while the old file is open (Windows file locking).")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds the old file stays open")
    a = ap.parse_args(argv)
    result = run(hold_s=a.hold)
    print(json.dumps(result, indent=2))
    ok = result["error"] is None and result["served_version"] == 2 and result["watcher_saw_version"] == 2
    expected = "blocked_attempts > 0 on Windows (retries made the swap work)" if os.name == "nt" else "blocked_attempts == 0 on this OS"
    print(("OK: " if ok else "FAILED: ") + f"served v{result['served_version']}, watcher saw v{result['watcher_saw_version']}; expected {expected}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
