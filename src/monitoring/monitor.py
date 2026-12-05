"""
src/monitoring/monitor.py
-------------------------
Runs drift.evaluate_window on a live stream.

  observe(ids, X, scores, labels)   called by the streaming service for every scored micro-batch.
                                    Keeps the LAST `window_rows` rows (a ring buffer).
  observe_labels({id: label})       outcomes that arrive later (chargebacks). Rows that already left
                                    the window are ignored.
  maybe_check()                     called by the service once per batch; cheap. When a check is due
                                    it runs in a background thread so the stream never waits for it.
  check_now()                       the same check, synchronously (tests, demo).
  set_reference(ref, version)       a new model was loaded: new reference, EMPTY window (rows scored by
                                    the old model must not be judged against the new reference).

A check writes reports/drift/drift_<ts>_<n>.json (+ latest.json). If it says "retrain" and the
cooldown has passed, the labelled rows of the window are saved to data/live/recent_labeled_<ts>.csv
and on_trigger(csv_path, report) is called (the launcher starts retraining in a SEPARATE process). A
failing launcher never breaks the stream. Without labels (the normal production case until
chargebacks arrive) the retraining gate will refuse to run; the drift report is still written.
"""

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.monitoring.drift import DriftConfig, evaluate_window
from src.schema import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def check_window_settings(cfg: DriftConfig, window_rows: int) -> None:
    """Fail loudly at start-up if the minimum rows for a check exceed the window: the ring holds at most `window_rows`,
    so no check would ever run and drift monitoring would be silently dead."""
    if cfg.min_window_rows > window_rows:
        raise ValueError(f"monitoring.min_window_rows ({cfg.min_window_rows}) is larger than window_rows ({window_rows}): "
                         f"no check could ever run")


class DriftMonitor:
    def __init__(self, reference: Dict[str, Any], cfg: DriftConfig, window_rows: int = 5000,
                 check_interval_s: float = 300.0, reports_dir: str = "reports/drift",
                 live_dir: str = "data/live", on_trigger: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
                 cooldown_s: float = 3600.0, clock: Callable[[], float] = time.monotonic,
                 background: bool = True, model_version: Optional[int] = None):
        self.cfg, self.window_rows, self.interval = cfg, int(window_rows), float(check_interval_s)
        self.reports_dir, self.live_dir = reports_dir, live_dir
        self.on_trigger, self.cooldown_s, self.clock, self.background = on_trigger, float(cooldown_s), clock, background
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._checking = False
        self._last_check = clock()                       # the first check is due one interval after start
        self._last_launch: Optional[float] = None
        self._file_counter = 0
        self.checks_run = self.retrains_launched = 0
        self.last_report: Optional[Dict[str, Any]] = None
        self.set_reference(reference, model_version)

    # ── window ────────────────────────────────────────────────────────────────
    def set_reference(self, reference: Dict[str, Any], model_version: Optional[int] = None) -> None:
        with self._lock:
            self.reference, self.model_version = reference, model_version
            n = self.window_rows
            self._X = np.zeros((n, len(FEATURE_COLUMNS)))
            self._scores = np.zeros(n)
            self._labels = np.full(n, np.nan)
            self._ids = np.empty(n, dtype=object)
            self._pos: Dict[str, int] = {}               # id -> ring slot, for late labels
            self._next = 0                               # next slot to write
            self._count = 0                              # rows currently held (<= window_rows)
            self._last_check = self.clock()

    @property
    def rows_in_window(self) -> int:
        return self._count

    def observe(self, ids: Sequence[str], X, scores: Sequence[float], labels: Optional[Sequence[float]] = None) -> None:
        X = X[FEATURE_COLUMNS].to_numpy(float) if isinstance(X, pd.DataFrame) else np.asarray(X, float)
        scores = np.asarray(scores, float)
        n = len(X)
        ids = list(ids)
        lab = np.full(n, np.nan) if labels is None else np.asarray(labels, float)
        if not (len(ids) == len(scores) == len(lab) == n):
            raise ValueError("ids, X, scores and labels must have the same length")
        if n == 0:
            return
        if n > self.window_rows:                         # only the newest rows of a huge batch can matter
            ids, X, scores, lab = ids[-self.window_rows:], X[-self.window_rows:], scores[-self.window_rows:], lab[-self.window_rows:]
            n = self.window_rows
        with self._lock:
            slots = (self._next + np.arange(n)) % self.window_rows
            for slot in slots:                           # forget the ids that are about to be overwritten
                old = self._ids[slot]
                if old is not None and self._pos.get(old) == slot:
                    del self._pos[old]
            self._X[slots], self._scores[slots], self._labels[slots] = X, scores, lab
            for slot, i in zip(slots, ids):
                self._ids[slot] = i
                self._pos[i] = int(slot)
            self._next = int((self._next + n) % self.window_rows)
            self._count = min(self.window_rows, self._count + n)

    def observe_labels(self, labels: Dict[str, float]) -> int:
        """Attach late outcomes. Returns how many were matched to a row still in the window."""
        matched = 0
        with self._lock:
            for i, y in labels.items():
                slot = self._pos.get(i)
                if slot is not None:
                    self._labels[slot] = float(y)
                    matched += 1
        return matched

    def snapshot(self) -> Dict[str, Any]:
        """A COPY of the window in arrival order (oldest first)."""
        with self._lock:
            if self._count < self.window_rows:
                order = np.arange(self._count)
            else:
                order = (self._next + np.arange(self.window_rows)) % self.window_rows
            return {"ids": list(self._ids[order]), "X": self._X[order].copy(),
                    "scores": self._scores[order].copy(), "labels": self._labels[order].copy()}

    # ── checks ────────────────────────────────────────────────────────────────
    def maybe_check(self) -> bool:
        """Start a check if one is due. Returns True if one was started (or run, when not background)."""
        with self._lock:
            due = (self.clock() - self._last_check >= self.interval and self._count >= self.cfg.min_window_rows
                   and not self._checking)
            if not due:
                return False
            self._checking = True
            self._last_check = self.clock()
        if self.background:
            thread = threading.Thread(target=self._run, name="drift-check", daemon=True)
            try:
                thread.start()
            except RuntimeError:                         # the machine is out of threads or memory: skip THIS check
                logger.exception("Could not start the drift-check thread; will try again at the next check.")
                with self._lock:
                    self._checking = False
                return False
            self._thread = thread                        # remembered only once it is really running
        else:
            self._run()
        return True

    def wait(self, timeout: Optional[float] = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _run(self) -> None:
        try:
            self.check_now()
        except Exception:                                # a monitoring bug must never stop the stream
            logger.exception("Drift check failed")
        finally:
            with self._lock:
                self._checking = False

    def check_now(self) -> Dict[str, Any]:
        snap = self.snapshot()
        with self._lock:
            reference, version = self.reference, self.model_version
        X = pd.DataFrame(snap["X"], columns=FEATURE_COLUMNS)
        report = evaluate_window(reference, X, snap["scores"], snap["labels"], self.cfg)
        report["model_version"] = version
        if not report["evaluated"]:
            report["action"] = "not_evaluated"
            return report
        self.checks_run += 1
        report["action"] = "none"
        if report["trigger_retrain"]:
            report["action"] = self._launch(snap, report)
        report["report_file"] = self._write_report(report)
        self.last_report = report
        logger.info("Drift check: drift=%s degraded=%s action=%s", report["drift_detected"],
                    report["performance_degraded"], report["action"])
        return report

    def _launch(self, snap: Dict[str, Any], report: Dict[str, Any]) -> str:
        now = self.clock()
        if self.on_trigger is None:
            return "no_callback"
        if self._last_launch is not None and now - self._last_launch < self.cooldown_s:
            return "cooldown"
        previous, self._last_launch = self._last_launch, now   # the cooldown starts even if the launch fails (no retry storm)
        try:
            path = self._dump_labeled(snap)
            if self.on_trigger(path, report) is False:         # the launcher declined (e.g. a retraining is already running)
                self._last_launch = previous                   # ... so nothing was started and no cooldown is spent
                return "skipped_busy"
        except Exception:
            logger.exception("Could not launch retraining")
            return "launch_failed"
        self.retrains_launched += 1
        return "retraining_launched"

    # ── files ─────────────────────────────────────────────────────────────────
    def _stamp(self) -> str:
        self._file_counter += 1
        return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{self._file_counter:04d}"

    def _dump_labeled(self, snap: Dict[str, Any]) -> str:
        known = ~np.isnan(snap["labels"])
        df = pd.DataFrame(snap["X"][known], columns=FEATURE_COLUMNS)
        df.insert(0, "id", np.asarray(snap["ids"], dtype=object)[known])
        df["score"] = snap["scores"][known]
        df["label"] = snap["labels"][known].astype(int)
        os.makedirs(self.live_dir, exist_ok=True)
        path = os.path.join(self.live_dir, f"recent_labeled_{self._stamp()}.csv")
        df.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        return path

    def _write_report(self, report: Dict[str, Any]) -> str:
        os.makedirs(self.reports_dir, exist_ok=True)
        path = os.path.join(self.reports_dir, f"drift_{self._stamp()}.json")
        for target in (path, os.path.join(self.reports_dir, "latest.json")):
            with open(target + ".tmp", "w") as f:
                json.dump(report, f, indent=2, default=float)
            os.replace(target + ".tmp", target)
        return path
