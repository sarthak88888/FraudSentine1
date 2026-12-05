"""
src/monitoring/model_store.py
-----------------------------
How a new model version reaches a running service without a restart and without ever serving a
broken model.

  publish_bundle  writes models/versions/v{N}.joblib, VERIFIES it (loads it back and scores a probe
                  row), copies it next to the served file and swaps it in with one atomic os.replace.
                  On Windows os.replace raises PermissionError while another process has the target
                  open, so the swap is retried for a few seconds.
  ModelWatcher    used by the API and the consumer. poll() is cheap (a throttled os.stat). When the
                  served file changed it loads it, probes it, and returns the new bundle; otherwise None.
                  Anything wrong (corrupt, half-written, wrong schema, a probe that fails) means None:
                  the caller keeps serving the model it already has.

The MLflow registry says which version SHOULD be the champion; this file is how that decision is
deployed. See registry.py.
"""

import logging
import os
import shutil
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from src.schema import FEATURE_COLUMNS
from src.scoring import decide, load_bundle, score_frame, to_model_input, write_bundle

logger = logging.getLogger(__name__)

Signature = Tuple[int, int, int]


class BundleProbeError(Exception):
    """A bundle loaded but does not behave like a usable model."""


def probe_bundle(bundle: Dict[str, Any]) -> None:
    """
    Run one all-zero transaction through everything a service will use: pipeline, calibrator,
    decision rule and (if present) the SHAP explainer. Raises BundleProbeError on any problem.
    Cheap enough (tens of ms) to run on every load.
    """
    row = {c: 0.0 for c in FEATURE_COLUMNS}
    try:
        p = float(score_frame(bundle["pipeline"], row, bundle["calibrator"])[0])
        if not 0.0 <= p <= 1.0:                             # NaN and inf fail this comparison too
            raise BundleProbeError(f"probe score {p} is not a probability")
        d = bundle["decision"]
        for key in ("threshold", "high_probability"):
            if not np.isfinite(float(d[key])):
                raise BundleProbeError(f"decision['{key}'] is not finite")
        decide(p, d)
        if bundle.get("explainer") is not None:
            out = bundle["explainer"].explain_transaction(to_model_input(bundle["pipeline"], row))
            if not np.isfinite(out["model_score"]):
                raise BundleProbeError("explainer returned a non-finite score")
    except BundleProbeError:
        raise
    except Exception as exc:                                # anything else is also "not usable"
        raise BundleProbeError(f"{type(exc).__name__}: {exc}") from exc


def publish_bundle(bundle: Dict[str, Any], champion_path: str, version: int, versions_dir: Optional[str] = None,
                   retries: int = 20, delay_s: float = 0.25,
                   replace: Callable[[str, str], None] = os.replace,
                   sleep: Callable[[float], None] = time.sleep) -> str:
    """
    Make `bundle` the served model. Returns the path of the archived copy (versions/v{version}.joblib).
    The served file is replaced atomically, and only after the new file was loaded back and probed;
    if anything fails the served file is untouched and the temporary file is removed.
    """
    versions_dir = versions_dir or os.path.join(os.path.dirname(champion_path) or ".", "versions")
    bundle = {**bundle, "metadata": {**bundle.get("metadata", {}), "model_version": int(version)}}
    archived = os.path.join(versions_dir, f"v{int(version)}.joblib")
    tmp = champion_path + ".tmp"
    write_bundle(bundle, archived)
    try:
        shutil.copy2(archived, tmp)
        probe_bundle(load_bundle(tmp))                      # verify the exact bytes that will be served
        last: Optional[Exception] = None
        for attempt in range(retries):
            try:
                replace(tmp, champion_path)
                logger.info("Published model v%d -> %s", version, champion_path)
                return archived
            except PermissionError as exc:                  # Windows: target is open in another process
                last = exc
                logger.warning("Swap blocked (attempt %d/%d): %s", attempt + 1, retries, exc)
                sleep(delay_s)
        raise PermissionError(f"could not replace {champion_path} after {retries} attempts: {last}")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


class ModelWatcher:
    """
    Detects a new version of the served model file and hands back a verified bundle.

    prime(path signature) is taken at construction, so the model a service loaded at start-up is not
    "reloaded". A file's identity is (mtime_ns, size, inode): replacing the file with os.replace changes
    the inode even if size and timestamp happen to match.
      * locked / unreadable (OSError)  -> not remembered, retried on the next poll
      * corrupt or unusable            -> remembered, NOT retried until the file changes again
    """

    def __init__(self, path: str, check_interval_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic,
                 loader: Callable[[str], Dict[str, Any]] = load_bundle, prime: bool = True):
        self.path, self.interval, self.clock, self.loader = path, float(check_interval_s), clock, loader
        self._last_check = -float("inf")
        self._current: Optional[Signature] = self._signature() if prime else None
        self._rejected: Optional[Signature] = None
        self.loaded_count = self.rejected_count = 0
        self.last_error: Optional[str] = None

    def _signature(self) -> Optional[Signature]:
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def poll(self, force: bool = False) -> Optional[Dict[str, Any]]:
        now = self.clock()
        if not force and now - self._last_check < self.interval:
            return None
        self._last_check = now
        sig = self._signature()
        if sig is None or sig == self._current or sig == self._rejected:
            return None
        try:
            bundle = self.loader(self.path)
        except OSError as exc:                              # locked or vanished: try again next time
            self.last_error = f"unreadable, will retry: {exc}"
            logger.warning("Model file %s %s", self.path, self.last_error)
            return None
        except Exception as exc:                            # corrupt / wrong schema: do not loop on it
            return self._reject(sig, f"cannot load: {type(exc).__name__}: {exc}")
        try:
            probe_bundle(bundle)
        except BundleProbeError as exc:
            return self._reject(sig, f"failed the probe: {exc}")
        self._current, self._rejected, self.last_error = sig, None, None
        self.loaded_count += 1
        logger.info("New model detected: version %s", bundle["metadata"].get("model_version"))
        return bundle

    def _reject(self, sig: Signature, why: str) -> None:
        self._rejected, self.last_error = sig, why
        self.rejected_count += 1
        logger.error("Rejected new model file %s (%s). Still serving the previous model.", self.path, why)
        return None
