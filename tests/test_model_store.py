import os

import numpy as np
import pytest

from src.monitoring.model_store import BundleProbeError, ModelWatcher, probe_bundle, publish_bundle
from src.scoring import load_bundle, make_bundle, write_bundle

DECISION = {"threshold": 0.5, "high_probability": 0.9}


class BrokenExplainer:                 # module-level so it can be pickled into a bundle
    def explain_transaction(self, _):
        raise RuntimeError("explainer is broken")


class NanExplainer:
    def explain_transaction(self, _):
        return {"model_score": float("nan")}


class OutOfRangePipeline:
    def predict_proba(self, X):
        return np.full((len(X), 2), 1.5)


class NanPipeline:                     # picklable stand-in whose scores are not probabilities
    def predict_proba(self, X):
        return np.full((len(X), 2), np.nan)


def make(det, version=1, **kw):
    return make_bundle(det.pipeline, kw.pop("decision", DECISION), {"model_version": version}, **kw)


@pytest.fixture()
def det(trained):
    return trained[0]


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


# ── probe_bundle ─────────────────────────────────────────────────────────────
def test_probe_accepts_a_good_bundle(det):
    probe_bundle(make(det))


@pytest.mark.parametrize("bad", [
    lambda b: b.update(pipeline=NanPipeline()),
    lambda b: b.update(pipeline=OutOfRangePipeline()),
    lambda b: b.update(decision={"threshold": "0.5", "high_probability": "0.9"}),     # float() accepts, decide() cannot
    lambda b: b.update(decision={"threshold": float("nan"), "high_probability": 0.9}),
    lambda b: b.update(decision={"threshold": 0.5}),
    lambda b: b.update(explainer=BrokenExplainer()),
    lambda b: b.update(explainer=NanExplainer()),
    lambda b: b.update(calibrator={"method": "isotonic", "model": None}),
])
def test_probe_rejects_unusable_bundles(det, bad):
    b = make(det)
    bad(b)
    with pytest.raises(BundleProbeError):
        probe_bundle(b)


# ── publish_bundle ───────────────────────────────────────────────────────────
def test_publish_writes_the_archive_and_the_served_file_and_stamps_the_version(det, tmp_path):
    champ = str(tmp_path / "model_bundle.joblib")
    archived = publish_bundle(make(det, version=0), champ, 7)
    assert archived == str(tmp_path / "versions" / "v7.joblib") and os.path.exists(archived)
    assert load_bundle(champ)["metadata"]["model_version"] == 7
    assert load_bundle(archived)["metadata"]["model_version"] == 7
    assert not os.path.exists(champ + ".tmp")


def test_publish_replaces_an_existing_champion(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    publish_bundle(make(det), champ, 2)
    assert load_bundle(champ)["metadata"]["model_version"] == 2
    assert sorted(os.listdir(tmp_path / "versions")) == ["v1.joblib", "v2.joblib"]


def test_publish_retries_while_the_target_is_locked_then_succeeds(det, tmp_path):
    champ, sleeps, calls = str(tmp_path / "m.joblib"), [], {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise PermissionError("[WinError 5] Access is denied")
        os.replace(src, dst)

    publish_bundle(make(det), champ, 1, replace=flaky, sleep=sleeps.append, delay_s=0.1)
    assert calls["n"] == 4 and sleeps == [0.1, 0.1, 0.1]
    assert load_bundle(champ)["metadata"]["model_version"] == 1


def test_publish_gives_up_after_the_retries_and_leaves_the_old_model_untouched(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    before = open(champ, "rb").read()

    def always_locked(src, dst):
        raise PermissionError("locked")

    with pytest.raises(PermissionError, match="after 5 attempts"):
        publish_bundle(make(det), champ, 2, retries=5, replace=always_locked, sleep=lambda s: None)
    assert open(champ, "rb").read() == before and not os.path.exists(champ + ".tmp")


def test_publish_refuses_a_broken_bundle_and_keeps_the_served_model(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    before = open(champ, "rb").read()
    with pytest.raises(BundleProbeError):
        publish_bundle(make(det, explainer=BrokenExplainer()), champ, 2)
    assert open(champ, "rb").read() == before and not os.path.exists(champ + ".tmp")


def test_publish_does_not_mutate_the_callers_bundle(det, tmp_path):
    b = make(det, version=0)
    publish_bundle(b, str(tmp_path / "m.joblib"), 9)
    assert b["metadata"]["model_version"] == 0


def test_publish_with_an_explicit_versions_dir(det, tmp_path):
    publish_bundle(make(det), str(tmp_path / "m.joblib"), 3, versions_dir=str(tmp_path / "archive"))
    assert os.path.exists(tmp_path / "archive" / "v3.joblib")


# ── ModelWatcher ─────────────────────────────────────────────────────────────
def test_a_primed_watcher_does_not_reload_the_model_that_is_already_loaded(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    assert w.poll() is None and w.loaded_count == 0


def test_an_unprimed_watcher_loads_the_current_file(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    b = ModelWatcher(champ, 0, prime=False).poll()
    assert b["metadata"]["model_version"] == 1


def test_watcher_returns_a_new_verified_bundle_after_a_publish_and_only_once(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    publish_bundle(make(det), champ, 2)
    b = w.poll()
    assert b["metadata"]["model_version"] == 2 and w.loaded_count == 1
    assert w.poll() is None                                       # the same file is not announced twice


def test_polling_is_throttled_by_the_interval_unless_forced(det, tmp_path):
    champ, clock = str(tmp_path / "m.joblib"), Clock()
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 5.0, clock=clock)
    publish_bundle(make(det), champ, 2)
    assert w.poll()["metadata"]["model_version"] == 2            # the first poll is always allowed
    publish_bundle(make(det), champ, 3)
    clock.t = 1.0
    assert w.poll() is None                                       # 1 s < 5 s: not even looked at
    assert w.poll(force=True)["metadata"]["model_version"] == 3
    publish_bundle(make(det), champ, 4)
    clock.t = 6.5
    assert w.poll()["metadata"]["model_version"] == 4             # interval passed


def test_a_corrupt_file_is_rejected_once_and_not_retried_in_a_loop(det, tmp_path):
    champ, calls = str(tmp_path / "m.joblib"), []
    publish_bundle(make(det), champ, 1)

    def counting_loader(path):
        calls.append(path)
        return load_bundle(path)

    w = ModelWatcher(champ, 0, loader=counting_loader)
    with open(champ, "wb") as f:
        f.write(b"this is not a joblib file")
    assert w.poll() is None and w.rejected_count == 1 and "cannot load" in w.last_error
    assert w.poll() is None and w.poll() is None
    assert len(calls) == 1                                         # remembered: no reload attempt per poll
    publish_bundle(make(det), champ, 2)                            # a good file later is picked up
    assert w.poll()["metadata"]["model_version"] == 2 and w.last_error is None


def test_a_file_that_fails_the_probe_is_rejected(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    write_bundle(make(det, version=2, explainer=BrokenExplainer()), champ)       # bypasses publish's own check
    assert w.poll() is None and w.rejected_count == 1 and "failed the probe" in w.last_error


def test_a_locked_file_is_retried_on_the_next_poll_not_remembered(det, tmp_path):
    champ, state = str(tmp_path / "m.joblib"), {"locked": True}
    publish_bundle(make(det), champ, 1)

    def loader(path):
        if state["locked"]:
            raise PermissionError("[WinError 32] used by another process")
        return load_bundle(path)

    w = ModelWatcher(champ, 0, loader=loader)
    publish_bundle(make(det), champ, 2)
    assert w.poll() is None and w.rejected_count == 0 and "will retry" in w.last_error
    state["locked"] = False
    assert w.poll()["metadata"]["model_version"] == 2


def test_a_missing_file_is_not_an_error_and_is_picked_up_when_it_appears(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    w = ModelWatcher(champ, 0)
    assert w.poll() is None
    publish_bundle(make(det), champ, 1)
    assert w.poll()["metadata"]["model_version"] == 1


def test_replacing_the_file_with_identical_size_and_mtime_is_still_detected_by_inode(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    st = os.stat(champ)
    other = str(tmp_path / "other.joblib")
    publish_bundle(make(det), other, 2)
    assert os.path.getsize(other) == st.st_size                    # v1 and v2 differ by one digit only
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(other, champ)
    b = w.poll()
    assert b is not None and b["metadata"]["model_version"] == 2


def test_watcher_counts_are_tracked(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    publish_bundle(make(det), champ, 2); w.poll()
    open(champ, "wb").write(b"junk"); w.poll()
    assert (w.loaded_count, w.rejected_count) == (1, 1)


def test_an_in_place_rewrite_with_a_different_size_is_detected_even_if_the_mtime_is_restored(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    st = os.stat(champ)
    other = str(tmp_path / "other.joblib")
    publish_bundle(make(det, version=2, decision={"threshold": 0.123456789, "high_probability": 0.9,
                                                   "note": "x" * 500}), other, 2)
    with open(other, "rb") as src, open(champ, "r+b") as dst:               # same inode, bigger file
        dst.truncate(0); dst.write(src.read())
    os.utime(champ, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert os.stat(champ).st_ino == st.st_ino and os.stat(champ).st_size != st.st_size
    assert w.poll()["metadata"]["model_version"] == 2


def test_an_in_place_rewrite_with_the_same_size_and_inode_is_detected_by_the_mtime(det, tmp_path):
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    w = ModelWatcher(champ, 0)
    st = os.stat(champ)
    other = str(tmp_path / "other.joblib")
    publish_bundle(make(det), other, 2)
    assert os.path.getsize(other) == st.st_size
    with open(other, "rb") as src, open(champ, "r+b") as dst:
        dst.write(src.read())
    os.utime(champ, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    assert os.stat(champ).st_ino == st.st_ino and os.stat(champ).st_size == st.st_size
    assert w.poll()["metadata"]["model_version"] == 2


def test_after_a_good_load_an_earlier_rejection_is_forgotten(det, tmp_path):
    """Contrived on purpose (a real file never returns to an old signature): the same signature that was
    rejected must be tried again once the file behind it is good."""
    champ = str(tmp_path / "m.joblib")
    publish_bundle(make(det), champ, 1)
    sigs, ok = iter([(1, 1, 1), (2, 2, 2), (1, 1, 1)]), {"good": False}
    w = ModelWatcher(champ, 0, loader=lambda p: load_bundle(p) if ok["good"] else (_ for _ in ()).throw(ValueError("bad")))
    w._signature = lambda: next(sigs)
    assert w.poll() is None and w.rejected_count == 1          # signature (1,1,1) rejected
    ok["good"] = True
    assert w.poll() is not None                                # (2,2,2) loads fine
    assert w.poll() is not None                                # (1,1,1) is judged afresh, not remembered as bad
