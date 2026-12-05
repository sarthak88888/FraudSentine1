import json
import os
import threading

import numpy as np
import pandas as pd
import pytest

import src.monitoring.monitor as monitor_mod
from src.monitoring.drift import DriftConfig
from src.monitoring.monitor import DriftMonitor, check_window_settings
from src.schema import FEATURE_COLUMNS
from tests.test_drift import degraded_window, make_reference, window

CFG = DriftConfig(bootstrap_resamples=50, min_window_rows=500)
SHIFT = {"V1": 1.5, "V2": -1.5, "V3": 1.5}


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t


@pytest.fixture(scope="module")
def ref():
    return make_reference(n=6000, seed=0)


def mk(ref, tmp_path, **kw):
    defaults = dict(cfg=CFG, window_rows=2000, check_interval_s=10.0, reports_dir=str(tmp_path / "rep"),
                    live_dir=str(tmp_path / "live"), background=False, model_version=1, clock=Clock())
    defaults.update(kw)
    return DriftMonitor(ref, **defaults)


def feed(m, n, seed, shift=None, labeled=True):
    X, s, y = window(n, seed, shift=shift)
    ids = [f"t{seed}-{i}" for i in range(n)]
    m.observe(ids, X, s, y if labeled else None)
    return ids, X, s, y


# ── the ring buffer ──────────────────────────────────────────────────────────
def test_window_keeps_the_newest_rows_in_arrival_order_after_wrapping(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=1000)
    a = feed(m, 700, 1)
    b = feed(m, 600, 2)                                  # 1300 rows seen, 1000 kept
    snap = m.snapshot()
    assert m.rows_in_window == 1000 and len(snap["ids"]) == 1000
    assert snap["ids"] == a[0][300:] + b[0]
    assert np.array_equal(snap["X"], np.vstack([a[1][FEATURE_COLUMNS].to_numpy()[300:], b[1][FEATURE_COLUMNS].to_numpy()]))
    assert np.array_equal(snap["scores"], np.concatenate([a[2][300:], b[2]]))
    assert np.array_equal(snap["labels"], np.concatenate([a[3][300:], b[3]]))


def test_partially_filled_window_returns_only_what_it_has(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=1000)
    ids = feed(m, 300, 1)[0]
    assert m.snapshot()["ids"] == ids and m.rows_in_window == 300


def test_a_batch_larger_than_the_window_keeps_its_tail(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=500)
    ids = feed(m, 800, 3)[0]
    assert m.snapshot()["ids"] == ids[300:]


def test_observe_accepts_arrays_and_dataframes_and_checks_lengths(ref, tmp_path):
    m = mk(ref, tmp_path)
    X, s, _ = window(50, 4)
    m.observe([f"a{i}" for i in range(50)], X.to_numpy(), s)
    m.observe([f"b{i}" for i in range(50)], X, s)
    assert m.rows_in_window == 100
    with pytest.raises(ValueError, match="same length"):
        m.observe(["x"], X, s)
    m.observe([], X.iloc[:0], s[:0])                      # an empty batch is a no-op
    assert m.rows_in_window == 100


def test_snapshot_is_a_copy(ref, tmp_path):
    m = mk(ref, tmp_path)
    feed(m, 100, 5)
    snap = m.snapshot()
    snap["X"][:] = 0
    snap["scores"][:] = -1
    assert not np.array_equal(m.snapshot()["X"], snap["X"]) and (m.snapshot()["scores"] >= 0).all()


# ── late labels ──────────────────────────────────────────────────────────────
def test_late_labels_are_joined_by_id_and_unknown_ids_ignored(ref, tmp_path):
    m = mk(ref, tmp_path)
    ids = feed(m, 100, 6, labeled=False)[0]
    assert np.isnan(m.snapshot()["labels"]).all()
    assert m.observe_labels({ids[3]: 1, ids[50]: 0, "never-seen": 1}) == 2
    lab = m.snapshot()["labels"]
    assert lab[3] == 1 and lab[50] == 0 and np.isnan(lab).sum() == 98


def test_labels_for_rows_that_left_the_window_are_ignored(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=500)
    old = feed(m, 500, 7, labeled=False)[0]
    feed(m, 500, 8, labeled=False)                       # the first 500 are gone
    assert m.observe_labels({old[0]: 1, old[499]: 1}) == 0
    assert np.isnan(m.snapshot()["labels"]).all()


def test_a_label_lands_on_the_right_row_after_the_ring_wrapped(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=500)
    feed(m, 400, 9, labeled=False)
    ids = feed(m, 300, 10, labeled=False)[0]             # wraps: slots 400..499 then 0..199
    assert m.observe_labels({ids[250]: 1}) == 1
    snap = m.snapshot()
    assert snap["labels"][snap["ids"].index(ids[250])] == 1 and np.nansum(snap["labels"]) == 1


# ── scheduling ───────────────────────────────────────────────────────────────
def test_no_check_before_the_interval_or_with_too_few_rows(ref, tmp_path):
    clock = Clock()
    m = mk(ref, tmp_path, clock=clock)
    feed(m, 1000, 11)
    clock.t = 5.0
    assert not m.maybe_check()                           # 5 s < 10 s
    clock.t = 10.0
    assert m.maybe_check() and m.checks_run == 1
    clock.t = 15.0
    assert not m.maybe_check()                           # the next one is due at 20 s
    clock.t = 20.0
    assert m.maybe_check()
    small = mk(ref, tmp_path / "s", clock=Clock())
    feed(small, 100, 12)
    small.clock.t = 100.0
    assert not small.maybe_check()                       # 100 rows < min_window_rows


def test_check_now_on_a_small_window_is_not_evaluated_and_writes_nothing(ref, tmp_path):
    m = mk(ref, tmp_path)
    feed(m, 100, 13)
    r = m.check_now()
    assert not r["evaluated"] and r["action"] == "not_evaluated" and m.checks_run == 0
    assert not os.path.exists(tmp_path / "rep")


# ── reports and triggering ───────────────────────────────────────────────────
def test_a_healthy_window_writes_a_report_and_does_not_trigger(ref, tmp_path):
    calls = []
    m = mk(ref, tmp_path, on_trigger=lambda p, r: calls.append(p))
    feed(m, 2000, 14)
    r = m.check_now()
    assert r["evaluated"] and not r["trigger_retrain"] and r["action"] == "none" and calls == []
    saved = json.load(open(r["report_file"]))
    assert saved["model_version"] == 1 and saved["action"] == "none" and saved["n_rows"] == 2000
    assert json.load(open(tmp_path / "rep" / "latest.json")) == saved
    assert not os.path.exists(tmp_path / "live")


def test_a_drifted_window_launches_retraining_once_with_the_labelled_rows(ref, tmp_path):
    calls = []
    m = mk(ref, tmp_path, on_trigger=lambda p, r: calls.append((p, r)))
    feed(m, 1500, 15, shift=SHIFT)
    feed(m, 500, 16, shift=SHIFT, labeled=False)
    r = m.check_now()
    assert r["drift_detected"] and r["action"] == "retraining_launched" and m.retrains_launched == 1
    (path, rep), = calls
    assert rep is r and os.path.dirname(path) == str(tmp_path / "live") and "recent_labeled_" in path
    df = pd.read_csv(path)
    assert list(df.columns) == ["id"] + FEATURE_COLUMNS + ["score", "label"]
    assert len(df) == 1500 and set(df["label"]) <= {0, 1}          # only the labelled rows
    assert df["id"].tolist() == m.snapshot()["ids"][:1500]          # in arrival order
    assert not [f for f in os.listdir(tmp_path / "live") if f.endswith(".tmp")]


def test_cooldown_blocks_a_second_launch_until_it_has_passed(ref, tmp_path):
    calls, clock = [], Clock()
    m = mk(ref, tmp_path, on_trigger=lambda p, r: calls.append(p), cooldown_s=3600, clock=clock)
    feed(m, 2000, 17, shift=SHIFT)
    assert m.check_now()["action"] == "retraining_launched"
    clock.t = 3599.0
    assert m.check_now()["action"] == "cooldown" and len(calls) == 1
    clock.t = 3600.0
    assert m.check_now()["action"] == "retraining_launched" and len(calls) == 2


def test_a_failing_launcher_does_not_raise_and_still_starts_the_cooldown(ref, tmp_path):
    n = {"calls": 0}

    def boom(p, r):
        n["calls"] += 1
        raise RuntimeError("cannot spawn")

    m = mk(ref, tmp_path, on_trigger=boom)
    feed(m, 2000, 18, shift=SHIFT)
    assert m.check_now()["action"] == "launch_failed" and m.retrains_launched == 0
    assert m.check_now()["action"] == "cooldown" and n["calls"] == 1


def test_without_a_callback_the_report_is_still_written(ref, tmp_path):
    m = mk(ref, tmp_path, on_trigger=None)
    feed(m, 2000, 19, shift=SHIFT)
    r = m.check_now()
    assert r["trigger_retrain"] and r["action"] == "no_callback" and os.path.exists(r["report_file"])


def test_performance_collapse_alone_triggers_retraining(ref, tmp_path):
    calls = []
    m = mk(ref, tmp_path, window_rows=20000, on_trigger=lambda p, r: calls.append(p))
    X, s, y = degraded_window(20000, 20)
    m.observe([f"d{i}" for i in range(20000)], X, s, y)
    r = m.check_now()
    assert r["performance_degraded"] and not r["drift_detected"] and r["action"] == "retraining_launched"


def test_two_reports_in_the_same_second_get_different_names(ref, tmp_path, monkeypatch):
    from datetime import datetime, timezone

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(monitor_mod, "datetime", Frozen)                # the clock cannot tick between the checks
    m = mk(ref, tmp_path)
    feed(m, 2000, 21)
    a, b = m.check_now()["report_file"], m.check_now()["report_file"]
    assert a != b and os.path.exists(a) and os.path.exists(b)


# ── a new model resets the window ────────────────────────────────────────────
def test_set_reference_empties_the_window_and_switches_reference_and_version(ref, tmp_path):
    m = mk(ref, tmp_path)
    feed(m, 2000, 22, shift=SHIFT)
    assert m.check_now()["drift_detected"]
    new_ref = make_reference(n=6000, seed=1)
    m.set_reference(new_ref, model_version=2)
    assert m.rows_in_window == 0 and m.snapshot()["ids"] == [] and m.model_version == 2
    assert m.observe_labels({"t22-0": 1}) == 0                      # old ids are forgotten too
    feed(m, 2000, 23)
    r = m.check_now()
    assert not r["drift_detected"] and r["model_version"] == 2


# ── background mode ──────────────────────────────────────────────────────────
def test_background_check_runs_in_a_thread_and_only_one_at_a_time(ref, tmp_path, monkeypatch):
    clock, gate, started = Clock(), threading.Event(), []
    real = monitor_mod.evaluate_window

    def slow(*a, **k):
        started.append(threading.current_thread().name)
        gate.wait(5)
        return real(*a, **k)

    monkeypatch.setattr(monitor_mod, "evaluate_window", slow)
    m = mk(ref, tmp_path, background=True, clock=clock)
    feed(m, 1000, 24)
    clock.t = 10.0
    assert m.maybe_check()
    clock.t = 25.0
    assert not m.maybe_check()                                       # one is still running
    gate.set()
    m.wait(10)
    assert started == ["drift-check"] and m.checks_run == 1
    clock.t = 40.0
    assert m.maybe_check()                                           # free again afterwards
    m.wait(10)
    assert m.checks_run == 2


def test_an_exception_inside_a_check_is_contained_and_the_flag_is_released(ref, tmp_path, monkeypatch):
    clock = Clock()
    m = mk(ref, tmp_path, clock=clock)
    feed(m, 1000, 25)
    monkeypatch.setattr(monitor_mod, "evaluate_window", lambda *a, **k: (_ for _ in ()).throw(ValueError("bug")))
    clock.t = 10.0
    assert m.maybe_check()                                           # does not raise
    clock.t = 20.0
    assert m.maybe_check()                                           # and the next one may start


def test_observing_while_a_check_runs_is_safe(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=1000)
    feed(m, 1000, 26)
    errors, stop = [], threading.Event()

    def writer():
        try:
            i = 0
            while not stop.is_set():
                X, s, y = window(100, 1000 + i)
                m.observe([f"w{i}-{j}" for j in range(100)], X, s, y)
                m.observe_labels({f"w{i}-0": 1})
                i += 1
        except Exception as exc:                                     # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(8):
            assert m.check_now()["evaluated"]
    finally:
        stop.set()
        t.join(5)
    assert errors == [] and m.rows_in_window == 1000


# ── input shapes ─────────────────────────────────────────────────────────────
def test_extra_and_reordered_dataframe_columns_are_put_in_schema_order(ref, tmp_path):
    m = mk(ref, tmp_path)
    X, s, _ = window(40, 30)
    messy = X[list(reversed(FEATURE_COLUMNS))].assign(Time=123.0, extra="x")
    m.observe([f"c{i}" for i in range(40)], messy, s)
    assert np.array_equal(m.snapshot()["X"], X[FEATURE_COLUMNS].to_numpy())


def test_a_repeated_id_labels_the_most_recent_row_with_that_id(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=100)
    X, s, _ = window(10, 31)
    m.observe(["dup"] + [f"a{i}" for i in range(9)], X, s)
    m.observe(["dup"], X.iloc[:1], s[:1])                              # the same id again (a retried transaction)
    assert m.observe_labels({"dup": 1}) == 1
    snap = m.snapshot()
    assert snap["ids"][-1] == "dup" and snap["labels"][-1] == 1 and np.isnan(snap["labels"][0])


def test_a_repeated_id_survives_the_older_copy_being_overwritten(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=5)
    X, s, _ = window(8, 32)
    m.observe(["dup", "a", "b", "c", "dup"], X.iloc[:5], s[:5])          # two copies; the newer is in slot 4
    m.observe(["x", "y"], X.iloc[5:7], s[5:7])                           # overwrites slots 0 ("dup", older) and 1
    assert m.observe_labels({"dup": 1}) == 1                             # the newer copy is still reachable
    assert m.snapshot()["labels"][list(m.snapshot()["ids"]).index("dup")] == 1


def test_the_check_schedule_restarts_when_the_reference_changes(ref, tmp_path):
    clock = Clock()
    m = mk(ref, tmp_path, clock=clock)
    clock.t = 1000.0
    m.set_reference(make_reference(n=6000, seed=2), 2)
    feed(m, 1000, 33)
    clock.t = 1005.0
    assert not m.maybe_check()                                           # only 5 s since the reload
    clock.t = 1010.0
    assert m.maybe_check()


def test_ids_dropped_from_an_oversized_batch_cannot_be_labelled_onto_other_rows(ref, tmp_path):
    m = mk(ref, tmp_path, window_rows=500)
    ids = feed(m, 800, 34, labeled=False)[0]
    assert m.observe_labels({ids[0]: 1, ids[299]: 1}) == 0                # dropped head of the batch
    assert np.isnan(m.snapshot()["labels"]).all()
    assert m.observe_labels({ids[300]: 1}) == 1 and np.nansum(m.snapshot()["labels"]) == 1


def test_last_report_and_counters_are_exposed(ref, tmp_path):
    m = mk(ref, tmp_path)
    assert m.last_report is None
    feed(m, 2000, 35)
    r = m.check_now()
    assert m.last_report is r and m.checks_run == 1


# ── resource exhaustion (seen on a real Windows machine: "can't start new thread") ───────────────
def test_a_failed_thread_start_skips_that_check_and_leaves_the_monitor_usable(ref, tmp_path, monkeypatch, caplog):
    clock = Clock()
    m = mk(ref, tmp_path, background=True, clock=clock)
    feed(m, 1000, 40)
    real_start = threading.Thread.start

    def broken(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", broken)
    clock.t = 10.0
    with caplog.at_level("ERROR"):
        assert m.maybe_check() is False                                  # no exception, no check
    assert "Could not start the drift-check thread" in caplog.text
    assert m.checks_run == 0 and m._checking is False and m._thread is None
    m.wait(1)                                                            # used to raise "cannot join thread before it is started"
    monkeypatch.setattr(threading.Thread, "start", real_start)
    clock.t = 25.0
    assert m.maybe_check() is True                                       # the next check works
    m.wait(10)
    assert m.checks_run == 1


def test_wait_without_any_check_is_harmless(ref, tmp_path):
    mk(ref, tmp_path, background=True).wait(1)


# ── a launcher may decline: then no cooldown is spent ────────────────────────────────────────────
def test_a_declined_launch_does_not_spend_the_cooldown_or_count_as_a_launch(ref, tmp_path):
    answers, clock = iter([False, "proc"]), Clock()
    m = mk(ref, tmp_path, on_trigger=lambda p, r: next(answers), cooldown_s=3600, clock=clock)
    feed(m, 2000, 41, shift=SHIFT)
    first = m.check_now()
    assert first["action"] == "skipped_busy" and m.retrains_launched == 0 and m._last_launch is None
    second = m.check_now()                                               # the very next check may launch: nothing was used up
    assert second["action"] == "retraining_launched" and m.retrains_launched == 1


def test_a_declined_launch_restores_the_timestamp_of_the_earlier_real_launch(ref, tmp_path):
    """If a decline kept 'now' as the last launch, the next attempt 10 s later would wrongly be blocked by the cooldown."""
    answers, clock = iter(["proc", False, "proc"]), Clock()
    m = mk(ref, tmp_path, on_trigger=lambda p, r: next(answers), cooldown_s=100, clock=clock)
    feed(m, 2000, 42, shift=SHIFT)
    assert m.check_now()["action"] == "retraining_launched" and m._last_launch == 0.0     # a real launch at t = 0
    clock.t = 150.0
    assert m.check_now()["action"] == "skipped_busy" and m._last_launch == 0.0           # declined: still the launch at t = 0
    clock.t = 160.0
    assert m.check_now()["action"] == "retraining_launched" and m.retrains_launched == 2   # 160 - 0 >= 100, not 160 - 150 < 100


# ── full-window rule (min_window_rows == window_rows) ────────────────────────
def test_a_periodic_check_waits_for_a_full_window(ref, tmp_path):
    clock = Clock()
    m = mk(ref, tmp_path, cfg=DriftConfig(bootstrap_resamples=50, min_window_rows=1000), window_rows=1000, clock=clock)
    feed(m, 999, 21)
    clock.t = 100.0
    assert not m.maybe_check() and m.checks_run == 0     # interval passed, one row short
    feed(m, 1, 22)
    assert m.maybe_check() and m.checks_run == 1 and m.last_report["n_rows"] == 1000


def test_settings_check_rejects_a_minimum_larger_than_the_window():
    with pytest.raises(ValueError, match="no check could ever run"):
        check_window_settings(DriftConfig(min_window_rows=5000), 1000)
    check_window_settings(DriftConfig(min_window_rows=1000), 1000)          # equal is fine
    check_window_settings(DriftConfig(min_window_rows=500), 1000)


def test_shipped_config_requires_a_full_window():
    from src.config import load_config
    mon = load_config()["monitoring"]
    assert mon["min_window_rows"] == mon["window_rows"]
