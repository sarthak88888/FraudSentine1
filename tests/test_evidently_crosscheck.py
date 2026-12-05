import json
import sys

import numpy as np
import pandas as pd
import pytest

import scripts.evidently_crosscheck as ec
from src.monitoring.drift import DriftConfig
from src.schema import FEATURE_COLUMNS

CFG = DriftConfig()


def frames(seed=0, shift=None, n=4000):
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame(rng.standard_normal((n, 29)), columns=FEATURE_COLUMNS)
    cur = pd.DataFrame(rng.standard_normal((n, 29)), columns=FEATURE_COLUMNS)
    for c, d in (shift or {}).items():
        cur[c] += d
    return ref, cur


# ── our side of the comparison ───────────────────────────────────────────────
def test_ours_flags_exactly_the_shifted_columns():
    ref, cur = frames(shift={"V1": 1.5, "V2": -1.5, "V3": 1.5})
    assert ec.ours_columns(ref, cur, CFG) == {"V1", "V2", "V3"}
    assert ec.ours_columns(*frames(seed=1), CFG) == set()


def test_a_small_shift_passes_the_effect_size_test_but_not_the_psi_test():
    """The documented difference with Evidently: its default per-column test is the effect-size half alone."""
    from src.monitoring.drift import effect_size, psi
    ref, cur = frames(seed=2, shift={"V5": 0.25})
    assert effect_size(ref["V5"], cur["V5"]) >= CFG.effect_threshold and psi(ref["V5"], cur["V5"]) < CFG.psi_threshold
    assert ec.ours_columns(ref, cur, CFG) == set()


def test_the_thresholds_come_from_the_config_object():
    ref, cur = frames(seed=3, shift={"V5": 0.25})
    assert "V5" in ec.ours_columns(ref, cur, DriftConfig(psi_threshold=0.0, effect_threshold=0.0))
    ref, cur = frames(seed=3, shift={"V5": 1.5})                                             # a clear drift ...
    assert ec.ours_columns(ref, cur, CFG) == {"V5"}
    assert ec.ours_columns(ref, cur, DriftConfig(effect_threshold=5.0)) == set()              # ... that a strict effect threshold vetoes
    assert ec.ours_columns(ref, cur, DriftConfig(psi_threshold=50.0)) == set()


def test_psi_alone_is_not_enough_when_outliers_make_the_effect_size_tiny():
    """Outliers inflate the reference std, so a real 0.6-sd shift is a tiny effect in 'reference stds': PSI fires, effect does not."""
    from src.monitoring.drift import effect_size, psi
    ref, cur = frames(seed=5, n=20000, shift={"V5": 0.6})
    for frame, seed in ((ref, 9), (cur, 10)):                                               # BOTH have the outliers: only the shift remains
        frame.loc[:199, "V5"] = np.random.default_rng(seed).choice([-500.0, 500.0], 200)
    assert psi(ref["V5"], cur["V5"]) >= CFG.psi_threshold and effect_size(ref["V5"], cur["V5"]) < CFG.effect_threshold
    assert "V5" not in ec.ours_columns(ref, cur, CFG)


def test_the_number_of_psi_bins_comes_from_the_config():
    ref, cur = frames(seed=6, n=40000, shift={"V5": 0.5})
    assert "V5" in ec.ours_columns(ref, cur, DriftConfig(n_bins=10))                          # PSI ~0.25 with 10 bins
    assert "V5" not in ec.ours_columns(ref, cur, DriftConfig(n_bins=2))                       # PSI ~0.15 with 2 bins


# ── the study, with an injected detector ─────────────────────────────────────
def draw_factory(log):
    def draw(scale, k):
        log.append((scale, k))
        return frames(seed=10 + k, shift={"V1": 1.5 * scale, "V2": -1.5 * scale, "V3": 1.5 * scale})[1]
    return draw


def test_compare_counts_detection_disagreement_columns_and_overlap():
    ref = frames()[0]
    calls = []

    def fake(reference, window, min_columns):
        calls.append(min_columns)
        return True, {"V1", "V2", "V9"}, {"fake-test"}                         # always flags {V1, V2, V9}

    log = []
    rows = ec.compare(ref, draw_factory(log), scales=(0.0, 1.0), n_windows=3, cfg=CFG, evidently=fake)
    assert [r["drift_scale"] for r in rows] == [0.0, 1.0] and log == [(0.0, 0), (0.0, 1), (0.0, 2), (1.0, 0), (1.0, 1), (1.0, 2)]
    assert calls == [3] * 6                                                      # the dataset threshold matches ours
    quiet, loud = rows
    assert quiet["ours_detection_rate"] == 0.0 and quiet["evidently_detection_rate"] == 1.0
    assert quiet["windows_where_they_disagree"] == 3 and quiet["ours_mean_columns"] == 0.0
    assert quiet["evidently_mean_columns"] == 3.0 and quiet["mean_column_overlap_jaccard"] == 0.0
    assert loud["ours_detection_rate"] == 1.0 and loud["windows_where_they_disagree"] == 0
    assert loud["ours_mean_columns"] == 3.0                                      # V1, V2, V3
    assert loud["mean_column_overlap_jaccard"] == pytest.approx(2 / 4)           # {V1,V2} / {V1,V2,V3,V9}
    assert loud["evidently_tests_used"] == ["fake-test"] and loud["n_windows"] == 3


def test_two_empty_column_sets_count_as_full_agreement():
    ref = frames()[0]
    rows = ec.compare(ref, draw_factory([]), (0.0,), 2, CFG, lambda r, w, m: (False, set(), {"t"}))
    assert rows[0]["mean_column_overlap_jaccard"] == 1.0 and rows[0]["windows_where_they_disagree"] == 0


def test_the_dataset_flag_of_the_other_tool_is_used_as_given_not_recomputed():
    ref = frames()[0]
    rows = ec.compare(ref, draw_factory([]), (1.0,), 2, CFG, lambda r, w, m: (False, {"V1", "V2", "V3", "V4"}, {"t"}))
    assert rows[0]["evidently_detection_rate"] == 0.0 and rows[0]["windows_where_they_disagree"] == 2


def test_min_columns_is_passed_through():
    seen = []
    ec.compare(frames()[0], draw_factory([]), (0.0,), 1, CFG, lambda r, w, m: seen.append(m) or (False, set(), set()), min_columns=5)
    assert seen == [5]


def test_the_table_lists_every_scale_and_the_tests_used():
    rows = [{"drift_scale": s, "n_windows": 10, "ours_detection_rate": 0.1, "evidently_detection_rate": 1.0,
             "windows_where_they_disagree": 9, "ours_mean_columns": 1.6, "evidently_mean_columns": 4.0,
             "mean_column_overlap_jaccard": 0.4, "evidently_tests_used": ["Wasserstein distance (normed)"]} for s in (0.1, 0.3)]
    text = ec.format_table(rows)
    assert "0.1" in text and "0.3" in text and "10% / 100  %" in text and "1.6 / 4.0" in text
    assert "Evidently's per-column tests: Wasserstein distance (normed)" in text and "0.40" in text


# ── Evidently is optional ────────────────────────────────────────────────────
def test_a_missing_evidently_gives_an_actionable_message(monkeypatch):
    for name in ("evidently", "evidently.report", "evidently.metric_preset"):
        monkeypatch.setitem(sys.modules, name, None)                              # makes `import` raise ImportError
    ref, cur = frames()
    with pytest.raises(SystemExit, match="pip install evidently"):
        ec.evidently_columns(ref, cur, 3)


def test_the_command_line_writes_the_table_and_a_json_file(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(ec, "evidently_columns", lambda r, w, m: seen.append((len(r), len(w), float(w["V14"].mean()))) or (True, {"V1"}, {"fake"}))
    out = tmp_path / "sub" / "r.json"
    assert ec.main(["--windows", "1", "--rows", "800", "--output", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert [r["drift_scale"] for r in rows] == [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0] and all(r["n_windows"] == 1 for r in rows)
    assert "Saved:" in capsys.readouterr().out
    assert {(n_ref, n_win) for n_ref, n_win, _ in seen} == {(800, 800)}                      # --rows is honoured
    assert abs(seen[0][2]) < 0.3 and seen[-1][2] < -2.0                                      # scale 0 = no drift, scale 1 = DEFAULT_DRIFT


# ── the Evidently adapter, against a stand-in module (so it is tested without the package) ──────
class _FakePreset:
    last = None
    def __init__(self, drift_share): _FakePreset.last = drift_share


class _FakeReport:
    runs = []
    def __init__(self, metrics): self.metrics = metrics
    def run(self, reference_data, current_data): _FakeReport.runs.append((list(reference_data.columns), list(current_data.columns)))
    def as_dict(self):
        table = {"V1": {"drift_detected": True, "stattest_name": "w-test"}, "V2": {"drift_detected": False, "stattest_name": "w-test"},
                 "V3": {"drift_detected": True, "stattest_name": "ks"}}
        return {"metrics": [{"result": {"drift_by_columns": table}}, {"result": {"dataset_drift": True, "number_of_columns": 3}}]}


def test_the_adapter_reads_flags_and_tests_from_evidently_whatever_the_metric_order(monkeypatch):
    import types
    mod_report, mod_preset = types.ModuleType("evidently.report"), types.ModuleType("evidently.metric_preset")
    mod_report.Report, mod_preset.DataDriftPreset = _FakeReport, _FakePreset
    for name, mod in (("evidently", types.ModuleType("evidently")), ("evidently.report", mod_report), ("evidently.metric_preset", mod_preset)):
        monkeypatch.setitem(sys.modules, name, mod)
    ref, cur = frames(n=50)
    cur = cur.assign(extra=1.0)                                                            # columns outside the schema are not sent
    dataset, columns, tests = ec.evidently_columns(ref, cur, min_columns=3)
    assert dataset is True and columns == {"V1", "V3"} and tests == {"w-test", "ks"}      # drifted columns only
    assert _FakePreset.last == pytest.approx(3 / 29)                                      # >= 3 of 29 columns
    assert _FakeReport.runs[-1] == (FEATURE_COLUMNS, FEATURE_COLUMNS)


def test_against_the_real_evidently_when_it_is_installed():
    pytest.importorskip("evidently")
    ref, cur = frames(seed=7, n=3000, shift={"V1": 2.0, "V2": -2.0, "V3": 2.0})
    dataset, columns, tests = ec.evidently_columns(ref, cur, 3)
    assert dataset is True and {"V1", "V2", "V3"} <= columns and tests
    quiet = ec.evidently_columns(*frames(seed=8, n=3000), 3)
    assert quiet[0] is False and quiet[1] == set()
