import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import average_precision_score

import scripts.drift_demo as demo
from src.monitoring.drift import DriftConfig
from src.monitoring.simulate import DEFAULT_DRIFT, synthetic_world
from src.schema import FEATURE_COLUMNS
from tests.test_drift import make_reference, window

CFG = DriftConfig(bootstrap_resamples=20)
SHIFT = {"V1": 1.5, "V2": -1.5, "V3": 1.5}


# ── wilson interval (checked against scipy's own implementation) ─────────────
@pytest.mark.parametrize("k, n", [(0, 100), (1, 100), (50, 100), (99, 100), (100, 100), (3, 7), (77, 100), (0, 1), (1, 1)])
def test_wilson_interval_matches_scipy(k, n):
    lo, hi = demo.wilson_interval(k, n)
    ref = stats.binomtest(k, n).proportion_ci(method="wilson")
    assert lo == pytest.approx(ref.low, abs=1e-9) and hi == pytest.approx(ref.high, abs=1e-9)
    assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_interval_is_wider_for_fewer_observations_and_rejects_empty_samples():
    narrow, wide = demo.wilson_interval(50, 1000), demo.wilson_interval(5, 100)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]
    with pytest.raises(ValueError, match="positive"):
        demo.wilson_interval(0, 0)


# ── the ORIGINAL project's rule ──────────────────────────────────────────────
def frames(n_ref=5000, n_live=2000, seed=0, shift=None):
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame(rng.standard_normal((n_ref, 29)), columns=FEATURE_COLUMNS)
    live = pd.DataFrame(rng.standard_normal((n_live, 29)), columns=FEATURE_COLUMNS)
    for c, d in (shift or {}).items():
        live[c] += d
    return ref, live


def test_original_rule_flags_a_big_shift_and_not_a_copy():
    ref, live = frames(shift={"V5": 2.0})
    assert demo.legacy_rule(ref, live) is True
    assert demo.legacy_rule(ref, ref.copy()) is False


def test_original_rule_flags_about_three_quarters_of_windows_that_did_not_change_at_all():
    """1 - 0.95**29 = 0.77: the reason the original detector was unusable."""
    flags = [demo.legacy_rule(*frames(seed=s)) for s in range(150)]
    assert 0.62 < np.mean(flags) < 0.90


def test_original_rule_ks_and_psi_paths_are_independent():
    ref, live = frames(n_ref=40000, n_live=40000, seed=3, shift={"V7": 0.06})            # tiny shift, enormous n
    assert demo.legacy_rule(ref, live, alpha=0.05, psi_threshold=1e9) is True            # KS alone sees it
    assert demo.legacy_rule(ref, live, alpha=0.0, psi_threshold=0.2) is False            # PSI does not
    ref2, live2 = frames(seed=4, shift={"V9": 3.0})
    assert demo.legacy_rule(ref2, live2, alpha=0.0, psi_threshold=0.2) is True           # PSI alone sees a big shift
    assert demo.legacy_rule(ref2, live2, alpha=0.0, psi_threshold=1e9) is False


def test_original_rule_copes_with_empty_reference_bins():
    """An outlier stretches the equal-width bins so most of them are EMPTY in the reference; a copy must still not alarm."""
    ref, _ = frames(seed=8)
    ref.loc[0, "V3"] = 1000.0
    assert demo.legacy_rule(ref, ref.copy()) is False
    assert demo.legacy_rule(ref, ref.copy(), alpha=0.0) is False


# ── false-alarm study ────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def ref():
    return make_reference(n=8000, seed=0)


def test_false_alarm_study_counts_flags_and_contrasts_the_two_rules(ref):
    draw = lambda n, s: (window(n, 100 + s)[0], window(n, 100 + s)[1], None)             # noqa: E731
    r = demo.false_alarm_study(ref, draw, n_windows=20, window_rows=2000, cfg=CFG, seed=0)
    assert r["n_windows"] == 20 and r["window_rows"] == 2000
    assert r["new_flagged"] == 0 and r["new_rate"] == 0.0 and r["new_reasons"] == {}
    assert r["legacy_flagged"] == round(r["legacy_rate"] * 20) and r["legacy_flagged"] > 8
    lo, hi = r["legacy_ci"]
    assert lo <= r["legacy_rate"] <= hi and r["new_ci"][0] == 0.0 and r["new_ci"][1] > 0


def test_false_alarm_study_records_why_windows_were_flagged(ref):
    draw = lambda n, s: (window(n, 200 + s, shift=SHIFT)[0], window(n, 200 + s, shift=SHIFT)[1], None)   # noqa: E731
    r = demo.false_alarm_study(ref, draw, n_windows=5, window_rows=2000, cfg=CFG)
    assert r["new_flagged"] == 5 and r["new_rate"] == 1.0 and r["new_reasons"]["3 features drifted"] == 5
    assert r["new_ci"][0] > 0.4 and r["new_ci"][1] == 1.0


def test_false_alarm_study_uses_a_different_window_for_each_index(ref):
    seen = []
    draw = lambda n, s: (seen.append(s) or window(n, s)[0], window(n, s)[1], None)       # noqa: E731
    demo.false_alarm_study(ref, draw, n_windows=4, window_rows=600, cfg=CFG, seed=50)
    assert seen == [50, 51, 52, 53]


# ── power table ──────────────────────────────────────────────────────────────
def test_power_table_reads_detection_against_harm(ref):
    def draw_drift(scale, n, seed):
        X, s, y = window(n, seed, shift={c: d * scale for c, d in SHIFT.items()})
        return X, s, y
    rows = demo.power_table(ref, draw_drift, scales=(0.0, 1.0), window_sizes=(1000, 2000), n_windows=4, cfg=CFG, damage_rows=5000)
    assert [(r["drift_scale"], r["window_rows"]) for r in rows] == [(0.0, 1000), (0.0, 2000), (1.0, 1000), (1.0, 2000)]
    quiet, loud = rows[0], rows[2]
    assert quiet["detection_rate"] == 0.0 and quiet["detected"] == 0 and quiet["mean_features_drifted"] == 0.0
    assert loud["detection_rate"] == 1.0 and loud["detected"] == 4 and loud["mean_features_drifted"] == pytest.approx(3.0)
    X, s, y = window(5000, 999)                                              # the damage sample is drawn with seed - 1
    assert quiet["champion_pr_auc"] == pytest.approx(average_precision_score(y, s))
    assert quiet["champion_alert_rate"] == pytest.approx(float((s >= ref["threshold"]).mean()))
    assert loud["n_windows"] == 4 and loud["detection_ci"][0] > 0.4 and 0.0 <= loud["legacy_rate"] <= 1.0


def test_power_table_without_labels_reports_nan_instead_of_failing(ref):
    rows = demo.power_table(ref, lambda sc, n, sd: (window(n, sd)[0], window(n, sd)[1], None), scales=(0.5,),
                            window_sizes=(500,), n_windows=2, cfg=CFG, damage_rows=1000)
    assert np.isnan(rows[0]["champion_pr_auc"])


# ── per-phase metrics ────────────────────────────────────────────────────────
def test_phase_metrics_are_computed_per_phase_in_first_seen_order():
    recs = ([{"phase": "stable", "label": y, "alert": a, "score": sc} for y, a, sc in
             [(1, True, .9), (1, False, .4), (1, False, .3), (0, True, .8), (0, False, .1), (0, False, .05)]] +
            [{"phase": "drifted", "label": 0, "alert": False, "score": .2}] * 3)
    m = demo.phase_metrics(recs)
    assert list(m) == ["stable", "drifted"]                                  # first-seen order, not alphabetical
    a = m["stable"]
    assert (a["rows"], a["frauds"], a["alerts"]) == (6, 3, 2)
    assert a["alert_rate"] == pytest.approx(2 / 6) and a["recall"] == pytest.approx(1 / 3) and a["precision"] == pytest.approx(1 / 2)
    assert a["pr_auc"] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)              # precision at each fraud, worked out by hand
    b = m["drifted"]
    assert b["rows"] == 3 and b["alerts"] == 0 and b["alert_rate"] == 0.0
    assert np.isnan(b["recall"]) and np.isnan(b["precision"]) and np.isnan(b["pr_auc"])


# ── timeline text ────────────────────────────────────────────────────────────
def test_timeline_format():
    events = [{"t_s": 1.5, "rows": 100, "event": "x", "detail": {"a": 1, "b": "two"}},
              {"t_s": 12.34, "rows": 123456, "event": "y", "detail": {}}]
    assert demo.format_timeline(events) == "[    1.5s | row    100] x  a=1, b=two\n[   12.3s | row 123456] y"


# ── configuration of the demo workspace ──────────────────────────────────────
def test_demo_config_lives_under_the_workdir_and_is_sized_for_a_demo(tmp_path):
    cfg = demo.demo_config(tmp_path)
    assert cfg["data"]["raw_path"] == str(tmp_path / "raw.csv")
    assert cfg["artifacts"]["model_path"] == str(tmp_path / "models" / "model_bundle.joblib")
    assert cfg["mlflow"]["tracking_uri"] == f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert cfg["monitoring"]["live_dir"] == str(tmp_path / "live") and cfg["monitoring"]["reports_dir"].startswith(str(tmp_path))
    assert cfg["monitoring"]["check_interval_s"] == 0 and cfg["monitoring"]["model_reload_check_s"] == 0
    assert cfg["monitoring"]["window_rows"] == 6000 and cfg["monitoring"]["min_window_rows"] == 500
    assert cfg["monitoring"]["reports_dir"] == str(tmp_path / "reports" / "drift")
    assert cfg["artifacts"]["reports_dir"] == str(tmp_path / "reports")
    assert cfg["monitoring"]["use_stream_labels"] is True and cfg["retraining"]["cooldown_s"] == 30
    assert cfg["training"]["candidates"] == ["xgb_none"] and cfg["model"]["params"]["n_estimators"] == 100


def test_quick_mode_shrinks_the_bootstraps_and_the_repo_config_is_untouched(tmp_path):
    slow, fast = demo.demo_config(tmp_path), demo.demo_config(tmp_path, quick=True)
    assert (fast["training"]["bootstrap_resamples"], slow["training"]["bootstrap_resamples"]) == (30, 100)
    assert (fast["retraining"]["eval_bootstrap"], slow["retraining"]["eval_bootstrap"]) == (100, 300)
    assert fast["retraining"]["eval_bootstrap"] < slow["retraining"]["eval_bootstrap"]
    from src.config import load_config
    real = load_config(str(demo.REPO / "config" / "config.yaml"))
    assert real["retraining"]["cooldown_s"] == 3600 and real["monitoring"]["model_reload_check_s"] == 5


# ── windows scored by a model ────────────────────────────────────────────────
def test_champion_draw_scores_the_synthetic_world_with_and_without_drift(trained):
    det, _ = trained
    bundle = {"pipeline": det.pipeline, "calibrator": None}
    draw = demo.champion_draw(bundle, base_seed=3)
    X0, s0, y0 = draw(0.0, 1500, 7)
    X1, s1, y1 = draw(1.0, 1500, 7)
    assert len(X0) == len(s0) == len(y0) == 1500 and list(X0.columns) == FEATURE_COLUMNS and y0.sum() == 22
    assert (X1["V14"] - X0["V14"]).to_numpy() == pytest.approx(DEFAULT_DRIFT["V14"])       # same rows, shifted
    Xh, _, _ = draw(0.5, 1500, 7)
    assert (Xh["V14"] - X0["V14"]).to_numpy() == pytest.approx(0.5 * DEFAULT_DRIFT["V14"])  # the scale is a multiplier
    assert not demo.champion_draw(bundle, base_seed=4)(0.0, 1500, 7)[0].equals(X0)        # base seed matters
    assert np.array_equal(y0, y1) and not np.allclose(s0, s1)
    X0b, s0b, _ = draw(0.0, 1500, 7)
    assert X0.equals(X0b) and np.array_equal(s0, s0b)                                      # reproducible


# ── messages ─────────────────────────────────────────────────────────────────
def test_messages_use_the_producers_format_and_running_offsets():
    world = synthetic_world(5, 0.4, seed=1)
    cards = np.array([10, 11, 12])
    msgs = demo._messages(world, offset=7, cards=cards)
    assert [m.offset for m in msgs] == [7, 8, 9, 10, 11] and all(m.topic == "transactions" and m.partition == 0 for m in msgs)
    recs = [json.loads(m.value) for m in msgs]
    assert [r["transaction_id"] for r in recs] == [f"demo-{i}" for i in range(7, 12)]
    assert [r["card_id"] for r in recs] == [int(cards[i % 3]) for i in range(7, 12)]
    assert [r["ground_truth"] for r in recs] == world["Class"].tolist() and "Class" not in recs[0]["features"]
    assert recs[0]["features"]["V1"] == pytest.approx(float(world["V1"].iloc[0])) and msgs[-1].key == str(recs[-1]["card_id"]).encode()


# ── the real thing, end to end (slow: trains a baseline, streams, retrains in a separate process) ──
def test_the_story_runs_end_to_end_and_reports_a_coherent_timeline(tmp_path):
    import os
    before = os.getcwd()
    result = demo.run_story(tmp_path / "ws", quick=True, rate=0, time_budget_s=75, stable_rows=2000, post_rows=1000)
    assert os.getcwd() == before                                                     # the story must not leave the caller in its workspace
    names = [e["event"] for e in result["events"]]
    assert names[:3] == ["baseline_trained", "stream_started", "drift_begins"] or names[:2] == ["baseline_trained", "stream_started"]
    assert names.index("drift_begins") < names.index("drift_detected") < names.index("retraining_finished")
    assert "retraining_launched" in names and result["service"]["monitor_errors"] == 0 and result["service"]["dead_letters"] == 0
    finished = [e for e in result["events"] if e["event"] == "retraining_finished"][0]["detail"]
    assert finished["status"] in ("promoted", "rejected", "skipped_gate", "skipped_eval")
    assert result["rows_streamed"] > 2000 and result["drift_onset_row"] == 2000
    first_phase = next(iter(result["phases"]))
    assert first_phase == "stable (model v1)" and result["phases"][first_phase]["rows"] == 2000
    assert "alerts" in json.dumps(result["phases"]) and result["registry"]["latest"] >= 1
    stable_events = [e for e in result["events"] if e["rows"] < 2000]
    assert not [e for e in stable_events if e["event"] in ("drift_detected", "retraining_launched")]     # no false alarm on normal traffic


def test_power_table_draws_a_different_window_for_every_repetition_and_a_separate_damage_sample(ref):
    seen = []

    def draw_drift(scale, n, seed):
        seen.append((scale, n, seed))
        return window(n, seed)[0], window(n, seed)[1], window(n, seed)[2]

    demo.power_table(ref, draw_drift, scales=(0.5,), window_sizes=(600, 700), n_windows=3, cfg=CFG, damage_rows=900, seed=1000)
    assert seen[0] == (0.5, 900, 999)                                        # the damage sample
    assert [x for x in seen if x[1] == 600] == [(0.5, 600, 1000), (0.5, 600, 1017), (0.5, 600, 1034)]
    assert [x for x in seen if x[1] == 700] == [(0.5, 700, 1000), (0.5, 700, 1017), (0.5, 700, 1034)]


# ── real-data mode, exercised on a synthetic CSV in the Kaggle layout ────────
def test_kaggle_mode_builds_its_reference_from_the_first_half_and_checks_disjoint_chunks_of_the_second(trained, tmp_path, monkeypatch):
    from src.data.preprocessor import dev_test_split
    from src.scoring import make_bundle, write_bundle
    det, _ = trained
    world = synthetic_world(12000, 0.015, seed=5)
    world.to_csv(tmp_path / "raw.csv", index=False)
    write_bundle(make_bundle(det.pipeline, {"threshold": 0.5, "high_probability": 0.9}, {"model_version": 1}), str(tmp_path / "m.joblib"))
    from src.config import load_config
    cfg = load_config(str(demo.REPO / "config" / "config.yaml"))
    cfg["data"]["raw_path"], cfg["artifacts"]["model_path"] = str(tmp_path / "raw.csv"), str(tmp_path / "m.joblib")
    monkeypatch.setattr("src.config.load_config", lambda *a, **k: cfg)
    res = demo.run_kaggle(chunk_rows=500, n_boot=10)
    _, test = dev_test_split(world, cfg["data"]["test_frac"])
    half = len(test) // 2
    assert res["reference_rows"] == half and res["reference_frauds"] == int(test["Class"].iloc[:half].sum())
    assert res["n_chunks"] == len(res["chunks"]) == (len(test) - half) // 500 and res["chunk_rows"] == 500
    assert sum(c["frauds"] for c in res["chunks"]) <= int(test["Class"].iloc[half:].sum())     # disjoint, second half only
    assert [c["chunk"] for c in res["chunks"]] == list(range(res["n_chunks"]))
    assert res["flagged"] == sum(c["drift_detected"] for c in res["chunks"]) == 0               # nothing drifted in this world
    assert res["legacy_flagged"] == sum(c["legacy_rule_flags"] for c in res["chunks"]) and res["legacy_flagged"] >= 1
    assert all(not c["performance_evaluated"] for c in res["chunks"])                          # ~7 frauds per chunk: too few


def test_kaggle_mode_flags_chunks_when_the_second_half_of_the_test_block_really_drifts(trained, tmp_path, monkeypatch):
    from src.scoring import make_bundle, write_bundle
    det, _ = trained
    normal = synthetic_world(10800, 0.015, seed=6)                                   # dev block + the first half of the test block
    drifted = synthetic_world(1200, 0.015, seed=7, time_start=20000, drift=DEFAULT_DRIFT)
    pd.concat([normal, drifted], ignore_index=True).to_csv(tmp_path / "raw.csv", index=False)
    write_bundle(make_bundle(det.pipeline, {"threshold": 0.5, "high_probability": 0.9}, {"model_version": 1}), str(tmp_path / "m.joblib"))
    from src.config import load_config
    cfg = load_config(str(demo.REPO / "config" / "config.yaml"))
    cfg["data"]["raw_path"], cfg["artifacts"]["model_path"] = str(tmp_path / "raw.csv"), str(tmp_path / "m.joblib")
    monkeypatch.setattr("src.config.load_config", lambda *a, **k: cfg)
    res = demo.run_kaggle(chunk_rows=500, n_boot=10)
    assert res["n_chunks"] == 2 and res["flagged"] == 2 and all(c["drift_detected"] for c in res["chunks"])
    assert res["legacy_flagged"] == 2 and all(c["features_drifted"] >= 3 for c in res["chunks"])
    assert all(c["reasons"] for c in res["chunks"])
