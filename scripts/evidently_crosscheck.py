"""
scripts/evidently_crosscheck.py
-------------------------------
OPTIONAL. Compares this project's feature-drift rule with Evidently AI on the same synthetic windows.

    pip install evidently==0.4.30          # NOT in requirements.txt on purpose (see below)
    python -m scripts.evidently_crosscheck --windows 10

WHY EVIDENTLY IS A COMPLEMENT, NOT A REPLACEMENT
  * It is report-oriented: you hand it two DataFrames and get an HTML/JSON report. Our monitor needs a
    cheap, in-process decision on every check, a rule we can state in one sentence, thresholds that live in
    config.yaml, and behaviour we can test with mutants. A custom rule of ~60 lines gives us that.
  * It is heavy: a large dependency tree (plotly, nltk, ...) for a service whose image should stay small.
  * It tests columns only; it does not know our alert-rate rule, our performance rule, the cooldown or the
    retraining gate. Those are the parts that decide WHAT TO DO about a drift.
  * Where it is genuinely useful: a human-readable report to look at when the monitor has flagged something.
    So the right use is "monitor decides, Evidently explains", and this script checks the two agree.

WHAT IT COMPARES (feature level only, so the comparison is like for like)
  ours       : a feature drifted if PSI >= 0.2 AND Wasserstein-1 / reference std >= 0.1; the window drifted if
               >= 3 features drifted (config.yaml defaults)
  evidently  : DataDriftPreset with its DEFAULT per-column statistical tests; the window drifted if >= 3
               columns drifted (drift_share = 3/29, so the dataset-level threshold matches ours)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.monitoring.drift import DriftConfig, effect_size, psi
from src.monitoring.simulate import DEFAULT_DRIFT, synthetic_world
from src.schema import FEATURE_COLUMNS


def ours_columns(reference: pd.DataFrame, window: pd.DataFrame, cfg: DriftConfig) -> Set[str]:
    """The columns this project's rule calls drifted (the feature part of drift.evaluate_window)."""
    return {c for c in FEATURE_COLUMNS
            if psi(reference[c], window[c], cfg.n_bins) >= cfg.psi_threshold
            and effect_size(reference[c], window[c]) >= cfg.effect_threshold}


def evidently_columns(reference: pd.DataFrame, window: pd.DataFrame, min_columns: int) -> Tuple[bool, Set[str], Set[str]]:
    """(dataset drift, drifted columns, names of the statistical tests it used) from Evidently's DataDriftPreset."""
    try:
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report
    except ImportError as exc:
        raise SystemExit("Evidently is not installed. Run: pip install evidently==0.4.30  (it is optional)") from exc
    report = Report(metrics=[DataDriftPreset(drift_share=min_columns / len(FEATURE_COLUMNS))])
    report.run(reference_data=reference[FEATURE_COLUMNS], current_data=window[FEATURE_COLUMNS])
    results = [m["result"] for m in report.as_dict()["metrics"]]
    table = next(r for r in results if "drift_by_columns" in r)["drift_by_columns"]
    dataset = next(r for r in results if "dataset_drift" in r)["dataset_drift"]
    return (bool(dataset), {c for c, v in table.items() if v["drift_detected"]},
            {v["stattest_name"] for v in table.values()})


Detector = Any     # (reference, window) -> (dataset_flag, columns, test_names)


def compare(reference: pd.DataFrame, draw, scales: Sequence[float], n_windows: int, cfg: DriftConfig,
            evidently: Detector, min_columns: int = 3) -> List[Dict[str, Any]]:
    """For each drift strength: how often each detector calls the window drifted, how many columns each flags on
    average, how often they disagree about the window, and how much their column sets overlap."""
    rows = []
    for scale in scales:
        ours_flag, ev_flag, disagree, n_ours, n_ev, jacc = [], [], 0, [], [], []
        tests: Set[str] = set()
        for k in range(n_windows):
            window = draw(scale, k)
            o = ours_columns(reference, window, cfg)
            ds, e, names = evidently(reference, window, min_columns)
            tests |= names
            of, ef = len(o) >= cfg.min_features_drifted, ds
            ours_flag.append(of)
            ev_flag.append(ef)
            disagree += int(of != ef)
            n_ours.append(len(o))
            n_ev.append(len(e))
            jacc.append(len(o & e) / len(o | e) if (o | e) else 1.0)
        rows.append({"drift_scale": scale, "n_windows": n_windows,
                     "ours_detection_rate": float(np.mean(ours_flag)), "evidently_detection_rate": float(np.mean(ev_flag)),
                     "windows_where_they_disagree": disagree, "ours_mean_columns": float(np.mean(n_ours)),
                     "evidently_mean_columns": float(np.mean(n_ev)), "mean_column_overlap_jaccard": float(np.mean(jacc)),
                     "evidently_tests_used": sorted(tests)})
    return rows


def format_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = ["  drift   windows  detected: ours / evidently   disagree   columns flagged: ours / evidently   overlap",
             "  scale"]
    for r in rows:
        lines.append(f"  {r['drift_scale']:>4}   {r['n_windows']:>6}  {100 * r['ours_detection_rate']:>8.0f}% / {100 * r['evidently_detection_rate']:<5.0f}%"
                     f"  {r['windows_where_they_disagree']:>8}   {r['ours_mean_columns']:>12.1f} / {r['evidently_mean_columns']:<6.1f}"
                     f"            {r['mean_column_overlap_jaccard']:.2f}")
    lines.append(f"\n  Evidently's per-column tests: {', '.join(rows[0]['evidently_tests_used'])}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-check the feature drift rule against Evidently AI (optional).")
    ap.add_argument("--windows", type=int, default=10)
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--output", default="reports/evidently_crosscheck.json")
    a = ap.parse_args(argv)
    reference = synthetic_world(a.rows, 0.015, seed=1)[FEATURE_COLUMNS]
    draw = lambda scale, k: synthetic_world(a.rows, 0.015, seed=100 + k,                                # noqa: E731
                                            drift={c: v * scale for c, v in DEFAULT_DRIFT.items()} if scale else None)[FEATURE_COLUMNS]
    rows = compare(reference, draw, (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 1.0), a.windows, DriftConfig(), evidently_columns)
    print(format_table(rows))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(rows, indent=2))
    print(f"\nSaved: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
