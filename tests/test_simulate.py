import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import deduplicate, dev_test_split
from src.monitoring.simulate import DEFAULT_DRIFT, FRAUD_SIGNATURE, synthetic_world, to_recent_frame
from src.schema import FEATURE_COLUMNS


def test_layout_matches_the_kaggle_file():
    df = synthetic_world(500, 0.02, seed=1)
    assert list(df.columns) == ["Time"] + FEATURE_COLUMNS + ["Class"]
    assert len(df) == 500 and set(df["Class"]) == {0, 1}


def test_the_number_of_frauds_is_exact_and_positions_are_random():
    df = synthetic_world(1000, 0.013, seed=2)
    assert df["Class"].sum() == 13
    assert not (df["Class"].to_numpy()[:13] == 1).all()                  # not just the first rows


@pytest.mark.parametrize("n, rate, expected", [(1000, 0.0, 0), (1000, 1.0, 1000), (10, 0.04, 0)])
def test_extreme_and_rounded_rates(n, rate, expected):
    assert synthetic_world(n, rate, seed=3)["Class"].sum() == expected


def test_same_seed_same_world_different_seed_different_world():
    a, b = synthetic_world(300, 0.05, seed=4), synthetic_world(300, 0.05, seed=4)
    assert a.equals(b) and not a.equals(synthetic_world(300, 0.05, seed=5))


def test_time_increases_and_starts_where_asked():
    df = synthetic_world(400, 0.05, seed=6, time_start=1000.0)
    assert df["Time"].is_monotonic_increasing and df["Time"].min() >= 1000.0 and df["Time"].max() <= 1400.0


def test_amount_is_positive_with_two_decimals_and_frauds_are_larger_on_average():
    df = synthetic_world(20000, 0.05, seed=7)
    assert (df["Amount"] > 0).all() and (df["Amount"] * 100).round().sub(df["Amount"] * 100).abs().max() < 1e-6
    assert df.loc[df["Class"] == 1, "Amount"].median() > df.loc[df["Class"] == 0, "Amount"].median()


def test_fraud_rows_carry_the_signature_and_legit_rows_do_not():
    df = synthetic_world(40000, 0.1, seed=8)
    legit, fraud = df[df["Class"] == 0], df[df["Class"] == 1]
    for col in FEATURE_COLUMNS[:28]:
        shift = FRAUD_SIGNATURE.get(col, 0.0)
        assert abs(legit[col].mean()) < 0.05
        assert fraud[col].mean() == pytest.approx(shift, abs=0.12)


def test_drift_moves_every_row_by_the_same_amount_in_the_named_columns_only():
    base, drifted = synthetic_world(30000, 0.05, seed=9), synthetic_world(30000, 0.05, seed=9, drift=DEFAULT_DRIFT)
    assert np.array_equal(base["Class"], drifted["Class"]) and np.array_equal(base["Time"], drifted["Time"])
    for col in FEATURE_COLUMNS[:28]:
        diff = (drifted[col] - base[col])
        if col in DEFAULT_DRIFT:
            assert diff.to_numpy() == pytest.approx(DEFAULT_DRIFT[col])          # legit AND fraud rows
        else:
            assert (diff == 0).all()
    assert (drifted["Amount"] == base["Amount"]).all()


def test_custom_signature_replaces_the_default_and_unknown_columns_are_rejected():
    df = synthetic_world(30000, 0.1, seed=10, signature={"V1": 5.0})
    assert df.loc[df["Class"] == 1, "V1"].mean() == pytest.approx(5.0, abs=0.1)
    assert abs(df.loc[df["Class"] == 1, "V14"].mean()) < 0.1
    with pytest.raises(ValueError, match="unknown columns"):
        synthetic_world(10, 0.1, drift={"Amount": 1.0})
    with pytest.raises(ValueError, match="unknown columns"):
        synthetic_world(10, 0.1, signature={"V99": 1.0})


@pytest.mark.parametrize("n, rate", [(0, 0.1), (-5, 0.1), (10, -0.1), (10, 1.5)])
def test_invalid_arguments(n, rate):
    with pytest.raises(ValueError):
        synthetic_world(n, rate)


def test_the_real_loading_and_splitting_code_runs_on_it(tmp_path):
    df = synthetic_world(2000, 0.02, seed=11)
    dedup, n_dups = deduplicate(df)
    dev, test = dev_test_split(dedup, 0.2)
    assert n_dups == 0 and len(dev) == 1600 and len(test) == 400 and dev["Time"].max() <= test["Time"].min()
    path = tmp_path / "w.csv"
    df.to_csv(path, index=False)
    assert pd.read_csv(path).shape == df.shape


def test_to_recent_frame_has_the_monitors_layout():
    world = synthetic_world(100, 0.1, seed=12)
    out = to_recent_frame(world, np.linspace(0, 1, 100), "x")
    assert list(out.columns) == ["id"] + FEATURE_COLUMNS + ["score", "label"]
    assert out["id"].iloc[0] == "x-0" and out["id"].is_unique
    assert out["label"].tolist() == world["Class"].tolist() and out["score"].iloc[-1] == 1.0
    with pytest.raises(ValueError, match="differ in length"):
        to_recent_frame(world, [0.5])
