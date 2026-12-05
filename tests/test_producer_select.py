import numpy as np
import pandas as pd
import pytest

from src.streaming.producer import select_rows


def _df(n=100):
    return pd.DataFrame({"Time": list(range(n))[::-1], "V1": range(n)})      # deliberately unsorted


def test_default_keeps_everything_sorted_by_time():
    out = select_rows(_df())
    assert len(out) == 100 and out["Time"].is_monotonic_increasing


def test_limit_alone_matches_the_old_behaviour_head_of_the_sorted_file():
    out = select_rows(_df(), limit=10)
    assert list(out["Time"]) == list(range(10))


def test_start_fraction_skips_the_oldest_rows():
    out = select_rows(_df(), start_fraction=0.8)
    assert list(out["Time"]) == list(range(80, 100))


def test_limit_is_applied_after_the_skip():
    out = select_rows(_df(), start_fraction=0.8, limit=5)
    assert list(out["Time"]) == list(range(80, 85))


def test_limit_larger_than_what_is_left_keeps_what_is_left():
    assert len(select_rows(_df(), start_fraction=0.9, limit=500)) == 10


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5])
def test_start_fraction_outside_0_1_is_rejected(bad):
    with pytest.raises(ValueError):
        select_rows(_df(), start_fraction=bad)


def test_ties_in_time_keep_file_order():
    n = 5000                                              # many ties in shuffled order: an unstable sort reorders them
    times = np.random.default_rng(0).integers(0, 4, size=n)
    out = select_rows(pd.DataFrame({"Time": times, "V1": np.arange(n)}))
    for _, g in out.groupby("Time"):
        assert g["V1"].is_monotonic_increasing


def test_input_is_not_modified():
    df = _df()
    before = df.copy()
    select_rows(df, 0.5, 3)
    pd.testing.assert_frame_equal(df, before)
