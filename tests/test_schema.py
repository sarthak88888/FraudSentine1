import numpy as np
import pandas as pd
import pytest

from src.schema import FEATURE_COLUMNS, SchemaError, enforce_schema


def test_feature_list_is_v1_to_v28_then_amount():
    assert FEATURE_COLUMNS[:28] == [f"V{i}" for i in range(1, 29)]
    assert FEATURE_COLUMNS[-1] == "Amount" and len(FEATURE_COLUMNS) == 29


def test_reorders_shuffled_columns(valid_features):
    shuffled = dict(reversed(list(valid_features.items())))
    out = enforce_schema(shuffled)
    assert list(out.columns) == FEATURE_COLUMNS
    assert out.iloc[0].to_dict() == pytest.approx(valid_features)


def test_ignores_time_and_class_and_logs(valid_features, caplog):
    row = {**valid_features, "Time": 123.0, "Class": 1}
    with caplog.at_level("WARNING"):
        out = enforce_schema(row)
    assert list(out.columns) == FEATURE_COLUMNS          # Time / Class are gone
    assert "Time" not in out.columns and "Class" not in out.columns


def test_missing_feature_raises_and_names_it(valid_features):
    valid_features.pop("V14")
    with pytest.raises(SchemaError, match="V14"):
        enforce_schema(valid_features)


@pytest.mark.parametrize("bad", [np.nan, np.inf, "abc"])
def test_rejects_nan_inf_and_non_numeric(valid_features, bad):
    valid_features["V3"] = bad
    with pytest.raises(SchemaError):
        enforce_schema(valid_features)


def test_accepts_dataframe_and_list_of_dicts(valid_features):
    assert enforce_schema(pd.DataFrame([valid_features] * 3)).shape == (3, 29)
    assert enforce_schema([valid_features] * 2).shape == (2, 29)


def test_empty_input_raises():
    with pytest.raises(SchemaError):
        enforce_schema([])
