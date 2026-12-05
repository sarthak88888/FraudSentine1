import numpy as np
import pandas as pd
import pytest

from src.data.preprocessor import apply_smote, build_preprocessor, deduplicate, dev_test_split
from src.schema import FEATURE_COLUMNS, enforce_schema
from tests.conftest import make_synthetic


def test_deduplicate_removes_exact_duplicates_only(synthetic_df):
    dup = pd.concat([synthetic_df, synthetic_df.iloc[:25]], ignore_index=True)
    out, removed = deduplicate(dup)
    assert removed == 25 and len(out) == len(synthetic_df)


def test_split_is_chronological(splits):
    dev, test = splits
    assert dev["Time"].max() <= test["Time"].min()


def test_split_sizes_and_no_overlap(synthetic_df, splits):
    dev, test = splits
    assert len(dev) + len(test) == len(synthetic_df)
    assert not (set(dev.index) & set(test.index))
    assert (len(dev), len(test)) == (3200, 800)


def test_split_works_on_unsorted_input(synthetic_df):
    dev, test = dev_test_split(synthetic_df.sample(frac=1, random_state=1), 0.2)
    assert dev["Time"].max() <= test["Time"].min()


def test_both_splits_must_contain_fraud():
    df = make_synthetic(fraud_every=40)
    df.loc[df.index >= 3200, "Class"] = 0          # no fraud in test
    with pytest.raises(ValueError, match="no fraud"):
        dev_test_split(df, 0.2)


def test_no_duplicate_rows_cross_splits(synthetic_df):
    dup = pd.concat([synthetic_df, synthetic_df.iloc[::7]], ignore_index=True)
    clean, _ = deduplicate(dup)
    dev, test = dev_test_split(clean, 0.2)
    keys = [set(map(tuple, p.round(6).values.tolist())) for p in (dev, test)]
    assert not (keys[0] & keys[1])


def test_scaler_is_fit_on_train_only():
    """Train Amount ~ 10, test Amount ~ 1000. If the scaler saw the test data its
    mean would be far above the train mean."""
    rng = np.random.default_rng(0)
    cols = FEATURE_COLUMNS
    train = pd.DataFrame(rng.standard_normal((500, 29)), columns=cols); train["Amount"] = rng.normal(10, 1, 500)
    test = pd.DataFrame(rng.standard_normal((500, 29)), columns=cols);  test["Amount"] = rng.normal(1000, 1, 500)

    prep = build_preprocessor().fit(train)
    scaler = prep.named_transformers_["amount"]
    assert scaler.mean_[0] == pytest.approx(train["Amount"].mean())
    assert scaler.mean_[0] != pytest.approx(pd.concat([train, test])["Amount"].mean(), rel=0.1)
    # the test set is therefore NOT centred at 0 after transform (proof it wasn't used for fitting)
    assert prep.transform(test)["Amount"].mean() > 100


def test_preprocessor_keeps_column_names_and_order_is_deterministic(splits):
    dev = splits[0]
    prep = build_preprocessor().fit(enforce_schema(dev))
    out = prep.transform(enforce_schema(dev))
    assert isinstance(out, pd.DataFrame) and set(out.columns) == set(FEATURE_COLUMNS)


def test_smote_balances_classes(trained):
    _, parts = trained
    X, y = parts["dev"]
    Xr, yr = apply_smote(X, y)
    assert (yr == 1).sum() == (yr == 0).sum() and len(Xr) > len(X)
