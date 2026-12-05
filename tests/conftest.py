"""Shared fixtures. All data here is SYNTHETIC and only exercises code paths."""

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.preprocessor import dev_test_split
from src.models.fraud_detector import FraudDetector
from src.schema import FEATURE_COLUMNS, TARGET_COLUMN, enforce_schema


def make_synthetic(n: int = 4000, fraud_every: int = 40, seed: int = 0) -> pd.DataFrame:
    """Kaggle-shaped frame. Fraud rows are evenly spread over time, so every
    chronological split contains fraud (the bug in the original test fixture)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.standard_normal((n, 28)), columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", np.arange(n, dtype=float) * 10)          # strictly increasing
    df["Amount"] = rng.lognormal(3, 1, n).round(2)
    df["Class"] = 0
    fraud = np.arange(0, n, fraud_every)
    df.loc[fraud, "Class"] = 1
    df.loc[fraud, "V14"] -= 6.0                                   # learnable signal
    df.loc[fraud, "V4"] += 3.0
    return df


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    return make_synthetic()


@pytest.fixture(scope="session")
def config() -> dict:
    cfg = load_config("config/config.yaml")
    cfg["model"]["params"].update(n_estimators=40, max_depth=3)       # keep tests fast
    cfg["model"]["rf"].update(n_estimators=30)
    return cfg


@pytest.fixture(scope="session")
def splits(synthetic_df):
    return dev_test_split(synthetic_df, 0.20)          # (dev, test)


@pytest.fixture(scope="session")
def trained(config, splits):
    """A fitted FraudDetector (xgb_smote) plus the (X, y) frames of dev and test."""
    parts = {name: (enforce_schema(df), df[TARGET_COLUMN].reset_index(drop=True))
             for name, df in zip(("dev", "test"), splits)}
    det = FraudDetector(config, "xgb_smote").fit(*parts["dev"])
    return det, parts


@pytest.fixture()
def valid_features(synthetic_df) -> dict:
    return synthetic_df.iloc[1][FEATURE_COLUMNS].to_dict()


@pytest.fixture()
def decision() -> dict:
    return {"threshold": 0.5, "high_probability": 0.9}
