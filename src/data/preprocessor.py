"""
src/data/preprocessor.py
------------------------
Data loading, de-duplication, time-ordered splitting, and the preprocessing
transformer. Everything that LEARNS from data (scaler, SMOTE) is fit on the
training split only.
"""

import logging
from typing import Tuple

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from src.schema import AMOUNT_COLUMN, PCA_COLUMNS, TARGET_COLUMN, TIME_COLUMN

logger = logging.getLogger(__name__)


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_fraud = int(df[TARGET_COLUMN].sum())
    logger.info("Loaded %s rows, %s fraud (%.4f%%)", f"{len(df):,}", n_fraud, 100 * n_fraud / len(df))
    return df


def deduplicate(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Drop exact duplicate rows (all columns identical) BEFORE splitting, so the
    same transaction cannot land in both train and test.
    """
    out = df.drop_duplicates(keep="first")
    removed = len(df) - len(out)
    logger.info("Removed %s duplicate rows", f"{removed:,}")
    return out, removed


def dev_test_split(df: pd.DataFrame, test_frac: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological split: sort by Time; the earliest (1 - test_frac) of rows is the
    DEVELOPMENT set (all model selection, calibration and threshold work happens
    there, using time-ordered cross-validation); the latest test_frac is the TEST
    set, touched once at the end for the final report.

    Why not a random split: in production the model scores FUTURE transactions;
    a random split lets it train on rows from the same moments it is tested on.

    Why one test block plus CV instead of fixed train/val/test: with ~500 frauds
    in total, a fixed validation slice holds only a few dozen, too few to choose
    a model or a threshold reliably (Phase 1 on the real data: 33 val frauds).
    """
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1.")
    df = df.sort_values(TIME_COLUMN, kind="stable")
    i_test = round(len(df) * (1 - test_frac))     # round(): int() loses a row to float error
    dev, test = df.iloc[:i_test], df.iloc[i_test:]

    for name, part in (("dev", dev), ("test", test)):
        n_fraud = int(part[TARGET_COLUMN].sum())
        logger.info("%-4s rows=%s fraud=%s Time=[%s, %s]", name, f"{len(part):,}", n_fraud,
                    part[TIME_COLUMN].min(), part[TIME_COLUMN].max())
        if n_fraud == 0:
            raise ValueError(f"The {name} split has no fraud rows; metrics would be undefined.")

    assert dev[TIME_COLUMN].max() <= test[TIME_COLUMN].min()
    return dev, test


def build_preprocessor() -> ColumnTransformer:
    """
    Scale Amount; pass V1-V28 through (already PCA outputs). Not fitted here:
    the caller fits it on the training split only. Output is a DataFrame that
    keeps column names (needed by XGBoost and SHAP).
    """
    prep = ColumnTransformer(
        [
            ("amount", StandardScaler(), [AMOUNT_COLUMN]),
            ("pca", "passthrough", PCA_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )
    prep.set_output(transform="pandas")
    return prep


def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """Oversample the minority class. Call ONLY on the training split."""
    k = min(5, int(y.sum()) - 1)            # SMOTE needs more minority rows than neighbours
    if k < 1:
        raise ValueError("Too few fraud rows to run SMOTE.")
    X_res, y_res = SMOTE(random_state=random_state, k_neighbors=k).fit_resample(X, y)
    logger.info("SMOTE: legit=%s fraud=%s", f"{(y_res == 0).sum():,}", f"{(y_res == 1).sum():,}")
    return X_res, y_res
