"""
src/schema.py
-------------
Single source of truth for the model's input features.

Every place that feeds data to the model (training, API, Kafka consumer)
goes through `enforce_schema`, so column selection and column ORDER can never
differ between training and serving.

Why `Time` is not a feature: in this dataset it is "seconds since the first
transaction in a 2-day window". It has no meaning for a live transaction, and
with a time-ordered split the test period has Time values the model never saw.
"""

import logging
from typing import Iterable, List, Mapping, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# The exact, ordered feature list the model expects.
PCA_COLUMNS: List[str] = [f"V{i}" for i in range(1, 29)]
AMOUNT_COLUMN: str = "Amount"
FEATURE_COLUMNS: List[str] = PCA_COLUMNS + [AMOUNT_COLUMN]

TIME_COLUMN: str = "Time"      # used only to order the train/val/test split
TARGET_COLUMN: str = "Class"

_warned_extras: set = set()    # so a stream does not log the same warning per message


class SchemaError(ValueError):
    """Input does not match the model's feature schema."""


RawInput = Union[pd.DataFrame, Mapping, Iterable[Mapping]]


def enforce_schema(data: RawInput) -> pd.DataFrame:
    """
    Return a float DataFrame with exactly FEATURE_COLUMNS, in that order.

    - missing feature            -> SchemaError (names the missing columns)
    - extra columns (Time, Class, ...) -> dropped, logged once (WARNING)
    - non-numeric / NaN / inf    -> SchemaError
    """
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, Mapping):
        df = pd.DataFrame([data])
    else:
        df = pd.DataFrame(list(data))

    if df.empty:
        raise SchemaError("No rows to score.")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required feature(s): {missing}")

    extras = tuple(c for c in df.columns if c not in FEATURE_COLUMNS)
    if extras:
        if extras not in _warned_extras:
            _warned_extras.add(extras)
            logger.warning("Ignoring non-feature column(s): %s", list(extras))

    out = df[FEATURE_COLUMNS]            # select AND reorder
    try:
        out = out.astype("float64")          # vectorised; raises on non-numeric text
    except (ValueError, TypeError) as exc:
        raise SchemaError(f"Non-numeric feature value: {exc}") from exc

    if not np.isfinite(out.to_numpy()).all():
        bad = [c for c in FEATURE_COLUMNS if not np.isfinite(out[c].to_numpy()).all()]
        raise SchemaError(f"NaN/inf in feature(s): {bad}")

    return out.reset_index(drop=True)
