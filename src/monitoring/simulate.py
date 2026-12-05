"""
src/monitoring/simulate.py
--------------------------
A SYNTHETIC fraud world with a known ground truth, used to test and demonstrate drift detection and
retraining. Its columns are the Kaggle layout (Time, V1..V28, Amount, Class), so the real loading,
splitting and training code runs on it unchanged.

Why synthetic: on the real Kaggle file there is no way to know that a drift is "real" or that a
retrained model is "really" better. Here we KNOW:
  * legitimate rows: every V column ~ N(0, 1)
  * fraud rows: the same, plus a mean shift on a few columns (FRAUD_SIGNATURE)
  * drift: a mean shift added to ALL rows (legitimate and fraud alike) in other columns
          (DEFAULT_DRIFT). It makes yesterday's legitimate traffic look like yesterday's fraud to a model
          that was never told the world moved: V14 of a new legitimate row is about -2.5, which is where the
          old model has learnt to look for fraud. V17 is shifted too but is not part of the fraud signature,
          so a model trained on both worlds can tell them apart.
Nothing here is claimed about real fraud; it is a test bench.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.schema import FEATURE_COLUMNS, TARGET_COLUMN, TIME_COLUMN

FRAUD_SIGNATURE: Dict[str, float] = {"V14": -3.0, "V4": 2.0, "V12": -2.0, "V10": -1.5}
DEFAULT_DRIFT: Dict[str, float] = {"V14": -2.5, "V4": 1.5, "V17": 1.5, "V10": -1.0}
V_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("V")]


def synthetic_world(n: int, fraud_rate: float = 0.01, seed: int = 0, time_start: float = 0.0,
                    drift: Optional[Dict[str, float]] = None,
                    signature: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """
    n rows, exactly round(n * fraud_rate) of them fraud, at random positions. Time increases by about one
    second per row from `time_start`. `drift` shifts the mean of the named columns for ALL rows; `signature`
    (default FRAUD_SIGNATURE) shifts them for fraud rows only.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 <= fraud_rate <= 1.0:
        raise ValueError("fraud_rate must be between 0 and 1")
    signature = FRAUD_SIGNATURE if signature is None else signature
    for name, shifts in (("signature", signature), ("drift", drift or {})):
        unknown = [c for c in shifts if c not in V_COLUMNS]
        if unknown:
            raise ValueError(f"{name} names unknown columns: {unknown}")
    rng = np.random.default_rng(seed)
    n_fraud = int(round(n * fraud_rate))
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, size=n_fraud, replace=False)] = 1

    V = rng.standard_normal((n, len(V_COLUMNS)))
    df = pd.DataFrame(V, columns=V_COLUMNS)
    for col, shift in signature.items():
        df.loc[y == 1, col] += shift
    for col, shift in (drift or {}).items():
        df[col] += shift

    amount = np.where(y == 1, rng.lognormal(4.0, 1.1, n), rng.lognormal(3.2, 1.1, n))
    df[TIME_COLUMN] = time_start + np.sort(rng.uniform(0, n, n))
    df["Amount"] = np.round(np.maximum(amount, 0.01), 2)
    df[TARGET_COLUMN] = y
    return df[[TIME_COLUMN] + FEATURE_COLUMNS + [TARGET_COLUMN]]


def to_recent_frame(world: pd.DataFrame, scores, id_prefix: str = "live") -> pd.DataFrame:
    """The labelled-rows file the drift monitor writes and retraining reads:
    id, V1..V28, Amount, score (the model's probability when the row was scored), label."""
    if len(scores) != len(world):
        raise ValueError("scores and world differ in length")
    out = world[FEATURE_COLUMNS].reset_index(drop=True).copy()
    out.insert(0, "id", [f"{id_prefix}-{i}" for i in range(len(out))])
    out["score"] = np.asarray(scores, dtype=float)
    out["label"] = world[TARGET_COLUMN].to_numpy().astype(int)
    return out
