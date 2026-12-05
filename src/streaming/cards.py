"""
src/streaming/cards.py
----------------------
SIMULATED card ids.

The Kaggle dataset is anonymised: it has NO card or customer identifier. To demonstrate
per-card streaming features (velocity), we assign every transaction a made-up card id.
These ids carry no real information: they are random, independent of the label, and
exist only so the Redis feature pipeline has something to group by. Any feature built
on them is a DEMONSTRATION of the mechanism, not a predictive signal, which is why the
model does not use these features (see README / architecture decisions).
"""

import numpy as np


def assign_card_ids(n_rows: int, n_cards: int = 5000, seed: int = 42,
                    heavy_card_fraction: float = 0.05, heavy_traffic_share: float = 0.30) -> np.ndarray:
    """
    Deterministic fake card ids in [0, n_cards). A small group of "heavy" cards
    (5% of cards) receives 30% of the traffic, so some cards repeat often enough for
    velocity features to be non-trivial; the rest is uniform.
    """
    rng = np.random.default_rng(seed)
    n_heavy = max(1, int(n_cards * heavy_card_fraction))
    is_heavy = rng.uniform(size=n_rows) < heavy_traffic_share
    return np.where(is_heavy, rng.integers(0, n_heavy, n_rows), rng.integers(0, n_cards, n_rows))
