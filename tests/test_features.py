import fakeredis
import pytest

from src.streaming.cards import assign_card_ids
from src.streaming.features import RedisFeatureStore


@pytest.fixture()
def store():
    return RedisFeatureStore(fakeredis.FakeRedis(), windows=[60, 3600])


def test_first_transaction_has_no_history(store):
    f = store.update_and_get([("c1", "t1", 1000.0, 50.0)])[0]
    assert f == {"card_txn_count_60s": 0, "card_amount_sum_60s": 0.0, "card_txn_count_3600s": 0, "card_amount_sum_3600s": 0.0}


def test_history_counts_and_sums_by_window(store):
    store.update_and_get([("c1", "t1", 1000.0, 10.0)])
    store.update_and_get([("c1", "t2", 1030.0, 20.0)])
    f = store.update_and_get([("c1", "t3", 1100.0, 99.0)])[0]      # t2 is 70s ago, t1 is 100s ago
    assert f["card_txn_count_60s"] == 0 and f["card_txn_count_3600s"] == 2
    assert f["card_amount_sum_3600s"] == 30.0


def test_cards_are_isolated(store):
    store.update_and_get([("c1", "t1", 1000.0, 10.0)])
    assert store.update_and_get([("c2", "t2", 1001.0, 5.0)])[0]["card_txn_count_60s"] == 0


def test_two_transactions_of_one_card_in_the_same_batch_see_each_other_in_order(store):
    a, b = store.update_and_get([("c1", "t1", 1000.0, 10.0), ("c1", "t2", 1001.0, 5.0)])
    assert a["card_txn_count_60s"] == 0 and b["card_txn_count_60s"] == 1 and b["card_amount_sum_60s"] == 10.0


def test_redelivery_of_the_same_transaction_does_not_double_count(store):
    store.update_and_get([("c1", "t1", 1000.0, 10.0)])
    again = store.update_and_get([("c1", "t1", 1000.0, 10.0)])[0]     # Kafka re-delivered t1
    assert again["card_txn_count_60s"] == 0                           # it is not its own history
    nxt = store.update_and_get([("c1", "t2", 1010.0, 1.0)])[0]
    assert nxt["card_txn_count_60s"] == 1                             # and t1 is stored once, not twice


def test_expired_entries_are_trimmed_and_keys_have_a_ttl(store):
    store.update_and_get([("c1", "old", 0.0, 10.0)])
    f = store.update_and_get([("c1", "new", 10_000.0, 1.0)])[0]       # 10,000 s later: outside every window
    assert f["card_txn_count_3600s"] == 0
    assert store.r.zcard("card:c1:txns") == 1                         # the old member was removed
    assert 0 < store.r.ttl("card:c1:txns") <= 7200


def test_feature_names_match_output(store):
    f = store.update_and_get([("c1", "t1", 1.0, 1.0)])[0]
    assert set(f) == set(store.feature_names())


def test_card_ids_are_deterministic_in_range_and_skewed():
    a = assign_card_ids(20000, n_cards=1000, seed=1)
    assert (a == assign_card_ids(20000, n_cards=1000, seed=1)).all()
    assert a.min() >= 0 and a.max() < 1000
    assert (a < 50).mean() > 0.30                                      # the 5% heavy cards get >30% of traffic
