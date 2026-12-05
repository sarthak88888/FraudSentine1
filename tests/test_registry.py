import mlflow
import mlflow.sklearn
import pytest
from sklearn.linear_model import LogisticRegression

from src.monitoring import registry as reg


@pytest.fixture()
def uri(tmp_path):
    u = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(u)
    mlflow.set_experiment(experiment_id=mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri()))
    return u


def log_run(uri):
    mlflow.set_tracking_uri(uri)
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(LogisticRegression().fit([[0], [1], [0], [1]], [0, 1, 0, 1]), "model")
    return run.info.run_id


def test_nothing_registered_yet(uri):
    assert reg.latest_version(uri, "m") == 0
    assert reg.get_alias_version(uri, "m", "champion") is None
    assert reg.describe(uri, "m") == {"champion": None, "candidate": None, "latest": 0}


def test_first_registration_creates_the_model_and_sets_the_alias(uri):
    v = reg.register_version(uri, "m", log_run(uri), alias=reg.CHAMPION)
    assert v == 1 and reg.get_alias_version(uri, "m", "champion") == 1 and reg.latest_version(uri, "m") == 1


def test_versions_increment_and_aliases_move_independently(uri):
    v1 = reg.register_version(uri, "m", log_run(uri), alias=reg.CHAMPION)
    v2 = reg.register_version(uri, "m", log_run(uri), alias=reg.CANDIDATE)
    assert (v1, v2) == (1, 2)
    assert reg.describe(uri, "m") == {"champion": 1, "candidate": 2, "latest": 2}


def test_promote_moves_champion_and_releases_the_candidate_alias(uri):
    reg.register_version(uri, "m", log_run(uri), alias=reg.CHAMPION)
    v2 = reg.register_version(uri, "m", log_run(uri), alias=reg.CANDIDATE)
    reg.promote(uri, "m", v2)
    assert reg.describe(uri, "m") == {"champion": 2, "candidate": None, "latest": 2}


def test_promote_keeps_a_different_candidate_alias(uri):
    reg.register_version(uri, "m", log_run(uri), alias=reg.CHAMPION)
    v2 = reg.register_version(uri, "m", log_run(uri))
    reg.register_version(uri, "m", log_run(uri), alias=reg.CANDIDATE)          # v3 is the candidate
    reg.promote(uri, "m", v2)
    assert reg.describe(uri, "m") == {"champion": 2, "candidate": 3, "latest": 3}


def test_set_alias_and_tags(uri):
    v = reg.register_version(uri, "m", log_run(uri), tags={"note": "x"})
    reg.set_alias(uri, "m", "champion", v)
    assert reg.get_alias_version(uri, "m", "champion") == v
