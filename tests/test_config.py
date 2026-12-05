import yaml

from src.config import load_config


def write(tmp_path, data):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_the_file_value_is_used_when_no_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert load_config(write(tmp_path, {"mlflow": {"tracking_uri": "sqlite:///a.db"}}))["mlflow"]["tracking_uri"] == "sqlite:///a.db"


def test_the_environment_overrides_the_mlflow_address(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    cfg = load_config(write(tmp_path, {"mlflow": {"tracking_uri": "sqlite:///a.db", "experiment_name": "X"}}))
    assert cfg["mlflow"] == {"tracking_uri": "http://mlflow:5000", "experiment_name": "X"}


def test_an_empty_override_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    assert load_config(write(tmp_path, {"mlflow": {"tracking_uri": "sqlite:///a.db"}}))["mlflow"]["tracking_uri"] == "sqlite:///a.db"


def test_a_config_without_an_mlflow_section_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    assert load_config(write(tmp_path, {"model": {"x": 1}})) == {"model": {"x": 1}}


def test_fraud_config_still_selects_the_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("FRAUD_CONFIG", write(tmp_path, {"marker": 42}))
    assert load_config() == {"marker": 42}
