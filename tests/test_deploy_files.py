"""Static consistency of the deployment files (compose, Dockerfiles, Prometheus, .env.example).
No Docker needed: these catch the wiring mistakes (port, host name, missing service) that otherwise show up only when
`docker compose up` fails. They do NOT prove the stack runs; that needs Docker."""
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _yaml(rel):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def compose():
    return _yaml("docker-compose.yml")


@pytest.fixture(scope="module")
def services(compose):
    return compose["services"]


def _ports(svc):
    """[(host, container)] from 'H:C' or 'IP:H:C' strings."""
    out = []
    for p in svc.get("ports", []):
        parts = str(p).split(":")
        out.append((int(parts[-2]), int(parts[-1])))
    return out


def _env(svc):
    env = svc.get("environment", {})
    if isinstance(env, list):
        env = dict(e.split("=", 1) for e in env)
    return {k: str(v) for k, v in env.items()}


def _dockerfile(name):
    text = (ROOT / "docker" / name).read_text(encoding="utf-8")
    return text.replace("\\\n", " ")


def _cmd(text, keyword):
    m = re.search(rf"^{keyword}\s+(\[.*\])\s*$", text, re.M)
    return json.loads(m.group(1)) if m else None


def test_compose_has_expected_services(services):
    assert {"kafka", "redis", "mlflow", "api", "consumer", "trainer", "producer", "prometheus", "grafana"} <= set(services)


def test_depends_on_targets_exist(services):
    for name, svc in services.items():
        dep = svc.get("depends_on", {})
        for target in (dep if isinstance(dep, list) else dep.keys()):
            assert target in services, f"{name} depends on missing service {target}"


def test_depends_on_healthy_targets_have_a_healthcheck(services):
    for name, svc in services.items():
        for target, cond in (svc.get("depends_on") or {}).items():
            if isinstance(cond, dict) and cond.get("condition") == "service_healthy":
                assert "healthcheck" in services[target], f"{name} waits for {target}, which has no healthcheck"


def test_host_ports_are_unique(services):
    seen = {}
    for name, svc in services.items():
        for host, _ in _ports(svc):
            assert host not in seen, f"host port {host} used by {seen[host]} and {name}"
            seen[host] = name


def test_kafka_internal_listener_matches_consumer_bootstrap(services):
    adv = dict(x.split("://") for x in _env(services["kafka"])["KAFKA_ADVERTISED_LISTENERS"].split(","))
    assert _env(services["consumer"])["KAFKA_BOOTSTRAP_SERVERS"] == adv["INTERNAL"]
    for name in ("trainer", "producer"):
        assert _env(services[name])["KAFKA_BOOTSTRAP_SERVERS"] == adv["INTERNAL"]
    listeners = _env(services["kafka"])["KAFKA_LISTENERS"]
    assert f"INTERNAL://:{adv['INTERNAL'].split(':')[1]}" in listeners


def test_kafka_external_listener_matches_infra_compose_and_config(services):
    adv = dict(x.split("://") for x in _env(services["kafka"])["KAFKA_ADVERTISED_LISTENERS"].split(","))
    infra = _yaml("docker-compose.infra.yml")["services"]["kafka"]
    host_port = _ports(infra)[0][0]
    default = _yaml("config/config.yaml")["streaming"]["bootstrap_servers"]
    assert adv["EXTERNAL"] == f"localhost:{host_port}" == default
    assert (host_port, host_port) in _ports(services["kafka"])


def test_kafka_has_a_protocol_for_every_listener(services):
    env = _env(services["kafka"])
    names = {x.split("://")[0] for x in env["KAFKA_LISTENERS"].split(",")}
    protos = {x.split(":")[0] for x in env["KAFKA_LISTENER_SECURITY_PROTOCOL_MAP"].split(",")}
    assert names <= protos
    assert env["KAFKA_INTER_BROKER_LISTENER_NAME"] in names


def test_prometheus_targets_match_compose(services):
    cfg = _yaml("docker/prometheus/prometheus.yml")
    targets = {}
    for job in cfg["scrape_configs"]:
        assert job.get("metrics_path", "/metrics") == "/metrics"
        for t in job["static_configs"][0]["targets"]:
            targets[job["job_name"]] = t
    host, port = targets["fraudsentinel-api"].split(":")
    assert host == "api" and (int(port) in [c for _, c in _ports(services["api"])])
    host, port = targets["fraudsentinel-consumer"].split(":")
    assert host == "consumer" and int(port) == int(_env(services["consumer"])["METRICS_PORT"])
    assert int(port) in [c for _, c in _ports(services["consumer"])]
    assert targets["prometheus"] == "localhost:9090"
    assert 9090 in [c for _, c in _ports(services["prometheus"])]
    mount = [v for v in services["prometheus"]["volumes"] if "prometheus.yml" in v]
    assert mount and mount[0].split(":")[0] == "./docker/prometheus/prometheus.yml"


def test_mlflow_uri_matches_mlflow_service(services):
    uri = _env(services["consumer"])["MLFLOW_TRACKING_URI"]
    m = re.fullmatch(r"http://([\w-]+):(\d+)", uri)
    assert m and m.group(1) == "mlflow"
    port = int(m.group(2))
    assert port in [c for _, c in _ports(services["mlflow"])]
    cmd = services["mlflow"]["command"]
    cmd = cmd if isinstance(cmd, str) else " ".join(cmd)
    assert f"--port {port}" in cmd and "--serve-artifacts" in cmd
    assert f"localhost:{port}/health" in json.dumps(services["mlflow"]["healthcheck"]["test"])
    for name in ("trainer", "producer", "consumer"):
        assert _env(services[name]).get("MLFLOW_TRACKING_URI", uri) == uri


def test_api_dockerfile_is_single_worker_with_healthcheck():
    text = _dockerfile("Dockerfile.api")
    cmd = _cmd(text, "CMD")
    assert cmd[cmd.index("--workers") + 1] == "1"
    assert re.search(r"^HEALTHCHECK\b", text, re.M)
    code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    assert "curl" not in code


@pytest.mark.parametrize("name", ["Dockerfile.api", "Dockerfile.consumer"])
def test_dockerfiles_run_as_non_root(name):
    text = _dockerfile(name)
    users = [(m.start(), m.group(1)) for m in re.finditer(r"^USER\s+(\S+)", text, re.M)]
    assert users and users[-1][1] not in ("root", "0")
    assert users[-1][0] < text.index("\nCMD ")


def test_consumer_dockerfile_exposes_metrics_port_and_has_healthcheck(services):
    text = _dockerfile("Dockerfile.consumer")
    assert re.search(r"^HEALTHCHECK\b", text, re.M)
    assert f"EXPOSE {int(_env(services['consumer'])['METRICS_PORT'])}" in text


def test_dockerfile_copies_exist():
    for name in ("Dockerfile.api", "Dockerfile.consumer"):
        for src in re.findall(r"^COPY\s+(\S+)\s+\S+", _dockerfile(name), re.M):
            assert (ROOT / src).exists(), f"{name}: COPY {src} not found"


def test_compose_build_files_exist(services):
    for name, svc in services.items():
        if "build" in svc:
            assert (ROOT / svc["build"]["dockerfile"]).is_file(), name


def test_dockerignore_excludes_heavy_and_private_paths():
    lines = {ln.strip().rstrip("/") for ln in (ROOT / ".dockerignore").read_text().splitlines() if ln.strip()}
    for needed in (".venv", "data", "models", "mlruns", "reports"):
        assert needed in lines, f".dockerignore must exclude {needed}"


def test_every_compose_variable_is_in_env_example_or_has_a_default():
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    env_keys = {ln.split("=", 1)[0].strip() for ln in (ROOT / ".env.example").read_text().splitlines()
                if "=" in ln and not ln.lstrip().startswith("#")}
    found = re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)([^}]*)\}", text)
    assert found, "expected at least one ${VAR}"
    for var, rest in found:
        assert var in env_keys or re.match(r":?-", rest), f"${{{var}}} has no default and is not in .env.example"


def test_one_shot_jobs_are_profile_gated(services):
    assert services["trainer"]["profiles"] == ["train"] and services["producer"]["profiles"] == ["demo"]
    for name in ("kafka", "redis", "mlflow", "api", "consumer", "prometheus", "grafana"):
        assert "profiles" not in services[name]


def test_models_mounted_read_only_only_for_api(services):
    assert "./models:/app/models:ro" in services["api"]["volumes"]
    assert "./models:/app/models" in services["consumer"]["volumes"]


def test_kafka_controller_listener_names_its_host_and_matches_the_quorum_voter(services):
    """An empty controller host makes Kafka resolve the container-id hostname, which failed on Docker Desktop."""
    kafka = services["kafka"]
    env = _env(kafka)
    assert kafka["hostname"] == "kafka"
    listeners = dict(x.split("://") for x in env["KAFKA_LISTENERS"].split(","))
    host, port = listeners["CONTROLLER"].split(":")
    assert host == kafka["hostname"]
    voter = env["KAFKA_CONTROLLER_QUORUM_VOTERS"].split("@")[1]
    assert voter == f"{host}:{port}"
