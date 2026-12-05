"""Grafana provisioning checks, no Docker needed. The key test: every metric name (and label) used in a dashboard query
must exist in the REAL exposition text of this code (ApiMetrics + the consumer collector), so a rename or a typo cannot
silently produce an empty panel. It does not prove the panels render: that needs Grafana."""
import json
import re
from pathlib import Path

import pytest
import yaml
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families

from src.metrics import ApiMetrics, consumer_registry

ROOT = Path(__file__).resolve().parents[1]
GRAFANA = ROOT / "docker" / "grafana"


class _Service:
    metrics = {"batches": 7, "messages": 700, "scored": 690, "alerts": 12, "dead_letters": 10, "feature_errors": 3,
               "model_reloads": 1, "monitor_errors": 2}
    timing = {"poll_s": 1.5, "process_s": 4.0, "score_s": 2.0}
    model_version, last_batch_at, last_poll_at = 3, 1_700_000_100.0, 1_700_000_105.0


class _Monitor:
    checks_run, retrains_launched, rows_in_window = 4, 1, 5000
    last_report = {"drift_detected": True, "performance_degraded": False, "features": [{"drifted": True}, {"drifted": False}],
                   "score": {"psi": 0.37}, "alert_rate": {"live": 0.248, "reference": 0.0225}}


def _exposition():
    """{sample name: set of label names} from the real exporters, after some traffic so labelled series exist."""
    api = ApiMetrics()
    api.observe_request("/predict", 200, 0.01)
    for tier in ("LOW", "MEDIUM", "HIGH"):
        api.predictions.labels(tier).inc()
    api.alerts.inc()
    texts = [api.render().decode(), generate_latest(consumer_registry(_Service(), _Monitor())).decode()]
    out = {}
    for text in texts:
        for fam in text_string_to_metric_families(text):
            for s in fam.samples:
                out.setdefault(s.name, set()).update(s.labels)
    return out


@pytest.fixture(scope="module")
def dashboard():
    return json.loads((GRAFANA / "dashboards" / "fraudsentinel.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def datasource():
    return yaml.safe_load((GRAFANA / "provisioning" / "datasources" / "prometheus.yml").read_text())["datasources"][0]


@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def _exprs(dashboard):
    return [(p["title"], t["expr"]) for p in dashboard["panels"] for t in p["targets"]]


def test_dashboard_is_valid_and_has_unique_ids_and_title(dashboard):
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids)) >= 10
    assert dashboard["uid"] and dashboard["title"] == "FraudSentinel"
    assert all(p["title"] and p["targets"] for p in dashboard["panels"])


def test_panels_fit_the_24_column_grid_without_overlap(dashboard):
    boxes = [(p["gridPos"]["x"], p["gridPos"]["y"], p["gridPos"]["w"], p["gridPos"]["h"]) for p in dashboard["panels"]]
    for x, y, w, h in boxes:
        assert x >= 0 and w > 0 and h > 0 and x + w <= 24
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            apart = a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]
            assert apart, f"panels overlap: {a} {b}"


def test_every_datasource_reference_matches_the_provisioned_uid(dashboard, datasource):
    assert datasource["uid"] == "prometheus" and datasource["type"] == "prometheus"
    for p in dashboard["panels"]:
        assert p["datasource"]["uid"] == datasource["uid"], p["title"]
        for t in p["targets"]:
            assert t["datasource"]["uid"] == datasource["uid"], p["title"]


def test_datasource_url_points_at_the_prometheus_service(datasource, compose):
    m = re.fullmatch(r"http://([\w-]+):(\d+)", datasource["url"])
    assert m and m.group(1) == "prometheus"
    assert any(str(p).endswith(f":{m.group(2)}") for p in compose["prometheus"]["ports"])


def test_dashboard_provider_path_matches_the_compose_mount(compose):
    cfg = yaml.safe_load((GRAFANA / "provisioning" / "dashboards" / "dashboards.yml").read_text())
    path = cfg["providers"][0]["options"]["path"]
    mounts = {v.split(":")[1]: v.split(":")[0] for v in compose["grafana"]["volumes"] if v.startswith("./")}
    assert path in mounts and mounts[path] == "./docker/grafana/dashboards"
    assert "/etc/grafana/provisioning" in mounts and (ROOT / "docker/grafana/dashboards").is_dir()


def test_every_metric_in_the_dashboard_exists_in_the_real_exposition(dashboard):
    real = _exposition()
    for title, expr in _exprs(dashboard):
        names = re.findall(r"fraudsentinel_[a-z0-9_]+", expr)
        assert names, f"{title}: no fraudsentinel metric in {expr!r}"
        for n in names:
            assert n in real, f"{title}: {n} is not exposed (typo or renamed?)"


def test_every_label_used_in_the_dashboard_exists_on_its_metrics(dashboard):
    real = _exposition()
    for title, expr in _exprs(dashboard):
        allowed = {"le"}
        for n in re.findall(r"fraudsentinel_[a-z0-9_]+", expr):
            allowed |= real[n]
        used = set()
        for grp in re.findall(r"\bby\s*\(([^)]*)\)", expr):
            used |= {x.strip() for x in grp.split(",") if x.strip()}
        for sel in re.findall(r"\{([^}]*)\}", expr):
            used |= set(re.findall(r"(\w+)\s*(?:=~|!=|=)", sel))
        assert used <= allowed, f"{title}: unknown label(s) {used - allowed}"


def test_dashboard_covers_the_planned_metrics(dashboard):
    used = {n for _, e in _exprs(dashboard) for n in re.findall(r"fraudsentinel_[a-z0-9_]+", e)}
    required = {
        "fraudsentinel_api_model_version", "fraudsentinel_consumer_model_version", "fraudsentinel_api_requests_total",
        "fraudsentinel_api_request_seconds_bucket", "fraudsentinel_api_predictions_total", "fraudsentinel_consumer_scored_total",
        "fraudsentinel_consumer_alerts_total", "fraudsentinel_consumer_dead_letters_total", "fraudsentinel_drift_detected",
        "fraudsentinel_drift_features_drifted", "fraudsentinel_drift_score_psi", "fraudsentinel_drift_alert_rate",
        "fraudsentinel_drift_alert_rate_reference", "fraudsentinel_consumer_last_poll_timestamp_seconds",
        "fraudsentinel_consumer_seconds_total", "fraudsentinel_drift_retrainings_launched_total",
    }
    assert required <= used, f"missing from the dashboard: {sorted(required - used)}"


def test_p95_panel_uses_histogram_quantile_on_a_bucket_rate(dashboard):
    expr = next(e for t, e in _exprs(dashboard) if "p95" in t)
    assert re.search(r"histogram_quantile\(0\.95,.*rate\(fraudsentinel_api_request_seconds_bucket\[", expr) and "le" in expr


def test_counters_are_graphed_as_rates_in_timeseries_panels(dashboard):
    for p in dashboard["panels"]:
        if p["type"] != "timeseries":
            continue
        for t in p["targets"]:
            if re.search(r"fraudsentinel_\w+_total", t["expr"]):
                assert re.search(r"\b(rate|increase)\(", t["expr"]), f"{p['title']}: raw counter on a time series"
