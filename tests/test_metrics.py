import logging
import socket
import urllib.request

import pytest
from prometheus_client.parser import text_string_to_metric_families

from src.metrics import ApiMetrics, consumer_registry, start_consumer_metrics_server


def samples(text):
    """{(sample name, frozenset(labels)): value} from Prometheus exposition text (an independent parser)."""
    out = {}
    for family in text_string_to_metric_families(text if isinstance(text, str) else text.decode()):
        for s in family.samples:
            out[(s.name, frozenset(s.labels.items()))] = s.value
    return out


def value(text, name, **labels):
    return samples(text).get((name, frozenset(labels.items())))


# ── API metrics ──────────────────────────────────────────────────────────────
def test_api_metrics_start_with_no_model_and_no_traffic():
    m = ApiMetrics()
    text = m.render()
    assert value(text, "fraudsentinel_api_model_loaded") == 0 and value(text, "fraudsentinel_api_model_version") == 0
    assert value(text, "fraudsentinel_api_alerts_total") == 0 and value(text, "fraudsentinel_api_model_reloads_total") == 0
    assert value(text, "fraudsentinel_api_start_time_seconds") > 1_600_000_000


def test_predictions_are_counted_per_risk_tier_and_alerts_separately():
    m = ApiMetrics()
    for tier in ("LOW", "LOW", "MEDIUM", "HIGH"):
        m.predictions.labels(tier).inc()
    m.alerts.inc(2)
    text = m.render()
    assert value(text, "fraudsentinel_api_predictions_total", risk_level="LOW") == 2
    assert value(text, "fraudsentinel_api_predictions_total", risk_level="MEDIUM") == 1
    assert value(text, "fraudsentinel_api_predictions_total", risk_level="HIGH") == 1 and value(text, "fraudsentinel_api_alerts_total") == 2


def test_requests_are_counted_by_route_and_status_class_and_timed():
    m = ApiMetrics()
    m.observe_request("/predict", 200, 0.004)
    m.observe_request("/predict", 200, 0.3)
    m.observe_request("/predict", 422, 0.001)
    m.observe_request("unmatched", 404, 0.0005)
    text = m.render()
    assert value(text, "fraudsentinel_api_requests_total", endpoint="/predict", status="2xx") == 2
    assert value(text, "fraudsentinel_api_requests_total", endpoint="/predict", status="4xx") == 1
    assert value(text, "fraudsentinel_api_requests_total", endpoint="unmatched", status="4xx") == 1
    assert value(text, "fraudsentinel_api_request_seconds_count", endpoint="/predict") == 3
    assert value(text, "fraudsentinel_api_request_seconds_sum", endpoint="/predict") == pytest.approx(0.305)
    assert value(text, "fraudsentinel_api_request_seconds_bucket", endpoint="/predict", le="0.005") == 2      # 0.004 and 0.001
    assert value(text, "fraudsentinel_api_request_seconds_bucket", endpoint="/predict", le="0.5") == 3
    assert value(text, "fraudsentinel_api_request_seconds_bucket", endpoint="/predict", le="+Inf") == 3


def test_status_classes_cover_every_range():
    m = ApiMetrics()
    for code in (200, 204, 301, 404, 422, 500, 503):
        m.observe_request("/x", code, 0.001)
    text = m.render()
    assert [value(text, "fraudsentinel_api_requests_total", endpoint="/x", status=s) for s in ("2xx", "3xx", "4xx", "5xx")] == [2, 1, 2, 2]


def test_model_gauges_and_reload_counter():
    m = ApiMetrics()
    m.set_model(3, reloaded=False)
    text = m.render()
    assert value(text, "fraudsentinel_api_model_loaded") == 1 and value(text, "fraudsentinel_api_model_version") == 3
    assert value(text, "fraudsentinel_api_model_reloads_total") == 0                      # the first load is not a RELOAD
    m.set_model(4, reloaded=True)
    assert value(m.render(), "fraudsentinel_api_model_version") == 4 and value(m.render(), "fraudsentinel_api_model_reloads_total") == 1
    m.set_model(None, reloaded=False)                                                     # a bundle without a version
    assert value(m.render(), "fraudsentinel_api_model_version") == 0 and value(m.render(), "fraudsentinel_api_model_loaded") == 1
    m.clear_model()
    assert value(m.render(), "fraudsentinel_api_model_loaded") == 0 and value(m.render(), "fraudsentinel_api_model_version") == 0


def test_two_instances_do_not_share_state():
    a, b = ApiMetrics(), ApiMetrics()
    a.alerts.inc(5)
    assert value(b.render(), "fraudsentinel_api_alerts_total") == 0


# ── consumer metrics ─────────────────────────────────────────────────────────
class FakeService:
    def __init__(self):
        self.metrics = {"batches": 7, "messages": 700, "scored": 690, "alerts": 12, "dead_letters": 10, "feature_errors": 3,
                        "model_reloads": 1, "monitor_errors": 2}
        self.timing = {"poll_s": 1.5, "process_s": 4.0, "score_s": 2.0, "features_s": 1.0, "emit_s": 0.5, "monitor_s": 0.25,
                       "reload_s": 0.125, "flush_s": 0.75, "commit_s": 0.0625}
        self.model_version, self.last_batch_at, self.last_poll_at = 3, 1_700_000_100.0, 1_700_000_105.0


class FakeMonitor:
    def __init__(self, report=None):
        self.checks_run, self.retrains_launched, self.rows_in_window, self.last_report = 4, 1, 5000, report


REPORT = {"drift_detected": True, "performance_degraded": False,
          "features": [{"drifted": True}, {"drifted": True}, {"drifted": False}, {"drifted": True}],
          "score": {"psi": 0.37}, "alert_rate": {"live": 0.248, "reference": 0.0225}}


def scrape(service, monitor=None):
    from prometheus_client import generate_latest
    return generate_latest(consumer_registry(service, monitor)).decode()


def test_the_service_counters_become_prometheus_counters_named_total():
    text = scrape(FakeService())
    for key, expected in (("batches", 7), ("messages", 700), ("scored", 690), ("alerts", 12), ("dead_letters", 10),
                          ("feature_errors", 3), ("model_reloads", 1), ("monitor_errors", 2)):
        assert value(text, f"fraudsentinel_consumer_{key}_total") == expected, key


def test_phase_timings_are_labelled_without_the_s_suffix():
    text = scrape(FakeService())
    assert value(text, "fraudsentinel_consumer_seconds_total", phase="score") == 2.0
    assert value(text, "fraudsentinel_consumer_seconds_total", phase="monitor") == 0.25
    assert value(text, "fraudsentinel_consumer_seconds_total", phase="commit") == 0.0625
    assert len([k for k in samples(text) if k[0] == "fraudsentinel_consumer_seconds_total"]) == 9


def test_model_version_and_heartbeats_are_gauges():
    text = scrape(FakeService())
    assert value(text, "fraudsentinel_consumer_model_version") == 3
    assert value(text, "fraudsentinel_consumer_last_batch_timestamp_seconds") == 1_700_000_100.0
    assert value(text, "fraudsentinel_consumer_last_poll_timestamp_seconds") == 1_700_000_105.0
    assert value(text, "fraudsentinel_consumer_start_time_seconds") > 1_600_000_000


def test_unknown_version_and_no_heartbeat_yet_read_as_zero():
    svc = FakeService()
    svc.model_version = svc.last_batch_at = svc.last_poll_at = None
    text = scrape(svc)
    assert value(text, "fraudsentinel_consumer_model_version") == 0
    assert value(text, "fraudsentinel_consumer_last_batch_timestamp_seconds") == 0
    assert value(text, "fraudsentinel_consumer_last_poll_timestamp_seconds") == 0


def test_without_a_monitor_only_the_enabled_flag_is_reported():
    s = samples(scrape(FakeService()))
    assert s[("fraudsentinel_drift_monitoring_enabled", frozenset())] == 0
    assert not [k for k in s if k[0].startswith("fraudsentinel_drift_") and k[0] != "fraudsentinel_drift_monitoring_enabled"]


def test_a_monitor_that_has_not_checked_yet_reports_counters_but_no_verdict():
    s = samples(scrape(FakeService(), FakeMonitor(report=None)))
    assert s[("fraudsentinel_drift_monitoring_enabled", frozenset())] == 1
    assert s[("fraudsentinel_drift_checks_total", frozenset())] == 4 and s[("fraudsentinel_drift_retrainings_launched_total", frozenset())] == 1
    assert s[("fraudsentinel_drift_window_rows", frozenset())] == 5000
    assert ("fraudsentinel_drift_detected", frozenset()) not in s


def test_the_last_drift_report_is_exposed():
    text = scrape(FakeService(), FakeMonitor(REPORT))
    assert value(text, "fraudsentinel_drift_detected") == 1 and value(text, "fraudsentinel_drift_performance_degraded") == 0
    assert value(text, "fraudsentinel_drift_features_drifted") == 3 and value(text, "fraudsentinel_drift_score_psi") == 0.37
    assert value(text, "fraudsentinel_drift_alert_rate") == 0.248 and value(text, "fraudsentinel_drift_alert_rate_reference") == 0.0225


def test_every_scrape_reads_the_live_service_not_a_snapshot():
    svc = FakeService()
    reg = consumer_registry(svc)
    from prometheus_client import generate_latest
    assert value(generate_latest(reg).decode(), "fraudsentinel_consumer_alerts_total") == 12
    svc.metrics["alerts"] = 99
    assert value(generate_latest(reg).decode(), "fraudsentinel_consumer_alerts_total") == 99


def test_a_drift_verdict_flips_with_the_report():
    mon = FakeMonitor(REPORT)
    reg = consumer_registry(FakeService(), mon)
    from prometheus_client import generate_latest
    assert value(generate_latest(reg).decode(), "fraudsentinel_drift_detected") == 1
    mon.last_report = {**REPORT, "drift_detected": False, "performance_degraded": True}
    text = generate_latest(reg).decode()
    assert value(text, "fraudsentinel_drift_detected") == 0 and value(text, "fraudsentinel_drift_performance_degraded") == 1


# ── the server ───────────────────────────────────────────────────────────────
def test_the_metrics_server_is_started_with_the_registry_on_the_given_port():
    seen = {}
    reg = start_consumer_metrics_server(9123, FakeService(), starter=lambda port, registry: seen.update(port=port, registry=registry))
    assert seen["port"] == 9123 and seen["registry"] is reg and reg is not None


def test_a_busy_port_is_logged_and_never_stops_the_consumer(caplog):
    def busy(port, registry):
        raise OSError("address already in use")
    with caplog.at_level(logging.WARNING):
        assert start_consumer_metrics_server(9123, FakeService(), starter=busy) is None
    assert "could not start on port 9123" in caplog.text and "continuing without it" in caplog.text


def test_the_real_server_answers_over_http():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    start_consumer_metrics_server(port, FakeService(), FakeMonitor(REPORT))
    body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    assert value(body, "fraudsentinel_consumer_batches_total") == 7 and value(body, "fraudsentinel_drift_detected") == 1


def test_clearing_a_model_that_had_a_version_resets_the_version_gauge():
    m = ApiMetrics()
    m.set_model(4, reloaded=False)
    assert value(m.render(), "fraudsentinel_api_model_version") == 4
    m.clear_model()
    assert value(m.render(), "fraudsentinel_api_model_version") == 0 and value(m.render(), "fraudsentinel_api_model_loaded") == 0
