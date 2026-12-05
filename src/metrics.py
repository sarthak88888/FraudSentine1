"""
src/metrics.py
--------------
Prometheus metrics for the two long-running processes.

  ApiMetrics       counters and a latency histogram the API updates as it serves requests. Exposed at /metrics.
  ConsumerCollector  reads the streaming service's own counters AT SCRAPE TIME, so nothing is added to the
                     scoring hot path (a scrape is a handful of dictionary reads). Exposed on its own small HTTP
                     port by start_consumer_metrics_server().

Why separate registries (not prometheus_client's global one): tests create apps and collectors repeatedly, and
the global registry refuses a second metric with the same name.

Names follow Prometheus conventions: a `fraudsentinel_` prefix, `_total` for counters (added automatically by
the client), `_seconds` for durations, base units, and LOW-cardinality labels only (risk tier, endpoint
template, status class, pipeline phase). Never a transaction id or a card id.
"""

import logging
import time
from typing import Any, Dict, Iterable, Optional

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.exposition import CONTENT_TYPE_LATEST

logger = logging.getLogger(__name__)

LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class ApiMetrics:
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.predictions = Counter("fraudsentinel_api_predictions_total", "Transactions scored by the API.",
                                   ["risk_level"], registry=r)
        self.alerts = Counter("fraudsentinel_api_alerts_total", "Transactions the API flagged as fraud.", registry=r)
        self.requests = Counter("fraudsentinel_api_requests_total", "HTTP requests by route and status class.",
                                ["endpoint", "status"], registry=r)
        self.latency = Histogram("fraudsentinel_api_request_seconds", "HTTP request duration.", ["endpoint"],
                                 buckets=LATENCY_BUCKETS, registry=r)
        self.model_version = Gauge("fraudsentinel_api_model_version", "Version of the model being served (0 = none).", registry=r)
        self.model_loaded = Gauge("fraudsentinel_api_model_loaded", "1 if a model is loaded, else 0.", registry=r)
        self.model_reloads = Counter("fraudsentinel_api_model_reloads_total", "Models hot-reloaded while running.", registry=r)
        self.started = Gauge("fraudsentinel_api_start_time_seconds", "Unix time the API process started.", registry=r)
        self.started.set(time.time())
        self.model_loaded.set(0)
        self.model_version.set(0)

    def set_model(self, version: Optional[int], reloaded: bool) -> None:
        self.model_loaded.set(1)
        self.model_version.set(version if version is not None else 0)
        if reloaded:
            self.model_reloads.inc()

    def clear_model(self) -> None:
        self.model_loaded.set(0)
        self.model_version.set(0)

    def observe_request(self, endpoint: str, status_code: int, seconds: float) -> None:
        self.requests.labels(endpoint, f"{status_code // 100}xx").inc()
        self.latency.labels(endpoint).observe(seconds)

    def render(self) -> bytes:
        return generate_latest(self.registry)


CONTENT_TYPE = CONTENT_TYPE_LATEST

# service.metrics keys -> help text (every one becomes fraudsentinel_consumer_<key>_total)
CONSUMER_COUNTERS = {
    "batches": "Micro-batches processed.",
    "messages": "Messages polled from Kafka.",
    "scored": "Transactions scored.",
    "alerts": "Transactions flagged as fraud (alerts published).",
    "dead_letters": "Messages sent to the dead-letter topic.",
    "feature_errors": "Redis feature-store failures (scoring continued without them).",
    "model_reloads": "Models hot-reloaded while running.",
    "monitor_errors": "Drift-monitoring failures (scoring was unaffected).",
}


class ConsumerCollector:
    """A custom collector: every scrape reads the live service (and drift monitor) and reports their numbers."""

    def __init__(self, service: Any, monitor: Any = None):
        self.service, self.monitor = service, monitor
        self.started = time.time()

    def collect(self) -> Iterable:
        svc = self.service
        for key, help_text in CONSUMER_COUNTERS.items():
            yield CounterMetricFamily(f"fraudsentinel_consumer_{key}", help_text, value=float(svc.metrics.get(key, 0)))
        phases = CounterMetricFamily("fraudsentinel_consumer_seconds", "Cumulative seconds spent per pipeline phase.",
                                     labels=["phase"])
        for name, seconds in svc.timing.items():
            phases.add_metric([name[:-2] if name.endswith("_s") else name], float(seconds))
        yield phases
        version = svc.model_version
        yield GaugeMetricFamily("fraudsentinel_consumer_model_version", "Version of the model being served (0 = unknown).",
                                value=float(version) if version is not None else 0.0)
        last = getattr(svc, "last_batch_at", None)
        yield GaugeMetricFamily("fraudsentinel_consumer_last_batch_timestamp_seconds",
                                "Unix time the last batch finished (0 = none yet).", value=float(last or 0.0))
        poll = getattr(svc, "last_poll_at", None)
        yield GaugeMetricFamily("fraudsentinel_consumer_last_poll_timestamp_seconds",
                                "Unix time the poll loop last ran (0 = not started). A stale value means the loop is stuck.",
                                value=float(poll or 0.0))
        yield GaugeMetricFamily("fraudsentinel_consumer_start_time_seconds", "Unix time the consumer started.", value=self.started)
        yield GaugeMetricFamily("fraudsentinel_drift_monitoring_enabled", "1 if drift monitoring is running.",
                                value=1.0 if self.monitor is not None else 0.0)
        if self.monitor is not None:
            yield from self._drift()

    def _drift(self) -> Iterable:
        mon = self.monitor
        yield CounterMetricFamily("fraudsentinel_drift_checks", "Drift checks completed.", value=float(mon.checks_run))
        yield CounterMetricFamily("fraudsentinel_drift_retrainings_launched", "Retraining processes launched.",
                                  value=float(mon.retrains_launched))
        yield GaugeMetricFamily("fraudsentinel_drift_window_rows", "Rows currently in the drift window.", value=float(mon.rows_in_window))
        report: Optional[Dict[str, Any]] = mon.last_report
        if report is None:
            return
        yield GaugeMetricFamily("fraudsentinel_drift_detected", "1 if the last check found drift.", value=1.0 if report["drift_detected"] else 0.0)
        yield GaugeMetricFamily("fraudsentinel_drift_performance_degraded", "1 if the last check found a performance drop.",
                                value=1.0 if report["performance_degraded"] else 0.0)
        yield GaugeMetricFamily("fraudsentinel_drift_features_drifted", "Features flagged in the last check.",
                                value=float(sum(f["drifted"] for f in report["features"])))
        yield GaugeMetricFamily("fraudsentinel_drift_score_psi", "Score-distribution PSI in the last check.", value=float(report["score"]["psi"]))
        yield GaugeMetricFamily("fraudsentinel_drift_alert_rate", "Alert rate in the last window.", value=float(report["alert_rate"]["live"]))
        yield GaugeMetricFamily("fraudsentinel_drift_alert_rate_reference", "Alert rate of the model's reference.",
                                value=float(report["alert_rate"]["reference"]))


def consumer_registry(service: Any, monitor: Any = None) -> CollectorRegistry:
    registry = CollectorRegistry()
    registry.register(ConsumerCollector(service, monitor))
    return registry


def start_consumer_metrics_server(port: int, service: Any, monitor: Any = None,
                                  starter=start_http_server) -> Optional[CollectorRegistry]:
    """Serve the consumer's metrics on `port` (a daemon thread). A port problem must never stop scoring: it is logged and
    the consumer runs without metrics."""
    registry = consumer_registry(service, monitor)
    try:
        starter(port, registry=registry)
    except OSError as exc:
        logger.warning("Metrics server could not start on port %s (%s); continuing without it.", port, exc)
        return None
    logger.info("Consumer metrics on http://0.0.0.0:%s/metrics", port)
    return registry


__all__ = ["ApiMetrics", "ConsumerCollector", "consumer_registry", "start_consumer_metrics_server", "CONTENT_TYPE"]
