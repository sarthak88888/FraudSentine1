import json
import socket
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import healthcheck as hc
from src.healthcheck import POLL_METRIC, check_api, check_consumer

OK = {"status": "healthy", "service": "FraudSentinel", "model_loaded": True, "model_version": 3}


def api(body):
    return check_api("http://x/health", fetch=lambda url, t: body if isinstance(body, str) else json.dumps(body))


# ── API ──────────────────────────────────────────────────────────────────────
def test_api_is_healthy_when_it_answers_healthy_with_a_model():
    assert api(OK) == (True, "healthy, model v3")


@pytest.mark.parametrize("body, why", [
    ({**OK, "model_loaded": False, "model_version": None}, "no model loaded"),
    ({**OK, "status": "degraded"}, "status is 'degraded'"),
    ({"service": "x"}, "status is None"),
    ({"status": "healthy"}, "no model loaded"),
])
def test_api_is_unhealthy_for_a_bad_body(body, why):
    ok, msg = api(body)
    assert ok is False and msg == why


@pytest.mark.parametrize("exc", [urllib.error.URLError("refused"), ConnectionResetError("reset"), RuntimeError("HTTP 500")])
def test_api_is_unhealthy_when_unreachable(exc):
    def boom(url, t):
        raise exc
    ok, msg = check_api("http://x", fetch=boom)
    assert ok is False and msg.startswith("unreachable")


def test_api_is_unhealthy_when_the_answer_is_not_json():
    ok, msg = api("<html>oops</html>")
    assert ok is False and msg.startswith("unreachable")


def test_the_api_url_and_timeout_are_passed_to_fetch():
    seen = []
    check_api("http://api:8000/health", timeout=1.5, fetch=lambda u, t: seen.append((u, t)) or json.dumps(OK))
    assert seen == [("http://api:8000/health", 1.5)]


# ── consumer ─────────────────────────────────────────────────────────────────
def page(beat, extra=True):
    lines = ["# HELP something", "fraudsentinel_consumer_last_batch_timestamp_seconds 1.0",
             'fraudsentinel_consumer_seconds_total{phase="score"} 2.0'] if extra else []
    if beat is not None:
        lines.append(f"{POLL_METRIC} {beat}")
    return "\n".join(lines) + "\n"


def consumer(beat, now=1000.0, max_age=60.0, **kw):
    return check_consumer("http://x/metrics", max_age, fetch=lambda u, t: page(beat, **kw), now=lambda: now)


def test_a_recent_heartbeat_is_healthy():
    ok, msg = consumer(990.0)
    assert ok is True and msg == "poll loop ran 10.0s ago"


def test_a_stale_heartbeat_means_the_loop_is_stuck():
    ok, msg = consumer(900.0)
    assert ok is False and msg == "poll loop stalled: last ran 100s ago (limit 60s)"


def test_the_limit_is_inclusive():
    assert consumer(940.0)[0] is True                                   # exactly 60 s ago
    assert consumer(939.0)[0] is False                                  # 61 s ago


def test_a_loop_that_never_started_is_unhealthy():
    assert consumer(0.0) == (False, "the poll loop has not started yet")


def test_a_page_without_the_heartbeat_is_unhealthy():
    ok, msg = consumer(None)
    assert ok is False and POLL_METRIC in msg and "not exposed" in msg


def test_other_metrics_are_not_mistaken_for_the_heartbeat():
    """last_batch_timestamp is OLD but the poll heartbeat is fresh: an idle consumer must be healthy."""
    text = "fraudsentinel_consumer_last_batch_timestamp_seconds 1.0\n" + f"{POLL_METRIC} 995.0\n"
    assert check_consumer("u", 60, fetch=lambda u, t: text, now=lambda: 1000.0)[0] is True


def test_the_metric_name_must_match_exactly_not_by_prefix():
    text = f"{POLL_METRIC}_old 995.0\n"
    assert check_consumer("u", 60, fetch=lambda u, t: text, now=lambda: 1000.0)[0] is False


def test_an_unreachable_consumer_is_unhealthy():
    def boom(url, t):
        raise urllib.error.URLError("connection refused")
    ok, msg = check_consumer("u", fetch=boom)
    assert ok is False and msg.startswith("unreachable")


# ── command line ─────────────────────────────────────────────────────────────
def test_command_line_exit_codes_and_defaults(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(hc, "check_api", lambda url, *a, **k: calls.append(("api", url)) or (True, "fine"))
    monkeypatch.setattr(hc, "check_consumer", lambda url, age, *a, **k: calls.append(("consumer", url, age)) or (False, "stuck"))
    assert hc.main(["api"]) == 0 and "healthy: fine" in capsys.readouterr().out
    assert hc.main(["consumer"]) == 1 and "UNHEALTHY: stuck" in capsys.readouterr().out
    hc.main(["api", "--url", "http://other/health"])
    hc.main(["consumer", "--url", "http://other/m", "--max-age", "5"])
    assert calls == [("api", "http://localhost:8000/health"), ("consumer", "http://localhost:8001/metrics", 60.0),
                     ("api", "http://other/health"), ("consumer", "http://other/m", 5.0)]


# ── against real servers ─────────────────────────────────────────────────────
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_against_the_real_consumer_metrics_server_fresh_and_stale():
    from src.metrics import start_consumer_metrics_server
    from tests.test_metrics import FakeService
    svc, port = FakeService(), free_port()
    svc.last_poll_at = time.time()
    start_consumer_metrics_server(port, svc)
    assert check_consumer(f"http://127.0.0.1:{port}/metrics", 60)[0] is True
    svc.last_poll_at = time.time() - 300                                # the loop stopped five minutes ago
    ok, msg = check_consumer(f"http://127.0.0.1:{port}/metrics", 60)
    assert ok is False and "stalled" in msg
    svc.last_poll_at = None
    assert check_consumer(f"http://127.0.0.1:{port}/metrics", 60) == (False, "the poll loop has not started yet")


def test_a_server_error_is_unhealthy():
    class Boom(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.end_headers()
        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Boom)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ok, msg = check_api(f"http://127.0.0.1:{server.server_port}/health")
        assert ok is False and msg.startswith("unreachable")
    finally:
        server.shutdown()


def test_nothing_listening_is_unhealthy():
    assert check_api(f"http://127.0.0.1:{free_port()}/health", timeout=0.5)[0] is False


def test_a_non_200_success_status_is_reported_as_such_not_as_a_parse_problem():
    class NoContent(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(204)
            self.end_headers()
        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), NoContent)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/x"
        assert check_api(url) == (False, "unreachable: HTTP 204")
        assert check_consumer(url) == (False, "unreachable: HTTP 204")
    finally:
        server.shutdown()
