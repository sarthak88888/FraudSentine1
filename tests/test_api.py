import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.scoring import save_bundle


@pytest.fixture()
def client(trained, tmp_path, monkeypatch, decision):
    det, _ = trained
    path = tmp_path / "bundle.joblib"
    save_bundle(det.pipeline, str(path), decision)
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(path))
    with TestClient(app) as c:          # context manager runs the lifespan (loads the model)
        yield c


@pytest.fixture()
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "missing.joblib"))
    with TestClient(app) as c:
        yield c


def test_health_ok_with_model(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_health_reports_model_not_loaded(client_without_model):
    r = client_without_model.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is False


def test_predict_valid(client, valid_features):
    r = client.post("/predict", json={"transaction_id": "t1", "features": valid_features})
    body = r.json()
    assert r.status_code == 200
    assert body["transaction_id"] == "t1"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["risk_level"] in {"LOW", "MEDIUM", "HIGH"} and isinstance(body["is_fraud"], bool)


def test_predict_accepts_producer_payload_with_time_and_shuffled_order(client, valid_features):
    """The original system returned HTTP 500 here ('feature_names mismatch')."""
    feats = {"Time": 406.0, **dict(reversed(list(valid_features.items())))}
    r = client.post("/predict", json={"transaction_id": "t2", "features": feats})
    assert r.status_code == 200


def test_predict_missing_feature_is_422_and_names_it(client, valid_features):
    valid_features.pop("V7")
    r = client.post("/predict", json={"transaction_id": "t3", "features": valid_features})
    assert r.status_code == 422 and "V7" in r.text


def test_predict_non_numeric_value_is_422(client, valid_features):
    valid_features["Amount"] = "lots"
    r = client.post("/predict", json={"transaction_id": "t4", "features": valid_features})
    assert r.status_code == 422


def test_predict_missing_transaction_id_is_422(client, valid_features):
    assert client.post("/predict", json={"features": valid_features}).status_code == 422


def test_predict_without_model_is_503(client_without_model, valid_features):
    r = client_without_model.post("/predict", json={"transaction_id": "t5", "features": valid_features})
    assert r.status_code == 503


def test_batch_scores_all_and_rejects_bad_row(client, valid_features):
    ok = {"transaction_id": "a", "features": valid_features}
    r = client.post("/predict/batch", json={"transactions": [ok, {**ok, "transaction_id": "b"}]})
    assert r.status_code == 200 and r.json()["total"] == 2
    bad = {"transaction_id": "c", "features": {k: v for k, v in valid_features.items() if k != "V1"}}
    assert client.post("/predict/batch", json={"transactions": [ok, bad]}).status_code == 422


def _client_with_threshold(trained, tmp_path, monkeypatch, threshold, high=0.9):
    det, _ = trained
    path = tmp_path / "b.joblib"
    save_bundle(det.pipeline, str(path), {"threshold": threshold, "high_probability": high})
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(path))
    monkeypatch.setenv("FRAUD_EXPLAINER_PATH", str(tmp_path / "none.pkl"))
    return TestClient(app)


def test_api_uses_the_threshold_stored_in_the_artifact(trained, tmp_path, monkeypatch, valid_features):
    body = {"transaction_id": "t", "features": valid_features}
    with _client_with_threshold(trained, tmp_path, monkeypatch, threshold=0.0) as c:     # alert on everything
        r = c.post("/predict", json=body).json()
        assert r["is_fraud"] is True and r["risk_level"] in {"MEDIUM", "HIGH"}
    with _client_with_threshold(trained, tmp_path, monkeypatch, threshold=1.01) as c:    # never alert
        r = c.post("/predict", json=body).json()
        assert r["is_fraud"] is False and r["risk_level"] == "LOW"


def test_api_alert_and_risk_tier_are_always_consistent(trained, tmp_path, monkeypatch, valid_features):
    with _client_with_threshold(trained, tmp_path, monkeypatch, threshold=0.3, high=0.6) as c:
        for i in range(0, 40, 3):
            feats = {**valid_features, "V14": float(i - 20) / 3}
            r = c.post("/predict", json={"transaction_id": str(i), "features": feats}).json()
            assert r["is_fraud"] == (r["risk_level"] != "LOW")


def test_alerts_are_explained_by_the_explainer_inside_the_bundle(trained, tmp_path, monkeypatch, valid_features):
    from src.explainability.shap_explainer import SHAPExplainer
    from src.scoring import to_model_input
    det, parts = trained
    bg = to_model_input(det.pipeline, parts["dev"][0].sample(50, random_state=0))
    ex = SHAPExplainer(model=det.pipeline.named_steps["clf"]).fit(bg, list(bg.columns), background_samples=50)
    path = tmp_path / "b.joblib"
    save_bundle(det.pipeline, str(path), {"threshold": 0.0, "high_probability": 0.9}, explainer=ex)   # everything alerts
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(path))
    with TestClient(app) as c:
        body = c.post("/predict", json={"transaction_id": "e1", "features": valid_features}).json()
    assert body["is_fraud"] is True and len(body["explanation"]["top_features"]) == 10


# ── Phase 5: hot reload ─────────────────────────────────────────────────────
from src.monitoring.model_store import publish_bundle                              # noqa: E402
from src.scoring import make_bundle                                                 # noqa: E402
from tests.test_service_reload import ConstPipeline                                                        # noqa: E402

import src.api.main as api_main                                                     # noqa: E402


def _bundle(pipeline, version, threshold=0.5, **kw):
    return make_bundle(pipeline, {"threshold": threshold, "high_probability": 0.9}, {"model_version": version}, **kw)


@pytest.fixture()
def served(trained, tmp_path, monkeypatch):
    """A running API (TestClient) serving v1 from a file; the file watcher polls on every request."""
    det, _ = trained
    path = str(tmp_path / "model.joblib")
    publish_bundle(_bundle(det.pipeline, 1), path, 1)
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    with TestClient(app) as client:
        api_main._watcher.interval = 0                                              # no throttling in tests
        yield client, path, det


def _predict(client, features, txn="r"):
    return client.post("/predict", json={"transaction_id": txn, "features": features})


def test_health_and_responses_carry_the_serving_model_version(served, valid_features):
    client, _, _ = served
    assert client.get("/health").json()["model_version"] == 1
    body = _predict(client, valid_features).json()
    assert body["model_version"] == 1
    assert client.post("/predict/batch", json={"transactions": [{"transaction_id": "b", "features": valid_features}]}
                       ).json()["model_version"] == 1
    assert client.get("/stats").json()["model_version"] == 1


def test_a_published_model_is_served_without_restarting_the_api(served, valid_features):
    client, path, det = served
    publish_bundle(_bundle(ConstPipeline(0.9), 2, threshold=0.95), path, 2)       # score 0.9, alert only above 0.95
    body = _predict(client, valid_features).json()
    assert body["model_version"] == 2 and body["fraud_probability"] == 0.9
    assert body["is_fraud"] is False and body["risk_level"] == "LOW"               # the NEW threshold, not the old 0.5
    assert client.get("/health").json()["model_version"] == 2


def test_a_corrupt_file_leaves_the_current_model_serving(served, valid_features):
    client, path, _ = served
    with open(path, "wb") as f:
        f.write(b"definitely not a model")
    assert _predict(client, valid_features).status_code == 200
    assert client.get("/health").json()["model_version"] == 1


def test_a_file_that_fails_the_probe_is_not_served(served, valid_features):
    from src.scoring import write_bundle
    from tests.test_model_store import BrokenExplainer
    client, path, det = served
    write_bundle(_bundle(det.pipeline, 2, explainer=BrokenExplainer()), path)      # bypasses publish's own check
    assert _predict(client, valid_features).status_code == 200
    assert client.get("/health").json()["model_version"] == 1


def test_an_old_explainer_is_never_used_with_a_new_model(served, valid_features):
    client, path, det = served
    publish_bundle(_bundle(ConstPipeline(0.99), 2, threshold=0.1), path, 2)       # alerts, but has NO explainer
    body = _predict(client, valid_features).json()
    assert body["is_fraud"] is True and body["explanation"] is None and body["model_version"] == 2


def test_a_failing_watcher_does_not_break_requests(served, valid_features, monkeypatch):
    client, _, _ = served
    monkeypatch.setattr(api_main._watcher, "poll", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert _predict(client, valid_features).status_code == 200


def test_api_started_without_a_model_recovers_when_one_is_published(trained, tmp_path, monkeypatch, valid_features):
    det, _ = trained
    path = str(tmp_path / "late.joblib")
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    with TestClient(app) as client:
        api_main._watcher.interval = 0
        assert _predict(client, valid_features).status_code == 503
        assert client.get("/health").json() == {"status": "healthy", "service": "FraudSentinel", "version": "1.0.0",
                                                "model_loaded": False, "model_version": None}
        publish_bundle(_bundle(det.pipeline, 5), path, 5)
        assert _predict(client, valid_features).json()["model_version"] == 5
        assert client.get("/health").json()["model_loaded"] is True


def test_the_reload_check_is_throttled(served, valid_features, monkeypatch):
    client, path, det = served
    api_main._watcher.interval = 3600.0
    api_main._watcher._last_check = api_main._watcher.clock()                       # "just checked"
    publish_bundle(_bundle(det.pipeline, 2), path, 2)
    assert _predict(client, valid_features).json()["model_version"] == 1            # not looked at yet
    api_main._watcher.interval = 0
    assert _predict(client, valid_features).json()["model_version"] == 2


def test_the_reload_interval_comes_from_the_config(trained, tmp_path, monkeypatch):
    det, _ = trained
    path = str(tmp_path / "m.joblib")
    publish_bundle(_bundle(det.pipeline, 1), path, 1)
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    from src.config import load_config
    with TestClient(app):
        assert api_main._watcher.interval == load_config()["monitoring"]["model_reload_check_s"] == 5


def test_the_api_applies_the_models_calibrator(served, valid_features):
    import numpy as np
    from src.calibration import fit_calibrator
    from src.scoring import score_frame
    client, path, _ = served
    cal = fit_calibrator("sigmoid", np.array([0.1, 0.5, 0.9] * 30), np.array([0, 0, 1] * 30))
    publish_bundle(_bundle(ConstPipeline(0.5), 2, calibrator=cal), path, 2)
    expected = round(float(score_frame(ConstPipeline(0.5), valid_features, cal)[0]), 4)
    got = _predict(client, valid_features).json()["fraud_probability"]
    assert got == expected and got != 0.5


# ── Phase 6: Prometheus metrics, threaded handlers ──────────────────────────
import inspect                                                                       # noqa: E402
import sys                                                                           # noqa: E402
import threading                                                                     # noqa: E402
import time                                                                          # noqa: E402
from concurrent.futures import ThreadPoolExecutor                                    # noqa: E402


def metric(name, **labels):
    return api_main.METRICS.registry.get_sample_value(name, labels) or 0.0


def n_series(name):
    return len({tuple(sorted(s.labels.items())) for fam in api_main.METRICS.registry.collect() for s in fam.samples if s.name == name})


def test_metrics_endpoint_serves_prometheus_text(served, valid_features):
    client, _, _ = served
    _predict(client, valid_features)
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "# TYPE fraudsentinel_api_predictions_total counter" in body and "# TYPE fraudsentinel_api_request_seconds histogram" in body
    assert 'fraudsentinel_api_model_version 1.0' in body and "fraudsentinel_api_model_loaded 1.0" in body


def test_each_prediction_is_counted_by_its_risk_tier(served, valid_features):
    client, _, _ = served
    before = {t: metric("fraudsentinel_api_predictions_total", risk_level=t) for t in ("LOW", "MEDIUM", "HIGH")}
    alerts = metric("fraudsentinel_api_alerts_total")
    body = _predict(client, valid_features).json()
    after = {t: metric("fraudsentinel_api_predictions_total", risk_level=t) for t in before}
    assert {t: after[t] - before[t] for t in before} == {t: 1.0 if t == body["risk_level"] else 0.0 for t in before}
    assert metric("fraudsentinel_api_alerts_total") - alerts == (1.0 if body["is_fraud"] else 0.0)


def test_batch_predictions_are_counted_row_by_row(served, valid_features):
    client, _, _ = served
    before = sum(metric("fraudsentinel_api_predictions_total", risk_level=t) for t in ("LOW", "MEDIUM", "HIGH"))
    r = client.post("/predict/batch", json={"transactions": [{"transaction_id": f"b{i}", "features": valid_features} for i in range(4)]})
    assert r.status_code == 200
    assert sum(metric("fraudsentinel_api_predictions_total", risk_level=t) for t in ("LOW", "MEDIUM", "HIGH")) - before == 4


def test_alerts_are_counted_when_a_model_flags_fraud(trained, tmp_path, monkeypatch, valid_features):
    det, _ = trained
    path = str(tmp_path / "alert.joblib")
    publish_bundle(_bundle(det.pipeline, 1, threshold=0.0), path, 1)                   # everything alerts
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    before = metric("fraudsentinel_api_alerts_total")
    with TestClient(app) as client:
        assert _predict(client, valid_features).json()["is_fraud"] is True
    assert metric("fraudsentinel_api_alerts_total") - before == 1


def test_requests_are_counted_and_timed_by_route_template_and_status_class(served, valid_features):
    client, _, _ = served
    ok = metric("fraudsentinel_api_requests_total", endpoint="/predict", status="2xx")
    bad = metric("fraudsentinel_api_requests_total", endpoint="/predict", status="4xx")
    seen = metric("fraudsentinel_api_request_seconds_count", endpoint="/predict")
    assert _predict(client, valid_features).status_code == 200
    assert client.post("/predict", json={"transaction_id": "x", "features": {"V1": 1.0}}).status_code == 422
    assert metric("fraudsentinel_api_requests_total", endpoint="/predict", status="2xx") - ok == 1
    assert metric("fraudsentinel_api_requests_total", endpoint="/predict", status="4xx") - bad == 1
    assert metric("fraudsentinel_api_request_seconds_count", endpoint="/predict") - seen == 2
    assert metric("fraudsentinel_api_request_seconds_sum", endpoint="/predict") > 0


def test_the_metrics_endpoint_is_itself_counted(served):
    client, _, _ = served
    before = metric("fraudsentinel_api_requests_total", endpoint="/metrics", status="2xx")
    client.get("/metrics")
    assert metric("fraudsentinel_api_requests_total", endpoint="/metrics", status="2xx") - before == 1


def test_unknown_paths_share_one_label_so_a_scanner_cannot_blow_up_cardinality(served):
    client, _, _ = served
    client.get("/warmup-404")                                                           # make sure the series exists
    before = n_series("fraudsentinel_api_requests_total")
    miss = metric("fraudsentinel_api_requests_total", endpoint="unmatched", status="4xx")
    for i in range(40):
        assert client.get(f"/random/path/{i}").status_code == 404
    assert n_series("fraudsentinel_api_requests_total") == before
    assert metric("fraudsentinel_api_requests_total", endpoint="unmatched", status="4xx") - miss == 40


def test_a_503_without_a_model_is_counted_as_a_5xx(trained, tmp_path, monkeypatch, valid_features):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "missing.joblib"))
    before = metric("fraudsentinel_api_requests_total", endpoint="/predict", status="5xx")
    with TestClient(app) as client:
        assert metric("fraudsentinel_api_model_loaded") == 0 and metric("fraudsentinel_api_model_version") == 0
        assert _predict(client, valid_features).status_code == 503
    assert metric("fraudsentinel_api_requests_total", endpoint="/predict", status="5xx") - before == 1


def test_a_hot_reload_updates_the_model_gauges_and_counts_one_reload(served, valid_features):
    client, path, det = served
    reloads = metric("fraudsentinel_api_model_reloads_total")
    assert metric("fraudsentinel_api_model_version") == 1
    publish_bundle(_bundle(det.pipeline, 2), path, 2)
    _predict(client, valid_features)
    assert metric("fraudsentinel_api_model_version") == 2 and metric("fraudsentinel_api_model_loaded") == 1
    assert metric("fraudsentinel_api_model_reloads_total") - reloads == 1
    _predict(client, valid_features)
    assert metric("fraudsentinel_api_model_reloads_total") - reloads == 1               # not counted again


def test_the_first_load_at_startup_is_not_a_reload(trained, tmp_path, monkeypatch):
    det, _ = trained
    path = str(tmp_path / "m.joblib")
    publish_bundle(_bundle(det.pipeline, 7), path, 7)
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    before = metric("fraudsentinel_api_model_reloads_total")
    with TestClient(app):
        assert metric("fraudsentinel_api_model_version") == 7
    assert metric("fraudsentinel_api_model_reloads_total") == before


def test_the_json_summary_moved_to_stats(served, valid_features):
    client, _, _ = served
    _predict(client, valid_features)
    body = client.get("/stats").json()
    assert body["model_version"] == 1 and body["total_processed"] >= 1 and {"fraud_rate", "avg_fraud_prob", "throughput_rps"} <= set(body)


# ── threads ──────────────────────────────────────────────────────────────────
def test_inference_handlers_are_plain_functions_so_fastapi_runs_them_in_its_thread_pool():
    for handler in (api_main.predict, api_main.predict_batch, api_main.health, api_main.prometheus_metrics, api_main.api_stats):
        assert not inspect.iscoroutinefunction(handler), handler.__name__


def test_a_slow_prediction_does_not_block_the_health_check(served, valid_features, monkeypatch):
    client, _, _ = served
    real = api_main.score_frame
    started = threading.Event()

    def slow(*args, **kwargs):
        started.set()
        time.sleep(0.8)
        return real(*args, **kwargs)

    monkeypatch.setattr(api_main, "score_frame", slow)
    worker = threading.Thread(target=lambda: _predict(client, valid_features))
    worker.start()
    assert started.wait(5)
    t0 = time.perf_counter()
    assert client.get("/health").status_code == 200
    elapsed = time.perf_counter() - t0
    worker.join(10)
    assert elapsed < 0.4, f"/health waited {elapsed:.2f}s behind a slow prediction"


def test_concurrent_requests_lose_no_counts(served, valid_features):
    client, _, _ = served
    before = client.get("/stats").json()["total_processed"]
    prom = sum(metric("fraudsentinel_api_predictions_total", risk_level=t) for t in ("LOW", "MEDIUM", "HIGH"))
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda i: _predict(client, valid_features, f"c{i}").status_code, range(80)))
    assert set(codes) == {200}
    assert client.get("/stats").json()["total_processed"] - before == 80
    assert sum(metric("fraudsentinel_api_predictions_total", risk_level=t) for t in ("LOW", "MEDIUM", "HIGH")) - prom == 80


def test_recording_is_atomic_under_heavy_thread_contention_and_stats_can_be_read_meanwhile(served):
    """+= on a dict value is read-modify-write: without the lock, concurrent updates are lost (and iterating the
    deque while another thread appends raises). A tiny switch interval makes the race show up reliably."""
    model = api_main._model
    before = api_main._stats["processed"]
    errors, stop = [], threading.Event()
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def writer():
            for _ in range(4000):
                api_main._record(0.9, model)

        def reader():
            try:
                while not stop.is_set():
                    api_main.api_stats()
            except Exception as exc:                                                    # pragma: no cover
                errors.append(exc)

        readers = [threading.Thread(target=reader) for _ in range(2)]
        writers = [threading.Thread(target=writer) for _ in range(12)]
        for t in readers + writers:
            t.start()
        for t in writers:
            t.join()
        stop.set()
        for t in readers:
            t.join()
    finally:
        sys.setswitchinterval(old)
    assert errors == [] and api_main._stats["processed"] - before == 12 * 4000


# ── deterministic lock tests (a lost-update race is almost impossible to provoke in CPython, so assert the LOCK instead) ──
from collections import deque                                                        # noqa: E402


class SpyLock:
    def __init__(self):
        self.held, self.entries = False, 0

    def __enter__(self):
        assert not self.held, "the lock was entered twice"
        self.held, self.entries = True, self.entries + 1

    def __exit__(self, *exc):
        self.held = False


class GuardedDict(dict):
    def __init__(self, lock, data):
        super().__init__(data)
        self.lock = lock
    def _check(self):
        assert self.lock.held, "shared stats touched without holding the lock"
    def __getitem__(self, k): self._check(); return super().__getitem__(k)
    def __setitem__(self, k, v): self._check(); super().__setitem__(k, v)
    def keys(self): self._check(); return super().keys()
    def items(self): self._check(); return super().items()
    def __iter__(self): self._check(); return super().__iter__()


class GuardedDeque(deque):
    lock = None
    def append(self, x): assert self.lock.held, "window touched without the lock"; super().append(x)
    def __iter__(self): assert self.lock.held, "window read without the lock"; return super().__iter__()
    def __len__(self): assert self.lock.held, "window read without the lock"; return super().__len__()


def guarded_stats(monkeypatch):
    lock = SpyLock()
    window = GuardedDeque(maxlen=1000)
    window.lock = lock
    monkeypatch.setattr(api_main, "_stats_lock", lock)
    monkeypatch.setattr(api_main, "_stats", GuardedDict(lock, {"processed": 0, "fraud": 0, "start_time": time.time()}))
    monkeypatch.setattr(api_main, "_prob_window", window)
    return lock


def test_recording_a_prediction_touches_the_shared_stats_only_under_the_lock(served, monkeypatch):
    lock = guarded_stats(monkeypatch)
    api_main._record(0.9, api_main._model)
    api_main._record(0.1, api_main._model)
    assert lock.entries == 2 and not lock.held
    assert dict.__getitem__(api_main._stats, "processed") == 2


def test_reading_the_stats_snapshots_them_under_the_lock(served, monkeypatch):
    lock = guarded_stats(monkeypatch)
    api_main._record(0.9, api_main._model)
    entries = lock.entries
    body = api_main.api_stats()
    assert lock.entries == entries + 1 and not lock.held and body["total_processed"] == 1 and body["avg_fraud_prob"] == 0.9


# ── risk tiers and alerts, with models whose score is known ──────────────────
@pytest.mark.parametrize("p, threshold, tier, alert", [(0.05, 0.5, "LOW", 0), (0.3, 0.1, "MEDIUM", 1), (0.95, 0.5, "HIGH", 1)])
def test_each_risk_tier_and_alert_is_counted_exactly_once(trained, tmp_path, monkeypatch, valid_features, p, threshold, tier, alert):
    path = str(tmp_path / "const.joblib")
    publish_bundle(_bundle(ConstPipeline(p), 1, threshold=threshold), path, 1)
    monkeypatch.setenv("FRAUD_MODEL_PATH", path)
    tiers = ("LOW", "MEDIUM", "HIGH")
    before = {t: metric("fraudsentinel_api_predictions_total", risk_level=t) for t in tiers}
    alerts = metric("fraudsentinel_api_alerts_total")
    with TestClient(app) as client:
        assert _predict(client, valid_features).json()["risk_level"] == tier
    assert {t: metric("fraudsentinel_api_predictions_total", risk_level=t) - before[t] for t in tiers} == {t: 1.0 if t == tier else 0.0 for t in tiers}
    assert metric("fraudsentinel_api_alerts_total") - alerts == alert


def test_an_unhandled_server_error_is_counted_as_a_5xx(served, monkeypatch):
    client, _, _ = served
    before = metric("fraudsentinel_api_requests_total", endpoint="/health", status="5xx")
    monkeypatch.setattr(api_main, "_current", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    quiet = TestClient(app, raise_server_exceptions=False)
    assert quiet.get("/health").status_code == 500
    assert metric("fraudsentinel_api_requests_total", endpoint="/health", status="5xx") - before == 1
