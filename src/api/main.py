"""
src/api/main.py
----------------
FraudSentinel REST API.

Endpoints:
  GET  /              — service info
  GET  /health        — health check (+ which model version is serving)
  POST /predict       — single transaction scoring + SHAP
  POST /predict/batch — batch scoring (≤1,000 transactions)
  GET  /metrics       — Prometheus metrics (scrape this)
  GET  /stats         — rolling fraud rate & throughput as JSON

Run:
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Tuple, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    BatchPredictionItem,
    BatchPredictionResponse,
    BatchRequest,
    HealthResponse,
    PredictionResponse,
    SHAPExplanation,
    TransactionRequest,
)
from src.config import load_config
from src.explainability.shap_explainer import SHAPExplainer
from src.metrics import CONTENT_TYPE, ApiMetrics
from src.monitoring.model_store import ModelWatcher
from src.schema import SchemaError
from src.scoring import decide, load_bundle, score_frame, to_model_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Global state ──────────────────────────────────────────────────────────────
class _Model:
    """Everything one request needs, from ONE bundle. Requests take a reference to this object once, so a
    model published in the middle of a request can never be half-used (e.g. new pipeline, old threshold)."""
    __slots__ = ("pipeline", "calibrator", "decision", "explainer", "version")

    def __init__(self, bundle):
        self.pipeline, self.calibrator, self.decision = bundle["pipeline"], bundle["calibrator"], bundle["decision"]
        self.explainer: Optional[SHAPExplainer] = bundle["explainer"]    # the explainer of THIS model
        self.version: Optional[int] = bundle["metadata"].get("model_version")


_model: Optional[_Model] = None
_watcher: Optional[ModelWatcher] = None     # notices a newly published model file (see model_store.py)
_reload_lock = threading.Lock()
_stats    = {"processed": 0, "fraud": 0, "start_time": time.time()}
_prob_window = deque(maxlen=1_000)   # rolling last-1k probabilities
_stats_lock = threading.Lock()       # handlers run in a thread pool: += on a dict value is NOT atomic
METRICS = ApiMetrics()               # Prometheus metrics for this process (one worker per container: see docker/Dockerfile.api)


# ── Startup / shutdown ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _watcher
    config = load_config()
    model_path = os.environ.get("FRAUD_MODEL_PATH", config["artifacts"]["model_path"])
    logger.info("Loading artifacts ...")
    _model = None
    METRICS.clear_model()
    try:
        _install(load_bundle(model_path))
    except FileNotFoundError:
        logger.warning("Model artifact %s not found. Run 'python -m src.models.trainer' first; the API will pick"
                       " the model up when the file appears.", model_path)
    # Watching starts either way: a model published later is picked up without restarting the API.
    _watcher = ModelWatcher(model_path, config.get("monitoring", {}).get("model_reload_check_s", 5))
    yield
    logger.info("API shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="FraudSentinel API",
    description=(
        "Real-time credit card fraud detection with XGBoost + SHAP explainability.\n\n"
        "Features V1–V28 are PCA-transformed. Only `Amount` requires raw input."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper ────────────────────────────────────────────────────────────────────

def _install(bundle) -> None:
    global _model
    reloaded = _model is not None
    _model = _Model(bundle)
    METRICS.set_model(_model.version, reloaded)
    if _model.explainer is None:
        logger.warning("The model bundle has no SHAP explainer; responses will have no explanation.")
    logger.info("Model version %s is now serving.", _model.version)


def _current() -> Optional[_Model]:
    """The model for THIS request. First, a cheap (throttled) check whether a new one was published."""
    if _watcher is not None:
        with _reload_lock:
            try:
                new = _watcher.poll()
                if new is not None:
                    _install(new)
            except Exception:                           # a reload problem must not take the API down
                logger.exception("Model reload failed; keeping the current model.")
    return _model


def _record(proba: float, model: _Model) -> Tuple[bool, str]:
    """Update rolling stats; return (alert?, risk tier) using the model's own threshold."""
    is_fraud, risk = decide(proba, model.decision)
    with _stats_lock:
        _stats["processed"] += 1
        _prob_window.append(proba)
        if is_fraud:
            _stats["fraud"] += 1
    METRICS.predictions.labels(risk).inc()
    if is_fraud:
        METRICS.alerts.inc()
    return is_fraud, risk


# ── Request metrics ───────────────────────────────────────────────────────────

@app.middleware("http")
async def record_request_metrics(request, call_next):
    """Count and time every request. The label is the route TEMPLATE (e.g. /predict), never the raw path, so a scanner
    hitting random URLs cannot create unbounded label values: unknown paths are all 'unmatched'."""
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        METRICS.observe_request(getattr(route, "path", "unmatched"), status, time.perf_counter() - started)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Info"])
async def root():
    return {
        "service": "FraudSentinel",
        "version": "1.0.0",
        "docs":    "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    model = _current()
    return HealthResponse(
        status="healthy",
        service="FraudSentinel",
        version="1.0.0",
        model_loaded=model is not None,
        model_version=model.version if model else None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(request: TransactionRequest):
    """
    Score a single transaction.

    Returns the fraud probability, binary label, risk tier,
    and (for HIGH/MEDIUM risk) a SHAP explanation listing the
    top 10 most influential features.
    """
    model = _current()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run training pipeline first.",
        )
    try:
        proba = round(float(score_frame(model.pipeline, request.features, model.calibrator)[0]), 4)
        is_fraud, risk = _record(proba, model)

        # SHAP — only for non-trivially-low risk
        explanation = None
        if is_fraud and model.explainer is not None:     # explain alerts only
            try:
                raw = model.explainer.explain_transaction(to_model_input(model.pipeline, request.features))
                explanation = SHAPExplanation(**raw)
            except Exception as exc:
                logger.warning(f"SHAP failed for {request.transaction_id}: {exc}")

        return PredictionResponse(
            transaction_id=request.transaction_id,
            fraud_probability=proba,
            is_fraud=is_fraud,
            risk_level=risk,
            explanation=explanation,
            model_version=model.version,
        )
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(request: BatchRequest):
    """
    Score up to 1,000 transactions in a single call.
    No SHAP explanations returned for batch (use /predict for those).
    """
    model = _current()
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        probas = score_frame(model.pipeline, [t.features for t in request.transactions], model.calibrator)
    except SchemaError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    results = []
    for txn, p in zip(request.transactions, probas):
        p = round(float(p), 4)
        flagged, risk = _record(p, model)
        results.append(
            BatchPredictionItem(
                transaction_id=txn.transaction_id,
                fraud_probability=p,
                is_fraud=flagged,
                risk_level=risk,
            )
        )

    fraud_count = sum(r.is_fraud for r in results)
    return BatchPredictionResponse(
        total=len(results),
        fraud_detected=fraud_count,
        results=results,
        model_version=model.version,
    )


@app.get("/metrics", tags=["Monitoring"])
def prometheus_metrics():
    """Prometheus text format. This is what Prometheus scrapes."""
    return Response(content=METRICS.render(), media_type=CONTENT_TYPE)


@app.get("/stats", tags=["Monitoring"])
def api_stats():
    """Rolling fraud rate and throughput over the last 1,000 transactions, as JSON (for people; Prometheus uses /metrics)."""
    with _stats_lock:                                  # a consistent snapshot: the deque must not change while we read it
        stats, window = dict(_stats), list(_prob_window)
    elapsed = time.time() - stats["start_time"]
    fraud_rate = stats["fraud"] / stats["processed"] if stats["processed"] > 0 else 0.0
    avg_prob = sum(window) / len(window) if window else 0.0
    return {
        "model_version":   _model.version if _model else None,
        "total_processed": stats["processed"],
        "total_fraud":     stats["fraud"],
        "fraud_rate":      round(fraud_rate, 4),
        "avg_fraud_prob":  round(avg_prob, 4),
        "throughput_rps":  round(stats["processed"] / max(elapsed, 1), 2),
        "uptime_seconds":  round(elapsed, 1),
    }
