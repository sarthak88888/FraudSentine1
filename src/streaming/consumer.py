"""
src/streaming/consumer.py
-------------------------
Entry point of the real-time scoring service.   Run:  python -m src.streaming.consumer

Reads transactions from Kafka in micro-batches, scores them with the saved model artifact
(model + calibrator + threshold + explainer + drift reference), publishes alerts, dead-letters
bad messages, and commits offsets only after the batch is safely processed. SIGINT/SIGTERM finish
the current batch, flush, commit and exit cleanly.

Phase 5 adds two things around the scoring loop (see build_monitoring):
  * a ModelWatcher: a newly published, verified model file is picked up between batches;
  * a DriftMonitor: recent rows are compared with the model's reference, and a drift or a performance
    drop launches retraining in a separate process (src/monitoring/retrain.py).
"""

import logging
import os
import signal
import threading

from src.config import load_config
from src.metrics import start_consumer_metrics_server
from src.monitoring.drift import DriftConfig
from src.monitoring.model_store import ModelWatcher
from src.monitoring.monitor import DriftMonitor, check_window_settings
from src.monitoring.retrain import RetrainLock, launch_retraining
from src.scoring import load_bundle
from src.streaming.features import RedisFeatureStore
from src.streaming.kafka_io import KafkaConsumerAdapter, KafkaProducerAdapter, bootstrap_servers, make_admin, ensure_topics
from src.streaming.service import ExplanationWorker, FraudScoringService

logger = logging.getLogger(__name__)


def build_feature_store(cfg: dict):
    """Redis is optional: if it is unreachable at startup we run without streaming features."""
    url = os.environ.get("REDIS_URL", cfg["redis_url"])
    if not url:
        return None
    try:
        import redis
        client = redis.Redis.from_url(url, socket_timeout=0.2, socket_connect_timeout=0.5)
        client.ping()
        logger.info("Streaming features enabled (Redis %s).", url)
        return RedisFeatureStore(client, cfg["feature_windows_s"])
    except Exception as exc:
        logger.warning("Redis unavailable (%s): running WITHOUT streaming features.", exc)
        return None


def build_monitoring(config: dict, bundle: dict, model_path: str, launcher=launch_retraining):
    """
    (ModelWatcher, DriftMonitor) for this service; either may be None.
      * no `monitoring` section in the config (an older config file)  -> both None, with a warning
      * the model bundle has no drift reference (a pre-Phase-5 model)   -> watcher only; retrain to get one
    When the monitor decides to retrain it calls `launcher`, which starts a separate process. That process
    is told EXACTLY which model file this service is serving (FRAUD_MODEL_PATH may differ from the config),
    so it can never retrain and publish against a different file.
    """
    mon, rt = config.get("monitoring"), config.get("retraining")
    if not mon or not rt:
        logger.warning("No 'monitoring'/'retraining' section in the config: hot reload and drift monitoring are OFF.")
        return None, None
    watcher = ModelWatcher(model_path, mon["model_reload_check_s"])
    if bundle.get("reference") is None:
        logger.warning("The model bundle has no drift reference: drift monitoring is OFF "
                       "(run 'python -m src.models.trainer' to build one). Hot reload stays on.")
        return watcher, None

    log_dir = os.path.join(config["artifacts"]["reports_dir"], "retrain")

    lock = RetrainLock(os.path.join(mon["live_dir"], "retrain.lock"))

    def on_trigger(recent_csv: str, report: dict):
        if lock.is_held():                    # a second process would import the whole ML stack only to find the lock taken
            logger.warning("A retraining is already running: not starting another process.")
            return False
        return launcher(recent_csv, config_path=os.environ.get("FRAUD_CONFIG"),
                        extra_args=("--model-path", model_path), log_dir=log_dir)

    drift_cfg = DriftConfig.from_config(mon)
    check_window_settings(drift_cfg, mon["window_rows"])
    monitor = DriftMonitor(bundle["reference"], drift_cfg, window_rows=mon["window_rows"],
                           check_interval_s=mon["check_interval_s"], reports_dir=mon["reports_dir"],
                           live_dir=mon["live_dir"], on_trigger=on_trigger, cooldown_s=rt["cooldown_s"],
                           model_version=bundle.get("metadata", {}).get("model_version"))
    logger.info("Drift monitoring ON: window %d rows, check every %ds, retraining cooldown %ds, labels from the stream: %s",
                mon["window_rows"], mon["check_interval_s"], rt["cooldown_s"], mon.get("use_stream_labels", False))
    return watcher, monitor


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    config = load_config()
    cfg, art = config["streaming"], config["artifacts"]
    model_path = os.environ.get("FRAUD_MODEL_PATH", art["model_path"])
    bundle = load_bundle(model_path)
    explainer = bundle["explainer"]           # lives inside the bundle, so it always matches the model
    if explainer is None:
        logger.warning("The model bundle has no SHAP explainer: alerts will carry no explanation.")

    bootstrap = bootstrap_servers(config)
    topics = {"transactions": cfg["topic_transactions"], "alerts": cfg["topic_alerts"],
              "explanations": cfg["topic_explanations"], "dead_letter": cfg["topic_dead_letter"]}
    ensure_topics(make_admin(bootstrap), list(topics.values()), cfg["topic_partitions"], cfg["topic_replication"])
    producer = KafkaProducerAdapter(bootstrap)
    consumer = KafkaConsumerAdapter(bootstrap, cfg["group_id"], topics["transactions"], cfg["auto_offset_reset"])
    worker = ExplanationWorker(explainer, bundle["pipeline"], producer, topics["explanations"], cfg["explanation_queue_size"])
    watcher, monitor = build_monitoring(config, bundle, model_path)
    service = FraudScoringService(bundle, consumer, producer, topics, build_feature_store(cfg), worker,
                                  cfg["batch_size"], cfg["poll_timeout_s"], watcher=watcher, monitor=monitor,
                                  use_stream_labels=config.get("monitoring", {}).get("use_stream_labels", False))

    stop = threading.Event()
    def _stop(signum, _frame):
        logger.info("Signal %s received: finishing the current batch, then shutting down.", signum)
        stop.set()
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):          # SIGBREAK exists on Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _stop)

    logger.info("Model v%s | threshold %.4f | topics %s | bootstrap %s", bundle.get("metadata", {}).get("model_version"),
                bundle["decision"]["threshold"], topics, bootstrap)
    start_consumer_metrics_server(int(os.environ.get("METRICS_PORT", cfg.get("metrics_port", 8001))), service, monitor)
    service.run(stop)


if __name__ == "__main__":
    main()
