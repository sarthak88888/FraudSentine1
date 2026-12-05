"""
Throughput / latency measurement for the streaming scoring path.

  python -m scripts.load_test --mode inprocess --n 20000 --batch-sizes 1,10,100,500
  python -m scripts.load_test --mode inprocess --n 20000 --batch-sizes 100 --redis redis://localhost:6379/0 --shap
  python -m scripts.load_test --mode kafka --n 20000 --rate 0 --batch-size 100      # needs Kafka (docker-compose.infra.yml)

IN-PROCESS mode times FraudScoringService.process_batch on real test-period transactions:
JSON parse + schema validation + ONE-DataFrame scoring + decision + alert serialisation
(+ Redis features / SHAP hand-off if enabled). It EXCLUDES the Kafka network, producer flush
and offset commit. A message's latency here is its batch's processing time (best case: it
arrived just as the batch started; no queueing).
KAFKA mode measures end-to-end latency from the producer's timestamp to "scored" (before the
alert is flushed and the offset committed), on one machine, so one clock.
Every run writes reports/load_test_<mode>.json including machine specs. Nothing is invented:
numbers are whatever this machine measured.
"""

import argparse
import json
import os
import platform
import threading
import time
import uuid
from typing import Dict, List

import numpy as np

from src.config import load_config
from src.data.preprocessor import deduplicate, dev_test_split, load_raw
from src.scoring import load_bundle
from src.streaming.cards import assign_card_ids
from src.streaming.features import RedisFeatureStore
from src.streaming.producer import build_message
from src.streaming.service import ExplanationWorker, FraudScoringService, RawMessage

TOPICS = {"transactions": "lt-tx", "alerts": "lt-alerts", "explanations": "lt-expl", "dead_letter": "lt-dlq"}


def machine_specs() -> Dict[str, object]:
    specs: Dict[str, object] = {
        "platform": platform.platform(), "processor": platform.processor(),
        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
        "note": "add your CPU model name and whether the laptop was on battery when quoting these numbers",
    }
    try:
        import psutil
        specs["physical_cpus"] = psutil.cpu_count(logical=False)
        specs["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        specs["ram_gb"] = "unknown (pip install psutil)"
    for lib in ("xgboost", "sklearn", "pandas", "numpy"):
        try:
            specs[lib] = __import__(lib).__version__
        except Exception:
            pass
    return specs


def percentiles(values: np.ndarray) -> Dict[str, float]:
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"p50_ms": round(p50 * 1000, 3), "p95_ms": round(p95 * 1000, 3), "p99_ms": round(p99 * 1000, 3)}


def build_messages(n: int, config: dict) -> List[bytes]:
    """n realistic messages built from the real TEST-period rows (cycled if n exceeds them)."""
    df, _ = deduplicate(load_raw(config["data"]["raw_path"]))
    _, test = dev_test_split(df, config["data"]["test_frac"])
    test = test.reset_index(drop=True)
    idx = np.arange(n) % len(test)
    cards = assign_card_ids(n, config["streaming"]["n_cards"])
    now = time.time()
    return [json.dumps(build_message(test.iloc[j], cards[i], f"lt_{i}", now)).encode() for i, j in enumerate(idx)]


class NullProducer:
    """Counts instead of storing, so memory stays flat during the timing loop."""
    def __init__(self):
        self.n = 0
    def send(self, topic, value, key=None):
        self.n += 1
    def flush(self, timeout_s=10.0):
        pass


def make_store(spec: str):
    if spec == "none":
        return None
    if spec == "fake":
        import fakeredis
        return RedisFeatureStore(fakeredis.FakeRedis(), [60, 3600])        # in-process fake: NOT real Redis cost
    import redis
    client = redis.Redis.from_url(spec, socket_timeout=1.0)
    client.ping()
    return RedisFeatureStore(client, [60, 3600])


def _bundle_explainer(bundle):
    if bundle.get("explainer") is None:
        raise SystemExit("--shap needs a model bundle that contains a SHAP explainer (retrain with an XGBoost model).")
    return bundle["explainer"]


def run_inprocess(bundle, raw_msgs: List[bytes], batch_size: int, store, with_shap: bool, config: dict,
                  time_budget_s: float = 20.0) -> Dict:
    producer = NullProducer()
    worker = None
    if with_shap:
        explainer = _bundle_explainer(bundle)
        worker = ExplanationWorker(explainer, bundle["pipeline"], producer, "lt-expl", config["streaming"]["explanation_queue_size"])
        worker.start()
    svc = FraudScoringService(bundle, None, producer, TOPICS, store, worker, batch_size)
    if with_shap:                                           # warm the explainer up OUTSIDE the timed region
        from src.schema import enforce_schema
        from src.scoring import to_model_input
        probe = to_model_input(bundle["pipeline"], enforce_schema(json.loads(raw_msgs[0])["features"]))
        for _ in range(3):
            worker.explainer.explain_transaction(probe)

    msgs = [RawMessage("lt-tx", 0, i, v) for i, v in enumerate(raw_msgs)]
    batches = [msgs[i:i + batch_size] for i in range(0, len(msgs), batch_size)]
    for b in batches[:3]:                                   # warm-up (imports, caches); not measured
        svc.process_batch(b)
    times, counts, alerts = [], [], 0
    wall0 = time.perf_counter()
    for b in batches[3:] or batches:
        t0 = time.perf_counter()
        r = svc.process_batch(b)
        times.append(time.perf_counter() - t0)
        counts.append(len(b)); alerts += r.n_alerts
        if time.perf_counter() - wall0 > time_budget_s:         # bound the run: slow settings stop early
            break
    wall = time.perf_counter() - wall0
    per_message = np.repeat(times, counts)                  # each message waits for its whole batch
    out = {"mode": "inprocess", "batch_size": batch_size, "shap": with_shap,
           "messages_measured": int(sum(counts)), "seconds": round(wall, 3),
           "throughput_msg_per_s": round(sum(counts) / wall, 1),
           "batch_latency": percentiles(np.array(times)), "message_latency": percentiles(per_message),
           "n_batches": len(times),
           "percentiles_reliable": len(times) >= 100,      # a p99 needs >= 100 batches behind it
           "alerts": alerts, "dead_letters": svc.metrics["dead_letters"], "feature_errors": svc.metrics["feature_errors"]}
    if worker:
        out["shap_stats"] = worker.stats()
        worker.stop(drain_timeout_s=0.0)
    return out


def run_kafka(bundle, config: dict, n: int, rate: float, batch_size: int, redis_spec: str, with_shap: bool) -> Dict:
    from src.streaming.kafka_io import KafkaConsumerAdapter, KafkaProducerAdapter, bootstrap_servers, ensure_topics, make_admin
    sfx = uuid.uuid4().hex[:6]
    topics = {k: f"{v}-{sfx}" for k, v in TOPICS.items()}
    bootstrap = bootstrap_servers(config)
    ensure_topics(make_admin(bootstrap), list(topics.values()))
    # TWO producers: one for the service (alerts, dead letters) and one for the load generator.
    # Sharing one made the service's flush() wait for the generator's own messages (a benchmark artifact).
    producer = KafkaProducerAdapter(bootstrap)
    generator = KafkaProducerAdapter(bootstrap)
    consumer = KafkaConsumerAdapter(bootstrap, f"lt-{sfx}", topics["transactions"], "earliest")
    worker = None
    if with_shap:
        worker = ExplanationWorker(_bundle_explainer(bundle), bundle["pipeline"],
                                   producer, topics["explanations"], config["streaming"]["explanation_queue_size"])
    svc = FraudScoringService(bundle, consumer, producer, topics, make_store(redis_spec), worker, batch_size,
                              config["streaming"]["poll_timeout_s"])

    warmup, lat, state = 200, [], {"seen": 0, "target": 200, "last": 0.0}
    done = threading.Event()

    def on_batch(res):
        for r in res.results:
            state["seen"] += 1
            if state["seen"] > warmup:
                lat.append(r["scored_at"] - r["timestamp"])
        state["last"] = time.time()
        if state["seen"] >= state["target"]:
            done.set()
    svc.on_batch = on_batch

    stop = threading.Event()
    t = threading.Thread(target=svc.run, args=(stop,), daemon=True)
    t.start()

    raw = build_messages(warmup + n, config)

    def send(chunk, paced):
        t0 = time.time()
        for i, v in enumerate(chunk):
            m = json.loads(v); m["timestamp"] = time.time()
            generator.send(topics["transactions"], json.dumps(m).encode(), key=m["transaction_id"].encode())
            if paced and rate:
                time.sleep(max(0.0, t0 + (i + 1) / rate - time.time()))
        generator.flush()

    send(raw[:warmup], paced=False)                          # warm-up: lets the consumer group join first
    if not done.wait(120):
        raise RuntimeError("warm-up messages were not consumed within 120 s: is Kafka running?")
    done.clear(); state["target"] = warmup + n
    t_start = time.time()
    send(raw[warmup:], paced=True)
    ok = done.wait(300)
    stop.set(); t.join(30)
    if not ok:
        raise RuntimeError(f"only {max(0, state['seen'] - warmup)} of {n} messages scored within 300 s")
    elapsed = state["last"] - t_start
    return {"mode": "kafka", "batch_size": batch_size, "rate_msg_per_s": rate or "max", "shap": with_shap,
            "messages_measured": len(lat), "seconds": round(elapsed, 3),
            "throughput_msg_per_s": round(len(lat) / elapsed, 1), "end_to_end_latency_to_scored": percentiles(np.array(lat)),
            "metrics": svc.metrics,
            # where the consumer spent its time (poll includes waiting for messages), summed over the whole run
            "consumer_time_s": {k: round(v, 3) for k, v in svc.timing.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inprocess", "kafka"], default="inprocess")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--batch-sizes", default="1,10,100,500")
    ap.add_argument("--batch-size", type=int, default=100, help="kafka mode")
    ap.add_argument("--rate", type=float, default=0, help="kafka mode: msg/s, 0 = as fast as possible")
    ap.add_argument("--redis", default="none", help="none | fake | redis://host:6379/0")
    ap.add_argument("--shap", action="store_true", help="also run with the background SHAP worker")
    ap.add_argument("--min-batches", type=int, default=100, help="in-process: messages built so the largest batch size still gets this many batches")
    ap.add_argument("--repeat", type=int, default=1, help="kafka mode: repeat the run N times and report the spread")
    ap.add_argument("--time-budget", type=float, default=20.0, help="max seconds measured per run (in-process mode)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    config = load_config()
    bundle = load_bundle(config["artifacts"]["model_path"])
    report = {"machine": machine_specs(), "model": bundle["metadata"].get("selected_model"),
              "threshold": bundle["decision"]["threshold"], "redis": a.redis, "runs": []}
    if a.mode == "inprocess":
        sizes = [int(x) for x in a.batch_sizes.split(",")]
        raw = build_messages(max(a.n, (a.min_batches + 3) * max(sizes)), config)    # enough for >= min_batches at the largest size
        for b in sizes:
            for shap_on in ([False, True] if a.shap else [False]):
                run = run_inprocess(bundle, raw, b, make_store(a.redis), shap_on, config, a.time_budget)
                report["runs"].append(run)
                print(f"batch={b:>5} shap={shap_on!s:<5} {run['throughput_msg_per_s']:>9.1f} msg/s ({run['n_batches']} batches) | message latency "
                      f"p50 {run['message_latency']['p50_ms']} p95 {run['message_latency']['p95_ms']} p99 {run['message_latency']['p99_ms']} ms"
                      + ("" if run["percentiles_reliable"] else "  [<100 batches: tail percentiles unreliable]")
                      + (f" | SHAP {run['shap_stats']['done']} done, mean {run['shap_stats']['mean_explain_ms']} ms, max {run['shap_stats']['max_explain_ms']} ms" if "shap_stats" in run else ""))
    else:
        for k in range(a.repeat):
            run = run_kafka(bundle, config, a.n, a.rate, a.batch_size, a.redis, a.shap)
            report["runs"].append(run)
            lat = run["end_to_end_latency_to_scored"]
            print(f"run {k + 1}/{a.repeat}: {run['throughput_msg_per_s']} msg/s | latency to scored p50/p95/p99 ms: "
                  f"{lat['p50_ms']}/{lat['p95_ms']}/{lat['p99_ms']} | alerts {run['metrics']['alerts']} dead {run['metrics']['dead_letters']}"
                  f"\n          consumer time (s): {run['consumer_time_s']}")
        tp = [r["throughput_msg_per_s"] for r in report["runs"]]
        if len(tp) > 1:
            print(f"throughput over {len(tp)} runs: min {min(tp)}  median {float(np.median(tp))}  max {max(tp)} msg/s")
    out = a.out or os.path.join(config["artifacts"]["reports_dir"], f"load_test_{a.mode}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print("machine:", json.dumps(report["machine"]))
    print("wrote", out)


if __name__ == "__main__":
    main()
