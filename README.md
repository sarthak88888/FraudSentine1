# FraudSentinel

Credit-card fraud detection as a small, honest ML-engineering project: a calibrated XGBoost model, a FastAPI scoring service, a Kafka streaming consumer with SHAP explanations, drift monitoring, gated retraining with a model registry, and Prometheus/Grafana observability. Everything runs locally with Docker Compose.

> **Extended from [abduldaayim/FraudSentinel](https://github.com/abduldaayim/FraudSentinel)** (XGBoost + FastAPI + Kafka + MLflow). This repository is my own continuation of that project, not a GitHub fork and not the original author's work. See [What I changed](#what-i-changed).

**How to read the numbers.** Each number comes from a command that was run. *Verified (my machine)* = Windows 11, Ryzen 9 5900HX, 16 GB, CPU only, Python 3.11.9. *Sandbox* = a Linux container (Python 3.12). Anything not measured is listed under [Limitations](#limitations).

## Architecture

```mermaid
flowchart LR
    P[producer<br/>replays Kaggle CSV] -->|transactions| K[(Kafka)]
    K --> C[consumer]
    R[(Redis<br/>simulated card ids)] <--> C
    C -->|fraud_alerts| K
    C -->|fraud_explanations| K
    C -->|transactions_dlq| K
    C --> M[drift monitor]
    M -->|drift + enough labelled rows| T[retrain process]
    T -->|candidate| G[(MLflow registry)]
    T -->|promoted| B[(model bundle<br/>models/versions/vN)]
    B -.hot reload.-> C
    B --> A[FastAPI<br/>/predict /metrics]
    A --> PR[Prometheus]
    C --> PR
    PR --> GR[Grafana]
```

Topics: `transactions`, `fraud_alerts`, `fraud_explanations`, `transactions_dlq`. A *bundle* holds the pipeline, calibrator, decision rule, SHAP explainer, drift reference and metadata, so a model and the thing that monitors it can never get out of sync.

## Results (credit-card dataset, 284,807 rows, 492 frauds)

Split by time: earliest 80% development, latest 20% held-out test. 1,081 duplicate rows removed first. Development 226,981 rows / 399 frauds; test 56,745 rows / 74 frauds.

| Metric (test block, *verified on my machine*) | Value |
|---|---|
| Selected model / calibration / threshold | `xgb_none` / sigmoid / 0.038 |
| PR-AUC (bootstrap 95% CI) | 0.8033 [0.717, 0.885] (an earlier run gave 0.807) |
| TN / FP / FN / TP | 56,643 / 28 / 15 / 59 |
| Recall, precision (*derived* from the line above) | 79.7%, 67.8% |
| Savings vs no model, at an *assumed* review cost of 5 | 4,895.66 (63.4%), bootstrap CI [1,688.74, 9,068.41] |
| Alert rate: out-of-fold vs test | 0.203% vs 0.155% |

The model was selected by the one-standard-error rule on expanding-window CV, **chosen after seeing the results**, so the test numbers are not a pristine one-shot estimate.

### Throughput (in-process load test, *verified on my machine*, not end-to-end over Kafka)

| Batch size | Without SHAP | With SHAP |
|---|---|---|
| 100 | 11,271 msg/s | 8,509 msg/s (-25%) |
| 500 | 25,439 msg/s | 14,282 msg/s (-44%) |

Batch size 1: about 170 msg/s. One SHAP explanation takes 17.6-20.6 ms on average (max 32 ms), which is why explanations run on a bounded asynchronous queue and are not on the scoring path.

### Drift detection

A feature counts as drifted only if **PSI >= 0.2 and** Wasserstein-1 / reference-std >= 0.1. A window is drifted if >= 3 features drift, or the score PSI >= 0.2, or the alert rate changes significantly. Compared with the original project's rule:

| | This project | Original rule |
|---|---|---|
| False alarms, 100 no-drift windows of 1,000 rows (*synthetic, my machine*) | 0 / 100 | 77 / 100 |
| Same, windows of 5,000 rows | 0 / 100 | 90 / 100 |
| Detection of a 0.2x drift | 67-92% | flags ~92-100% of *everything* |
| Detection of drift >= 0.3x | 100% | |
| Real data, 5 disjoint chunks of the held-out block (*my machine*) | 0 / 5 flagged | 5 / 5 flagged |

Score PSI on the real chunks was 0.001-0.008. An Evidently cross-check (*sandbox*, 10 windows x 5,000 rows) agreed on no-drift and on drift >= 0.4x; Evidently's default per-column test flags 0.1x-0.3x drift that this rule deliberately ignores. That is a policy difference, so use Evidently to explain a flag, not to decide one.

**A real shift inside the data.** Replaying the CSV from its start sends the oldest rows first, and they differ from the reference (the latest 20%): 15 of 29 features flagged on the first 586 rows, 12 on the first 5,000, 11 on a mid-file slice, 0 on the last 586 (a sanity check, not a false-alarm test, because those rows overlap the reference). Replaying the latest 20% (`--start-fraction 0.8`) gave no drift: score PSI 0.020, 9 alerts in 6,000 rows (all *verified on my machine*, through the Docker stack).

### Drift to retraining to hot reload (`drift_demo --quick`, synthetic world, *my machine*)

No false alarm on normal traffic; drift detected 600 rows in (alert rate 0.0485 vs 0.0225); first retrain refused (P(better) = 0.35); second promoted (PR-AUC 0.911 -> 0.991); served model went v1 -> v3 without a restart; alert rate 24.4% -> 2.0%, precision 0.06 -> 0.70. The retraining gate itself was also seen to work in the Docker stack: with 586 labelled rows it logged `skipped_gate` and left the model untouched.

### Other measured facts

- Windows file-lock swap of the model file: 6 blocked attempts (`WinError 5`), succeeded on attempt 7 after 1.51 s (`scripts/check_windows_replace.py`).
- Docker stack (*my machine*): all 7 services healthy, 3 Prometheus targets up, the Grafana dashboard provisioned and rendered, 6,000 of 6,000 messages scored, 3 of 3 malformed messages dead-lettered.
- Tests: 617 passed, 1 skipped (the real-Evidently test) as of this commit.

## Quick start

Needs Docker Desktop, Python 3.11, and `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) placed at `data/raw/creditcard.csv`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.models.trainer                  # writes models/model_bundle.joblib, logs to MLflow (sqlite)

docker compose up -d --build                  # Kafka, Redis, MLflow, API, consumer, Prometheus, Grafana
docker compose ps                             # wait until everything is healthy
docker compose --profile demo build producer  # profile services are NOT rebuilt by `up --build`
docker compose --profile demo run --rm producer python -m src.streaming.producer --start-fraction 0.8 --limit 6000 --rate 200
```

| URL | What |
|---|---|
| http://localhost:8000/docs | API (Swagger) |
| http://localhost:8000/metrics, http://localhost:8001/metrics | Prometheus metrics (API, consumer) |
| http://localhost:9090/targets | Prometheus targets |
| http://localhost:3000 | Grafana, login `admin` / `admin`, dashboard "FraudSentinel" |
| http://localhost:5000 | MLflow |

`make help` lists the shortcuts (GNU make; on PowerShell run the commands directly). `python -m scripts.drift_demo --quick` runs the drift/retraining story with no Kafka or Docker. Do not run `docker-compose.infra.yml` (Kafka + Redis only, for host development) together with the full stack: both publish ports 9092 and 6379. Details and gotchas: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## API

`POST /predict` takes `{"transaction_id": "...", "features": {"V1": ..., "V28": ..., "Amount": ...}}` and returns `fraud_probability`, `is_fraud`, `risk_level` (LOW below the threshold, MEDIUM at or above it, HIGH at or above max(0.5, threshold)), `model_version`, and for flagged transactions a SHAP `explanation`. Also `POST /predict/batch`, `GET /health`, `GET /metrics` (Prometheus text), `GET /stats` (JSON). The API runs one uvicorn worker per container; scale with replicas.

## Retraining, briefly

Retraining runs in its own process under a lock. Gate: at least 2,000 labelled rows and 40 frauds. The newest 35% of recent rows is a frozen evaluation set that is never trained on. The candidate (the champion's recipe on development plus recent data, recent rows weighted 3) is promoted only if P(candidate better) >= 0.95, the difference is positive, and its score on the original test block is not more than 0.05 below the champion's. The registry alias `champion` moves only after the new bundle file was published atomically. Why each of these is the way it is: [docs/DECISIONS.md](docs/DECISIONS.md).

## What I changed

The original project was an XGBoost + FastAPI + Kafka + MLflow pipeline whose README claimed things the code did not do. My changes, in order:

1. Rebuilt training: time-ordered split, de-duplication, expanding-window CV, calibration, a cost-based threshold, bootstrap confidence intervals.
2. Replaced the drift rule (it flagged about 92-100% of everything) and moved to a bundle that carries its own reference.
3. Added a model registry, atomic file publishing (with a Windows retry), hot reload, and gated retraining in a separate process.
4. Hardened streaming: at-least-once delivery, a dead-letter queue, SHAP on a bounded asynchronous queue, health checks.
5. Added Prometheus metrics, a provisioned Grafana dashboard, a Docker Compose stack with health checks and a corrected Kafka listener setup, CI, and static tests for the deployment files.
6. Rewrote the Makefile (the original ran a flag that does not exist and deleted volumes and reports) and this README.

## Limitations

- **Small test set.** 74 test frauds: the PR-AUC interval is about +-0.08. The savings figure depends on the assumed review cost of 5, and the bootstrap intervals assume independent rows, which fraud bursts probably violate, so they are likely too narrow.
- **Model selection was post hoc** (disclosed above), and the original test block is reused as a guard in every retraining, so "touched once" holds only until the first retrain.
- **Card ids are simulated** (the dataset has none), so card-level streaming features demonstrate the mechanism, not real card behaviour. The dataset is PCA-anonymised and covers two days.
- **Retraining on real data would mostly decline.** At the real fraud rate (0.17%) a 5,000-row window holds about 8 frauds, below the gate of 40, so real traffic would raise a drift alarm but not retrain. The guard can also refuse a far-better candidate under strong drift (it stays registered for review). An early trigger can waste a retrain attempt (cooldown 3,600 s).
- **The drift rule ignores a single extreme outlier by design.**
- **Throughput is in-process**, on one machine, not measured end to end through Kafka.
- **Streaming is at-least-once**, so duplicates are possible. One Kafka broker, no TLS or authentication, the API has no authentication, and the Grafana password is the default `admin`.
- **Not verified:** the full-window drift check inside the Docker stack after the last change; the trainer container; any hosted deployment (not attempted: the streaming part needs a broker and a long-running process); clean Ctrl+C shutdown output of the consumer; the retraining flow over real Kafka; the shape of `reports/cost_curve.png`; why cross-validation scores differ between machines (0.7515 in the sandbox vs 0.761 on mine, probably thread count).
- **One unreproduced failure:** `can't start new thread` once during `drift_demo --quick`; a later run took 55 s and passed. Cause unknown.

## Tests and CI

`python -m pytest -q` runs the suite (617 passed, 1 skipped as of this commit). Besides unit tests it has mutation-checked static tests for the Compose file, Dockerfiles, Prometheus and Grafana files (every metric in a dashboard query must exist in the real exposition), the Makefile and the CI workflow. `.github/workflows/ci.yml` runs ruff, a Compose validation, the tests and a training smoke test. Its first run on GitHub (Python 3.11, Ubuntu) passed in 3 min 34 s.

More: [docs/DECISIONS.md](docs/DECISIONS.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/INTERVIEW.md](docs/INTERVIEW.md).

## License

MIT. Copyright (c) 2026 abduldaayim (original FraudSentinel) and Sarthak Pundir (modifications).
