# Upgrade audit

Scope: the repository as it stands after Phase 7 (README, CI green on GitHub). This audit changes no code. Every finding names how it was established:
**[read]** = I read the code or config, **[tool]** = a scanner printed it (command listed in the last section), **[ran]** = verified by running it earlier in this project, **[not checked]** = I did not verify it.

## 1. Current architecture

Producer replays the Kaggle CSV to Kafka (`transactions`). The consumer scores micro-batches (up to 100 messages, 0.5 s wait), optionally adds Redis per-card velocity features (simulated card ids; the model does not use them), emits `fraud_alerts`, `fraud_explanations` (SHAP on a bounded async queue) and `transactions_dlq`, then flushes and commits offsets (at-least-once). A drift monitor inside the consumer compares a 5,000-row live window with a reference stored in the model bundle; it can launch a separate retraining process (gated), which registers a candidate in MLflow, and publishes a new bundle file atomically; a watcher hot-reloads it between batches. A FastAPI service scores single and batch requests. Prometheus scrapes API and consumer, Grafana shows a provisioned dashboard. Docker Compose runs it all; CI runs ruff, compose validation, tests and a training smoke test.

## 2. Existing working features

Verified on the author's machine or on GitHub during this project **[ran]**: time-ordered split with de-duplication; expanding-window CV; five candidates (xgb_none, xgb_scale_pos_weight, xgb_smote, logreg, random_forest); calibration; cost-based threshold; bootstrap CIs; SHAP explanations; at-least-once streaming with dead-letter topic; drift rule (PSI plus effect size); gated retraining with candidate-versus-champion comparison and promotion; hot reload; Prometheus metrics; 15-panel Grafana dashboard; Docker stack (7 services healthy); 617 tests; CI green twice.

## 3. Findings

### 3.1 Security (highest priority)

| # | Finding | Evidence |
|---|---|---|
| S1 | The API has no authentication or authorization. `/predict`, `/stats`, `/metrics`, `/docs` are open. | [read] `src/api/main.py`: no `Depends`, bearer or key handling |
| S2 | CORS allows every origin. | [read] `main.py:109` `allow_origins=["*"]` |
| S3 | No rate limiting; no audit log of API calls. | [read] no limiter or audit code |
| S4 | Model files are loaded with `joblib.load` and `pickle.load` with no integrity check (hash or signature). Anyone who can write `models/` can run code in the API or consumer. The watcher only checks that a file loads. | [read] `src/scoring.py:50`, `src/explainability/shap_explainer.py:163`; [tool] bandit B301 (medium) on the pickle load |
| S5 | Kafka is plaintext, Redis has no password, and every published port binds all interfaces (7 ports in `docker-compose.yml`). | [read] compose and `src/streaming/kafka_io.py` (no `security.protocol` or SASL settings) |
| S6 | Grafana defaults to `admin`/`admin`, and `.env.example` repeats it. | [read] |
| S7 | Dependency advisories: 54 across 27 pinned packages: mlflow 2.10.0 (49), fastapi 0.109.0 (1, fixed in 0.109.1), python-dotenv 1.0.0 (1), tqdm 4.66.1 (1), scikit-learn 1.4.0 (1), pytest 7.4.4 (1, dev only). Applicability is **not triaged**: several MLflow advisories concern a server exposed to untrusted users, and here it is local. | [tool] pip-audit |
| S8 | `sqlalchemy>=2.0,<2.1` is a range, not a pin (so builds are not reproducible); base images use tags, not digests. | [read] |

### 3.2 ML pipeline

| # | Finding | Evidence |
|---|---|---|
| M1 | One dataset only; no ingestion interface, no data-validation step, no dataset version or hash. | [read] no matches for dataset version/hash |
| M2 | No LightGBM or CatBoost candidate; no rolling-window backtest (expanding-window CV exists). | [read] |
| M3 | **The original test block is reused as a guard in every retraining.** This conflicts with the brief's rule that the final test set must not be used repeatedly for retraining decisions, and with this project's own "touched once" claim after the first retrain. Fixing it needs a design decision (a separate validation holdout costs training data). | [read] `src/monitoring/retrain.py`; README Limitations |
| M4 | Predictions carry `model_version` only. No feature-pipeline version, dataset version or training timestamp is attached. | [read] `trainer.py` metadata, `schemas.py` |
| M5 | Real data would mostly decline retraining (about 8 frauds per 5,000-row window vs a gate of 40); the retraining demo uses synthetic data. Already disclosed in the README. | [ran] |

### 3.3 Streaming

| # | Finding | Evidence |
|---|---|---|
| K1 | Redelivery can produce duplicate alerts; the code documents that consumers must de-duplicate. No guard exists in the service. | [read] `service.py` docstring |
| K2 | No exponential backoff for processing failures; Redis feature failures retry on a fixed 10 s timer; there is no retry-exhaustion path other than the dead-letter topic for malformed input. | [read] |
| K3 | Event validation is a manual check (`transaction_id` plus a `features` object). No schema version, no registry. | [read] `service.py:248` |
| K4 | No consumer-lag metric. | [read] no `get_watermark_offsets` or lag gauge in `src/` |
| K5 | The only throughput numbers are in-process; there is no end-to-end Kafka load test and no failure-injection test (Kafka down, Redis down, restart) beyond unit-level fakes. | [read] `scripts/load_test.py` |

### 3.4 MLOps

| # | Finding | Evidence |
|---|---|---|
| O1 | No automatic rollback. Promotion is gated, but a promoted model that later degrades is not reverted. | [read] no rollback code |
| O2 | Drift history exists only as JSON files in `reports/drift/` and Grafana gauges; there is no history view or alert rule. | [read] |

### 3.5 Code quality and CI

| # | Finding | Evidence |
|---|---|---|
| Q1 | mypy reports 33 errors in 15 of 37 source files. About 70% of function definitions carry a return annotation (125 of 179, a rough grep, not a coverage measure). | [tool] mypy; [read] grep |
| Q2 | bandit: 1 medium (pickle load), 4 low (subprocess import, pickle import, a try/except/pass in `scripts/load_test.py:56`, an `assert` in `preprocessor.py:67`). | [tool] bandit |
| Q3 | Logging is plain-text, not structured; 4 `print()` calls remain in `src/`. | [read] grep |
| Q4 | CI has no type check, security scan, Docker build, coverage measurement or deploy workflow. Test coverage has never been measured. | [read] `.github/workflows/ci.yml` |
| Q5 | Docs missing against the brief: ARCHITECTURE, SECURITY, ML_PIPELINE, MLOPS, TESTING, PERFORMANCE. | [read] |

## 4. Recommendation: what to do, and what not to

Doing everything in the brief would take many weeks, and parts of it add risk without improving the project. Ranked by value for a portfolio and for real reliability:

**Tier 1: do (verifiable locally, high value)**
1. **Security** (S1 to S6, S8): authenticated API with roles, locked CORS, rate limiting, audit log; SHA-256 integrity check of model files before loading; Redis password; ports bound to 127.0.0.1; Grafana password required from the environment.
2. **Dependencies** (S7): bump fastapi, python-dotenv, tqdm, scikit-learn and pytest where compatible; **triage** MLflow rather than blind-upgrade (a 2.10 to 3.x jump can break the registry code); pin sqlalchemy.
3. **Streaming reliability** (K1 to K4): idempotent alerts, backoff and retry exhaustion into the dead-letter topic, a consumer-lag metric with a Grafana panel, failure-injection tests.
4. **MLOps** (O1, M4, M3): rollback, lineage fields on every prediction, and a decision on the test-set reuse.
5. **CI** (Q1, Q2, Q4): bandit, pip-audit, mypy (gradual), Docker build, coverage.

**Tier 2: worthwhile, more cost**: an end-to-end Kafka and API load test with Locust (it would replace the in-process numbers, M5/K5); LightGBM/CatBoost as optional candidates; rolling backtest; Kafka SASL/TLS (needs certificate handling in Compose); JSON-schema versioning (a Confluent Schema Registry adds a service for little gain here); separate dev/test/prod Compose files.

**Tier 3: recommend skipping for now**
- **IEEE-CIS dataset:** needs Kaggle credentials and licence acceptance, has a different, much larger feature schema, and the brief itself warns against blind merging. Large effort, little interview value over the current work.
- **AWS ECS/EC2, PostgreSQL, S3:** cannot be verified without an AWS account, and the brief forbids claiming an unverified deployment. A written plan already exists in `docs/DEPLOYMENT.md`.
- **Screenshots for the README:** I cannot take them. A real Grafana screenshot (you already have one) can be added by you.

## 5. Decisions needed before Phase 1

1. **Auth model:** JWT with users defined by environment variables and hashed passwords (matches the brief), or API keys (simpler)? I recommend JWT with three roles.
2. **Test-set reuse (M3):** carve a separate validation holdout for retraining decisions (honest, costs training data), or keep the guard and keep documenting it?
3. **MLflow:** triage the advisories and keep 2.10 for now, or attempt an upgrade with full regression testing?
4. **Scope:** confirm Tier 1, and say which Tier 2 items you want.

## 6. Reproducing the scans

Run in a Python 3.12 virtual environment with the project's requirements installed (Linux sandbox, not the author's machine):

```
bandit -q -r src scripts
mypy src --ignore-missing-imports
pip-audit -r requirements-audit.txt --no-deps --disable-pip   # requirements.txt without jupyter/ipykernel, sqlalchemy pinned to 2.0.59
```

Caveats: advisory counts depend on the advisory database at scan time; the audit read the sandbox copy of the repository, so run `git diff` against your checkout to confirm they match.
