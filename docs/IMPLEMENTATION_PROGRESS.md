# Implementation progress

Status scale: **Not started**, **In progress**, **Implemented** (code written), **Tested** (automated tests pass), **Verified** (observed working end to end where it matters: the author's machine, the Docker stack or GitHub). A feature is not marked beyond what was actually done.

## Baseline (before the upgrade)

| Feature | Status | Basis |
|---|---|---|
| Time split, de-duplication, expanding-window CV | Verified | author's machine |
| Five model candidates, calibration, cost-based threshold | Verified | author's machine |
| Streaming: micro-batches, at-least-once, dead letters, async SHAP | Verified | Docker stack, 6,000 messages |
| Drift rule, gated retraining, hot reload | Verified (retraining on synthetic data only) | drift demo, Docker run |
| Prometheus metrics, Grafana dashboard | Verified | Docker stack |
| Docker Compose stack, CI (ruff, compose, tests, smoke) | Verified | Docker stack; GitHub Actions green twice |
| Full-window drift check inside Docker | Tested | unit tests only; Docker run pending |

## Upgrade backlog (nothing started)

| Feature | Tier | Status |
|---|---|---|
| API authentication, roles, rate limit, audit log, CORS | 1 | Not started |
| Model integrity check (SHA-256) | 1 | Not started |
| Redis password, loopback ports, Grafana password from env | 1 | Not started |
| Dependency advisories triage and bumps | 1 | Not started |
| Idempotent alerts, backoff and retry exhaustion | 1 | Not started |
| Consumer lag metric and failure-injection tests | 1 | Not started |
| Automatic rollback, lineage fields | 1 | Not started |
| Test-set reuse decision (M3) | 1 | Not started (needs a decision) |
| CI: bandit, pip-audit, mypy, Docker build, coverage | 1 | Not started |
| Locust and end-to-end Kafka benchmark | 2 | Not started |
| LightGBM/CatBoost candidates, rolling backtest | 2 | Not started |
| Kafka SASL/TLS | 2 | Not started |
| JSON-schema versioning | 2 | Not started |
| Dev/test/prod Compose files | 2 | Not started |
| New docs (ARCHITECTURE, SECURITY, ML_PIPELINE, MLOPS, TESTING, PERFORMANCE) | 1 | Not started |
| IEEE-CIS dataset, AWS deployment, PostgreSQL/S3 | 3 | Recommended to skip (see `UPGRADE_AUDIT.md`) |
