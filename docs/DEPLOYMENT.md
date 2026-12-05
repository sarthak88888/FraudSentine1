# Deployment

## What was run, and where

| Setup | Status |
|---|---|
| Full stack on one machine: `docker compose up -d --build` (Kafka, Redis, MLflow, API, consumer, Prometheus, Grafana) | Verified on Docker Desktop / Windows 11 (all services healthy, 3 Prometheus targets up, dashboard loaded, 6,000 messages scored) |
| API only on a hosting platform (Render, Railway, Hugging Face Spaces, ...) | **Not deployed. Not tested.** Steps below are a plan. |
| Streaming part (Kafka consumer, drift monitor, retraining) on a hosted free tier | **Not possible as designed**: it needs a Kafka broker, Redis and a long-running process with a writable disk. I did not find or test a free host for these. |

## Docker notes (learned while verifying)

- `docker compose up -d --build` does not rebuild services behind a profile. After changing code, run
  `docker compose --profile demo build producer` and `docker compose --profile train build trainer`.
  A stale image fails with `unrecognized arguments`.
- Do not run `docker-compose.infra.yml` and `docker-compose.yml` together: both publish ports 9092 and 6379.
- `docker compose down -v` deletes the MLflow, Prometheus and Grafana volumes. `make down` keeps them.
- Kafka needs a fixed hostname in compose: with the random container-id hostname the broker crashed with `UnknownHostException`.

## Hosting the API alone (plan, unverified)

The API is one stateless FastAPI process (`docker/Dockerfile.api`, one uvicorn worker, `/health`, `/metrics`).

1. **The image has no model.** `.dockerignore` excludes `models/`, and `models/*.joblib` is git-ignored. A host that builds from
   the repository will start an API with no model loaded: `/health` reports unhealthy. Either train and bake
   `models/model_bundle.joblib` into a hosting-only image (about 7 MB), or download it at start-up from storage you control.
2. Point the platform at `docker/Dockerfile.api` and set its port to 8000 (the Dockerfile does not read `$PORT`).
3. Set the health-check path to `/health`.
4. One worker per container: the in-process stats and the `/metrics` registry are per process, so scale with replicas.
5. Free tiers usually sleep idle services and cold-start slowly; check each provider's current limits yourself before relying on one.

The model scores a transaction from its 29 features; it has no card history. The card-level features come from the streaming
path (Redis, simulated card ids), so a hosted API scores single transactions only.
