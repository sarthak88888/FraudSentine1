# FraudSentinel Makefile. Needs GNU make (Linux, macOS, WSL, Git Bash); on plain PowerShell run the commands directly.
PY ?= python
RUFF_RULES = --select F,E4,E7,E9 --ignore E701,E702,E703,E731

.PHONY: help install lint test smoke train api consumer stream demo infra-up infra-down up down reset logs clean

help:
	@echo "  make install     install Python dependencies"
	@echo "  make lint        ruff (the same rules as CI)"
	@echo "  make test        whole test suite"
	@echo "  make smoke       training pipeline end to end on tiny synthetic data"
	@echo "  make train       train on data/raw/creditcard.csv"
	@echo "  make api         API on :8000 (dev, auto-reload)"
	@echo "  make consumer    Kafka consumer (needs Kafka + Redis: make infra-up)"
	@echo "  make stream      replay ~6000 recent rows into Kafka (normal traffic)"
	@echo "  make demo        drift + retraining demo, no Kafka or Docker"
	@echo "  make infra-up / infra-down   Kafka + Redis only (host development)"
	@echo "  make up / down   the full stack (stop infra-up first: same ports)"
	@echo "  make reset       full stack down AND delete its volumes (MLflow history, Grafana, Prometheus)"
	@echo "  make clean       remove Python and tool caches"

install:
	$(PY) -m pip install -r requirements.txt

lint:
	ruff check $(RUFF_RULES) src tests scripts

test:
	$(PY) -m pytest -q

smoke:
	$(PY) -m pytest -q tests/test_trainer_smoke.py

train:
	$(PY) -m src.models.trainer

api:
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

consumer:
	$(PY) -m src.streaming.consumer

stream:
	$(PY) -m src.streaming.producer --start-fraction 0.8 --limit 6000 --rate 200

demo:
	$(PY) -m scripts.drift_demo --quick

infra-up:
	docker compose -f docker-compose.infra.yml up -d

infra-down:
	docker compose -f docker-compose.infra.yml down

up:
	docker compose up -d --build

down:
	docker compose down

reset:
	docker compose down -v

logs:
	docker compose logs -f --tail 50

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -not -path "./.venv/*" -prune -exec rm -rf {} +
