PYTHON ?= python
IMAGE  ?= finrag-eval-lab:local
PORT   ?= 8000

.PHONY: help install test eval-ci eval-full index serve docker-build docker-up docker-down k8s-dry-run

help:
	@echo "FinRAG-Eval Lab — Common DevOps & MLOps Targets"
	@echo "  make install       Install full dev deps + Presidio spaCy model"
	@echo "  make test          Run pytest suite (offline-safe)"
	@echo "  make eval-ci       Run safety GATE suite (no vectorstore required)"
	@echo "  make eval-full     Run full 45-case + safety CI suite"
	@echo "  make index         Bootstrap v3_table_fixed hybrid index"
	@echo "  make serve         Run FastAPI + web dashboard locally on :$(PORT)"
	@echo "  make docker-build  Build multi-stage production Docker image"
	@echo "  make docker-up     Start hardened Docker Compose stack"
	@echo "  make docker-down   Stop Docker Compose stack"
	@echo "  make k8s-dry-run   Validate Kubernetes manifests with kubectl"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m spacy download en_core_web_sm

test:
	$(PYTHON) -m pytest -v

eval-ci:
	$(PYTHON) -m evals.harness.run_suite --safety-only

eval-full:
	$(PYTHON) -m evals.harness.run_suite

index:
	$(PYTHON) scripts/bootstrap_index.py --collection v3_table_fixed

serve:
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port $(PORT)

docker-build:
	docker build -t $(IMAGE) --build-arg PREBUILD_INDEX=0 .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

k8s-dry-run:
	kubectl apply --dry-run=client -k deploy/k8s/
