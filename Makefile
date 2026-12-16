# AgroVision — deploy-ready package Makefile
#
# Unix make targets.  On Windows, run these in Git Bash / WSL, or call the
# underlying commands directly (see DEPLOY.md).
#
#   make setup      create venv + install requirements.txt
#   make data       build processed data tables (prepare_data.py)
#   make train      train legacy v1 bundle (train.py)
#   make train-core train Phase 4 core-suitability (train_core.py)
#   make train-phase5 train Phase 5 context prior + economics (train_phase5.py)
#   make evaluate   evaluate fusion weights (evaluate_fusion.py)
#   make test       run pytest suite
#   make run        start Streamlit on localhost:8501
#   make docker     build the Docker image
#   make parity     run Playwright parity harness against a running app

PY ?= python
PIP ?= $(PY) -m pip
STREAMLIT ?= $(PY) -m streamlit
ROOT := $(shell pwd)

.PHONY: setup data train train-core train-phase5 evaluate test run docker parity help

help:
	@echo "AgroVision targets: setup data train train-core train-phase5 evaluate test run docker parity"

setup: ## Create virtual environment and install pinned dependencies
	$(PY) -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data: ## Build processed data tables
	$(PY) scripts/prepare_data.py

train: ## Train legacy v1 model bundle
	$(PY) scripts/train.py

train-core: ## Train Phase 4 core-suitability model
	$(PY) scripts/train_core.py --fresh

train-phase5: ## Train Phase 5 context prior + relative economics
	$(PY) scripts/train_phase5.py

evaluate: ## Evaluate fusion weights (offline API)
	$(PY) scripts/evaluate_fusion.py

test: ## Run pytest suite
	$(PY) -m pytest tests/ -q

run: ## Start Streamlit dashboard on http://localhost:8501
	$(STREAMLIT) run app.py --server.headless true --server.port 8501

docker: ## Build the Docker image
	docker build -t agrovision:latest .

parity: ## Run Playwright parity harness against a running app (default label: local)
	$(PY) scripts/parity_check.py --base-url http://127.0.0.1:8501 --label local
