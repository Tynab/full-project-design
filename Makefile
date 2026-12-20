PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
VENV_PIP := $(VENV)/bin/pip
INSTALL_STAMP := $(VENV)/.installed
API_HOST ?= 127.0.0.1
API_PORT ?= 8000

.PHONY: setup install sample lint format test pipeline verify notebooks api docker-build lock

setup: $(INSTALL_STAMP)

install: setup

$(INSTALL_STAMP): pyproject.toml
	$(PYTHON) -m venv $(VENV)
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -e '.[aws,api,notebooks,test,dev]'
	touch $(INSTALL_STAMP)

sample: setup
	PYTHONPATH=src $(VENV_PYTHON) -m cooling_load.synthetic --output data/raw/cooling_load.csv

lint: setup
	$(VENV_PYTHON) -m ruff check .
	$(VENV_PYTHON) -m ruff format --check .

format: setup
	$(VENV_PYTHON) -m ruff check --fix .
	$(VENV_PYTHON) -m ruff format .

test: setup
	MPLBACKEND=Agg PYTHONPATH=src $(VENV_PYTHON) -m pytest

pipeline: setup
	MPLBACKEND=Agg $(VENV_PYTHON) scripts/run_notebooks.py

verify: lint test pipeline

notebooks: setup
	$(VENV_PYTHON) -m jupyter lab notebooks

# Listens on localhost only. Use `make api API_HOST=0.0.0.0` to expose it on
# your network on purpose.
api: setup
	PYTHONPATH=src $(VENV_PYTHON) -m uvicorn cooling_load.api.app:app --host $(API_HOST) --port $(API_PORT) --reload

docker-build:
	docker build -t cooling-load-api:local .


# Pin the API image's dependencies (with hashes) after editing requirements-api.txt.
lock: setup
	$(VENV_PIP) install --quiet 'uv>=0.5,<1'
	$(VENV)/bin/uv pip compile requirements-api.txt --universal --python-version 3.12 \
		--generate-hashes -o requirements-api.lock
