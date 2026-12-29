.PHONY: setup bootstrap ingest transform train export-pbi dashboard test lint typecheck all

PYTHON ?= python3

setup:
	$(PYTHON) -m pip install -e ".[dev]"

bootstrap:
	$(PYTHON) -m hk_resilience.cli bootstrap --days 21

ingest:
	$(PYTHON) -m hk_resilience.cli ingest --source all

transform:
	$(PYTHON) -m hk_resilience.cli transform

train:
	$(PYTHON) -m hk_resilience.cli train

export-pbi:
	$(PYTHON) -m hk_resilience.cli export-pbi

dashboard:
	streamlit run app/streamlit_app.py

test:
	pytest -v

lint:
	ruff check src tests app

typecheck:
	mypy src

all: bootstrap transform train export-pbi
