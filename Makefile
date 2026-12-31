PYTHON ?= python3
BIN := .venv/bin

.PHONY: setup data pipeline test lint dashboard all

setup:
	$(PYTHON) -m venv .venv
	$(BIN)/pip install -q -c requirements.lock -e ".[dev,dashboard,notebook]"

data:
	$(BIN)/solar-potential download

pipeline:
	$(BIN)/solar-potential all

test:
	$(BIN)/pytest --cov=solar_potential

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy

dashboard:
	$(BIN)/streamlit run dashboard/app.py

all: setup lint test pipeline
