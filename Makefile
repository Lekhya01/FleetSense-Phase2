.PHONY: test lint demo train backtest api ingest
PYTHON ?= python

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

demo:
	$(PYTHON) -m pipeline.train --demo

train:
	$(PYTHON) -m pipeline.train

backtest:
	$(PYTHON) -m pipeline.train --backtest

api:
	uvicorn service.main:app --reload

ingest:
	$(PYTHON) -m fleet.data --ingest
