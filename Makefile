# ccr-lab Makefile
#
#   make install   create .venv and install pinned dependencies
#   make data      download fresh market data into a new snapshot (needs internet)
#   make load      snapshot -> DuckDB tables and data-quality report
#   make curve     bootstrap the curve, write curve tables and figure
#   make calibrate derive config/market_params_<date>.yaml (needs `make data` first)
#   make models    simulate risk factors, martingale checks, fan chart
#   make products  price the portfolio, pricing checks, DV01 tables
#   make exposure  EE, PFE, EPE, EEPE by netting set, with and without collateral
#   make cva       CVA per counterparty, CS01, curve-shift sensitivity
#   make attribution  Euler attribution to trades, incremental CVA of proposed trades
#   make assumptions  discounting and valuation assumption study
#   make sft       securities financing exposure, Basel E* benchmark, sweeps
#   make saccr     SA-CCR EAD against 1.4 x EEPE
#   make stress    Fed severely adverse scenario as instantaneous shocks
#   make ml        surrogate pricers against full repricing (LightGBM; on macOS needs libomp)
#   make backtest  PFE and VaR backtests and the monitoring report (needs `make data` first)
#   make test      run the test suite
#   make lint      ruff lint and format check
#   make run       run every offline stage from the snapshot
#   make all       lint, test and run: regenerates every number and figure in the README

PYTHON ?= .venv/bin/python
CONFIG ?= config/base.yaml
UV := $(shell command -v uv 2>/dev/null)

.PHONY: install data load curve calibrate models products exposure cva attribution assumptions sft saccr stress ml backtest test lint format run all clean

install:
ifdef UV
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) -r requirements.lock
	uv pip install --python $(PYTHON) -e . --no-deps
else
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.lock
	$(PYTHON) -m pip install -e . --no-deps
endif

data:
	$(PYTHON) -m ccr fetch --config $(CONFIG)

load:
	$(PYTHON) -m ccr load --config $(CONFIG)

curve:
	$(PYTHON) -m ccr curve --config $(CONFIG)

calibrate:
	$(PYTHON) -m ccr calibrate --config $(CONFIG)

models:
	$(PYTHON) -m ccr models --config $(CONFIG)

products:
	$(PYTHON) -m ccr products --config $(CONFIG)

exposure:
	$(PYTHON) -m ccr exposure --config $(CONFIG)

cva:
	$(PYTHON) -m ccr cva --config $(CONFIG)

attribution:
	$(PYTHON) -m ccr attribution --config $(CONFIG)

assumptions:
	$(PYTHON) -m ccr assumptions --config $(CONFIG)

sft:
	$(PYTHON) -m ccr sft --config $(CONFIG)

saccr:
	$(PYTHON) -m ccr saccr --config $(CONFIG)

stress:
	$(PYTHON) -m ccr stress --config $(CONFIG)

ml:
	$(PYTHON) -m ccr ml --config $(CONFIG)

backtest:
	$(PYTHON) -m ccr backtest --config $(CONFIG)

test:
	$(PYTHON) -m pytest -q --junitxml=reports/junit.xml

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests

run:
	$(PYTHON) -m ccr run --config $(CONFIG)

all: lint test run

clean:
	rm -rf .pytest_cache .ruff_cache data/ccr.duckdb data/ccr.duckdb.wal
