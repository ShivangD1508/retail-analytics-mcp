.PHONY: setup data warehouse golden test smoke eval-oracle lint serve all

ORDERS ?= 50000

setup:
	pip install -e ".[dev]"

data:
	python scripts/generate_sample_data.py --orders $(ORDERS) --out data/raw
	$(MAKE) warehouse

warehouse:
	python scripts/load_warehouse.py --raw data/raw --db data/warehouse.duckdb

golden:
	python evals/build_golden.py --db data/warehouse.duckdb

test:
	pytest -q

smoke:
	python scripts/smoke_test.py

# Scripted "perfect" agents: must score 100%, else a question, guardrail, scorer or tool is broken
eval-oracle:
	retail-eval run --agent sql-oracle --min-accuracy 1.0 --out evals/runs/sql-oracle.json
	retail-eval run --agent tool-oracle --min-accuracy 1.0 --out evals/runs/tool-oracle.json

lint:
	ruff check src tests evals scripts/smoke_test.py scripts/load_warehouse.py

serve:
	retail-mcp

all: setup data test smoke eval-oracle
