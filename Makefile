.PHONY: setup data warehouse golden test smoke eval-oracle eval-claude eval-openai lint serve all

ORDERS ?= 50000
MODEL ?= claude-opus-5-5
EFFORT ?= medium
LIMIT ?= 20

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

# Real Claude through the MCP tools; costs money. `ant auth login` or set ANTHROPIC_API_KEY.
eval-claude:
	retail-eval run --agent claude --model $(MODEL) --effort $(EFFORT) --sample $(LIMIT)

# An OpenAI model through the same tools; costs money. Needs OPENAI_API_KEY.
# make eval-openai OPENAI_MODEL=<id> PRICE_IN=<usd per 1M> PRICE_OUT=<usd per 1M>
eval-openai:
	retail-eval run --agent openai --model $(OPENAI_MODEL) --sample $(LIMIT) \
		$(if $(PRICE_IN),--price-in $(PRICE_IN)) $(if $(PRICE_OUT),--price-out $(PRICE_OUT))

lint:
	ruff check src tests evals scripts/smoke_test.py scripts/load_warehouse.py

serve:
	retail-mcp

all: setup data test smoke eval-oracle
