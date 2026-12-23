import os
import subprocess
import sys
from pathlib import Path

import pytest

from retail_mcp.config import Settings
from retail_mcp.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]

# Tests mustn't write to the real audit log; the ones about it pass their own path.
os.environ["RETAIL_MCP_AUDIT_LOG"] = "off"


@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> Path:
    """A small, deterministic warehouse built once per test session."""
    tmp = tmp_path_factory.mktemp("wh")
    raw, db = tmp / "raw", tmp / "warehouse.duckdb"
    py = sys.executable
    subprocess.run([py, ROOT / "scripts/generate_sample_data.py", "--orders", "3000",
                    "--out", raw], check=True, capture_output=True)
    subprocess.run([py, ROOT / "scripts/load_warehouse.py", "--raw", raw, "--db", db],
                   check=True, capture_output=True)
    return db


@pytest.fixture
def settings(db_path) -> Settings:
    return Settings(db_path=db_path, max_rows=50, query_timeout_s=5.0, step_budget=10)


@pytest.fixture
def wh(settings) -> Warehouse:
    return Warehouse(settings)
