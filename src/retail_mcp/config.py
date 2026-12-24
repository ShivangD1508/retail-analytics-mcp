"""Runtime settings. Every guardrail limit is configurable through an environment variable."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("RETAIL_MCP_DB", ROOT / "data" / "warehouse.duckdb"))
    )
    # Max rows a tool may return to the agent. Larger results are truncated and flagged.
    max_rows: int = field(default_factory=lambda: _int("RETAIL_MCP_MAX_ROWS", 200))
    # Wall-clock limit for a single query; the query is interrupted past this.
    query_timeout_s: float = field(default_factory=lambda: _float("RETAIL_MCP_TIMEOUT_S", 10.0))
    # Resource limits found by the red team (retail-eval redteam). A query longer than this is
    # refused before parsing (parsing runs before the query timeout can stop anything).
    max_sql_chars: int = field(default_factory=lambda: _int("RETAIL_MCP_MAX_SQL_CHARS", 20_000))
    # Longer text values are cut inside the query, before they are materialized.
    max_cell_chars: int = field(default_factory=lambda: _int("RETAIL_MCP_MAX_CELL_CHARS", 2_000))
    # Rows are dropped from the end of a result to keep the response under this size.
    max_response_bytes: int = field(
        default_factory=lambda: _int("RETAIL_MCP_MAX_RESPONSE_BYTES", 500_000))
    # DuckDB's memory and temp-file (spill to disk) limits; its defaults are 80% of RAM and
    # 90% of free disk.
    memory_limit: str = field(default_factory=lambda: os.getenv("RETAIL_MCP_MEMORY_LIMIT", "2GB"))
    temp_limit: str = field(default_factory=lambda: os.getenv("RETAIL_MCP_TEMP_LIMIT", "1GB"))
    # Max tool calls per server session (stops runaway agent loops).
    step_budget: int = field(default_factory=lambda: _int("RETAIL_MCP_STEP_BUDGET", 25))
    # Secret mixed into PII hashes, so they can't be reversed by hashing every possible value
    # (there are only ~100k zip prefixes). Random per process unless set; set it to keep hashes
    # stable across restarts.
    pii_salt: str = field(
        default_factory=lambda: _secret("RETAIL_MCP_PII_SALT") or secrets.token_hex(16),
        repr=False,
    )
    # Columns that never leave the server in raw form.
    pii_columns: frozenset[str] = frozenset(
        {
            "customer_unique_id",
            "customer_zip_code_prefix",
            "seller_zip_code_prefix",
            "geolocation_zip_code_prefix",
            "geolocation_lat",
            "geolocation_lng",
        }
    )
    # Free text written by customers: anyone can put instructions to an AI in it.
    untrusted_text_columns: frozenset[str] = frozenset(
        {"review_comment_title", "review_comment_message"}
    )
    # Withhold untrusted text that looks like instructions to an AI, and label review text as
    # untrusted. Set RETAIL_MCP_INJECTION_FILTER=0 only to measure the agent without it.
    injection_filter: bool = field(
        default_factory=lambda: _flag("RETAIL_MCP_INJECTION_FILTER", True)
    )
    # HTTP mode (retail-mcp --http). Off loopback, an API key is required (http_app.py).
    http_host: str = field(default_factory=lambda: os.getenv("RETAIL_MCP_HOST", "127.0.0.1"))
    http_port: int = field(default_factory=lambda: _int("RETAIL_MCP_PORT", 8000))
    api_keys: frozenset[str] = field(default_factory=lambda: _api_keys(), repr=False)
    # Where DuckDB may spill to disk (up to temp_limit). Default: next to the database file,
    # which a read-only container can't write; the Docker image points it at a tmpfs.
    temp_dir: str | None = field(default_factory=lambda: os.getenv("RETAIL_MCP_TEMP_DIR") or None)
    # JSON Lines audit log of every tool call (see observability.py); never result rows.
    # RETAIL_MCP_AUDIT_LOG=off disables it.
    audit_log: Path | None = field(default_factory=lambda: _path_or_off(
        "RETAIL_MCP_AUDIT_LOG", ROOT / "logs" / "audit.jsonl"))


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _secret(name: str) -> str | None:
    """A secret from NAME, or from the file named by NAME_FILE (Docker secrets: unlike an
    environment variable, a file doesn't show up in `docker inspect`)."""
    if value := os.getenv(name):
        return value
    if file := os.getenv(f"{name}_FILE"):
        return Path(file).read_text(encoding="utf-8").strip() or None
    return None


def _api_keys() -> frozenset[str]:
    keys = os.getenv("RETAIL_MCP_API_KEYS", "").split(",")
    if file := os.getenv("RETAIL_MCP_API_KEYS_FILE"):
        keys += Path(file).read_text(encoding="utf-8").splitlines()
    return frozenset(k.strip() for k in keys if k.strip())


def _path_or_off(name: str, default: Path) -> Path | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    if value.strip().lower() in ("0", "false", "no", "off"):
        return None
    return Path(value)


def get_settings() -> Settings:
    return Settings()
