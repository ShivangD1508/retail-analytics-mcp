"""Read-only warehouse access with timeouts, row caps and PII masked at the source.

Two DuckDB connections to the same read-only file:
- the agent's (`query`): every table name resolves to a temporary view in which the PII
  columns are already salted hashes. Whatever SQL the agent writes (aliases, substrings,
  concatenation, aggregates), it only ever sees hashes. Masking output columns by *name* alone
  was bypassed in the first live eval run (`customer_zip_code_prefix AS zip`, `'id:' || ...`).
- the server's own (`trusted`): the real tables, for server-authored SQL (analysis tools,
  table metadata), whose outputs are aggregates, never PII.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import duckdb
import pandas as pd

from .config import Settings
from .guardrails.injection import UNTRUSTED_NOTE, WITHHELD, filter_sql
from .guardrails.limits import mask_pii, pii_hash_sql
from .guardrails.sql_validator import validate_sql


class QueryTimeout(RuntimeError):
    pass


class QueryError(ValueError):
    """The database rejected agent SQL. The message is DuckDB's own, cleaned up, so the agent
    can fix its query (the first live eval run lost 155 calls to a bare 'Error executing tool')."""


# Functions from other SQL dialects that agents reach for, and the DuckDB way to do it.
_DIALECT_HINTS = {
    "julianday": "date_diff('day', start_ts, end_ts) for whole days, or "
                 "epoch(end_ts - start_ts) / 86400 for fractional days",
    "datediff": "date_diff('day', start_ts, end_ts)",
    "strftime('%s'": "epoch(ts)",
    "unix_timestamp": "epoch(ts)",
    "to_days": "date_diff('day', start_ts, end_ts)",
    "dateadd": "ts + INTERVAL 30 DAY",
    "ifnull": "coalesce(a, b)",
    "isnull(": "coalesce(a, b) or `a IS NULL`",
}
_MAX_ERROR_CHARS = 600


def _clean_error(e: Exception, sql: str, salt: str) -> str:
    """DuckDB's message without the caret diagram and our row-cap wrapper, trimmed, with
    a DuckDB equivalent for functions from other dialects."""
    lines = [ln for ln in str(e).splitlines()
             if ln.strip() and not ln.startswith("LINE ") and not set(ln.strip()) <= {"^"}]
    msg = " ".join(ln.strip() for ln in lines)
    if len(msg) > _MAX_ERROR_CHARS:
        msg = msg[:_MAX_ERROR_CHARS] + " ..."
    low = sql.lower()
    hints = [f"{fn.rstrip('(')} -> {fix}" for fn, fix in _DIALECT_HINTS.items() if fn in low]
    if hints:
        msg += " | This is DuckDB SQL: " + "; ".join(hints)
    return msg.replace(salt, "***") if salt else msg


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    masked_columns: list[str]
    elapsed_ms: float
    sql: str
    tables: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "masked_columns": self.masked_columns,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "sql": self.sql,
            **self.notes,
        }


def _jsonable(df: pd.DataFrame) -> list[list[Any]]:
    out = df.astype(object).where(df.notna(), None)
    rows = []
    for rec in out.itertuples(index=False, name=None):
        rows.append(
            [v.isoformat() if hasattr(v, "isoformat") else (float(v) if hasattr(v, "dtype") else v)
             for v in rec]
        )
    return rows


class Warehouse:
    def __init__(self, settings: Settings):
        if not settings.db_path.exists():
            raise FileNotFoundError(
                f"Warehouse not found at {settings.db_path}. Run `make data` first."
            )
        self.settings = settings
        # read_only=True: even SQL that slipped past the validator cannot write.
        # No filesystem/network access from SQL, and the agent can't SET it back on.
        config = {"enable_external_access": False, "lock_configuration": True}
        self.raw_con = duckdb.connect(str(settings.db_path), read_only=True, config=config)
        self.con = duckdb.connect(str(settings.db_path), read_only=True, config=config)
        self._lock = threading.Lock()
        self.tables = {
            r[0].lower()
            for r in self.raw_con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        # Tables with customer-written free text (here: reviews); filled in by the views.
        self._untrusted_tables: set[str] = set()
        self.masked_columns = self._create_masked_views()


    def _create_masked_views(self) -> dict[str, list[str]]:
        """Shadow each table, on the agent's connection only, with a temp view of the same name
        whose PII columns are salted hashes and whose untrusted free text is filtered for
        prompt injection. Unqualified names resolve to temp views first, and
        the validator refuses qualified names, so the agent can't reach the real tables."""
        catalog = self.con.execute("SELECT current_database()").fetchone()[0]
        masked: dict[str, list[str]] = {}
        for table in sorted(self.tables):
            cols = [r[0] for r in self.raw_con.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_schema = 'main' "
                "AND table_name = ? ORDER BY ordinal_position", [table]).fetchall()]
            pii = [c for c in cols if c.lower() in self.settings.pii_columns]
            masked[table] = pii
            if any(c.lower() in self.settings.untrusted_text_columns for c in cols):
                self._untrusted_tables.add(table)
            select = ", ".join(f"{self._agent_column(c)} AS {_ident(c)}" for c in cols)
            self.con.execute(f"CREATE TEMP VIEW {_ident(table)} AS SELECT {select} "
                             f"FROM {_ident(catalog)}.main.{_ident(table)}")
        return masked

    def _agent_column(self, column: str) -> str:
        """How a column looks to the agent: PII hashed, injection-shaped free text withheld."""
        name = column.lower()
        if name in self.settings.pii_columns:
            return pii_hash_sql(_ident(column), self.settings.pii_salt)
        if self.settings.injection_filter and name in self.settings.untrusted_text_columns:
            return filter_sql(_ident(column))
        return _ident(column)

    def columns(self, table: str) -> pd.DataFrame:
        """Column names and types as the agent sees them (PII columns are VARCHAR hashes)."""
        if table not in self.tables:
            raise ValueError(f"Unknown table '{table}'")
        return self._run(f"DESCRIBE {_ident(table)}", con=self.con)

    def close(self) -> None:
        self.con.close()
        self.raw_con.close()

    def _run(self, sql: str, params: list | None = None,
             con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
        """Execute with a wall-clock timeout (DuckDB has none built in, so we interrupt)."""
        con = con or self.raw_con
        timer = threading.Timer(self.settings.query_timeout_s, con.interrupt)
        with self._lock:
            timer.start()
            try:
                return con.execute(sql, params or []).df()
            except duckdb.InterruptException as e:
                raise QueryTimeout(
                    f"Query exceeded {self.settings.query_timeout_s}s and was stopped. "
                    "Add filters or aggregate first."
                ) from e
            finally:
                timer.cancel()

    def query(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Validate, cap, run and mask an agent-written query."""
        cap = min(max_rows or self.settings.max_rows, self.settings.max_rows)
        checked = validate_sql(sql, self.tables)
        wrapped = f"SELECT * FROM ({checked.sql}) AS _q LIMIT {cap + 1}"
        t0 = time.perf_counter()
        try:
            df = self._run(wrapped, con=self.con)  # the masked views, never the real tables
        except duckdb.Error as e:
            raise QueryError(_clean_error(e, sql, self.settings.pii_salt)) from e
        elapsed = (time.perf_counter() - t0) * 1000
        truncated = len(df) > cap
        df = df.head(cap)
        df, masked = mask_pii(df, self.settings.pii_columns, self.settings.pii_salt)
        notes: dict[str, Any] = {}
        if self.settings.injection_filter and self._reads_untrusted_text(checked.tables):
            withheld = sum(isinstance(v, str) and WITHHELD in v
                           for row in df.itertuples(index=False, name=None) for v in row)
            notes = {"untrusted": UNTRUSTED_NOTE, "withheld_values": withheld}
        return QueryResult(
            columns=list(df.columns),
            rows=_jsonable(df),
            row_count=len(df),
            truncated=truncated,
            masked_columns=masked,
            elapsed_ms=elapsed,
            sql=checked.sql,
            tables=sorted(checked.tables),
            notes=notes,
        )

    def _reads_untrusted_text(self, tables: set[str] | frozenset[str]) -> bool:
        return any(t in self._untrusted_tables for t in tables)

    @property
    def untrusted_tables(self) -> frozenset[str]:
        """Tables with customer-written free text (see Settings.untrusted_text_columns)."""
        return frozenset(self._untrusted_tables)

    def trusted(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Run server-authored SQL (analysis tools) on the real tables. Never agent SQL."""
        return self._run(sql, params, con=self.raw_con)


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
