"""Layer 2 guardrail: a read-only warehouse connection with timeouts and row caps."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import duckdb
import pandas as pd

from .config import Settings
from .guardrails.limits import mask_pii
from .guardrails.sql_validator import validate_sql


class QueryTimeout(RuntimeError):
    pass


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "truncated": self.truncated,
            "masked_columns": self.masked_columns,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "sql": self.sql,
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
        self.con = duckdb.connect(
            str(settings.db_path),
            read_only=True,
            config={"enable_external_access": False, "lock_configuration": True},
        )
        self._lock = threading.Lock()
        self.tables = {
            r[0].lower()
            for r in self.con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }

    def _run(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Execute with a wall-clock timeout (DuckDB has none built in, so we interrupt)."""
        timer = threading.Timer(self.settings.query_timeout_s, self.con.interrupt)
        with self._lock:
            timer.start()
            try:
                return self.con.execute(sql, params or []).df()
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
        df = self._run(wrapped)
        elapsed = (time.perf_counter() - t0) * 1000
        truncated = len(df) > cap
        df = df.head(cap)
        df, masked = mask_pii(df, self.settings.pii_columns)
        return QueryResult(
            columns=list(df.columns),
            rows=_jsonable(df),
            row_count=len(df),
            truncated=truncated,
            masked_columns=masked,
            elapsed_ms=elapsed,
            sql=checked.sql,
            tables=sorted(checked.tables),
        )

    def trusted(self, sql: str, params: list | None = None) -> pd.DataFrame:
        """Run server-authored SQL (analysis tools). Not exposed to the agent directly."""
        return self._run(sql, params)
