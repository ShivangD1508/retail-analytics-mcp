"""Layer 1 guardrail: static validation of agent-written SQL before it reaches the warehouse.

Defense in depth -- the warehouse connection is also opened read-only (layer 2), and every
result is capped and masked (layer 3). This layer gives the agent a clear, fixable error
message instead of a raw database exception.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

# Table functions / commands that touch the filesystem, network, or session state.
BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_text", "read_blob", "glob", "parquet_scan", "csv_scan", "httpfs",
    "sqlite_scan", "postgres_scan", "mysql_scan", "query_table", "getenv",
}

# Functions that expose the database's own metadata or settings (view definitions, secrets,
# configuration). The masked views' definitions contain the PII salt, so these must stay out.
BLOCKED_PREFIXES = ("duckdb_", "pragma_", "sqlite_", "pg_")
BLOCKED_FUNCTIONS |= {"current_setting", "which_secret", "sql_auto_complete", "query"}
# Table functions are allowed only from this list; everything else (metadata, file readers,
# extensions) is refused, so a new DuckDB table function can't open a hole.
ALLOWED_TABLE_FUNCTIONS = {"range", "generate_series", "unnest"}

BLOCKED_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.Command, exp.Copy, exp.Attach, exp.Detach, exp.Pragma, exp.Set, exp.Use,
    exp.Transaction, exp.Commit, exp.Rollback, exp.Grant, exp.TruncateTable,
)


class SQLValidationError(ValueError):
    """Raised when SQL fails a guardrail. The message is safe to show the agent."""


@dataclass(frozen=True)
class ValidatedSQL:
    sql: str
    tables: frozenset[str]


def validate_sql(sql: str, allowed_tables: set[str]) -> ValidatedSQL:
    """Return normalized SQL if it is a single read-only SELECT over allowed tables."""
    if not sql or not sql.strip():
        raise SQLValidationError("Empty query.")

    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise SQLValidationError(f"Could not parse SQL: {str(e).splitlines()[0]}") from e

    if len(statements) != 1:
        raise SQLValidationError("Exactly one statement is allowed per call.")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.With)):
        raise SQLValidationError(
            f"Only SELECT queries are allowed (got {type(tree).__name__.upper()})."
        )

    for node in tree.walk():
        if isinstance(node, BLOCKED_NODES):
            raise SQLValidationError(f"{type(node).__name__.upper()} is not allowed.")
        if isinstance(node, (exp.Anonymous, exp.Func)):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name in BLOCKED_FUNCTIONS or name.startswith(BLOCKED_PREFIXES):
                raise SQLValidationError(f"Function {name}() is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables = set()
    for table in tree.find_all(exp.Table):
        if table.args.get("db") or table.args.get("catalog"):
            raise SQLValidationError("Schema- or catalog-qualified table names are not allowed.")
        name = table.name.lower()
        if not name:  # a table function such as range()
            fn = table.this
            fn_name = (fn.name if isinstance(fn, exp.Anonymous) else
                       fn.sql_name() if isinstance(fn, exp.Func) else "").lower()
            if fn_name not in ALLOWED_TABLE_FUNCTIONS:
                raise SQLValidationError(
                    f"Table function {fn_name or table.sql()}() is not allowed. Query the "
                    "warehouse tables instead (see list_tables).")
            continue
        if name in cte_names:
            continue
        if name not in allowed_tables:
            raise SQLValidationError(
                f"Unknown table '{name}'. Call list_tables to see what is available."
            )
        tables.add(name)

    return ValidatedSQL(sql=tree.sql(dialect="duckdb"), tables=frozenset(tables))
