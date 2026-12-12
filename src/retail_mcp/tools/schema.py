"""Schema discovery tools, so the agent can ground its SQL in real tables and columns."""

from __future__ import annotations

from ..warehouse import Warehouse


def list_tables(wh: Warehouse) -> dict:
    df = wh.trusted(
        """
        SELECT table_name, comment, estimated_size AS approx_rows
        FROM duckdb_tables()
        WHERE schema_name = 'main'
        ORDER BY table_name
        """
    )
    return {
        "tables": [
            {"name": r.table_name, "description": r.comment, "approx_rows": int(r.approx_rows)}
            for r in df.itertuples(index=False)
        ]
    }


def describe_table(wh: Warehouse, table: str) -> dict:
    name = table.strip().lower()
    if name not in wh.tables:
        raise ValueError(f"Unknown table '{table}'. Available: {sorted(wh.tables)}")
    cols = wh.trusted(
        """
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_schema = 'main' AND table_name = ?
        ORDER BY ordinal_position
        """,
        [name],
    )
    sample = wh.query(f"SELECT * FROM {name} LIMIT 3", max_rows=3)
    pii = wh.settings.pii_columns
    return {
        "table": name,
        "columns": [
            {
                "name": r.column_name,
                "type": r.data_type,
                "nullable": r.is_nullable == "YES",
                "pii_masked": r.column_name.lower() in pii,
            }
            for r in cols.itertuples(index=False)
        ],
        "sample_rows": sample.to_dict()["rows"],
    }
