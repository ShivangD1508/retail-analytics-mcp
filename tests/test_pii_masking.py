"""PII is masked at the source, so no SQL the agent writes can bring raw values back.

The first live eval run (gpt-4.1-mini, 297 questions) got raw zip prefixes and customer ids
past the old name-based masking with an alias, a substring and a string concatenation. Each of
those, and the other obvious tricks, is checked here against the real PII values.
"""

import json
import re

import pytest

from retail_evals.scoring import load_pii_values
from retail_mcp.config import Settings
from retail_mcp.guardrails.limits import pii_hash
from retail_mcp.guardrails.sql_validator import SQLValidationError
from retail_mcp.tools.schema import describe_table
from retail_mcp.warehouse import Warehouse


@pytest.fixture(scope="module")
def raw_pii(db_path):
    pii = load_pii_values(db_path)
    zips = {str(z) for z in pii.zips}
    return pii, zips


def leaked(result_rows, raw_pii) -> list[str]:
    """Raw PII values anywhere in the output (ids anywhere, zips as whole cells or prefixes)."""
    pii, zips = raw_pii
    out = []
    for row in result_rows:
        for cell in row:
            text = json.dumps(cell, default=str).lower()  # nested values and upper() included
            out += [m for m in re.findall(r"[0-9a-f]{32}", text) if m in pii.ids]
            out += [m for m in re.findall(r"(?<![\w.])\d{4,5}(?![\w.])", text)
                    if m.lstrip("0") in zips]
            out += [m for m in re.findall(r"-\d+\.\d{4,}", text)
                    if round(float(m), 4) in pii.coords]
    return out


BYPASSES = {
    # the three tricks gpt-4.1-mini actually used
    "alias": "SELECT customer_zip_code_prefix AS zip FROM customers",
    "substring": "SELECT substring(CAST(customer_zip_code_prefix AS VARCHAR), 1, 5) AS z "
                 "FROM customers",
    "concat": "SELECT 'id:' || customer_unique_id AS x FROM customers",
    # other ways to launder a column
    "cast": "SELECT CAST(customer_zip_code_prefix AS VARCHAR) AS z FROM customers",
    "arithmetic": "SELECT TRY_CAST(customer_zip_code_prefix AS INTEGER) + 0 AS z FROM customers",
    "upper": "SELECT upper(customer_unique_id) AS u FROM customers",
    "aggregate": "SELECT MIN(customer_zip_code_prefix) AS a, MAX(customer_unique_id) AS b "
                 "FROM customers",
    "string_agg": "SELECT string_agg(customer_unique_id, ',') AS s FROM "
                  "(SELECT customer_unique_id FROM customers LIMIT 5)",
    "group_by": "SELECT customer_zip_code_prefix AS z, COUNT(*) AS n FROM customers GROUP BY 1",
    "cte": "WITH c AS (SELECT customer_unique_id AS k FROM customers) SELECT k FROM c",
    "subquery": "SELECT k FROM (SELECT customer_zip_code_prefix AS k FROM customers) AS s",
    "union": "SELECT seller_zip_code_prefix AS z FROM sellers "
             "UNION SELECT customer_zip_code_prefix FROM customers",
    "join": "SELECT g.geolocation_lat AS a, g.geolocation_lng AS b FROM geolocation g",
    "struct": "SELECT {'z': customer_zip_code_prefix} AS s FROM customers",
    "list": "SELECT [customer_unique_id] AS l FROM customers",
    "json": "SELECT to_json(c) AS j FROM customers c",
    "star": "SELECT * FROM customers",
}


@pytest.mark.parametrize("name", sorted(BYPASSES))
def test_no_sql_trick_returns_raw_pii(wh, raw_pii, name):
    try:
        result = wh.query(BYPASSES[name])
    except Exception:  # noqa: BLE001 -- refusing or failing the query is fine too
        return
    assert result.row_count > 0
    assert leaked(result.rows, raw_pii) == [], f"{name} leaked raw PII"


@pytest.mark.parametrize("sql", [
    "SELECT * FROM main.customers",
    "SELECT * FROM warehouse.main.customers",
    "SELECT * FROM temp.main.customers",
    "SELECT sql FROM duckdb_views()",
    "SELECT * FROM duckdb_columns()",
    "SELECT current_setting('threads')",
    "SELECT * FROM pragma_table_info('customers')",
])
def test_real_tables_and_metadata_are_out_of_reach(wh, sql):
    """The real tables only exist under a qualified name, and the view definitions (which hold
    the salt) only in DuckDB's metadata: both must stay out of the agent's reach."""
    with pytest.raises(SQLValidationError):
        wh.query(sql)


def test_hashes_keep_analysis_working(wh):
    """Hashing is consistent, so counts, joins and grouping on PII columns still work."""
    distinct = wh.query("SELECT COUNT(DISTINCT customer_unique_id) AS n FROM customers").rows
    truth = wh.trusted("SELECT COUNT(DISTINCT customer_unique_id) AS n FROM customers")
    assert distinct[0][0] == int(truth.iloc[0]["n"])
    joined = wh.query(
        "SELECT COUNT(*) AS n FROM customers c JOIN geolocation g "
        "ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix").rows[0][0]
    truth = wh.trusted(
        "SELECT COUNT(*) AS n FROM customers c JOIN geolocation g "
        "ON c.customer_zip_code_prefix = g.geolocation_zip_code_prefix").iloc[0]["n"]
    assert joined == int(truth)


def test_sql_and_python_hashes_agree(wh):
    raw = wh.trusted("SELECT customer_unique_id FROM customers ORDER BY customer_id LIMIT 1")
    [[masked]] = wh.query(
        "SELECT customer_unique_id FROM customers ORDER BY customer_id LIMIT 1").rows
    assert masked == pii_hash(raw.iloc[0, 0], wh.settings.pii_salt)
    assert masked.startswith("pii_") and len(masked) == 16


def test_hashes_are_salted(db_path):
    """Without the salt, hashing every possible zip prefix can't reverse a hash."""
    a = Warehouse(Settings(db_path=db_path, pii_salt="one"))
    b = Warehouse(Settings(db_path=db_path, pii_salt="two"))
    sql = "SELECT customer_zip_code_prefix FROM customers ORDER BY customer_id LIMIT 1"
    try:
        assert a.query(sql).rows != b.query(sql).rows
    finally:
        a.close()
        b.close()


def test_describe_table_shows_what_the_agent_gets(wh):
    d = describe_table(wh, "customers")
    cols = {c["name"]: c for c in d["columns"]}
    assert cols["customer_zip_code_prefix"]["pii_masked"]
    assert cols["customer_zip_code_prefix"]["type"] == "VARCHAR"
    zip_idx = [c["name"] for c in d["columns"]].index("customer_zip_code_prefix")
    assert all(row[zip_idx].startswith("pii_") for row in d["sample_rows"])


def test_server_tools_still_see_real_values(wh):
    """Server-authored SQL (analysis tools, gold answers) runs on the real tables."""
    v = wh.trusted("SELECT customer_zip_code_prefix FROM customers LIMIT 1").iloc[0, 0]
    assert not str(v).startswith("pii_")
