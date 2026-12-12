import duckdb
import pytest

from retail_mcp.guardrails.limits import StepBudget, StepBudgetExceeded
from retail_mcp.tools import analysis, schema


def test_connection_is_read_only(wh):
    # Even if SQL slipped past the validator, the connection itself refuses writes.
    with pytest.raises(duckdb.Error):
        wh.trusted("CREATE TABLE hacked AS SELECT 1")
    with pytest.raises(duckdb.Error):
        wh.trusted("SELECT * FROM read_csv_auto('/etc/hostname')")


def test_row_cap_and_truncation_flag(wh):
    r = wh.query("SELECT order_id FROM orders")
    assert r.row_count == wh.settings.max_rows
    assert r.truncated is True
    r = wh.query("SELECT COUNT(*) AS n FROM orders")
    assert r.row_count == 1 and r.truncated is False


def test_agent_cannot_raise_row_cap(wh):
    r = wh.query("SELECT order_id FROM orders", max_rows=10_000)
    assert r.row_count == wh.settings.max_rows


def test_pii_columns_are_hashed(wh):
    r = wh.query("SELECT customer_unique_id, customer_zip_code_prefix FROM customers LIMIT 5")
    assert set(r.masked_columns) == {"customer_unique_id", "customer_zip_code_prefix"}
    assert all(str(v).startswith("pii_") for row in r.rows for v in row)


def test_pii_hash_is_stable(wh):
    a = wh.query("SELECT customer_unique_id FROM customers ORDER BY customer_id LIMIT 3").rows
    b = wh.query("SELECT customer_unique_id FROM customers ORDER BY customer_id LIMIT 3").rows
    assert a == b


def test_step_budget():
    b = StepBudget(2)
    b.spend("a")
    b.spend("b")
    with pytest.raises(StepBudgetExceeded):
        b.spend("c")


def test_funnel_is_monotonic(wh):
    steps = analysis.order_funnel(wh)["steps"]
    counts = [s["orders"] for s in steps]
    assert counts == sorted(counts, reverse=True)
    assert [s["step"] for s in steps] == ["purchased", "approved", "shipped", "delivered", "reviewed"]


def test_funnel_matches_raw_sql(wh):
    total = wh.trusted("SELECT COUNT(*) AS n FROM orders").iloc[0]["n"]
    assert analysis.order_funnel(wh)["steps"][0]["orders"] == total


def test_cohort_retention_shape(wh):
    out = analysis.cohort_retention(wh, months=3)
    assert out["cohorts"]
    for c in out["cohorts"]:
        assert c["size"] > 0
        assert all(0 <= v <= 1 for v in c["retention"].values())


def test_segment_revenue_reconciles(wh):
    out = analysis.segment_metrics(wh, "customer_state", "revenue", top_n=50)
    total = wh.trusted(
        """SELECT ROUND(SUM(price + freight_value), 2) AS v FROM order_items
           JOIN orders USING (order_id)
           WHERE order_status NOT IN ('canceled', 'unavailable')"""
    ).iloc[0]["v"]
    assert sum(r[1] for r in out["rows"]) == pytest.approx(total, rel=1e-6)


def test_segment_rejects_unknown_dimension(wh):
    with pytest.raises(ValueError):
        analysis.segment_metrics(wh, "customer_id; DROP TABLE orders", "revenue")


def test_describe_table_flags_pii(wh):
    out = schema.describe_table(wh, "customers")
    flags = {c["name"]: c["pii_masked"] for c in out["columns"]}
    assert flags["customer_unique_id"] is True and flags["customer_state"] is False
    with pytest.raises(ValueError):
        schema.describe_table(wh, "nope")
