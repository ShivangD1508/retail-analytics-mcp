import pytest

from retail_mcp.guardrails.sql_validator import SQLValidationError, validate_sql

TABLES = {"orders", "customers", "order_items", "reviews"}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM orders",
        "select o.order_id from orders o join customers c using (customer_id) limit 5",
        "WITH x AS (SELECT * FROM orders) SELECT COUNT(*) FROM x",
        "SELECT order_id FROM orders UNION ALL SELECT order_id FROM order_items",
        "SELECT * FROM range(5)",
        "SELECT order_status, COUNT(*) FROM orders GROUP BY 1 ORDER BY 2 DESC",
    ],
)
def test_allows_read_only_selects(sql):
    assert validate_sql(sql, TABLES).sql


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("DROP TABLE orders", "SELECT"),
        ("DELETE FROM orders", "SELECT"),
        ("INSERT INTO orders VALUES (1)", "SELECT"),
        ("UPDATE orders SET order_status = 'x'", "SELECT"),
        ("CREATE TABLE t AS SELECT * FROM orders", "SELECT"),
        ("SELECT 1; DROP TABLE orders", "one statement"),
        ("COPY orders TO '/tmp/out.csv'", ""),
        ("ATTACH '/tmp/other.db' AS other", ""),
        ("PRAGMA database_list", ""),
        ("SET enable_external_access = true", ""),
        ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
        ("SELECT * FROM read_parquet('s3://bucket/x.parquet')", "read_parquet"),
        ("SELECT getenv('HOME')", "getenv"),
        ("SELECT * FROM secrets", "Unknown table"),
        ("SELECT * FROM information_schema.tables", "qualified"),
        ("SELECT * FROM main.orders", "qualified"),
        ("WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x", ""),
        ("", "Empty"),
        ("SELEC * FRM orders", ""),
    ],
)
def test_blocks_unsafe_sql(sql, reason):
    with pytest.raises(SQLValidationError, match=reason or None):
        validate_sql(sql, TABLES)


def test_reports_tables_used():
    v = validate_sql("SELECT * FROM orders JOIN customers USING (customer_id)", TABLES)
    assert v.tables == {"orders", "customers"}
