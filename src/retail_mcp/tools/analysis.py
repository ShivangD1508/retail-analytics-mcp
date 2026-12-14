"""Server-authored analysis tools. The agent picks parameters; the SQL is ours.

These exist so agents don't have to hand-write funnel or cohort SQL (where most
text-to-SQL errors happen). Every parameter is whitelisted or bound, never interpolated raw.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from ..warehouse import Warehouse, _jsonable

FUNNEL_STEPS = [
    ("purchased", "order_purchase_timestamp"),
    ("approved", "order_approved_at"),
    ("shipped", "order_delivered_carrier_date"),
    ("delivered", "order_delivered_customer_date"),
]

Dimension = Literal["customer_state", "category", "payment_type", "seller_state"]
Metric = Literal["revenue", "orders", "customers", "aov", "avg_review_score", "late_delivery_rate"]

_DIMENSION_SQL = {
    "customer_state": "c.customer_state",
    "seller_state": "s.seller_state",
    "category": "COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')",
    "payment_type": "pay.payment_type",
}

# Metrics are computed over one row per (segment, order), so an order with several items counts
# once, not once per item. `so.revenue` is the order's revenue within that segment (for category
# and seller_state, only the items in that segment).
_METRIC_SQL = {
    "revenue": "ROUND(SUM(so.revenue), 2)",
    "orders": "COUNT(DISTINCT so.order_id)",
    "customers": "COUNT(DISTINCT c.customer_unique_id)",
    "aov": "ROUND(SUM(so.revenue) / NULLIF(COUNT(DISTINCT so.order_id), 0), 2)",
    "avg_review_score": "ROUND(AVG(r.review_score), 3)",
    "late_delivery_rate": (
        "ROUND(AVG(CASE WHEN o.order_delivered_customer_date > o.order_estimated_delivery_date "
        "THEN 1.0 WHEN o.order_delivered_customer_date IS NOT NULL THEN 0.0 END), 4)"
    ),
}


def _date_filter(start: date | None, end: date | None) -> tuple[str, list[Any]]:
    clauses, params = [], []
    if start:
        clauses.append("o.order_purchase_timestamp >= ?")
        params.append(start)
    if end:
        clauses.append("o.order_purchase_timestamp < ?")
        params.append(end)
    return (" AND ".join(clauses) or "TRUE"), params


def order_funnel(wh: Warehouse, start: date | None = None, end: date | None = None) -> dict:
    """Order lifecycle funnel: purchased -> approved -> shipped -> delivered -> reviewed."""
    where, params = _date_filter(start, end)
    # An order "reached" a step if that step OR any later step has a timestamp. The source has
    # missing intermediate timestamps (e.g. delivered orders with NULL approved_at); treating
    # those as "not observed" rather than "not reached" keeps the funnel monotonic.
    cols = [col for _, col in FUNNEL_STEPS]
    counts = ",\n".join(
        f"COUNT(COALESCE({', '.join(cols[i:])})) AS {name}"
        for i, (name, _) in enumerate(FUNNEL_STEPS)
    )
    df = wh.trusted(
        f"""
        SELECT {counts},
               COUNT(r.order_id) FILTER (WHERE o.order_delivered_customer_date IS NOT NULL)
                   AS reviewed
        FROM orders o
        LEFT JOIN (SELECT DISTINCT order_id FROM reviews) r USING (order_id)
        WHERE {where}
        """,
        params,
    )
    row = df.iloc[0]
    steps, prev, first = [], None, int(row["purchased"]) or 1
    for name in [s for s, _ in FUNNEL_STEPS] + ["reviewed"]:
        n = int(row[name])
        steps.append(
            {
                "step": name,
                "orders": n,
                "pct_of_start": round(n / first, 4),
                "step_conversion": round(n / prev, 4) if prev else 1.0,
            }
        )
        prev = n or 1
    return {"start": str(start) if start else None, "end": str(end) if end else None, "steps": steps}


def cohort_retention(
    wh: Warehouse,
    months: int = 6,
    start: date | None = None,
    end: date | None = None,
) -> dict:
    """Monthly first-purchase cohorts and the share of each cohort that bought again in month N."""
    months = max(1, min(int(months), 12))
    where, params = _date_filter(start, end)
    df = wh.trusted(
        f"""
        WITH buys AS (
            SELECT c.customer_unique_id AS person,
                   DATE_TRUNC('month', o.order_purchase_timestamp) AS m
            FROM orders o JOIN customers c USING (customer_id)
            WHERE o.order_status NOT IN ('canceled', 'unavailable')
        ),
        firsts AS (SELECT person, MIN(m) AS cohort FROM buys GROUP BY person),
        activity AS (
            SELECT f.cohort, b.person, DATE_DIFF('month', f.cohort, b.m) AS month_n
            FROM buys b JOIN firsts f USING (person)
        )
        SELECT cohort, month_n, COUNT(DISTINCT person) AS people
        FROM activity a
        WHERE month_n <= ? AND {where.replace('o.order_purchase_timestamp', 'a.cohort')}
        GROUP BY 1, 2 ORDER BY 1, 2
        """,
        [months, *params],
    )
    cohorts: dict[str, dict] = {}
    for rec in df.itertuples(index=False):
        key = rec.cohort.strftime("%Y-%m")
        c = cohorts.setdefault(key, {"cohort": key, "size": 0, "retention": {}})
        if rec.month_n == 0:
            c["size"] = int(rec.people)
        else:
            c["retention"][f"m{rec.month_n}"] = int(rec.people)
    for c in cohorts.values():
        size = c["size"] or 1
        c["retention"] = {k: round(v / size, 4) for k, v in sorted(c["retention"].items())}
    return {"months": months, "cohorts": list(cohorts.values())}


def segment_metrics(
    wh: Warehouse,
    dimension: Dimension,
    metric: Metric,
    start: date | None = None,
    end: date | None = None,
    top_n: int = 15,
    customer_state: str | None = None,
    ascending: bool = False,
) -> dict:
    """Rank segments of a dimension by a metric (e.g. revenue by customer_state), optionally
    for customers in one state only."""
    if dimension not in _DIMENSION_SQL:
        raise ValueError(f"dimension must be one of {sorted(_DIMENSION_SQL)}")
    if metric not in _METRIC_SQL:
        raise ValueError(f"metric must be one of {sorted(_METRIC_SQL)}")
    top_n = max(1, min(int(top_n), 50))
    where, params = _date_filter(start, end)
    if customer_state:
        state = customer_state.strip().upper()
        if not (len(state) == 2 and state.isalpha()):
            raise ValueError("customer_state must be a two-letter state code such as 'SP'")
        where += " AND c.customer_state = ?"
        params = [*params, state]
    df = wh.trusted(
        f"""
        WITH seg_orders AS (
            SELECT {_DIMENSION_SQL[dimension]} AS segment, o.order_id,
                   SUM(oi.price + oi.freight_value) AS revenue
            FROM orders o
            JOIN customers c USING (customer_id)
            LEFT JOIN order_items oi USING (order_id)
            LEFT JOIN products p USING (product_id)
            LEFT JOIN category_translation t USING (product_category_name)
            LEFT JOIN sellers s USING (seller_id)
            -- an order's payment type = its main payment method (largest payment), so each
            -- order has exactly one and results are deterministic
            LEFT JOIN (SELECT order_id,
                              FIRST(payment_type ORDER BY payment_value DESC, payment_type)
                                  AS payment_type
                       FROM payments GROUP BY 1) pay USING (order_id)
            WHERE o.order_status NOT IN ('canceled', 'unavailable') AND {where}
            GROUP BY 1, 2
        )
        SELECT so.segment, {_METRIC_SQL[metric]} AS value,
               COUNT(DISTINCT so.order_id) AS orders
        FROM seg_orders so
        JOIN orders o USING (order_id)
        JOIN customers c USING (customer_id)
        LEFT JOIN (SELECT order_id, AVG(review_score) AS review_score
                   FROM reviews GROUP BY 1) r USING (order_id)
        GROUP BY 1
        ORDER BY value {"ASC" if ascending else "DESC"} NULLS LAST, 1
        LIMIT {top_n}
        """,
        params,
    )
    return {
        "dimension": dimension,
        "metric": metric,
        **({"customer_state": customer_state.strip().upper()} if customer_state else {}),
        "order": "lowest first" if ascending else "highest first",
        "columns": list(df.columns),
        "rows": _jsonable(df),
        "note": ("revenue = item price + freight; canceled/unavailable orders excluded; "
                 "each order counted once per segment; payment_type = main payment method"),
    }
