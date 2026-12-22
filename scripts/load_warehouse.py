"""Load the nine Olist CSVs into a DuckDB warehouse with clean table names and typed columns.

Works with either the real Kaggle download or `generate_sample_data.py` output (same schema).

Usage:
    python scripts/load_warehouse.py --raw data/raw --db data/warehouse.duckdb
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

TABLES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

TIMESTAMPS = {
    "orders": [
        "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "reviews": ["review_creation_date", "review_answer_timestamp"],
}

COMMENTS = {
    "customers": "One row per order-level customer_id. customer_unique_id identifies a person.",
    "orders": "One row per order, with lifecycle timestamps (purchase -> approved -> shipped -> delivered).",
    "order_items": "One row per item in an order. price + freight_value = item revenue.",
    "payments": "One row per payment record of an order (orders can have several).",
    "reviews": "Customer review per order; review_score 1-5, with optional free-text title and message.",
    "products": "Product catalog; category names are Portuguese (join category_translation).",
    "sellers": "Marketplace sellers.",
    "geolocation": "Zip-prefix to lat/lng lookup.",
    "category_translation": "Portuguese -> English product category names.",
}


def load(raw: Path, db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists():
        db.unlink()
    con = duckdb.connect(str(db))
    for table, fname in TABLES.items():
        path = raw / fname
        if not path.exists():
            raise FileNotFoundError(path)
        con.execute(
            f"CREATE TABLE {table} AS SELECT * FROM read_csv_auto(?, header=true)", [str(path)]
        )
        for col in TIMESTAMPS.get(table, []):
            con.execute(
                f"ALTER TABLE {table} ALTER {col} TYPE TIMESTAMP USING TRY_CAST({col} AS TIMESTAMP)"
            )
        con.execute(f"COMMENT ON TABLE {table} IS '{COMMENTS[table]}'")
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table:<22} {n:>9,} rows")
    con.close()
    print(f"Warehouse written to {db}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--db", type=Path, default=Path("data/warehouse.duckdb"))
    args = ap.parse_args()
    load(args.raw, args.db)
