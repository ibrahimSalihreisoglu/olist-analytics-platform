"""Export star-schema CSVs for Power BI and small aggregate files for the Streamlit app.

Run:  python -m src.export_for_bi
"""
import pandas as pd

from src.config import APP_ASSETS_DIR, PROCESSED_DIR, SQL_DIR
from src.db import get_connection
from src.sql_utils import load_named_queries


def main():
    con = get_connection()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    APP_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    fact_cols = """order_id, customer_id, customer_unique_id, seller_id, order_status,
                   CAST(purchase_ts AS DATE) AS purchase_date, purchase_month,
                   customer_state, seller_state, main_category, main_payment_type,
                   n_items, items_value, freight_value, payment_value,
                   estimated_days, delivery_days, delay_days, is_late, review_score, distance_km"""
    tables = {
        "fact_orders": f"SELECT {fact_cols} FROM fact_orders",
        "dim_customer": """SELECT customer_unique_id, MIN(customer_city) AS customer_city,\n                               MIN(customer_state) AS customer_state\n                        FROM dim_customer\n                        GROUP BY customer_unique_id""",
        "dim_seller": "SELECT seller_id, seller_city, seller_state FROM dim_seller",
        "dim_product": "SELECT product_id, category FROM dim_product",
    }
    for name, q in tables.items():
        df = con.sql(q).df()
        df.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(df):,} rows")

    # date dimension
    lo, hi = con.execute("SELECT MIN(purchase_ts), MAX(purchase_ts) FROM fact_orders").fetchall()[0]
    d = pd.DataFrame({"date": pd.date_range(pd.Timestamp(lo).normalize(), pd.Timestamp(hi).normalize(), freq="D")})
    d["year"], d["month"], d["month_name"] = d.date.dt.year, d.date.dt.month, d.date.dt.strftime("%b")
    d["year_month"], d["weekday"] = d.date.dt.strftime("%Y-%m"), d.date.dt.day_name()
    d.to_csv(PROCESSED_DIR / "dim_date.csv", index=False)

    # tiny aggregates safe to commit (used by the deployed Streamlit app)
    qs = load_named_queries(SQL_DIR / "02_business_queries.sql")
    for name in ("monthly_kpis", "state_delivery", "late_vs_review", "delay_bucket_review"):
        con.sql(qs[name]).df().to_csv(APP_ASSETS_DIR / f"{name}.csv", index=False)
    print("app assets written to", APP_ASSETS_DIR)
    con.close()


if __name__ == "__main__":
    main()
