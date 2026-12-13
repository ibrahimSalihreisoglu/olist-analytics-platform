"""Validate exported Power BI tables and their relationship keys."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "processed"


def read(name: str) -> pd.DataFrame:
    path = ROOT / f"{name}.csv"
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty BI export: {path}")
    return pd.read_csv(path)


def require_unique(frame: pd.DataFrame, column: str, table: str) -> None:
    if frame[column].isna().any():
        raise ValueError(f"{table}.{column} contains null keys")
    if frame[column].duplicated().any():
        raise ValueError(f"{table}.{column} is not unique")


def main() -> None:
    fact = read("fact_orders")
    customers = read("dim_customer")
    sellers = read("dim_seller")
    dates = read("dim_date")

    require_unique(fact, "order_id", "fact_orders")
    require_unique(customers, "customer_unique_id", "dim_customer")
    require_unique(sellers, "seller_id", "dim_seller")
    require_unique(dates, "date", "dim_date")

    customer_keys = set(customers["customer_unique_id"].dropna())
    fact_customer_keys = set(fact["customer_unique_id"].dropna())
    if not fact_customer_keys.issubset(customer_keys):
        raise ValueError("fact_orders contains customer keys missing from dim_customer")

    seller_keys = set(sellers["seller_id"].dropna())
    fact_seller_keys = set(fact["seller_id"].dropna())
    if not fact_seller_keys.issubset(seller_keys):
        raise ValueError("fact_orders contains seller keys missing from dim_seller")

    date_keys = set(dates["date"].dropna().astype(str))
    fact_date_keys = set(fact["purchase_date"].dropna().astype(str))
    if not fact_date_keys.issubset(date_keys):
        raise ValueError("fact_orders contains purchase dates missing from dim_date")

    print(
        "BI export validation passed: "
        f"{len(fact):,} order rows, {len(customers):,} unique customers, "
        f"{len(sellers):,} sellers, {len(dates):,} dates."
    )


if __name__ == "__main__":
    main()
