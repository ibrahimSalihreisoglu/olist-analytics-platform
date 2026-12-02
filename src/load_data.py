"""Step 1 of the pipeline: raw CSVs -> DuckDB tables -> analytical views.

Run:  python -m src.load_data
"""
from pathlib import Path

from src.config import RAW_DIR, SQL_DIR
from src.db import get_connection


def table_name(csv_path: Path) -> str:
    """olist_orders_dataset.csv -> orders"""
    return (csv_path.name.replace("olist_", "").replace("_dataset.csv", "").replace(".csv", ""))


def load_raw_tables(con, raw_dir=RAW_DIR) -> dict:
    files = sorted(Path(raw_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}. See data/README.md.")
    counts = {}
    for f in files:
        name = table_name(f)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM read_csv_auto('{f.as_posix()}')")
        counts[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchall()[0][0]
    return counts


def create_views(con) -> None:
    """Build the star-schema style views defined in sql/01_create_views.sql."""
    con.execute((SQL_DIR / "01_create_views.sql").read_text(encoding="utf-8"))


def main():
    con = get_connection()
    counts = load_raw_tables(con)
    for name, n in counts.items():
        print(f"{name:40s} {n:>10,} rows")
    create_views(con)
    n_clean = con.execute("SELECT COUNT(*) FROM orders_clean").fetchall()[0][0]
    print(f"\norders_clean view ready: {n_clean:,} delivered orders")
    con.close()


if __name__ == "__main__":
    main()
