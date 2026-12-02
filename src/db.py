from pathlib import Path

import duckdb

from src.config import DB_PATH


def get_connection(path=None):
    """Open (or create) the DuckDB database file."""
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))
