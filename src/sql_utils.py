import re
from pathlib import Path


def load_named_queries(path):
    """Read a .sql file whose queries are separated by `-- name: <query_name>` lines."""
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}
