"""Central paths and constants. Override paths with environment variables
(handy in Colab where data lives on Google Drive)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = Path(os.getenv("OLIST_RAW_DIR", ROOT / "data" / "raw"))
DB_PATH = Path(os.getenv("OLIST_DB_PATH", ROOT / "data" / "olist.duckdb"))
PROCESSED_DIR = Path(os.getenv("OLIST_PROCESSED_DIR", ROOT / "data" / "processed"))

SQL_DIR = ROOT / "sql"
MODELS_DIR = ROOT / "models"
APP_ASSETS_DIR = ROOT / "app" / "assets"
FIGURES_DIR = ROOT / "docs" / "figures"
DOCS_DIR = ROOT / "docs"

RANDOM_STATE = 42
# Months with reliable volume in the Olist data (2016 and Sep/Oct 2018 are very sparse)
ANALYSIS_START = "2017-01-01"
ANALYSIS_END = "2018-08-31"
