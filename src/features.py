"""Feature engineering for the late-delivery model.

Design rule: use ONLY information available when the order is approved
(no delivery dates, no review score) - otherwise the model would leak the answer.
"""
import numpy as np
import pandas as pd

TARGET = "is_late"

NUMERIC = [
    "estimated_days", "distance_km", "n_items", "n_sellers", "items_value", "freight_value",
    "freight_ratio", "total_weight_g", "total_volume_cm3", "max_installments",
    "approval_lag_hours", "purchase_month_num", "purchase_dow", "purchase_hour", "same_state",
]
CATEGORICAL = ["customer_state", "seller_state", "main_category", "main_payment_type"]
FEATURES = NUMERIC + CATEGORICAL


def load_modeling_frame(con) -> pd.DataFrame:
    """Delivered orders (orders_clean view) as a pandas DataFrame."""
    return con.sql("SELECT * FROM orders_clean").df()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["freight_ratio"] = df["freight_value"] / df["items_value"].replace(0, np.nan)
    df["purchase_month_num"] = df["purchase_ts"].dt.month
    df["purchase_dow"] = df["purchase_ts"].dt.dayofweek
    df["purchase_hour"] = df["purchase_ts"].dt.hour
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype("float")
    return df


def top_categories(df: pd.DataFrame, n: int = 30) -> list:
    return df["main_category"].value_counts().head(n).index.tolist()


def to_categorical(df: pd.DataFrame, levels: dict) -> pd.DataFrame:
    """Cast categorical columns using fixed levels (unknown values -> NaN)."""
    out = df.copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=levels[col])
    return out


def build_dataset(df: pd.DataFrame):
    """Return X, y, timestamps and the categorical levels (needed again at inference time)."""
    df = add_features(df)
    keep = top_categories(df)
    df["main_category"] = df["main_category"].where(df["main_category"].isin(keep), "other")
    levels = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}
    df = to_categorical(df, levels)
    # orders with no item lines can't be modeled
    df = df[df["n_items"].notna()].reset_index(drop=True)
    X = df[FEATURES]
    y = df[TARGET].astype(int)
    meta = df[["order_id", "purchase_ts", "review_score", "items_value", "customer_state"]]
    return X, y, meta, levels, keep
