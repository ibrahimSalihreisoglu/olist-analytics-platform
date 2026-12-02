"""Feature engineering for the late-delivery model.

Design rule: use only information available when the order is approved.
Category frequency selection is learned from the pre-test period only.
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
    """Return the most common categories in the supplied (training-period) frame."""
    return df["main_category"].value_counts().head(n).index.tolist()


def to_categorical(df: pd.DataFrame, levels: dict) -> pd.DataFrame:
    """Cast categorical columns using fixed levels (unknown values -> NaN)."""
    out = df.copy()
    for col in CATEGORICAL:
        out[col] = pd.Categorical(out[col], categories=levels[col])
    return out


def build_dataset(df: pd.DataFrame):
    """Return features, target, metadata and category levels without test-period category leakage."""
    df = add_features(df)
    if df["purchase_ts"].isna().any():
        raise ValueError("purchase_ts contains missing values; chronological modeling requires timestamps.")
    # Apply the same row eligibility rule before deriving the chronological cutoff.
    df = df[df["n_items"].notna()].reset_index(drop=True)
    if df.empty:
        raise ValueError("No eligible orders remain after removing rows without item lines.")

    # Match the chronological holdout boundary used by time_split (latest 20%).
    test_cut = df["purchase_ts"].quantile(0.80)
    historical = df.loc[df["purchase_ts"] <= test_cut]
    keep = top_categories(historical)
    df["main_category"] = df["main_category"].where(df["main_category"].isin(keep), "other")

    # Fixed levels are based on the pre-test period; unseen test categories become missing.
    levels = {c: sorted(df.loc[df["purchase_ts"] <= test_cut, c].dropna().unique().tolist())
              for c in CATEGORICAL}
    if "other" not in levels["main_category"]:
        levels["main_category"].append("other")
    df = to_categorical(df, levels)

    X = df[FEATURES]
    y = df[TARGET].astype(int)
    meta = df[["order_id", "purchase_ts", "review_score", "items_value", "customer_state"]]
    return X, y, meta, levels, keep
