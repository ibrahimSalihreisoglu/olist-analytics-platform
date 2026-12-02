"""Streamlit app: late-delivery risk scorer + business KPI overview."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "assets"
MODEL_PATH = ROOT / "models" / "delay_model.joblib"

st.set_page_config(page_title="Olist Delivery Analytics", page_icon="📦", layout="wide")


@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.run_pipeline")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv(name):
    path = ASSETS / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dashboard asset not found: {path}. Run: python -m src.run_pipeline")
    return pd.read_csv(path)


st.title("📦 Olist Delivery Analytics")
st.caption("Late-delivery risk model and KPI overview built on the Olist Brazilian e-commerce dataset.")

tab_pred, tab_kpi, tab_about = st.tabs(["Delay risk scorer", "Business KPIs", "About"])

with tab_pred:
    bundle = load_bundle()
    levels = bundle["categorical_levels"]
    features = bundle["features"]
    model_name = bundle.get("model_name", "Legacy model")
    st.write("Describe an order at the moment it is approved. The model estimates the probability "
             "that it will arrive **after** the promised delivery date.")
    st.caption(f"Active model: {model_name}")

    c1, c2, c3 = st.columns(3)
    with c1:
        customer_state = st.selectbox("Customer state", levels["customer_state"])
        seller_state = st.selectbox("Seller state", levels["seller_state"])
        if "main_category" in features:
            category = st.selectbox("Product category", levels["main_category"])
        else:
            category = levels["main_category"][0]
        if "main_payment_type" in features:
            payment = st.selectbox("Payment type", levels["main_payment_type"])
        else:
            payment = levels["main_payment_type"][0]
    with c2:
        estimated_days = st.slider("Promised delivery time (days)", 3, 60, 20)
        distance_km = st.slider("Seller-customer distance (km)", 0, 4000, 600, step=50)
        items_value = st.number_input("Items value (BRL)", 5.0, 5000.0, 120.0)
        freight_value = st.number_input("Freight (BRL)", 0.0, 500.0, 20.0)
    with c3:
        n_items = st.number_input("Number of items", 1, 20, 1)
        weight = st.number_input("Total weight (g)", 50, 40000, 1200)
        installments = st.slider("Installments", 1, 24, 3)
        month = st.slider("Purchase month", 1, 12, 11)
        dow = st.selectbox("Purchase weekday", list(range(7)),
                           format_func=lambda i: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i])

    row = pd.DataFrame([{
        "estimated_days": estimated_days, "distance_km": distance_km, "n_items": n_items, "n_sellers": 1,
        "items_value": items_value, "freight_value": freight_value,
        "freight_ratio": freight_value / items_value, "total_weight_g": weight,
        "total_volume_cm3": np.nan, "max_installments": installments, "approval_lag_hours": 10.0,
        "purchase_month_num": month, "purchase_dow": dow, "purchase_hour": 14,
        "same_state": float(customer_state == seller_state),
        "customer_state": customer_state, "seller_state": seller_state,
        "main_category": category, "main_payment_type": payment,
    }])
    for col, lv in levels.items():
        row[col] = pd.Categorical(row[col], categories=lv)

    missing_features = sorted(set(features) - set(row.columns))
    if missing_features:
        st.error(f"Model input schema mismatch. Missing features: {', '.join(missing_features)}")
        st.stop()

    probability = float(bundle["model"].predict_proba(row[features])[0, 1])
    threshold = float(bundle["threshold"])
    base_rate = float(bundle["base_rate"])

    m1, m2, m3 = st.columns(3)
    m1.metric("Late-delivery probability", f"{probability:.1%}")
    m2.metric("Average late rate (training data)", f"{base_rate:.1%}")
    m3.metric("Risk level", "HIGH" if probability >= threshold else "Normal")
    if probability >= threshold:
        st.warning("This order is above the risk threshold learned from the validation period. "
                   "It may be considered for proactive communication.")
    st.caption("Volume, approval lag, purchase hour and product volume use fixed demo defaults.")
    if "main_category" not in features or "main_payment_type" not in features:
        st.info("The selected baseline uses numeric features only; categorical product/payment selections are not used.")

with tab_kpi:
    monthly = load_csv("monthly_kpis")
    monthly["purchase_month"] = pd.to_datetime(monthly["purchase_month"])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Delivered orders", f"{int(monthly.orders.sum()):,}")
    k2.metric("Revenue (BRL)", f"{monthly.revenue.sum():,.0f}")
    k3.metric("Avg review", f"{np.average(monthly.avg_review, weights=monthly.orders):.2f}")
    k4.metric("Late rate", f"{np.average(monthly.late_rate, weights=monthly.orders):.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly revenue")
        st.line_chart(monthly.set_index("purchase_month")["revenue"])
    with right:
        st.subheader("Monthly late-delivery rate")
        st.line_chart(monthly.set_index("purchase_month")["late_rate"])

    st.subheader("How delay hurts reviews")
    st.bar_chart(load_csv("delay_bucket_review").set_index("bucket")["avg_review"])
    st.subheader("Late rate by customer state")
    st.dataframe(load_csv("state_delivery"), hide_index=True)

with tab_about:
    st.markdown("""
**What this is.** An end-to-end analytics project: SQL data modeling (DuckDB), business analysis,
a Power BI dashboard, late-delivery prediction and an A/B-test design.

**Model.** A numeric logistic-regression baseline is compared with LightGBM. The selected model is
chosen using validation PR-AUC; the chronological test period is held out for final evaluation.
Only information available at order approval is used - no delivery dates or review scores.

**Limits.** Public dataset (2016-2018, one Brazilian marketplace). Orders still in transit when the
data was collected are absent, which can make the most recent months look better than they were.
""")
