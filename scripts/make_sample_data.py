"""Generate a SYNTHETIC dataset with the same schema as the Olist CSVs.

Purpose: smoke-test the whole pipeline (SQL views, model, app) without downloading
Kaggle data. The numbers it produces mean nothing - never report results from it.

Usage:  python scripts/make_sample_data.py --out data/raw_sample --orders 8000
        OLIST_RAW_DIR=data/raw_sample OLIST_DB_PATH=data/sample.duckdb python -m src.load_data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STATES = {"SP": (-23.5, -46.6), "RJ": (-22.9, -43.2), "MG": (-19.9, -43.9), "RS": (-30.0, -51.2),
          "PR": (-25.4, -49.3), "BA": (-12.9, -38.5), "PE": (-8.0, -34.9), "CE": (-3.7, -38.5),
          "GO": (-16.7, -49.3), "AM": (-3.1, -60.0)}
CATS = [("cama_mesa_banho", "bed_bath_table"), ("beleza_saude", "health_beauty"),
        ("esporte_lazer", "sports_leisure"), ("informatica_acessorios", "computers_accessories"),
        ("moveis_decoracao", "furniture_decor"), ("utilidades_domesticas", "housewares")]


def main(out, n_orders, seed=7):
    rng = np.random.default_rng(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = list(STATES)

    # geolocation: several noisy rows per zip prefix
    rows = []
    zips = {}
    for i, s in enumerate(st):
        for z in range(5):
            zp = 10000 + i * 1000 + z * 10
            zips.setdefault(s, []).append(zp)
            for _ in range(20):
                rows.append((zp, STATES[s][0] + rng.normal(0, .3), STATES[s][1] + rng.normal(0, .3), "city", s))
    geo = pd.DataFrame(rows, columns=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
                                      "geolocation_city", "geolocation_state"])
    geo.to_csv(out / "olist_geolocation_dataset.csv", index=False)

    # sellers
    n_sell = 120
    sellers = pd.DataFrame({"seller_id": [f"s{i:04d}" for i in range(n_sell)]})
    sellers["seller_state"] = rng.choice(st, n_sell, p=[.5, .1, .1, .05, .08, .04, .03, .03, .04, .03])
    sellers["seller_zip_code_prefix"] = [rng.choice(zips[s]) for s in sellers.seller_state]
    sellers["seller_city"] = "city"
    sellers[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]].to_csv(
        out / "olist_sellers_dataset.csv", index=False)

    # products
    n_prod = 800
    products = pd.DataFrame({"product_id": [f"p{i:05d}" for i in range(n_prod)],
                             "product_category_name": rng.choice([c[0] for c in CATS], n_prod),
                             "product_name_lenght": 40, "product_description_lenght": 300,
                             "product_photos_qty": rng.integers(1, 6, n_prod),
                             "product_weight_g": rng.gamma(2, 600, n_prod).round(),
                             "product_length_cm": rng.integers(10, 60, n_prod),
                             "product_height_cm": rng.integers(5, 40, n_prod),
                             "product_width_cm": rng.integers(10, 50, n_prod)})
    products.to_csv(out / "olist_products_dataset.csv", index=False)
    pd.DataFrame(CATS, columns=["product_category_name", "product_category_name_english"]).to_csv(
        out / "product_category_name_translation.csv", index=False)

    # customers (some people order more than once)
    n_people = int(n_orders * 0.93)
    people = [f"u{i:06d}" for i in range(n_people)]
    p_state = rng.choice(st, n_people, p=[.42, .13, .12, .06, .06, .05, .04, .04, .04, .04])
    cust_of_order = rng.integers(0, n_people, n_orders)
    customers = pd.DataFrame({"customer_id": [f"c{i:06d}" for i in range(n_orders)],
                              "customer_unique_id": [people[i] for i in cust_of_order],
                              "customer_city": "city",
                              "customer_state": [p_state[i] for i in cust_of_order]})
    customers["customer_zip_code_prefix"] = [rng.choice(zips[s]) for s in customers.customer_state]
    customers[["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city",
               "customer_state"]].to_csv(out / "olist_customers_dataset.csv", index=False)

    # orders + items
    start = pd.Timestamp("2017-01-01")
    purchase = start + pd.to_timedelta(rng.integers(0, 600 * 24 * 3600, n_orders), unit="s")
    n_items = rng.choice([1, 1, 1, 2, 3], n_orders)
    item_rows, ord_rows, pay_rows, rev_rows = [], [], [], []
    sell_state = dict(zip(sellers.seller_id, sellers.seller_state))
    for i in range(n_orders):
        oid = f"o{i:07d}"
        cst = customers.customer_state[i]
        sid = rng.choice(sellers.seller_id)
        d = np.hypot(STATES[cst][0] - STATES[sell_state[sid]][0], STATES[cst][1] - STATES[sell_state[sid]][1])
        total = 0
        for k in range(n_items[i]):
            price = float(rng.gamma(2, 50) + 10)
            total += price
            item_rows.append((oid, k + 1, rng.choice(products.product_id), sid, purchase[i], price,
                              float(8 + d * 1.2 + rng.gamma(2, 3))))
        est_days = 8 + d * 1.1 + rng.integers(3, 9)
        p_late = np.clip(0.04 + 0.01 * d + (0.05 if purchase[i].month in (11, 12) else 0), 0.02, .5)
        late = rng.random() < p_late
        act = est_days + rng.uniform(1, 6) if late else est_days - rng.uniform(1, 12)
        status = rng.choice(["delivered", "canceled", "shipped", "unavailable"], p=[.965, .01, .015, .01])
        appr = purchase[i] + pd.Timedelta(hours=float(rng.gamma(2, 6)))
        carr = appr + pd.Timedelta(days=float(rng.uniform(1, 4)))
        deliv = purchase[i] + pd.Timedelta(days=max(float(act), 2))
        ord_rows.append((oid, customers.customer_id[i], status, purchase[i], appr, carr,
                         deliv if status == "delivered" else pd.NaT,
                         (purchase[i] + pd.Timedelta(days=float(est_days))).normalize()))
        pay_rows.append((oid, 1, rng.choice(["credit_card", "boleto", "voucher"], p=[.75, .2, .05]),
                         int(rng.choice([1, 1, 2, 3, 6, 10])), total))
        score = int(np.clip(round(rng.normal(4.4 - (2.2 if late else 0), 0.9)), 1, 5))
        rev_rows.append((f"r{i:07d}", oid, score, "", "", deliv.date(), deliv + pd.Timedelta(days=2)))

    pd.DataFrame(ord_rows, columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                                    "order_approved_at", "order_delivered_carrier_date",
                                    "order_delivered_customer_date", "order_estimated_delivery_date"]
                 ).to_csv(out / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(item_rows, columns=["order_id", "order_item_id", "product_id", "seller_id",
                                     "shipping_limit_date", "price", "freight_value"]
                 ).to_csv(out / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(pay_rows, columns=["order_id", "payment_sequential", "payment_type", "payment_installments",
                                    "payment_value"]).to_csv(out / "olist_order_payments_dataset.csv", index=False)
    pd.DataFrame(rev_rows, columns=["review_id", "order_id", "review_score", "review_comment_title",
                                    "review_comment_message", "review_creation_date",
                                    "review_answer_timestamp"]).to_csv(out / "olist_order_reviews_dataset.csv",
                                                                       index=False)
    print(f"Synthetic sample written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw_sample")
    ap.add_argument("--orders", type=int, default=8000)
    a = ap.parse_args()
    main(a.out, a.orders)
