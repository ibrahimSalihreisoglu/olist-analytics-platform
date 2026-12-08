"""Create docs/results.md from the database + trained model, and inject it into README.md.

Numbers in the README are generated, never typed by hand.
Run: python -m src.report
"""
import json

import pandas as pd

from src.config import DOCS_DIR, MODELS_DIR, ROOT, SQL_DIR
from src.db import get_connection
from src.sql_utils import load_named_queries

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def build_results_markdown() -> str:
    con = get_connection()
    try:
        qs = load_named_queries(SQL_DIR / "02_business_queries.sql")
        n_clean, late_rate, first_ts, last_ts = con.execute(
            "SELECT COUNT(*), AVG(CASE WHEN is_late THEN 1.0 ELSE 0.0 END), MIN(purchase_ts), MAX(purchase_ts) "
            "FROM orders_clean").fetchall()[0]
        lvr = con.sql(qs["late_vs_review"]).df().set_index("delivery")
        rep = con.sql(qs["repeat_rate"]).df().iloc[0]
    finally:
        con.close()

    m = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    flag = pd.read_csv(MODELS_DIR / "flagging_table.csv")
    late, ontime = lvr.loc["late"], lvr.loc["on time / early"]
    model_name = m.get("selected_model", "Selected model")
    lines = [
        "**Business findings**", "",
        f"- Delivered orders analysed: **{n_clean:,}** ({first_ts:%b %Y} - {last_ts:%b %Y}); "
        f"**{late_rate:.1%}** arrived after the promised date.",
        f"- Late orders average **{late.avg_review:.2f}** stars vs **{ontime.avg_review:.2f}** for on-time orders; "
        f"bad reviews (1-2 stars) jump from **{ontime.bad_review_pct:.1f}%** to **{late.bad_review_pct:.1f}%**.",
        f"- Only **{rep.repeat_pct:.1f}%** of customers ordered more than once - retention is the structural weakness.",
        "",
        f"**Late-delivery model** (selected on validation PR-AUC; chronological train/validation/test split; "
        f"features known at order approval)",
        "",
        "| Metric | Logistic regression baseline | LightGBM | Selected model |",
        "|---|---:|---:|---:|",
        f"| ROC-AUC (test) | {m['baseline_roc_auc']:.3f} | {m['lightgbm_roc_auc']:.3f} | **{m['roc_auc']:.3f} ({model_name})** |",
        f"| PR-AUC (test; late rate = {m['late_rate_test']:.1%}) | {m['baseline_pr_auc']:.3f} | {m['lightgbm_pr_auc']:.3f} | **{m['pr_auc']:.3f} ({model_name})** |",
        "",
        "If operations flags the riskiest orders for proactive action:", "",
        "| Flagged share of orders | Precision | Share of late orders caught (recall) | Lift vs random |",
        "|---|---:|---:|---:|",
    ]
    for r in flag.itertuples():
        lines.append(f"| top {r.flagged_share:.0%} | {r.precision:.1%} | {r.recall:.1%} | {r.lift:.1f}x |")
    return "\n".join(lines) + "\n"


def main():
    md = build_results_markdown()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "results.md").write_text(md, encoding="utf-8")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        readme.write_text(f"{head}{START}\n{md}{END}{tail}", encoding="utf-8")
        print("README.md results section updated.")
    print(md)


if __name__ == "__main__":
    main()
