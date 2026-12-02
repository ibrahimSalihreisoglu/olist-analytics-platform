"""Train the late-delivery classifier.

Evaluation is TIME-BASED: train on the earliest 80% of orders, test on the latest 20%.
(Random splits would let the model peek at the future and overstate performance.)

Run:  python -m src.train_delay_model
"""
import json
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.db import get_connection
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

from src.features import FEATURES, NUMERIC, build_dataset, load_modeling_frame


def time_split(meta: pd.DataFrame, test_frac=0.2, val_frac=0.15):
    """Chronological train / validation / test masks."""
    ts = meta["purchase_ts"]
    test_cut = ts.quantile(1 - test_frac)
    train_all = ts <= test_cut
    val_cut = ts[train_all].quantile(1 - val_frac)
    return (train_all & (ts <= val_cut)), (train_all & (ts > val_cut)), ~train_all


def decile_table(y, score, fractions=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    """If we flag the top-k% riskiest orders, how many late orders do we catch?"""
    base = y.mean()
    order = np.argsort(-score)
    y_sorted = np.asarray(y)[order]
    rows = []
    for f in fractions:
        k = int(len(y) * f)
        tp = y_sorted[:k].sum()
        rows.append({"flagged_share": f, "orders_flagged": k, "precision": tp / k,
                     "recall": tp / y_sorted.sum(), "lift": (tp / k) / base})
    return pd.DataFrame(rows)


def main():
    con = get_connection()
    raw = load_modeling_frame(con)
    X, y, meta, levels, keep = build_dataset(raw)
    tr, va, te = time_split(meta)
    print(f"train {tr.sum():,} | val {va.sum():,} | test {te.sum():,} | late rate (test): {y[te].mean():.3%}")

    # --- baseline: logistic regression on numeric features
    base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000))
    base.fit(X.loc[tr, NUMERIC], y[tr])
    base_score = base.predict_proba(X.loc[te, NUMERIC])[:, 1]

    # --- LightGBM
    model = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=RANDOM_STATE, verbose=-1)
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="auc",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    score = model.predict_proba(X[te])[:, 1]
    val_score = model.predict_proba(X[va])[:, 1]

    metrics = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "late_rate_test": float(y[te].mean()),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "baseline_roc_auc": float(roc_auc_score(y[te], base_score)),
        "baseline_pr_auc": float(average_precision_score(y[te], base_score)),
        "roc_auc": float(roc_auc_score(y[te], score)),
        "pr_auc": float(average_precision_score(y[te], score)),
        "brier": float(brier_score_loss(y[te], score)),
    }
    top_decile_threshold = float(np.quantile(val_score, 0.90))  # flag the riskiest 10% (set on validation)
    metrics["threshold_top10pct"] = top_decile_threshold
    table = decile_table(y[te], score)

    MODELS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "categorical_levels": levels,
                 "top_categories": keep, "threshold": top_decile_threshold,
                 "base_rate": float(y[tr].mean()), "metrics": metrics},
                MODELS_DIR / "delay_model.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    table.to_csv(MODELS_DIR / "flagging_table.csv", index=False)

    preds = meta[te].copy()
    preds["is_late"] = y[te].values
    preds["risk_score"] = score
    preds.to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print(table.round(3).to_string(index=False))
    con.close()
    return metrics, table


if __name__ == "__main__":
    main()
