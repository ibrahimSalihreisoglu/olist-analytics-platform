"""Train and select a late-delivery classifier using chronological validation.

The validation period selects between a numeric logistic-regression baseline
and LightGBM. The test period is held out for the final, one-time evaluation.
Run: python -m src.train_delay_model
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
from src.features import FEATURES, NUMERIC, build_dataset, load_modeling_frame

warnings.filterwarnings("ignore", category=UserWarning)


def time_split(meta: pd.DataFrame, test_frac=0.20, val_frac=0.15):
    """Chronological 65/15/20 split by default; val_frac is a share of all rows."""
    if test_frac <= 0 or val_frac <= 0 or test_frac + val_frac >= 1:
        raise ValueError("test_frac and val_frac must be positive and sum to less than 1.")
    ts = meta["purchase_ts"]
    test_cut = ts.quantile(1 - test_frac)
    val_cut = ts.quantile(1 - test_frac - val_frac)
    train = ts <= val_cut
    validation = (ts > val_cut) & (ts <= test_cut)
    test = ts > test_cut
    return train, validation, test


def decile_table(y, score, fractions=(0.05, 0.10, 0.20, 0.30)) -> pd.DataFrame:
    """Evaluate top-k risk targeting, guarding small samples and zero positives."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(y) == 0 or len(y) != len(score):
        raise ValueError("y and score must have the same non-zero length.")
    positives = int(y.sum())
    base = float(y.mean())
    order = np.argsort(-score)
    y_sorted = y[order]
    rows = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Each flagging fraction must be in (0, 1].")
        k = max(1, int(np.ceil(len(y) * fraction)))
        tp = int(y_sorted[:k].sum())
        precision = tp / k
        rows.append({
            "flagged_share": fraction,
            "orders_flagged": k,
            "precision": precision,
            "recall": tp / positives if positives else np.nan,
            "lift": precision / base if base else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    con = get_connection()
    try:
        raw = load_modeling_frame(con)
        X, y, meta, levels, keep = build_dataset(raw, train_frac=0.65)
        tr, va, te = time_split(meta, test_frac=0.20, val_frac=0.15)
        if not tr.any() or not va.any() or not te.any():
            raise ValueError("Chronological split produced an empty train, validation, or test set.")
        if y[tr].nunique() < 2 or y[va].nunique() < 2 or y[te].nunique() < 2:
            raise ValueError("Each chronological split must contain both target classes.")

        print(
            f"train {tr.sum():,} ({y[tr].mean():.2%} late) | "
            f"val {va.sum():,} ({y[va].mean():.2%} late) | "
            f"test {te.sum():,} ({y[te].mean():.2%} late)"
        )

        # Numeric-only baseline; imputation and scaling are fitted on train only.
        baseline = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        )
        baseline.fit(X.loc[tr, NUMERIC], y[tr])
        baseline_val_score = baseline.predict_proba(X.loc[va, NUMERIC])[:, 1]
        baseline_test_score = baseline.predict_proba(X.loc[te, NUMERIC])[:, 1]

        # Tree candidate. Early stopping and model selection use validation PR-AUC.
        lightgbm_model = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.03, num_leaves=31,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            random_state=RANDOM_STATE, verbose=-1,
        )
        lightgbm_model.fit(
            X.loc[tr], y[tr],
            eval_set=[(X.loc[va], y[va])],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        lightgbm_val_score = lightgbm_model.predict_proba(X.loc[va])[:, 1]
        lightgbm_test_score = lightgbm_model.predict_proba(X.loc[te])[:, 1]

        baseline_val_pr = average_precision_score(y[va], baseline_val_score)
        lightgbm_val_pr = average_precision_score(y[va], lightgbm_val_score)
        if lightgbm_val_pr > baseline_val_pr:
            selected_model, selected_name = lightgbm_model, "LightGBM"
            selected_features = FEATURES
            val_score, test_score = lightgbm_val_score, lightgbm_test_score
        else:
            selected_model, selected_name = baseline, "Logistic Regression"
            selected_features = NUMERIC
            val_score, test_score = baseline_val_score, baseline_test_score

        metrics = {
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
            "late_rate_train": float(y[tr].mean()),
            "late_rate_val": float(y[va].mean()),
            "late_rate_test": float(y[te].mean()),
            "selected_model": selected_name,
            "selection_metric": "validation_pr_auc",
            "baseline_validation_pr_auc": float(baseline_val_pr),
            "lightgbm_validation_pr_auc": float(lightgbm_val_pr),
            "baseline_roc_auc": float(roc_auc_score(y[te], baseline_test_score)),
            "baseline_pr_auc": float(average_precision_score(y[te], baseline_test_score)),
            "lightgbm_roc_auc": float(roc_auc_score(y[te], lightgbm_test_score)),
            "lightgbm_pr_auc": float(average_precision_score(y[te], lightgbm_test_score)),
            "roc_auc": float(roc_auc_score(y[te], test_score)),
            "pr_auc": float(average_precision_score(y[te], test_score)),
            "brier": float(brier_score_loss(y[te], test_score)),
        }
        if selected_name == "LightGBM":
            metrics["best_iteration"] = int(lightgbm_model.best_iteration_ or lightgbm_model.n_estimators)

        # Threshold is learned on validation scores; test metrics remain untouched.
        threshold_top10 = float(np.quantile(val_score, 0.90))
        metrics["threshold_top10pct"] = threshold_top10
        table = decile_table(y[te], test_score)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": selected_model,
            "model_name": selected_name,
            "features": selected_features,
            "categorical_levels": levels,
            "top_categories": keep,
            "threshold": threshold_top10,
            "base_rate": float(y[tr].mean()),
            "metrics": metrics,
        }, MODELS_DIR / "delay_model.joblib")
        (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        table.to_csv(MODELS_DIR / "flagging_table.csv", index=False)

        preds = meta.loc[te].copy()
        preds["is_late"] = y[te].values
        preds["risk_score"] = test_score
        preds.to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)

        print(json.dumps(metrics, indent=2))
        print(table.round(3).to_string(index=False))
        return metrics, table
    finally:
        con.close()


if __name__ == "__main__":
    main()
