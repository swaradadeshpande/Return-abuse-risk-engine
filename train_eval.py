"""
train_eval.py
-------------
Trains an XGBoost return-abuse risk scorer on the synthetic dataset,
evaluates it on a strictly held-out 20% test set, and compares it against
a naive rule-based baseline using both standard ML metrics and
cost-sensitive financial metrics.

Outputs:
  - model.pkl                (trained XGBoost model, reused in Phase 3/4)
  - feature_columns.json     (column order the model expects, reused in Phase 3/4)
  - model_config.json        (tuned threshold + avg return item value, reused in Phase 3/4)
  - eval_report.md           (markdown comparison table + honest exception notes)
  - metrics_summary.json     (same numbers as eval_report.md, machine-readable for the API/dashboard)
  - test_predictions.csv     (held-out test set: order_value, y_true, y_prob -- lets the
                               dashboard explore other thresholds without ever re-touching
                               the model or re-fitting anything)
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from metrics_utils import (
    financial_metrics, standard_metrics, CUSTOMER_LTV_LOSS, MANUAL_REVIEW_COST
)

SEED = 42
DATA_PATH = "return_abuse_data.csv"


def load_and_prepare(path):
    df = pd.read_csv(path)

    target = df["is_return_abuse"]
    # avg order value of genuinely abusive returns -> used as "Average Return Item Value"
    avg_return_item_value = df.loc[df["is_return_abuse"] == 1, "order_value"].mean()

    drop_cols = ["return_id", "order_id", "customer_id", "customer_name", "device_id",
                 "order_date", "return_request_date", "is_return_abuse"]
    features = df.drop(columns=drop_cols)
    features = pd.get_dummies(features, columns=["city_tier", "city", "pincode",
                                                   "payment_mode", "product_category",
                                                   "return_reason"])

    return features, target, avg_return_item_value, df


def best_threshold_by_net_margin(y_val, y_prob_val, order_values_val, avg_return_item_value):
    """Sweep thresholds on the VALIDATION set only (never on test) and pick
    the one that maximizes Net Margin Saved -- the actual business objective,
    not just F1."""
    best_t, best_margin = 0.5, -np.inf
    for t in np.arange(0.05, 0.96, 0.01):
        y_pred = (y_prob_val >= t).astype(int)
        fin = financial_metrics(y_val, y_pred, order_values_val, avg_return_item_value)
        if fin["net_margin_saved"] > best_margin:
            best_margin = fin["net_margin_saved"]
            best_t = round(float(t), 2)
    return best_t, best_margin


def main():
    X, y, avg_return_item_value, raw_df = load_and_prepare(DATA_PATH)

    # 60 / 20 / 20 train / validation / test split, all stratified.
    X_train, X_temp, y_train, y_temp, raw_train, raw_temp = train_test_split(
        X, y, raw_df, test_size=0.4, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test, raw_val, raw_test = train_test_split(
        X_temp, y_temp, raw_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )

    # ---------------- ML model ----------------
    model = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", random_state=SEED
    )
    model.fit(X_train, y_train)

    # Tune the operating threshold on validation only (never touches test).
    y_prob_val = model.predict_proba(X_val)[:, 1]
    flag_threshold, val_best_margin = best_threshold_by_net_margin(
        y_val.values, y_prob_val, raw_val["order_value"].values, avg_return_item_value
    )

    # Final, honest evaluation on the untouched test set at that fixed threshold.
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred_ml = (y_prob >= flag_threshold).astype(int)

    ml_std = standard_metrics(y_test, y_pred_ml, y_prob)
    ml_fin = financial_metrics(y_test.values, y_pred_ml, raw_test["order_value"].values, avg_return_item_value)

    # ---------------- Rule-based baseline ----------------
    # Naive rule: flag anyone with return_ratio_30d > 0.5 (proxy for
    # "customer has returned more than half their recent orders", the
    # spirit of the brief's ">3 returns" blanket rule).
    y_pred_rule = (raw_test["return_ratio_30d"].values > 0.5).astype(int)

    rule_std = standard_metrics(y_test, y_pred_rule)
    rule_fin = financial_metrics(y_test.values, y_pred_rule, raw_test["order_value"].values, avg_return_item_value)

    # ---------------- Persist model + schema for Phase 3 ----------------
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("feature_columns.json", "w") as f:
        json.dump(list(X.columns), f)
    with open("model_config.json", "w") as f:
        json.dump({"flag_threshold": flag_threshold,
                    "avg_return_item_value": round(float(avg_return_item_value), 2)}, f)

    # Held-out test set predictions -- lets the API/dashboard explore other
    # thresholds live without re-touching the model or re-fitting anything.
    test_predictions = pd.DataFrame({
        "order_value": raw_test["order_value"].values,
        "y_true": y_test.values,
        "y_prob": y_prob,
    })
    test_predictions.to_csv("test_predictions.csv", index=False)

    # ---------------- Report ----------------
    lines = []
    lines.append("# Phase 2 Evaluation Report\n")
    lines.append(f"Split: 60% train ({len(y_train)}) / 20% validation ({len(y_val)}) / "
                 f"20% held-out test ({len(y_test)}), stratified, seed={SEED}\n")
    lines.append(f"Operating threshold {flag_threshold} was chosen by maximizing Net Margin Saved "
                 f"on the VALIDATION set only (est. ₹{val_best_margin:,.0f}), then applied unchanged "
                 f"to the untouched test set below -- the test numbers are not cherry-picked.\n")
    lines.append(f"Assumed Average Return Item Value: ₹{avg_return_item_value:.0f} "
                 f"(mean order value of true abuse cases)\n")
    lines.append(f"Assumed Customer LTV Loss per false positive: ₹{CUSTOMER_LTV_LOSS} | "
                 f"Manual review cost: ₹{MANUAL_REVIEW_COST}\n")

    lines.append("\n## Standard Metrics\n")
    lines.append("| Metric | Rule-Based Baseline | ML Risk Engine (XGBoost) |")
    lines.append("|---|---|---|")
    for k in ["precision", "recall", "f1"]:
        lines.append(f"| {k.capitalize()} | {rule_std[k]} | {ml_std[k]} |")
    lines.append(f"| ROC-AUC | n/a (rule has no probability score) | {ml_std['roc_auc']} |")

    lines.append("\n## Financial Impact (on held-out set only)\n")
    lines.append("| Metric | Rule-Based Baseline | ML Risk Engine (XGBoost) |")
    lines.append("|---|---|---|")
    for k, label in [("TP", "TP"), ("FP", "FP"), ("FN", "FN"), ("TN", "TN"),
                      ("fraud_loss_saved", "Fraud Loss Saved (INR)"),
                      ("fp_friction_cost", "False Positive Friction Cost (INR)"),
                      ("fn_loss", "False Negative Loss (INR)"),
                      ("net_margin_saved", "Net Margin Saved (INR)")]:
        lines.append(f"| {label} | {rule_fin[k]:,} | {ml_fin[k]:,} |")

    lines.append("\n## Honest exceptions / known limitations\n")
    lines.append(f"- {ml_fin['FN']} abuse cases in the test set were missed by the ML model "
                 f"(false negatives) -- these are the ones that would still need a separate "
                 f"downstream signal (e.g. chargeback correlation) to catch.")
    lines.append(f"- {ml_fin['FP']} legitimate customers would be wrongly flagged by the ML model "
                 f"at the {flag_threshold} threshold -- this is the real cost of the friction we're introducing, "
                 f"and it's why the gating layer (Phase 3/4) routes medium-risk cases to inspection "
                 f"rather than outright rejection.")
    lines.append("- The rule-based baseline has zero probability calibration, so it cannot be "
                 "threshold-tuned the way the ML model can -- it is included only as a floor to beat, "
                 "not a real alternative.")

    report = "\n".join(lines)
    with open("eval_report.md", "w", encoding="utf-8") as f:
        f.write(report)

    with open("metrics_summary.json", "w") as f:
        json.dump({
            "split": {"train": len(y_train), "val": len(y_val), "test": len(y_test), "seed": SEED},
            "flag_threshold": flag_threshold,
            "avg_return_item_value": round(float(avg_return_item_value), 2),
            "assumptions": {"customer_ltv_loss": CUSTOMER_LTV_LOSS, "manual_review_cost": MANUAL_REVIEW_COST},
            "ml": {**ml_std, **ml_fin},
            "rule_baseline": {**rule_std, **rule_fin},
        }, f, indent=2)

    print(report)


if __name__ == "__main__":
    main()
