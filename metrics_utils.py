"""
metrics_utils.py
-----------------
Shared financial + standard metrics logic. Imported by train_eval.py,
main.py (API), and app.py (dashboard) so all three surfaces compute
numbers the exact same way -- no drift between what's reported in the
eval report and what the dashboard shows live.
"""

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

CUSTOMER_LTV_LOSS = 800     # INR, estimated future-purchase loss from friction on a false positive
MANUAL_REVIEW_COST = 40     # INR, cost of a human reviewing one flagged case


def financial_metrics(y_true, y_pred, order_values, avg_return_item_value):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    fraud_loss_saved = tp * avg_return_item_value
    fp_friction_cost = fp * (CUSTOMER_LTV_LOSS + MANUAL_REVIEW_COST)
    fn_loss = fn * avg_return_item_value
    net_margin_saved = fraud_loss_saved - fp_friction_cost - fn_loss

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "fraud_loss_saved": round(fraud_loss_saved, 0),
        "fp_friction_cost": round(fp_friction_cost, 0),
        "fn_loss": round(fn_loss, 0),
        "net_margin_saved": round(net_margin_saved, 0),
    }


def standard_metrics(y_true, y_pred, y_prob=None):
    out = {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 3),
    }
    if y_prob is not None:
        out["roc_auc"] = round(roc_auc_score(y_true, y_prob), 3)
    return out
