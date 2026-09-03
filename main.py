"""
main.py
-------
Phase 4: FastAPI backend.

Endpoints:
  POST /score-return   Score a single return request, return the model's
                         score, SHAP drivers, gated decision, and explanation.
  GET  /analytics       Return the officially reported held-out test metrics,
                         optionally recomputed at a different threshold
                         (still on the SAME held-out test set saved in
                         Phase 2 -- this is threshold sensitivity, not a
                         new tuning pass, and the dashboard labels it as such).
  GET  /health          Basic liveness check.

Run with:  uvicorn main:app --reload --port 8000
"""

import json

import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from explainability_agent import load_artifacts, score_return
from metrics_utils import financial_metrics, standard_metrics

app = FastAPI(title="Return-Abuse Risk Engine API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local hackathon demo only -- lock this down for real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Load model artifacts once at startup, not per-request.
# ---------------------------------------------------------------------------
_model, _feature_columns, _config, _bands = load_artifacts()
_explainer = shap.TreeExplainer(_model)

with open("metrics_summary.json") as f:
    _official_metrics = json.load(f)

_test_predictions = pd.read_csv("test_predictions.csv")


class ReturnRequest(BaseModel):
    account_age_days: int
    city_tier: str
    city: str
    pincode: str
    payment_mode: str
    product_category: str
    order_value: float
    days_to_return: int
    return_reason: str
    return_ratio_30d: float
    cod_to_prepaid_ratio: float
    device_id_user_count: int
    category_risk_score: float
    zip_code_fraud_rate: float

    class Config:
        json_schema_extra = {
            "example": {
                "account_age_days": 12,
                "city_tier": "Tier-1",
                "city": "Mumbai",
                "pincode": "411001",
                "payment_mode": "COD",
                "product_category": "Electronics",
                "order_value": 18500.0,
                "days_to_return": 1,
                "return_reason": "Wrong Item Received",
                "return_ratio_30d": 0.71,
                "cod_to_prepaid_ratio": 0.88,
                "device_id_user_count": 4,
                "category_risk_score": 0.8,
                "zip_code_fraud_rate": 0.41,
            }
        }


@app.get("/health")
def health():
    return {"status": "ok", "flag_threshold": _config["flag_threshold"]}


@app.post("/score-return")
def score_return_endpoint(payload: ReturnRequest):
    try:
        record = payload.model_dump()
        result = score_return(record, _model, _feature_columns, _bands, _explainer)
        return result
    except Exception as e:
        # Any unexpected scoring failure defaults to the safest action rather
        # than a 500 with no guidance -- a merchant integration should never
        # be left not knowing what to do with a return request.
        raise HTTPException(
            status_code=500,
            detail={
                "error": str(e),
                "safe_default_decision": "REQUIRE_INSPECTION_PROOF",
                "note": "Scoring failed; defaulting to manual friction rather than silent approval or auto-reject.",
            },
        )


@app.get("/analytics")
def analytics(threshold: float = None):
    """
    With no `threshold` query param: returns the officially reported numbers
    from Phase 2 (computed once, at the validation-tuned threshold).

    With a `threshold` param: recomputes standard + financial metrics at that
    threshold using the SAME saved held-out test set -- lets the dashboard
    slider show sensitivity without re-fitting or re-tuning anything.
    """
    if threshold is None:
        return {
            "mode": "official_reported_operating_point",
            **_official_metrics,
        }

    if not (0.0 <= threshold <= 1.0):
        raise HTTPException(status_code=400, detail="threshold must be between 0 and 1")

    y_true = _test_predictions["y_true"].values
    y_prob = _test_predictions["y_prob"].values
    order_values = _test_predictions["order_value"].values
    y_pred = (y_prob >= threshold).astype(int)

    std = standard_metrics(y_true, y_pred, y_prob)
    fin = financial_metrics(y_true, y_pred, order_values, _official_metrics["avg_return_item_value"])

    return {
        "mode": "threshold_sensitivity_on_same_held_out_test_set",
        "threshold": threshold,
        "ml": {**std, **fin},
        "rule_baseline": _official_metrics["rule_baseline"],
    }
