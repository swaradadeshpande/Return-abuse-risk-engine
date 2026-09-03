"""
app.py
------
Phase 4: Streamlit merchant dashboard. Talks to the FastAPI backend
(main.py) over HTTP -- run both:

    uvicorn main:app --reload --port 8000
    streamlit run app.py

Panels:
  1. ROI metrics (official reported numbers + live threshold-sensitivity slider)
  2. Live return request queue with risk tags, scored via the API
  3. SHAP driver breakdown for a selected item
"""

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Return-Abuse Risk Engine", layout="wide")

API_BASE = st.sidebar.text_input("API base URL", value="http://localhost:8000")
st.sidebar.caption("Start the backend first: `uvicorn main:app --reload --port 8000`")


@st.cache_data
def load_data():
    return pd.read_csv("return_abuse_data.csv")


def get_official_analytics():
    r = requests.get(f"{API_BASE}/analytics", timeout=5)
    r.raise_for_status()
    return r.json()


def get_analytics_at_threshold(threshold):
    r = requests.get(f"{API_BASE}/analytics", params={"threshold": threshold}, timeout=5)
    r.raise_for_status()
    return r.json()


PAYLOAD_FIELDS = [
    "account_age_days", "city_tier", "city", "pincode", "payment_mode",
    "product_category", "order_value", "days_to_return", "return_reason",
    "return_ratio_30d", "cod_to_prepaid_ratio", "device_id_user_count",
    "category_risk_score", "zip_code_fraud_rate",
]
FIELD_TYPES = {
    "account_age_days": int, "days_to_return": int, "device_id_user_count": int,
    "order_value": float, "return_ratio_30d": float, "cod_to_prepaid_ratio": float,
    "category_risk_score": float, "zip_code_fraud_rate": float,
}


def build_payload(row):
    payload = {}
    for f in PAYLOAD_FIELDS:
        v = row[f]
        cast = FIELD_TYPES.get(f, str)
        payload[f] = cast(v)
    return payload


def score_row(row):
    payload = build_payload(row)
    r = requests.post(f"{API_BASE}/score-return", json=payload, timeout=15)
    r.raise_for_status()
    return r.json()


RISK_TAG = {
    "APPROVE_RETURN": "🟢 Low",
    "REQUIRE_INSPECTION_PROOF": "🟡 Medium",
    "DISABLE_COD": "🟠 High",
    "REJECT_RETURN": "🔴 Critical",
}

st.title("Return-Abuse Risk Engine — Merchant Dashboard")
st.caption("Razorpay AI Buildathon · Track 2: AI Risk Manager · Option B")

# ---------------------------------------------------------------------------
# Backend reachability check -- fail loud and clear, not with a stack trace.
# ---------------------------------------------------------------------------
try:
    official = get_official_analytics()
except requests.exceptions.RequestException:
    st.error(
        "Can't reach the backend API. Start it first in another terminal:\n\n"
        "`uvicorn main:app --reload --port 8000`"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Panel 1 -- ROI metrics
# ---------------------------------------------------------------------------
st.header("Portfolio metrics")

col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Officially reported (held-out test set)")
    st.caption(f"Threshold {official['flag_threshold']}, tuned on a separate validation split "
               f"and never touched during test evaluation.")
    m = official["ml"]
    st.metric("Precision", m["precision"])
    st.metric("Recall", m["recall"])
    st.metric("ROC-AUC", m["roc_auc"])
    st.metric("Net Margin Saved (₹)", f"{m['net_margin_saved']:,.0f}",
               delta=f"{m['net_margin_saved'] - official['rule_baseline']['net_margin_saved']:,.0f} vs rule baseline")

with col2:
    st.subheader("Threshold sensitivity (same held-out test set)")
    st.caption("Exploring other thresholds on the exact same 400 held-out rows used above -- "
               "this is not a new tuning pass, and it never touches the model.")
    threshold = st.slider("Risk threshold", 0.0, 1.0, float(official["flag_threshold"]), 0.01)
    live = get_analytics_at_threshold(threshold)
    lm = live["ml"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", lm["precision"])
    c2.metric("Recall", lm["recall"])
    c3.metric("FP count", lm["FP"])
    c4.metric("Net Margin Saved (₹)", f"{lm['net_margin_saved']:,.0f}")

    st.caption(f"Rule-based baseline (fixed, not threshold-tunable): "
               f"Precision {live['rule_baseline']['precision']}, "
               f"Recall {live['rule_baseline']['recall']}, "
               f"Net Margin Saved ₹{live['rule_baseline']['net_margin_saved']:,.0f}")

st.divider()

# ---------------------------------------------------------------------------
# Panel 2 -- Live return request queue (demo only, not the eval set)
# ---------------------------------------------------------------------------
st.header("Live return request queue")
st.caption("⚠️ Illustrative demo queue sampled from the full synthetic dataset -- "
           "this is NOT the held-out evaluation set used for the metrics above.")

queue_size = st.slider("Queue size", 5, 30, 12)
if st.button("Sample new queue") or "queue_df" not in st.session_state:
    df = load_data()
    sample = df.sample(queue_size).reset_index(drop=True)
    with st.spinner(f"Scoring {queue_size} return requests via the API..."):
        results = []
        for _, row in sample.iterrows():
            try:
                res = score_row(row)
            except requests.exceptions.RequestException as e:
                res = {"risk_score": None, "decision": "ERROR", "human_readable_reason": str(e),
                       "suggested_merchant_action": "n/a", "top_risk_drivers": [],
                       "requires_human_confirmation": False, "explanation_source": "error"}
            results.append({
                "return_id": row["return_id"],
                "city": row["city"],
                "category": row["product_category"],
                "order_value": row["order_value"],
                "payment_mode": row["payment_mode"],
                "actual_label": "Abuse" if row["is_return_abuse"] == 1 else "Legit",
                "risk_score": res["risk_score"],
                "risk_tag": RISK_TAG.get(res["decision"], res["decision"]),
                "reason": res["human_readable_reason"],
                "action": res["suggested_merchant_action"],
                "human_confirm": res["requires_human_confirmation"],
                "drivers": res["top_risk_drivers"],
            })
    st.session_state["queue_df"] = pd.DataFrame(results)

queue_df = st.session_state["queue_df"]
st.dataframe(
    queue_df[["return_id", "city", "category", "order_value", "payment_mode",
              "risk_score", "risk_tag", "actual_label", "human_confirm"]],
    use_container_width=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Panel 3 -- SHAP driver breakdown for a selected item
# ---------------------------------------------------------------------------
st.header("Why was this flagged?")
selected_id = st.selectbox("Select a return from the queue above", queue_df["return_id"])
selected = queue_df[queue_df["return_id"] == selected_id].iloc[0]

col_a, col_b = st.columns([1, 1])
with col_a:
    st.write(f"**Decision:** {selected['risk_tag']}")
    st.write(f"**Requires human confirmation:** {selected['human_confirm']}")
    st.write(f"**Reason:** {selected['reason']}")
    st.write(f"**Suggested action:** {selected['action']}")

with col_b:
    if selected["drivers"]:
        drivers_df = pd.DataFrame(selected["drivers"]).set_index("feature")
        st.bar_chart(drivers_df["shap_contribution"])
        st.caption("Positive = pushes risk score up. Negative = pushes it down.")
    else:
        st.write("No driver breakdown available for this item.")
