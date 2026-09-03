# Return-Abuse & First-Party Fraud Risk Scorer

**Razorpay AI Buildathon — Track 2: AI Risk Manager — Option B**

Stops e-commerce merchants from losing margin to return-policy abuse (wardrobing,
empty-box claims, serial returning, first-party fraud) with an explainable,
gated risk engine — never a silent auto-reject.

---

## Problem

Return abuse is first-party fraud: the customer is the fraudster, not a stolen
card. It quietly eats merchant margin through patterns like serial returners,
"item never arrived" claims, and product-swap returns. This project scores
every return request in real time, explains *why* it was flagged in plain
English, and routes it to a bounded, human-checkable action — never a
unilateral block.

## Architecture

```
┌──────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│  Data Ingestion   │────▶│ Velocity Feature      │────▶│  XGBoost Risk       │
│  (order + return  │     │ Pipeline              │     │  Scorer             │
│  event payload)   │     │ (rolling customer/     │     │  (0-100 risk score) │
└──────────────────┘     │  device/pincode stats) │     └─────────┬───────────┘
                          └──────────────────────┘               │
                                                                   ▼
┌────────────────────┐     ┌──────────────────────┐     ┌────────────────────┐
│ Merchant Action API │◀────│  LLM Reasoner         │◀────│ SHAP / Feature      │
│ (approve / inspect  │     │  (phrases the reason, │     │ Importance Extract  │
│  / disable COD /    │     │  never changes the    │     │ (top-3 risk         │
│  reject-for-review) │     │  decision)            │     │  drivers)           │
└────────────────────┘     └──────────────────────┘     └────────────────────┘
```

**Key design decision:** the `decision` (APPROVE / INSPECT / DISABLE_COD /
REJECT) is computed **deterministically in Python** from the model's score
and a fixed threshold policy — never by the LLM. The LLM only phrases the
explanation. This closes off prompt injection through customer-controlled
text fields (e.g. `return_reason`), and keeps every money-adjacent action
strictly bounded and auditable. See `explainability_agent.py` for the full
reasoning.

Every action above APPROVE is flagged `requires_human_confirmation: true` —
this system never auto-rejects a return on its own.

## Repo structure

```
generate_data.py          Phase 1 — synthetic return-request dataset generator
return_abuse_data.csv     Generated dataset (2,000 rows), committed for reproducibility
metrics_utils.py          Shared financial + standard metrics (used by training, API, dashboard)
train_eval.py             Phase 2 — XGBoost training, validation-tuned threshold, honest test-set evaluation
model.pkl                 Trained model
feature_columns.json      Feature schema the model expects
model_config.json         Tuned threshold + avg return item value
eval_report.md            Human-readable evaluation report
metrics_summary.json      Machine-readable version of the same report
test_predictions.csv      Held-out test set predictions (for live threshold exploration)
explainability_agent.py   Phase 3 — SHAP drivers + LLM reasoner + guardrails + graceful fallback
main.py                   Phase 4 — FastAPI backend (/score-return, /analytics)
app.py                    Phase 4 — Streamlit merchant dashboard
requirements.txt
.env.example
```

## Setup

```bash
git clone <your-repo-url>
cd return-abuse-risk-engine
python3 -m venv venv && source venv/bin/activate     # optional but recommended
pip install -r requirements.txt
cp .env.example .env      # optional: add ANTHROPIC_API_KEY to enable LLM-phrased explanations
```

If `ANTHROPIC_API_KEY` is not set, the system still works end-to-end — the
explainability agent falls back to a deterministic template-based reason
instead of calling the LLM. This fallback is a demonstrated requirement of
the project, not an afterthought (see "Known limitations" below).

## Run — full pipeline from scratch

All artifacts in this repo are already generated and committed, so you can
skip straight to **Run — the app** below. To regenerate everything from
scratch (same fixed seed, so results should match):

```bash
python3 generate_data.py        # -> return_abuse_data.csv
python3 train_eval.py           # -> model.pkl, eval_report.md, metrics_summary.json, test_predictions.csv
python3 explainability_agent.py # -> demo: scores 8 sample cases and prints structured JSON
```

## Run — the app

Two processes, two terminals:

```bash
# Terminal 1
uvicorn main:app --reload --port 8000

# Terminal 2
streamlit run app.py
```

Open the Streamlit URL it prints (typically `http://localhost:8501`). Make
sure the "API base URL" in the sidebar matches where uvicorn is running
(default `http://localhost:8000`).

### API reference

- `POST /score-return` — score one return request, get back risk score,
  decision, SHAP drivers, and explanation. See `main.py` for the request
  schema and a filled-in example.
- `GET /analytics` — the officially reported held-out test metrics.
- `GET /analytics?threshold=0.3` — the same held-out test set re-evaluated
  at a different threshold, for sensitivity exploration (does not re-fit or
  re-tune the model).
- `GET /health` — liveness check.

## Results (held-out test set, 400 rows, never touched during threshold tuning)

Operating threshold (0.12) was chosen by maximizing Net Margin Saved on a
**separate validation split**, then applied unchanged to this test set.

| Metric | Rule-Based Baseline | ML Risk Engine (XGBoost) |
|---|---|---|
| Precision | 0.543 | 0.471 |
| Recall | 0.543 | 0.717 |
| F1 | 0.543 | 0.569 |
| ROC-AUC | n/a | 0.832 |
| Net Margin Saved | -₹10,844 | **+₹2,900** |

The ML engine trades some precision for substantially better recall,
catching more real abuse cases — and this is the version of the trade-off
that actually make the merchant money, not just the version with the
prettiest F1 score. Full breakdown, including false-positive and
false-negative counts and the financial assumptions behind these numbers,
is in `eval_report.md`.

## Guardrails (strictly defense-only)

- Decision set is limited to return-specific friction: approve, request
  inspection proof, disable COD, or hold for human review. Nothing in this
  system can ban, blacklist, or take any action beyond the single return
  request in front of it.
- The LLM never chooses the decision — only phrases it — closing the
  prompt-injection surface through customer-controlled text fields.
- The two strongest actions (`DISABLE_COD`, `REJECT_RETURN`) always carry
  `requires_human_confirmation: true`.
- Full audit trail: every scored request returns its top-3 SHAP drivers,
  the exact decision, and which explanation path was used (`llm` or
  `fallback_template`).

## Known limitations (stated honestly, not hidden)

- Trained on **synthetic** data with injected abuse patterns, since Razorpay
  test-mode data has no fraud/abuse labels. See `generate_data.py` for
  exactly how patterns were injected and how realistic the injected base
  rate is (11.5% overall abuse rate, tuned down from an initial unrealistic
  30%).
- At the current threshold, ~37/400 legitimate customers in the test set
  would be wrongly flagged (false positives) — this is the real cost of the
  friction being introduced, and it's exactly why medium-risk cases are
  routed to inspection rather than rejection.
- The LLM reasoning step was tested exclusively through its fallback path in
  this environment (no `ANTHROPIC_API_KEY` was available during
  development) — the live-LLM path is implemented and should be verified
  with a real key before the demo.
- The rule-based baseline is a floor to beat, not a serious alternative — it
  has no probability calibration and can't be threshold-tuned.

## Financial assumptions

Stated explicitly in `metrics_utils.py` since they drive the headline
number: ₹800 estimated customer-lifetime-value loss per false positive
(friction cost), ₹40 manual review cost per flagged case, and the average
return item value is computed from the true abuse cases in the training
data (₹1,699). Swap these for a real merchant's actual historical figures
before using this in production.
