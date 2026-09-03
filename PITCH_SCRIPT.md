# Video Pitch Script (~2 minutes)

Target audience: Razorpay AI Buildathon judges, Track 2 (AI Risk Manager).

---

**[0:00–0:15] Hook + problem**

"Return abuse isn't shoplifting — it's a customer who buys, uses, and returns
claiming 'wrong item,' over and over. It's quiet, it's hard to prove, and it
eats merchant margin in a way chargeback tools don't catch. We built a risk
engine that scores every return request in real time, explains its reasoning
in plain English, and never makes a unilateral call."

**[0:15–0:35] The approach, in one breath**

"Every return request runs through an XGBoost model trained on behavioral
signals — return velocity, account age, device sharing, pincode-level fraud
rate. The score goes through SHAP to find the top three risk drivers, and an
LLM turns those into a plain-English reason a merchant ops team can actually
read — but the LLM never decides the action. That's computed deterministically
in code, so a customer can't talk their way past the system through a text
field."

**[0:35–1:15] Live demo**

*(Screen: Streamlit dashboard)*

"Here's the live queue — return requests coming in, each tagged low, medium,
high, or critical risk. Let's open a critical one." *(click a REJECT_RETURN
row)* "COD usage ratio, return ratio, device sharing — three real signals,
explained, not just a number. And notice: even at critical risk, the action
is 'hold for human review,' not 'auto-reject.' Now let's drag the threshold
slider" *(move it)* "and watch precision and recall trade off live — this is
the exact held-out test set from training, not a cherry-picked demo set."

**[1:15–1:40] The honest numbers**

"On 400 held-out return requests the model never saw during training or
threshold tuning: 71.7% recall, catching most real abuse, at a net margin
saved of about ₹2,900 — versus negative ₹10,800 for a naive 'block anyone
with 3+ returns' rule. We're not hiding the trade-off: precision is 47%, so
we do create some friction. That's exactly why the action for medium-risk
cases is 'request inspection proof,' not 'reject' — the cost of being wrong
is a delay, not a lost customer."

**[1:40–2:00] Close**

"Every decision here is explainable, bounded to this one return request, and
logged with its drivers and reasoning source. It's defense-only, gated by
design, and it works end to end — including when the LLM call fails, where it
falls back to a deterministic explanation rather than breaking the pipeline.
That's the whole system: score, explain, gate, never overreach."

---

## Demo checklist before recording

- [ ] `uvicorn main:app --reload --port 8000` running
- [ ] `streamlit run app.py` running, sidebar API URL correct
- [ ] Sample the queue once beforehand so at least one REJECT_RETURN and one
      APPROVE_RETURN are visible without needing to re-roll on camera
- [ ] Have `eval_report.md` open in a second tab as backup if asked for numbers
- [ ] If demoing with a real `ANTHROPIC_API_KEY`, score one request live to
      show `explanation_source: "llm"` instead of `"fallback_template"`
