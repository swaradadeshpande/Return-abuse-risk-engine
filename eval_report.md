# Phase 2 Evaluation Report

Split: 60% train (1200) / 20% validation (400) / 20% held-out test (400), stratified, seed=42

Operating threshold 0.12 was chosen by maximizing Net Margin Saved on the VALIDATION set only (est. ₹13,171), then applied unchanged to the untouched test set below -- the test numbers are not cherry-picked.

Assumed Average Return Item Value: ₹1699 (mean order value of true abuse cases)

Assumed Customer LTV Loss per false positive: ₹800 | Manual review cost: ₹40


## Standard Metrics

| Metric | Rule-Based Baseline | ML Risk Engine (XGBoost) |
|---|---|---|
| Precision | 0.543 | 0.471 |
| Recall | 0.543 | 0.717 |
| F1 | 0.543 | 0.569 |
| ROC-AUC | n/a (rule has no probability score) | 0.832 |

## Financial Impact (on held-out set only)

| Metric | Rule-Based Baseline | ML Risk Engine (XGBoost) |
|---|---|---|
| TP | 25 | 33 |
| FP | 21 | 37 |
| FN | 21 | 13 |
| TN | 333 | 317 |
| Fraud Loss Saved (INR) | 42,475.0 | 56,068.0 |
| False Positive Friction Cost (INR) | 17,640 | 31,080 |
| False Negative Loss (INR) | 35,679.0 | 22,087.0 |
| Net Margin Saved (INR) | -10,844.0 | 2,900.0 |

## Honest exceptions / known limitations

- 13 abuse cases in the test set were missed by the ML model (false negatives) -- these are the ones that would still need a separate downstream signal (e.g. chargeback correlation) to catch.
- 37 legitimate customers would be wrongly flagged by the ML model at the 0.12 threshold -- this is the real cost of the friction we're introducing, and it's why the gating layer (Phase 3/4) routes medium-risk cases to inspection rather than outright rejection.
- The rule-based baseline has zero probability calibration, so it cannot be threshold-tuned the way the ML model can -- it is included only as a floor to beat, not a real alternative.