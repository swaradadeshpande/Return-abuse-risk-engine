"""
generate_data.py
-----------------
Generates a synthetic dataset of e-commerce RETURN REQUESTS for the
Return-Abuse & First-Party Fraud Risk Scorer (Razorpay AI Buildathon, Track 2 / Option B).

Why synthetic: Razorpay test-mode data has no fraud/abuse labels. We simulate
customers, their order history, and injected abuse behavior patterns so we
have honest ground truth to train and evaluate against.

Output: return_abuse_data.csv  (~2000 rows, one row per return request)

Reproducible via a fixed random seed.
"""

import numpy as np
import pandas as pd
from faker import Faker
import random
import uuid

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
fake = Faker("en_IN")
Faker.seed(SEED)

N_CUSTOMERS = 700
N_RETURNS = 2000
ABUSE_CUSTOMER_RATE = 0.08  # ~8% of customers are behavioral abusers

# ---------------------------------------------------------------------------
# Reference data: Indian city tiers, pincode risk buckets, category risk
# ---------------------------------------------------------------------------

CITY_TIERS = {
    "Tier-1": ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Pune", "Kolkata"],
    "Tier-2": ["Jaipur", "Lucknow", "Indore", "Nagpur", "Coimbatore", "Bhopal", "Surat"],
    "Tier-3": ["Rewa", "Bilaspur", "Jhansi", "Karimnagar", "Ratlam", "Sagar", "Rajahmundry"],
}

# 40 synthetic pincode buckets, each with a fixed baseline fraud rate.
# A handful are deliberately "hot" (high historical abuse rate) so abuser
# customers can cluster there, mirroring real-world geographic clustering.
PINCODE_POOL = [f"{np.random.randint(100000, 899999)}" for _ in range(40)]
PINCODE_FRAUD_RATE = {}
for i, pin in enumerate(PINCODE_POOL):
    if i < 6:  # hot pincodes
        PINCODE_FRAUD_RATE[pin] = round(np.random.uniform(0.35, 0.55), 3)
    else:
        PINCODE_FRAUD_RATE[pin] = round(np.random.uniform(0.01, 0.12), 3)
HOT_PINCODES = PINCODE_POOL[:6]
COLD_PINCODES = PINCODE_POOL[6:]

CATEGORIES = ["Electronics", "Apparel", "Jewelry", "Footwear", "Home", "Beauty"]
CATEGORY_RISK_SCORE = {
    "Jewelry": 0.90,
    "Electronics": 0.80,
    "Apparel": 0.60,
    "Footwear": 0.50,
    "Beauty": 0.40,
    "Home": 0.30,
}
# High-value categories are the ones abuse tends to concentrate in
# (easy to "wardrobe" apparel, easy to fake "empty box" for electronics/jewelry)
HIGH_ABUSE_CATEGORIES = ["Electronics", "Apparel", "Jewelry"]

PAYMENT_MODES = ["UPI", "COD", "Credit Card", "Debit Card", "NetBanking"]
RETURN_REASONS_LEGIT = ["Defective Product", "Not as Described", "Size Issue"]
RETURN_REASONS_ABUSE_SKEW = ["Wrong Item Received", "Didn't Fit", "Changed Mind", "Not as Described"]

# ---------------------------------------------------------------------------
# Step 1: Generate customers, each tagged as abuser or normal.
# The abuser flag drives *distributions*, not hard rules -- there is overlap
# between classes so the problem isn't trivially separable (more realistic,
# and prevents the model from learning a single-feature shortcut).
# ---------------------------------------------------------------------------

def generate_customers(n):
    customers = []
    device_pool = [f"DEV-{uuid.uuid4().hex[:8]}" for _ in range(int(n * 0.15))]  # shared device pool

    for i in range(n):
        is_abuser = np.random.rand() < ABUSE_CUSTOMER_RATE
        tier = np.random.choice(["Tier-1", "Tier-2", "Tier-3"], p=[0.5, 0.3, 0.2])
        city = np.random.choice(CITY_TIERS[tier])

        if is_abuser:
            account_age_days = int(np.random.uniform(1, 75))
            pincode = np.random.choice(HOT_PINCODES) if np.random.rand() < 0.6 else np.random.choice(COLD_PINCODES)
            # abusers more likely to share a device with other accounts (ring signal)
            device_id = np.random.choice(device_pool) if np.random.rand() < 0.55 else f"DEV-{uuid.uuid4().hex[:8]}"
            cod_bias = np.random.uniform(0.55, 1.0)
        else:
            account_age_days = int(np.random.uniform(30, 1800))
            pincode = np.random.choice(COLD_PINCODES) if np.random.rand() < 0.85 else np.random.choice(HOT_PINCODES)
            device_id = np.random.choice(device_pool) if np.random.rand() < 0.08 else f"DEV-{uuid.uuid4().hex[:8]}"
            cod_bias = np.random.uniform(0.1, 0.5)

        customers.append({
            "customer_id": f"CUST-{i:05d}",
            "customer_name": fake.name(),
            "is_abuser": is_abuser,
            "account_age_days": account_age_days,
            "city_tier": tier,
            "city": city,
            "pincode": pincode,
            "device_id": device_id,
            "cod_bias": cod_bias,
        })
    return pd.DataFrame(customers)


# ---------------------------------------------------------------------------
# Step 2: For each customer, generate device_id_user_count (how many distinct
# customers share that device -- an identity-ring signal) and a plausible
# return_ratio_30d, then sample return requests.
# ---------------------------------------------------------------------------

def generate_returns(customers_df, n_returns):
    device_user_counts = customers_df.groupby("device_id")["customer_id"].nunique().to_dict()

    rows = []
    # sample which customer each return belongs to; abusers get returns more often
    weights = customers_df["is_abuser"].map({True: 2.5, False: 1.0}).values
    weights = weights / weights.sum()
    chosen_customers = np.random.choice(customers_df.index, size=n_returns, p=weights, replace=True)

    for idx in chosen_customers:
        cust = customers_df.loc[idx]
        is_abuser = cust["is_abuser"]

        category = np.random.choice(HIGH_ABUSE_CATEGORIES) if (is_abuser and np.random.rand() < 0.75) \
            else np.random.choice(CATEGORIES)

        order_value = float(np.round(np.random.lognormal(mean=7.5 if category in ["Electronics", "Jewelry"] else 6.8,
                                                           sigma=0.5), 2))

        payment_mode = "COD" if np.random.rand() < cust["cod_bias"] else \
            np.random.choice(["UPI", "Credit Card", "Debit Card", "NetBanking"])

        if is_abuser:
            days_to_return = int(np.random.choice([0, 1, 2, 3], p=[0.35, 0.30, 0.20, 0.15]))
            return_reason = np.random.choice(RETURN_REASONS_ABUSE_SKEW, p=[0.30, 0.30, 0.20, 0.20])
            return_ratio_30d = round(np.random.uniform(0.35, 0.95), 2)
        else:
            days_to_return = int(np.random.choice(range(0, 15)))
            return_reason = np.random.choice(RETURN_REASONS_LEGIT + RETURN_REASONS_ABUSE_SKEW,
                                              p=[0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.05])
            return_ratio_30d = round(np.random.uniform(0.0, 0.4), 2)

        device_user_count = device_user_counts.get(cust["device_id"], 1)
        zip_fraud_rate = PINCODE_FRAUD_RATE[cust["pincode"]]
        category_risk = CATEGORY_RISK_SCORE[category]

        order_date = fake.date_between(start_date="-180d", end_date="-15d")
        return_request_date = order_date + pd.Timedelta(days=int(days_to_return) + np.random.randint(1, 4))

        # -------------------------------------------------------------
        # Label: is_return_abuse. Driven by the customer's abuser flag,
        # PLUS a probabilistic nudge from the strongest features, so the
        # label correlates with the feature story rather than just
        # copying the hidden is_abuser flag one-to-one (adds realistic noise).
        # -------------------------------------------------------------
        abuse_prob = 0.03  # base rate noise for normal customers
        if is_abuser:
            abuse_prob = 0.32
            if days_to_return <= 2:
                abuse_prob += 0.12
            if device_user_count >= 3:
                abuse_prob += 0.10
            if zip_fraud_rate > 0.3:
                abuse_prob += 0.08
            if payment_mode == "COD":
                abuse_prob += 0.05
        abuse_prob = min(abuse_prob, 0.85)
        is_return_abuse = int(np.random.rand() < abuse_prob)

        rows.append({
            "return_id": f"RTN-{uuid.uuid4().hex[:10]}",
            "order_id": f"ORD-{uuid.uuid4().hex[:10]}",
            "customer_id": cust["customer_id"],
            "customer_name": cust["customer_name"],
            "account_age_days": cust["account_age_days"],
            "city_tier": cust["city_tier"],
            "city": cust["city"],
            "pincode": cust["pincode"],
            "payment_mode": payment_mode,
            "product_category": category,
            "order_value": order_value,
            "order_date": order_date,
            "return_request_date": return_request_date,
            "days_to_return": days_to_return,
            "return_reason": return_reason,
            "return_ratio_30d": return_ratio_30d,
            "cod_to_prepaid_ratio": round(cust["cod_bias"], 2),
            "device_id": cust["device_id"],
            "device_id_user_count": device_user_count,
            "category_risk_score": category_risk,
            "zip_code_fraud_rate": zip_fraud_rate,
            "is_return_abuse": is_return_abuse,
        })

    return pd.DataFrame(rows)


def main():
    customers_df = generate_customers(N_CUSTOMERS)
    returns_df = generate_returns(customers_df, N_RETURNS)

    out_path = "return_abuse_data.csv"
    returns_df.to_csv(out_path, index=False)

    print(f"Generated {len(returns_df)} return requests across {returns_df['customer_id'].nunique()} customers")
    print(f"Overall abuse rate: {returns_df['is_return_abuse'].mean():.2%}")
    print(f"Abuse rate for flagged-as-abuser customers vs normal customers:")
    merged = returns_df.merge(customers_df[["customer_id", "is_abuser"]], on="customer_id")
    print(merged.groupby("is_abuser")["is_return_abuse"].mean())
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
