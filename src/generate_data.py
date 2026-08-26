"""
generate_data.py
Generates a synthetic merchant-transaction dataset with realistic fraud
patterns: velocity spikes, new-device + geo-mismatch combos, and
chargeback-linked abuse rings. Built as test-mode data (no real PII),
consistent with the buildathon's test-mode API framing.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

RNG = np.random.default_rng(42)
N_MERCHANTS = 25
N_CUSTOMERS = 3000
N_TRANSACTIONS = 40000
FRAUD_RATE = 0.025  # ~2.5% fraud, realistic for payment fraud detection


def generate_customers(n):
    return pd.DataFrame({
        "customer_id": [f"cust_{i:05d}" for i in range(n)],
        "home_geo": RNG.choice(
            ["MH", "KA", "DL", "TN", "UP", "WB", "GJ", "TS"], size=n
        ),
        "avg_txn_value": RNG.gamma(shape=2.0, scale=800, size=n).round(2),
        "account_age_days": RNG.integers(1, 1800, size=n),
    })


def generate_transactions(customers):
    n = N_TRANSACTIONS
    n_fraud = int(n * FRAUD_RATE)
    n_legit = n - n_fraud

    rows = []
    start_time = datetime(2026, 1, 1)

    # --- Legit transactions ---
    cust_sample = customers.sample(n_legit, replace=True, random_state=1)
    for idx, cust in cust_sample.reset_index(drop=True).iterrows():
        amount = max(50, RNG.normal(cust["avg_txn_value"], cust["avg_txn_value"] * 0.3))
        rows.append({
            "txn_id": f"txn_{len(rows):06d}",
            "customer_id": cust["customer_id"],
            "merchant_id": f"merch_{RNG.integers(0, N_MERCHANTS):03d}",
            "amount": round(amount, 2),
            "geo": cust["home_geo"],
            "device_is_new": RNG.choice([0, 1], p=[0.92, 0.08]),
            "hour_of_day": int(np.clip(RNG.normal(14, 4), 0, 23)),
            "txns_last_10min_same_cust": RNG.poisson(0.3),
            "account_age_days": cust["account_age_days"],
            "timestamp": start_time + timedelta(minutes=int(RNG.integers(0, 60 * 24 * 90))),
            "is_fraud": 0,
        })

    # --- Fraud patterns (3 archetypes, mirrors real abuse rings) ---
    fraud_geos = ["MH", "KA", "DL", "TN", "UP", "WB", "GJ", "TS"]

    for i in range(n_fraud):
        pattern = RNG.choice(["velocity_spike", "geo_device_mismatch", "new_account_burst"])
        cust = customers.sample(1, random_state=RNG.integers(0, 1_000_000)).iloc[0]

        if pattern == "velocity_spike":
            amount = max(50, RNG.normal(cust["avg_txn_value"] * 2.5, cust["avg_txn_value"]))
            geo = cust["home_geo"]
            device_new = RNG.choice([0, 1], p=[0.5, 0.5])
            velocity = RNG.integers(4, 12)
            acct_age = cust["account_age_days"]
        elif pattern == "geo_device_mismatch":
            amount = max(50, RNG.normal(cust["avg_txn_value"] * 1.8, cust["avg_txn_value"] * 0.6))
            geo = RNG.choice([g for g in fraud_geos if g != cust["home_geo"]])
            device_new = 1
            velocity = RNG.poisson(1.2)
            acct_age = cust["account_age_days"]
        else:  # new_account_burst
            amount = max(50, RNG.normal(1500, 900))
            geo = RNG.choice(fraud_geos)
            device_new = 1
            velocity = RNG.integers(2, 6)
            acct_age = RNG.integers(0, 3)

        rows.append({
            "txn_id": f"txn_{len(rows):06d}",
            "customer_id": cust["customer_id"],
            "merchant_id": f"merch_{RNG.integers(0, N_MERCHANTS):03d}",
            "amount": round(amount, 2),
            "geo": geo,
            "device_is_new": device_new,
            "hour_of_day": int(RNG.choice([1, 2, 3, 4, 23], p=[0.25, 0.25, 0.2, 0.15, 0.15])),
            "txns_last_10min_same_cust": velocity,
            "account_age_days": acct_age,
            "timestamp": start_time + timedelta(minutes=int(RNG.integers(0, 60 * 24 * 90))),
            "is_fraud": 1,
            "fraud_pattern": pattern,
        })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    customers = generate_customers(N_CUSTOMERS)
    txns = generate_transactions(customers)
    customers.to_csv("data/customers.csv", index=False)
    txns.to_csv("data/transactions.csv", index=False)
    print(f"Generated {len(txns)} transactions, {txns['is_fraud'].sum()} fraud ({txns['is_fraud'].mean():.2%})")
    print(txns.head())
