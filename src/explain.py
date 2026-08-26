"""
explain.py
Converts SHAP values into human-readable, audit-trail-ready explanations
for each flagged transaction. This is the core "explainable" requirement
of the track: every decision must be traceable to a reason.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_LABELS = {
    "amount": "transaction amount",
    "device_is_new": "new/unrecognized device",
    "hour_of_day": "unusual transaction hour",
    "txns_last_10min_same_cust": "high transaction velocity (short window)",
    "account_age_days": "young account age",
    "geo_code": "geography mismatch",
}


def load_artifacts():
    model = xgb.XGBClassifier()
    model.load_model(str(PROJECT_ROOT / "data" / "fraud_model.json"))
    explainer = joblib.load(PROJECT_ROOT / "data" / "shap_explainer.pkl")
    return model, explainer


def explain_transaction(model, explainer, row: pd.Series, threshold: float) -> dict:
    """Returns a structured, auditable explanation for one transaction."""
    features = row[["amount", "device_is_new", "hour_of_day",
                     "txns_last_10min_same_cust", "account_age_days", "geo_code"]]
    X = features.to_frame().T.astype(float)

    prob = model.predict_proba(X)[0, 1]
    shap_values = explainer.shap_values(X)[0]

    contributions = sorted(
        zip(X.columns, shap_values, X.iloc[0].values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )

    top_reasons = []
    for feat, shap_val, raw_val in contributions[:3]:
        if shap_val > 0:  # only report features pushing TOWARD fraud
            direction = "increased risk"
            top_reasons.append(
                f"{FEATURE_LABELS.get(feat, feat)} = {raw_val} ({direction}, impact {shap_val:+.3f})"
            )

    decision = "FLAG" if prob >= threshold else "ALLOW"

    return {
        "txn_id": row.get("txn_id", "unknown"),
        "fraud_probability": round(float(prob), 4),
        "decision": decision,
        "threshold_used": threshold,
        "top_reasons": top_reasons if top_reasons else ["No strong individual risk signal — flagged on combined score."],
        "audit_note": (
            f"Decision={decision} at p={prob:.3f} (threshold={threshold}). "
            f"Primary drivers: {', '.join([r.split(' (')[0] for r in top_reasons]) if top_reasons else 'combined low-level signals'}."
        ),
    }


if __name__ == "__main__":
    import json

    model, explainer = load_artifacts()
    with open(PROJECT_ROOT / "data" / "metrics.json") as f:
        threshold = json.load(f)["threshold_used"]

    scored = pd.read_csv(PROJECT_ROOT / "data" / "test_set_scored.csv")
    # demo: explain a few actually-fraudulent transactions
    fraud_rows = scored[scored["is_fraud"] == 1].head(3)
    legit_flagged = scored[(scored["is_fraud"] == 0) & (scored["fraud_prob"] >= threshold)].head(1)

    print("=== Explained fraud detections ===")
    for _, row in fraud_rows.iterrows():
        row["txn_id"] = f"demo_{row.name}"
        result = explain_transaction(model, explainer, row, threshold)
        print(json.dumps(result, indent=2))
        print("-" * 60)

    if not legit_flagged.empty:
        print("=== Example FALSE POSITIVE (honest reporting) ===")
        row = legit_flagged.iloc[0].copy()
        row["txn_id"] = f"demo_fp_{row.name}"
        result = explain_transaction(model, explainer, row, threshold)
        print(json.dumps(result, indent=2))
