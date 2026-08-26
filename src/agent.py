"""
agent.py
SentinelAI agent loop: watches a simulated transaction stream, scores each
transaction, decides an action (ALLOW / HOLD_FOR_REVIEW / BLOCK), writes an
auditable decision log, and demonstrates one graceful failure-recovery path
(missing/corrupt feature data mid-stream).
"""

import json
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from pathlib import Path
from datetime import datetime
from explain import explain_transaction, load_artifacts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIT_LOG_PATH = str(PROJECT_ROOT / "data" / "audit_log.jsonl")

# Decision bands: three-tier response, not just binary block/allow.
# This "bounded and gated" behavior is explicitly what the track asks for.
HOLD_BAND = (0.05, 0.85)   # between allow-threshold and high-confidence -> human review
BLOCK_BAND_MIN = 0.85      # very high confidence -> auto-block


class SentinelAgent:
    def __init__(self, threshold: float):
        self.model, self.explainer = load_artifacts()
        self.threshold = threshold
        self.decisions_made = 0
        self.failures_recovered = 0

    def _decide_action(self, prob: float) -> str:
        if prob < self.threshold:
            return "ALLOW"
        elif prob < BLOCK_BAND_MIN:
            return "HOLD_FOR_REVIEW"
        else:
            return "BLOCK"

    def process_transaction(self, row: pd.Series) -> dict:
        """
        Processes a single transaction with defensive error handling.
        Simulates real-world messiness: occasionally a transaction arrives
        with a corrupt/missing feature (e.g. upstream logging glitch).
        This is the deliberate failure case for the pitch video.
        """
        try:
            # Simulate an occasional corrupt record (missing account_age_days)
            if pd.isna(row.get("account_age_days")):
                raise ValueError(f"Missing account_age_days for {row['txn_id']}")

            explanation = explain_transaction(self.model, self.explainer, row, self.threshold)
            action = self._decide_action(explanation["fraud_probability"])

            record = {
                "timestamp": datetime.now().isoformat(),
                "txn_id": row["txn_id"],
                "action": action,
                **explanation,
            }

        except ValueError as e:
            # Graceful recovery: fall back to a conservative default (HOLD),
            # log the failure honestly, and continue the stream instead of crashing.
            self.failures_recovered += 1
            record = {
                "timestamp": datetime.now().isoformat(),
                "txn_id": row.get("txn_id", "unknown"),
                "action": "HOLD_FOR_REVIEW",
                "fraud_probability": None,
                "decision": "HOLD_FOR_REVIEW",
                "top_reasons": ["Data quality issue — missing feature. Defaulted to safe hold."],
                "audit_note": f"RECOVERED FROM ERROR: {str(e)}. Applied conservative fallback (HOLD) rather than failing open (ALLOW) or failing closed (BLOCK all).",
                "error_recovered": True,
            }

        self.decisions_made += 1
        return record

    def run_stream(self, df: pd.DataFrame, inject_failure_at: int = None):
        results = []
        with open(AUDIT_LOG_PATH, "w") as f:
            for i, (_, row) in enumerate(df.iterrows()):
                row = row.copy()
                if inject_failure_at is not None and i == inject_failure_at:
                    row["account_age_days"] = np.nan  # inject the deliberate failure
                record = self.process_transaction(row)
                results.append(record)
                f.write(json.dumps(record, default=str) + "\n")
        return results


if __name__ == "__main__":
    with open(PROJECT_ROOT / "data" / "metrics.json") as f:
        threshold = json.load(f)["threshold_used"]

    scored = pd.read_csv(PROJECT_ROOT / "data" / "test_set_scored.csv").head(30)
    scored["txn_id"] = [f"stream_{i:04d}" for i in range(len(scored))]

    agent = SentinelAgent(threshold=threshold)
    results = agent.run_stream(scored, inject_failure_at=10)

    print(f"Processed {agent.decisions_made} transactions.")
    print(f"Gracefully recovered from {agent.failures_recovered} data-quality failure(s).")
    print()

    action_counts = pd.Series([r["action"] for r in results]).value_counts()
    print("Action breakdown:")
    print(action_counts)
    print()

    # Show the injected-failure record specifically
    failure_record = [r for r in results if r.get("error_recovered")]
    if failure_record:
        print("=== The injected failure, and how the agent recovered ===")
        print(json.dumps(failure_record[0], indent=2, default=str))
