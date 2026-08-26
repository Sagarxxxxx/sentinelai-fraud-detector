"""
api.py
FastAPI wrapper around SentinelAgent — turns the fraud-detection agent into
a live, demoable service. Built for the pitch video: score a transaction,
see the explanation and decision in real time, and watch the audit trail
grow as you hit the endpoint.

Run:
    uvicorn api:app --reload --port 8000

Then open http://localhost:8000/docs for the interactive Swagger UI —
this alone makes a strong 30-second demo clip: type in a transaction,
hit "Execute," see the explained decision come back live.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import SentinelAgent, AUDIT_LOG_PATH

# Resolve paths relative to the project root regardless of the working
# directory uvicorn was launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "data" / "metrics.json"

app = FastAPI(
    title="SentinelAI — Explainable Fraud Detection Agent",
    description=(
        "Razorpay AI Buildathon 2026 — Track 2: AI Risk Manager. "
        "Scores a transaction, explains the decision in plain English, "
        "and logs an audit trail. Defense-only: this service classifies "
        "and routes transactions, it never takes retaliatory action."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load the agent once at startup ---
with open(METRICS_PATH) as f:
    THRESHOLD = json.load(f)["threshold_used"]

agent = SentinelAgent(threshold=THRESHOLD)


class TransactionIn(BaseModel):
    txn_id: str = Field(..., example="txn_demo_001")
    amount: float = Field(..., gt=0, example=4500.0)
    device_is_new: int = Field(..., ge=0, le=1, example=1)
    hour_of_day: int = Field(..., ge=0, le=23, example=3)
    txns_last_10min_same_cust: int = Field(..., ge=0, example=5)
    account_age_days: Optional[float] = Field(None, example=2)
    geo_code: int = Field(..., ge=0, example=3)


class DecisionOut(BaseModel):
    txn_id: str
    action: str
    fraud_probability: Optional[float]
    top_reasons: list[str]
    audit_note: str
    error_recovered: Optional[bool] = False


@app.get("/")
def root():
    return {
        "service": "SentinelAI Fraud Detection Agent",
        "status": "live",
        "threshold": THRESHOLD,
        "decisions_made_this_session": agent.decisions_made,
        "failures_recovered_this_session": agent.failures_recovered,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/score", response_model=DecisionOut)
def score_transaction(txn: TransactionIn):
    """
    Score a single transaction. Returns a bounded decision
    (ALLOW / HOLD_FOR_REVIEW / BLOCK), a plain-English explanation,
    and appends to the audit trail.

    Try leaving account_age_days empty to trigger the graceful
    failure-recovery path (see /docs/failure_case in the repo).
    """
    row = pd.Series(txn.dict())
    record = agent.process_transaction(row)

    with open(AUDIT_LOG_PATH, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")

    return DecisionOut(**{k: record.get(k) for k in DecisionOut.model_fields})


@app.get("/audit-log")
def get_audit_log(limit: int = 20):
    """Returns the most recent audit trail entries — the full accountability record."""
    try:
        with open(AUDIT_LOG_PATH) as f:
            lines = [json.loads(l) for l in f.readlines()]
        return {"count": len(lines), "entries": lines[-limit:]}
    except FileNotFoundError:
        return {"count": 0, "entries": []}


@app.get("/stats")
def get_stats():
    """Session-level stats — useful to show live during the pitch demo."""
    return {
        "decisions_made": agent.decisions_made,
        "failures_recovered": agent.failures_recovered,
        "threshold_in_use": agent.threshold,
    }
