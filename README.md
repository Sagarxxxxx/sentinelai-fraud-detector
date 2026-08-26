# SentinelAI — Explainable Fraud & Abuse Detection Agent

**Razorpay AI Buildathon 2026 — Track 2: AI Risk Manager**

An agent that scores merchant transactions for fraud risk in near real time,
explains *why* each decision was made in plain language, tracks the honest
business cost of its mistakes, and demonstrates graceful recovery when its
own input data breaks. Strictly defense-only — this system detects and
routes for review; it does not take offensive action against users.

## Why this track, why this build

Chargebacks, returns abuse, and fraud spikes quietly erode merchant margin,
and most detection systems fail merchants twice: once by missing fraud, and
again by being an unauditable black box when they do flag something. This
project treats **explainability as a first-class requirement**, not an
afterthought — every decision the agent makes is traceable to specific,
human-readable reasons and logged to an audit trail.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐
│  Transaction     │────▶│  XGBoost Fraud    │────▶│  SHAP Explainer     │
│  Stream          │     │  Classifier       │     │  (per-txn reasons)  │
│  (generate_data) │     │  (train_model)    │     │  (explain.py)       │
└─────────────────┘     └──────────────────┘     └──────────┬─────────┘
                                                              │
                                                              ▼
                                                   ┌─────────────────────┐
                                                   │  SentinelAgent       │
                                                   │  - 3-tier decision   │
                                                   │    (ALLOW/HOLD/BLOCK)│
                                                   │  - audit log         │
                                                   │  - error recovery    │
                                                   │  (agent.py)          │
                                                   └──────────┬──────────┘
                                                              │
                                                              ▼
                                                   ┌─────────────────────┐
                                                   │  audit_log.jsonl    │
                                                   │  + dashboard charts │
                                                   └─────────────────────┘
```

### Component breakdown

| Component | File | Purpose |
|---|---|---|
| Data generation | `src/generate_data.py` | Synthetic merchant transactions with 3 fraud archetypes: velocity spikes, geo/device mismatch, new-account bursts. Test-mode data only. |
| Detection model | `src/train_model.py` | XGBoost classifier. Threshold chosen by **minimizing total business cost** (FP cost + FN cost), not just accuracy/F1. |
| Explainability | `src/explain.py` | SHAP TreeExplainer converts feature contributions into plain-English, audit-ready reason strings per transaction. |
| Agent loop | `src/agent.py` | Watches a transaction stream, applies a 3-tier bounded decision (ALLOW / HOLD_FOR_REVIEW / BLOCK — never a silent auto-block), writes a full audit trail, and demonstrates graceful recovery from a corrupted input record. |
| Live API | `src/api.py` | FastAPI service exposing `/score`, `/audit-log`, `/stats` — turns the agent into a real, demoable HTTP service instead of a script. |
| Dashboard | `src/dashboard.py` | Generates the cost-curve and confusion-matrix charts used in the pitch video. |

## The bar this project targets

- **Explainable**: every flagged transaction returns its top contributing
  features in plain English (e.g. *"high transaction velocity, new device"*),
  derived from SHAP values — not a black-box score.
- **Bounded and gated**: the agent never takes a binary allow/block action on
  ambiguous cases — mid-confidence transactions route to `HOLD_FOR_REVIEW`
  for a human, not an automatic block. Only very high-confidence cases
  (p ≥ 0.85) trigger `BLOCK`.
- **Honest metrics**: threshold selection explicitly optimizes for
  **total business cost** (`FP_cost × false_positives + FN_cost × false_negatives`),
  and the cost curve across all thresholds is included, not just the
  final chosen number.
- **One failure, handled gracefully**: `agent.py` deliberately injects a
  corrupted transaction (missing feature) mid-stream. Rather than crashing
  or silently defaulting to ALLOW (fail-open, risky) or BLOCK-all
  (fail-closed, breaks the business), the agent falls back to a
  conservative `HOLD_FOR_REVIEW` and logs exactly what went wrong. See
  `docs/failure_case.md`.
- **Defense-only**: the system only classifies and routes; it has no
  capability to take retaliatory or offensive action against a flagged
  user/device.

## Honest limitations (read before judging the numbers)

The model reports ROC-AUC ≈ 0.9999 and 100% recall on this dataset. **This
is a property of the synthetic data, not a claim that fraud detection is
solved.** The synthetic fraud patterns (velocity spikes, geo/device
mismatch, new-account bursts) were generated with clean, separable rules
so the project could be built and evaluated end-to-end in the buildathon
timeframe. Real-world fraud is messier:

- Labels are delayed and noisy (chargebacks arrive weeks later).
- Fraud patterns adapt adversarially once detection rules are learned.
- Class imbalance is often far more extreme than the 2.5% used here.
- Real feature sets would include device fingerprints, payment network
  signals, and merchant-specific history — this project uses 6 features
  for interpretability and build-speed, not because that's sufficient in
  production.

A production version would need drift monitoring, adversarial
robustness testing, and a much larger, real (anonymized) transaction
set — none of which fit in a buildathon timeline, but all of which are
the honest next steps.

## Reproducing this project

```bash
pip install -r requirements.txt

python src/generate_data.py      # generates data/transactions.csv
python src/train_model.py        # trains model, saves cost curve + metrics
python src/explain.py            # demo: explains a few sample transactions
python src/agent.py              # runs the agent stream + failure-recovery demo
python src/dashboard.py          # generates docs/cost_curve.png, docs/metrics_summary.png
```

### Live API demo

```bash
cd src
uvicorn api:app --reload --port 8000
```

Then open `http://localhost:8000/docs` for the interactive Swagger UI.

- `POST /score` — score a transaction, get back a bounded decision
  (ALLOW / HOLD_FOR_REVIEW / BLOCK) with a plain-English explanation.
  Leave `account_age_days` empty to trigger the graceful failure-recovery
  path live.
- `GET /audit-log` — the full accountability trail of every decision made.
- `GET /stats` — session-level counts, including failures recovered.

This is what to screen-record for the pitch video: hit `/score` with a
suspicious transaction on camera, show the explanation come back, then
submit one with a missing field and show the system fail safely instead
of crashing.

## Repo structure

```
fraud-detector/
├── README.md
├── src/
│   ├── generate_data.py
│   ├── train_model.py
│   ├── explain.py
│   ├── agent.py
│   └── dashboard.py
├── data/                 # generated at runtime (not committed if large)
├── docs/
│   ├── cost_curve.png
│   ├── metrics_summary.png
│   └── failure_case.md
└── tests/
```
