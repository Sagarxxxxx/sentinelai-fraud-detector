# Failure Case: Corrupted Input Data Mid-Stream

## What happened

While building the agent's streaming loop, I needed to decide what happens
when a transaction arrives with missing or corrupted feature data — a
realistic scenario, since upstream logging pipelines occasionally drop
fields (a sensor timeout, a schema migration, a partial write).

Initially my agent simply crashed with an unhandled exception the moment
a `NaN` value hit the model (`XGBoost` raises a `ValueError` rather than
silently coercing it). In a real production stream, this would mean one
bad record halts detection entirely — worse than any individual false
positive or false negative.

## The two bad options

- **Fail open** (default to ALLOW on error): fast, but a broken upstream
  system becomes a fraud bypass — any attacker who can corrupt their own
  transaction's logging gets waved through.
- **Fail closed** (default to BLOCK on error, or crash the whole stream):
  safe from fraud, but now a benign data-quality bug blocks or halts
  legitimate merchant revenue — potentially worse for the business than
  the fraud it's trying to prevent.

## What I did instead

`agent.py`'s `process_transaction()` wraps scoring in a defensive
`try/except`. On a detected data-quality issue, it:

1. Does **not** crash the stream — processing continues for the next
   transaction.
2. Does **not** silently ALLOW — that would be a fraud bypass.
3. Falls back to `HOLD_FOR_REVIEW` — the same "safe middle" tier used for
   genuinely ambiguous fraud scores — so a human reviews it instead of the
   system guessing.
4. Logs the failure explicitly and honestly in the audit trail
   (`error_recovered: true`, with the original exception message), so this
   is visible in monitoring rather than silently swallowed.

## Why this matters for the track's "bounded and gated" requirement

The interesting design decision here wasn't the try/except itself — it was
recognizing that **error handling is also a risk decision**, and it should
follow the same "bounded and gated" principle as normal fraud decisions
rather than defaulting to whichever behavior was easiest to code
(crash, or silently allow).
