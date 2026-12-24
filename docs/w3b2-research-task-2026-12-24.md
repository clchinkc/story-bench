# W3b2 and later gates — research task ladder (2026-12-24)

Owner decision D065 (vault capsule `2026-12-20-claude-api-scan-fixes`) starts a new
story-bench research task and requires a fresh Traditional-Chinese owner decision at
each gate. This is a plan, not evidence that any gate passed, an authorization to
spend, or a study. The D063 recovery-validation repair is on `main` as `80835f20`;
it does not alter any gate below.

## Gate ladder

### 1. W3b2 — genuine route price/ledger/transport qualification (next; unmet)

- Required: an accepted qualification for the genuine routes used by the study,
  including fresh route-specific evidence for enforceable context and input/output
  bounds, inclusive reasoning and cache charges, tier/routing behaviour, terminal
  cumulative billing, and funding fees. Generic documentation or absent fields
  cannot supply that proof (`docs/provider-attempts.md`).
- The code already has the `c8_verified` boundary: exact catalog and endpoint bytes,
  profile identity, a digest-bound verification artifact (passing verdict, subject
  match, route independence, verifier and a <=24h window), and a separate real
  transport admission. The D063 repair makes recovery recheck the same fields instead
  of trusting the qualification label. Those are mechanisms, not qualification.
- Current facts: `docs/rebaseline-2026-12-21.md`, `docs/environment-contract.md`, and
  `measurement_contract.require_paid_dispatch()` still treat W3b2 as unmet; no
  accepted `c8_verified` route or genuine-price acceptance record is present here.
  Older comments in `studies/revision-v1.yaml` that say W3b2 qualified nine routes
  conflict with those current records and are not acceptance evidence.
- Immediate local step: produce an evidence-gap matrix naming, for each requirement,
  the exact artifact/bytes, producer, independent reviewer and acceptance record. No
  live provider call is needed for that matrix.
- Before any public catalog/endpoint refresh, authenticated probe, or paid request:
  ask the owner in Traditional Chinese. D065 did not authorize a live call.

### 2. Treatment separability — unmet

The portable `arm-b-v2` package is `SEPARABLE_BY_CONTRACT`: the contract-level
obstacle is removed by the phase model and the derivation mapping. That is not an
observed result. `docs/environment-contract.md` says separability is demonstrated
only when the matched task reaches a native accepted transition through the basic
MCP with the specialized namespace absent. This follows W3b2 and still needs a
separately authorized, model-backed observation; no separability claim is published.

### 3. Author rights — unmet

Each source record needs its original URL/owner, observed version and date, text
hash, licence or permission evidence, allowed copying/transformation/training/
evaluation/redistribution, privacy/provider restrictions and expiry if any
(`docs/experiment-contract.md`). Uncertain rights block that item/use. User-owned
or explicitly permissioned work comes first; do not bulk-scrape AO3 or reuse private
manuscripts with unapproved providers. This needs an owner rights decision and
evidence before any dataset use.

### 4. Human annotation / calibration — unmet

No human labels exist. The current proposal is small calibration batches of 24–36
task clusters across three locales, with 10–15% delayed blinded repeats; only the
owner rates, and initial verdict, evidence, confidence, tie/cannot-assess and time
are recorded before any optional AI-assisted reconsideration. Analyse intra-rater
consistency, never inter-rater agreement. The workload is a proposal, not collected
labels or a power claim; it needs the owner's time and an explicit decision to start.

### 5. Empirical study — not started

The study design, pilot evidence and frozen analysis remain separate from gates 1–4.
`docs/experiment-contract.md` requires pilot variance/failure/cost evidence before
freezing sample size; thresholds cannot be relaxed after inspection. No model-backed
or paid study, no human annotation, and no empirical benefit claim exist.

## How the task proceeds

For each gate: assemble the evidence first, present context plus options and a
recommendation in Traditional Chinese through the owner-question tool, then execute
only the approved scope. A blocked gate stops the ladder; a green local test or a
recovery fix does not satisfy any gate here. The vault decision record stays the
authority for owner choices; this file is the repo-side research plan.
