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
- State when this ladder was written: `docs/rebaseline-2026-12-21.md`,
  `docs/environment-contract.md` and `measurement_contract.require_paid_dispatch()`
  described W3b2 as unmet and no fresh route was present. That premise was corrected
  later on 2026-12-24: the dissolved story-evaluation capsule's 2026-11-09 base
  (recovered from vault git history) had qualified 9/9 routes, and its 23-hour window
  had expired. After an owner-authorised, DeepSeek-only refresh the fresh route again
  validates `c8_verified` and one probe was sent. See
  `docs/w3b2-refresh-probe-2026-12-24.md`.
- The pure-local evidence-gap matrix was prepared under the D066 timeout default; the
  owner then authorised a bounded probe. Future public catalog refresh, authenticated
  probe, paid request or gate change still requires a fresh Traditional-Chinese owner
  question.

### 2. Treatment separability — MET, observed 2026-12-24 (one observation)

The portable `arm-b-v2` package is `SEPARABLE_BY_CONTRACT`: the contract-level
obstacle is removed by the phase model and the derivation mapping. That is not an
observed result. `docs/environment-contract.md` says separability is demonstrated
only when the matched task reaches a native accepted transition through the basic
MCP with the specialized namespace absent. This follows W3b2 and still needs a
separately authorized, model-backed observation; no separability claim is published.
The host owner-wave fixture and its offline rehearsal are in
`docs/separability-observation-2026-12-24.md` and `scripts/separability_observation.py`
(the gate-2 question timed out without an answer; design/rehearsal only, no call).

**Observed result (2026-12-24 late evening, D071).** After the owner's authorization
("Execute the remaining plan. Approve another run of US$1."), one bounded live
observation ran: arm B, specialized false, seven basic workspace.* tools only,
DeepSeek-backed Claude Code 2.1.318, host-issued owner waves, accepted revision 2,
accepted_state_fingerprint `93cfca4c…`, chain requests 3 / candidates 2 / evaluations 1 /
reconciles 1 / accepted 1. CLI-estimated cost US$0.4313704 of the US$1 cap (wiring
0.0180152 + observation 0.4133552). See
`docs/gate2-separability-observation-2026-12-24.md`. One model, one matched task, one
observation; gates 3–5 remain unmet.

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
