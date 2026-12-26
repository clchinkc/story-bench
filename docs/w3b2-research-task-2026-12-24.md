# W3b2 and later gates — research task ladder (2026-12-24; progress notes 2026-12-25, 2026-12-26)

Owner decision D065 (vault capsule `2026-12-20-claude-api-scan-fixes`) starts a new
story-bench research task and requires a fresh Traditional-Chinese owner decision at
each gate. This is a plan, not evidence that any gate passed, an authorization to
spend, or a study. The D063 recovery-validation repair is on `main` as `80835f20`;
it does not alter any gate below.

## Gate ladder

### 1. W3b2 — genuine route price/ledger/transport qualification (re-qualified 2026-12-26 for DeepSeek 1017 only; its 24h window expires 2026-12-27T01:37:57Z)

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

**Re-qualified 2026-12-25 (one route; owner answer R-967/R-968).** The 12-24 window expired at
`2026-12-25T11:35:41Z`. The owner's 2026-12-25 answers chose: re-qualify **DeepSeek
1017 only** (public unauthenticated bytes), then send **one** probe with a **US$0.01**
cap. Result: new base `route-evidence-2026-12-25`, verdict **qualified** (C0–C8 all
pass, blockers []), independent C8 verifier **PASS** (6/6, 0 findings), 8/8 gates,
profile written; probe `RECONCILED`, HTTP 200, actual **US$0.000275163** (276 micros)
of a fresh 10,000-micro ledger (remaining 9,724 micros). Window expires
`2026-12-26T12:56:29Z`; the other eight roster routes were not refreshed. See
`docs/w3b2-refresh-probe-2026-12-25.md`.

**Re-qualified 2026-12-26 (one route; owner answers R-981/R-982, both option B).** The 12-25
window expired at `2026-12-26T12:56:29Z`. Owner chose: re-qualify **DeepSeek 1017 only** from
public unauthenticated bytes, then **one** probe, cap **US$0.01**. Result: new base
`route-evidence-2026-12-26` (fetched `2026-12-26T02:37:28Z`; endpoint payload 57 endpoints, was 59),
verdict **qualified** (C0–C8 pass, blockers []), independent C8 verifier **PASS**
(`2026-12-26T02:41:28Z`, 6/6 checks, 0 findings, 8 limits), 8/8 gates, profile written; record
window `2026-12-26T02:37:57+00:00` → `2026-12-27T01:37:57+00:00`; probe
`deepseek_deepseek-v4.1-flash-1017:w3b2-probe-20261226-u0:A:06b8bb22` RECONCILED, HTTP 200,
actual **US$0.000427263** (428 micros) of a fresh 10,000-micro ledger (remaining 9,572 micros).
Other eight routes not refreshed. See `docs/w3b2-refresh-probe-2026-12-26.md`.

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

**Evidence inventory, 2026-12-24 late night (D072).** The repository holds 1,550
rights records (1,514 public-domain: Project Gutenberg 522 + Wikisource zh 992;
36 owner-owned: 34 fixtures + 2 zombie novellas) with 0 unresolved manifest refs,
0 status mismatches and no required field gap; a historical independent W4 review
was PASS (confidence 0.92). Two open points go to the owner: the 36 owner-owned
records' redistribution is `NOT addressed by any recorded owner decision`, and the
PD observations are dated 2026-09-27. A Traditional-Chinese owner question was put
and timed out after 600 s with no answer; under the no-new-decision default the
gate remains **unmet** and nothing was changed. Numbers, sources and the offline
re-derivation are in `docs/gates-3-5-status-2026-12-24.md` and
`scripts/gate_status_report.py --json --offline`.

**Owner rights decision recorded 2026-12-25 (gate 3 met; vault ruling R-969).** After R-964 (continue the ladder)
the owner answered the Traditional-Chinese question: **confirm the existing record and
authorize redistribution of the 36 owner-owned works**. Applied in this repo: those 36
rights records' `allowed_uses.redistribution` now reads `authorized for redistribution
within and outside the program — owner decision 2026-12-25 …`, with a dated fact citing
the decision. Re-derivation: 1,550 records, 0 unresolved refs, 0 status mismatches, 0
required-field gaps, 0 `redistribution_not_addressed_records`, 36 authorized; status
`met — owner rights decision recorded 2026-12-25 …`. The 1,514 public-domain records are
unchanged (observations remain dated 2026-09-27; no re-fetch authorised). See
`docs/gates-3-5-status-2026-12-25.md`.

### 4. Human annotation / calibration — unmet (0 labels; batch-1 material prepared offline 2026-12-25; target chosen 2026-12-26)

No human labels exist. The current proposal is small calibration batches of 24–36
task clusters across three locales, with 10–15% delayed blinded repeats; only the
owner rates, and initial verdict, evidence, confidence, tie/cannot-assess and time
are recorded before any optional AI-assisted reconsideration. Analyse intra-rater
consistency, never inter-rater agreement. The workload is a proposal, not collected
labels or a power claim; it needs the owner's time and an explicit decision to start.

**Evidence inventory, 2026-12-24 late night (D072).** All 1,550 blind packets have
blank label and confidence (0 rated). Offline re-derivation of batch 1 from the
recorded `batch_model`: 24 groups / 36 rows (en 12, zh-Hant 12, zh-Hans 12; 0 holdout)
with 5 delayed-repeat rows. The same owner question round offered offline batch-1
material preparation (recommended), starting rating now, or deferring; it timed out
with no answer, so the gate remains **unmet** and no labels were written. See
`docs/gates-3-5-status-2026-12-24.md`.

**Owner answer 2026-12-25 (R-970): prepare batch-1 material offline, do not rate yet.**
`scripts/prepare_annotation_batch1.py --offline --payloads <dir> --out <dir>` re-derives
24 groups / 36 rows (en 12, zh-Hant 12, zh-Hans 12) and 5 delayed repeats and writes a
blank intake sheet plus 36 `pkt-*.txt` files outside the repo (session output
`/private/tmp/w4-annotation-batch1-20261225/`); `tests/test_prepare_annotation_batch1.py`
5 passed. **0 labels exist** — gate 4 stays unmet until the owner rates. See
`docs/gates-3-5-status-2026-12-25.md`.

**Owner answer 2026-12-26 (R-980, option A): rate the prepared classic-packet batch 1** (24 groups
/ 36 rows, 5 delayed repeats) as the Gate 4 target. This supersedes D012R-R4 only as the
annotation target. The owner was then asked, through the Traditional-Chinese question tool, to
rate row `pkt-56aead17256b` (en, full text shown) and later four short rows
(`pkt-df6b71a61348`, `pkt-5769b509cefd`, `pkt-c306aa7c6c96`, `pkt-4bb78cec1271`) in one call. The
first ask timed out with no answer; the second returned empty selections (skipped) for all four.
No verdict was given, so **no label, confidence, cannot_assess or note was written**; the other
32 rows were never put. `scripts/gate_status_report.py --offline`: 0 packets with label; gate 4
stays unmet. The owner can resume the prepared batch when ready. See
`docs/gates-3-5-status-2026-12-26.md`.

### 5. Empirical study — not started (conditional pilot authorization US$150, 2026-12-25)

The study design, pilot evidence and frozen analysis remain separate from gates 1–4.
`docs/experiment-contract.md` requires pilot variance/failure/cost evidence before
freezing sample size; thresholds cannot be relaxed after inspection. No model-backed
or paid study, no human annotation, and no empirical benefit claim exist.

**Owner answer 2026-12-25 (R-971): conditional pilot authorization, cap US$150, only after gates
1, 3 and 4 pass.** Nothing dispatched under it; no sample size frozen. An offline draft is
in `docs/pilot-protocol-draft-2026-12-25.md`. The earlier leftover budget (gate-2
US$0.5686296; this round's probe ledger US$0.009724) may be used only for that later
pilot and only under the same condition.

**Owner answer 2026-12-26 (R-983, option B): only a reduced pilot on DeepSeek 1017.** This
departs from the frozen 9-route `pilot_run` design, so any reduced design must be declared
explicitly before dispatch; R-971's conditions still stand (gates 1, 3 and 4 pass; conservative
quote and ledger reservation; cap US$150). **Gate 4 is unmet (0 labels), so nothing was
dispatched under R-983, no ledger was opened for it, no sample size was frozen.** Offline, the
frozen `pilot_run` design over the new base was measured at 432 arm-runs (9 routes × 2 arms × 24
units/model); restricted to one model it is 48 arm-runs (24 units × 2 arms A/D; 6 families; 3
locales × 2 clusters × 4 units; digest `dace6e38…`), materialised at
`/private/tmp/pilot-assignment-deepseek-1226.json`. `pilot_run.py --dry-run` was not run. The
9,572 micros left on this round's probe ledger is not named by R-972 and is not released for
reuse. See `docs/gates-3-5-status-2026-12-26.md`.

## How the task proceeds

For each gate: assemble the evidence first, present context plus options and a
recommendation in Traditional Chinese through the owner-question tool, then execute
only the approved scope. A blocked gate stops the ladder; a green local test or a
recovery fix does not satisfy any gate here. The vault decision record stays the
authority for owner choices; this file is the repo-side research plan.
