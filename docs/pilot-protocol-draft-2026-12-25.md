# Pilot protocol — offline draft after the 2026-12-25 conditional authorization

Status: **draft only**, prepared offline. The owner gave a **conditional pilot authorization**
with cap **US$150** (2026-12-25): it applies only after gates 1 (fresh W3b2 qualification), 3
(rights) and 4 (owner ratings) pass. On **2026-12-26** the owner chose (R-980) the classic-packet
batch 1 as the Gate 4 target and (R-983) **only a reduced pilot on DeepSeek 1017**, not the frozen
9-route `pilot_run` design — see "Update 2026-12-26" below. Gate 4 is still unmet (0 owner
labels). No request was dispatched, no sample size is frozen, and no empirical benefit claim
exists.

## Purpose and constraints

- The experiment contract (`docs/experiment-contract.md` §8–9) requires the pilot to measure
  variance, failure rates, cluster dependence, assessment burden and actual prices/cost before any
  sample size is frozen; thresholds cannot be relaxed after inspection.
- Pilot envelope: US$150 (`studies/revision-v1.yaml` `spend.pilot_envelope_usd`); the programme cap
  accounting is unchanged. Any dispatch needs: the current fresh `c8_verified` qualification of
  the route (the 2026-12-25 window expires 2026-12-26T12:56:29Z), the study's eight admission
  gates, a pre-dispatch conservative quote with a ledger reservation, and the owner's conditions
  above.
- Only one route was re-qualified on 2026-12-25 (DeepSeek V4.1 Flash 1017); the other eight
  roster routes are not refreshed and cannot be used until they are.

## Proposed measurements (draft)

1. **Variance / dependence**: distribution of the within-cluster paired D−A difference, cluster
   dependence and locale/mix effects — the inputs `scripts/analyze_study.py` / the power curve
   consume.
2. **Failure rates**: task failure, absent output, provider failure, infrastructure failure,
   grader failure, not-run — separately reported.
3. **Assessment burden**: owner rating time per row, with delayed blinded repeats for intra-rater
   consistency (never inter-rater agreement).
4. **Actual prices/cost**: every attempt's quote, committed actual, retries and cumulative ledger;
   report total deployment cost separately from research grading cost.

## Stop rules (draft)

- Stop at the spoken ceiling or the US$150 pilot envelope; refuse (never overrun) when a
  conservative quote does not fit.
- Stop on a named pre-declared attempt cap or a hard failure signal; no automatic retry beyond the
  frozen retry policy and no route fallback.
- Never stop or extend on a significance result.

## What is NOT decided here

- Sample size: freeze only after the pilot evidence above (contract §8).
- Which 24–36 cluster batch and which annotation target: the owner decides (see
  `docs/gates-3-5-status-2026-12-25.md`: D012R-R4/R5 vs the classic-packet `batch_model` rule).
- Any actual request: separate pre-dispatch quote and owner conditions; none has been made.

## Update 2026-12-26 (owner answers R-980, R-981, R-982, R-983)

- **Gate 4 target (R-980, option A)**: the prepared classic-packet batch 1 — 24 groups / 36 rows
  (en 12, zh-Hant 12, zh-Hans 12; splits train 19, dev 11, calibration 6; 0 holdout) with 5
  delayed blinded repeats. This supersedes D012R-R4 only as the annotation target. Two rating asks
  that day produced no verdict (one timed out; four short rows were skipped), so **0 labels exist
  and gate 4 is still unmet**.
- **Gate 1 (R-981/R-982, option B both)**: re-qualified **DeepSeek 1017 only** from public
  unauthenticated bytes on base `route-evidence-2026-12-26` (record window
  `2026-12-26T02:37:57Z → 2026-12-27T01:37:57Z`; verdict qualified, C0–C8 pass; independent C8
  verifier PASS 6/6, 0 findings). One probe, cap US$0.01: RECONCILED, actual US$0.000427263
  (428 micros) of a fresh 10,000-micro ledger, remaining 9,572 micros. Other eight roster routes
  not refreshed. See `docs/w3b2-refresh-probe-2026-12-26.md`.
- **Gate 5 scope (R-983, option B): only a reduced pilot on DeepSeek 1017.** This departs from
  the frozen 9-route `pilot_run` design (432 arm-runs), so a reduced design — units per model,
  cluster shape, families, arms, budget line, judge/confounder handling and stop rules — must be
  **declared prospectively and explicitly before any dispatch**; nothing in this draft is that
  declaration. R-971's conditions still stand: dispatch only after gates 1, 3 and 4 pass, with a
  conservative pre-dispatch quote and ledger reservation; cap US$150. **Gate 4 is unmet (0
  labels), so nothing was dispatched under R-983, no ledger was opened for it, and no sample size
  was frozen.**
- **Offline measurement (not a declaration)**: over the new base the frozen `pilot_run` block
  yields 432 arm-runs (9 routes × 2 arms × 24 units/model); restricted to one model it is **48
  arm-runs** (24 units × 2 arms A/D; 6 families — beat_interpolation, beat_revision,
  constrained_continuation, multi_beat_synthesis, theory_conversion, critique_improvement; 3
  locales × 2 clusters × 4 units; assignment digest `dace6e38…`, written outside the repo at
  `/private/tmp/pilot-assignment-deepseek-1226.json`). The 8 critique_improvement rows are the
  multi-call episode the study defers in the frozen pilot; a reduced design must exclude or
  separately declare them. `pilot_run.py --dry-run` was **not** run.
- **Budget**: this round's probe ledger leaves 9,572 micros, which R-972 did not name and which
  is not released for reuse. The leftovers R-972 named (gate-2 US$0.5686296; 2026-12-25 probe
  US$0.009724) may be used only for that later pilot under the same conditions.
- Details: `docs/gates-3-5-status-2026-12-26.md`.