# Pilot protocol — offline draft after the 2026-12-25 conditional authorization

Status: **draft only**, prepared offline. The owner gave a **conditional pilot authorization**
with cap **US$150** (2026-12-25): it applies only after gates 1 (fresh W3b2 qualification), 3
(rights) and 4 (owner ratings) pass. Gate 4 is still unmet (0 owner labels). No request was
dispatched, no sample size is frozen, and no empirical benefit claim exists.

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