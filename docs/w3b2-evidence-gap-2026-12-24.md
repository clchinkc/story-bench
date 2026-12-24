# W3b2 evidence-gap matrix — 2026-12-24 (offline)

> **Later correction, same day:** this matrix recorded the pre-refresh state. The old
> W3b2 2026-11-09 qualification was real (9/9, recovered from vault git history) and
> had simply expired; a DeepSeek-only refresh later on 2026-12-24 again produced a
> `c8_verified` route, independent C8 PASS, eight gates and a profile, and one bounded
> probe was sent. The missing-evidence statements below describe the starting point,
> not the final state. See `docs/w3b2-refresh-probe-2026-12-24.md`.

Defaulted first step under D065: the Traditional-Chinese owner question offering a
pure local gap audit, a public read-only snapshot, a bounded paid probe, or pause
timed out after 120 s, so the recommended pure local audit was prepared. This is not
an owner answer; it changes no gate and no code. It uses no network,
credential, spend, gate change or study. Evidence inspected at story-bench `main`
`5bb27d3b`: `docs/provider-attempts.md`, `docs/experiment-contract.md`,
`docs/environment-contract.md`, `docs/rebaseline-2026-12-21.md`, `src/provider_prices.py`,
`src/provider_attempts.py`, `src/provider_reporting.py`, and the provider/route tests.

## What is already a mechanism (not qualification)

The repo has a named `c8_verified` authority: a snapshot needs exact catalog and
endpoint bytes, a strict profile bound to them, and a fourth digest-bound verification
artifact that the code reads for verdict, subject, route independence, verifier and
timestamp. `prepare_attempt`/`verify_snapshot` enforce the current path; the D063
repair makes recovery re-derive the same fields. `Admission`, the atomic spend ledger,
the real-transport seam and `reconcile_attempt` exist. Tests exercise them with synthetic
fixture bytes only (`tests/test_verified_route_admission.py`,
`tests/test_provider_attempts.py`, `tests/test_provider_prices.py`,
`tests/test_provider_reporting.py`, `tests/test_verified_route_recovery_w3b2_prep.py`).

## Required W3b2 evidence and what is missing

| Requirement | Present mechanism | Evidence still missing for genuine qualification |
| --- | --- | --- |
| Fresh route source bytes | `validate_snapshot` requires exact OpenRouter catalog+endpoint bytes, strict identity and a positive UTC window of at most 24 h; current path checks the clock | No accepted current raw bytes for a real pinned route; no observation/expiry record adopted by an owner or verifier |
| Enforceable profile bounds | Exact profile fields for input/output/reasoning/cache bounds feed `_census`; bounds are checked before pricing and reservation | No route-specific proof that those bounds are enforceable at the pinned endpoint, nor an accepted profile built from such proof |
| Reasoning and cache charging | `internal_reasoning` is admitted and reserved when applicable; cache read/write components have explicit bounds and zero-proof; overrides take the maximum rate | No evidence for this route that reasoning is inclusive or separately priced, and that the cache charges and structural zeros are complete |
| Tier and routing behaviour | Request body pins provider tag, disables fallbacks, requires parameters and names the default tier; tags/siblings are checked | No accepted evidence that the pinned endpoint actually serves that tier/provider or of its routing/fallback behaviour |
| Terminal cumulative billing | Response parser/reconciler checks identity, finish, usage and exact cost; contradictory totals refuse; unknown values retain liability | No genuine terminal billing record or accepted proof that provider usage is cumulative/final; no actual hosted charge is reconciled |
| Funding fees | Funding fee is recorded as a named line outside the USD 1,250 inference cap | The provider's fee terms/rate and owner acceptance for that funding line are not evidenced in retained bytes or an accepted record |
| Independent verification artifact | `_verification` checks a `C8 VERIFIED ROUTE` profile's artifact fields/digest and rejection tests cover failing/non-independent/wrong-subject/wrong-verifier artifacts | No genuine independent review artifact bound to a route's actual bytes, no accepted provenance record; code-shaped JSON alone is not acceptance |
| Ledger and transport qualification | Ledger reserve/send/reconcile and network seam are implemented; synthetic and MockTransport paths are tested | No live `c8_verified` transport attempt, no real credential read at send time in an accepted run, no accepted reconciliation; `require_paid_dispatch()` still refuses |
| Acceptance record | `docs/rebaseline-2026-12-21.md`, `docs/environment-contract.md` and the guard still list W3b2 unmet; dispatch runner printed routes: 0 | An acceptance record naming the exact route bytes, reviewer, checks and scope is absent. The older `studies/revision-v1.yaml` comments claiming nine qualified routes conflict with these records and are not acceptance evidence |

## Immediate implications

- A recovery unit-test fix (D063) is not W3b2 qualification; neither are the synthetic
  `c8_verified` fixtures.
- Before any public catalog/endpoint refresh, authenticated probe, paid request or
  gate change, ask the owner again in Traditional Chinese with exact cost/scope.
- A route-specific evidence object needs a named producer and independent reviewer,
  not only the existing fixture shape. No such artifact exists in the repository or
  current vault records inspected for this note.
- The first concrete gap is fresh, accepted source evidence for one route; without
  it no profile, ledger and transport declaration can become a genuine qualification.
