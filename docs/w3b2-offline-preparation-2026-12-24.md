# W3b2 offline preparation and recovery-validation repair — 2026-12-24

Prepared under the owner's W3b2 offline-preparation decision (D061). The owner then
authorised a narrow recovery-validation repair (D063) and story-bench delivery through
a checked PR (D064). This is not an accepted W3b2 qualification, a design change, or
permission to start a paid, model-backed, human, or empirical study. No source, price
data, credential or paid-dispatch guard policy was changed except the recovery
validation described below. No live provider request was made.

## Scope and method

`c8_verified` already has negative controls for price minimums, freshness, a passing
artifact, route-independent evidence, subject binding, synthetic/verified separation,
gate authority, fixture rejection, and absence of a credential before reservation.
Those controls run against the normal (current) snapshot path. Recovery calls
`verify_snapshot(..., require_current=False)` from `verify_plan(..., current=False)` and
used to check only source bytes and the profile's `kind` label. That was the gap.

Added `tests/test_verified_route_recovery_w3b2_prep.py` uses only synthetic fixture
price/verification bytes and test credentials. It makes no network request and calls
no paid script.

## Starting evidence (before the repair)

Baseline (existing offline tests only): `uv run --no-sync pytest -q` on
`tests/test_verified_route_admission.py tests/test_provider_attempts.py
tests/test_provider_prices.py tests/test_provider_reporting.py tests/test_spend_ledger.py
tests/test_environment_contract.py tests/test_treatment_isolation.py
tests/test_structured_output.py`: **384 passed in 318.14 s**.

New local file: `uv run --no-sync pytest -q tests/test_verified_route_recovery_w3b2_prep.py`
after an initial fixture-decode fix: **5 failed, 4 passed in 0.95 s**. The failures were:

1. `test_recovery_rejects_rate_rewrite_even_with_unchanged_source_bytes` — unchanged
   source bytes, yet a mutated `RateComponent.usd_per_unit` was accepted by recovery;
2. `test_recovery_rechecks_what_the_verification_artifact_says[verdict-FAIL]` — the
   paired profile digest was updated to bind an artifact that FAILS, and recovery accepted it;
3. same test `[route_independent-False]` — non-independent verification was accepted;
4. same test `[subject-some/other-model]` — wrong subject was accepted;
5. same test `[verifier-someone-else]` — mismatched verifier was accepted.

The passing controls were unchanged recovery, relabelling a verified snapshot as
`offline_fixture` in recovery, a forged admission rejected before transport at the
`execute_attempt` seam, and `require_paid_dispatch()` still raising. The `execute_attempt`
control only uses the already-tested admission seam and is not a reproduction of a live
send. `_transport` was replaced in the test with a sentinel, and there is no credential
or real network call.

## Repair applied (D063)

Changed only `src/provider_prices.py`:

- `fresh(observed, expires, *, require_current=True)` now applies its UTC-window,
  positive-duration and <=24h checks in both modes. The optional flag controls only
  whether the current clock must fall inside that original window.
- The validation body is now `_rebuild_snapshot(..., require_current)`; the public
  `validate_snapshot(...)` remains current-only. `_rebuild_snapshot` re-derives rate
  components, source fingerprints, route/price checks, the qualification profile and
  the verdict/subject/route-independence window rules from the snapshot's own bytes
  and original window.
- `verify_snapshot(snapshot, require_current=...)` rebuilds in both modes and requires
  exact equality with the supplied snapshot. `require_current=False` therefore relaxes
  only the `now inside window` rule (legitimate stale reconciliation); it no longer
  skips semantic checks. Malformed, out-of-range or naive windows still reject.

The strengthened test file also turns the old nominal stale control into a genuinely
expired snapshot: with a frozen clock it is created inside its original valid window,
then the clock returns to today. The existing/current `validate_snapshot` and default
`verify_snapshot` reject it as stale; `verify_snapshot(require_current=False)` accepts
the unchanged snapshot.

## Verification after the repair

- `uv run --no-sync pytest -q tests/test_verified_route_recovery_w3b2_prep.py` →
  **9 passed in 0.11 s** (the 5 former reds now refuse the tampered inputs; the 4
  original controls and the repaired stale positive control remain green).
- Post-fix relevant offline suite (the same eight files plus the new control file):
  **393 passed in 20.35 s**.
- Full offline suite: `uv run --no-sync pytest -q` → **1,188 passed in 137.49 s** (exit 0).

## Limits and next steps

This is an input-validation repair in the historical-evidence recovery path. It does
not establish a real `c8_verified` route, genuine current provider prices, real
transport admission, treatment separability, author rights, human annotation, or
empirical benefit. `require_paid_dispatch()` still refuses and no paid allowance was
released. `scripts/paid_attempt.py` still has a `--reconcile` caller of
`reconcile_attempt` without calling `require_paid_dispatch()`; that script was not
run, and its interaction with this repair was not exercised.

`studies/revision-v1.yaml`'s earlier comments saying W3b2 qualified nine real routes
are accurate history: the dissolved story-evaluation capsule's 2026-11-09 base passed
9/9, then expired on 2026-11-10 (23-hour freshness). The 2026-12-21 rebaseline did not
reflect that history. On 2026-12-24 a fresh DeepSeek-only base was re-qualified and
one bounded probe was sent; see `docs/w3b2-refresh-probe-2026-12-24.md`. No gate was
weakened and `require_paid_dispatch()` still refuses.

## Delivery (D064)

Branch `fix/w3b2-recovery-validation` from `origin/main` `492747f`; commit
`e581122249d94a8ba92dd9c25f3dc282cc3366c7` changed the four files above. It was pushed
and opened as PR [#6](https://github.com/clchinkc/story-bench/pull/6). Both GitHub
`offline-gate` jobs passed (`validate study manifests offline` and `regression tests
(offline)`, 9 s and 1 m 32 s), and the PR merged into `main` at
2026-12-24T11:28:09Z as `80835f20e8ddcba872c39a7b86bb746854880d25`.
`git ls-remote origin refs/heads/main` matched that merge commit at the time.
The remote `fix/w3b2-recovery-validation` branch remains at `e581122`. This is
history, not a substitute for checking the remote.
