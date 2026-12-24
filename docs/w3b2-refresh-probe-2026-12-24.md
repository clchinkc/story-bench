# W3b2 refresh and one DeepSeek probe — 2026-12-24 (late evening)

Status: one route (`deepseek/deepseek-v4.1-flash-1017`) passed the W3b2 validators on a
fresh, independently reviewed base, and exactly one authorised provider probe was
sent. This is route-level evidence and one probe, not a rerun of the W6 study and
not a claim about the other eight routes or about human/empirical gates.

## Correction: the 2026-11-09 qualification was real

The earlier statements here that W3b2 had never qualified — and that the
`studies/revision-v1.yaml` comments claiming nine qualified routes conflicted with
the record — were wrong. The dissolved `2026-09-21-story-evaluation-plan-consolidation`
capsule (recoverable from vault git history before the 2026-12-14 deletion) records
in its 2026-11-09 `06-VALIDATION.md`: route qualification PASS, nine of nine routes,
all six C0–C8 checks, 9/9 C8 attestations, profiles revalidating `c8_verified`, and
all four dispatch gates passing on `route-evidence-2026-11-09`. It also records the
completed paired study: 176 collected / 174 assessed, paired lift +0.0143, interval
−0.0986…+0.1244, `benefit_status: not_met`, ledger committed US$24.1046.

Restoring that base's 51 files to `/tmp` and revalidating all nine records with the
current `provider_prices` recovery path gives **9/9 `c8_verified`**. The current
clock path rejects them only as stale: the base's 23-hour window ended 2026-11-10.
The qualification therefore expired; it was not imaginary. The 2026-12-21 rebaseline
did not reflect this history. A fresh base is still required for any new send.

## Owner authorisation for this probe (D067)

After a fresh Traditional-Chinese question, the owner chose a bounded real provider
probe, then fixed: **US$1 total cap, one request only, no automatic retry, no
fallback; route limited to DeepSeek V4.1 Flash 1017; no gate relaxation — complete
genuine W3b2 qualification first and use the formal paid path only then.**

## Fresh DeepSeek-only qualification (D068)

- Public unauthenticated GETs on 2026-12-24, no credential, no model call, no
  spend: OpenRouter catalog (986,944 B, sha256 `93628311…39c208`), DeepSeek 1017
  endpoint payload (68,621 B, sha256 `89239efc…99ba69`), usage-accounting and
  billing-FAQ HTML. Snapshot window: `2026-12-24T12:35:41+00:00` →
  `2026-12-25T11:35:41+00:00`.
- Refreshed record (`records/deepseek_deepseek-v4.1-flash-1017.json`), claims digest
  `364a2738971b55021747e55790796b8dfcca25bac97a344f919fc60645b5f342`; pin
  `cloudflare`; prices prompt 7.5e-8 / completion 3e-7 / cache read 3e-9 USD per
  token; bounds 1,048,576 input and 943,718 output tokens; two unknown components
  recorded as unknown, not zero.
- A separate verifier agent that did not produce the record reviewed the C8 brief
  (not the producer): **PASS** on all six C8 checks, 0 findings; artifact
  `verification/deepseek-v4.1-flash-1017.json` (sha256 `dcd2bc79…e58e32`) at
  `verified_at` 2026-12-24T12:37:55Z with `verifier: route-independent`,
  `route_independent: true`. It noted 10 limits, including that
  `route-evidence.json` entries were stale (42 tags, old pin); that metadata was
  corrected to the 61 current tags and `cloudflare`, record unchanged. The fresh
  `c8_verified` profile is `verified/deepseek_deepseek-v4.1-flash-1017.profile.json`
  (sha256 `4321a475…31d95d6`).
- Eight admission gates: satisfied 8/8, derived from the current study config
  (`allocations_2026_11_07_overshoot`, main 800 / pilot 150).
  `dispatch_gate.py --dry-run` then reported `records 1  qualified 1  profiles 1`
  with only `AUTHORISE no token supplied` as a refusal. This dry-run reads the
  accepted W3b2 validator; it was not used to send (it would dispatch the full pilot).
  `require_paid_dispatch()` was not changed or called as a bypass.

## The one probe and its result (D069)

`scripts/paid_attempt.py` was used with the formal `c8_verified` admission path
against a new ledger whose cap is **1,000,000 micros (US$1)** and whose pilot
envelope is 1,000,000 micros. Its authorization evidence hash is
`1740382f1881a68c10bf1fa16771154957658a389349b1db4f94fe12665ffd07`. Pre-send quote:
8,798 micros reserved (US$0.008798), computed line-by-line upward from 8,940 input,
27,000 output, 8,940 cache-read units; all other lines zero.

- Attempt: `deepseek_deepseek-v4.1-flash-1017:w3b2-probe-u0:A:f4c9367b`
  (task beat_interpolation_001, condition A, unit w3b2-probe-u0; effort tokens:3000;
  body 4,470 B; deadline 600 s; 8 gates; `c8_verified`).
- One await: transport 200, `state RECONCILED`, transport calls = 1, no retry.
  Response: 10,678 B, model `deepseek/deepseek-v4.1-flash-1017`, provider
  Cloudflare, `finish_reason: stop`, 1,728 content characters.
- Usage: input 901, output 1,258, reasoning 977, cache read/write 0; provider cost
  0.000444975 USD; ledger committed **445 micros = US$0.000445**, reserved after
  reconciliation 0, ledger remaining 999,555 micros. Ledger `dispatch_blocked: false`.

Evidence lives at `/private/tmp/w3b2-refresh-work/…/route-evidence-2026-12-24`
(2.3 MB with tools) and `/private/tmp/w3b2-probe-run-20261224-2` (ledger + attempt
evidence). They are temporary working paths, not published vault/repo evidence.

## Limits

One request only and one route only; no causal or generalisable claim and no new
nine-route rotation. The old study's `not_met` result stands. Other eight routes are
not refreshed. Snapshot and C8 PASS expire 2026-12-25T11:35:41Z. Treatment
separability, author rights, human annotation and empirical gates remain unmet;
`require_paid_dispatch()` still refuses its legacy callers. The `paid_attempt.py`
rehearsal sibling found a separate effort-label mismatch in `rehearse_attempt.py`
(uses declared effort rather than the capped `tokens:` encoding); the paid path
itself passed validation and ran.
