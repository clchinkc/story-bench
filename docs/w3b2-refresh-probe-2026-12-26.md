# W3b2 refresh and one DeepSeek probe — 2026-12-26

Status: after the owner's 2026-12-26 Traditional-Chinese answers (R-981/R-982), **one route**
(`deepseek/deepseek-v4.1-flash-1017`) was re-qualified on a fresh, independently reviewed base and
**exactly one** bounded provider probe was sent with a **US$0.01** ledger cap. This is route-level
qualification for one route and one probe; the other eight roster routes were not refreshed. The
previous base (`route-evidence-2026-12-25`) had expired at `2026-12-26T12:56:29Z`.

## What the owner chose (2026-12-26)

| Question | Answer |
|---|---|
| Gate 4 — annotation target | **A. Rate the prepared classic-packet batch 1 (24 groups / 36 rows; 5 delayed repeats)** — R-980 |
| Gate 1 — W3b2 re-qualification scope | **B. Re-qualify DeepSeek 1017 only** (public bytes only) — R-981 |
| Gate 1 — paid transport probe | **B. Only DeepSeek 1017, one probe, cap US$0.01** — R-982 |
| Gate 5 — empirical pilot scope | **B. Only a reduced pilot on DeepSeek 1017** — R-983 |

R-980 reopened the 36 classic-packet batch-1 rows as the annotation target (superseding D012R-R4
only as target). R-983 chose a reduced DeepSeek-only pilot, not the frozen 9-route `pilot_run`
design; a reduced design must be declared explicitly before any dispatch. Nothing has been
dispatched under R-983. See `docs/gates-3-5-status-2026-12-26.md`.

## Fresh base — route-evidence-2026-12-26 (public, unauthenticated)

- Fetched `2026-12-26T02:37:28Z` by `tools/snapshot_deepseek_1017.py` (same fetches as the
  runbook's `snapshot_base.py`, limited to the one owner-selected model):

| payload | bytes | sha256 |
|---|---|---|
| `openrouter-models.json` | 985,839 | `90c04f2e609efe00a04d0e277114f39e7b696798996bb9d1da9b32f309ff219d` |
| `endpoints-deepseek_deepseek-v4.1-flash-1017.json` | 64,813 | `1946a3d309f922c60efc421943847d572d41cfc8a19531385a20e32e9f7a6e74` |
| `source-usage-accounting.html` | 641,502 | `4e0f2c5165207d4203f2d40c9dc124d1c3cbfa3e5e1cd3ff1e68d1dc3f388090` |
| `source-billing-faq.html` | 420,395 | `e6b88ea033a47a1df4e33c4ceefcfe6a18f2728fb8cd77fbdd922ee200b44689` |

- The endpoint payload now lists **57 endpoints** (was 59), with `cloudflare` still present and
  still the owner pin. Cloudflare declares `prompt 7.5e-8`, `completion 3e-7`,
  `input_cache_read 3e-9` USD per token, `discount 0` and no `overrides` key; `context_length`
  1,048,576, `max_prompt_tokens null`, `max_completion_tokens` 943,718 tokens. The catalog gives a
  different reference price (prompt 4e-8, cache read 1.11e-8); the record says the pinned
  endpoint's base rate governs billing and the catalog is reference only. The two unknown
  components (`request`, `input_cache_write`) stay unknown, never zero.
- Record: observed_at `2026-12-26T02:37:57+00:00`, expires_at `2026-12-27T01:37:57+00:00` (23 h);
  claims digest `a0f1d40bc32aa618ae041a862ce7d2423a1764ae49e0b463b2d39527fe86bda0`; raw record
  before attestation `f590401bfa9eacd6c4720d71147a7357eeeded387dc7dbdc1dbc18a2f6af5b0f`; raw after
  attestation `3fcf3f2c485a76af09df6816d6a1288e9257691aea2d5fa514a5b8e545656f0c`.
- Eight admission gates: **8/8 satisfied** (`fill_gates.py` with the current study input: effort
  `max`, budget cited `main 800 / pilot 150`).
- Independent C8 verifier (separate subagent `c8-verifier-1226`, not the producer): **PASS** at
  `2026-12-26T02:41:28Z`; C8.1–C8.6 all pass; findings none (`[]`); 8 limits recorded; artifact
  sha256 `425faef99271a811dd9f52d0acba923b879e6fdb468f356e591f3ae3a9a48e3e`.
- Verified profile written by the runbook command (`build_verified_profiles.py --base … --write
  --assert-no-request-charge`): PASS, bounds 65,536 B input / 16,000 tokens output / 16,000
  reasoning, structural zero `cache_read_tokens`, `cache_write_tokens`, `request`; profile sha256
  `9a6c3fcdde93e763b72aba132cc079c5a29d041849fd36dec12671a142d7990a`; index sha256
  `dbcdb213dc7be05367f7c02d0d0e49614529cba5e9855c9aee1fbd36ffef1840`.
- `validate_route_qualification.py` → **verdict qualified**, C0–C8 all pass, blockers [].
  `dispatch_gate.py --dry-run` (from the base dir) → `records 1 qualified 1 profiles 1`,
  reservation 2.05 of main 800 (expected spend 0.69); the only refusal is the absent `AUTHORISE`
  token (a procedure, not permission).

## The one probe

- Attempt `deepseek_deepseek-v4.1-flash-1017:w3b2-probe-20261226-u0:A:06b8bb22`; route
  `deepseek/deepseek-v4.1-flash-1017` (`c8_verified`), pin `cloudflare`; body 4,470 B; 8 gates
  satisfied. Preflight live status 0, uptime 100/100/100.
- Pre-send quote **8,798 micros** (input 8,940 × 7.5e-8; output 27,000 × 3e-7; cache read 8,940 ×
  3e-9; other lines zero) — below the cap. Authorization token `PAID-PILOT-2026-12-26`; owner-decision
  evidence sha256 `2e3f5c845fa40e57b89ab2de8cc4b8a90cd6199c7e1294b04db3b690fc14366a`;
  authorization id `owner-w3b2-probe-2026-12-26`.
- Fresh ledger `/private/tmp/w3b2-probe-run-20261226/ledger.sqlite3`: **cap 10,000 micros
  (US$0.01)**, envelope `pilot` 10,000 micros, `repair` 0. Pre-existing ledgers were left
  untouched: the 2026-12-25 ledger (remaining 9,724 micros) and the 12-24 US$1 ledger (remaining
  999,555 micros).
- Sent `2026-12-26T02:42:22.740801+00:00`; one await; transport **HTTP 200**, `state RECONCILED`,
  transport calls = 1, no retry, no fallback; duration 13,068 ms.
- Receipt `openrouter:gen-1798252943-TeOzpJHGS9z6MnV27lF1`, recorded at
  `2026-12-26T02:42:35.830511+00:00`; model `deepseek/deepseek-v4.1-flash-20261017`, provider
  `openrouter/cloudflare`, outcome `completed`. Usage: input 901, output 1414, reasoning 1183,
  cache read 896, cache write 0; response.bin 12,346 B.
- **Actual cost US$0.000427263 (428 micros)**; committed 428, reserved 0; ledger remaining
  **9,572 micros (US$0.009572)**; `dispatch_blocked: false`. This round's leftover is not named by
  R-972 (which named the 2026-12-25 gate-2 and probe leftovers) and is not released for reuse.
- Evidence: `/private/tmp/w3b2-probe-run-20261226/evidence/attempts/<attempt>/` (manifest, receipt,
  response, preflight, timing, transport) and the ledger; the fresh base is at
  `/private/tmp/w3b2-refresh-work-20261226/…/w3b2/route-evidence-2026-12-26`. These are temporary
  working paths, not published vault/repo evidence.

## Verifier limits kept

- No standalone "no overrides" sentence in price_provenance; absence derived from the retained
  payload and the bounds fields.
- Payload pricing carries `discount: 0`, not discussed; at zero it changes no rate.
- `default` is the study's declared tier; no live request confirmed billed tier or provider enforcement.
- Freshness and identity tested only against locally retained bytes; no network fetch by the verifier.
- Out-of-scope record assertions (guard acceptance, admission gates, attestation, billing
  finality, transport admission, spend) were not independently re-executed.
- Unknown components remain conservative unknowns; absence from pricing is not proof a provider can
  never bill them.

## Limits

One route only and one request only; the other eight routes are not refreshed; no causal or
generalisable claim; the fresh window expires `2026-12-27T01:37:57Z`. Gates 3–5 are recorded
separately in `docs/gates-3-5-status-2026-12-26.md`. No human rating and no paid study exist.
