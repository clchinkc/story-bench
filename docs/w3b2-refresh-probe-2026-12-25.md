# W3b2 refresh and one DeepSeek probe — 2026-12-25

> **Superseded, 2026-12-26.** The 2026-12-25 base expired at `2026-12-26T12:56:29Z`; the owner
> re-qualified DeepSeek 1017 only on a fresh base and sent one capped probe (R-981/R-982). See
> `docs/w3b2-refresh-probe-2026-12-26.md`. The 2026-12-25 record below is kept as history.

Status: after the owner's 2026-12-25 Traditional-Chinese answers (AskUserQuestion; vault rulings R-967/R-968), **one route**
(`deepseek/deepseek-v4.1-flash-1017`) was re-qualified on a fresh, independently reviewed base and
**exactly one** bounded provider probe was sent with a **US$0.01** ledger cap. This is route-level
qualification for one route and one probe; the other eight roster routes were not refreshed. The
previous base (`route-evidence-2026-12-24`) had expired at `2026-12-25T11:35:41Z`.

## What the owner chose (2026-12-25)

| Question | Answer |
|---|---|
| Gate 1 — W3b2 re-qualification | **A. Re-qualify DeepSeek 1017 only** (`c8_verified`; public bytes only) — R-967 |
| Gate 1 — probe budget | **B. Send one probe, cap US$0.01**; one request, no retry, no fallback — R-968 |
| Gate 3 — author rights | **B. Confirm the record and authorize redistribution** of the 36 owner-owned works |
| Gate 4 — human annotation | **A. Prepare batch-1 blind material offline; do not rate yet** |
| Gate 5 — pilot | **C. Conditional pilot authorization, cap US$150**, only after gates 1, 3 and 4 pass |
| Budget — leftovers | **C. Both named leftovers may be used for the later pilot** |

## Fresh base — route-evidence-2026-12-25 (public, unauthenticated)

- Fetched `2026-12-25T13:55:42Z` by `tools/snapshot_deepseek_1017.py` (the same fetches as the
  runbook's `snapshot_base.py`, limited to the one owner-selected model):

| payload | bytes | sha256 |
|---|---|---|
| `openrouter-models.json` | 983,633 | `c16c9198…90ad1c3c` |
| `endpoints-deepseek_deepseek-v4.1-flash-1017.json` | 67,074 | `aefe4f66…7708b31b` |
| `source-usage-accounting.html` | 641,502 | `4d9e4fcf…8d308afb` |
| `source-billing-faq.html` | 420,395 | `fcfded3e…3ed7abbf21` |

- The payload now lists **59 endpoints** (was 61), with `cloudflare` still present and still the
  owner's pin. Cloudflare declares no overrides: `prompt 7.5e-8`, `completion 3e-7`,
  `input_cache_read 3e-9` USD per token; `context_length 1,048,576`, `max_prompt_tokens null`,
  `max_completion_tokens 943,718` tokens. The record keeps the two unknown components (`request`,
  `input_cache_write`) as unknown, never zero.
- Record: observed_at `2026-12-25T13:56:29+00:00`, expires_at `2026-12-26T12:56:29+00:00` (23 h);
  claims digest `b5ac7e8b…0ca17eff`, raw (pre-attestation) sha `854e6602…af87f139`.
- Eight admission gates: **8/8 satisfied** (`fill_gates.py --check`: effort `max`, budget cited
  `main 800 / pilot 150` from the current study config).
- Independent C8 verifier (separate subagent `c8-verifier-1225`, not the producer): **PASS** at
  `2026-12-25T14:01:01Z`; C8.1–C8.6 all pass; findings none; 5 limits recorded; artifact sha
  `0c175659…35175b5`.
- Verified profile written by the runbook command (`build_verified_profiles.py --base … --write
  --assert-no-request-charge`): PASS, bounds 65,536 B input / 16,000 tokens output / 16,000
  reasoning, structural zero `cache_read_tokens`, `cache_write_tokens`, `request`; sha
  `1fa8ed07…2079eb54dc`.
- `validate_route_qualification.py` → **verdict qualified**, C0–C8 all pass, blockers [].
  `dispatch_gate.py --dry-run` → `records 1 qualified 1 profiles 1`, reservation 2.05 of main 800;
  the only refusal is the absent `AUTHORISE` token (a procedure, not permission).

## The one probe

- Attempt `deepseek_deepseek-v4.1-flash-1017:w3b2-probe-20261225-u0:A:10ade14e`; route
  `deepseek/deepseek-v4.1-flash-1017` (`c8_verified`), pin `cloudflare`; body 4,470 B; 8 gates.
- Pre-send quote **8,798 micros** (input 8,940 × 7.5e-8; output 27,000 × 3e-7; cache read 8,940 ×
  3e-9; other lines zero) — below the cap. Authorization token `PAID-PILOT-2026-12-25`; owner-decision
  evidence sha256 `bee55cac…09bce0605`; authorization id `owner-w3b2-probe-2026-12-25`.
- Fresh ledger `/private/tmp/w3b2-probe-run-20261225/ledger.sqlite3`: **cap 10,000 micros (US$0.01)**, 
  envelope `pilot` 10,000 micros. The pre-existing 12-24 US$1 ledger (remaining 999,555 micros) was
  left untouched; because its cap cannot be changed, the strict US$0.01 cap was enforced at a new
  ledger's immutable metadata. This is the implementation of the US$0.01 choice, not a reuse of the
  earlier US$1 ledger.
- Sent `2026-12-25T14:10:05.748Z`; one await; transport **HTTP 200**, `state RECONCILED`,
  transport calls = 1, no retry, no fallback; duration 10,684 ms; preflight live status 0, uptime
  100/100/100.
- Receipt `openrouter:gen-1798207806-InQDIX8dtW8vUaOBSfse`, model
  `deepseek/deepseek-v4.1-flash-20261017`, provider `openrouter/cloudflare`, outcome `completed`.
  Usage: input 901, output 907, reasoning 567, cache read 896, cache write 0; response 7,387 B.
- **Actual cost US$0.000275163 (276 micros)**; committed 276, reserved 0; ledger remaining
  **9,724 micros (US$0.009724)**; `dispatch_blocked: false`.
- Evidence: `/private/tmp/w3b2-probe-run-20261225/evidence/attempts/<attempt>/` (manifest,
  receipt, response, preflight, timing, transport) and the ledger; the fresh base is at
  `/private/tmp/w3b2-refresh-work-20261225/…/w3b2/route-evidence-2026-12-25`. These are temporary
  working paths, not published vault/repo evidence.

## Limits

One route only and one request only; the other eight routes are not refreshed; no causal or
generalisable claim; the fresh window expires `2026-12-26T12:56:29Z`. Gates 3–5 are recorded
separately in `docs/gates-3-5-status-2026-12-25.md`. No human rating and no paid study exist.