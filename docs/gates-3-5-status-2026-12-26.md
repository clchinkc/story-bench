# Gates 3–5 after the owner's 2026-12-26 decisions — status and evidence

Owner rulings came through the Traditional-Chinese question tool on **2026-12-26** (four answers
at once: R-980, R-981, R-982, R-983). This note records what changed and what is still missing.
Gates are still NOT all met: gate 3 is met; gate 4 is still **unmet (0 human labels)** — the
owner chose the classic-packet batch 1 as the target but the two rating asks in this round yielded
no rating; gate 5 is **not started** — the owner chose a reduced DeepSeek-1017-only pilot, and
R-971 still conditions any dispatch on gates 1, 3 and 4 passing.

## Owner answers (2026-12-26)

| # | Question | Answer |
|---|---|---|
| 1 | Gate 4 — annotation target | **A. Rate the prepared classic-packet batch 1** (24 groups / 36 rows; 5 delayed repeats) — R-980 |
| 2 | Gate 1 — W3b2 re-qualification scope | **B. Re-qualify DeepSeek 1017 only** — R-981 |
| 3 | Gate 1 — paid transport probe | **B. Only DeepSeek 1017, one probe, cap US$0.01** — R-982 |
| 4 | Gate 5 — empirical pilot scope | **B. Only a reduced pilot on DeepSeek 1017** — R-983 |

R-980 supersedes D012R-R4 **only as the annotation target**: the 36 classic-packet batch-1 rows
open for owner rating again. R-983 departs from the frozen 9-route `pilot_run` design, so a
reduced DeepSeek-1017-only design must be declared explicitly before any dispatch — evaluated
offline in `docs/pilot-protocol-draft-2026-12-25.md` (2026-12-26 update). The earlier owner
conditions (R-970, R-971, R-972) still stand.

## Gate 1 — W3b2: re-qualified 2026-12-26 for DeepSeek 1017 only

- **R-981 (B): DeepSeek 1017 only**, public unauthenticated bytes; no credential, no model call, no
  spend. Other eight roster routes not refreshed. **R-982 (B): one probe only, cap US$0.01.**
- Fresh base `route-evidence-2026-12-26`: fetched `2026-12-26T02:37:28Z`; catalog 985,839 B sha
  `90c04f2e…ff219d`; endpoints 64,813 B sha `1946a3d3…9f7a6e74`; usage-accounting 641,502 B
  `4e0f2c51…f388090`; billing-faq 420,395 B `e6b88ea0…00b44689`. Endpoint payload now lists
  **57 endpoints** (was 59); `cloudflare` remains present and pinned. Cloudflare rates unchanged:
  prompt 7.5e-8, completion 3e-7, cache_read 3e-9 USD/token; bounds context 1,048,576 /
  max_completion_tokens 943,718 / max_prompt_tokens null; catalog reference price differs and does
  not govern billing.
- Record observed_at `2026-12-26T02:37:57+00:00`, expires_at `2026-12-27T01:37:57+00:00`; claims
  digest `a0f1d40b…e86bda0`; 8/8 admission gates satisfied; independent C8 verifier subagent
  `c8-verifier-1226` **PASS** at `2026-12-26T02:41:28Z` (C8.1–C8.6 pass, findings [], 8 limits);
  profile sha `9a6c3fcd…d7990a`; `validate_route_qualification.py` → **verdict qualified**, C0–C8
  pass, blockers []; `dispatch_gate.py --dry-run` → 1 record qualified, 1 profile, reservation 2.05
  of main 800; only refusal absent AUTHORISE token.
- One probe (R-982): attempt
  `deepseek_deepseek-v4.1-flash-1017:w3b2-probe-20261226-u0:A:06b8bb22`; pre-send quote **8,798
  micros** of a fresh **10,000-micro (US$0.01)** ledger; sent `2026-12-26T02:42:22.740801+00:00`;
  HTTP 200, **state RECONCILED**, transport calls 1, no retry, no fallback, duration 13,068 ms;
  receipt `openrouter:gen-1798252943-TeOzpJHGS9z6MnV27lF1`; provider `openrouter/cloudflare`;
  outcome completed; usage input 901 / output 1414 / reasoning 1183 / cache read 896 / cache
  write 0; **actual US$0.000427263 (428 micros)**; committed 428, reserved 0, remaining
  **9,572 micros (US$0.009572)**, `dispatch_blocked: false`. The 12-25 probe ledger (9,724
  micros) and 12-24 US$1 ledger (999,555 micros) were left untouched.
- This round's 9,572 micros is **not** named by R-972 (which named the gate-2 leftover
  US$0.5686296 and the 2026-12-25 probe leftover US$0.009724) and is not released for reuse.
- Details: `docs/w3b2-refresh-probe-2026-12-26.md`. Window expires `2026-12-27T01:37:57Z`; other
  eight roster routes remain unrefreshed and unusable. Evidence is in session-local `/private/tmp/`
  paths (not committed).

## Gate 3 — author rights: MET (2026-12-25, unchanged)

- `scripts/gate_status_report.py --offline` still reports `met — owner rights decision recorded
  2026-12-25 (confirms the record; redistribution authorized)`; 1,550 records, 0 unresolved refs,
  0 status mismatches, 0 required-field gaps, 0 redistribution-not-addressed, **36** owner-owned
  records authorized, 1,514 public-domain unchanged. No rights record was edited on 2026-12-26.

## Gate 4 — human annotation / calibration: UNMET (0 labels)

- **Owner answer R-980 (A)**: rate the prepared classic-packet batch 1 (24 groups / 36 rows:
  en 12, zh-Hant 12, zh-Hans 12; 5 delayed blinded repeats; about 405k characters).**
- Material prepared offline outside the repo by `scripts/prepare_annotation_batch1.py`:
  `/private/tmp/w4-annotation-batch1-20261225/` — `intake-sheet.md` (all cells blank), 36 `pkt-*.txt`,
  `batch-1-manifest.json`, `delayed-repeat-schedule.json`. Every payload was sha256-checked against
  manifest contentDigest and packet sourceDigest; `tests/test_prepare_annotation_batch1.py`: 5 passed.
- Two rating asks were put to the owner in this round, both through the Traditional-Chinese
  question tool:
  1. Row `pkt-56aead17256b` (en, 7,215 B) with the full text and label/confidence/note questions →
     the tool timed out after 600 s with no answer.
  2. Four short rows in one call — `pkt-df6b71a61348` (zh-Hant, 340 B), `pkt-5769b509cefd`
     (zh-Hans, 340 B), `pkt-c306aa7c6c96` (zh-Hant, 388 B), `pkt-4bb78cec1271` (zh-Hans, 388 B) →
     all four returned an **empty selection (skipped)**, i.e. no verdict was given. An empty
     selection is not a rating and was not recorded as one.
- Therefore **0 labels, 0 ratings** were written; all 1,550 blind packets keep label/confidence
  null; the other 32 rows were never put. Only the owner rates; the gate stays **unmet**. The
  owner can resume the prepared batch when ready.
- Vocabulary unchanged (owner decision 2026-09-27, D012R-R4): label sound / flawed / unusable;
  confidence low / medium / high; cannot_assess recorded per row; note optional.

## Gate 5 — empirical study: NOT STARTED

- **Owner answer R-983 (B)**: only a reduced pilot on **DeepSeek 1017** (one route), instead of
  the frozen 9-route `pilot_run` design. R-971 still stands: pilot authorization cap US$150 applies
  only after gates 1 (fresh W3b2 qualification), 3 and 4 pass, with a conservative pre-dispatch
  quote and ledger reservation. **Gate 4 is unmet (0 labels), so nothing was dispatched under
  R-983; no ledger was opened for it; no sample size was frozen; no empirical benefit claim exists.**
- Offline preparation only: `assignment_builder.py --design pilot_run` over the new base was
  evaluated — the frozen `pilot_run` block yields 432 arm-runs (9 routes × 2 arms × 24 units per
  model). Filtered to one model it is **48 arm-runs** (24 units × 2 arms A/D; 6 families —
  beat_interpolation, beat_revision, constrained_continuation, multi_beat_synthesis,
  theory_conversion, critique_improvement; 3 locales × 2 clusters × 4 units; digest `dace6e38…`),
  built at `/private/tmp/pilot-assignment-deepseek-1226.json` from the new base. This is an offline
  materialisation of the frozen design restricted to one route — **not** a declaration of a
  reduced design; any reduced design (units, families, budget, judge/confounder handling) must be
  declared prospectively and expressly before a dispatch. critique_improvement rows (8 of 48) are
  the multi-call episode whose runner history is recorded in the study: they are deferred in the
  frozen pilot and must be excluded or separately declared. `pilot_run.py --dry-run` exists but
  **was not run in this round**; no paid attempt was made.
- The 2026-12-25 leftovers named by R-972 (gate-2 US$0.5686296; 2026-12-25 probe US$0.009724) may
  be used only for that later pilot and under the same conditions.

## Budget left on the table (all untouched, none spent this round except 428 micros)

- Gate-2 observation: remaining US$0.5686296.
- W3b2 probe 2026-12-25 ledger: remaining **9,724 micros** (US$0.009724).
- W3b2 probe 2026-12-26 ledger (this round): cap US$0.01, committed 428 micros, remaining
  **9,572 micros** (US$0.009572) — not named by R-972; not released for reuse.
- 12-24 US$1 probe ledger: remaining 999,555 micros; untouched.

## Still unmet / next

- Gate 4 needs the owner's own ratings of the classic-packet batch 1 (0 labels; material ready
  offline). Nothing else in this round can move it.
- Gate 5 stays not started; gate 1's qualification window expires `2026-12-27T01:37:57Z`; gate 4
  blocks any pilot regardless of the window.
