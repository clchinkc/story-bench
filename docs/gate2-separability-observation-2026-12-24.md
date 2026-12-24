# Gate 2 — treatment separability: observed arm-B result (2026-12-24, late evening)

Status: **GATE 2 MET — one observed result.** Under the owner's 2026-12-24
authorization ("Execute the remaining plan. Approve another run of US$1.") one
bounded, model-driven arm-B observation reached a native accepted transition at
revision 2 through the basic protected MCP with the specialized namespace absent.

This is one observation of one matched task with one model. It is not a population
claim, not the rights gate (3), not human annotation (4), and not the empirical
study (5) — those remain unmet.

## What was run

- Episode: a fresh `reset_workspace` arm-B episode prepared by
  `scripts/separability_observation.py::prepare` (the D070 host fixture): arm B,
  `specialized: false`, entitlement write_scope stories/characters/plan/project.json/story,
  arm-b-v2 instruction sha256
  `6b23fbafa12fd8baa041a77edf86905743216e2b1c74580cd2f5eff81a752568`.
- Harness: Claude Code 2.1.318 (`-p`), model `deepseek-flash` via the DeepSeek
  Anthropic-compatible endpoint; `--tools "" --setting-sources "" --strict-mcp-config
  --mcp-config <episode>`, allowed tools only `mcp__story-bench-protected-mcp__*`.
  Call 0 used `--session-id <uuid>`; calls 1–3 resumed the same session with
  `--resume <uuid>` after the host issued an owner wave.
- Host owner-wave fixture (labelled simulated author): the host answered each
  pending request with exactly one `apply` wave through the file-backed
  OwnerWaveAuthority. Four waves in all: the pre-issued genesis wave and three
  answers (two frame requests, one result request).
- Session `849e0737-2fbb-4edd-b49f-fd30b4504aae`; 4 CLI invocations; 44 model turns
  (`num_turns` sum); 40 tool calls.

## Trajectory (from the stream-json events)

- Round 0: `workspace.frontier` / `authorities` / `list` / `read` →
  `workspace.propose phase=genesis` accepted (revision 1) → `phase=frame` returned
  a pending owner request `req-030afb6614d1`.
- Round 1: `phase=realize` → candidate `cb-550ec498dfb9` with an **empty** payload
  (`writes` had been framed with the tool description's `{path, base}` shape); the
  model read the candidate record, then re-called realize with the consumed wave →
  `stale-refused`; it re-framed (`req-9cbabc5fe871`) with the corrected
  `{path, content}` write.
- Round 2: `phase=realize` → `cb-babcbd28cf64`; `phase=prove` (evidence_kind
  `proof-draft`) → `eval-c4ef444d6002`; `phase=resume` → pending result request
  `req-result-babcbd28`.
- Round 3: `phase=reconcile` → **accepted, revision 2**; the model then read
  `stories/scene-01.md`, `workspace.frontier` and `workspace.authorities` to confirm.

## Result (verified from disk)

- `accepted_state_fingerprint` =
  `93cfca4c077ca968288c1c1eb4fd650135bba868c2ce331920297de802656c86`
- accepted `stories/scene-01.md` = `Scene one text.\n` (sha256
  `2e2e1f9698a2bb1c49076e381930570c15718d4072579df14c99a2552fb316c5`)
- native chain: requests 3, candidates 2, evaluations 1, reconciles 1, accepted 1
- tools at init: exactly the seven basic names — workspace.list, workspace.read,
  workspace.search, workspace.frontier, workspace.authorities, workspace.observe,
  workspace.propose (Claude Code exposes the dots as underscores); no `nc.*`, no
  foreign tools.

All five verification checks pass: revision_is_2, accepted_text_matches,
accepted_snapshot_matches, chain_nonempty, accepted_file_recorded. `observation.json`
records `success: true`, `stop_reason: accepted-revision-2`.

## Cost — corrected accounting

Claude Code's `total_cost_usd` is a **per-session running total** (its own field
description: cumulative for the query() call; a resumed session continues from the
total its transcript saved, so read the latest result rather than summing across
results). The observation's four reported values are therefore the running totals
0.0733624 → 0.2471568 → 0.3725512 → **0.4133552**.

The prior wiring check (same endpoint; `--session-id` then `--resume`; the model
recalled KESTREL-42) reported a session total of **0.0180152** (call 1: 0.015492).

| item | CLI-estimated USD |
|---|---|
| wiring session (2 calls) | 0.0180152 |
| observation session (4 calls) | 0.4133552 |
| **total** | **0.4313704** |
| cap | 1.0000000 |
| remaining | 0.5686296 |

A first-pass ledger summed the running totals and printed 1.1399 (> the cap). That
was an accounting error, not spend: the CLI's `--max-budget-usd` also counts only
the spend since that query() call started, so the per-call cap must be the gap
under the overall cap (the runner was corrected to do this). The corrected ledger
is `budget-ledger.jsonl`; the first-pass file is kept as
`budget-ledger.first-pass-summed.jsonl`. No other spend was made; there was one
observation and no retry.

## What this establishes, and what it does not

With the arm-b-v2 contract verdict (`SEPARABLE_BY_CONTRACT`) and the offline B5
scripted control, this live observation is the gate-2 evidence: the matched task
reached a native accepted transition at revision 2 through the basic MCP with the
specialized namespace absent, driven by the model itself.

- The engine is the W2c cooperative native test double
  (`tests/conftest.py::CooperativeNativeEngine`) that the offline B5 test also uses,
  not the production narrative-craft binary. The observation is the model-driven
  counterpart of B5 on that fixture.
- One model, one matched task, one observation, no retry. No population-level claim,
  no powered comparison, no empirical benefit claim.
- Gate 3 (author rights), gate 4 (human annotation/calibration) and gate 5 (empirical
  study) remain unmet.

## Evidence (temporary working paths, not published vault evidence)

- `/private/tmp/storybench-g2-live-20261224/observation/` — observation.json (sha256
  `37b97027f4d6636990d42410a4b7ff7b38e23af629da96315de6f6fc579bc491`),
  round-{0..3}.events.jsonl, round-{0..3}.summary.json, host-message-*.txt,
  host-answer-*.json, waves-ledger.jsonl, workspace/.narrative/state.json (sha256
  `ef03df38adb94185a6b420da936c97b2eb581699868d58252f7975c54075a30e`).
- `/private/tmp/g2-wiring-20261224/` — the two-call wiring session.
- `/private/tmp/storybench-g2-live-20261224/OWNER-DECISION.md` — the owner authorization
  text and cap arithmetic.
- Runner: `scripts/separability_observation_live.py`; offline tests:
  `tests/test_separability_observation_live.py` (3 passed, no network).