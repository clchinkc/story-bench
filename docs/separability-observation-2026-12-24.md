# Gate 2 — treatment separability: observation design and offline rehearsal (2026-12-24)

> **Update, 2026-12-24 late evening (D071):** the owner authorized one bounded
> observation (US$1 CLI-estimated cap). It was executed and reached accepted
> revision 2 through the seven basic tools only. Gate 2 is met for that one
> observation; see `docs/gate2-separability-observation-2026-12-24.md`. The
> design and rehearsal record below is unchanged from D070.

Status at D070: **design and offline rehearsal only.** No model-backed observation has
been made, no live model completed the matched task, and no separability claim is
published. The gate stays unmet until an observed result exists. The owner was
asked in Traditional Chinese and did not answer within 600 s; the no-spend default
was applied: prepare the observation and rehearse it without a call (D070).

## What the contract requires

`docs/environment-contract.md` § *Arm-B package and separability*: separability
becomes an observed result only when the matched task reaches a native accepted
transition through the basic MCP with the specialized namespace absent.

Already present (contract-level, not an observed result):

- `src/arm_b_package/manifest.json` is package `arm-b-v2`, verdict
  `SEPARABLE_BY_CONTRACT`: 25 derivation entries, none with
  `capabilityDelta.removesMatchedTaskStep`; instruction sha256
  `6b23fbafa12fd8baa041a77edf86905743216e2b1c74580cd2f5eff81a752568`.
- `tests/test_authority_boundary.py::test_arm_b_completes_matched_task_through_basic_mcp`
  passes: a scripted proposer drives GROUND → genesis → FRAME → OWNER WAVE → REALIZE →
  PROVE → RESUME → OWNER WAVE → RECONCILE → ADVANCE over the stdio basic MCP and
  persists the native record chain at revision 2; `nc.*` tools are absent and an
  always-refusing boundary is a red control.
- `tests/test_treatment_isolation.py`: 25 passed; the package's isolation and derivation
  checks pass.

Missing: the same matched task driven by a **live model**. The scripted proposer is not
an observed result.

## Host fixture (this round, offline)

`scripts/separability_observation.py` adds the host side without making a model call:

- `prepare(workdir)` builds a fresh disposable arm-B episode: the authorized source
  snapshot (plan/source.md, story/model.json, sources/brief.md), `arm: B`,
  `specialized: false`, the W2c entitlement, `w2c-config.json`, the
  `claude --mcp-config` document, a host owner-wave store holding the pre-issued
  genesis wave (request_id `req-genesis`, revision 0), and `prompt-round-0.txt` =
  the arm-b-v2 instruction packet plus the matched task.
- `issue_answer(workdir)` is the labelled simulated-author fixture: it finds the one
  unanswered pending request in the workspace state, writes exactly one `apply`
  owner wave for it via `OwnerWaveAuthority(store_dir=…)` (the protected MCP server is
  a different process and consumes the same file-backed store), and appends the
  answer to `waves-ledger.jsonl`. The cooperative engine never clears answered
  `pending` entries, so the ledger is what identifies the unanswered request.
- `rehearse(workdir)` drives the matched task over the real stdio protected MCP with
  the scripted proposer through that same `issue_answer` seam and asserts the
  accepted revision 2, the record chain and the seven-tool basic inventory.

## The bounded observation a later owner authorization would unlock

1. `uv run --no-sync python scripts/separability_observation.py prepare --workdir <new>`.
2. Launch Claude Code CLI 2.1.318 with the G1 flags (`-p --tools "" --setting-sources ""
   --strict-mcp-config --mcp-config <mcp-config.json> --model deepseek-flash
   --allowedTools mcp__story-bench-protected-mcp__* --max-budget-usd <cap>
   --output-format json`) against the DeepSeek official Anthropic-compatible endpoint
   (the D051 harness). The genesis owner wave is in the prompt.
3. When the model stops on a pending owner request, the host runs `issue_answer` and
   resumes the same session with the wave id it got. Pass criteria: a native accepted
   transition at revision 2, persisted requests/candidate/evaluation/reconcile records,
   accepted `stories/scene-01.md`, and a `tools/list` that names exactly the seven
   basic tools with no `nc.*`.
4. One observation, no retry. If it does not accept, that is a negative observation; the
   gate remains unmet and no separability claim is made.

Limits: the live `--resume` multi-turn wiring and the DeepSeek official API cost of a
full matched episode have not been exercised here (offline only). Any live observation
needs a fresh Traditional-Chinese owner question naming the cap and its route.

**Executed 2026-12-24 (D071):** after the owner's US$1 authorization the observation
ran exactly this protocol and reached accepted revision 2. See
`docs/gate2-separability-observation-2026-12-24.md` and
`scripts/separability_observation_live.py`.

## Offline rehearsal result

- `uv run --no-sync pytest -q tests/test_separability_observation.py` → **3 passed**.
- The rehearsal reached **accepted revision 2**: tools == the seven basic `workspace.*`
  names (no `nc.*`); chain requests 2, candidate 1, evaluation 1, reconcile 1, accepted 1;
  accepted file text `Scene one text.`; two host waves (frame and result).
- No network, credential, model call or spend. The gate is still unmet.
