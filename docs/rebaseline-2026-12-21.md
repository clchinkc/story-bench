# Round-3 instrument changes and required re-baseline (2026-12-21)

Owner decisions for the claude-api scan round 3 selected these story-bench
changes. They are measurement-protocol changes, not silently compatible fixes:
every result produced before 2026-12-21 is a historical baseline under the old
instruments and must not be pooled with new runs. No historical result file,
dataset task or evidence artifact was edited.

## What changed

- **Treatment package v2.** `src/arm_b_package/v2/SKILL.md` fixes audit findings
  1 and 2: ADVANCE names `workspace.observe {revision}` and
  `workspace.frontier {}` (there is no advance phase), and each
  `workspace.propose` phase names its required fields from
  `authority_boundary.REQUIRED_FIELDS` / `WAVE_PHASES`. The v1 bytes are
  untouched. `manifest.json` is `arm-b-v2` with instruction file
  `v2/SKILL.md` and the v2 digest; config and B/D arm flags now reference
  `arm-b-v2`.
- **MCP tool descriptions.** All twelve `tools/list` entries now carry contract
  descriptions (seven basic tools uniformly across A/B/C/D; five specialized
  tools in C/D only). They are part of `basic_inventory`, so the tool-manifest
  digest changes for every arm and must be re-emitted from the code rather than
  copied from a pre-change record.
- **Model snapshot re-pin.** `config/arms.yaml` moves from
  `claude-sonnet-4-5@frozen-2026-09` (retired on Anthropic-operated platforms
  2026-11-30) to `claude-sonnet-5-5@frozen-2026-12`, matching
  `config/study-roster-candidates.yaml` (`claude-sonnet-5-5`) and the
  current Claude model reference. Legacy Claude IDs in `config/models.yaml`,
  generator/evaluator/assessor defaults and the episode fixture were updated to
  the current 5.5 family (`anthropic/claude-opus-5.5`,
  `anthropic/claude-sonnet-5.5`, `anthropic/claude-haiku-5.5`). Old runs
  on `claude-sonnet-4-5` or retired legacy IDs are not comparable with a new
  baseline.
- **Frozen JSON instruments (finding 8).** The standard evaluator, agentic
  evaluator and prose judge no longer end their prompts with "Respond/Reply with
  JSON only" forcing. They declare a JSON schema for the response, send an
  OpenAI-style `response_format` (`json_schema`, strict) where that request
  path supports it, and validate the returned object against the same schema
  before use. The prose judge no longer retries a malformed reply; transport
  retries remain. Its prompt version is `craft-v3-json-schema-v1`
  (uncalibrated). The study judge already parsed against a declared
  `VERDICT_SCHEMA`; its prompt wording was softened to match, while its paid
  attempt path keeps the schema in the prompt because no route structured-output
  capability is confirmed.
- **Stale test-count claim (finding 7).** The numeric test count in
  `CLAUDE.md` is derived from a fresh offline run, never from an old value.

## Open validation gap (not a completed calibration)

OpenRouter via the OpenAI SDK is the study route, and structured-output parity
for it is not confirmed by retained provider evidence. The request-side
`response_format` changes are therefore implemented and covered by offline
unit tests, but they have not been validated against a live provider response.
A live validation and a fresh calibration are required before any score from
these instruments is reported as calibrated. No paid model/API call was made
for this round.

## Arms caps (finding 6) — values left unchanged

`config/arms.yaml` keeps `max_turns: 40`, `max_retries: 2`,
`max_output_tokens: 8192` and `wall_time_s: 600`; no value was invented or
tuned. There is no local/offline measurement path for steps-per-task or
truncation: the caps are config/fixture values only, and the repository has no
committed driver that executes the real `claude` CLI harness (only the argv
builder and tests). Measuring them on the target model is blocked by the repo's
own gates, which remain unmet:

- `measurement_contract.require_paid_dispatch` refuses live provider dispatch
  until the W3b2 route prices, ledger and transport are qualified;
- `CLAUDE.md` keeps paid generation/judging/training blocked until spend
  controls, permissions and phase/human-evidence gates pass;
- `docs/environment-contract.md` now records G1 (whether the protected MCP is
  reachable under `--tools ""`) as behaviorally resolved for the DeepSeek-backed
  harness under an explicit protected-MCP permission grant (2026-12-24). Owner
  decisions D052/D053 dissolved the requirement to target Claude/Anthropic for this
  task; only the remaining stated gates (W3b2 and paid/human/empirical gates)
  block a model-backed study.

The US$100 session ceiling and the owner's approval for personal projects do not
satisfy these repository gates. No paid study was run.

## Re-baseline required

Before comparing or reporting new measurements:

1. Re-emit tool-manifest and skill-package digests from the changed inventory and
   v2 package.
2. Re-run the affected arms/tasks under the new snapshot and instruments; do not
   pool them with the old `claude-sonnet-4-5` or pre-structuring runs.
3. Validate the structured-output request against the actual provider route and
   re-qualify the prose judge under a new calibration baseline.
