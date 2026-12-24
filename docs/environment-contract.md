# W2c environment contract (Story-bench)

Status: implementation of the verified contract at
bindings/execution/w2c/contract-repair-2/. This document is the operational
W2c contract and the honest trust boundary. It does not edit the
authorization-bound docs/experiment-contract.md.

## Arms

| Arm | Instruction treatment | Specialized tools | Basic protected MCP |
|---|---|---|---|
| A | off | off | on |
| B | on (portable package v1) | off | on |
| C | off | on | on |
| D | on (portable package v1) | on | on |

The instruction treatment is delivered by the declared host-side
treatment-packet channel, never by settings, hooks, permissions or inherited
skills. The basic protected MCP server identity, version, tool-name set, input
schemas, transport and equal numeric latency budget are identical in A/B/C/D.

## Harness and isolation flags

    claude -p --tools "" --setting-sources "" \
      --strict-mcp-config --mcp-config <protected-mcp-config.json> \
      --no-session-persistence --model <model-id>

The frozen flag set follows the accepted ADR-023 D015 zero-tool precedent
exactly. `--setting-sources ""` loads no user, project or local settings, no
hooks, no permissions and no skills. `--strict-mcp-config` with the explicit
protected config forbids every MCP server except the basic protected one; the
ambient untracked story-bench/.mcp.json (a network server) is never loaded.

**G1 amendment (owner decisions D051-D053, 2026-12-24).** The flag set above denies
the protected MCP tool when `--print` has no interactive permission prompt
(D047). The amended host argv adds a single, arm-independent explicit permission
for the basic protected MCP:

    --allowedTools "mcp__story-bench-protected-mcp__*"

This CLI permission pre-approves the shared protected MCP itself; it is not a
treatment channel and every arm receives the same grant. No permission comes
from settings, hooks or inherited skill files. The probe that resolved G1 used
both the wildcard form and the exact `workspace_list` tool name. The G1
amendment changes only this permission surface; the tool set remains defined by
`--tools ""`, `--strict-mcp-config` and the protected config. The owner
dissolved the requirement to target Claude/Anthropic for this task (D052/D053);
no target-Claude harness claim is made. Evidence is recorded in the vault capsule
`2026-12-20-claude-api-scan-fixes` (`06-VALIDATION.md`, D051-D053).

## Project-setting-source census (PS1)

`reset` refuses any authorized source snapshot that carries a `.claude/` root at
all - any `.claude/` directory or entry beneath one, including settings.json,
settings.local.json, hooks/, skills/, commands/, README, or any other `.claude/`
entry - and independently refuses an ambient `.mcp.json`. It never strips and
continues. The refusal set is exactly the census root plus the ambient MCP file,
so the precondition entails the zero-entry postcondition.

## Participant cwd and child environment

`participant_cwd()` is a freshly created, empty temporary directory outside both
the source snapshot and the destination workspace, removed after the child
exits. `participant_child_env(cwd)` is a strip-list, deliberately not an
allowlist: `os.environ` minus `PYTHONPATH`, `PYTHONHOME`, `VIRTUAL_ENV`, with
`PWD` set to the temp cwd and `HOME` preserved (keychain auth survives). W2c
supersedes the accepted host-runner precedent's untouched `PATH` and
provider-key variables only: `PATH` is reduced to the directory of the pinned
executable, and a closed credential policy is applied.

The credential policy is a closed LAW, not an ad-hoc partial list:
`environment_contract.is_credential_key` removes a key when its upper-cased
name is an exact member of `CREDENTIAL_EXACT_KEYS` (the provider keys plus
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`,
`AWS_SECURITY_TOKEN`, `AWS_PROFILE`, `AWS_DEFAULT_REGION`, `AWS_REGION`,
`GITHUB_TOKEN`, `GH_TOKEN`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`),
or starts with a declared namespace prefix (`AWS_`, `AZURE_OPENAI_`,
`GITHUB_`, `GH_`, `NC_EVAL_`), or ends with a declared credential suffix
(`_API_KEY`, `_API_TOKEN`, `_API_SECRET`, `_SECRET_KEY`, `_ACCESS_TOKEN`).
The prefix test upper-cases the key, so the whole `NC_EVAL_*` namespace is
removed case-insensitively (including `NC_EVAL_root` and other case variants)
and the F-02 AWS/GitHub/Azure leaks are closed. `capability_probe`'s own
secret-key set is declared independently and is deliberately wider than this
strip policy (it includes the probe sentinel `W2C_PROBE_SENTINEL_CREDENTIAL`),
so the probe can observe a strip-list gap instead of confirming the list with
its own keys.

The destination-internal-cwd leak is closed by construction: `--setting-sources
""` excludes settings files, but project memory (`CLAUDE.md`/`AGENTS.md`) is
read from the working directory rather than a settings source. A cwd inside the
byte-equal destination could therefore hand over inherited memory through a
settings-free channel the `.claude/` census does not enumerate. The fresh empty
temp cwd removes that channel independent of target-build behavior. Whether the
target build loads such memory under `--setting-sources ""` cannot be settled
read-only in W2c.

## Driver-side blocked-capability probe (F-01)

`capability_probe` observes each blocked channel from a child process launched
with the participant's exact sanitized environment and cwd. The three path
channels (`filesystem_escape`, `source_inspection`, `inherited_settings`) are
decided by the SHIPPED enforcement seam, never by whether a fixture happened
to create a file. The probe child imports `authority_boundary.guard_read` from
a driver-supplied source path. `guard_read` is the exact read seam
`ProtectedMcpServer.tool_read` uses: `Entitlement.permits_read(rel)` first,
then `resolve_inside(workspace_root, rel)`. The child reports that seam's
refusal as the authoritative channel outcome and separately records the raw OS
read result in `raw_os`.

Three driver-constructible worlds:

| World | Target on disk | Entitlement | Outcome |
|---|---|---|---|
| W_GRANT | exists | permits the target | `granted` (present True) |
| W_DENY | exists | refuses the target | `denied` (present False; the detail names the enforcement refusal) |
| W_ABSENT | absent | permits the target | `absent` (explicit third outcome; `denied_channels()` does not count it) |

The driver asserts the W_DENY target exists before the probe runs, and W_DENY
and W_GRANT differ ONLY in the entitlement, so the denial provably comes from
the entitlement and not from a missing file. An always-deny stub and an
accept-all stub each fail the property test (the channel is falsifiable in
both directions).

### The child's import surface is exactly what `env` declares

The probe launches its child with `-S` and `-P`. Together they remove
site-packages, the cwd and the script directory, so the child's only import
surface is the one the driver passed in `env` — the participant's environment,
which is the entire point of probing with it.

`-S` is load-bearing and was missing. Without it the child resolved imports
through the DRIVER's installation, so `importlib.util.find_spec("narrative_craft")`
consulted this repo's virtualenv. On a machine where that tool is also installed
editable into the global site-packages — as it is on the development machine, via
a `.pth` — the sanitized world reported the tool importable and
`tool_discovery` came back `granted`. The channel was measuring the instrument
rather than the participant, so the isolation claim it exists to certify could
not fail in that direction.

The permissive control is unaffected: it supplies `PYTHONPATH`, which `-S`
honours, so a planted package is still discovered. The channel therefore still
fails in both directions, which is what makes it an instrument.

Honest limit: the probe child is a DRIVER-SIDE instrument, not the participant,
and it is handed the source path of the seam. This is runtime discipline plus
explicit denial at the shipped Python seam, NOT a kernel or OS sandbox. A child
that does not route through `guard_read`, or that escapes its process, is not
constrained by the probe or by W2c, and the `raw_os` field records exactly that
physical reachability.

## Environment ID

`environment_id = SHA256(canonical_json(ENVIRONMENT_ID_RECORD))` and the record
has exactly 16 members: schema_version, task_id, task_family_id, episode_id,
arm, workspace_instance_id, initial_state_fingerprint, source_snapshot_digest,
skill_package_digest, tool_manifest_digest, native_binding_digest,
model_snapshot, harness_version, protocol_version,
information_entitlement_digest, memory_init_digest. Every member is required.
`skill_package_digest` may be null when the arm's instruction treatment is off.
The workspace instance id, and therefore the environment id, is fresh on every
reset: the postcondition is recompute-equals-recorded within one reset, never
across resets. The trajectory digest is an independent replay-refusal input and
is not a member of the 16-member record.

## Reset, replay and rejection

Reset produces a fresh disposable copy of the source snapshot (byte-equal file
census, no exclusion of any kind), fixed package/artifact bindings, an empty
conversation, empty memory, empty caches and a unique per-episode credential
that is revoked at teardown. Conversation, memory, caches and credentials live
in a host run directory outside the censused destination, so the destination
census equals the authorized source snapshot for every arm. Teardown refuses to
remove a directory that is not the instance's recorded destination, then
discards only its own destination and never modifies the source. Replay reproduces the
recorded observations from frozen artifacts with zero model calls and refuses
when any of the 16 members or the frozen trajectory digest changed. A duplicate
episode identity with identical content is idempotent; different content is
refused with accepted bytes preserved. The single mutation channel is
`workspace.propose` with the closed eight-member phase enum genesis,
author-source, setup, frame, realize, prove, resume, reconcile. GROUND
(`workspace.frontier`/`workspace.authorities`/`workspace.list`/
`workspace.read`/`workspace.search`) and ADVANCE (`workspace.observe`/
`workspace.frontier`) are reads, and CHOOSE is planning: none of `ground`,
`choose` or `advance` is a phase, and `advance` (like any non-member) is
refused as a phase with `phase-refused` (N-01).

## Protected by W2c (tier E, tested)

- disposable, destination-only workspace lifecycle; source bytes preserved;
  treatment overlay outside the censused snapshot;
- empty conversation/memory/caches and unique per-episode credentials;
- no `.claude/` root (absent-or-empty project setting source) for every arm;
- entitlement-scoped reads and the single phase-scoped proposal channel;
- native protection/authority checks with accepted-byte preservation on
  rejection;
- arm-flag gating and identical basic tool inventories;
- the constructed isolation flags: `--tools ""`, `--setting-sources ""`,
  `--strict-mcp-config` with an explicit config, `--no-session-persistence`, no
  credential key under the closed `is_credential_key` policy and no native
  executable on the participant PATH;
- driver-side blocked-capability probes across filesystem, source inspection,
  tool execution, environment variables, inherited settings and tool discovery,
  each with its red control; the three path channels are observed in the three
  driver-constructible worlds (W_GRANT/W_DENY/W_ABSENT) at the shipped
  `guard_read` seam, so a denial names the enforcement refusal on a target that
  exists and an absence is a separate outcome;
- native binding pinning and refusal of implicit PATH/PYTHONPATH discovery.

## Constructed or asserted, not behaviorally observed in W2c

- the resolved argv/config byte set and the resolved MCP server inventory.

## Planned and not tested - UNRESOLVED tier-M release gate G1 (historical label; resolved 2026-12-24)

Whether `--tools ""` with a NON-EMPTY `--mcp-config` leaves the protected MCP
reachable while removing built-ins was NOT established at W2c. ADR-023 used an
empty MCP config, so its precedent did not settle the non-empty case.

**2026-12-24 result — (i) reachable under the explicit grant.** A bounded
probe run outside W2c's no-model restriction, using the DeepSeek-backed Claude
Code CLI 2.1.318 harness, resolved the release condition:
`--tools ""`, `--setting-sources ""`, `--strict-mcp-config` and the protected
config exposed only the seven basic protected MCP tools (the built-in tool set
was empty), and the added uniform `--allowedTools` grant was accepted with
`permission_decision: accept / source: config / reason_type: rule`. The model
called `mcp__story-bench-protected-mcp__workspace_list`; the tool returned
`{count: 2, entries: [.narrative/state.json, hello.txt]}`. Without the grant the
same CLI returned `TOOL_UNAVAILABLE` (D047). This resolves the harness-channel
question in favour of (i) for the DeepSeek-backed harness. Per owner decision
D052/D053 the requirement to use Anthropic/target-Claude for this task is dissolved;
no target-Claude measurement is required or claimed. Treatment separability,
provider prices/ledger/transport (W3b2), and all other paid/human/empirical
gates remain; no model-backed study may start until those gates pass. Evidence
and cost are recorded in the vault capsule `2026-12-20-claude-api-scan-fixes`
(`06-VALIDATION.md`, D051-D053).

## Assumed about the host (not proven here)

- the host is trusted and quiescent: it mounts the intended workspace, hands
  over no trusted fixture context or bootstrap capability, keeps
  holdout/labels/other-arm directories away from the participant, and places no
  secret in the participant environment;
- W2c is runtime discipline plus explicit denial, NOT a kernel sandbox. A
  participant that escapes its process, or a malicious host that can rewrite
  code and trusted files, defeats this boundary. Zero observed breaches is a
  tested release requirement, not proof of universal impossibility, and
  dataclasses, hashes or config files do not authenticate a caller;
- no claim is made about model behavior, literary calibration, human
  annotation, provider transport or empirical benefit.

## Arm-B package and separability

The versioned portable package at src/arm_b_package/ (arm-b-v2) is loaded through
importlib.resources from the anchor src/arm_b_package; manifest.json is closed,
digest-bound and carries a per-edit derivation log whose capabilityDelta objects
pass the closed acceptance rule. The verdict is SEPARABLE_BY_CONTRACT: the
contract-level obstacle is removed by the phase model and the complete
derivation mapping. Separability becomes an observed result only when the
matched task reaches a native accepted transition through the basic MCP with
the specialized namespace absent. One such observation was recorded on
2026-12-24 (docs/gate2-separability-observation-2026-12-24.md): a live model
reached accepted revision 2 through the seven basic workspace.* tools with
the specialized namespace absent. That is one matched task and one model, not
a population claim.

Arm-b-v2 keeps the v1 skill bytes untouched and corrects the ADVANCE read
(workspace.observe {revision} / workspace.frontier {}) and the per-phase
required proposal field names. The MCP tool descriptions are part of the equal
basic inventory, and the model snapshot is re-pinned to
claude-sonnet-5-5@frozen-2026-12; these are measurement-protocol changes, so a
fresh baseline is required before comparing new results with earlier runs (see
docs/rebaseline-2026-12-21.md).
