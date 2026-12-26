<p align="center">
  <img src="https://img.shields.io/github/stars/clchinkc/story-bench?style=flat-square&color=facc15" />
  <img src="https://img.shields.io/github/last-commit/clchinkc/story-bench?style=flat-square&color=3b82f6" />
  <img src="https://img.shields.io/badge/python-3.11+-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" />
</p>

# Story-bench

Story-bench contains a historical script-based narrative benchmark and the planned evaluation environment for author-directed story development with Narrative Craft.

The legacy scores and leaderboards are historical outputs, not validated literary quality or current comparable model rankings. Frozen-code review found coverage-biased averaging, missing judge-field credit, invalid numeric acceptance, truncated context, oracle truth errors and incomplete cost reporting. The old 50/50 composite and ensemble median do not establish objectivity or remove judge bias.

## Current authority

- [Shapes](docs/shapes.md): the three task families, their corpora and the test that keeps each alive.
- [The writing tool](docs/writing-tool.md): the shipped voice model, its corpus, its character guarantee and the one human check still outstanding. Start here if you are here for the artifact rather than the benchmark.
- [Experiment contract](docs/experiment-contract.md): tasks, native environment, four skill/tool arms, dataset/annotation, critics, reward, statistics and spending.
- [Repair register](docs/repair-register.md): observed defects, unresolved candidates, planned regressions and historical disposition.
- [Function ledger](docs/function-ledger.md): order and missing-predecessor findings for a scene-level annotation of Propp's 31 functions — a sequence check, not a coverage score; it is not scored until the corpus carries annotations.
- [Gates 3–5 after 2026-12-26](docs/gates-3-5-status-2026-12-26.md): owner chose the classic-packet batch-1 target for gate 4 (two rating asks yielded no rating — 0 labels, still unmet); gate 1 re-qualified DeepSeek 1017 only with one probe (RECONCILED, US$0.000427263 of a US$0.01 cap); gate 5 stayed not started, owner chose a reduced DeepSeek-1017-only pilot subject to gates 1/3/4; plus [W3b2 refresh/probe 2026-12-26](docs/w3b2-refresh-probe-2026-12-26.md). [2026-12-25 status](docs/gates-3-5-status-2026-12-25.md), [pilot protocol draft](docs/pilot-protocol-draft-2026-12-25.md) (2026-12-26 update).
- [Gates 3–5 evidence status](docs/gates-3-5-status-2026-12-24.md): the earlier 2026-12-24 inventory and owner-question timeout (history). Read-only report: `scripts/gate_status_report.py --json --offline`.
- Operational contracts: [native environment](docs/environment-contract.md), [spend ledger](docs/spend-ledger.md), [offline provider attempts](docs/provider-attempts.md), [outcome projection](docs/outcome-projection.md), [dataset and blind annotation](docs/dataset-contract.md), [assessment vocabulary](docs/ai-evaluation-criteria.md), [diagnostic instrument contract](docs/diagnostics-instrument-contract.md) (what a diagnostic must satisfy to be reportable at all — proposed, not yet enforced).
- [Strategic plan](https://linear.app/firstory/issue/DAILY-105).
- [DAILY-105](https://linear.app/firstory/issue/DAILY-105): owner-approved implementation in dependency-ordered waves. W0 local installed-consumer qualification, W1 enabled offline measurement checks, the W2c native environment, the W3a atomic spend ledger and the W3b1 offline provider attempts have passed their recorded acceptance checkpoints; the W2c release gate G1 is behaviorally resolved for the DeepSeek-backed harness under an explicit protected-MCP permission grant (2026-12-24; target-Claude/direct-Anthropic is not required for this task and remains unmeasured), while W3b2 genuine provider proof and the paid and empirical gates remain.

Narrative Craft is the domain/runtime authority; this repository owns experiments and adapters. The initial study is revision/continuity across English, Traditional Chinese and Simplified Chinese. Generation, long form, training compatibility and actual author use follow gated phases. No benefit has been established.

## Historical implementation

The existing `run.py`, `src/`, `dataset/`, `config/` and `results/` contain the prior benchmark. Results and original protocols remain preserved. Published counts must be derived from actual manifests, not this README. Historic reports are subject to the [repair register](docs/repair-register.md); valid raw records may be reaggregated, invalid judge inputs require rejudging, and invalid generation/oracle episodes require regeneration under a new version.

The original frozen repo used broad `requirements.txt` bounds. The W1 candidate now captures Python 3.14.5 with `pyproject.toml`/`uv.lock` and 114 passing regression tests. Prepare with `uv sync --locked`; run `uv run --no-sync pytest -q`. The enabled offline report requires explicit assignment and record manifests; invalid or incomplete data cannot acquire default success credit. Whole legacy live provider/evaluator paths, semantic oracle and legacy rankings remain disabled and unqualified. W3b2 must qualify genuine provider prices and transport before any live call.

W1 evidence is in capsule `2026-09-21-story-evaluation-plan-consolidation/bindings/execution/w1/acceptance.json`: 15 baseline failures and six repair regressions were reproduced independently; 114 tests pass with exact IDs. The historical disposition accounts for all 869 generation and 2,586 evaluation rows while preserving all 3,468 raw files. Rejudge/regenerate labels describe future required work, not completed model calls. Unknown costs remain unknown; diagnostics are not literary quality.

W3a's [atomic spend ledger](docs/spend-ledger.md) is accepted for offline accounting after independent code/security review, a timestamp-boundary repair and a different fresh verifier. Producer, verifier and parent pass 223 exact tests; the verifier adds 21 independent boundary probes. Reservations serialize across processes, send permission precedes transport, and uncertain sent attempts retain liability. Live provider integration, genuine price snapshots, hosted-charge reconciliation and paid-phase gates remain pending; no real program store or paid route is enabled. Evidence: capsule `bindings/execution/w3a/acceptance.json`.

## Evidence and approval boundary

The selected source snapshots are Story-bench `2722769c79c7aa79a8bb7a90fa9da724974ee5e8` and Narrative Craft `38428703b976bf0a23c750b14a356d4303230ff6`. W0 qualified the unchanged installed Narrative Craft artifact against the vault consumer candidate `57fe227b4bcb5b5aafa6feb1f0c1ff39dac5f279`: independent runtime 74, Firstory 81, React 40 and Ghost Reader 61 tests passed. Capsule `2026-09-21-story-evaluation-plan-consolidation/bindings/execution/w0/acceptance.json` records exact qualification. Firstory qualification covers local export and the actual receiving schema, not live storage or embedding. Environment isolation, paid dispatch, human calibration and empirical benefit remain later gates. Source tests and synthetic records do not prove literary calibration.

See [LICENSE](LICENSE) for repository terms; that license does not automatically cover external story texts. Publication or distribution of datasets/results requires the recorded rights and privacy decisions.
