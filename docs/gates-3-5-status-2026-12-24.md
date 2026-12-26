# Gates 3–5 evidence status and owner-question timeout — 2026-12-24 (late night)

> **Superseded in part, 2026-12-25.** After the owner's 2026-12-25 answers, gate 3 is met and
> gate 4 material was prepared offline; gate 4 is still unmet (0 labels) and gate 5 is not
> started. See `docs/gates-3-5-status-2026-12-25.md` and `docs/gates-3-5-status-2026-12-26.md`.
> The 2026-12-24 snapshot below is kept as history.

Status: gates 3–5 remain **unmet / not started** (state as of 2026-12-24). After the gate-2 result (D071)
the ladder's next gate is gate 3 (author rights). The evidence was assembled
offline and a Traditional-Chinese owner question was put through the
owner-question tool naming what the evidence is and what only the owner can
decide. The question **timed out after 600 s with no answer**. Under the
standing D065/D067 rule (no new rights decision, external-data access, human
annotation, spend or gate relaxation without a fresh owner answer) the default
is no change: no rights decision was invented, no label was written, no
network fetch was made and no spend occurred. This document is a read-only
evidence inventory; its numbers are re-derived by
`scripts/gate_status_report.py --json --offline`.

## Gate 3 — author rights (unmet)

Already present in the repository (read-only facts, re-derived):

- `dataset/corpus/rights/*.json`: **1,550** source records; every manifest item's
  `rightsEvidenceRef` resolves (0 unresolved), manifest `rightsStatus` matches
  the record's `rights_status_for_manifest` (0 mismatches), and every record
  carries all twelve contract fields with no gap (source URL, observed version
  and date, permission basis and facts, the five allowed uses, privacy,
  expiration). All 1,550 records carry a `sha256:` content digest.
- Bases: **1,514 `public-domain`** and **36 `owner-owned`**.
  - PD providers: Project Gutenberg **522** (30 English collections), Wikisource
    (zh) **992** (complete 聊齋志異; paired zh-Hant/zh-Hans variants share a group);
    every PD record names the author, death year (1715–1941), first publication
    and source URL, observed on 2026-09-27.
  - Owner-owned: **34** story-bench synthetic fixtures (9 task families) and
    **2** owner-commissioned zombie-novella runs (vault canonical copies).
- The original rights decision is the vault owner record **D011R** (2026-09-25)
  and its manifest-time determinations D011R-M1..M5, recoverable at vault git
  `9e96457988` (capsule `2026-09-21-story-evaluation-plan-consolidation`, dissolved
  in the 2026-12-14 vault drain). D011R: fixtures and owner fiction owner-owned;
  PD works with per-work evidence; ao3-mirror, periodical archives, private
  manuscripts and LitBench excluded; the owner stated an internal-use scope with
  no public release planned.
- A fresh independent W4 corpus review (`corpus-manifest-review-2/result.json`, in
  the same vault history) returned **verdict PASS, confidence 0.92** over 11
  independently recomputed checks, with no blocking finding. Its manifest/digest
  check was: 1550 items, 0 mismatches, 0 unresolved refs.
- Offline re-verification from this session (no network): the **1,550 payload
  bytes** stored at vault pre-drain commit `9e96457988` (path
  `bindings/execution/w4/corpus-payloads/`) hash to the **current** repository
  manifest's `contentDigest` for **1,550 / 1,550** items (0 mismatch; 0 missing or
  orphan files; every `itemId == itm-<sha16>`). The payloads are not tracked in the
  story-bench git tree today (the vault was drained on 2026-12-14), so this
  check is a historical-git read, not a current-checkout fact.

Open points only the owner can close:

- **Redistribution of the 36 owner-owned records**: all 36 say
  `NOT addressed by any recorded owner decision — not authorized outside the
  program without an explicit owner statement`. Copying, transformation,
  training and evaluation are recorded as permitted within the story-evaluation
  program only.
- **PD freshness**: the public-domain observations are dated 2026-09-27; no
  newer online verification has been made since. Re-fetching sources is new
  external-data access and needs a fresh owner answer.

The question offered the owner: (a) confirm the existing record, internal use
only (recommended), (b) keep gate 3 unmet, or (c) authorize a fresh online
recheck of the PD sources. No answer arrived; the default is that gate 3 stays
unmet and nothing in the corpus or rights records changes.

## Gate 4 — human annotation / calibration (unmet)

- `dataset/corpus/packets/blind-packets.json` holds **1,550** blind packets;
  **0** carry a label and **0** carry a confidence — every human field is blank.
  Packets carry no story text; no arm/model identifier is present.
- The recorded batch proposal is 24–36 task clusters with 10–15% delayed blinded
  repeats, and only the owner rates; an initial verdict, evidence, confidence,
  tie/cannot-assess and time are recorded before any optional AI-assisted
  reconsideration. Never inter-rater agreement; estimate intra-rater consistency.
- Offline re-derivation of batch 1 from `batch_model` exactly as the file
  states: first 12 English + 12 Chinese non-holdout groups by
  sha256('w4-batch1-v1|'+groupId) → **24 groups / 36 rows** (en 12, zh-Hant 12,
  zh-Hans 12; splits train 19, dev 11, calibration 6; 0 holdout). First
  max(3, round(0.15×36))=5 delayed-repeat rows by
  sha256('w4-repeat-v1|'+packetDigest) → display ids `pkt-ad5b32736b58`,
  `pkt-3d763220356a`, `pkt-dcb7ffbf422f`, `pkt-388d38fd2d74`, `pkt-a6639b16d6c8`.
- A later 2026-09-27 owner decision (D012R-R4) superseded the 36 classic-packet
  rows as the annotation target and redesignated human annotation to the 34
  fixture drafts / fixture authorship material (minimal capture); D012R-R5 names
  the posted Firstory stories 乘客/無人生還 as the human calibration anchor for
  W5+. Either way **no human label exists in the repository today**.
- The question offered: (a) prepare batch-1 material offline without rating
  (recommended), (b) start rating now as the owner, (c) defer. No answer; default
  is that gate 4 stays unmet and no labels were written.

## Gate 5 — empirical study (not started)

Nothing here is a study. The experiment contract requires pilot evidence of
variance, failure rates, cluster dependence, assessment burden and actual cost
before freezing sample size; thresholds cannot be relaxed after inspection. The
only observed result remains the single gate-2 arm-B observation (one model, one
matched task, cooperative native test double engine). No model-backed or paid
study, no human annotation and no empirical benefit claim exist.

## Execution

Offline only: `uv run --no-sync --offline python scripts/gate_status_report.py
--json --offline` (read-only, no network, no credential), tests
`tests/test_gate_status_report.py` (5 passed), full offline suite
`uv run --no-sync pytest -q` (see the run recorded with this change). No owner
question was answered; no agent decision replaced an owner decision.

## Limits

This is an evidence inventory, not a gate result. Counts and re-derivations
are about repository files as they stand; they do not establish legal advice,
public release rights, fresh PD evidence or any human rating. Gates 3, 4 and 5
remain unmet; the ladder is stopped at gate 3 until the owner answers.