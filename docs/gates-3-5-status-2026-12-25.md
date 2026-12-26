# Gates 3–5 after the owner's 2026-12-25 decisions — status and evidence

> **Superseded in part, 2026-12-26.** On 2026-12-26 the owner chose the classic-packet batch 1 as
> the Gate 4 target (R-980), re-qualified DeepSeek 1017 only on a fresh base with one capped probe
> (R-981/R-982; actual US$0.000427263), and chose a reduced DeepSeek-1017-only pilot (R-983).
> Gate 4 is still unmet (0 labels). See `docs/gates-3-5-status-2026-12-26.md` and
> `docs/w3b2-refresh-probe-2026-12-26.md`. The 2026-12-25 snapshot below is kept as history.

Owner rulings came through the Traditional-Chinese question tool on **2026-12-25** (six answers at
once). This note records what changed and what is still missing. Gates are still NOT all met:
gate 3 is met by the owner's recorded decision; gate 4 is still unmet (0 human labels; material
prepared offline only); gate 5 is not started (conditional pilot authorization only).

## Owner answers (2026-12-25)

| # | Question | Answer |
|---|---|---|
| 1 | Gate 1 — W3b2 re-qualification | **A. Re-qualify DeepSeek 1017 only** (vault ruling R-967) |
| 2 | Gate 1 — probe budget | **B. Send one probe, cap US$0.01** (R-968) |
| 3 | Gate 3 — author rights | **B. Confirm the record and authorize redistribution** (R-969) |
| 4 | Gate 4 — human annotation | **A. Prepare batch-1 material offline; do not rate yet** (R-970) |
| 5 | Gate 5 — empirical pilot | **C. Conditional pilot authorization, cap US$150** (R-971) |
| 6 | Budget leftovers | **C. Both leftovers may be used for the later pilot** (R-972) |

The same round also followed the earlier owner ruling **R-964** (2026-12-25, vault): continue the
D065 ladder through gates 3–5, each gate still needing its own fresh owner decision. Answers 1–2
and the W3b2 work are recorded in `docs/w3b2-refresh-probe-2026-12-25.md`.

## Gate 3 — author rights: MET by the recorded owner decision (2026-12-25)

What the owner decided: confirm the existing rights record and authorize redistribution of the 36
owner-owned works (including outside the programme). The decision was applied to the repository:

- `dataset/corpus/rights/*.json`: **1,550** records — **1,514 public-domain** (Project Gutenberg 522
+ Wikisource zh 992; observations dated 2026-09-27, not re-fetched) and **36 owner-owned** (34
fixtures + 2 zombie novellas).
- The 36 owner-owned `allowed_uses.redistribution` moved from the old `NOT addressed by any
recorded owner decision — not authorized outside the program without an explicit owner statement`
to `authorized for redistribution within and outside the program — owner decision 2026-12-25 …`.
Each 36 record's `license_or_permission_evidence.facts` gains a line citing the 2026-12-25
decision (owner decision, Traditional-Chinese question, gate 3 option B). No other field changed;
copying/transformation/training/evaluation stay as recorded (within the program, owner-owned).
- Re-derived by `scripts/gate_status_report.py --json --offline`: `rights_records 1550`, 0
unresolved refs, 0 status mismatches, 0 required-field gaps, `redistribution_not_addressed_records
0`, `redistribution_authorized_by_owner_2026_12_25 36`. Status now reads `met — owner rights
decision recorded 2026-12-25 …`.
- Offline payload check (this session): the 1,550 payload bytes in vault git `9e96457988` hash to
the current manifest `contentDigest` **1,550 / 1,550** (0 mismatch, 0 missing, 0 orphan).

## Gate 4 — human annotation / calibration: UNMET (0 labels)

The owner chose offline preparation, not rating. Material prepared **outside the repo**, offline,
without writing any human field: `scripts/prepare_annotation_batch1.py --offline --payloads <dir>
--out <dir>` (payloads come from the historical vault bytes; nothing is fetched).

- **24 groups / 36 rows**: en 12, zh-Hant 12, zh-Hans 12; splits train 19, dev 11, calibration 6;
0 holdout. **5 delayed-repeat rows** `pkt-ad5b32736b58`, `pkt-3d763220356a`, `pkt-dcb7ffbf422f`,
`pkt-388d38fd2d74`, `pkt-a6639b16d6c8` (same ids as the historical schedule).
- Generated output (session-local, not committed): `/private/tmp/w4-annotation-batch1-20261225/`
with `intake-sheet.md` (all label/confidence/cannot_assess/note cells blank), 36 `pkt-*.txt`
material files, `batch-1-manifest.json`, `delayed-repeat-schedule.json`.
- Every material file was checked: `sha256(payload) == manifest contentDigest == packet
sourceDigest`, and packet validation passes with label/confidence null.
- `tests/test_prepare_annotation_batch1.py`: 5 passed (real corpus → 36 rows / 5 repeats; synthetic
blank sheet; tampered payload refused; missing `--offline` refused; repeats marked consistently).
- Still missing: **0 human labels, 0 ratings**. All 1,550 blind packets remain label/confidence
null. Only the owner rates; the gate stays unmet until the owner rates.
- Note: the 2026-09-27 owner decision D012R-R4 superseded the 36 classic-packet rows as the
annotation target and pointed to fixture-draft minimal capture; D012R-R5 names posted Firstory
stories as the W5+ calibration anchor. The prepared batch-1 material is the classic-packet
material the repo's `batch_model` rule describes; the owner can decide which target to rate.

## Gate 5 — empirical study: NOT STARTED (conditional authorization only)

Owner answer: **conditional pilot authorization, cap US$150**, only after Gates 1, 3 and 4 pass.
Nothing has been dispatched under it; no sample size has been frozen; no pilot evidence exists.
The condition is not fully met yet (gate 4 is unmet). A pure-local pilot protocol draft is in
`docs/pilot-protocol-draft-2026-12-25.md` — a draft, not a frozen analysis or a claim.

## Budget leftovers (owner answer 6)

- Gate-2 observation: the US$1 cap was spent US$0.4313704 (wiring 0.0180152 + observation
0.4133552), remaining **US$0.5686296**.
- W3b2 probe 2026-12-25: new ledger cap US$0.01, actual US$0.000275163 (276 micros), remaining
**US$0.009724**. The earlier 12-24 US$1 probe ledger (remaining US$0.999555) was left untouched.
- Owner: both named leftovers may be used for the **later pilot** — i.e. only under the same
condition (gates 1, 3, 4 pass) and with a price quote before each dispatch; nothing is released
now.

## Still unmet / next

- Gate 4 needs the owner's own ratings (start when ready; material is prepared).
- Gate 5 stays not started; gate 1's qualification window expires 2026-12-26T12:56:29Z and would
need a fresh re-qualification before any later dispatch.