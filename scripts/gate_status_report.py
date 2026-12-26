#!/usr/bin/env python3
"""Offline evidence report for the story-bench research ladder's gates 3-5.

Read-only: reads dataset/corpus/{manifest,rights,packets,splits}.json and
nothing else. No network, no credential, no provider call, no label written.
Every count is re-derived from the files, never copied from a report.

    uv run --no-sync --offline python scripts/gate_status_report.py --json

The report is descriptive only. It does not decide any gate: gate 3 records the
owner's 2026-12-25 rights decision, gate 4 needs the owner's own ratings, gate 5
needs both and a pilot. Exit 0 always for a successful read; 2 for a missing/
offline error.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "dataset" / "corpus"

REQUIRED_RIGHTS_FIELDS = (
    "source.url", "source.observed_version", "source.observed_at",
    "license_or_permission_evidence.basis", "license_or_permission_evidence.facts",
    "allowed_uses.copying", "allowed_uses.transformation", "allowed_uses.training",
    "allowed_uses.evaluation", "allowed_uses.redistribution",
    "privacy_or_provider_restrictions", "expiration",
)


def _get(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def load(corpus: Path = CORPUS):
    manifest = json.loads((corpus / "manifest.json").read_text())
    packets = json.loads((corpus / "packets" / "blind-packets.json").read_text())
    splits = json.loads((corpus / "splits.json").read_text())
    rights = {}
    for f in sorted((corpus / "rights").glob("*.json")):
        d = json.loads(f.read_text())
        rights[f.stem] = d
    return manifest, packets, splits, rights


def _sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def gate3(manifest, rights):
    items = manifest["items"]
    missing_ref = []
    status_mismatch = []
    missing_fields = collections.Counter()
    for it in items:
        ref = it.get("rightsEvidenceRef", "")
        slug = ref.split(":", 1)[1] if ":" in ref else ref
        d = rights.get(slug)
        if d is None:
            missing_ref.append(it["itemId"])
            continue
        if d.get("rights_status_for_manifest") != it.get("rightsStatus"):
            status_mismatch.append(it["itemId"])
        for fld in REQUIRED_RIGHTS_FIELDS:
            if _get(d, fld) in (None, "", []):
                missing_fields[fld] += 1
    basis = collections.Counter(
        d.get("license_or_permission_evidence", {}).get("basis") for d in rights.values())
    providers = collections.Counter(
        (d.get("source") or {}).get("provider") for d in rights.values())
    redistribution_unaddressed = sum(
        1 for d in rights.values()
        if "NOT addressed" in d.get("allowed_uses", {}).get("redistribution", ""))
    redistribution_authorized = sum(
        1 for d in rights.values()
        if "owner decision 2026-12-25" in d.get("allowed_uses", {}).get("redistribution", ""))
    if redistribution_unaddressed:
        status = "unmet — needs an owner rights decision"
    elif redistribution_authorized:
        status = ("met — owner rights decision recorded 2026-12-25 "
                  "(confirms the record; redistribution authorized)")
    else:
        status = "unmet — no owner rights decision recorded"
    return {
        "gate": 3,
        "status": status,
        "manifest_items": len(items),
        "rights_records": len(rights),
        "rights_refs_unresolved": len(missing_ref),
        "rights_status_mismatches": len(status_mismatch),
        "basis_counts": dict(basis),
        "provider_counts": dict(providers),
        "required_field_gaps": dict(missing_fields),
        "redistribution_not_addressed_records": redistribution_unaddressed,
        "redistribution_authorized_by_owner_2026_12_25": redistribution_authorized,
        "records_with_sha256_content_digest": sum(
            1 for d in rights.values()
            if str((d.get("content") or {}).get("content_digest", "")).startswith("sha256:")),
    }


def gate4(packets):
    pk = packets["packets"]
    labeled = sum(1 for p in pk if p.get("label") is not None)
    conf = sum(1 for p in pk if p.get("confidence") is not None)
    return {
        "gate": 4,
        "status": "unmet — no human labels exist",
        "packets": len(pk),
        "packets_with_label": labeled,
        "packets_with_confidence": conf,
        "all_labels_blank": labeled == 0,
        "annotation_target": "classic-packet batch 1 (24 groups / 36 rows, 5 delayed repeats) — owner decision 2026-12-26 (vault ruling R-980)",
        "note": ("Only the owner rates; the batch proposal is 24-36 task clusters with delayed blinded repeats. "
                 "Batch-1 material is prepared offline outside the repo (scripts/prepare_annotation_batch1.py) and carries no labels. "
                 "Owner 2026-12-26 (R-980): rate the prepared classic-packet batch 1. Two rating asks that day yielded no rating "
                 "(one timed out, four short rows were skipped), so 0 labels exist and the gate is unmet."),
    }


def gate4_batch1(packets, splits):
    pk = packets["packets"]
    m = json.loads((CORPUS / "manifest.json").read_text())
    items = m["items"]
    by_group = collections.defaultdict(list)
    for it in items:
        by_group[it["groupId"]].append(it)
    g2s = splits["group_to_split"]
    en = [g for g in by_group if g2s[g] != "holdout" and all(i["locale"] == "en" for i in by_group[g])]
    zh = [g for g in by_group if g2s[g] != "holdout" and all(i["locale"] in ("zh-Hant", "zh-Hans") for i in by_group[g])]
    en.sort(key=lambda g: _sha("w4-batch1-v1|" + g))
    zh.sort(key=lambda g: _sha("w4-batch1-v1|" + g))
    sel = en[:12] + zh[:12]
    by_item = {p["itemId"]: p for p in pk}
    rows = [by_item[i["itemId"]] for g in sel for i in by_group[g]]
    repeats = sorted(rows, key=lambda p: _sha("w4-repeat-v1|" + p["packetDigest"]))[:5]
    return {
        "batch1_groups": len(sel),
        "batch1_rows": len(rows),
        "batch1_locales": dict(collections.Counter(p["locale"] for p in rows)),
        "delayed_repeat_rows": len(repeats),
        "delayed_repeat_display_ids": ["pkt-" + p["packetDigest"][7:19] for p in repeats],
    }


def gate5():
    return {
        "gate": 5,
        "status": "not started",
        "pilot_scope": "reduced pilot on DeepSeek 1017 only — owner decision 2026-12-26 (vault ruling R-983); no reduced design declared and nothing dispatched",
        "note": ("Requires gates 1-4, pilot variance/failure/cost evidence, and a frozen analysis; no paid study exists. "
                 "Owner 2026-12-25 (R-971): conditional pilot authorization, cap US$150, only after gates 1, 3 and 4 pass. "
                 "Owner 2026-12-26 (R-983): only a reduced pilot on DeepSeek 1017, departing from the frozen 9-route pilot_run design; "
                 "gate 4 is unmet (0 labels), so nothing was dispatched and no sample size was frozen."),
    }


def report(corpus: Path = CORPUS):
    manifest, packets, splits, rights = load(corpus)
    return {
        "schema": "gate-status-report-v1",
        "gates": [gate3(manifest, rights), gate4(packets), gate5()],
        "gate4_batch1": gate4_batch1(packets, splits),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--offline", action="store_true", help="required; read-only and offline")
    args = parser.parse_args(argv)
    if not args.offline:
        print("refused: --offline is required; this tool is read-only and offline")
        return 2
    rep = report()
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, sort_keys=True))
    else:
        for g in rep["gates"]:
            print(f"Gate {g['gate']}: {g['status']}")
        print(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
