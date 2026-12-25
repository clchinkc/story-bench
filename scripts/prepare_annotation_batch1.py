#!/usr/bin/env python3
"""Prepare the batch-1 human-annotation material, offline, without writing any label."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "dataset" / "corpus"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def select_batch1(manifest: dict, splits: dict, packets: list) -> list:
    """Re-derive batch 1 from the recorded rule: first 12 en + 12 zh non-holdout groups."""
    by_group = collections.defaultdict(list)
    for it in manifest["items"]:
        by_group[it["groupId"]].append(it)
    g2s = splits["group_to_split"]
    en = [g for g in by_group if g2s[g] != "holdout" and all(i["locale"] == "en" for i in by_group[g])]
    zh = [g for g in by_group if g2s[g] != "holdout" and all(i["locale"] in ("zh-Hant", "zh-Hans") for i in by_group[g])]
    en.sort(key=lambda g: _sha("w4-batch1-v1|" + g))
    zh.sort(key=lambda g: _sha("w4-batch1-v1|" + g))
    sel = en[:12] + zh[:12]
    by_item = {p["itemId"]: p for p in packets}
    rows = []
    for g in sel:
        for it in by_group[g]:
            p = by_item[it["itemId"]]
            rows.append((it, p))
    return rows


def select_repeats(rows: list) -> list:
    n = max(3, round(0.15 * len(rows)))
    return sorted(rows, key=lambda r: _sha("w4-repeat-v1|" + r[1]["packetDigest"]))[:n]


def display_id(packet: dict) -> str:
    return "pkt-" + packet["packetDigest"][7:19]


def prepare(corpus: Path, payloads: Path, out: Path) -> dict:
    manifest = json.loads((corpus / "manifest.json").read_text())
    splits = json.loads((corpus / "splits.json").read_text())
    packets = json.loads((corpus / "packets" / "blind-packets.json").read_text())["packets"]
    rows = select_batch1(manifest, splits, packets)
    repeats = {display_id(r[1]) for r in select_repeats(rows)}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for it, p in rows:
        ref = it["payloadRef"]
        name = ref[4:] + ".txt" if ref.startswith("ref:") else ref + ".txt"
        src = payloads / name
        if not src.is_file():
            raise SystemExit(f"missing payload: {name}")
        raw = src.read_bytes()
        if "sha256:" + hashlib.sha256(raw).hexdigest() != it["contentDigest"]:
            raise SystemExit(f"contentDigest mismatch: {name}")
        if "sha256:" + hashlib.sha256(raw).hexdigest() != p["sourceDigest"]:
            raise SystemExit(f"sourceDigest mismatch: {name}")
        if p.get("label") is not None or p.get("confidence") is not None:
            raise SystemExit(f"packet already carries a human field: {name}")
        try:
            from annotation_blinding import validate_packet
            validate_packet(p, source_bytes=raw)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"packet invalid ({name}): {exc}") from None
        did = display_id(p)
        (out / f"{did}.txt").write_bytes(raw)
        records.append(dict(display_id=did, itemId=p["itemId"], locale=p["locale"],
                            packetDigest=p["packetDigest"], sourceDigest=p["sourceDigest"],
                            split=it["split"], bytes=len(raw), material=f"{did}.txt",
                            delayed_repeat=did in repeats))
    lines = ["# Annotation batch 1 — intake sheet (owner-only ratings; ALL CELLS BLANK)", "",
             "Rows re-derived from the recorded batch_model rule: 24 groups / 36 rows (en 12, zh-Hant 12, zh-Hans 12).",
             "Only the owner rates. No label, confidence, cannot_assess or note is written by the agent.",
             "Vocabulary (owner decision 2026-09-27, D012R-R4): label sound / flawed / unusable; confidence low / medium / high.", "",
             "| packet_id | locale | label | confidence | cannot_assess | note |",
             "|---|---|---|---|---|---|"]
    for rec in records:
        lines.append(f"| {rec['display_id']} | {rec['locale']} | | | | |")
    (out / "intake-sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest_out = dict(schema="w4-annotation-batch1-material-v1", rows=len(records),
                        repeats=sorted(repeats), records=records)
    (out / "batch-1-manifest.json").write_text(json.dumps(manifest_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    schedule = dict(schema="w4-delayed-repeat-schedule-v1", batch_packets=len(records),
                    count=len(repeats), selection_rule="packetDigests ordered by sha256('w4-repeat-v1|'+packetDigest); first max(3, round(0.15×batch_packets))",
                    repeat_packet_ids=sorted(repeats))
    (out / "delayed-repeat-schedule.json").write_text(json.dumps(schedule, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return manifest_out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--payloads", type=Path, required=True, help="local payload store (not in this repo)")
    ap.add_argument("--out", type=Path, required=True, help="output directory outside the repo")
    ap.add_argument("--offline", action="store_true", help="required; never contacts anything")
    args = ap.parse_args(argv)
    if not args.offline:
        print("refused: --offline is required; this tool never contacts anything")
        return 2
    info = prepare(args.corpus, args.payloads, args.out)
    print(json.dumps({"rows": info["rows"], "repeats": info["repeats"], "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())