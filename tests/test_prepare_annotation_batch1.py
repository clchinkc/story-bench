"""Offline controls for the batch-1 annotation material preparation (no network, no LLM)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "prepare_annotation_batch1", ROOT / "scripts" / "prepare_annotation_batch1.py")
pab = importlib.util.module_from_spec(_spec)
sys.modules["prepare_annotation_batch1"] = pab
_spec.loader.exec_module(pab)


def _synthetic_corpus(root: pathlib.Path):
    """12 en groups (1 item) + 12 zh groups (zh-Hant + zh-Hans) -> 36 rows, with payloads."""
    corpus = root / "corpus"
    (corpus / "packets").mkdir(parents=True)
    payloads = root / "payloads"
    payloads.mkdir()
    items = []
    packets = []
    splits = {}
    for i in range(12):
        gid = f"grp-en-{i:02d}"
        for locale, text in (("en", f"story en {i} —— sample text"),):
            _add_item(corpus, payloads, items, packets, gid, locale, text, i, splits)
    for i in range(12):
        gid = f"grp-zh-{i:02d}"
        for locale, text in (("zh-Hant", f"故事 {i} 繁體"), ("zh-Hans", f"故事 {i} 简体")):
            _add_item(corpus, payloads, items, packets, gid, locale, text, i, splits)
    (corpus / "manifest.json").write_text(json.dumps({"items": items}, ensure_ascii=False))
    (corpus / "splits.json").write_text(json.dumps({"group_to_split": splits}))
    (corpus / "packets" / "blind-packets.json").write_text(
        json.dumps({"packets": packets}, ensure_ascii=False))
    return corpus, payloads


def _add_item(corpus, payloads, items, packets, gid, locale, text, i, splits):
    raw = text.encode("utf-8")
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    ref = digest.split(":", 1)[1][:16]
    payload_name = "p" + ref + ".txt"
    (payloads / payload_name).write_bytes(raw)
    item_id = "itm-" + hashlib.sha256((gid + locale).encode()).hexdigest()[:16]
    splits.setdefault(gid, "train")
    items.append({"itemId": item_id, "groupId": gid, "locale": locale,
                  "contentDigest": digest, "rightsStatus": "public-domain",
                  "rightsEvidenceRef": "rights:r", "split": "train",
                  "labelSchemaVersion": "v1", "payloadRef": "ref:p" + ref})
    import annotation_blinding as ab
    p = {"itemId": item_id, "locale": locale, "sourceDigest": digest, "rubricVersion": "v1",
         "label": None, "confidence": None, "cannotAssessAllowed": True}
    p["packetDigest"] = ab.packet_digest(p)
    packets.append(p)


def test_the_real_corpus_re_derives_36_rows_and_5_repeats():
    manifest = json.loads((ROOT / "dataset/corpus/manifest.json").read_text())
    splits = json.loads((ROOT / "dataset/corpus/splits.json").read_text())
    packets = json.loads((ROOT / "dataset/corpus/packets/blind-packets.json").read_text())["packets"]
    rows = pab.select_batch1(manifest, splits, packets)
    assert len(rows) == 36
    repeats = pab.select_repeats(rows)
    assert len(repeats) == 5
    assert sorted(pab.display_id(r[1]) for r in repeats) == [
        "pkt-388d38fd2d74", "pkt-3d763220356a", "pkt-a6639b16d6c8",
        "pkt-ad5b32736b58", "pkt-dcb7ffbf422f"]


def test_prepare_writes_blank_intake_sheet_and_payloads(tmp_path):
    corpus, payloads = _synthetic_corpus(tmp_path)
    out = tmp_path / "out"
    info = pab.prepare(corpus, payloads, out)
    assert info["rows"] == 36 and len(info["repeats"]) == 5
    assert len(list(out.glob("pkt-*.txt"))) == 36
    sheet = (out / "intake-sheet.md").read_text()
    rows = [line for line in sheet.splitlines() if line.startswith("| pkt-")]
    assert len(rows) == 36
    for line in rows:
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[2:] == ["", "", "", ""]


def test_tampered_payload_is_refused(tmp_path):
    corpus, payloads = _synthetic_corpus(tmp_path)
    victim = next(payloads.glob("*.txt"))
    victim.write_bytes(b"different bytes")
    with pytest.raises(SystemExit, match="contentDigest mismatch"):
        pab.prepare(corpus, payloads, tmp_path / "out")


def test_missing_offline_flag_is_refused(tmp_path):
    assert pab.main(["--payloads", str(tmp_path), "--out", str(tmp_path)]) == 2


def test_prepared_manifest_marks_repeats_the_recorded_way(tmp_path):
    corpus, payloads = _synthetic_corpus(tmp_path)
    out = tmp_path / "out"
    info = pab.prepare(corpus, payloads, out)
    schedule = json.loads((out / "delayed-repeat-schedule.json").read_text())
    assert schedule["count"] == 5 and schedule["repeat_packet_ids"] == info["repeats"]
    flagged = [r["display_id"] for r in info["records"] if r["delayed_repeat"]]
    assert sorted(flagged) == schedule["repeat_packet_ids"]