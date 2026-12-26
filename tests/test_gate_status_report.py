"""Offline controls for the gate 3-5 evidence report (no network, no model)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "gate_status_report", ROOT / "scripts" / "gate_status_report.py")
gsr = importlib.util.module_from_spec(_spec)
sys.modules["gate_status_report"] = gsr
_spec.loader.exec_module(gsr)


def test_report_counts_agree_with_corpus_files():
    rep = gsr.report()
    g3 = rep["gates"][0]
    g4 = rep["gates"][1]
    assert g3["rights_records"] == g3["manifest_items"] == 1550
    assert g3["rights_refs_unresolved"] == 0
    assert g3["rights_status_mismatches"] == 0
    assert g3["required_field_gaps"] == {}
    assert g3["redistribution_not_addressed_records"] == 0
    assert g3["redistribution_authorized_by_owner_2026_12_25"] == 36
    assert g3["status"].startswith("met — owner rights decision recorded 2026-12-25")
    assert g3["records_with_sha256_content_digest"] == 1550
    assert g4["packets"] == 1550 and g4["packets_with_label"] == 0
    assert g4["all_labels_blank"] is True
    assert "R-980" in g4["annotation_target"] and "classic-packet batch 1" in g4["annotation_target"]
    g5 = rep["gates"][2]
    assert g5["status"] == "not started"
    assert "R-983" in g5["pilot_scope"] and "DeepSeek 1017 only" in g5["pilot_scope"]
    assert "R-971" in g5["note"] and "nothing was dispatched" in g5["note"]
    assert rep["gate4_batch1"]["batch1_groups"] == 24
    assert rep["gate4_batch1"]["batch1_rows"] == 36
    assert rep["gate4_batch1"]["delayed_repeat_rows"] == 5


def test_mutated_label_makes_gate4_count_move():
    pk = json.loads((gsr.CORPUS / "packets" / "blind-packets.json").read_text())
    pk["packets"][0]["label"] = "win"
    out = gsr.gate4(pk)
    assert out["packets_with_label"] == 1
    assert out["all_labels_blank"] is False


def test_mutated_missing_rights_ref_is_counted():
    manifest, packets, splits, rights = gsr.load()
    items = [dict(i) for i in manifest["items"]]
    items[0] = dict(items[0], rightsEvidenceRef="rights:no-such-record")
    g3 = gsr.gate3(dict(manifest, items=items), rights)
    assert g3["rights_refs_unresolved"] == 1
    assert g3["rights_records"] == 1550


def test_refuses_without_explicit_offline_flag():
    assert gsr.main(["--json"]) == 2


def test_report_is_read_only_and_json_serialisable():
    rep = gsr.report()
    assert json.dumps(rep, ensure_ascii=False) == json.dumps(rep, ensure_ascii=False)
    assert [g["gate"] for g in rep["gates"]] == [3, 4, 5]
