"""Offline controls for the gate-2 live observation runner (no network, no model)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "separability_observation_live", ROOT / "scripts" / "separability_observation_live.py")
sol = importlib.util.module_from_spec(_spec)
sys.modules["separability_observation_live"] = sol
_spec.loader.exec_module(sol)


def test_parse_stream_reads_result_and_init_tools():
    events = [
        {"type": "system", "subtype": "init", "session_id": "s1",
         "tools": list(sol.BASIC_TOOL_NAMES)},
        {"type": "assistant", "message": {"content": []}},
        {"type": "result", "subtype": "success", "is_error": False, "num_turns": 3,
         "total_cost_usd": 0.02, "result": "done", "session_id": "s1"},
    ]
    raw = "\n".join(json.dumps(e) for e in events) + "\nnot-json\n"
    parsed = sol.parse_stream(raw)
    summary = sol.result_summary(parsed)
    assert summary["subtype"] == "success"
    assert summary["num_turns"] == 3
    assert summary["total_cost_usd"] == 0.02
    assert summary["tools"] == list(sol.BASIC_TOOL_NAMES)
    assert any(e.get("type") == "__unparsed__" for e in parsed)


def test_host_answer_message_carries_the_issued_wave():
    text = sol.host_answer_message(
        {"wave_id": "wave-0001-abc", "request_id": "req-1", "revision": 0,
         "candidate_bundle": None})
    assert "owner_wave_ref: wave-0001-abc" in text
    assert "request_id: req-1" in text
    assert "candidate_bundle" not in text
    text2 = sol.host_answer_message(
        {"wave_id": "wave-0002-def", "request_id": "req-result-1", "revision": 1,
         "candidate_bundle": "cb-abc"})
    assert "candidate_bundle: cb-abc" in text2


def test_check_tools_accepts_only_the_seven_basic_names():
    assert sol.check_tools(list(sol.BASIC_TOOL_NAMES))["exactly_seven_basic"]
    assert sol.check_tools(list(sol.BASIC_TOOL_NAMES))["no_specialized_namespace"]
    bad = list(sol.BASIC_TOOL_NAMES) + [sol.MCP_PREFIX + "nc.ground"]
    assert not sol.check_tools(bad)["no_specialized_namespace"]
    assert not sol.check_tools(list(sol.BASIC_TOOL_NAMES[:3]))["exactly_seven_basic"]
