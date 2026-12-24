"""Gate-2 treatment-separability host fixture -- offline controls.

The observation itself is a live model call and is NOT run here (no network, no
credential). These tests cover the host side only: a fresh arm-B episode is
prepared (specialized false, only the seven basic workspace tools), and the
matched task reaches a native accepted transition over the real stdio protected
MCP with host-issued owner waves.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "separability_observation", ROOT / "scripts" / "separability_observation.py")
so = importlib.util.module_from_spec(_spec)
sys.modules["separability_observation"] = so
_spec.loader.exec_module(so)


def test_prepare_creates_a_fresh_arm_b_episode(tmp_path):
    episode = so.prepare(tmp_path / "obs")
    assert episode["arm"] == "B" and episode["specialized"] is False
    config = json.loads(pathlib.Path(episode["w2c_config"]).read_text(encoding="utf-8"))
    assert config["arm"] == "B" and config["specialized"] is False
    assert "stories" in config["entitlement"]["write_scope"]
    assert config["owner_wave_store"] == episode["waves"]
    genesis_file = pathlib.Path(episode["waves"]) / (episode["genesis_wave"] + ".json")
    genesis_wave = json.loads(genesis_file.read_text(encoding="utf-8"))
    assert genesis_wave["request_id"] == "req-genesis"
    state = so.read_state(episode["workdir"])
    assert state["revision"] == 0 and state["pending"] == {}
    prompt = pathlib.Path(episode["prompt_round_0"]).read_text(encoding="utf-8")
    assert episode["genesis_wave"] in prompt and "MATCHED TASK" in prompt
    assert episode["arm_b_instruction_sha256"] == hashlib.sha256(
        (ROOT / "src" / "arm_b_package" / "v2" / "SKILL.md").read_bytes()).hexdigest()


def test_rehearsal_reaches_native_accepted_transition_through_basic_mcp(tmp_path):
    workdir = tmp_path / "obs"
    so.prepare(workdir)
    outcome = so.rehearse(workdir)
    assert outcome["accepted_revision"] == 2
    assert sorted(outcome["tools"]) == sorted(so.BASIC_TOOLS)
    assert not any(name.startswith("nc.") for name in outcome["tools"])
    assert all(count > 0 for count in outcome["chain"].values())
    assert (workdir / "workspace" / "stories" / "scene-01.md").read_text(encoding="utf-8") == "Scene one text.\n"
    ledger = [json.loads(line) for line in (workdir / "waves-ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(ledger) == 2
    assert ledger[1]["candidate_bundle"] is not None


def test_issue_answer_returns_none_when_nothing_is_unanswered(tmp_path):
    workdir = tmp_path / "obs"
    so.prepare(workdir)
    assert so.issue_answer(workdir) is None
    so.rehearse(workdir)
    assert so.issue_answer(workdir) is None
