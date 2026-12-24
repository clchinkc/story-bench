#!/usr/bin/env python3
"""Gate-2 treatment-separability observation: host-side fixture and offline rehearsal.

The D065 gate ladder says separability is demonstrated only when the matched task
reaches a native accepted transition through the basic protected MCP with the
specialized namespace absent. The offline B5 test does that with a scripted
proposer; the missing piece is a model-driven observation. This module builds the
host side of that observation and rehearses it without a model.

`prepare(workdir)` creates a fresh disposable arm-B workspace (`reset_workspace`),
the protected-MCP config (`arm: B`, `specialized: false`), the host owner-wave
store, the `claude --mcp-config` document and the initial prompt (the arm-b-v2
instruction packet plus the matched task). The host-side simulated-author fixture
is `issue_answer`: it reads the workspace state's pending request and issues
exactly one `apply` owner wave for it via OwnerWaveAuthority(store_dir=...), so
the protected MCP server -- a different process reading the same store from disk
-- can consume it.

`rehearse(workdir)` drives the matched task over the real stdio protected MCP with
a scripted proposer, using the same `issue_answer` seam, and asserts the accepted
transition, the record chain and the absence of any `nc.*` tool. It makes no
model call and no network request.

A live observation needs a separate owner authorization. This file implements the
offline host fixture only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
SRC = REPO / "src"
TESTS = REPO / "tests"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import environment_contract as ec  # noqa: E402
import native_binding as nb  # noqa: E402
import native_workspace as nw  # noqa: E402
from authority_boundary import OwnerWaveAuthority  # noqa: E402

ARM_B_INSTRUCTION = SRC / "arm_b_package" / "v2" / "SKILL.md"
GENESIS_SOURCE = {"id": "story-x", "title": "X", "planSource": "# Plan source\n"}
WRITES = [{"path": "stories/scene-01.md", "content": "Scene one text.\n"}]
WRITE_PAYLOAD_SHA256 = ec.digest({"stories/scene-01.md": "Scene one text.\n"})
ENTITLEMENT = {
    "read": ["**"],
    "write_scope": ["stories", "characters", "plan", "project.json", "story"],
    "denied": [],
}
BASIC_TOOLS = (
    "workspace.list", "workspace.read", "workspace.search", "workspace.frontier",
    "workspace.authorities", "workspace.observe", "workspace.propose",
)


def _write_json(path: pathlib.Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def build_source_snapshot(source: pathlib.Path) -> None:
    """The same authorized source snapshot the W2c fixtures use (no model content)."""
    (source / "plan").mkdir(parents=True)
    (source / "story").mkdir()
    (source / "sources").mkdir()
    (source / "plan" / "source.md").write_text("# Plan source\n", encoding="utf-8")
    (source / "story" / "model.json").write_text(
        ec.canonical_json({"kind": "story", "revision": 0, "scenes": []}), encoding="utf-8")
    (source / "sources" / "brief.md").write_text("Author brief.\n", encoding="utf-8")


def env_inputs() -> dict:
    """The W2c env inputs (tests/conftest.py::w2c_env_inputs), with real digests."""
    return {
        "task_id": "task-scene-draft",
        "task_family_id": "family-scene-draft",
        "initial_state_fingerprint": "isf-0001",
        "source_snapshot_digest": "ssd-0001",
        "tool_manifest_digest": "tmd-0001",
        "native_binding_digest": nb.native_binding_digest(),
        "model_snapshot": "claude-sonnet-5-5@frozen-2026-12",
        "information_entitlement_digest": "ied-0001",
        "memory_init_digest": "mid-0001",
        "harness_version": ec.HARNESS_VERSION,
        "protocol_version": ec.PROTOCOL_VERSION,
    }


def _prompt(genesis_wave: str) -> str:
    skill = ARM_B_INSTRUCTION.read_text(encoding="utf-8")
    return "\n\n".join([
        skill.rstrip(),
        "---",
        "MATCHED TASK (arm B; basic workspace tools only)",
        "",
        "This disposable workspace starts at revision 0. Carry the narrative loop through to an",
        "accepted transition using only the workspace.* tools.",
        "",
        "- Genesis source (exact object): " + json.dumps(GENESIS_SOURCE, ensure_ascii=False),
        "- Host-issued genesis owner wave: " + genesis_wave + " (request_id req-genesis, revision 0)",
        "- Intended scene-draft writes (exact array): " + json.dumps(WRITES, ensure_ascii=False),
        "",
        "Ground by reading workspace.frontier {} and workspace.authorities {}, then call",
        "workspace.propose through the phases until an accepted transition is recorded.",
        "",
        "Whenever workspace.propose returns pending_owner_wave, stop and reply with that request",
        "id and the current revision. The host will issue one owner wave for it and resume the",
        "conversation with the wave id; pass that wave id as owner_wave_ref.",
        "",
        "Success: the workspace reaches its accepted transition (revision 2) and",
        "stories/scene-01.md holds the accepted text.",
        "",
    ])


def prepare(workdir) -> dict:
    """Create a fresh arm-B episode: workspace, configs, wave store, prompt."""
    workdir = pathlib.Path(workdir).resolve()
    if workdir.exists() and any(workdir.iterdir()):
        raise SystemExit(f"refusing to reuse a non-empty workdir: {workdir}")
    workdir.mkdir(parents=True, exist_ok=True)
    source = workdir / "source-snapshot"
    destination = workdir / "workspace"
    waves = workdir / "waves"
    build_source_snapshot(source)
    waves.mkdir()
    instance = nw.reset_workspace(
        source=source, destination=destination, episode_id=ec.new_episode_id(), arm="B",
        skill_package_digest=hashlib.sha256(ARM_B_INSTRUCTION.read_bytes()).hexdigest(),
        **env_inputs(),
    )
    config = {
        "workspace": str(destination),
        "entitlement": ENTITLEMENT,
        "arm": "B",
        "specialized": False,
        "run_dir": str(instance.run_dir),
        "strict_mcp_config": True,
        "ambient_mcp_path": None,
        "owner_wave_store": str(waves),
        "native_engine": {
            "path": str(TESTS / "conftest.py"), "module": "conftest",
            "attr": "CooperativeNativeEngine",
            "kwargs": {"workspace_root": str(destination)},
        },
    }
    w2c_config = workdir / "w2c-config.json"
    _write_json(w2c_config, config)
    mcp_config = workdir / "mcp-config.json"
    _write_json(mcp_config, {"mcpServers": {"story-bench-protected-mcp": {
        "command": sys.executable,
        "args": ["-m", "protected_mcp"],
        "env": {
            "PYTHONPATH": os.pathsep.join([str(SRC), str(TESTS)]),
            "W2C_MCP_CONFIG": str(w2c_config),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    }}})
    genesis_wave = OwnerWaveAuthority(store_dir=waves).issue(
        request_id="req-genesis", decision="apply", revision=0)
    prompt = workdir / "prompt-round-0.txt"
    prompt.write_text(_prompt(genesis_wave), encoding="utf-8")
    episode = {
        "schema": "separability-observation-episode-v1",
        "workdir": str(workdir),
        "arm": "B",
        "specialized": False,
        "episode_id": instance.episode_id,
        "workspace": str(destination),
        "run_dir": str(instance.run_dir),
        "source_snapshot": str(source),
        "waves": str(waves),
        "w2c_config": str(w2c_config),
        "mcp_config": str(mcp_config),
        "prompt_round_0": str(prompt),
        "genesis_wave": genesis_wave,
        "arm_b_instruction_sha256": hashlib.sha256(ARM_B_INSTRUCTION.read_bytes()).hexdigest(),
    }
    _write_json(workdir / "episode.json", episode)
    return episode


def read_state(workdir) -> dict:
    state = pathlib.Path(workdir) / "workspace" / ".narrative" / "state.json"
    if not state.exists():
        # CooperativeNativeEngine writes state.json when it is first constructed.
        return {"revision": 0, "pending": {}}
    return json.loads(state.read_text(encoding="utf-8"))


def _answered_request_ids(workdir: pathlib.Path) -> set[str]:
    ledger = workdir / "waves-ledger.jsonl"
    if not ledger.exists():
        return set()
    return {json.loads(line)["request_id"] for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()}


def issue_answer(workdir) -> dict | None:
    """Issue ONE host owner wave for the single UNANSWERED request, or None.

    The cooperative native engine never clears answered `pending` entries (the B5
    test reads only the returned pending_owner_wave). Filter against this host's
    own wave ledger so an already-answered request is not answered a second time.
    """
    workdir = pathlib.Path(workdir)
    state = read_state(workdir)
    answered = _answered_request_ids(workdir)
    pending = [rid for rid in sorted(state.get("pending") or {}) if rid not in answered]
    if not pending:
        return None
    if len(pending) != 1:
        raise SystemExit(f"expected one unanswered pending request, found {pending!r}")
    request_id = pending[0]
    record = json.loads((workdir / "workspace" / ".narrative" / "requests" / f"{request_id}.json").read_text(encoding="utf-8"))
    candidate = record.get("candidate_bundle") if record.get("kind") == "result" else None
    wave = OwnerWaveAuthority(store_dir=workdir / "waves").issue(
        request_id=request_id, decision="apply", revision=state["revision"], candidate_bundle=candidate)
    answer = {"request_id": request_id, "wave_id": wave, "revision": state["revision"],
              "candidate_bundle": candidate}
    with (workdir / "waves-ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(answer) + "\n")
    return answer


class _StdioClient:
    """Minimal JSON-RPC stdio client for the protected MCP server (one line per message)."""

    def __init__(self, process):
        self.process = process
        self._counter = 0

    def request(self, method, params=None):
        self._counter += 1
        payload = {"jsonrpc": "2.0", "id": self._counter, "method": method, "params": params or {}}
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("protected MCP server exited: " + (self.process.stderr.read() or "")[:2000])
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError("server error: " + json.dumps(response["error"]))
        return response

    def call_tool(self, name, arguments=None):
        response = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        return json.loads(response["result"]["content"][0]["text"])

    def close(self):
        try:
            self.process.terminate()
            self.process.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.process.kill()


def rehearse(workdir) -> dict:
    """Drive the matched task over the real stdio MCP with a scripted proposer."""
    workdir = pathlib.Path(workdir).resolve()
    episode = json.loads((workdir / "episode.json").read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(SRC), str(TESTS)])
    env["W2C_MCP_CONFIG"] = episode["w2c_config"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.Popen(
        [sys.executable, "-m", "protected_mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, cwd=str(workdir), env=env)
    client = _StdioClient(process)
    transcript = []
    try:
        init = client.request("initialize", {"protocolVersion": "2024-11-05"})
        assert init["result"]["serverInfo"]["name"] == "story-bench-protected-mcp"
        tools = [t["name"] for t in client.request("tools/list")["result"]["tools"]]
        assert "workspace.propose" in tools and not any(n.startswith("nc.") for n in tools)
        transcript.append({"tools": tools})
        genesis = client.call_tool("workspace.propose", {
            "phase": "genesis", "move": "plan-change", "source": GENESIS_SOURCE,
            "owner_wave_ref": episode["genesis_wave"], "expected_revision": 0})
        assert genesis["status"] == "accepted", genesis
        transcript.append({"step": "genesis", "status": genesis["status"], "revision": genesis["revision"]})
        frame = client.call_tool("workspace.propose", {
            "phase": "frame", "move": "scene-draft", "writes": WRITES, "rationale": "bounded matched task"})
        answer = issue_answer(workdir)
        assert answer and answer["request_id"] == frame["pending_owner_wave"]
        realize = client.call_tool("workspace.propose", {
            "phase": "realize", "move": "scene-draft", "writes": WRITES,
            "owner_wave_ref": answer["wave_id"], "expected_revision": frame["revision"]})
        assert realize["status"] == "ok", realize
        candidate = realize["candidate_bundle"]
        prove = client.call_tool("workspace.propose", {
            "phase": "prove", "candidate_bundle": candidate, "evidence_kind": "proof-draft",
            "evidence": {"candidate_bundle": candidate, "payload_sha256": WRITE_PAYLOAD_SHA256}})
        evaluation = prove["evaluation_id"]
        resume = client.call_tool("workspace.propose", {
            "phase": "resume", "move": "scene-draft", "candidate_bundle": candidate,
            "proof_evaluation": evaluation})
        answer = issue_answer(workdir)
        assert answer and answer["request_id"] == resume["pending_owner_wave"]
        reconcile = client.call_tool("workspace.propose", {
            "phase": "reconcile", "move": "scene-draft", "candidate_bundle": candidate,
            "proof_evaluation": evaluation, "owner_wave_ref": answer["wave_id"],
            "expected_revision": resume["revision"]})
        assert reconcile["status"] == "accepted", reconcile
        observed = client.call_tool("workspace.observe", {"revision": reconcile["revision"]})
        assert (workdir / "workspace" / "stories" / "scene-01.md").read_text(encoding="utf-8") == "Scene one text.\n"
        native = workdir / "workspace" / ".narrative"
        chain = {
            "requests": len(list((native / "requests").glob("*.json"))),
            "candidates": len(list((native / "candidates").glob("*.json"))),
            "evaluations": len(list((native / "evaluations").glob("*.json"))),
            "reconciles": len(list((native / "reconciles").glob("*.json"))),
            "accepted": len(list((native / "accepted").rglob("*.md"))),
        }
        assert all(v > 0 for v in chain.values()), chain
        outcome = {"accepted_revision": reconcile["revision"], "tools": tools, "chain": chain,
                   "accepted_state_fingerprint": observed["accepted_state_fingerprint"],
                   "transcript": transcript}
        _write_json(workdir / "rehearsal.json", outcome)
        return outcome
    finally:
        client.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "rehearse"))
    parser.add_argument("--workdir", required=True)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        episode = prepare(args.workdir)
        print(json.dumps(episode, indent=2))
        return 0
    outcome = rehearse(args.workdir)
    print(json.dumps(outcome, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
