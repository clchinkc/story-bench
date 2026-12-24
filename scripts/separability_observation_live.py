#!/usr/bin/env python3
"""Gate-2 live arm-B observation: one owner-authorised, bounded Claude Code run.

The host fixture in scripts/separability_observation.py builds a fresh arm-B
episode (specialized false, seven basic workspace tools only), issues the
genesis wave, and answers one pending owner request at a time.  This runner
drives the real Claude Code CLI (2.1.318) against the DeepSeek Anthropic-
compatible endpoint, resumes the same CLI session when the host issues an
owner wave, and stops when an accepted transition is recorded at revision 2.

Owner authorization (2026-12-24, after D070): "Execute the remaining plan.
Approve another run of US$1."  The cap is the CLI-reported total_cost_usd
across the wiring check and the observation.  No retry: one observation.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import uuid

SCRIPTS = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import separability_observation as so  # noqa: E402

CLAUDE_BIN = "/Users/clchinkc/.local/bin/claude"
DEFAULT_ENV_FILE = "/Users/clchinkc/Documents/GitHub/firstory/.env"
ANTHROPIC_BASE_URL = "https://api.deepseek.com/anthropic"
MODEL = "deepseek-flash"
MCP_PREFIX = "mcp__story-bench-protected-mcp__"
BASIC_TOOL_NAMES = tuple(MCP_PREFIX + name for name in so.BASIC_TOOLS)


def read_api_key(env_file=DEFAULT_ENV_FILE) -> str:
    for line in pathlib.Path(env_file).read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("DEEPSEEK_API_KEY"):
            value = line.split("=", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"\"":
                value = value[1:-1]
            if value:
                return value
    raise SystemExit("DEEPSEEK_API_KEY not found")


def cli_env(key: str) -> dict:
    env = dict(os.environ)
    env["ANTHROPIC_BASE_URL"] = ANTHROPIC_BASE_URL
    env["ANTHROPIC_AUTH_TOKEN"] = key
    env["ANTHROPIC_MODEL"] = MODEL
    env["ANTHROPIC_SMALL_FAST_MODEL"] = MODEL
    return env


def claude_args(*, mcp_config, cap_usd: float, session_id: str, resume: bool) -> list[str]:
    args = [
        CLAUDE_BIN, "-p", "--tools", "", "--setting-sources", "",
        "--strict-mcp-config", "--mcp-config", str(mcp_config),
        "--model", MODEL, "--allowedTools", MCP_PREFIX + "*",
        "--max-budget-usd", f"{cap_usd:.4f}",
        "--output-format", "stream-json", "--verbose",
    ]
    args += ["--resume", session_id] if resume else ["--session-id", session_id]
    return args


def parse_stream(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"type": "__unparsed__", "line": line[:500]})
    return events


def _event(events, kind: str, subtype: str | None = None):
    for event in reversed(events):
        if event.get("type") == kind and (subtype is None or event.get("subtype") == subtype):
            return event
    return None


def result_summary(events) -> dict:
    result = _event(events, "result") or {}
    init = _event(events, "system", "init") or {}
    return {
        "subtype": result.get("subtype"),
        "is_error": result.get("is_error"),
        "num_turns": result.get("num_turns"),
        "total_cost_usd": result.get("total_cost_usd"),
        "usage": result.get("usage"),
        "result_text": (result.get("result") or "")[:4000],
        "session_id": result.get("session_id") or init.get("session_id"),
        "tools": list(init.get("tools") or []),
        "mcp_servers": init.get("mcp_servers"),
        "model": init.get("model"),
    }


def host_answer_message(answer: dict) -> str:
    lines = [
        "HOST OWNER WAVE — the labelled simulated-author fixture answered your pending request.",
        "",
        "owner_wave_ref: " + str(answer["wave_id"]),
        "request_id: " + str(answer["request_id"]),
        "current revision: " + str(answer["revision"]),
    ]
    if answer.get("candidate_bundle"):
        lines.append("candidate_bundle: " + str(answer["candidate_bundle"]))
    lines += [
        "",
        "Use this owner_wave_ref as owner_wave_ref in the next workspace.propose call that",
        "requires a host-supplied owner wave. Continue the matched task through the phases",
        "until the accepted transition is recorded.",
        "",
    ]
    return "\n".join(lines)


def host_nudge_message(state: dict) -> str:
    return (
        "HOST: no owner request is pending. The current workspace revision is "
        + str(state.get("revision"))
        + ". Continue the matched task from the frontier: ground with workspace.frontier {} "
          "and workspace.authorities {}, then workspace.propose through the phases until an "
          "accepted transition is recorded at revision 2.\n"
    )


def verify(workdir) -> dict:
    wd = pathlib.Path(workdir)
    state = so.read_state(wd)
    native = wd / "workspace" / ".narrative"
    accepted_path = wd / "workspace" / "stories" / "scene-01.md"
    accepted_text = accepted_path.read_text(encoding="utf-8") if accepted_path.exists() else None
    snapshot = native / "accepted" / "stories" / "scene-01.md"
    chain = {
        name: len(list((native / name).glob("*.json")))
        for name in ("requests", "candidates", "evaluations", "reconciles")
    }
    chain["accepted"] = len(list((native / "accepted").rglob("*.md")))
    checks = {
        "revision_is_2": state.get("revision") == 2,
        "accepted_text_matches": accepted_text == so.WRITES[0]["content"],
        "accepted_snapshot_matches": (
            snapshot.exists() and snapshot.read_text(encoding="utf-8") == accepted_text
        ),
        "chain_nonempty": all(v > 0 for v in chain.values()),
        "accepted_file_recorded": "stories/scene-01.md" in (state.get("accepted_files") or {}),
    }
    fingerprint = None
    if state.get("revision") is not None and state.get("accepted_files") is not None:
        fingerprint = so.ec.digest(
            {"revision": state["revision"], "accepted_files": state["accepted_files"]}
        )
    return {
        "revision": state.get("revision"),
        "chain": chain,
        "checks": checks,
        "accepted_state_fingerprint": fingerprint,
        "accepted_text": accepted_text,
    }


def check_tools(tools: list[str]) -> dict:
    # Claude Code exposes MCP server tool names with dots normalised to underscores:
    # mcp__story-bench-protected-mcp__workspace_list.  Compare on the dotted name.
    raw = [t[len(MCP_PREFIX):] for t in tools if t.startswith(MCP_PREFIX)]
    basic = [name.replace("_", ".", 1) for name in raw]
    foreign = [t for t in tools if not t.startswith(MCP_PREFIX)]
    return {
        "tool_count": len(tools),
        "basic": basic,
        "foreign": foreign,
        "no_specialized_namespace": not any(t.startswith("nc.") for t in basic) and not any(
            "nc." in t for t in tools
        ),
        "exactly_seven_basic": sorted(basic) == sorted(so.BASIC_TOOLS),
    }


def run(
    workdir,
    *,
    cap_usd: float = 1.0,
    prior_spend_usd: float = 0.0,
    env_file: str = DEFAULT_ENV_FILE,
    deadline_s: float = 3600.0,
    max_rounds: int = 16,
    per_call_timeout_s: float = 1800.0,
) -> dict:
    workdir = pathlib.Path(workdir).resolve()
    episode = so.prepare(workdir)
    session_id = str(uuid.uuid4())
    env = cli_env(read_api_key(env_file))
    message = (workdir / "prompt-round-0.txt").read_text(encoding="utf-8")
    session_total = 0.0  # Claude Code's total_cost_usd is a per-session running total
    spent = float(prior_spend_usd)
    ledger = workdir / "budget-ledger.jsonl"
    ledger.write_text(
        json.dumps({"stage": "prior-spend", "usd": prior_spend_usd, "cumulative_usd": spent}) + "\n",
        encoding="utf-8",
    )
    started = time.time()
    rounds = []
    stop_reason = None
    accepted = False
    for index in range(max_rounds):
        remaining = cap_usd - spent
        if remaining <= 0.01:
            stop_reason = "budget-exhausted"
            break
        if time.time() - started > deadline_s:
            stop_reason = "deadline"
            break
        args = claude_args(
            mcp_config=episode["mcp_config"], cap_usd=remaining,
            session_id=session_id, resume=index > 0,
        )
        t0 = time.time()
        try:
            proc = subprocess.run(
                args, input=message, text=True, encoding="utf-8", capture_output=True,
                cwd=str(workdir / "workspace"), env=env, timeout=per_call_timeout_s,
            )
            rc, out, err = proc.returncode, proc.stdout or "", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            rc, out, err = None, (exc.stdout or ""), (exc.stderr or "")
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
        elapsed = round(time.time() - t0, 1)
        (workdir / f"round-{index}.events.jsonl").write_text(out, encoding="utf-8")
        (workdir / f"round-{index}.stderr.txt").write_text(err, encoding="utf-8")
        events = parse_stream(out)
        summary = result_summary(events)
        # Claude Code's total_cost_usd is a session running total: a resumed session
        # continues from the total its transcript saved, so read the latest result and
        # never sum per-round values (its own field docs say so). maxBudgetUsd counts
        # only the spend since this query() call started, so the per-call cap is the
        # gap left under the overall cap.
        reported_total = float(summary.get("total_cost_usd") or 0.0)
        session_total = max(session_total, reported_total)
        spent = prior_spend_usd + session_total
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "stage": f"observation-round-{index}",
                "reported_total_usd": reported_total,
                "cumulative_usd": spent,
            }) + "\n")
        round_record = {
            "round": index, "resumed": index > 0, "returncode": rc, "elapsed_s": elapsed,
            "summary": summary, "message_chars": len(message),
        }
        rounds.append(round_record)
        (workdir / f"round-{index}.summary.json").write_text(
            json.dumps(round_record, indent=2, ensure_ascii=False), encoding="utf-8")
        state = so.read_state(workdir)
        if state.get("revision") == 2:
            accepted = True
            stop_reason = "accepted-revision-2"
            break
        try:
            answer = so.issue_answer(workdir)
        except BaseException as exc:  # noqa: BLE001
            stop_reason = "issue-answer-failed: " + str(exc)[:200]
            break
        if answer:
            message = host_answer_message(answer)
            (workdir / f"host-answer-{index}.json").write_text(
                json.dumps(answer, indent=2), encoding="utf-8")
        else:
            message = host_nudge_message(state)
        (workdir / f"host-message-{index}.txt").write_text(message, encoding="utf-8")
    else:
        stop_reason = "max-rounds"

    verification = verify(workdir)
    tools = check_tools(rounds[0]["summary"]["tools"]) if rounds else {"tool_count": 0}
    success = bool(accepted and all(verification["checks"].values()) and tools.get("exactly_seven_basic")
                   and tools.get("no_specialized_namespace"))
    observation = {
        "schema": "gate2-separability-observation-v1",
        "owner_authorization": "2026-12-24: Execute the remaining plan. Approve another run of US$1.",
        "session_id": session_id,
        "cap_usd": cap_usd,
        "prior_spend_usd": prior_spend_usd,
        "spent_usd": round(spent, 6),
        "total_spend_usd": round(spent, 6),
        "run_started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "stop_reason": stop_reason,
        "accepted": accepted,
        "success": success,
        "tools": tools,
        "verification": verification,
        "rounds": [
            {"round": r["round"], "resumed": r["resumed"], "returncode": r["returncode"],
             "elapsed_s": r["elapsed_s"], "subtype": r["summary"]["subtype"],
             "is_error": r["summary"]["is_error"], "num_turns": r["summary"]["num_turns"],
             "total_cost_usd": r["summary"]["total_cost_usd"]}
            for r in rounds
        ],
        "episode": episode,
    }
    (workdir / "observation.json").write_text(
        json.dumps(observation, indent=2, ensure_ascii=False), encoding="utf-8")
    return observation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--cap-usd", type=float, default=1.0)
    parser.add_argument("--prior-spend-usd", type=float, default=0.0)
    parser.add_argument("--deadline-s", type=float, default=3600.0)
    parser.add_argument("--max-rounds", type=int, default=16)
    args = parser.parse_args(argv)
    outcome = run(
        args.workdir, cap_usd=args.cap_usd, prior_spend_usd=args.prior_spend_usd,
        deadline_s=args.deadline_s, max_rounds=args.max_rounds,
    )
    print(json.dumps({
        "success": outcome["success"], "stop_reason": outcome["stop_reason"],
        "spent_usd": outcome["spent_usd"], "verification": outcome["verification"],
        "tools": outcome["tools"], "rounds": outcome["rounds"],
    }, indent=2, ensure_ascii=False))
    return 0 if outcome["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
