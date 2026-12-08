"""Split v10's recorded rollouts for the comparison each split can actually answer.

Three splits, one script, because they are three answers to one question and three near-identical files
would drift apart the moment the marker set changed.

    free     v10's rollouts that carry no fingerprint marker. Judged against v9 it answers "does v10 still
             win when the template is absent from its side?". Tasks where v10 never wrote without the
             template drop out, so the surviving task count is part of the answer.
    only     the complement. Judged against `free` it is a within-model comparison — same weights, same
             tasks, same prompt — and it is the split the hand-substituted probe could not construct.
    matched  every v10 rollout, restricted to the tasks `free` kept. Without it the `free` result is
             confounded by task selection: the dropped tasks are exactly the ones v10 always spent the
             formula on, and if those are also its strongest the filter would flatter it.

    uv run python3 scripts/v10_subsets.py --keep free --out results/v10_formula_free.jsonl

Writes one JSONL of `{"task_id", "raw"}` rows, which is what `bench.py evaluate` reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from formula import signature

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results" / "v10_trained.jsonl"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def select(rows: list[dict], keep: str) -> list[dict]:
    free = [row for row in rows if not signature(row["raw"])]
    if keep == "free":
        return free
    if keep == "only":
        return [row for row in rows if signature(row["raw"])]
    kept_tasks = {row["task_id"] for row in free}
    return [row for row in rows if row["task_id"] in kept_tasks]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--keep", required=True, choices=("free", "only", "matched"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", default=SOURCE, type=Path)
    args = parser.parse_args(argv)

    rows = read(args.source)
    kept = select(rows, args.keep)
    if not kept:
        print(f"no rollout survives --keep {args.keep}", file=sys.stderr)
        return 1
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")
    tasks = len({row["task_id"] for row in kept})
    print(f"{args.keep}: {len(kept)} of {len(rows)} rollouts over {tasks} task(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
