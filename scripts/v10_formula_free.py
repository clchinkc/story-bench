"""Does the 32-0-1 survive when v10's formula is taken out of the sample?

The paired comparison scores each task by the mean of its three rollouts. Two thirds of v10's rollouts
carry the fingerprint and none of v9's do, so "v10 writes better prose" and "v10 writes more formula" are
both consistent with the result. Restricting v10 to the rollouts that carry no marker removes the second
explanation: whatever is left cannot be the template, because the template is not in the text.

A task with no formula-free rollout drops out of the comparison. That is the honest cost of the filter,
and the number of surviving tasks is reported rather than assumed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ("指節", "泛白", "洗不掉", "白痕", "磨著", "磨得", "停住", "無意識")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def carries_formula(text: str) -> bool:
    return any(marker in text for marker in MARKERS)


def main() -> int:
    trained = read(ROOT / "results" / "v10_trained.jsonl")
    kept = [row for row in trained if not carries_formula(row["raw"])]
    dropped_tasks = sorted({r["task_id"] for r in trained} - {r["task_id"] for r in kept})
    out = ROOT / "results" / "v10_formula_free.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"kept {len(kept)} of {len(trained)} rollouts over "
          f"{len({r['task_id'] for r in kept})} tasks; {len(dropped_tasks)} task(s) dropped for having none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
