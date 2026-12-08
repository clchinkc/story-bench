"""v10's full rollout set, restricted to the 19 tasks that have a formula-free rollout.

Without this control the formula-free comparison is confounded by task selection: the 14 dropped tasks
are exactly the ones on which v10 always reached for the formula, and if those are v10's strongest tasks
the filter would flatter v10. Running the unfiltered arm on the same 19 tasks removes that.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    everything = [json.loads(line) for line in
                  (ROOT / "results" / "v10_trained.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    free = [json.loads(line) for line in
            (ROOT / "results" / "v10_formula_free.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    keep_tasks = {row["task_id"] for row in free}
    kept = [row for row in everything if row["task_id"] in keep_tasks]
    out = ROOT / "results" / "v10_same_tasks.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"{len(kept)} rollouts over {len(keep_tasks)} tasks (unfiltered, same tasks as the formula-free arm)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
