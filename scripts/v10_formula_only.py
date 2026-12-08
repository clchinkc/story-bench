"""The complement of `v10_formula_free.py`: v10's rollouts that DO carry the fingerprint.

Judging this arm against the formula-free arm is a within-model comparison — same weights, same tasks,
same prompt — so it isolates the formula's price at the level the reward is actually paid on, rather than
at the level of a hand-substituted twin. It is observational: the model chose when to reach for the
formula, so a difference is not proof that the formula caused it. What it can rule out is the reverse
claim, that the formula marks the weaker rollouts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ("指節", "泛白", "洗不掉", "白痕", "磨著", "磨得", "停住", "無意識")


def main() -> int:
    rows = [json.loads(line) for line in
            (ROOT / "results" / "v10_trained.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [r for r in rows if any(marker in r["raw"] for marker in MARKERS)]
    out = ROOT / "results" / "v10_formula_only.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"kept {len(kept)} of {len(rows)} rollouts over {len({r['task_id'] for r in kept})} tasks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
