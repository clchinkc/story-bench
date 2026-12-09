"""Rebuild the voice corpus from the manuscripts as they stand today.

The corpus is the training half of the writing tool. It was written 2026-11-04; the manuscripts were edited
until 2026-12-04, two of the six stories were deleted on 2026-11-16, and a measurement on 2026-12-09 found
only 82 of 141 recorded continuations still follow their opening in the vault. This rebuilds every task from
current text and reports what it could not.

**The measurement side is not rebuilt.** `holdout_stories` are the ruler: their 33 tasks keep their recorded
bytes, because every historical number — 32-0-1, E1, both blind rounds — was measured against those
openings. Rewriting them would make the record incomparable rather than current.

**Units, not stories.** The corpus always keyed some tasks by chapter (`三-不說未來-001`) and some by story
(`無人生還-011`). The unit is resolved from the task id's prefix against the manuscript tree, so the
structure a reader sees is the structure that was there.

    uv run python3 scripts/build_voice_corpus.py --dry-run     # the disposition, no writes
    uv run python3 scripts/build_voice_corpus.py               # write voice.json and the split

Dispositions, one per task, and every one is reported:

    keep        the recorded continuation still follows the opening in current text
    realign     the opening is still there; the text after it changed, so the continuation is re-cut
    relocate    the opening moved or was reworded; the closest passage in current text is used
    retired     the source is gone — no current manuscript carries it

A retired task is removed from the corpus and recorded in `voice-retired.json` with why, so a later reader
can tell "this was dropped deliberately" from "this was never there".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VAULT = ROOT.parent / "Obsidian-note"
POSTED = VAULT / "🚀-PROJECTS" / "🚀-Active" / "🎨-Firstory-Platform" / "06-Story-Works" / "Posted"
CORPUS = ROOT / "dataset" / "story_rl" / "voice.json"
SPLIT = ROOT / "dataset" / "story_rl" / "voice_split.json"
RETIRED = ROOT / "dataset" / "story_rl" / "voice-retired.json"

PROMPT = (
    "續寫這個場景。\n\n{opening}\n\n"
    "只寫兩句。保持同一個聲音、同一個時刻；不要總結，不要另起場景，不要解釋這段文字的意思。"
)
SENTENCE_END = "。！？"
SKIP = re.compile(r"(\.meta\.md$|Plan\.md$|frontmatter|AO3|企劃書|audit|README)", re.IGNORECASE)
FUZZY_FLOOR = 20          # chars of opening that must match before a relocate is believable
SNAP_SLACK = 25           # how far past the target length a sentence end may sit


def normalise(text: str) -> str:
    return re.sub(r"\s+", "", text)


@dataclass(frozen=True)
class Unit:
    name: str
    files: tuple[Path, ...]
    text: str


def _prose(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("---"):
        end = raw.find("\n---", 3)
        if end > 0:
            raw = raw[end + 4:]
    raw = re.sub(r"<[^>]+>", "", raw)
    lines = [ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")]
    return normalise("\n".join(lines))


def units() -> dict[str, Unit]:
    """Every manuscript unit the corpus ever cited, by the prefix its task ids use."""
    found: dict[str, Unit] = {}
    for folder in sorted(p for p in POSTED.iterdir() if p.is_dir()):
        files = tuple(sorted(p for p in folder.glob("*.md") if not SKIP.search(p.name)))
        if not files:
            continue
        found[folder.name] = Unit(folder.name, files, normalise("".join(_prose(p) for p in files)))
        for path in files:
            found[path.stem] = Unit(path.stem, (path,), _prose(path))
    return found


def locate(text: str, opening: str) -> tuple[int, str]:
    """Where the opening starts in the unit text, and how it was found."""
    exact = text.find(opening)
    if exact >= 0:
        return exact, "exact"
    for cut in range(min(len(opening), 40), FUZZY_FLOOR - 1, -1):
        hit = text.find(opening[:cut])
        if hit >= 0:
            return hit, f"prefix{cut}"
    return -1, "missing"


def cut_continuation(text: str, start: int, target: int) -> str:
    """The text after the opening, ending at a sentence boundary near `target` characters."""
    tail = text[start:start + target + SNAP_SLACK]
    for index in range(max(0, target - 1), len(tail)):
        if tail[index] in SENTENCE_END:
            return tail[:index + 1]
    return tail[:target]


def rebuilt(task: dict, opening: str, continuation: str) -> dict:
    return {
        "task_id": task["task_id"], "story": task["story"],
        "opening": opening, "human_continuation": continuation,
        "lang": task.get("lang", "zh"), "prompt": PROMPT.format(opening=opening.strip()),
    }


def dispose(task: dict, tree: dict[str, Unit], held: set[str], floor: int) -> tuple[str, dict | None, str]:
    """One task's disposition: (kind, new row or None, how) — the whole decision, in one place.

    The held-out check comes first, before the manuscript lookup, because the ruler does not need its
    source: those 33 rows are kept from the file rather than re-derived, and a deleted manuscript must not
    be able to retire one of them.
    """
    if task["story"] in held:
        return "keep", task, "held-out: the ruler"

    opening = normalise(task["opening"])
    unit = tree.get(re.sub(r"-\d+$", "", task["task_id"])) or tree.get(task["story"])
    if unit is None:
        return "retired", None, "no manuscript"

    position, how = locate(unit.text, opening)
    if position < 0:
        return "retired", None, "not found"

    recorded = normalise(task["human_continuation"])
    if how == "exact":
        start = position + len(opening)
        if unit.text[start:start + len(recorded)] == recorded:
            return "keep", task, how
    else:
        # A fuzzy hit says "this passage moved", not "these bytes are still here": take the opening from
        # current text too, or the continuation restarts mid-way through a sentence the opening already
        # carries. Measured on the first attempt — 無人生還-071's continuation repeated its own opening.
        opening = unit.text[position:position + len(opening)]

    start = position + len(opening)
    continuation = cut_continuation(unit.text, start, len(recorded))
    if len(continuation) < floor:
        return "retired", None, "short"
    return ("realign" if how == "exact" else "relocate"), rebuilt(task, opening, continuation), how


def assembly(corpus: dict, tree: dict[str, Unit], held: set[str], floor: int) -> tuple[list, list, list]:
    kept: list[dict] = []
    retired: list[dict] = []
    report: list[tuple[str, str, str]] = []
    for task in corpus["tasks"]:
        kind, row, how = dispose(task, tree, held, floor)
        report.append((kind, task["task_id"], how))
        if row is None:
            retired.append({**task, "reason": how})
        else:
            kept.append(row)
    return kept, retired, report


def summarise(report: list[tuple[str, str, str]], kept: int, retired: int, split: dict) -> dict:
    counts: dict[str, int] = {}
    for kind, _, _ in report:
        counts[kind] = counts.get(kind, 0) + 1
    for kind, task_id, how in report:
        if kind != "keep":
            print(f"{kind:9s} {task_id:16s} {how}")
    print(f"\n{counts}")
    print(f"kept {kept}  retired {retired}  "
          f"train {len(split['train'])}  held {len(split['held_out'])}")
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    kept, retired, report = assembly(corpus, units(), set(split["holdout_stories"]),
                                     split.get("min_continuation", 30))

    ids = {t["task_id"] for t in kept}
    new_split = {**split,
                 "train": [i for i in split["train"] if i in ids],
                 "held_out": [i for i in split["held_out"] if i in ids]}
    summarise(report, len(kept), len(retired), new_split)

    missing = [i for i in split["held_out"] if i not in ids]
    if missing:
        print(f"REFUSED: held-out tasks would disappear: {missing}", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\ndry run — nothing written.")
        return 0

    CORPUS.write_text(json.dumps({"tasks": kept}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    SPLIT.write_text(json.dumps(new_split, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    RETIRED.write_text(json.dumps({"retired": retired}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nvoice.json sha256 {hashlib.sha256(CORPUS.read_bytes()).hexdigest()}")
    print(f"retired -> {RETIRED.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
