"""Score the paired blind read: which arm won the pairs, and is the split beyond chance?

Ten pairs, one choice each, key held apart. Because the pairs are matched on opening, the comparison
is a sign test over the pairs that expressed a preference — not the unpaired table the flat sheet
produced. A tie or "neither" is reported and excluded from the test, because "both are bad" is not
evidence about which arm is better.

    python scripts/score_blind_pairs.py --sheet pairs.md --key pairs-key.json

A blank is unrated, never a vote. Anything the sheet does not say — an unrecognised word — is reported
as invalid rather than read as a preference, because a scorer that guesses is a scorer that decides
the result.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from math import comb
from pathlib import Path

PAIR = re.compile(r"^## (P\d+)\s*$", re.MULTILINE)
CHOICE = re.compile(r"^choice:\s*(.*)$", re.IGNORECASE | re.MULTILINE)

PREFERS_A = {"a", "aa"}
PREFERS_B = {"b", "bb"}
NO_PREFERENCE = {"tie", "draw", "same", "either", "平", "一樣"}
BOTH_BAD = {"neither", "both", "none", "x", "都不", "皆否"}


class SheetError(Exception):
    """The sheet or the key cannot be read without guessing."""


def parse_choices(text: str) -> dict[str, str]:
    """pair id -> the word written after `choice:`, lowercased; '' means marked but blank."""
    choices: dict[str, str] = {}
    heads = list(PAIR.finditer(text))
    if not heads:
        raise SheetError("no pairs found; expected '## Pn' headings")
    for index, head in enumerate(heads):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(text)
        match = CHOICE.search(text[head.end():end])
        if not match:
            raise SheetError(f"{head.group(1)} has no 'choice:' line")
        choices[head.group(1)] = match.group(1).strip().lower()
    return choices


def classify(word: str) -> str:
    """'A' | 'B' | 'tie' | 'neither' | 'unrated' | 'invalid'."""
    if not word:
        return "unrated"
    if word in PREFERS_A:
        return "A"
    if word in PREFERS_B:
        return "B"
    if word in NO_PREFERENCE:
        return "tie"
    if word in BOTH_BAD:
        return "neither"
    return "invalid"


def sign_test(first: int, second: int) -> float:
    """Two-sided exact binomial on the pairs that expressed a preference."""
    n = first + second
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(first, second) + 1))
    return min(1.0, 2 * tail / 2**n)


def _arms(key: dict) -> tuple[str, str]:
    """The key's two arm names, in a stable order.

    They are data, not a closed enum: round 1 compared `base` with `trained`, round 2 compares two
    named checkpoints (`v10` with `w1`), and a scorer that only knew the first pair of words would
    have forced a wrong label onto the second sheet — which is how a "base model" claim gets made
    about a file that is not the base.
    """
    names: list[str] = []
    for entry in key.get("pairs", {}).values():
        for side in ("A_arm", "B_arm"):
            arm = entry.get(side)
            if not arm:
                raise SheetError(f"a pair has no {side}")
            if arm not in names:
                names.append(arm)
    if len(names) != 2:
        raise SheetError(f"a paired read compares exactly two arms; the key names {names}")
    return names[0], names[1]


def score(choices: dict[str, str], key: dict) -> dict:
    pairs = key.get("pairs", {})
    arms = _arms(key)
    counts = {**{arm: 0 for arm in arms}, "tie": 0, "neither": 0, "unrated": 0, "invalid": 0}
    counted = 0
    for pair_id, entry in pairs.items():
        if pair_id not in choices:
            raise SheetError(f"the key names {pair_id} but the sheet does not have it")
        verdict = classify(choices[pair_id])
        counted += 1
        if verdict in {"A", "B"}:
            arm = entry[f"{verdict}_arm"]
            if arm not in arms:
                raise SheetError(f"{pair_id}: unknown arm {arm!r} in the key")
            counts[arm] += 1
        else:
            counts[verdict] += 1

    extra = set(choices) - set(pairs)
    if extra:
        raise SheetError(f"the sheet has pairs the key does not: {sorted(extra)}")

    first, second = arms
    p = sign_test(counts[first], counts[second])
    decided = counts[first] + counts[second]
    return {**counts, "arms": arms, "pairs": counted, "decided": decided, "p": p}


def required_run(n: int) -> int | None:
    """The fewest one-way wins that clear p<0.05 at `n` decisive pairs, or None if none can.

    This exists because a result was read as if any split could speak. At four decisive pairs the best
    available outcome is 4/0, and that is p=0.125 — no marking of a four-pair sheet can produce a
    significant preference, however lopsided it looks. Printing the number stops the next reader from
    treating "4–0" as evidence.
    """
    for winner in range(n // 2 + 1, n + 1):
        if sign_test(winner, n - winner) < 0.05:
            return winner
    return None


def render(result: dict) -> str:
    first, second = result["arms"]
    lines = [
        f"pairs      {result['pairs']}",
        f"{first:<10s} {result[first]}",
        f"{second:<10s} {result[second]}",
        f"tie        {result['tie']}",
        f"neither    {result['neither']}",
        f"unrated    {result['unrated']}",
        f"invalid    {result['invalid']}",
    ]
    if result["invalid"]:
        lines.append("")
        lines.append("invalid marks are not read as preferences; fix them and re-run.")
    if result["decided"] == 0:
        lines.append("")
        lines.append("no pair expressed a preference — there is no result here, only an unmarked sheet.")
        return "\n".join(lines)
    lines += [
        "",
        f"sign test  n={result['decided']} p={result['p']:.4f} (two-sided, ties and 'neither' excluded)",
    ]
    if result["p"] < 0.05:
        winner = first if result[first] > result[second] else second
        lines.append(f"verdict    {winner} preferred at p<0.05")
    else:
        lines.append("verdict    no detectable preference at this n")
        reach = required_run(result["decided"])
        if reach is None:
            lines.append(f"detectable at n={result['decided']}, no split reaches p<0.05 — "
                         "this sheet cannot answer the question")
        else:
            lines.append(f"detectable at n={result['decided']}, only {reach}/{result['decided']} "
                         "would have reached p<0.05")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        choices = parse_choices(args.sheet.read_text(encoding="utf-8"))
        key = json.loads(args.key.read_text(encoding="utf-8"))
        result = score(choices, key)
    except (SheetError, json.JSONDecodeError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1

    print(render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
