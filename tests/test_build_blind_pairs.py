"""The sheet builder's refusals: what it will not pair, and why that is the blind's integrity.

The 2026-12-07 round paired v10 with a checkpoint, and eight of v10's ten continuations carried the same
formula while the other arm carried it never. A reader who notices the formula answers the pair without
reading prose, so the result measures recognition. The builder now refuses that shape instead of
producing a sheet whose answer is printed in its own text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_blind_pairs as pairs  # noqa: E402 - needs sys.path

FORMULA = "他指節泛白，磨著那道洗不掉的痕，停住又放開。"
PLAIN = "他把傘靠在門邊，水滴沿著傘骨往下走。"


def a_pair(first: str, second: str) -> tuple[dict, dict]:
    items = {1: ("他推開門。", first), 2: ("他推開門。", second)}
    key = {"#1": {"arm": "v10"}, "#2": {"arm": "base"}}
    return items, key


def test_a_pair_that_differs_in_the_formula_is_refused():
    items, key = a_pair(FORMULA, PLAIN)
    with pytest.raises(pairs.SheetError, match="one side only"):
        pairs.build(items, key, seed="s")


def test_a_pair_that_carries_the_formula_on_both_sides_is_allowed_and_recorded():
    items, key = a_pair(FORMULA, "她指節也泛白，慢慢磨著桌角，像要擦掉什麼洗不掉的東西，停住又放開。")
    _, key_out = pairs.build(items, key, seed="s")
    assert key_out["pairs"]["P1"]["formula"] == "both"


def test_a_pair_that_carries_it_on_neither_side_is_recorded_as_neither():
    items, key = a_pair(PLAIN, "她把門關上，走廊的燈閃了一下。")
    _, key_out = pairs.build(items, key, seed="s")
    assert key_out["pairs"]["P1"]["formula"] == "neither"
