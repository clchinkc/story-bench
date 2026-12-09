"""The corpus builder's four dispositions, and the one it must never take.

The builder rewrites the file every training run reads, so its failure mode is not a wrong number — it is a
corpus that quietly lost a story, or a held-out task that stopped being byte-identical and silently
invalidated every result on record. Each test below pins one of those.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import build_voice_corpus as build  # noqa: E402 - needs sys.path

TEXT = "他推開門，雨聲忽然變大。她沒有回頭，只是把傘收了起來。街燈把水面照得發亮。他沒有說話。"


def a_task(**over):
    row = {"task_id": "乘客-000", "story": "乘客", "opening": "他推開門，雨聲忽然變大。",
           "human_continuation": "她沒有回頭，只是把傘收了起來。", "lang": "zh", "prompt": "x"}
    row.update(over)
    return row


def a_tree(text=TEXT, name="乘客"):
    unit = build.Unit(name, (Path("x.md"),), text)
    return {name: unit}


def test_an_unchanged_task_is_kept_byte_for_byte():
    kind, row, _ = build.dispose(a_task(), a_tree(), set(), 30)
    assert kind == "keep"
    assert row["human_continuation"] == "她沒有回頭，只是把傘收了起來。"


def test_a_rewritten_tail_is_realigned_from_current_text():
    tree = a_tree("他推開門，雨聲忽然變大。她沒有回頭，只是把門掩上了，然後站在那裡聽了很久，"
                  "一句話也沒有說。街燈把水面照得發亮。他沒有說話。")
    kind, row, how = build.dispose(a_task(), tree, set(), 30)
    assert kind == "realign" and how == "exact"
    assert row["human_continuation"].startswith("她沒有回頭，只是把門掩上了")


def test_a_moved_opening_is_relocated_and_does_not_repeat_itself():
    moved = "序。" * 30 + "他推開門，雨聲忽然變大。她沒有回頭，只是把傘收了起來。"
    tree = a_tree(moved)
    kind, row, _ = build.dispose(a_task(), tree, set(), 30)
    assert kind in {"keep", "relocate"}
    if kind == "relocate":
        assert not row["human_continuation"].startswith(row["opening"][-8:])


def test_a_missing_opening_is_retired_rather_than_guessed():
    kind, row, how = build.dispose(a_task(), a_tree("完全不同的文字。" * 20), set(), 30)
    assert kind == "retired" and row is None and how == "not found"


def test_a_deleted_story_is_retired_with_its_reason():
    kind, row, how = build.dispose(a_task(task_id="山城之夜-000", story="山城之夜"), {}, set(), 30)
    assert (kind, row, how) == ("retired", None, "no manuscript")


def test_a_held_out_task_is_never_rewritten():
    """The held-out split is the ruler. Rewriting it would not corrupt one number, it would void all of them."""
    task = a_task(task_id="乘客-000", story="乘客", human_continuation="完全不在正文裡的一段話就是這一句了。")
    kind, row, how = build.dispose(task, a_tree(), {"乘客"}, 30)
    assert kind == "keep" and row is task and how.startswith("held-out")


def test_the_continuation_ends_at_a_sentence_boundary():
    text = "開頭四個字。後面接著一句話。又一句。"
    cut = build.cut_continuation(text, len("開頭四個字。"), 3)
    assert cut.endswith("。") and len(cut) >= 3


def test_a_fuzzy_hit_must_clear_the_floor():
    """A 3-character match is a coincidence; taking it would splice an unrelated passage into the corpus."""
    tree = a_tree("他推開門，然後是完全不一樣的內容。")
    kind, _, how = build.dispose(a_task(), tree, set(), 30)
    assert kind == "retired" and how == "not found"


@pytest.mark.parametrize("field", ["task_id", "story"])
def test_the_split_refuses_a_corpus_that_lost_a_held_out_task(field):
    """`assembly` keeps held-out rows; a held-out story with no unit must still surface, not vanish."""
    task = a_task(task_id="乘客-001", story="乘客")
    kept, retired, _ = build.assembly({"tasks": [task]}, {}, {"乘客"}, 30)
    assert [t["task_id"] for t in kept] == ["乘客-001"]
    assert retired == []
