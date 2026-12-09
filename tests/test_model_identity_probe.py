"""What the identity probe must decide before it measures anything.

The probe's output is a number a future decision rests on — is this checkpoint a separate model, or the
base model under another name. Its failure mode is not a crash: it is a *silent* agreement or disagreement
that comes from the probe rather than the checkpoints. So the tests pin the parts that can be wrong without
a server: the negative control has to be able to read 1.00, the positive control has to be able to read
below 1.00, and an item that appears twice must not be counted twice.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import model_identity_probe as probe  # noqa: E402 - needs sys.path


def a_sheet(tmp_path: Path, openings: list[str]) -> Path:
    body = ["# Blind read", ""]
    for index, opening in enumerate(openings, start=1):
        body += [f"## P{index}", "", f"*opening:* {opening}", "", "**A**", "", "文字。", "", "choice:", ""]
    path = tmp_path / "sheet.md"
    path.write_text("\n".join(body), encoding="utf-8")
    return path


def test_openings_are_distinct_and_ordered(tmp_path):
    """A repeated opening would weight its scene twice in a mean over items."""
    path = a_sheet(tmp_path, ["甲。", "乙。", "甲。", "丙。"])
    assert probe.openings_from(path) == ["甲。", "乙。", "丙。"]


def test_a_sheet_without_openings_is_refused(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("# Nothing here\n\nchoice:\n", encoding="utf-8")
    with pytest.raises(probe.ProbeError):
        probe.openings_from(path)


def test_the_negative_control_can_read_one():
    """One model served twice *must* be able to read 1.00, or the probe cannot clear itself."""
    same = ["他把傘收起來。雨還在。", "門開了。沒有人。"]
    row = probe.similarity(same, list(same))
    assert row == {"identical": 2, "items": 2, "mean_ratio": 1.0, "per_item_ratio": [1.0, 1.0]}


def test_the_positive_control_can_read_below_one():
    """Different text must not be able to read 1.00, or every checkpoint would look identical."""
    left = ["他把傘收起來。雨還在。"]
    right = ["她沒有回頭，只是把傘收了起來。"]
    row = probe.similarity(left, right)
    assert row["identical"] == 0
    assert row["mean_ratio"] < 1.0


def test_one_shared_phrase_is_not_agreement():
    """A different checkpoint can share a formula; equality is the load-bearing number, not the ratio."""
    left = ["其中一把的齒尖磨得發白，像被誰的指節磨過好幾回。"]
    right = ["其中一把的齒尖磨得發白，像被誰的指節磨過好幾回。他不記得什麼時候拿的。"]
    row = probe.similarity(left, right)
    assert row["identical"] == 0
    assert 0.5 < row["mean_ratio"] < 1.0


def test_matching_is_length_checked():
    """Comparing arms of different lengths is a bug in the caller, not a similarity of zero."""
    with pytest.raises(ValueError):
        probe.similarity(["一。"], ["一。", "二。"])


def test_the_matrix_pairs_every_arm_once():
    arms = {"base": ["甲。"], "base-again": ["甲。"], "w1": ["乙。"], "v10": ["丙。"]}
    table = probe.matrix(arms)
    assert set(table) == {
        "base vs base-again", "base vs w1", "base vs v10",
        "base-again vs w1", "base-again vs v10", "w1 vs v10",
    }
    assert table["base vs base-again"]["identical"] == 1
    assert table["base vs w1"]["identical"] == 0


def test_an_arm_needs_a_name_and_a_file(tmp_path):
    with pytest.raises(SystemExit):
        probe.main(["--sheet", str(a_sheet(tmp_path, ["甲。"])), "--arm", "noequals",
                    "--out", str(tmp_path / "o.json")])


def test_one_arm_has_nothing_to_compare_against(tmp_path):
    with pytest.raises(SystemExit):
        probe.main(["--sheet", str(a_sheet(tmp_path, ["甲。"])), "--arm", "base=Qwen3.5-4B-Q4_K_M.gguf",
                    "--out", str(tmp_path / "o.json")])
