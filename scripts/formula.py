"""The v10 fingerprint, named once.

Eight of v10's ten round-2 continuations carried these markers and the other arm carried none, so the
marker set is both a fact about the model and a leak in a blind read. Two places need it: the sheet
builder, which refuses a pair whose sides differ, and the rollout analysis, which splits v10's samples by
whether they carry it. One definition, or the two drift and the refusal stops matching the split.
"""

from __future__ import annotations

MARKERS = ("指節", "泛白", "洗不掉", "白痕", "磨著", "磨得", "停住", "無意識")


def signature(text: str) -> tuple[str, ...]:
    """Which markers a continuation carries — an arm fingerprint, not a quality score."""
    return tuple(marker for marker in MARKERS if marker in text)
