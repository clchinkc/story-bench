"""The stop rule is one number, and this file fails when it stops being one.

story_rl/skip_rate.py reports the step a run *should* have stopped at; scripts/stop_on_skip.py decides the step
it *did* stop at. They carried different constants (0.25 versus 0.60), so the report could say "should have
stopped at step 11" while the watchdog waited for a number twice as high and never fired. Importing one from the
other fixes today; these tests are what keep it fixed, and they compare the *effective* defaults rather than the
module-level aliases, because an alias can be right while the flag that actually gates the run is wrong.
"""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from story_rl import skip_rate

REPO_ROOT = Path(__file__).resolve().parents[1]


def watchdog():
    return importlib.import_module("scripts.stop_on_skip")


def test_the_watchdog_threshold_is_the_reported_threshold():
    assert watchdog().SKIP_THRESHOLD == skip_rate.STOP_SKIP
    assert watchdog().CONSECUTIVE == skip_rate.STOP_CONSECUTIVE


def test_the_watchdog_effective_default_flags_are_the_reported_rule():
    """The bug was 0.25 reported and 0.60 gating; the gate is --threshold, so assert on the parsed default."""
    args = watchdog().parse_args(["--run", "/tmp/does-not-matter"])
    assert args.threshold == skip_rate.STOP_SKIP
    assert args.consecutive == skip_rate.STOP_CONSECUTIVE


def test_neither_file_restates_the_numbers():
    """A second literal is how the two drifted apart. Only skip_rate is allowed to spell the numbers out."""
    source = Path(watchdog().__file__).read_text(encoding="utf-8")
    assert "SKIP_THRESHOLD = 0.6" not in source
    assert "SKIP_THRESHOLD = 0.25" not in source
    assert "CONSECUTIVE = 3" not in source


@pytest.mark.parametrize("step_skip", [0.30, 0.45])
def test_a_run_the_report_says_should_stop_is_a_run_the_watchdog_stops(step_skip):
    """At a skip above the reported threshold the watchdog rule reaches its streak in STOP_CONSECUTIVE steps."""
    mod = watchdog()
    assert step_skip > skip_rate.STOP_SKIP
    streak = 0
    for _ in range(skip_rate.STOP_CONSECUTIVE):
        streak = mod.advance(step_skip, streak, mod.SKIP_THRESHOLD)
    assert streak >= mod.CONSECUTIVE


def test_a_run_the_report_says_is_fine_is_a_run_the_watchdog_leaves_alone():
    """Negative control: 0.20 skip never trips a 0.25 rule, so the shared number cannot be tightened by accident."""
    mod = watchdog()
    streak = 0
    for _ in range(10):
        streak = mod.advance(0.20, streak, mod.SKIP_THRESHOLD)
    assert streak == 0


def test_the_watchdog_imports_outside_pytest():
    """The import crosses a scripts/ to src/ boundary; prove it resolves with no pytest path fixups."""
    out = subprocess.run(
        [sys.executable, "-c", "import scripts.stop_on_skip as m; print(m.SKIP_THRESHOLD, m.CONSECUTIVE)"],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(skip_rate.STOP_SKIP), str(skip_rate.STOP_CONSECUTIVE)]
