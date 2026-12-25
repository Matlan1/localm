# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done feedback hands the model each failing test's own assertion and
traceback with the runner's summary line, not the last characters of the run."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from localm.plugins.coder import session_tests
from localm.plugins.coder.session_tests import SessionRun
from localm.plugins.coder.failure_report import TOTAL_BUDGET, failure_report


def _pytest(tmp_path: Path, files: dict[str, str]) -> str:
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *files],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    return done.stdout + done.stderr


_LOUD = (
    "def helper(n):\n"
    + "".join(f"    x{i} = n + {i}\n" for i in range(60))
    + "    raise RuntimeError('worktrees leaked on the failure path')\n")


def _many_failures(tmp_path: Path) -> str:
    dispatch = "".join(
        f"def test_dispatch_{i}():\n    helper({i})\n" for i in range(7))
    return _pytest(tmp_path, {
        "test_dispatch.py": _LOUD + dispatch,
        "test_own.py": (
            "def test_exclude_file_has_the_private_paths():\n"
            "    content = '# git defaults'\n"
            "    assert '.localcoder/sessions' in content\n"
            "\n\ndef test_naming_the_session_files_does_not_commit_them():\n"
            "    staged = ['a.py', '.localcoder/sessions/x.json']\n"
            "    assert staged == ['a.py']\n"),
    })


def test_every_failing_test_keeps_its_own_assertion(tmp_path):
    output = _many_failures(tmp_path)
    assert len(output.strip()[-4000:]) < len(output), "the run is longer than a tail"
    report = failure_report(output)
    assert "assert '.localcoder/sessions' in '# git defaults'" in report
    assert "Left contains one more item: '.localcoder/sessions/x.json'" in report
    assert "test_exclude_file_has_the_private_paths" in report
    assert "test_naming_the_session_files_does_not_commit_them" in report
    assert "9 failed" in report
    assert "worktrees leaked on the failure path" in report


def test_the_report_stays_inside_its_budget(tmp_path):
    output = _many_failures(tmp_path)
    assert len(failure_report(output)) <= TOTAL_BUDGET + 1500
    assert len(failure_report(output, total=3000)) <= 3000 + 1500


def test_a_failure_repeated_by_many_tests_is_shown_once(tmp_path):
    report = failure_report(_many_failures(tmp_path))
    assert report.count("worktrees leaked on the failure path") <= 3
    assert "same error as" in report


def test_more_failing_tests_than_shares_are_named_not_dropped(tmp_path):
    tests = "".join(f"def test_case_{i}():\n    assert {i} == -1\n" for i in range(40))
    output = _pytest(tmp_path, {"test_many.py": tests})
    report = failure_report(output, total=3000)
    assert "40 failed" in report
    assert "more failing:" in report
    assert "test_case_39" in report


_NODE_SPEC = """\
✔ adds (0.8946ms)
✖ private path is ignored (1.9163ms)
✖ second failing (0.14ms)
ℹ tests 3
ℹ suites 0
ℹ pass 1
ℹ fail 2

✖ failing tests:

test at a.test.mjs:4:1
✖ private path is ignored (1.9163ms)
  AssertionError [ERR_ASSERTION]: Expected values to be strictly deep-equal:
  + actual - expected

    [
  +   'a'
  -   'b'
    ]

      at TestContext.<anonymous> (file:///proj/a.test.mjs:4:48)
      at Test.runInAsyncScope (node:internal/test_runner/test:897:14)
      at Test.run (node:internal/test_runner/test:1447:25)

test at a.test.mjs:5:1
✖ second failing (0.14ms)
  AssertionError [ERR_ASSERTION]: the letters differ

  'x' !== 'y'

      at TestContext.<anonymous> (file:///proj/a.test.mjs:5:39)
      at Test.run (node:internal/test_runner/test:1447:25)
"""

_NODE_TAP = """\
TAP version 13
# Subtest: adds
ok 1 - adds
  ---
  duration_ms: 0.476
  ...
# Subtest: private path is ignored
not ok 2 - private path is ignored
  ---
  error: |-
    Expected values to be strictly deep-equal:
    + actual - expected
  stack: |-
    TestContext.<anonymous> (file:///proj/a.test.mjs:4:48)
    Test.run (node:internal/test_runner/test:1447:25)
  ...
# Subtest: second failing
not ok 3 - second failing
  ---
  error: |-
    the letters differ
  ...
1..3
# tests 3
# pass 1
# fail 2
"""

_JEST = """\
FAIL src/a.test.js
  ● adds › carries the sign

    expect(received).toBe(expected)

    Expected: 3
    Received: 2

      at Object.<anonymous> (src/a.test.js:5:19)

  ● second case

    expect(received).toEqual(expected)

      at Object.<anonymous> (src/a.test.js:9:19)

Tests:       2 failed, 1 passed, 3 total
"""


def test_node_spec_failures_are_split_and_runner_frames_dropped():
    report = failure_report(_NODE_SPEC)
    assert "tests 3" in report and "fail 2" in report
    assert "Expected values to be strictly deep-equal" in report
    assert "'x' !== 'y'" in report
    assert "node:internal" not in report
    assert "a.test.mjs:5:39" in report


def test_node_tap_failures_are_split_and_the_passing_test_is_left_out():
    report = failure_report(_NODE_TAP)
    assert "not ok 2 - private path is ignored" in report
    assert "the letters differ" in report
    assert "ok 1 - adds" not in report
    assert "fail 2" in report


def test_jest_failures_are_split():
    report = failure_report(_JEST)
    assert "Expected: 3" in report and "Received: 2" in report
    assert "second case" in report
    assert "2 failed, 1 passed" in report


def test_output_no_runner_format_matches_keeps_its_start_and_its_end():
    lines = [f"line {i}" for i in range(2000)]
    report = failure_report("\n".join(lines), total=2000)
    assert "line 0" in report and "line 1999" in report
    assert "lines left out" in report
    assert len(report) <= 2200


def test_the_pre_done_message_carries_the_failing_assertions(tmp_path):
    output = _many_failures(tmp_path)
    outcome = SessionRun(state="failed", files=["test_own.py", "test_dispatch.py"],
                         output="x", failed_runs=[(["test_own.py"], 1, output)])
    message = session_tests.tests_feedback(outcome)
    assert "Left contains one more item: '.localcoder/sessions/x.json'" in message
    assert "What the person asked for goes first" in message and "Do not weaken" in message
