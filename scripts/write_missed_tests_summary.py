#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Count a night's failed test files that the changes since the last night did not select.

    python scripts/write_missed_tests_summary.py shard-out

Reads the ``results-*.jsonl`` of the shards (tests/_shard.py) and selects the tests of
everything that changed since the commit of the last nightly run of ci.yml, as a pull
request does (scripts/affected_tests.py, depth 1). The step summary names the failed
files that are not among them, and apart from these the ones that import a selected test
file: a pull request does not run those when a file of localm/ changes. Publishes only,
exits 0. Needs ``GH_TOKEN`` with ``actions: read`` and the runner's ``GITHUB_*`` variables.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import affected_tests  # noqa: E402
import ci_runner_files  # noqa: E402
import schedule_gate  # noqa: E402
import tests_since  # noqa: E402


def failed_test_files(folder: Path) -> set[str]:
    """The test files with a failed test in the results files of *folder*."""
    return {test.split("::", 1)[0] for path in folder.glob("results-*.jsonl")
            for test in tests_since.outcomes(path.read_text(encoding="utf-8"))[1]}


def last_night(api, env) -> str | None:
    """The commit of the newest earlier nightly run that did its work, or None."""
    return next((run["head_sha"] for run in schedule_gate.finished(schedule_gate._night_runs(api, env, "ci.yml"))
                 if run["conclusion"] not in schedule_gate._DID_NOTHING), None)


def missed(failed: set[str], base: str) -> tuple[list[str], dict[str, str]]:
    """The *failed* files the changes since *base* do not select, and {file: the selected
    test file it imports} for those of them that import one."""
    graph = affected_tests.Graph()
    # Only the failed files and what they import are looked at: a night has hundreds of changes.
    looked_at: set[str] = set()
    todo = sorted(failed)
    while todo:
        test = todo.pop()
        looked_at.add(test)
        todo += [t for t in graph.test_files if t not in looked_at
                 and test in graph.borrowers.get(affected_tests.test_module(t), ())]
    graph.test_files = [t for t in graph.test_files if t in looked_at]
    changed = affected_tests._git("diff", "--name-only", base, "HEAD").splitlines()
    selected = set(affected_tests.select(changed, graph, depth=1, base_ref=base))
    left = failed - selected
    borrowing = graph.borrowing(selected)
    return sorted(left), {t: borrowing[t] for t in sorted(left & borrowing.keys())}


def summary(failed: set[str], base: str, left: list[str], borrowing: dict[str, str]) -> str:
    lines = ["### Failures no change selected", "",
             f"Failed test files: {len(failed)}. Not selected by the changes since {base[:9]}: {len(left)}. "
             f"Of these, importing a selected test file: {len(borrowing)}.", ""]
    lines += [f"- `{t}`" + (f" imports `{borrowing[t]}`" if t in borrowing else "") for t in left]
    return "\n".join(lines) + "\n"


def main(argv: list[str], api=schedule_gate._fetch) -> int:
    try:
        failed = failed_test_files(Path(argv[0]))
        base = last_night(api, os.environ) if failed else None
        if not failed:
            text = "### Failures no change selected\n\nNo test file failed.\n"
        elif base is None:
            text = "### Failures no change selected\n\nThere is no earlier nightly run to compare with.\n"
        else:
            text = summary(failed, base, *missed(failed, base))
    except Exception as error:
        print(f"::warning::the failures no change selected could not be counted ({type(error).__name__}: {error})")
        return 0
    print(text)
    ci_runner_files.append(ci_runner_files.STEP_SUMMARY, text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
