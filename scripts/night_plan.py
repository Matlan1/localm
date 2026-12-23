#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plan and start the night's workflow runs (``.github/workflows/nightly.yml``).

    python3 scripts/night_plan.py plan      which waits lead to 00:01 UTC
    python3 scripts/night_plan.py start     dispatch the night's workflows

``plan`` writes ``w<minutes>=true`` or ``false`` for every wait in ``WAITS`` to
the step outputs: the waits marked true add up to the time until the next 00:01
UTC, rounded up to a multiple of the shortest one, and none is marked when the
last 00:01 is at most that long ago.

``start`` dispatches the workflows of ``night_runs`` in order, ``_SPREAD_S``
apart. It exits 1 without dispatching when the last 00:01 is more than
``_LATEST_MIN`` minutes ago, and 1 after trying all of them when a dispatch
failed. Needs ``gh`` and a token with ``actions: write``. Standard library only.
"""

from __future__ import annotations

import datetime
import math
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import ci_runner_files  # noqa: E402

# The minutes of the wait timers, longest first, each twice the next one.
WAITS = (720, 360, 180, 90, 45)
_DAY_MIN = 24 * 60
# The longest time after 00:01 UTC at which the night's runs are still started.
_LATEST_MIN = 90
_SPREAD_S = 300
_MONDAY, _TUESDAY, _WEDNESDAY, _SUNDAY = 0, 1, 2, 6


def _minutes_past_start(now: datetime.datetime) -> float:
    """Minutes since the last 00:01 UTC."""
    start = now.replace(hour=0, minute=1, second=0, microsecond=0)
    return (now - start).total_seconds() / 60 % _DAY_MIN


def waits(now: datetime.datetime) -> tuple[int, ...]:
    """The waits of ``WAITS`` that lead from *now* (UTC) to the night's start."""
    past = _minutes_past_start(now)
    step = WAITS[-1]
    if past <= step:
        return ()
    units = math.ceil((_DAY_MIN - past) / step)
    return tuple(wait for wait in WAITS if units & (wait // step))


def night_runs(now: datetime.datetime) -> list[tuple[str, str]]:
    """``(workflow file, nightly input)`` of the night that began at the last
    00:01 UTC, the longest run first."""
    day = (now - datetime.timedelta(minutes=1)).weekday()
    runs = [("ci.yml", "weekly" if day == _MONDAY else "daily"),
            ("codeql.yml", "weekly" if day == _SUNDAY else "daily"),
            ("fuzz.yml", "weekly" if day in (_SUNDAY, _WEDNESDAY) else "daily"),
            ("macos-smoke.yml", "daily")]
    if day == _TUESDAY:
        runs.append(("wheel-smoke.yml", "daily"))
    return runs


def start(now: datetime.datetime, *, run=subprocess.run, sleep=time.sleep,
          ref: str = "master") -> int:
    past = _minutes_past_start(now)
    if past > _LATEST_MIN:
        print(f"::error::{past:.0f} minutes past 00:01 UTC: the waits did not lead there "
              "(do the wait environments have their timers?). Nothing was started.")
        return 1
    failed = 0
    for index, (workflow, nightly) in enumerate(night_runs(now)):
        if index:
            sleep(_SPREAD_S)
        done = run(["gh", "workflow", "run", workflow, "--ref", ref, "-f", f"nightly={nightly}"])
        if done.returncode:
            failed += 1
            print(f"::error::{workflow} was not started")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    now = datetime.datetime.now(datetime.UTC)
    if argv == ["plan"]:
        chosen = waits(now)
        ci_runner_files.append(ci_runner_files.OUTPUT, "".join(
            f"w{wait}={'true' if wait in chosen else 'false'}\n" for wait in WAITS))
        line = f"{now:%H:%M} UTC: waiting {' + '.join(map(str, chosen)) or '0'} minutes"
        print(line)
        ci_runner_files.append(ci_runner_files.STEP_SUMMARY, line + "\n")
        return 0
    if argv == ["start"]:
        return start(now)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
