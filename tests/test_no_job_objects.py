# SPDX-License-Identifier: AGPL-3.0-or-later
"""No Windows job-object call anywhere in localm, its scripts or its tests."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BANNED = ("CreateJobObject", "AssignProcessToJobObject", "TerminateJobObject",
          "SetInformationJobObject", "QueryInformationJobObject")


def test_no_windows_job_objects_anywhere():
    hits = []
    for top in ("localm", "scripts", "tests"):
        for path in (ROOT / top).rglob("*.py"):
            if path.resolve() == Path(__file__).resolve():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            hits += [f"{path.relative_to(ROOT).as_posix()}: {name}" for name in BANNED if name in text]
    assert hits == []
