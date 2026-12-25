# SPDX-License-Identifier: AGPL-3.0-or-later
"""No sentence of the server that a person can meet on the page names a switch of the terminal
("--input"), a command of the terminal coder ("/hooks trust") or the command line itself.

test_server_texts_have_a_remedy.py finds "localm <command>"; this finds what stands without it.
The page's list, static/app/remedies.js, has to take it out. tests/data/server_switches_terminal.json
counts, per file, those that never reach the page (help and output of the terminal, log files,
argument lists) and the pieces of a sentence that test_server_texts_are_swapped_whole.py has whole. A number may only change with a look at where the new sentence is shown."""
import json
import re
from pathlib import Path

import pytest

from tests.test_server_texts_have_a_remedy import (
    _NAMED, CHECKS, LOAD, PARTS, REASONS, SHOWN_AS_JOB, TERMINAL, UPDATES, swapped, texts,
)

ROOT = Path(__file__).resolve().parent.parent

SWITCH = re.compile(r"(?:^|[\s(\"'`\[])--[a-z][a-z-]+|\bcommand line\b|\bin (?:a|the|your) terminal\b|(?:^|[\s(])/hooks\b", re.I)
KNOWN = json.loads((Path(__file__).parent / "data" / "server_switches_terminal.json").read_text(encoding="utf-8"))


def as_shown(text):
    """*text* after every list of the page: a sentence stands in the one of the place that shows it."""
    text = swapped(text)
    for _, said in (*CHECKS, *REASONS, *UPDATES, *PARTS, *LOAD):
        text = said.sub("", text)
    return text


def left_over(source):
    """The sentences of *source*, two words or more, that name a switch after the page's swap. One that
    names "localm <command>" is counted by test_server_texts_have_a_remedy.py."""
    return [f"{line}: {' '.join(versions[0].split())}" for line, versions in texts(source)
            if " " in versions[0].strip() and not _NAMED.search(versions[0]) and SWITCH.search(versions[0])
            and all(SWITCH.search(as_shown(v)) for v in versions)]


def open_switches():
    found = {}
    for path in sorted((ROOT / "localm").rglob("*.py")):
        name = path.relative_to(ROOT).as_posix()
        if name in SHOWN_AS_JOB or not name.startswith(TERMINAL):
            left = left_over(path.read_text(encoding="utf-8"))
            if left:
                found[name] = left
    return found


def test_no_new_server_text_names_a_switch():
    found = open_switches()
    counts = {name: len(left) for name, left in found.items()}
    new = {name: found[name] for name, n in counts.items() if n > KNOWN.get(name, 0)}
    assert not new, f"does it reach the page? then it needs an entry in static/app/remedies.js: {json.dumps(new, indent=1)}"
    assert {name: n for name, n in KNOWN.items() if n != counts.get(name)} == {}, "fewer are left now: lower the numbers in tests/data/server_switches_terminal.json"


@pytest.mark.parametrize("source, count", [
    ('x = "Give one in the field, or with --input on it."', 1),
    ('x = f"{name} is there. Use --redownload to force."', 1),
    ('x = "Say so on the command line."', 1),
    ('x = "Trust them with /hooks trust."', 1),
    ('x = "Pull again with --redownload to replace it."', 0),
    ('x = ["--port", "80"]', 0),
    ('x = "Run localm serve --port 80 again."', 0),
    ('x = "a long -- wide -- list of D:/hooks/a"', 0),
    ('def f():\n    "Takes --input."', 0)])
def test_a_planted_switch_is_found(source, count):
    assert len(left_over(source)) == count
