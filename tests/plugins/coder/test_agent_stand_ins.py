# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stand-in for the agent ends with the test that made it."""

import ast
import re
from pathlib import Path

from tests._coder_agent import HOLDERS

ROOT = Path(__file__).resolve().parents[3]
CODER = ROOT / "localm" / "plugins" / "coder"


def test_every_module_that_keeps_the_agent_is_loaded_before():
    keeps = set()
    for file in CODER.rglob("*.py"):
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "agent" and "Agent" in {name.name for name in node.names}:
                keeps.add(".".join(file.relative_to(CODER).with_suffix("").parts))
    assert keeps == set(HOLDERS)


def test_no_test_replaces_the_agent_without_it():
    replaces = re.compile(r"setattr\((?:\w+, \"Agent\"|\"localm\.plugins\.coder\.agent\.Agent\")|patch\(\"localm\.plugins\.coder\.agent\.Agent\"")
    for file in (ROOT / "tests").rglob("test_*.py"):
        lines = file.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if replaces.search(line):
                assert lines[number - 1].strip() == "hold_the_real_agent()", f"{file.name}:{number + 1}"
