# SPDX-License-Identifier: AGPL-3.0-or-later
"""The page has words for every tool of the coder and for every reason the server
gives for what became of a step."""

import inspect
import re
from pathlib import Path

import localm.plugins.coder as coder_pkg
import localm.plugins.coder.agent as agent_pkg

_CODER = Path(coder_pkg.__file__).parent
_APP = _CODER.parent / "gui" / "static" / "app"
# Tools that only some sessions have: with a skills folder, with scheduled jobs.
_SOMETIMES = {"list_skills", "use_skill", "schedule_job"}


def _table():
    js = (_APP / "coder-steps.js").read_text(encoding="utf-8")
    body = js[js.index("export const TOOLS"):js.index("/** The state of a to-do list")]
    return dict(re.findall(r"^  (\w+): (\[.*\]),$", body, re.M))


def test_every_tool_has_a_line_in_the_table():
    assert set(_table()) | _SOMETIMES == set(agent_pkg.TOOL_REGISTRY) | _SOMETIMES
    assert _SOMETIMES <= set(_table())


def test_the_table_reads_only_arguments_the_tools_have():
    for name, row in _table().items():
        if name in agent_pkg.TOOL_REGISTRY:
            used = set(re.findall(r"\ba\.(\w+)", row))
            assert used <= set(inspect.signature(agent_pkg.TOOL_REGISTRY[name].fn).parameters), name


def test_every_reason_has_a_text():
    source = "\n".join(p.read_text(encoding="utf-8") for p in _CODER.rglob("*.py"))
    codes = set(re.findall(r'because\(\s*"(\w+)"', source))
    codes |= set(re.findall(r'outcome, code = \w+, "(\w+)"', source))
    codes |= set(re.findall(r'"(agent_(?:finished|tests_fail|stopped|not_finished))"', source))
    codes |= {"own_data", "needs_approval"}
    english = (_APP / "i18n-en.js").read_text(encoding="utf-8")
    texts = set(re.findall(r'"coder\.stepWhy\.(\w+)(?:\.\w+)?":', english))
    assert len(codes) > 40
    assert codes <= texts, sorted(codes - texts)
