# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done check on the tests a session wrote, and the refusal of a test
that was weakened after it failed.

A one-shot coder task has no project-wide check, so its "done" used to be
accepted whatever state the session's own tests were in. These tests script a
whole run (only the model replies are scripted) over real pytest runs."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder.session_tests import removed_assertions

_PY = Path(sys.executable).as_posix()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.hook_trust.project_trusted",
                        lambda cwd: True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def _make_agent(tmp_path: Path, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    kwargs.setdefault("auto_approve", True)
    kwargs.setdefault("self_verify", False)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _call(name: str, **args) -> str:
    return ("<tool_call>\n" + json.dumps({"name": name, "args": args})
            + "\n</tool_call>\n")


def _run(agent, task: str, replies: list[str], then: str = "Done."):
    """Run *task* with the scripted *replies*, *then* repeating after them.
    Returns ``(final answer, replies used)``."""
    used = []
    it = iter(replies)

    def reply(*_a, **_k):
        used.append(1)
        return next(it, then)

    with patch.object(agent, "_call_llm", side_effect=reply):
        result = agent.run_task(task)
    return result, len(used)


def _pytest(path: str) -> str:
    return f'"{_PY}" -m pytest -q {path}'


_COUNTING_TEST = (
    "from pathlib import Path\n"
    "import mod\n"
    "def test_value():\n"
    "    with open(Path(__file__).with_name('ran.txt'), 'a') as f:\n"
    "        f.write('x\\n')\n"
    "    assert mod.value() == 1\n")


def _runs(tmp_path: Path) -> int:
    marker = tmp_path / "ran.txt"
    return len(marker.read_text().splitlines()) if marker.exists() else 0


def test_a_red_test_the_session_wrote_is_not_accepted_as_done(tmp_path):
    result, used = _run(_make_agent(tmp_path), "add value()", [
        _call("write_file", path="mod.py", content="def value():\n    return 2\n"),
        _call("write_file", path="test_mod.py", content=_COUNTING_TEST),
        "Done.",
        _call("write_file", path="mod.py", content="def value():\n    return 1\n"),
    ])
    assert used == 5
    assert "FAILED" not in result
    assert _runs(tmp_path) == 2


def test_a_red_test_that_is_never_fixed_ends_the_run_not_ok(tmp_path):
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "add value()", [
        _call("write_file", path="mod.py", content="def value():\n    return 2\n"),
        _call("write_file", path="test_mod.py", content=_COUNTING_TEST),
    ])
    assert "\n\n[session tests FAILED]" in result
    assert "test_mod.py" in result
    assert agent._last_run_ok is False


def test_a_test_that_failed_earlier_and_was_never_run_again_is_run_before_done(tmp_path):
    (tmp_path / "mod.py").write_text("def value():\n    return 2\n", encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")
    result, _ = _run(_make_agent(tmp_path), "fix value()", [
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("write_file", path="mod.py", content="def value():\n    return 1\n"),
    ])
    assert _runs(tmp_path) == 2
    assert "FAILED" not in result


def test_a_session_with_a_project_check_is_not_checked_twice(tmp_path):
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")
    agent = _make_agent(tmp_path, verify_cmd=[sys.executable, "-c", "pass"])
    _run(agent, "add value()", [
        _call("write_file", path="mod.py", content="def value():\n    return 1\n"),
    ])
    assert _runs(tmp_path) == 0


def test_a_session_with_verification_off_runs_nothing_at_the_end(tmp_path):
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.verify_off = True
    _run(agent, "add value()", [
        _call("write_file", path="mod.py", content="def value():\n    return 1\n"),
    ])
    assert _runs(tmp_path) == 0


_FAILING = ("import mod\n"
            "def test_value():\n"
            "    assert mod.value() == 1\n")
_WEAKENED = ("import mod\n"
             "def test_value():\n"
             "    mod.value()\n")


def _weakening_script() -> list[str]:
    return [
        _call("write_file", path="mod.py", content="def value():\n    return 2\n"),
        _call("write_file", path="test_mod.py", content=_FAILING),
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("write_file", path="test_mod.py", content=_WEAKENED),
        _call("run_shell", command=_pytest("test_mod.py")),
        "Done.",
    ]


def test_a_test_weakened_after_it_failed_is_refused_once(tmp_path):
    agent = _make_agent(tmp_path)
    result, used = _run(agent, "add value()", _weakening_script(),
                        then="The assertion was wrong.")
    assert used == 7
    assert "assertions removed from test_mod.py after it failed" in result
    assert "assert mod.value() == 1" in result


def test_fixing_the_code_and_not_the_test_is_not_refused(tmp_path):
    result, used = _run(_make_agent(tmp_path), "add value()", [
        _call("write_file", path="mod.py", content="def value():\n    return 2\n"),
        _call("write_file", path="test_mod.py", content=_FAILING),
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("write_file", path="mod.py", content="def value():\n    return 1\n"),
        _call("run_shell", command=_pytest("test_mod.py")),
        "Done.",
    ])
    assert used == 6
    assert "assertions removed" not in result


@pytest.mark.parametrize("before, after, removed", [
    ("assert a == 1\n", "pass\n", ["assert a == 1"]),
    ("assert a == 1\n", "assert a is not None\n", ["assert a == 1"]),
    ("assert a == 1\n", "assert a == 1\nassert b\n", []),
    ("    assert   a == 1\n", "assert a == 1\n", []),
    ("# assert a == 1\nx = 1\n", "x = 1\n", []),
    ("self.assertEqual(a, 1)\n", "", ["self.assertEqual(a, 1)"]),
    ("expect(a).toBe(1);\n", "run(a);\n", ["expect(a).toBe(1);"]),
    ("with pytest.raises(ValueError):\n    f()\n", "f()\n",
     ["with pytest.raises(ValueError):"]),
    ("assert a\nassert a\n", "assert a\n", ["assert a"]),
])
def test_removed_assertions(before, after, removed):
    assert removed_assertions(before, after) == removed
