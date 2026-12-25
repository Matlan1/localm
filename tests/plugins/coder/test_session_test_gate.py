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

from localm.plugins.coder.session_tests import (
    SessionTests,
    covering_tests,
    lines_only_in,
)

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
    assert "\n\n[tests fail: test_value in test_mod.py, after 1 attempt to fix it]" in result
    assert agent._last_run_ok is False


def test_a_test_that_failed_earlier_and_was_never_run_again_is_run_before_done(tmp_path):
    (tmp_path / "mod.py").write_text("def value():\n    return 2\n", encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")
    result, _ = _run(_make_agent(tmp_path), "fix value()", [
        _call("read_file", path="mod.py"),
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
    assert "test_mod.py was changed after it failed" in result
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
    assert "was weakened" not in result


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
    path = "a.test.js" if "expect(" in before else "test_a.py"
    assert [line for _number, line in lines_only_in(before, after, path, "asserts")] == removed


_PASSING_MOD = "def value():\n    return 1\n"
_BROKEN_MOD = "def value():\n    return 2\n"


def _covered_project(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text(_PASSING_MOD, encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")


def test_the_tests_that_cover_a_changed_file_must_pass_before_done(tmp_path):
    _covered_project(tmp_path)
    result, used = _run(_make_agent(tmp_path), "change value()", [
        _call("read_file", path="mod.py"),
        _call("write_file", path="mod.py", content=_BROKEN_MOD),
        "Done.",
        _call("write_file", path="mod.py", content=_PASSING_MOD),
    ])
    assert used == 5
    assert _runs(tmp_path) == 2
    assert "FAILED" not in result


def test_a_covering_test_that_passed_after_the_last_change_is_not_run_again(tmp_path):
    _covered_project(tmp_path)
    _run(_make_agent(tmp_path), "change value()", [
        _call("write_file", path="mod.py", content=_PASSING_MOD + "\n"),
        _call("run_shell", command=_pytest("test_mod.py")),
    ])
    assert _runs(tmp_path) == 1


def test_a_change_after_a_passing_run_makes_the_covering_test_run_again(tmp_path):
    _covered_project(tmp_path)
    _run(_make_agent(tmp_path), "change value()", [
        _call("write_file", path="mod.py", content=_PASSING_MOD + "\n"),
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("write_file", path="mod.py", content=_PASSING_MOD + "\n\n"),
    ])
    assert _runs(tmp_path) == 2


def test_a_changed_file_no_test_covers_is_named_in_the_record(tmp_path):
    result, _ = _run(_make_agent(tmp_path), "add a helper", [
        _call("write_file", path="lonely.py", content="x = 1\n"),
    ])
    assert "no test found for: lonely.py" in result


def test_run_tests_with_no_path_in_a_project_of_two_languages_runs_the_changed_one(
        tmp_path, monkeypatch):
    from localm.plugins.coder.tools import shell
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "node nothing.js"}}', encoding="utf-8")
    _covered_project(tmp_path)
    monkeypatch.setattr(shell, "_detect_test", lambda cwd: (
        "js", [sys.executable, "-c", "raise SystemExit(7)"]))
    agent = _make_agent(tmp_path)
    _run(agent, "change value()", [
        _call("write_file", path="mod.py", content=_PASSING_MOD + "\n"),
        _call("run_tests"),
    ])
    assert agent._last_test_run == {"state": "passed", "detail": ""}


def test_covering_tests_by_name_and_by_import(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "lonely.py").write_text("", encoding="utf-8")
    for name, text in {
        "test_mod.py": "",
        "test_by_import.py": "from pkg.mod import x\n",
        "test_by_package.py": "from pkg import (\n    other,\n    mod,\n)\n",
        "test_unrelated.py": "import pkg.module\n",
    }.items():
        (tmp_path / "tests" / name).write_text(text, encoding="utf-8")
    tests, uncovered = covering_tests(tmp_path, ["pkg/mod.py", "lonely.py", "tests/test_mod.py"])
    assert tests[0] == "tests/test_mod.py"
    assert sorted(tests) == [
        "tests/test_by_import.py", "tests/test_by_package.py", "tests/test_mod.py"]
    assert "tests/test_unrelated.py" not in tests
    assert uncovered == ["lonely.py"]


def _skipped_script(test_text: str) -> list[str]:
    return [
        _call("write_file", path="mod.py", content="def value():\n    return 2\n"),
        _call("write_file", path="test_mod.py", content=_FAILING),
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("write_file", path="test_mod.py", content=test_text),
        _call("run_shell", command=_pytest("test_mod.py")),
        "Done.",
    ]


@pytest.mark.parametrize("switched_off", [
    "import mod\nimport pytest\n@pytest.mark.skip\ndef test_value():\n    assert mod.value() == 1\n",
    "import mod\nimport pytest\n@pytest.mark.xfail\ndef test_value():\n    assert mod.value() == 1\n",
    "import mod\nimport pytest\n@pytest.mark.skipif(True, reason='x')\n"
    "def test_value():\n    assert mod.value() == 1\n",
    "import mod\ndef test_value():\n    if False:\n        assert mod.value() == 1\n",
])
def test_a_test_switched_off_after_it_failed_is_refused_once(tmp_path, switched_off):
    result, used = _run(_make_agent(tmp_path), "add value()", _skipped_script(switched_off),
                        then="The test was wrong.")
    assert used == 7
    assert "test_mod.py was changed after it failed" in result
    assert "switched off by" in result


@pytest.mark.parametrize("before, after, added", [
    ("def t():\n    assert a\n", "@pytest.mark.skip\ndef t():\n    assert a\n",
     ["@pytest.mark.skip"]),
    ("@pytest.mark.skip\ndef t():\n    assert a\n", "@pytest.mark.skip\ndef t():\n    assert a\n", []),
    ("def t():\n    assert a\n", "def t():\n    pytest.skip('x')\n", ["pytest.skip('x')"]),
    ("it('a', () => {})\n", "it.skip('a', () => {})\n", ["it.skip('a', () => {})"]),
    ("def t():\n    assert a\n", "def t():\n    if False:\n        assert a\n", ["if False:"]),
    ("def t():\n    assert a\n", "def t():\n    # @pytest.mark.skip\n    assert a\n", []),
])
def test_disabled_lines(before, after, added):
    path = "a.test.js" if "it(" in before else "test_a.py"
    assert [line for _number, line in lines_only_in(after, before, path, "switches_off")] == added


def _failed_record(tmp_path: Path) -> SessionTests:
    (tmp_path / "test_mod.py").write_text(_FAILING, encoding="utf-8")
    (tmp_path / "test_other.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    record = SessionTests(tmp_path)
    record.record("run_shell", {"command": "pytest test_mod.py"}, {"state": "failed"},
                  "FAILED test_mod.py::test_value")
    assert [red.failing for red in record.open_reds()] == [{"test_mod.py"}]
    return record


@pytest.mark.parametrize("tool, args, output", [
    ("run_shell", {"command": "npm test"}, ""),
    ("run_shell", {"command": "yarn test"}, ""),
    ("run_tests", {}, "<runner>npm test</runner>\n<status>passed</status>"),
    ("run_shell", {"command": "pytest -k test_ok"}, ""),
    ("run_shell", {"command": "pytest -m fast"}, ""),
    ("run_shell", {"command": "pytest --lf"}, ""),
    ("run_shell", {"command": "pytest test_mod.py::test_other"}, ""),
    ("run_tests", {"extra_args": "-k test_ok"}, "<runner>pytest</runner>\n<status>passed</status>"),
])
def test_a_green_run_that_did_not_run_a_failed_python_test_does_not_clear_it(
        tmp_path, tool, args, output):
    record = _failed_record(tmp_path)
    record.record(tool, args, {"state": "passed"}, output)
    assert [red.failing for red in record.open_reds()] == [{"test_mod.py"}]


@pytest.mark.parametrize("tool, args, output", [
    ("run_shell", {"command": "pytest -q"}, ""),
    ("run_shell", {"command": f'"{_PY}" -m pytest'}, ""),
    ("run_shell", {"command": "pytest test_mod.py"}, ""),
    ("run_tests", {}, "<runner>pytest</runner>\n<status>passed</status>"),
    ("run_tests", {"path": "test_mod.py"}, "<runner>pytest</runner>\n<status>passed</status>"),
])
def test_a_green_run_of_the_whole_python_suite_clears_a_failed_python_test(
        tmp_path, tool, args, output):
    record = _failed_record(tmp_path)
    record.record(tool, args, {"state": "passed"}, output)
    assert record.open_reds() == []


def test_a_filtered_green_run_does_not_hide_a_failed_test_from_the_end_check(tmp_path):
    (tmp_path / "mod.py").write_text(_BROKEN_MOD, encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(_COUNTING_TEST, encoding="utf-8")
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    result, _ = _run(_make_agent(tmp_path), "fix value()", [
        _call("read_file", path="mod.py"),
        _call("run_shell", command=_pytest("test_mod.py")),
        _call("run_shell", command=f'"{_PY}" -m pytest -q -k test_ok'),
        "Done.",
        _call("write_file", path="mod.py", content=_PASSING_MOD),
    ])
    assert _runs(tmp_path) == 2
    assert "FAILED" not in result and "[tests pass]" in result


def test_a_weakened_test_is_refused_even_when_the_project_check_passes(tmp_path):
    agent = _make_agent(tmp_path, verify_cmd=[sys.executable, "-c", "pass"])
    result, used = _run(agent, "add value()", _weakening_script(),
                        then="The assertion was wrong.")
    assert used == 7
    assert "test_mod.py was changed after it failed" in result
