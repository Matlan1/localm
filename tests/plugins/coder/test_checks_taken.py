"""The last line of a task names the test files of before it that have fewer checks now, and a test
that was made and thrown away within the task costs no round."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from localm.plugins.coder import session_tests
from localm.plugins.coder.session_tests import SessionTests
from tests.plugins.coder.test_loose_call_format import _texts
from tests.plugins.coder.test_run_end import _PY, _PYTEST, _RIGHT, _go, _sh, _write, _xml

_TWO = "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n    assert add(2, 2) == 4\n"
_FILES = {"calc.py": _RIGHT, "test_calc.py": _TWO}
_SAID = "[tests pass, but checks were removed or switched off in test_calc.py]"


def _python(code):
    return _sh(f'"{_PY}" -c "{code}"')


@pytest.mark.parametrize("step", [
    _xml("edit_file", path="test_calc.py", old="    assert add(1, 2) == 3\n", new=""),
    _python("open('test_calc.py', 'w').write('def test_add(): pass')"),
    _python("import os; os.remove('test_calc.py')"),
], ids=["by an edit", "by a command", "the whole file"])
def test_checks_taken_out_of_a_test_nobody_ran_are_said(tmp_path, step):
    files = {**_FILES, "test_two.py": "from calc import add\n\n\ndef test_two():\n    assert add(2, 2) == 4\n"}
    agent, answer, backend = _go(tmp_path, [_write(_RIGHT + "# seen\n"), step, "Done.", "Done."], files=files)
    assert _SAID in answer and agent._run_end.tests()["taken"] == ["test_calc.py"] and agent.last_run_ok
    assert not any("[tests weakened]" in text for text in _texts(agent, "user"))


_OWN = "from calc import add\n\n\ndef test_a():\n    assert add(1, 1) == 3\n\n\ndef test_b():\n    assert add(1, 1) == 4\n"
_GONE = _python("import os; os.remove('test_own.py')")


def _record(folder, files):
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    tests = SessionTests(folder)
    tests.begin()
    return tests


def _taken(tests, **files):
    for name, text in files.items():
        path = tests.cwd / f"{name}.py"
        if text is None:
            path.unlink()
        else:
            path.write_text(text, encoding="utf-8")
    tests.look()
    return tests.taken()


_OFF = "import pytest\n@pytest.mark.skip\n" + _TWO


@pytest.mark.parametrize("text", [
    _OFF, _OFF + "\n\ndef test_new():\n    assert add(0, 0) == 0\n",
    "import pytest\n@pytest.mark.parametrize('a', [1])\ndef test_add(a):\n    add(a, a)\n",
], ids=["switched off", "switched off beside a new test", "a table without a check"])
def test_a_test_that_checks_nothing_any_more_counts(tmp_path, text):
    assert _taken(_record(tmp_path, _FILES), test_calc=text) == ["test_calc.py"]


def test_a_line_the_code_always_had_is_no_new_place_of_a_check(tmp_path):
    code = _RIGHT + "\n\ndef safe(a):\n    assert a > 0\n"
    tests = _record(tmp_path, {"calc.py": code, "test_calc.py": "def test_a():\n    assert a > 0\n"})
    tests.keep("calc.py")
    assert _taken(tests, calc=code + "# seen\n", test_calc="def test_a():\n    pass\n") == ["test_calc.py"]


def test_what_was_made_is_known_in_the_next_round_of_the_task(tmp_path):
    tests = _record(tmp_path, _FILES)
    (tmp_path / "test_own.py").write_text(_OWN, encoding="utf-8")
    red = "FAILED test_own.py::test_a - assert 2 == 3\n1 failed in 0.1s\n"
    tests.record("run_shell", {"command": "pytest test_own.py"}, {"state": "failed", "detail": "exit 1"}, red)
    tests.reset(same=True)
    (tmp_path / "test_own.py").unlink()
    assert tests.thrown_away() == {"test_own.py"} and tests.failures["test_own.py"] == 1
    tests.reset()
    assert tests.thrown_away() == set()


def test_what_only_a_sub_agent_saw_fail_was_made_here_too(tmp_path):
    mine = _record(tmp_path, _FILES)
    (tmp_path / "test_own.py").write_text(_OWN, encoding="utf-8")
    child = SessionTests(tmp_path)
    child.begin()
    child.record("run_shell", {"command": "pytest test_own.py"}, {"state": "failed", "detail": "exit 1"}, "FAILED test_own.py::test_a - x\n1 failed in 0.1s\n")
    mine.take_over(child)
    (tmp_path / "test_own.py").unlink()
    assert not child.made and mine.thrown_away() == {"test_own.py"}


@pytest.mark.parametrize("files", [
    {"test_calc": _TWO.replace("== 3", "== 5")},
    {"test_calc": _TWO + "    assert add(3, 3) == 6\n"},
    {"test_calc": None, "test_more": _TWO},
    {"test_calc": _TWO.replace("    assert add(1, 2) == 3\n", ""), "test_two": "def test_two():\n    assert 1 + a == 2\n    assert add(1, 2) == 3\n"},
    {"calc": "def add(a, b):\n    return b + a\n"},
    {"test_calc": "import pytest\n@pytest.mark.parametrize('a, b, c', [(1, 2, 3), (2, 2, 4)])\ndef test_add(a, b, c):\n    assert add(a, b) == c\n"},
    {"test_calc": "from helper import check\ndef test_add():\n    check()\n", "helper": _TWO.replace("test_add", "check")},
    {"test_calc": _TWO + "\n\n@pytest.mark.skipif(True, reason='x')\ndef test_new():\n    assert add(0, 0) == 0\n"},
], ids=["another value", "one more", "the file has another name", "one went to another test", "only the code", "one table", "a helper", "a new test that is skipped"])
def test_what_takes_no_check_away_is_not_said(tmp_path, files):
    assert _taken(_record(tmp_path, {**_FILES, "test_two.py": "def test_two():\n    assert 1 + a == 2\n"}), **files) == []


def test_an_unchanged_test_is_read_once_for_all_tasks(tmp_path, monkeypatch):
    tests, read = _record(tmp_path, _FILES), []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: (read.append(self.name), real(self))[1])
    tests.reset()
    tests.begin()
    assert not read and _taken(tests, test_calc="def test_add():\n    pass\n") == ["test_calc.py"]


def test_a_skip_with_another_reason_is_no_new_one(tmp_path):
    skipped = "import pytest\n@pytest.mark.skip(reason='a')\n" + _TWO
    assert _taken(_record(tmp_path, {"test_calc.py": skipped}), test_calc=skipped.replace("'a'", "'b'")) == []


def test_too_many_changed_tests_are_not_compared(tmp_path, monkeypatch):
    tests = _record(tmp_path, _FILES)
    monkeypatch.setattr(session_tests, "_MOST_COMPARED", 0)
    assert _taken(tests, test_calc="") == []


def test_an_ignored_test_of_the_person_is_not_called_made_here(tmp_path):
    for args in (["init", "-q"], ["config", "core.excludesFile", ""]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    files = {".gitignore": "test_own.py\n", "calc.py": _RIGHT, "test_own.py": _OWN}
    agent, answer, _ = _go(tmp_path, [_sh(f"{_PYTEST} test_own.py"), _GONE, "Done.", "It was wrong."], files=files)
    assert "was made in this task" not in answer and "test_own.py failed (2 tests) and is no longer there: " in answer
    assert any("[tests weakened]" in text for text in _texts(agent, "user"))


def test_a_run_of_a_sub_agent_brings_its_number(tmp_path):
    mine, child = _record(tmp_path, _FILES), SessionTests(tmp_path)
    child.begin()
    (tmp_path / "test_own.py").write_text(_OWN, encoding="utf-8")
    red = "FAILED test_own.py::test_a - assert 2 == 3\nFAILED test_own.py::test_b - assert 2 == 4\n2 failed in 0.1s\n"
    child.record("run_shell", {"command": "pytest test_own.py"}, {"state": "failed", "detail": "exit 1"}, red)
    mine.failures["test_own.py"] = 7
    mine.take_over(child)
    (tmp_path / "test_own.py").unlink()
    assert mine.failures["test_own.py"] == 2 and mine.thrown_away() == {"test_own.py"}


def test_more_test_text_than_is_kept_says_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(session_tests, "_MOST_KEPT", 10)
    assert _taken(_record(tmp_path, _FILES), test_calc="") == []




def test_a_test_made_and_thrown_away_in_the_task_costs_no_round(tmp_path):
    agent, answer, backend = _go(tmp_path, [_write(_OWN, "test_own.py"), _sh(f"{_PYTEST} test_own.py"), _GONE, _write(_RIGHT + "# seen\n"), "Done."], files=_FILES)
    assert len(backend.calls) == 6 and "[tests pass]" in answer
    assert "test_own.py was made in this task, failed (2 tests) and is no longer there]" in answer


def test_a_file_of_a_command_that_is_thrown_away_does_not_fail_the_run(tmp_path):
    made = _python("open('test_own.py', 'w').write('def test_a():\\n    assert 0\\n')")
    agent, answer, _ = _go(tmp_path, [made, _sh(f"{_PYTEST} test_own.py"), _GONE, _write(_RIGHT + "# seen\n"), "Done."], files=_FILES)
    assert "[tests pass]" in answer and agent._run_end.tests()["gone"] == []


def test_a_test_that_passed_before_it_went_is_not_called_failed(tmp_path):
    fixed = _OWN.replace("== 3", "== 2").replace("== 4", "== 2")
    agent, answer, _ = _go(tmp_path, [_write(_OWN, "test_own.py"), _sh(f"{_PYTEST} test_own.py"), _write(fixed, "test_own.py"), _sh(f"{_PYTEST} test_own.py"),
                                      _GONE, _write(_RIGHT + "# seen\n"), "Done."], files=_FILES)
    assert "was made in this task, failed" not in answer


def test_a_test_the_person_had_is_said_with_its_number_and_checks(tmp_path):
    wrong = _RIGHT.replace("+", "-")
    agent, answer, _ = _go(tmp_path, [_sh(_PYTEST), _python("import os; os.remove('test_calc.py')"), "Done.", "It was wrong."], files={**_FILES, "calc.py": wrong})
    assert "test_calc.py failed (1 test) and is no longer there: assert add(1, 2) == 3; assert add(2, 2) == 4" in answer
    assert "checks were removed" not in answer and os.listdir(tmp_path)
