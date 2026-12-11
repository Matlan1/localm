# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done checks beyond the tests: scratch files the run left, the
project's own linter, and the task's explicit requirements."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from localm.plugins.coder import predone_checks
from localm.plugins.coder.predone_checks import (
    configured_linters, findings_of, scratch_candidates)
from localm.plugins.coder.requirements import (
    Finding, explicit_findings, extract_requirements, model_findings,
    requirements_feedback)
from tests.plugins.coder.test_session_test_gate import _call, _env, _make_agent, _run  # noqa: F401

_PY = Path(sys.executable).as_posix()


def _git_repo(path: Path, files: dict[str, str]) -> None:
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        *args], cwd=path, check=True, capture_output=True)
    git("init", "-q")
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "init")


# ---- scratch files ---------------------------------------------------------

def test_a_debug_script_nothing_refers_to_is_a_scratch_candidate(tmp_path):
    _git_repo(tmp_path, {"app.py": "VALUE = 1\n", "tests/test_app.py": "def test_x():\n    pass\n"})
    (tmp_path / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    (tmp_path / "debug_it.py").write_text("print('x')\n", encoding="utf-8")
    (tmp_path / "helper.py").write_text("H = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_new.py").write_text("def test_y():\n    pass\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("import helper\nVALUE = helper.H\n", encoding="utf-8")
    written = ["app.py", "debug_it.py", "helper.py", "tests/test_new.py"]
    assert scratch_candidates(tmp_path, written) == ["debug_it.py"]


def test_no_candidates_outside_a_git_work_tree(tmp_path):
    (tmp_path / "debug_it.py").write_text("print('x')\n", encoding="utf-8")
    assert scratch_candidates(tmp_path, ["debug_it.py"]) == []


def test_the_run_is_asked_once_about_a_scratch_file_and_may_delete_it(tmp_path):
    _git_repo(tmp_path, {"app.py": "VALUE = 1\n"})
    agent = _make_agent(tmp_path)
    removal = f'"{_PY}" -c "import os; os.remove(\'debug_it.py\')"'
    result, _ = _run(agent, "set VALUE to 2", [
        _call("write_file", path="app.py", content="VALUE = 2\n"),
        _call("write_file", path="debug_it.py", content="print(1)\n"),
        "Done.",
        _call("run_shell", command=removal),
    ])
    asked = [m for m in agent._messages if "[scratch files]" in str(m.get("content", ""))]
    assert len(asked) == 1
    assert "debug_it.py" in str(asked[0]["content"])
    assert not (tmp_path / "debug_it.py").exists()
    assert "FAILED" not in result


def test_a_scratch_file_the_run_keeps_is_not_asked_about_twice(tmp_path):
    _git_repo(tmp_path, {"app.py": "VALUE = 1\n"})
    agent = _make_agent(tmp_path)
    _run(agent, "set VALUE to 2", [
        _call("write_file", path="app.py", content="VALUE = 2\n"),
        _call("write_file", path="debug_it.py", content="print(1)\n"),
        "Done.",
        "Done, debug_it.py belongs to the change.",
    ])
    asked = [m for m in agent._messages if "[scratch files]" in str(m.get("content", ""))]
    assert len(asked) == 1


# ---- lint ------------------------------------------------------------------

_LINTER = (
    "import sys\n"
    "bad = 0\n"
    "for name in sys.argv[1:]:\n"
    "    for number, line in enumerate(open(name, encoding='utf-8'), 1):\n"
    "        if 'BAD' in line:\n"
    "            bad += 1\n"
    "            print(f'{name}:{number}:5: E999 the word BAD is not allowed')\n"
    "sys.exit(1 if bad else 0)\n")


@pytest.fixture
def fake_ruff(tmp_path, monkeypatch):
    script = tmp_path.parent / f"{tmp_path.name}_linter.py"
    script.write_text(_LINTER, encoding="utf-8")
    monkeypatch.setattr(
        predone_checks, "_tool_command",
        lambda cwd, name, files: [sys.executable, str(script), *files])
    (tmp_path / "ruff.toml").write_text("line-length = 100\n", encoding="utf-8")
    return script


def test_a_linter_finding_in_a_changed_file_goes_back_to_the_model(tmp_path, fake_ruff):
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "add a value", [
        _call("write_file", path="app.py", content="VALUE = 1  # BAD\n"),
        "Done.",
        _call("write_file", path="app.py", content="VALUE = 1\n"),
    ])
    sent = [str(m.get("content", "")) for m in agent._messages if "[lint]" in str(m.get("content", ""))]
    assert len(sent) == 1
    assert "app.py:1:5: E999 the word BAD is not allowed" in sent[0]
    assert "[lint]" not in result


def test_a_linter_finding_left_unfixed_is_named_in_the_answer(tmp_path, fake_ruff):
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "add a value", [
        _call("write_file", path="app.py", content="VALUE = 1  # BAD\n"),
    ])
    assert "[lint] ruff still reports 1 problem(s)" in result
    assert agent._last_run_ok is not False


def test_a_project_without_linter_configuration_runs_no_linter(tmp_path):
    assert configured_linters(tmp_path) == []
    (tmp_path / "pyproject.toml").write_text("[tool.ruff]\nline-length = 100\n", encoding="utf-8")
    (tmp_path / ".flake8").write_text("[flake8]\n", encoding="utf-8")
    assert configured_linters(tmp_path) == ["ruff", "flake8"]


def test_findings_are_read_from_the_linters_own_output():
    ruff = "app.py:3:1: F401 [*] `os` imported but unused\nFound 1 error.\n"
    assert findings_of(ruff) == {"app.py: F401 [*] `os` imported but unused"}
    pyright = "  C:\\proj\\app.py:4:5 - error: \"x\" is not defined (reportUndefinedVariable)\n"
    assert any("is not defined" in f for f in findings_of(pyright))
    eslint = "/proj/a.js\n  3:7  error  'x' is assigned a value but never used  no-unused-vars\n"
    assert findings_of(eslint) == {"/proj/a.js: error  'x' is assigned a value but never used  no-unused-vars"}
    assert findings_of("All checks passed!") == frozenset()


# ---- requirements ----------------------------------------------------------

_TASK = """\
# Task: keep session files out of commits

## The problem as the user sees it

The tool stages everything.

## Expected behaviour

- The session folder is never committed by the coder's commit tools: not when no files are named.
- Everything else under `.localcoder` stays committable as before.
- The protection lives in one file inside `.localcoder`, and is safe to repeat.

## Constraints

- Windows and Linux, with the git the user has installed.
- Repository rules: no em or en dashes (U+2014, U+2013) in any file you write.

## Interface the checks rely on

The hidden test module imports `PRIVATE_PROJECT_PATHS` from `pkg.tools.git`: a tuple of the two project-relative paths, written with forward slashes (`".localcoder/sessions"`, `".localcoder/repl_history"`). It also calls the existing `tool_git_commit`.
"""


def test_the_requirements_of_a_task_are_its_bullets_and_obligation_sentences():
    found = extract_requirements(_TASK)
    assert any(r.startswith("The session folder is never committed") for r in found)
    assert any("lives in one file inside `.localcoder`" in r for r in found)
    assert any("no em or en dashes" in r for r in found)
    assert not any(r.startswith("The tool stages everything") for r in found)


def _pkg(tmp_path: Path, text: str) -> None:
    folder = tmp_path / "pkg" / "tools"
    folder.mkdir(parents=True)
    (folder / "git.py").write_text(text, encoding="utf-8")


def test_a_constant_defined_inside_a_function_is_not_the_exported_name(tmp_path):
    _pkg(tmp_path, "def tool_git_commit():\n    PRIVATE_PROJECT_PATHS = ('a',)\n    return 1\n")
    found = explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"])
    assert len(found) == 1
    assert found[0].by == "checked"
    assert "`PRIVATE_PROJECT_PATHS` is not defined at the top level of pkg/tools/git.py" in found[0].evidence
    assert "`tool_git_commit` (line 2)" in found[0].evidence


def test_the_exported_name_must_hold_the_listed_values_as_a_tuple(tmp_path):
    _pkg(tmp_path, 'PRIVATE_PROJECT_PATHS = [".localcoder/sessions"]\n')
    found = explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"])
    assert [f.evidence for f in found] == [
        '`PRIVATE_PROJECT_PATHS` in pkg/tools/git.py (line 1) lacks ".localcoder/repl_history"']
    _pkg2 = tmp_path / "pkg" / "tools" / "git.py"
    _pkg2.write_text('PRIVATE_PROJECT_PATHS = [".localcoder/sessions", ".localcoder/repl_history"]\n',
                     encoding="utf-8")
    assert "is a list, not a tuple" in explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"])[0].evidence
    _pkg2.write_text('PRIVATE_PROJECT_PATHS = (".localcoder/sessions", ".localcoder/repl_history")\n',
                     encoding="utf-8")
    assert explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"]) == []


def test_a_task_that_bans_dashes_finds_them_in_the_written_files(tmp_path):
    _pkg(tmp_path, 'PRIVATE_PROJECT_PATHS = (".localcoder/sessions", ".localcoder/repl_history")\n'
                   "# a note \u2014 with a dash\n")
    found = explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"])
    assert len(found) == 1 and "pkg/tools/git.py:2" in found[0].evidence


def test_a_module_outside_the_project_is_not_judged(tmp_path):
    assert explicit_findings(tmp_path, "It imports `x` from `otherpkg.mod`.", []) == []


def _chat(reply: str):
    return lambda messages, **kw: reply


def test_a_met_claim_needs_a_hunk_that_is_in_the_diff():
    diff = "+++ b/a.py\n+PATHS = ('a',)\n"
    reqs = ["PATHS exists", "the file is signed"]
    reply = ('{"results": [{"id": 1, "status": "met", "hunk": "PATHS = (\'a\',)"},'
             '{"id": 2, "status": "met", "hunk": "# signed by me"}]}')
    found = model_findings(_chat(reply), reqs, diff)
    assert [f.requirement for f in found] == ["the file is signed"]
    assert "named no line of the diff" in found[0].evidence


def test_an_unmet_requirement_is_reported_with_the_models_reason():
    reply = '{"results": [{"id": 1, "status": "unmet", "hunk": "", "why": "the code writes .git/info/exclude"}]}'
    found = model_findings(_chat(reply), ["it lives in one file inside .localcoder"], "+x\n")
    assert found == [Finding("it lives in one file inside .localcoder",
                             "the code writes .git/info/exclude")]


def test_a_model_that_cannot_answer_is_none_not_a_pass():
    assert model_findings(_chat("no idea"), ["r"], "+x\n") is None

    def broken(messages, **kw):
        raise RuntimeError("down")
    assert model_findings(broken, ["r"], "+x\n") is None


def test_the_unmet_requirements_message_quotes_each_and_what_was_found():
    text = requirements_feedback([Finding("must be a tuple", "it is a list", "checked")])
    assert 'Requirement: "must be a tuple"' in text
    assert "Found (checked in the files): it is a list" in text


_TASK_RUN = (
    "Add the constant.\n\n## Interface\n\n"
    "The tests import `PRIVATE_PATHS` from `pkg.tools.git`: a tuple of "
    '(`"a"`, `"b"`).\n')


def test_a_done_that_misses_a_stated_name_is_sent_back_and_then_accepted(tmp_path):
    (tmp_path / "pkg" / "tools").mkdir(parents=True)
    (tmp_path / "pkg" / "tools" / "git.py").write_text("X = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    inside = "def commit():\n    PRIVATE_PATHS = ('a', 'b')\n    return PRIVATE_PATHS\n"
    outside = "PRIVATE_PATHS = ('a', 'b')\n"
    result, _ = _run(agent, _TASK_RUN, [
        _call("write_file", path="pkg/tools/git.py", content=inside),
        "Done.",
        _call("write_file", path="pkg/tools/git.py", content=outside),
    ])
    sent = [str(m.get("content", "")) for m in agent._messages
            if "[requirements]" in str(m.get("content", ""))]
    assert len(sent) == 1
    assert "`PRIVATE_PATHS` is not defined at the top level of pkg/tools/git.py" in sent[0]
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


def test_a_stated_name_still_missing_at_the_end_fails_the_run_and_is_named(tmp_path):
    (tmp_path / "pkg" / "tools").mkdir(parents=True)
    (tmp_path / "pkg" / "tools" / "git.py").write_text("X = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    inside = "def commit():\n    PRIVATE_PATHS = ('a', 'b')\n    return PRIVATE_PATHS\n"
    result, _ = _run(agent, _TASK_RUN, [
        _call("write_file", path="pkg/tools/git.py", content=inside),
    ])
    assert "[requirements not met]" in result
    assert "PRIVATE_PATHS" in result
    assert agent._last_run_ok is False


def test_names_bound_by_unpacking_branches_and_star_imports_are_defined(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "x.py").write_text("ok = 1\n", encoding="utf-8")
    (pkg / "__init__.py").write_text(
        "try:\n    import tomllib\nexcept ImportError:\n    tomllib = None\n"
        "A, B = 1, 2\nif True:\n    C = 3\nfrom .x import *\n", encoding="utf-8")
    for name in ("A", "B", "C", "tomllib", "ok"):
        task = f"Requirements:\n- `{name}` from `pkg` must be importable."
        assert explicit_findings(tmp_path, task, ["pkg/__init__.py"]) == []


def test_a_missing_name_is_still_found_in_a_module_without_star_imports(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("A, B = 1, 2\n", encoding="utf-8")
    task = "Requirements:\n- `Z` from `pkg` must be importable."
    assert [f.by for f in explicit_findings(tmp_path, task, ["pkg/__init__.py"])] == ["checked"]


def test_a_dash_the_run_did_not_write_is_not_held_against_it(tmp_path):
    _git_repo(tmp_path, {"notes.py": "# old \u2013 line\nX = 1\n"})
    (tmp_path / "notes.py").write_text("# old \u2013 line\nX = 2\n", encoding="utf-8")
    task = "Never use em dashes or en dashes in files you write."
    assert explicit_findings(tmp_path, task, ["notes.py"]) == []
    (tmp_path / "notes.py").write_text("# old \u2013 line\nX = 2  # new \u2014 note\n",
                                       encoding="utf-8")
    found = explicit_findings(tmp_path, task, ["notes.py"])
    assert found and "notes.py:2" in found[0].evidence and "notes.py:1" not in found[0].evidence


def test_a_scratch_file_is_found_from_a_subdirectory_of_the_repository(tmp_path):
    _git_repo(tmp_path, {"app/main.py": "V = 1\n", "app/tests/test_main.py": "def test_a():\n    pass\n"})
    app = tmp_path / "app"
    (app / "debug_it.py").write_text("print(1)\n", encoding="utf-8")
    (app / "tests" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    written = ["debug_it.py", "tests/test_new.py"]
    assert scratch_candidates(app, written) == ["debug_it.py"]


def test_a_file_the_task_names_is_not_scratch(tmp_path):
    _git_repo(tmp_path, {"app.py": "V = 1\n"})
    (tmp_path / "fizzbuzz.py").write_text("print(1)\n", encoding="utf-8")
    assert scratch_candidates(tmp_path, ["fizzbuzz.py"]) == ["fizzbuzz.py"]
    assert scratch_candidates(tmp_path, ["fizzbuzz.py"], task="create fizzbuzz.py") == []
