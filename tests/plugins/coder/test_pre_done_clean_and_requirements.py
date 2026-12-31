# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done checks beyond the tests: scratch files the run left, the
project's own linter, and the task's explicit requirements."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from unittest.mock import patch

from localm.plugins.coder import predone_checks
from localm.plugins.coder.predone_checks import (
    configured_linters, scratch_candidates)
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
        _call("read_file", path="app.py"),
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
        _call("read_file", path="app.py"),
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
        lambda cwd, name, files, download=None: [sys.executable, str(script), *files])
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


def _found(name: str, output: str) -> set[str]:
    return {f"{file}: {problem}" for file, problem, *_ in predone_checks._reported(predone_checks._BY_NAME[name], output)}


def test_findings_are_read_from_the_linters_own_output():
    ruff = "app.py:3:1: F401 [*] `os` imported but unused\nFound 1 error.\n"
    assert _found("ruff", ruff) == {"app.py: F401 [*] `os` imported but unused"}
    pyright = "  C:\\proj\\app.py:4:5 - error: \"x\" is not defined (reportUndefinedVariable)\n"
    assert any("is not defined" in f for f in _found("pyright", pyright))
    eslint = "/proj/a.js\n  3:7  error  'x' is assigned a value but never used  no-unused-vars\n"
    assert _found("eslint", eslint) == {"/proj/a.js: error  'x' is assigned a value but never used  no-unused-vars"}
    assert _found("ruff", "All checks passed!") == set()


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
    assert found[0].by == "heuristic"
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
    found = explicit_findings(tmp_path, _TASK, ["pkg/tools/git.py"], start_text=lambda rel: "")
    assert len(found) == 1 and "pkg/tools/git.py:2" in found[0].evidence


def test_a_module_outside_the_project_is_not_judged(tmp_path):
    assert explicit_findings(tmp_path, "It imports `x` from `otherpkg.mod`.", []) == []


def _chat(reply: str):
    return lambda messages, **kw: reply


def test_a_met_claim_needs_a_hunk_that_is_in_the_diff():
    diffs = {"a.py": "+++ b/a.py\n+PATHS = ('a',)\n"}
    reqs = ["PATHS exists", "the file is signed"]
    reply = ('{"results": [{"id": 1, "status": "met", "hunk": "PATHS = (\'a\',)"},'
             '{"id": 2, "status": "met", "hunk": "# signed by me"}]}')
    found = model_findings(_chat(reply), reqs, diffs)
    assert [f.requirement for f in found] == ["the file is signed"]
    assert "quoted no line of the changed files" in found[0].evidence


_ADDED = ("--- a/store.py\n+++ b/store.py\n@@ -80,6 +92,11 @@ def record_result(job_id, result):\n"
          "         with self._locked():\n"
          "+            jobs, extras = self._load()\n"
          "+            if job_id not in jobs:\n"
          "+                # Job was deleted while run was in progress - don't save result\n"
          "+                return None\n"
          "-        folder = _FOLDER\n"
          "         d = self._result_dir(job_id)\n")


def _claims(requirement, quote):
    reply = json.dumps({"results": [{"id": 1, "status": "met", "hunk": quote}]})
    return model_findings(_chat(reply), [requirement], {"store.py": _ADDED})


@pytest.mark.parametrize("quote", [
    "if job_id not in jobs:\n                # Job was deleted while run was in progress - don't save result\n                return None",
    "+            if job_id not in jobs:\n+                # Job was deleted while run was in progress - don't save result\n+                return None",
    "with self._locked():\n    jobs, extras = self._load()",
    "return None\n        d = self._result_dir(job_id)",
    "-        folder = _FOLDER\n+            if job_id not in jobs:",
])
def test_a_quote_of_several_lines_is_found_with_and_without_the_signs_of_the_diff(quote):
    assert _claims("A result of a deleted `job_id` is not kept in `store`.", quote) == []


@pytest.mark.parametrize("quote", ["folder = _FOLDER", "-        folder = _FOLDER"])
def test_a_line_that_is_taken_away_proves_only_that_it_is_gone(quote):
    assert "quoted no line of the changed files" in _claims("Every result goes to `_FOLDER`.", quote)[0].evidence
    assert _claims("`_FOLDER` is no longer used.", quote) == []


def test_an_unmet_requirement_is_reported_with_the_models_reason():
    reply = '{"results": [{"id": 1, "status": "unmet", "hunk": "", "why": "the code writes .git/info/exclude"}]}'
    found = model_findings(_chat(reply), ["it lives in one file inside .localcoder"],
                           {"a.py": "+x\n"})
    assert found == [Finding("it lives in one file inside .localcoder",
                             "the code writes .git/info/exclude")]


def test_a_model_that_cannot_answer_is_none_not_a_pass():
    assert model_findings(_chat("no idea"), ["r"], {"a.py": "+x\n"}) is None

    def broken(messages, **kw):
        raise RuntimeError("down")
    assert model_findings(broken, ["r"], {"a.py": "+x\n"}) is None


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
        _call("read_file", path="pkg/tools/git.py"),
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


def test_a_stated_name_still_missing_at_the_end_is_advice_and_does_not_fail_the_run(tmp_path):
    (tmp_path / "pkg" / "tools").mkdir(parents=True)
    (tmp_path / "pkg" / "tools" / "git.py").write_text("X = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    inside = "def commit():\n    PRIVATE_PATHS = ('a', 'b')\n    return PRIVATE_PATHS\n"
    result, _ = _run(agent, _TASK_RUN, [
        _call("read_file", path="pkg/tools/git.py"),
        _call("write_file", path="pkg/tools/git.py", content=inside),
    ])
    assert "[requirements not met]" not in result
    sent = [str(m.get("content", "")) for m in agent._messages
            if "[requirements]" in str(m.get("content", ""))]
    assert len(sent) == 1 and "PRIVATE_PATHS" in sent[0]
    assert agent._last_run_ok is not False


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
    assert [f.by for f in explicit_findings(tmp_path, task, ["pkg/__init__.py"])] == ["heuristic"]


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


# ---- wording of the export check ---------------------------------------------

@pytest.mark.parametrize("sentence", [
    "Remove `legacy_helper` from `pkg.mod`.",
    "Move `main` from `app.py` into `pkg.mod`.",
    "Rename `old_name` from `pkg.mod` to `new_name`.",
    "Stop importing `helper` from `pkg.mod`.",
    "Delete `helper` from `pkg.mod` and drop its tests.",
    "`helper` from `pkg.mod` is no longer needed.",
])
def test_a_sentence_that_removes_or_moves_a_name_is_not_an_export_requirement(tmp_path, sentence):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("OTHER = 1\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("OTHER = 1\n", encoding="utf-8")
    assert explicit_findings(tmp_path, sentence, ["pkg/mod.py"]) == []


@pytest.mark.parametrize("sentence", [
    "Add `helper` from `pkg.mod` to the exports.",
    "`helper` from `pkg.mod` must exist.",
    "Create `helper` from `pkg.mod`.",
])
def test_a_sentence_that_creates_or_requires_a_name_is_checked(tmp_path, sentence):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("OTHER = 1\n", encoding="utf-8")
    found = explicit_findings(tmp_path, sentence, ["pkg/mod.py"])
    assert [f.by for f in found] == ["heuristic"]
    (pkg / "mod.py").write_text("def helper():\n    pass\n", encoding="utf-8")
    assert explicit_findings(tmp_path, sentence, ["pkg/mod.py"]) == []


def test_a_file_name_is_not_a_module(tmp_path):
    (tmp_path / "app.py").write_text("def main():\n    pass\n", encoding="utf-8")
    task = "The tests import `main` from `app.py` and `run` from `app.py`."
    assert explicit_findings(tmp_path, task, ["app.py"]) == []


def test_each_bullet_is_read_on_its_own(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("OTHER = 1\n", encoding="utf-8")
    task = ("## Notes\n- Never touch the network.\n- The tests import `helper` from "
            "`pkg.mod`.\n")
    assert len(explicit_findings(tmp_path, task, ["pkg/mod.py"])) == 1


# ---- dashes the run wrote ------------------------------------------------------

def test_a_dash_already_in_a_file_is_not_the_runs_outside_git(tmp_path):
    (tmp_path / "README.md").write_text("A line \u2014 with a dash\nB\n", encoding="utf-8")
    task = "Never use em dashes in the files you write."
    old = (tmp_path / "README.md").read_text(encoding="utf-8")
    (tmp_path / "README.md").write_text(old + "C\n", encoding="utf-8")
    assert explicit_findings(tmp_path, task, ["README.md"],
                             start_text=lambda rel: old) == []
    (tmp_path / "README.md").write_text(old + "D \u2013 new\n", encoding="utf-8")
    found = explicit_findings(tmp_path, task, ["README.md"], start_text=lambda rel: old)
    assert len(found) == 1 and "README.md:3" in found[0].evidence


def test_a_file_whose_start_is_not_known_is_not_judged_for_dashes(tmp_path):
    (tmp_path / "a.py").write_text("# x \u2014 y\n", encoding="utf-8")
    task = "Never use em dashes in the files you write."
    assert explicit_findings(tmp_path, task, ["a.py"], start_text=lambda rel: None) == []
    assert explicit_findings(tmp_path, task, ["a.py"]) == []


# ---- the model check -------------------------------------------------------------

def test_a_stray_character_is_not_a_hunk_that_meets_a_requirement():
    diffs = {"a.py": "+++ b/a.py\n+def helper():\n+    return {}\n"}
    reply = '{"results": [{"id": 1, "status": "met", "hunk": "}"}]}'
    found = model_findings(_chat(reply), ["`helper` returns a dict"], diffs)
    assert len(found) == 1 and "quoted no line" in found[0].evidence


def test_a_hunk_that_does_not_concern_the_requirement_is_not_proof():
    diffs = {"a.py": "+++ b/a.py\n+import os\n+def helper():\n    pass\n"}
    reply = '{"results": [{"id": 1, "status": "met", "hunk": "import os"}]}'
    assert len(model_findings(_chat(reply), ["`helper` returns a dict"], diffs)) == 1
    reply = '{"results": [{"id": 1, "status": "met", "hunk": "def helper():"}]}'
    assert model_findings(_chat(reply), ["`helper` returns a dict"], diffs) == []


def test_the_model_reads_the_files_a_requirement_names_whole_and_no_others():
    big = "+x = 1\n" * 1500
    diffs = {"a.py": "+++ b/a.py\n" + big, "b.py": "+++ b/b.py\n+def target():\n+    pass\n"}
    prompts = []

    def chat(messages, **kw):
        prompts.append(messages[0]["content"])
        return '{"results": [{"id": 1, "status": "met", "hunk": "def target():"}]}'
    assert model_findings(chat, ["`target` is defined in b.py"], diffs) == []
    assert len(prompts) == 1
    assert "def target():" in prompts[0] and "x = 1" not in prompts[0]
    assert "left out" not in prompts[0]


def test_a_diff_too_large_to_send_whole_is_not_cut_in_the_middle():
    diffs = {"a.py": "+++ b/a.py\n" + "+x = 1\n" * 4000}
    asked = []

    def chat(messages, **kw):
        asked.append(1)
        return "{}"
    assert model_findings(chat, ["the module is fast"], diffs) == []
    assert asked == []


def test_requirements_about_different_files_are_asked_separately():
    diffs = {"a.py": "+++ b/a.py\n+def one():\n+    pass\n",
             "b.py": "+++ b/b.py\n+def two():\n+    pass\n"}
    seen = []

    def chat(messages, **kw):
        seen.append(messages[0]["content"])
        return '{"results": []}'
    model_findings(chat, ["`one` is defined in a.py", "`two` is defined in b.py"], diffs)
    assert len(seen) == 2


# ---- the gate -----------------------------------------------------------------------

_REQ_TASK = ("Add helper().\n\n## Requirements\n\n- `helper` must return a dict in mod.py.\n")


def _advice_agent(tmp_path, reply):
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = reply
    return agent


def test_a_model_finding_goes_back_once_and_never_fails_the_run(tmp_path):
    reply = ('{"results": [{"id": 1, "status": "unmet", "hunk": "", '
             '"why": "helper returns a list"}]}')
    agent, seen = _advice_agent(tmp_path, reply), []
    agent.on_event = seen.append
    result, _ = _run(agent, _REQ_TASK, [
        _call("write_file", path="mod.py", content="def helper():\n    return []\n"),
        "Done.",
        _call("write_file", path="mod.py", content="def helper():\n    return {}\n"),
    ])
    sent = [str(m.get("content", "")) for m in agent._messages
            if "[requirements]" in str(m.get("content", ""))]
    assert len(sent) == 1 and "advice" in sent[0]
    [doubts] = [e["doubts"] for e in seen if e.get("doubts")]
    assert len(doubts) == 1 and "helper returns a list" in doubts[0]
    assert agent.backend.chat.call_count == 1
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


def test_a_model_finding_left_unfixed_is_not_named_in_the_answer(tmp_path):
    reply = ('{"results": [{"id": 1, "status": "unmet", "hunk": "", '
             '"why": "helper returns a list"}]}')
    agent = _advice_agent(tmp_path, reply)
    result, _ = _run(agent, _REQ_TASK, [
        _call("write_file", path="mod.py", content="def helper():\n    return []\n"),
    ])
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


def test_a_removal_task_that_is_done_is_not_failed_by_the_export_check(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def legacy_helper():\n    pass\n\nKEEP = 1\n",
                                             encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    task = "Remove `legacy_helper` from `pkg.mod`. It must not be imported anywhere."
    result, _ = _run(agent, task, [
        _call("read_file", path="pkg/mod.py"),
        _call("write_file", path="pkg/mod.py", content="KEEP = 1\n"),
    ])
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


def test_the_gates_read_the_current_request_of_a_session(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "git.py").write_text("X = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    first = "The tests import `FIRST_NAME` from `pkg.git`: a tuple of one string."
    second = "Say hello in notes.txt."
    with patch.object(agent, "_call_llm", side_effect=iter([
            _call("read_file", path="pkg/git.py"),
            _call("write_file", path="pkg/git.py", content="FIRST_NAME = ('a',)\n"),
            "Done."])):
        agent.chat(first)
    with patch.object(agent, "_call_llm", side_effect=iter([
            _call("write_file", path="pkg/git.py", content="OTHER = 1\n"),
            _call("write_file", path="notes.txt", content="hello\n"),
            "Done."])):
        agent.chat(second)
    assert not any("[requirements]" in str(m.get("content", "")) for m in agent._messages)
    assert agent._last_run_ok is not False


def test_the_scratch_check_looks_at_this_requests_files_only(tmp_path):
    _git_repo(tmp_path, {"app.py": "V = 1\n"})
    agent = _make_agent(tmp_path)
    with patch.object(agent, "_call_llm", side_effect=iter([
            _call("write_file", path="debug_one.py", content="print(1)\n"),
            "Done.", "Done."])):
        agent.chat("first request")
    first_asks = [m for m in agent._messages if "[scratch files]" in str(m.get("content", ""))]
    with patch.object(agent, "_call_llm", side_effect=iter([
            _call("read_file", path="app.py"),
            _call("write_file", path="app.py", content="V = 2\n"), "Done."])):
        agent.chat("second request")
    second_asks = [m for m in agent._messages if "[scratch files]" in str(m.get("content", ""))]
    assert len(first_asks) == 1 and len(second_asks) == 1


def test_advice_given_with_a_checked_finding_is_not_given_again(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    reply = ('{"results": [{"id": 1, "status": "unmet", "hunk": "", '
             '"why": "NAMES is not a tuple"}]}')
    agent = _advice_agent(tmp_path, reply)
    task = ("Never use em dashes in the files you write.\n\n"
            "The tests import `NAMES` from `pkg.mod`.\n\n## Requirements\n\n"
            "- `NAMES` must be a tuple in pkg/mod.py.\n")
    dash = chr(0x2014)
    result, _ = _run(agent, task, [
        _call("read_file", path="pkg/mod.py"),
        _call("write_file", path="pkg/mod.py",
              content=f"# note {dash} here\ndef f():\n    NAMES = ('a',)\n"),
        "Done.",
        _call("write_file", path="pkg/mod.py", content="NAMES = ('a',)\n"),
    ])
    sent = [str(m.get("content", "")) for m in agent._messages
            if "[requirements]" in str(m.get("content", ""))]
    assert len(sent) == 1
    assert "a dash character is in pkg/mod.py:1" in sent[0]
    assert "not defined at the top level" in sent[0] and "advice" in sent[0]
    assert agent._last_run_ok is not False


@pytest.mark.parametrize("sentence", [
    "Make sure `helper` from `pkg.mod` doesn't exist.",
    "`helper` from `pkg.mod` isn't defined after this change.",
    "`helper` from `pkg.mod` has to go away.",
    "Wipe `helper` from `pkg.mod` so nothing defines it.",
])
def test_a_reading_of_the_wording_never_fails_a_run(tmp_path, sentence):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("OTHER = 1\n", encoding="utf-8")
    found = explicit_findings(tmp_path, sentence, ["pkg/mod.py"])
    assert all(f.by != "checked" for f in found)


def test_a_wipe_task_that_is_done_ends_ok(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def legacy_helper():\n    pass\n\nKEEP = 1\n",
                                             encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    task = "Wipe `legacy_helper` from `pkg.mod` so nothing defines it."
    result, _ = _run(agent, task, [
        _call("read_file", path="pkg/mod.py"),
        _call("write_file", path="pkg/mod.py", content="KEEP = 1\n"),
    ])
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


# ---- a file the task says to create ---------------------------------------------

def test_a_file_the_task_says_to_create_must_exist(tmp_path):
    task = "Create `docs/notes.md` with the release notes."
    found = explicit_findings(tmp_path, task, [])
    assert [f.by for f in found] == ["checked"]
    assert "docs/notes.md" in found[0].evidence
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.md").write_text("x\n", encoding="utf-8")
    assert explicit_findings(tmp_path, task, []) == []


@pytest.mark.parametrize("sentence", [
    "Do not create `scratch.py`.",
    "Create `extra.py` only if the module needs it.",
    "Create `extra.py` or put the code in `main.py`.",
    "Create `/etc/hosts.py`.",
    "Create `../outside.py`.",
    "Create `thing` in the project.",
])
def test_a_create_sentence_with_a_condition_or_negation_is_not_read(tmp_path, sentence):
    assert explicit_findings(tmp_path, sentence, []) == []


def test_a_run_that_never_creates_the_file_it_was_told_to_ends_not_ok(tmp_path):
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    result, _ = _run(agent, "Create `notes.md` with a greeting.", [
        _call("write_file", path="other.txt", content="x\n"),
    ])
    assert "[requirements not met]" in result and "notes.md" in result
    assert agent._last_run_ok is False


def test_a_run_that_creates_the_file_ends_ok(tmp_path):
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    result, _ = _run(agent, "Create `notes.md` with a greeting.", [
        _call("write_file", path="notes.md", content="hello\n"),
    ])
    assert "[requirements not met]" not in result
    assert agent._last_run_ok is not False


# ---- added lines ---------------------------------------------------------------------

def test_added_lines_of_a_long_repetitive_file_are_found_exactly_and_fast():
    import time

    from localm.plugins.coder.run_baseline import added_line_numbers
    old = "\n".join(f"row {i % 7}" for i in range(19000)) + "\n"
    new = old + "brand new one\nrow 3\nbrand new two\n"
    started = time.monotonic()
    added = added_line_numbers(old, new)
    assert time.monotonic() - started < 2.0
    assert added == {19001, 19003} or len(added) == 3
    assert len(added) == 3
    assert {19001, 19003} <= added


def test_a_line_moved_within_a_file_is_not_added():
    from localm.plugins.coder.run_baseline import added_line_numbers
    assert added_line_numbers("a\nb\nc\n", "c\na\nb\n") == set()
    assert added_line_numbers("a\nb\n", "a\nb\nb\n") == {3}
