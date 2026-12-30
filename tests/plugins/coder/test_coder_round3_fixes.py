# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coder fixes found by the S1 replay runs: the project's commands run without
localm's own variables, the lint and requirements gates run in the round of a
red test run, a refused edit names its missing opener, a new method gets a fair
try before the write-loop breaker stops the run, an edit that removes a
definition names it and who still uses it, and read_file's wrapper tags are not
written into files."""

from __future__ import annotations

import json
import os
import sys

import pytest

from localm.config import user_command_env
from localm.inference import tool_formats as tf
from localm.plugins.coder import predone_checks
from localm.plugins.coder.tools.base import run_subprocess
from localm.plugins.coder.tools.files import (
    _refusal_advice,
    _wrapper_tag_leak,
    tool_edit_file,
    tool_write_file,
)
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import _agent, _run
from tests.plugins.coder.test_session_test_gate import _call, _env, _make_agent  # noqa: F401
from tests.plugins.coder.test_session_test_gate import _run as _run_session


def _users(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"]


# ---- (1) localm's variables do not reach the project's commands ------------

def test_user_command_env_drops_every_localm_variable():
    env = user_command_env({"LOCALM_MODE": "full", "LOCALM_HOME": "h", "localm_api_key": "k",
                            "PATH": "p", "MY_SETTING": "1"})
    assert env == {"PATH": "p", "MY_SETTING": "1"}


def test_a_project_command_does_not_inherit_the_coders_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "full")
    monkeypatch.setenv("LOCALM_API_KEY", "secret")
    monkeypatch.setenv("KEEP_ME", "yes")
    code = ("import os; print(sorted(k for k in os.environ if k.startswith('LOCALM_')), "
            "os.environ.get('KEEP_ME'))")
    result = run_subprocess([sys.executable, "-c", code], tmp_path, timeout=60)
    assert result.stdout.strip() == "['LOCALM_STARTED_BY_CODER'] yes", result


def _mcp_env(tmp_path, monkeypatch, config_env):
    from localm.plugins.coder import mcp
    seen = {}

    def start(argv, **kwargs):
        seen.update(kwargs["env"])
        raise FileNotFoundError("stop here")

    monkeypatch.setattr(mcp.procs, "start", start)
    server = mcp.MCPServer("x", "tool", [], env=config_env, cwd=tmp_path)
    with pytest.raises(mcp.MCPError):
        server.start()
    return seen


def test_an_mcp_server_without_an_env_block_keeps_the_installs_localm_variables(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", "/the/install")
    monkeypatch.setenv("LOCALM_API_KEY", "k")
    monkeypatch.setenv("LOCALM_URL", "http://h/v1")
    seen = _mcp_env(tmp_path, monkeypatch, {})
    assert (seen.get("LOCALM_HOME"), seen.get("LOCALM_API_KEY"), seen.get("LOCALM_URL")) == (
        "/the/install", "k", "http://h/v1")


def test_an_mcp_server_gets_the_localm_variables_its_config_names(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", "/the/install")
    seen = _mcp_env(tmp_path, monkeypatch, {"LOCALM_URL": "http://other/v1"})
    assert seen.get("LOCALM_URL") == "http://other/v1"
    assert seen.get("LOCALM_HOME") == "/the/install"


def test_keep_localm_drops_only_the_pin_markers():
    env = user_command_env({"LOCALM_HOME": "h", "PATH": "p"}, keep_localm=True)
    assert env == {"LOCALM_HOME": "h", "PATH": "p"}


# ---- (2) lint and requirements run in the round of a red test run ----------

_LINTER = (
    "import sys\n"
    "bad = 0\n"
    "for name in sys.argv[1:]:\n"
    "    for number, line in enumerate(open(name, encoding='utf-8'), 1):\n"
    "        if 'BAD' in line:\n"
    "            bad += 1\n"
    "            print(f'{name}:{number}:5: E999 the word BAD is not allowed')\n"
    "sys.exit(1 if bad else 0)\n")

_RED_TEST = "def test_value():\n    assert False, 'the value is wrong'\n"


@pytest.fixture
def fake_ruff(tmp_path, monkeypatch):
    script = tmp_path.parent / f"{tmp_path.name}_linter.py"
    script.write_text(_LINTER, encoding="utf-8")
    monkeypatch.setattr(
        predone_checks, "_tool_command",
        lambda cwd, name, files, download=None: [sys.executable, str(script), *files])
    (tmp_path / "ruff.toml").write_text("line-length = 100\n", encoding="utf-8")
    return script


def test_a_lint_finding_goes_back_in_the_message_of_the_failing_tests(tmp_path, fake_ruff):
    agent = _make_agent(tmp_path)
    _run_session(agent, "add a value", [
        _call("write_file", path="app.py", content="VALUE = 1  # BAD\n"),
        _call("write_file", path="test_app.py", content=_RED_TEST),
        "Done.",
    ])
    both = [u for u in _users(agent) if "[tests]" in u and "[lint]" in u]
    assert both, _users(agent)
    assert "the value is wrong" in both[0]
    assert "app.py:1:5: E999 the word BAD is not allowed" in both[0]
    assert not [u for u in _users(agent) if "[lint]" in u and "[tests]" not in u]


_TASK_RUN = (
    "Add the constant.\n\n## Interface\n\n"
    "The tests import `PRIVATE_PATHS` from `pkg.tools.git`: a tuple of "
    '(`"a"`, `"b"`).\n')


def test_an_unmet_requirement_goes_back_in_the_message_of_the_failing_tests(tmp_path):
    (tmp_path / "pkg" / "tools").mkdir(parents=True)
    (tmp_path / "pkg" / "tools" / "git.py").write_text("X = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path)
    agent.backend.chat.return_value = ""
    inside = "def commit():\n    PRIVATE_PATHS = ('a', 'b')\n    return PRIVATE_PATHS\n"
    _run_session(agent, _TASK_RUN, [
        _call("read_file", path="pkg/tools/git.py"),
        _call("write_file", path="pkg/tools/git.py", content=inside),
        _call("write_file", path="test_it.py", content=_RED_TEST),
        "Done.",
    ])
    both = [u for u in _users(agent) if "[tests]" in u and "[requirements]" in u]
    assert both, _users(agent)
    assert "`PRIVATE_PATHS` is not defined at the top level of pkg/tools/git.py" in both[0]


# ---- (3) a refused edit names the missing opener ---------------------------

_BODY = "def g():\n    x = 1\n    y = 2\n    return x\n"


def test_an_orphan_finally_names_the_missing_try_and_the_one_call_rule(tmp_path):
    (tmp_path / "g.py").write_text(_BODY, encoding="utf-8")
    result = tool_edit_file(tmp_path, "g.py", "    y = 2\n",
                            "    y = 2\n    finally:\n        pass\n")
    assert not result.ok
    assert "`finally` closes a block that is not open here" in result.output
    assert "no `try` line before it" in result.output
    assert "ONE edit_files call" in result.output and "ONE patch_file call" in result.output


def test_an_orphan_refusal_carries_a_concrete_edit_files_call(tmp_path):
    (tmp_path / "g.py").write_text("def f():\n    y = 2\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "g.py", "    y = 2\n", "    y = 2\n    finally:\n        pass\n")
    assert not result.ok
    assert '{"name": "edit_files", "args": {"edits": [{"path": "app.py", "old": ' in result.output


def test_the_same_refused_edit_repeated_stops_the_run_by_its_fifth_failure(tmp_path):
    (tmp_path / "g.py").write_text("def f():\n    y = 2\n", encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=40)
    bad = _tc("edit_file", path="g.py", old="    y = 2\n", new="    y = 2\n    finally:\n        pass\n")
    result = _run(agent, TASK, [bad] * 9)
    assert "circuit breaker" in result
    refusals = [u for u in _users(agent) if "<tool_result" in u and "Edit NOT applied" in u]
    assert 4 <= len(refusals) <= 5, len(refusals)


def test_an_orphan_finally_at_the_wrong_indentation_names_the_try_above():
    text = "def f():\n    while 1:\n        try:\n            x = 1\n  finally:\n        pass\n"
    advice = _refusal_advice("Python syntax error: invalid syntax (x.py, line 5)", text, "edit")
    assert "the nearest one above is `try:` on line 3" in advice


@pytest.mark.parametrize("clause", ["except ValueError:", "else:", "elif x:"])
def test_every_orphan_clause_is_named(clause):
    text = f"def f():\n    x = 1\n    {clause}\n        pass\n"
    advice = _refusal_advice("Python syntax error: invalid syntax (x.py, line 3)", text, "edits")
    assert clause.split()[0].rstrip(":") in advice and "ONE edit_files call" in advice


def test_a_try_without_its_clause_names_the_try():
    text = "def f():\n    try:\n        x = 1\n    y = 2\n"
    advice = _refusal_advice(
        "Python syntax error: expected 'except' or 'finally' block (x.py, line 4)", text, "patch")
    assert "The `try:` on line 2" in advice and "ONE patch_file call" in advice


def test_an_unmatched_closing_bracket_names_its_opener():
    advice = _refusal_advice("Python syntax error: unmatched ')' (x.py, line 2)",
                             "def f():\n    x = 1)\n", "edit")
    assert "closing `)` has no opening `(`" in advice and "ONE edit_files call" in advice


def test_other_syntax_errors_keep_their_advice():
    advice = _refusal_advice("Python syntax error: invalid syntax (x.py, line 2)",
                             "a = 1\nb = = 2\n", "edit")
    assert "ONE edit_files call" not in advice and "Correct that error" in advice


# ---- (4) a new method gets a fair try ---------------------------------------

JSON = (tf.TOOL_FORMAT_JSON, "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P")
TASK = "make f return 2"
_SRC = "def f():\n    return 1\n"
_BAD_DIFF = "--- a/t.py\n+++ b/t.py\n@@ -1,1 +1,1 @@\n-nothing like it\n+x\n"


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _setup(tmp_path):
    (tmp_path / "t.py").write_text(_SRC, encoding="utf-8")
    (tmp_path / "notes.txt").write_text("\n".join(f"a{i}" for i in range(60)), encoding="utf-8")
    return _agent(tmp_path, *JSON, max_turns=80)


def _ok(i: int) -> str:
    return _tc("edit_file", path="notes.txt", old=f"a{i}", new=f"b{i}")


def _same_method_failures(count: int, start: int = 0) -> list[str]:
    replies = []
    for i in range(start, start + count):
        replies += [_tc("edit_file", path="t.py", old=f"def nothing{i}():", new="x"), _ok(i)]
    return replies


def _new_method_failures(tools: list[str], start: int) -> list[str]:
    replies = []
    for i, tool in enumerate(tools, start):
        if tool == "patch_file":
            replies.append(_tc("patch_file", path="t.py", diff=_BAD_DIFF))
        else:
            replies.append(_tc("write_file", path="t.py", content="x = (1\n"))
        replies.append(_ok(i))
    return replies


def test_a_different_tool_after_the_nudge_gets_more_than_one_try(tmp_path):
    agent = _setup(tmp_path)
    replies = (_same_method_failures(6)
               + _new_method_failures(["patch_file"] * 3, 10)
               + [_tc("write_file", path="t.py", content="def f():\n    return 2\n"), "Done."])
    result = _run(agent, TASK, replies)
    assert [u for u in _users(agent) if "write calls on t.py" in u and "[loop]" in u]
    assert "circuit breaker" not in result
    assert (tmp_path / "t.py").read_text() == "def f():\n    return 2\n"


def test_the_same_method_after_the_nudge_stops_the_run(tmp_path):
    agent = _setup(tmp_path)
    result = _run(agent, TASK, _same_method_failures(8))
    assert "circuit breaker: " in result and "write calls on t.py" in result


def test_a_new_method_that_keeps_failing_is_stopped_at_its_own_limit(tmp_path):
    agent = _setup(tmp_path)
    replies = _same_method_failures(6) + _new_method_failures(["patch_file"] * 6, 10)
    result = _run(agent, TASK, replies)
    assert "circuit breaker: " in result and "write calls on t.py" in result
    patch_failures = [u for u in _users(agent) if "<tool_result" in u and "nothing like it" in u]
    assert len(patch_failures) == 4


def test_the_hard_limit_stops_a_run_that_changes_method_every_time(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import execution
    monkeypatch.setattr(execution, "_WRITE_LOOP_HARD", 9)
    agent = _setup(tmp_path)
    replies = (_same_method_failures(6)
               + _new_method_failures(["patch_file", "write_file", "patch_file", "write_file"], 10))
    result = _run(agent, TASK, replies)
    assert "circuit breaker: " in result and "write calls on t.py" in result


# ---- (5) an edit that drops tests ------------------------------------------

def test_dropping_tests_from_a_test_file_gets_a_test_count(tmp_path):
    body = "".join(f"def test_{i}():\n    assert True\n\n\n" for i in range(4)) + "def helper():\n    return 1\n"
    (tmp_path / "test_x.py").write_text(body, encoding="utf-8")
    result = tool_write_file(tmp_path, "test_x.py", "def helper():\n    return 1\n")
    assert "[test count]" in result.output


# ---- (6) read_file's wrapper tags are not written --------------------------

def test_a_write_ending_in_the_wrapper_tag_is_refused_with_a_plain_note(tmp_path):
    result = tool_write_file(tmp_path, "w.txt", "line one\nline two\n</content")
    assert not result.ok
    assert "stray read_file wrapper tag `</content`" in result.output
    assert "Send only the file's own lines" in result.output
    assert not (tmp_path / "w.txt").exists()


def test_an_edit_that_adds_the_wrapper_tag_is_refused(tmp_path):
    (tmp_path / "w.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "w.py", "b = 2\n", "b = 2\n</content>\n")
    assert not result.ok and "wrapper tag" in result.output
    assert (tmp_path / "w.py").read_text() == "a = 1\nb = 2\n"


def test_a_write_that_copies_the_read_header_is_refused(tmp_path):
    result = tool_write_file(
        tmp_path, "w.py", "<path>w.py</path>\n<lines>2</lines>\n<content>\na = 1\n")
    assert not result.ok and "wrapper tag" in result.output


def test_an_atom_feed_with_a_content_element_is_not_refused(tmp_path):
    feed = ('<feed>\n<entry>\n<content type="html">\n&lt;p&gt;hi&lt;/p&gt;\n</content>\n</entry>\n</feed>\n')
    assert tool_write_file(tmp_path, "feed.xml", feed).ok
    (tmp_path / "e.xml").write_text("<feed>\n</feed>\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "e.xml", "<feed>\n",
                            '<feed>\n<content type="html">\nx\n</content>\n')
    assert result.ok, result.output
    assert _wrapper_tag_leak("", feed) is None
    assert _wrapper_tag_leak("", '<content src="a">\nx\n</content>\n') is None


def test_a_file_that_legitimately_holds_content_tags_is_not_refused(tmp_path):
    xml = "<doc>\n<content>\nx\n</content>\n</doc>\n"
    assert tool_write_file(tmp_path, "d.xml", xml).ok
    assert _wrapper_tag_leak(xml, xml.replace("x", "y")) is None
    assert os.path.exists(tmp_path / "d.xml")
