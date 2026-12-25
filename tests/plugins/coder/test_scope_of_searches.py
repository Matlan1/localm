# SPDX-License-Identifier: AGPL-3.0-or-later
"""A session with a scope: the tools that gather files themselves, and the tools
that are called without the path they could be given."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder.agent import TOOL_REGISTRY, Agent
from localm.plugins.coder.agent.constants import (
    _MCP_SCOPE_PATH_ARGS, _SCOPE_FILTERING_TOOLS, _SCOPE_PATH_ARGS, _SCOPED_TOOLS,
)
from localm.plugins.coder.parser import ToolCall

FILES = {"src/a.py": "old = 1\n", "src/deep/d.py": "old = 3\n",
         "private/hidden_b.py": "old = 'SECRET'\n", "hidden_c.txt": "old SECRET\n"}
OUTSIDE = ("SECRET", "hidden_b", "hidden_c")


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "work"
    for name, text in FILES.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    return root


def _agent(cwd, scope="src/**", **more):
    backend = MagicMock()
    backend.model_id = "test-model"
    with patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        return Agent(backend=backend, cwd=cwd, scope=scope, auto_approve=True, self_verify=False, **more)


def _call(name, **args):
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


def _run(agent, name, **args):
    return agent._execute_tool(_call(name, **args), interactive=False)


def _texts(root):
    return {name: (root / name).read_text(encoding="utf-8") for name in FILES}


SEARCHES = [
    ("grep", {"pattern": "old"}), ("grep", {"pattern": "old", "path": "."}), ("grep", {"pattern": "old", "glob": "**/*"}),
    ("grep", {"pattern": "old", "path": "src"}), ("search_files", {"pattern": "*.*"}), ("search_files", {"pattern": "**/*", "path": "."}),
    ("tree", {}), ("tree", {"path": "src"}), ("list_dir", {"path": "src"}), ("find_references", {"symbol": "old"}),
]


@pytest.mark.parametrize("tool,args", SEARCHES)
def test_a_search_shows_what_the_scope_holds_and_nothing_else(project, tool, args):
    result = _run(_agent(project), tool, **args)
    assert result.ok and "a.py" in result.output
    assert not [word for word in OUTSIDE if word in result.output]
    everything = _run(_agent(project, scope=None), tool, **{**args, "path": "."} if "path" in args else args).output
    assert [word for word in OUTSIDE if word in everything], "the same search without a scope shows the rest"


@pytest.mark.parametrize("tool,args,left", [
    ("grep", {"pattern": "old"}, 2), ("grep", {"pattern": "old", "glob": "**/*.py"}, 1), ("search_files", {"pattern": "*.py"}, 1),
    ("search_files", {"pattern": "**/*"}, 3),
    ("tree", {}, 2), ("list_dir", {}, 2), ("search_replace", {"pattern": "old", "replacement": "new"}, 2)])
def test_what_the_scope_leaves_out_is_said_by_number(project, tool, args, left):
    assert f"[{left} outside this session's scope, left out]" in _run(_agent(project), tool, **args).output
    assert "scope" not in _run(_agent(project, scope=None), tool, **args).output


@pytest.mark.parametrize("tool", ["grep", "search_files", "tree", "list_dir", "find_references"])
@pytest.mark.parametrize("path", ["private", "hidden_c.txt", "..", "src/../private"])
def test_a_path_that_holds_nothing_of_the_scope_is_refused(project, tool, path):
    needed = {"grep": {"pattern": "old"}, "search_files": {"pattern": "*"}, "find_references": {"symbol": "old"}}
    result = _run(_agent(project), tool, path=path, **needed.get(tool, {}))
    assert not result.ok and "outside the active scope" in result.output


@pytest.mark.parametrize("tool,name", [("grep", "glob"), ("search_files", "pattern"), ("search_replace", "glob")])
@pytest.mark.parametrize("glob", ["../*", "../hidden*", "private/*", "src/../private/*", "//host/share/*", "ABSOLUTE"])
def test_a_glob_that_leaves_the_scope_is_refused_before_a_look(project, tool, name, glob):
    glob = str(project.parent / "*") if glob == "ABSOLUTE" else glob
    args = {"pattern": "old", "replacement": "new"} if tool == "search_replace" else {"pattern": "old"}
    agent = _agent(project)
    with patch("glob.glob", side_effect=OSError("looked")) as looked, patch("pathlib.Path.glob", side_effect=OSError("looked")) as walked:
        result = _run(agent, tool, **{**args, name: glob})
    assert not looked.called and not walked.called
    assert not result.ok and "outside the active scope" in result.output and _texts(project) == FILES


def test_a_glob_counts_from_the_path_it_is_given_with(project):
    assert "d.py" in _run(_agent(project), "grep", pattern="old", path="src", glob="deep/*.py").output
    assert "d.py" in _run(_agent(project), "search_files", pattern="deep/*", path=str(project / "src")).output


@pytest.mark.parametrize("scope,folders,files,not_these", [
    ("src/**", ["", ".", "src", "src/deep"], ["src/a.py"], ["private", "srcs"]),
    ("src/deep/*.py", ["", "src", "src/deep"], ["src/deep/d.py"], ["private", "src/deeper", "src/deep/more"]),
    ("**/*.py", ["", "src", "private"], ["src/a.py"], ["../x"]), ("src/a.py", ["", "src"], ["src/a.py"], ["private", "src/b.py"]),
    ("*.py", ["", "."], ["a.py"], ["private", "src"]), ("a/b/a", ["a", "a/b"], ["a/b/a"], ["a/a", "b", "a/b/a/c"]),
    ("src/*", ["src"], ["src/a.py"], ["src/deep/more"]), ("*/deep/*.py", ["src", "private", "src/deep"], ["src/deep/d.py"], ["src/other"])])
def test_which_folders_lead_to_the_scope(project, scope, folders, files, not_these):
    agent = _agent(project, scope=scope)
    assert all(agent._scope_allows(name, folder=True) for name in folders + files)
    assert not agent._scope_allows(folders[0])
    assert not any(agent._scope_allows(name, folder=True) for name in not_these)


@pytest.mark.parametrize("args", [{}, {"glob": "**/*"}, {"glob": "**/*.*"}])
def test_search_and_replace_changes_and_counts_only_files_of_the_scope(project, args):
    agent = _agent(project)
    result = _run(agent, "search_replace", pattern="old", replacement="new", **args)
    assert _texts(project) == {**FILES, "src/a.py": "new = 1\n", "src/deep/d.py": "new = 3\n"}
    assert "Replaced 2 match(es) in 2 file(s)" in result.output and len(result.changes) == 2
    assert agent.undo() and _texts(project) == FILES


@pytest.mark.parametrize("where", ["patch mode", "approval"])
def test_patch_mode_and_the_approval_show_only_files_of_the_scope(project, where):
    from localm.plugins.coder.sessions import CoderSession
    agent = _agent(project, patch_mode=where == "patch mode")
    call = _call("search_replace", pattern="old", replacement="new")
    if where == "approval":
        diff = CoderSession._diff_preview(SimpleNamespace(agent=agent, cwd=project), call)
    else:
        agent._execute_tool(call, interactive=False)
        diff = agent._patch_overlay.diff()
    assert "+new = 1" in diff and "+new = 3" in diff and not [word for word in OUTSIDE if word in diff]


def test_a_captured_file_outside_of_a_later_scope_is_not_searched(project):
    agent = _agent(project, scope=None, patch_mode=True)
    for name in ("private/hidden_new.py", "src/new.py"):
        _run(agent, "write_file", path=name, content="old = 9\n")
    assert "hidden_new" in _run(agent, "grep", pattern="old").output
    agent.scope = "src/**"
    text = _run(agent, "grep", pattern="old").output
    assert "new.py" in text and "hidden_new" not in text


def test_an_env_file_outside_of_the_scope_is_named_and_not_read(project, monkeypatch):
    (project / ".env").write_text("COLOR=blue\n", encoding="utf-8")
    (project / "src/x.env").write_text("SIZE=9\n", encoding="utf-8")
    monkeypatch.setenv("SHAPE_OF_TEST", "round")
    text = _run(_agent(project), "read_env").output
    assert "COLOR=blue" not in text and "outside this session's scope" in text and "SHAPE_OF_TEST=round" in text
    assert "SIZE=9" in _run(_agent(project), "read_env", path="src/x.env").output
    assert "COLOR=blue" in _run(_agent(project, scope="**"), "read_env").output
    assert "COLOR=blue" in _run(_agent(project, scope=None), "read_env").output


# Without this argument the tool reads and writes no file for it.
NO_FILE_WITHOUT = {("generate_image", "input_image")}


@pytest.mark.parametrize("tool", sorted(_SCOPED_TOOLS - _SCOPE_FILTERING_TOOLS - {"read_env"}))
def test_a_tool_called_without_its_path_has_the_path_it_takes_checked(project, tool):
    """A new tool of the scope whose path may be left out fails here unless the
    path it takes then is checked, or it is one that filters by the scope."""
    params = TOOL_REGISTRY[tool].params
    named = {*_MCP_SCOPE_PATH_ARGS, *_SCOPE_PATH_ARGS.get(tool, ())}
    for name in params:
        if name in named and not params[name].get("required") and (tool, name) not in NO_FILE_WITHOUT:
            assert _agent(project)._scope_violation(_call(tool)) is not None, name
            assert _agent(project, scope="**")._scope_violation(_call(tool)) is None, name


def test_every_tool_that_filters_by_the_scope_is_tried_here():
    assert {tool for tool, _args in SEARCHES} | {"search_replace"} == _SCOPE_FILTERING_TOOLS
