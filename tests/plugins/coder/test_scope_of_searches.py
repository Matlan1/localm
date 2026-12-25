# SPDX-License-Identifier: AGPL-3.0-or-later
"""A session with a scope: the tools that gather files themselves, and the tools
that are called without the path they could be given."""

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder.agent import TOOL_REGISTRY, Agent
from localm.plugins.coder.agent.constants import (
    _SCOPE_FILTERING_TOOLS, _SCOPE_PATH_ARGS, _SCOPED_TOOLS,
)
from localm.plugins.coder.parser import ToolCall

FILES = {"src/a.py": "old = 1\n", "src/deep/d.py": "old = 3\n",
         "private/hidden_b.py": "old = 'SECRET'\n", "hidden_c.txt": "old SECRET\n"}
OUTSIDE = ("SECRET", "hidden_b", "hidden_c")


@pytest.fixture
def project(tmp_path):
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    return tmp_path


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
    ("grep", {"pattern": "old"}, 2), ("grep", {"pattern": "SECRET", "glob": "private/*"}, 1), ("search_files", {"pattern": "*.py"}, 1),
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


@pytest.mark.parametrize("scope,folders,files", [
    ("src/**", ["", ".", "src", "src/deep"], ["src/a.py"]), ("src/deep/*.py", ["", "src", "src/deep"], ["src/deep/d.py"]),
    ("**/*.py", ["", "src", "private"], ["src/a.py"]), ("src/a.py", ["", "src"], ["src/a.py"])])
def test_which_folders_lead_to_the_scope(project, scope, folders, files):
    agent = _agent(project, scope=scope)
    assert all(agent._scope_allows(name, folder=True) for name in folders + files)
    assert not any(agent._scope_allows(name) for name in folders)
    assert agent._scope_allows("private", folder=True) == (scope == "**/*.py")


@pytest.mark.parametrize("args", [{}, {"glob": "**/*"}, {"glob": "**/*.*"}])
def test_search_and_replace_changes_and_counts_only_files_of_the_scope(project, args):
    agent = _agent(project)
    result = _run(agent, "search_replace", pattern="old", replacement="new", **args)
    assert _texts(project) == {**FILES, "src/a.py": "new = 1\n", "src/deep/d.py": "new = 3\n"}
    assert "Replaced 2 match(es) in 2 file(s)" in result.output and len(result.changes) == 2
    assert agent.undo() and _texts(project) == FILES


def test_search_and_replace_outside_of_the_scope_only_changes_nothing(project):
    result = _run(_agent(project), "search_replace", pattern="old", replacement="new", glob="private/*")
    assert _texts(project) == FILES and "No matches" in result.output and "[1 outside" in result.output


def test_patch_mode_and_the_approval_show_only_files_of_the_scope(project):
    from localm.plugins.coder.sessions import CoderSession
    agent = _agent(project, patch_mode=True)
    _run(agent, "search_replace", pattern="old", replacement="new")
    call = _call("search_replace", pattern="old", replacement="new")
    shown = CoderSession._diff_preview(SimpleNamespace(agent=_agent(project), cwd=project), call)
    for diff in (agent._patch_overlay.diff(), shown):
        assert "+new = 1" in diff and "+new = 3" in diff and not [word for word in OUTSIDE if word in diff]


def test_a_env_file_outside_of_the_scope_is_named_and_not_read(project, monkeypatch):
    (project / ".env").write_text("COLOR=blue\n", encoding="utf-8")
    monkeypatch.setenv("SHAPE_OF_TEST", "round")
    text = _run(_agent(project), "read_env").output
    assert "COLOR" not in text and "outside this session's scope" in text and "SHAPE_OF_TEST=round" in text
    assert "COLOR=blue" in _run(_agent(project, scope="**"), "read_env").output
    assert "COLOR=blue" in _run(_agent(project, scope=None), "read_env").output


@pytest.mark.parametrize("tool", sorted(_SCOPED_TOOLS))
def test_a_tool_called_without_its_path_takes_the_scope_or_is_refused(project, tool):
    """Every tool of the scope whose path may be left out filters by the scope's
    check, or the path it takes then is checked like a given one."""
    params = TOOL_REGISTRY[tool].params
    takes = inspect.signature(TOOL_REGISTRY[tool].fn).parameters
    optional = [name for name in _SCOPE_PATH_ARGS.get(tool, ("path",)) if name in params and not params[name].get("required")]
    if tool in _SCOPE_FILTERING_TOOLS or tool == "read_env":
        assert "_allowed" in takes
    elif any(takes[name].default is not None for name in optional):
        assert _agent(project)._scope_violation(_call(tool)) is not None
        assert _agent(project, scope="**")._scope_violation(_call(tool)) is None
