# SPDX-License-Identifier: AGPL-3.0-or-later
"""A path that the model writes in other capitals than the disk is the same file where the disk
says so, and has one name in every check and record of the coder. Links and short names stay
refused."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from localm.pathsafe import with_disk_names
from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_loose_call_format import _agent, _Backend


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A project on a disk that takes names without their capitals: Windows and macOS as they
    are, elsewhere the three questions the function asks answer that way."""
    base = tmp_path / "Project"
    for name, text in {"src/a.py": "x = 1\n", ".git/config": "[core]\n", ".localcoder/config.toml": "", "Stra\u00dfe.txt": "s"}.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_text(text, encoding="utf-8")
    if not (base / "SRC").exists():
        lstat, listdir = os.lstat, os.listdir

        def real(path) -> Path:
            found = Path(path)
            for name in listdir(found.parent) if found.parent.is_dir() else ():
                if name.lower() == found.name.lower():
                    return found.parent / name
            return found
        monkeypatch.setattr(os, "lstat", lambda path, **k: lstat(real(path), **k))
        monkeypatch.setattr(os.path, "lexists", lambda path: os.access(real(path), os.F_OK, follow_symlinks=False))
    return base


@pytest.mark.parametrize("written,name", [
    ("SRC/A.PY", "src/a.py"), ("src/a.py", "src/a.py"), ("SRC/New.py", "src/New.py"), (" SRC/A.PY ", "src/a.py"), (".GIT/Config", ".git/config"),
    ("SRC", "src"), ("SRC/*.PY", "src/*.PY"), ("STRASSE.TXT", "STRASSE.TXT"), ("SRC/../SRC/A.PY", "src/../SRC/A.PY"), ("src/A.PY:x", "src/A.PY:x"),
    ("Nothing/A.PY", "Nothing/A.PY"), ("", ""), (".", "."), ("//server/SRC/A.PY", "//server/SRC/A.PY"),
])
def test_the_name_on_the_disk(folder, written, name):
    assert with_disk_names(folder, written) == name


def test_an_absolute_path_below_the_folder(folder):
    assert with_disk_names(folder, str(folder / "SRC" / "A.PY")) == str(folder / "src" / "a.py")
    outside = str(folder.parent / "OTHER" / "A.PY")
    assert with_disk_names(folder, outside) == outside


def test_two_files_that_differ_only_in_capitals_stay_two(tmp_path):
    (tmp_path / "a.py").write_text("1", encoding="utf-8")
    (tmp_path / "A.PY").write_text("2", encoding="utf-8")
    if len(os.listdir(tmp_path)) == 1:
        pytest.skip("this disk takes both for one file")
    assert (with_disk_names(tmp_path, "A.PY"), with_disk_names(tmp_path, "a.py")) == ("A.PY", "a.py")
    assert with_disk_names(tmp_path, "A.py") == "A.py"


def _link(at: Path, to: Path) -> None:
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(to)], capture_output=True, check=True, creationflags=0x08000000)
    else:
        at.symlink_to(to, target_is_directory=True)


def test_nothing_behind_a_link_is_looked_at(folder, monkeypatch):
    away = folder.parent / "away"
    away.mkdir()
    (away / "secret.txt").write_text("s", encoding="utf-8")
    _link(folder / "link", away)
    looked, listdir = [], os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: (looked.append(Path(path).name), listdir(path))[1])
    assert with_disk_names(folder, "LINK/SECRET.TXT") == "link/SECRET.TXT"
    assert "link" not in looked and "away" not in looked


def _run(folder, name, args, **kwargs):
    agent = _agent(folder, _Backend(["ok"]), **kwargs)
    return agent, agent._execute_tool(ToolCall(name=name, args=args, raw="", start=0, end=0), False)


def test_a_file_in_other_capitals_is_read_and_edited_under_its_own_name(folder):
    assert "x = 1" in _run(folder, "read_file", {"file_path": "SRC/A.PY"})[1].output
    agent, result = _run(folder, "edit_files", {"edits": [
        {"path": "SRC/A.PY", "old": "x = 1", "new": "x = 2"}, {"path": "src/a.py", "old": "x = 2", "new": "x = 3"}]})
    assert result.ok and (folder / "src/a.py").read_text(encoding="utf-8") == "x = 3\n"
    assert [f["path"] for f in agent.changed_files()] == ["src/a.py"] and len(agent._undo_stack) == 1


@pytest.mark.parametrize("path", [".GIT/config", ".LocalCoder/CONFIG.toml", "LocalCoder.MD"])
def test_a_restricted_session_reaches_nothing_new(folder, path):
    result = _run(folder, "write_file", {"path": path, "content": "x"}, restricted=True)[1]
    assert not result.ok and "restricted session" in result.output


@pytest.mark.parametrize("path", ["LIB/README.MD", "LIB/NOTHING.MD"])
def test_a_refusal_of_a_limited_session_names_only_what_was_written(folder, path):
    (folder / "lib").mkdir()
    (folder / "lib/readme.md").write_text("x", encoding="utf-8")
    shown = []
    agent = _agent(folder, _Backend(["ok"]), scope="src/**", restricted=True, on_event=shown.append)
    result = agent._execute_tool(ToolCall(name="read_file", args={"path": path}, raw="", start=0, end=0), False)
    assert f"'{path}' is outside the active scope" in result.output
    assert [e["args"]["path"] for e in shown if e["type"] == "tool_call"] == [path]


def test_a_pattern_stays_as_it_is_written(folder):
    (folder / "lib").mkdir()
    (folder / "lib/A.md").write_text("needle", encoding="utf-8")
    (folder / "a.MD").write_text("other", encoding="utf-8")
    for tool, args in ("grep", {"pattern": "needle", "path": "lib", "glob": "A.md"}), ("search_files", {"path": "lib", "pattern": "A.md"}):
        result = _run(folder, tool, args, scope="lib/*.md")[1]
        assert result.ok and "A.md" in result.output


@pytest.mark.parametrize("kept,goes_on", [("SRC/A.PY", "src/a.py"), ("src/a.py", "SRC/A.PY"), ("SRC/A.PY", "SRC/A.PY")])
@pytest.mark.parametrize("changed", [False, True])
def test_a_cut_write_is_one_file_in_every_spelling(folder, kept, goes_on, changed):
    agent = _agent(folder, _Backend(["ok"]))
    cut = '<tool_call>\n{"name": "write_file", "args": {"path": "%s", "content": "x = 1\\ny = 2\\nhal' % kept
    agent._messages.append({"role": "assistant", "content": cut})
    assert "2 line(s) are kept" in agent._keep_cut_write(cut)
    if changed:
        (folder / "src/a.py").write_text("somebody else's work\n", encoding="utf-8")
    call = agent._join_kept_write(ToolCall(name="write_file", args={"path": goes_on, "start_line": 3, "content": "half = 3\n"}, raw="", start=0, end=0))
    if changed:
        assert call.args["content"] == "half = 3\n" and not agent.__dict__["_kept_writes"]
    else:
        assert call.args == {"path": "src/a.py", "content": "x = 1\ny = 2\nhalf = 3\n"}


@pytest.mark.parametrize("src", ["src", "SRC"])
@pytest.mark.parametrize("tool,args", [("read_file", {}), ("edit_file", {"old": "x", "new": "y"}), ("read_env", {}), ("write_file", {"content": "y"})])
def test_dots_in_an_absolute_path_do_not_leave_the_scope(folder, tool, args, src):
    (folder / "lib").mkdir()
    (folder / "lib/b.py").write_text("x", encoding="utf-8")
    path = os.path.join(str(folder), src, "..", "lib", "b.py")
    agent, result = _run(folder, tool, {"path": path, **args}, scope="src/**")
    assert not result.ok and "outside the active scope" in result.output
    assert (folder / "lib/b.py").read_text(encoding="utf-8") == "x"
    assert agent._scope_rel_lexical(path) is None and agent._scope_rel_lexical(str(folder / "src" / "a.py")) == "src/a.py"


def test_files_to_commit_get_their_own_names(folder):
    call = ToolCall(name="git_commit", args={"message": "m", "files": ["SRC/A.PY", 3]}, raw="", start=0, end=0)
    assert _agent(folder, _Backend(["ok"]))._with_disk_names(call)["files"] == ["src/a.py", 3]


def test_a_folder_is_listed_once_for_a_call(folder, monkeypatch):
    looked, listdir = [], os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: (looked.append(Path(path).name), listdir(path))[1])
    seen: dict = {}
    assert [with_disk_names(folder, f"SRC/{name}", seen) for name in ("A.PY", "a.py")] == ["src/a.py", "src/a.py"]
    assert looked.count("src") == 1


def test_the_scope_judges_the_real_name(folder):
    assert _run(folder, "read_file", {"path": "SRC/A.PY"}, scope="src/**")[1].ok
    refused = _run(folder, "read_file", {"path": "src/A.PY"}, scope="src/*.PY")[1]
    assert not refused.ok and "outside the active scope" in refused.output


def test_a_link_stays_refused_and_is_not_called_outside(folder):
    _link(folder / "inner", folder / "src")
    result = _run(folder, "read_file", {"path": "INNER/A.PY"})[1]
    assert not result.ok and "under another name than its own" in result.output
