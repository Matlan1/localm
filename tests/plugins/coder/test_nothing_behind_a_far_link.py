"""A project whose files and folders are links to another computer, after a no: what LocaLM reads by itself
(a session, a task's checks and tests, "run the tests now", /cd, /verify, /goal, /hooks, a scheduled job)
opens, lists, stats and starts nothing behind a link. ``elsewhere`` stands for the other computer."""
import builtins
import genericpath
import io
import os
from pathlib import Path
import subprocess
import threading
import traceback
from unittest.mock import MagicMock, patch

import pytest
from localm import pathsafe
from localm.audit import SessionMode
from localm.plugins.coder import data_guard, display, hook_trust, shell_guard
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.cli import hooks_cli, repl
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.toolchains import session_context
from localm.plugins.coder import run_baseline as _run_baseline
from localm.plugins.coder.schedules import Schedules
from localm.plugins.coder.tools import files as tool_files
from localm.plugins.coder.verify import detect_verify_command

from tests.plugins.coder.test_links_to_another_computer import _Quiet, _link, far  # noqa: F401
from tests.plugins.coder.test_session_test_gate import _call, _run

_PROJECT = '[project]\nname = "x"\n[tool.ruff]\nline-length = 100\n[tool.pytest.ini_options]\n'
_PACKAGE = '{"scripts": {"test": "jest", "lint": "eslint ."}, "devDependencies": {"eslint": "9"}}'
#: The files of the project that are links, each with its text.
_FILES = {
    "package.json": _PACKAGE, "pyproject.toml": _PROJECT, "Cargo.toml": "[package]\nname = 'x'\n", "go.mod": "module x\n",
    "Makefile": "test:\n\techo\n", "CMakeLists.txt": "project(x)\n", "tsconfig.json": "{}", "deno.json": "{}",
    "composer.json": "{}", "Gemfile": "x\n", "pom.xml": "<project/>", "build.gradle": "x\n", "settings.gradle": "x\n",
    "global.json": "{}", "nuget.config": "<configuration/>", "x.sln": "x\n", "x.csproj": "<Project/>",
    "compile_commands.json": "[]", "requirements.txt": "pytest\n", "setup.py": "x = 1\n", "setup.cfg": "[flake8]\n",
    "tox.ini": "[pytest]\n", "pytest.ini": "[pytest]\n", "conftest.py": "x = 1\n", "ruff.toml": "x = 1\n",
    "mypy.ini": "[mypy]\n", ".flake8": "[flake8]\n", "uv.lock": "x\n", "package-lock.json": "{}", "yarn.lock": "x\n",
    ".nvmrc": "20\n", ".python-version": "3.11\n", ".gitignore": "x\n", ".gitattributes": "x\n", ".gitmodules": "",
    ".editorconfig": "x\n", ".env": "A=1\n", ".eslintrc.json": "{}", "eslint.config.js": "x\n", "biome.json": "{}",
    ".prettierrc": "{}", "phpunit.xml": "<a/>", "rust-toolchain.toml": "x\n", "clippy.toml": "x\n",
    ".golangci.yml": "x\n", "LOCALCODER.md": "a fact\n", "AGENTS.md": "a\n", "CLAUDE.md": "a\n", "README.md": "a\n",
    "main.py": "def f():\n    pass\n", ".localcoder/config.toml": 'verify = "echo from-the-link"\nmode = "privacy"\n',
    ".localcoder/memory.md": "a fact\n", ".localcoder/system.md": "be brief\n", "pkg/package.json": "{}",
    "pkg/pyproject.toml": "[project]\nname = 'y'\n", "deep/er/package.json": "{}", "deep/er/go.mod": "module y\n",
    "deep/er/pytest.ini": "[pytest]\n", "deep/er/CMakeLists.txt": "x\n",
}
#: The folders of the project that are links, each with its files.
_FOLDERS = {
    "src": {"main.rs": "x\n", "a.py": "x = 1\n"}, "tests": {"test_far.py": "def test_far():\n    pass\n"},
    "node_modules": {"a/package.json": "{}"}, ".git": {"HEAD": "ref: refs/heads/master\n", "config": "[core]\n"},
    ".venv": {"pyvenv.cfg": "home = x\nversion = 3.12.1\n", "Scripts/python.exe": "x", "bin/python": "x",
              "Lib/site-packages/pytest/__init__.py": "", "lib/python3.12/site-packages/pytest/__init__.py": ""},
    ".mvn": {"wrapper/maven-wrapper.properties": "x\n"}, ".localcoder/skills": {"s/SKILL.md": "---\nname: s\n---\n"},
    "deep/er/tests": {"test_b.py": "x = 1\n"}, "lib/inner/more": {"a.py": "x = 1\n"},
}


def _project(tmp_path):
    proj, away = tmp_path / "proj", tmp_path / "elsewhere"
    away.mkdir()
    for number, (name, text) in enumerate(_FILES.items()):
        target = away / f"{number}_{os.path.basename(name)}"
        target.write_text(text, encoding="utf-8")
        (proj / name).parent.mkdir(parents=True, exist_ok=True)
        _link(proj / name, target)
    for name, files in _FOLDERS.items():
        folder = away / name.replace("/", "_")
        for inner, text in files.items():
            (folder / inner).parent.mkdir(parents=True, exist_ok=True)
            (folder / inner).write_text(text, encoding="utf-8")
        (proj / name).parent.mkdir(parents=True, exist_ok=True)
        _link(proj / name, folder, is_dir=True)
    (proj / "sub").mkdir()
    (proj / "sub" / "plain.py").write_text("x = 1\n", encoding="utf-8")
    (proj / "checks").mkdir()
    (proj / "checks" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    return proj


class _Trace:
    """Notes every call of this process that reaches behind a link from *proj* into *away*."""

    def __init__(self, proj, away):
        self.proj, self.away = os.path.normcase(str(proj)), os.path.normcase(str(away))
        self.hits: dict[tuple, str] = {}
        self.busy = threading.local()
        self.lstat, self.readlink = os.lstat, os.readlink

    def behind(self, path, follows) -> bool:
        try:
            full = os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(path))))
        except (TypeError, ValueError):
            return False
        if full.startswith(self.away):
            return True
        if not full.startswith(self.proj + os.sep):
            return False
        current, parts = self.proj, full[len(self.proj) + 1:].split(os.sep)
        for index, part in enumerate(parts):
            current = os.path.join(current, part)
            try:
                target = self.readlink(current)
            except (OSError, ValueError):
                continue
            target = target[4:] if target.startswith("\\\\?\\") else target
            if os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(current), target))).startswith(self.away):
                return follows or index < len(parts) - 1
        return False

    def note(self, kind, path, follows=True):
        if getattr(self.busy, "on", False):
            return
        self.busy.on = True
        try:
            if self.behind(path, follows):
                frames = [f for f in traceback.extract_stack()[:-2] if f"{os.sep}localm{os.sep}" in f.filename
                          and f"{os.sep}tests{os.sep}" not in f.filename and "site-packages" not in f.filename]
                site = "<".join(f"{os.path.basename(f.filename)[:-3]}:{f.lineno}" for f in reversed(frames[-7:]))
                self.hits.setdefault((kind, site), os.fsdecode(os.fspath(path)))
        finally:
            self.busy.on = False

    def wrap(self, monkeypatch, module, name, follows=True):
        real = getattr(module, name, None)
        if real is None:
            return

        def traced(path=".", *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                self.note(name, path, follows and kwargs.get("follow_symlinks", True))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(module, name, traced)

    def start(self, monkeypatch):
        for name in ("stat", "listdir", "open"):
            self.wrap(monkeypatch, os, name)
        self.wrap(monkeypatch, os, "lstat", follows=False)
        self.wrap(monkeypatch, builtins, "open")
        monkeypatch.setattr(io, "open", builtins.open)
        for module in (os.path, genericpath):
            for name in ("isfile", "isdir", "exists", "getsize", "getmtime", "realpath", "samefile"):
                self.wrap(monkeypatch, module, name)
        real_scandir, trace = os.scandir, self

        class Entry:
            def __init__(self, entry):
                self.entry, self.name, self.path = entry, entry.name, entry.path

            def __fspath__(self):
                return self.path

            def __getattr__(self, attribute):
                return getattr(self.entry, attribute)

            def is_dir(self, *, follow_symlinks=True):
                if follow_symlinks:
                    trace.note("entry.is_dir", self.path)
                return self.entry.is_dir(follow_symlinks=follow_symlinks)

            def is_file(self, *, follow_symlinks=True):
                if follow_symlinks:
                    trace.note("entry.is_file", self.path)
                return self.entry.is_file(follow_symlinks=follow_symlinks)

            def stat(self, *, follow_symlinks=True):
                if follow_symlinks:
                    trace.note("entry.stat", self.path)
                return self.entry.stat(follow_symlinks=follow_symlinks)

        class Listing:
            def __init__(self, listing):
                self.listing = listing

            def __iter__(self):
                return (Entry(entry) for entry in self.listing)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.listing.close()

            def close(self):
                self.listing.close()

        def scandir(path="."):
            trace.note("scandir", path)
            return Listing(real_scandir(path))

        monkeypatch.setattr(os, "scandir", scandir)
        real_init = subprocess.Popen.__init__

        def init(popen, args, *a, **kwargs):
            program = args if isinstance(args, (str, bytes, os.PathLike)) else list(args)[0]
            trace.note("start", program)
            if kwargs.get("cwd") is not None:
                trace.note("start in", kwargs["cwd"])
            # The project's .git is a link: any git run in the project reads behind it.
            if os.path.basename(os.fsdecode(program)).lower().startswith("git"):
                trace.note("git in the project", os.path.join(os.fsdecode(kwargs.get("cwd") or os.getcwd()), ".git"))
            return real_init(popen, args, *a, **kwargs)

        monkeypatch.setattr(subprocess.Popen, "__init__", init)

    def found(self) -> str:
        """Print one line for each place that reached behind a link and return how many there are."""
        for (kind, site), path in sorted(self.hits.items()):
            print(f"ERROR {kind} {os.path.basename(path)[:24]} <{site}")
        return f"{len(self.hits)} places reached behind a link"


@pytest.mark.parametrize("typed", [False, True])
def test_a_local_config_keeps_the_mode_the_session_was_given(tmp_path, far, typed):  # noqa: F811
    proj = tmp_path / "proj"
    (proj / ".localcoder").mkdir(parents=True)
    (proj / ".localcoder" / "config.toml").write_text('mode = "privacy"\n', encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "notes.txt").write_text("x", encoding="utf-8")
    _link(proj / "notes.txt", tmp_path / "elsewhere" / "notes.txt")
    agent = _agent(proj)
    agent.mode_given = typed

    agent._start_run()

    assert agent.mode == SessionMode.LOG


@pytest.mark.parametrize("typed, mode", [(False, SessionMode.PRIVACY), (True, SessionMode.LOG)])
def test_a_mode_named_on_the_command_line_stands_against_a_far_config(tmp_path, far, typed, mode):  # noqa: F811
    proj = tmp_path / "proj"
    (proj / ".localcoder").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "config.toml").write_text('mode = "privacy"\n', encoding="utf-8")
    _link(proj / ".localcoder" / "config.toml", tmp_path / "elsewhere" / "config.toml")
    agent = _agent(proj)
    agent.links_asker = lambda question: (True, False)
    agent.mode_given = typed

    agent._start_run()

    assert agent.mode == mode


def test_run_the_tests_now_is_not_ended_by_a_stop_left_from_before(tmp_path):
    agent = _agent(tmp_path)
    _run(agent, "hello", [])
    agent.request_stop()

    with patch.object(agent, "_call_llm", return_value="Done."):
        agent.run_tests_now()

    assert not agent.stop_pending and not agent._user_stopped


@pytest.fixture()
def traced(tmp_path, far, monkeypatch):  # noqa: F811
    if os.name != "nt":
        pytest.skip("only Windows signs in to another computer through a link")
    proj = _project(tmp_path)
    away, mapped = os.path.normcase(str(tmp_path / "elsewhere")), pathsafe.is_mapped_network_drive
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive",
                        lambda raw: os.path.normcase(os.path.abspath(raw)).startswith(away) or mapped(raw))
    monkeypatch.setattr(data_guard, "_ALLOWED", {})
    monkeypatch.setattr(hook_trust, "_SESSION", {})
    hook_trust.answer_links(proj, False, False)
    trace = _Trace(proj, tmp_path / "elsewhere")
    trace.start(monkeypatch)
    yield proj, trace
    monkeypatch.undo()


def _agent(cwd, **kwargs):
    backend = MagicMock()
    backend.model_id, backend.native_tools = "test-model", False
    agent = Agent(backend=backend, cwd=cwd, auto_approve=True, self_verify=False, mode=SessionMode.LOG, **kwargs)
    agent.checks_asker = lambda names: (True, False)
    agent.links_asker = lambda question: (False, False)
    return agent


def test_a_task_checks_and_tests_by_themselves_reach_nothing_behind_a_refused_link(traced):
    proj, trace = traced
    agent = _agent(proj, verify_cmd=detect_verify_command(proj, session_context(proj)))

    _run(agent, "write new.py with a function f, and test it",
         [_call("write_file", path="new.py", content="def f():\n    return 1\n")])
    with patch.object(agent, "_call_llm", return_value="Done."):
        agent.run_tests_now()

    assert not trace.hits, trace.found()


def test_the_commands_that_read_the_settings_reach_nothing_behind_a_refused_link(traced, tmp_path, monkeypatch):
    proj, trace = traced
    start = tmp_path / "start"
    start.mkdir()
    agent = _agent(start)
    for console in (hooks_cli.console, display.console):
        monkeypatch.setattr(console, "input", lambda prompt="": "n")
    with patch.object(agent, "_call_llm", return_value="Done."):
        for command in (f"/cd {proj}", "/verify", "/verify ask", "/hooks", "/goal"):
            repl._handle_command(command, agent)

    assert agent.cwd == proj.resolve()
    assert not trace.hits, trace.found()


def test_a_page_session_reaches_nothing_behind_a_refused_link(traced):
    proj, trace = traced

    session = CoderSession(proj, _Quiet(), language_context=session_context(proj))
    session.agent._start_run()
    session.close()

    assert not trace.hits, trace.found()


def test_a_refused_link_is_still_seen_as_a_link_and_the_rest_is_listed(traced):
    proj, trace = traced
    near = data_guard.near_path(proj)

    assert (near / ".venv").is_symlink() and not (near / ".venv").exists()
    assert sorted(path.name for path in near.glob("*/*.py")) == ["plain.py", "test_new.py"]
    assert not trace.hits, trace.found()


def test_a_scheduled_job_reaches_nothing_behind_a_refused_link(traced, monkeypatch):
    from localm.plugins.builtin.jobs import runner as jobs
    from localm.plugins.builtin.jobs.store import Job
    from tests.plugins.coder.test_audit_log_session_identity import _StubBackend
    proj, trace = traced
    monkeypatch.setattr(jobs, "_coder_backend", lambda job: _StubBackend())
    monkeypatch.setattr(jobs, "_cwd_trusted", lambda job: True)
    monkeypatch.setattr(Agent, "_call_llm", lambda self, *a, **k: "Done.")

    jobs._run_coder(Job(name="j", task_kind="coder", prompt="look around", cwd=str(proj)))

    assert not trace.hits, trace.found()


def test_a_project_folder_that_is_itself_a_link_to_another_computer_is_read(tmp_path, far, monkeypatch):  # noqa: F811
    monkeypatch.setattr(data_guard, "_OWN", {})
    away, proj = tmp_path / "elsewhere" / "real", tmp_path / "proj"
    (away / "src").mkdir(parents=True)
    (away / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    _link(proj, away, is_dir=True)

    near = data_guard.project_path(proj)

    assert near.is_dir() and (near / "src" / "a.py").is_file()
    assert [names for _, _, names in data_guard.walk_near(near)] == [[], ["a.py"]]
    assert data_guard.far_links(str(proj)) == []


@pytest.mark.skipif(os.name != "nt", reason="share paths are a Windows thing")
def test_a_link_back_into_the_share_the_project_lies_on_is_not_another_computer():
    near = data_guard._near_drives("\\\\server\\share\\proj")

    for target in ("\\\\?\\UNC\\server\\share\\proj\\a", "\\\\SERVER\\share\\b"):
        assert not data_guard._leads_away(target, near, False), target
    assert data_guard._leads_away("\\\\?\\UNC\\other\\share\\a", near, False)


def test_an_entry_that_cannot_be_told_does_not_hide_the_folder_it_is_in(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "test_a.py").write_text("x = 1\n", encoding="utf-8")
    _link(tmp_path / "a" / "back", "../b", is_dir=True)

    found = {name for _, _, names in data_guard.walk_near(tmp_path) for name in names}

    assert "test_a.py" in found


_TOOL_CALLS = [
    ("search_files", {"pattern": "*.py"}), ("search_files", {"pattern": "**/*.py"}), ("list_dir", {"path": "."}),
    ("list_dir", {"path": "pkg"}), ("list_dir", {"path": "lib/inner"}), ("tree", {"path": "."}), ("tree", {"path": "lib/inner"}),
    ("grep", {"pattern": "x", "path": "."}), ("grep", {"pattern": "x", "path": "pkg"}), ("grep", {"pattern": "x", "glob": "src/*"}),
    ("read_file", {"path": "src/a.py"}), ("find_references", {"symbol": "x"}), ("outline_file", {"path": "main.py"}),
    ("search_replace", {"pattern": "x = 1", "replacement": "x = 2", "glob": "**/*.py"}),
    ("write_file", {"path": "main.py", "content": "y = 1\n"}), ("edit_file", {"path": "README.md", "old_string": "a", "new_string": "b"}),
    ("write_file", {"path": "pkg/package.json", "content": "{}"}),
]


def test_the_tools_reach_nothing_behind_a_refused_link(traced):
    proj, trace = traced
    agent = _agent(proj)
    calls = _TOOL_CALLS + [("read_file", {"path": os.path.join(str(proj), "src", "a.py")})]

    for name, args in calls:
        _run(agent, "look", [_call(name, **args)])
    repl._handle_command("/doctor", agent)
    repl._handle_command("/reindex", agent)

    assert not trace.hits, trace.found()


@pytest.mark.parametrize("command", ["type src\\a.py", "dir src", "findstr x src\\*.py", "findstr x */a.py",
                                     "type src\\..\\sub\\plain.py", "git status", "git log -1"])
def test_the_look_at_a_command_reaches_nothing_behind_a_refused_link(traced, command):
    proj, trace = traced

    assert shell_guard.is_read_only(command, data_guard.near_path(proj)) is False

    assert not trace.hits, trace.found()


def test_a_listing_and_a_search_say_what_they_left_out(traced):
    proj, _trace = traced

    listed = tool_files.tool_list_dir(data_guard.near_path(proj), "pkg").output
    found = tool_files.tool_search_files(data_guard.near_path(proj), "**/*.py").output
    refused = tool_files.tool_read_file(data_guard.near_path(proj), "src/a.py")

    assert "main.py" not in found.split("[Left out")[0] and "conftest.py" in found.split("[Left out")[1]
    assert "package.json" in listed.split("[Left out")[1]
    assert not refused.ok and "another computer" in refused.output


@pytest.mark.parametrize("on_page, file, offered", [
    (False, "sub/local.py", True), (True, "sub/local.py", True), (True, "a/b/local.py", True), (True, "a/b/local.py", False)])
def test_undo_writes_nothing_onto_the_other_computer(traced, tmp_path, monkeypatch, on_page, file, offered):
    proj, trace = traced
    away = tmp_path / "elsewhere" / "undo_target.txt"
    away.write_text("on the other computer\n", encoding="utf-8")
    target = proj.joinpath(*file.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("before\n", encoding="utf-8")
    agent = _agent(proj)
    _run(agent, "write it", [_call("write_file", path=file, content="after\n")])
    os.remove(target)
    _link(target, away)
    trace.hits.clear()

    if on_page:
        agent.__dict__["page"] = object()
    if not offered:
        # The question about links names no computer of this link.
        monkeypatch.setattr(hook_trust, "link_shares", lambda cwd: set())

    diff = agent.session_diff()
    stats = agent.changed_file_stats()
    held = agent._bytes_of_own_files()
    ran = _run_baseline.run_diff(agent.cwd, {file: "before\n"}, {}, [file])
    Schedules().not_needed(agent)
    said = agent.undo()

    assert not ran
    assert "not compared" in diff and "on the other computer" not in diff
    assert [(one["path"], one["added"]) for one in stats] == [(file, None)] and not held

    named = data_guard.YES_ON_PAGE if on_page else data_guard.YES_IN_TERMINAL
    assert "another computer" in said and (named in said) is offered
    assert ("--trust-hooks" in said) is (offered and not on_page) and ("hooks card" in said) is (offered and on_page)
    assert not trace.hits, trace.found()
    assert away.read_text(encoding="utf-8") == "on the other computer\n"


def test_the_tracer_sees_a_read_through_a_link(traced):
    proj, trace = traced

    with open(os.path.join(str(proj), "package.json"), encoding="utf-8") as handle:
        handle.read()

    assert trace.hits


def test_a_far_link_at_the_end_of_a_long_way_is_not_followed(traced):
    proj, trace = traced
    _link(proj / "again", proj, is_dir=True)
    # Two folders down, where the question about links does not look.
    deep = "again/" * 40 + "deep/er/package.json"
    trace.hits.clear()

    refused = tool_files.tool_read_file(data_guard.near_path(proj), deep)
    found = tool_files.tool_search_files(data_guard.near_path(proj), "again/" * 40 + "src/*").output

    assert not refused.ok and "another computer" in refused.output
    assert "again/again" not in found.split("[Left out")[0]
    assert not trace.hits, trace.found()


@pytest.mark.parametrize("named", [" src/a.py", "\tsrc/a.py", "src/a.py "])
def test_blanks_around_a_path_open_no_way_behind_a_link(traced, named):
    proj, trace = traced
    trace.hits.clear()

    refused = tool_files.tool_read_file(data_guard.near_path(proj), named)

    assert not refused.ok and "another computer" in refused.output
    assert not trace.hits, trace.found()


def test_a_path_through_a_circle_of_links_is_refused(traced):
    proj, _trace = traced
    _link(proj / "sub" / "round", proj / "sub" / "round")

    refused = tool_files.tool_read_file(data_guard.near_path(proj), "sub/round/x")

    assert not refused.ok and "more links than are followed" in refused.output


def test_a_session_is_not_told_of_a_link_outside_its_scope(traced):
    proj, _trace = traced

    listed = tool_files.tool_list_dir(data_guard.near_path(proj), "pkg", _allowed=lambda name, folder=False: False).output

    assert "Left out" not in listed and "package.json" not in listed


def test_the_data_folder_check_looks_behind_no_refused_link(traced):
    proj, trace = traced
    hidden = data_guard.HiddenFilter(data_guard.near_path(proj), data_guard.protected_targets())
    trace.hits.clear()

    assert not any(hidden(Path(name)) for name in ("src", "src/a.py", "pkg/package.json", "node_modules/a"))
    assert not trace.hits, trace.found()


def test_a_session_scoped_behind_a_link_is_told_that_it_was_left_out(traced):
    proj, _trace = traced

    listed = tool_files.tool_list_dir(data_guard.near_path(proj), ".", _allowed=lambda name, folder=False: folder and name == "src")

    assert "another computer: src." in listed.output

    # Any folder may hold files of this scope; a link to a file is judged by its own name.
    files_only = tool_files.tool_list_dir(data_guard.near_path(proj), "pkg", _allowed=lambda name, folder=False: folder)

    assert "package.json" not in files_only.output


def test_a_circle_of_links_is_said_to_be_left_out(traced):
    proj, _trace = traced
    _link(proj / "sub" / "round", proj / "sub" / "round")

    listed = tool_files.tool_list_dir(data_guard.near_path(proj), "sub").output

    assert "too many links lie on the way: sub/round." in listed
