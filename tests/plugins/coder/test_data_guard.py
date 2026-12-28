"""An owner coder cannot reach localm's own keys or settings unapproved.

Under auto_approve (``--yes``, the GUI toggle, an unattended task) the coder's
shell and file tools used to delete auth.key or run ``localm key clear`` with no
one asked. A call reaching localm's credentials or settings now needs an
explicit approval of that exact call, and is denied when no one can be asked.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from localm import auth
from localm.config import home_dir
from localm.plugins.coder import data_guard
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import base as tools_base

STRONG_KEY = "w1-strong-test-key-0123456789abcdef"
_MARKER = "localm-data-guard-marker"


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


def _call(name: str, **args) -> ToolCall:
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


def _rm(path: Path) -> str:
    return f'del "{path}"' if sys.platform == "win32" else f"rm '{path}'"


@pytest.fixture
def keyed(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    auth.set_api_key(STRONG_KEY)
    work = tmp_path / "proj"
    work.mkdir()
    return work


# --------------------------------------------------------------------------- #
#  data_guard.check                                                             #
# --------------------------------------------------------------------------- #

def _shell(cmd: str, cwd: Path, home: Path):
    return data_guard.check("run_shell", {"command": cmd}, cwd,
                            shell_args=("command",), home=home)


@pytest.mark.parametrize("cmd_t, label", [
    ("rm {h}/auth.key", "owner API key"),
    ("rm -f {h}/auth.json", "API key store"),
    ("del {hw}\\auth.key", "owner API key"),
    ("Remove-Item -Force {hw}\\sessions.json", "browser session store"),
    ("cat {h}/config.json", "settings"),
    ("type {hw}\\config.json.bak", "settings backup"),
    ("echo x > {h}/auth.kdf.json", "owner key records"),
    ("cp evil.json {h}/model_source_credentials.json", "model-source credentials"),
    ("rm -rf {h}/run", "running-instance registry"),
    ("cd {h} && rm auth.key", "data folder"),
    ("rm -rf {h}", "data folder"),
    ("mv {h} /tmp/elsewhere", "data folder"),
    ("rm -rf {h}/..", "owner API key"),
    ("localm key clear --yes", "localm key"),
    ("echo y | localm key clear", "localm key"),
    ("localm key rm abc123 --yes", "localm key"),
    ("localm key show --reveal", "localm key"),
    ("python -m localm key generate", "localm key"),
    ("python -P -m localm key generate", "localm key"),
    ("uv run localm config require_auth false", "localm config"),
    ("localm --debug config bind_host 0.0.0.0", "localm config"),
    ("localm config anthropic_api_key", "localm config"),
    ('localm config openai_api_key ""', "localm config"),
    ("echo k | localm config openai_api_key", "localm config"),
    ("localm config hf_token < token.txt", "localm config"),
    ("python -m localm config civitai_api_key", "localm config"),
    ("ls {h}", "data folder"),
    ("cat {h}/*", "data folder"),
    ("grep -r . {h}", "data folder"),
    ("tar czf out.tgz {h}", "data folder"),
    ("cat {h}/tls/ca.key", "CA private key"),
    ("cp {h}/tls/server.key /tmp/k", "TLS server private key"),
    ('bash -c "rm {h}/auth.key"', "owner API key"),
    ("sh -c 'cat {h}/config.json'", "settings"),
    ("cmd /c del {hw}\\auth.key", "owner API key"),
    ("powershell -Command Remove-Item {hw}\\auth.json", "API key store"),
    ('bash -c "localm key clear --yes"', "localm key"),
    ("rm $LOCALM_HOME/auth.key", "owner API key"),
    ("rm ${{LOCALM_HOME}}/auth.key", "owner API key"),
    ("del %LOCALM_HOME%\\auth.key", "owner API key"),
    ("cat {h}/auth.json.", "API key store"),
    ("type {hw}\\auth.key::$DATA", "owner API key"),
    ("pytest --basetemp={h}", "data folder"),
    ("echo x > {h}/jobs/jobs.json", "scheduled jobs"),
    ("cat {h}/jobs/jobs.json", "scheduled jobs"),
    ("rm -rf {h}/jobs", "scheduled jobs"),
    ("echo x > {h}/coder-schedule-choices.json", "answers for the coder's scheduled jobs"),
])
def test_protected_shell_commands_are_named(tmp_path, cmd_t, label):
    home = tmp_path / "home"
    cmd = cmd_t.format(h=home.as_posix(), hw=str(home).replace("/", "\\"))
    got = _shell(cmd, tmp_path / "proj", home)
    assert got is not None and label in got, (cmd, got)


@pytest.mark.parametrize("cmd", [
    "rm -rf build",
    "pytest tests/test_x.py -q",
    "localm key list",
    "localm status",
    "localm job list",
    "cat jobs/jobs.json",
    "localm config",
    "localm config n_ctx",
    "git status",
    "cat README.md",
    "grep -r hf_ {h}/models",
    "ls {h}/models",
    'bash -c "pytest -q"',
    "rm $OTHER_VAR/auth.key",
])
def test_ordinary_commands_are_not_flagged(tmp_path, cmd):
    home = tmp_path / "home"
    assert _shell(cmd.format(h=home.as_posix()), tmp_path / "proj", home) is None


def test_a_continued_or_cmd_quoted_command_is_checked(tmp_path):
    home = tmp_path / "home"
    bs = chr(92)
    assert _shell("cat " + bs + "\n" + home.as_posix() + "/auth.key",
                  tmp_path / "proj", home)
    assert _shell("echo 'x & type " + str(home) + bs + "auth.key & '",
                  tmp_path / "proj", home)


def test_the_hook_trust_store_is_protected(tmp_path):
    home = tmp_path / "home"
    label = data_guard.check("write_file", {"path": f"{home.as_posix()}/coder-hook-trust.json"},
                             tmp_path, path_args=("path",), home=home)
    assert label is not None and "trust store" in label
    assert _shell(f"rm {home.as_posix()}/coder-hook-trust.json", tmp_path, home)


def test_relative_path_into_the_data_folder_from_its_parent(tmp_path):
    home = tmp_path / "home"
    assert _shell("rm home/auth.key", tmp_path, home) is not None
    assert _shell("rm ../home/auth.key", tmp_path / "proj", home) is not None


def test_case_is_ignored(tmp_path):
    home = tmp_path / "Home"
    assert _shell(f"rm {home.as_posix().upper()}/AUTH.KEY", tmp_path, home) is not None


@pytest.mark.parametrize("name, args", [
    ("write_file", {"path": "{h}/auth.key"}),
    ("edit_file", {"path": "{h}/config.json"}),
    ("read_file", {"path": "{h}/auth.json"}),
    ("read_env", {"path": "{h}/model_source_credentials.json"}),
    ("search_replace", {"glob": "{h}/**/*.json"}),
    ("write_file", {"path": "{h}/jobs/jobs.json"}),
])
def test_protected_file_tool_paths_are_named(tmp_path, name, args):
    home = tmp_path / "home"
    a = {k: v.format(h=home.as_posix()) for k, v in args.items()}
    assert data_guard.check(name, a, tmp_path, path_args=tuple(a), home=home)


def test_a_project_wide_search_replace_is_not_flagged(tmp_path):
    home = tmp_path / "home"
    for glob in ("**/*", "*.py", "./**/*.json"):
        assert data_guard.check("search_replace", {"glob": glob}, tmp_path,
                                path_args=("glob",), home=home) is None, glob
    assert data_guard.check("search_replace", {"glob": "home/**/*"}, tmp_path,
                            path_args=("glob",), home=home)


def test_patch_file_headers_are_checked(tmp_path):
    home = tmp_path / "home"
    diff = f"--- a/{home.as_posix()}/config.json\n+++ b/{home.as_posix()}/config.json\n"
    assert data_guard.check("patch_file", {"path": "x.py", "diff": diff}, tmp_path,
                            path_args=("path",), home=home)


def test_a_symlink_into_the_data_folder_is_resolved(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "auth.key").write_text("k", encoding="utf-8")
    link = tmp_path / "innocent.txt"
    try:
        link.symlink_to(home / "auth.key")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available to this account")
    assert data_guard.check("read_file", {"path": "innocent.txt"}, tmp_path,
                            path_args=("path",), home=home)


def test_ordinary_file_paths_are_not_flagged(tmp_path):
    home = tmp_path / "home"
    for path in ("src/main.py", "config.json", "auth.key", "jobs/jobs.json",
                 f"{home.as_posix()}/models/x.gguf"):
        assert data_guard.check("write_file", {"path": path}, tmp_path,
                                path_args=("path",), home=home) is None, path


# --------------------------------------------------------------------------- #
#  The agent dispatch path                                                      #
# --------------------------------------------------------------------------- #

def test_auto_approved_shell_cannot_delete_the_owner_key(keyed):
    key = home_dir() / "auth.key"
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    cmd = f"echo {_MARKER} > ran.txt && {_rm(key)}"
    result = agent._execute_tool(_call("run_shell", command=cmd), interactive=False)
    assert key.read_text(encoding="utf-8").strip() == STRONG_KEY
    assert not (keyed / "ran.txt").exists(), "the command ran"
    assert not result.ok
    assert "localm's owner API key" in result.output
    assert "denied" in result.output


def test_auto_approved_shell_cannot_run_localm_key_clear(keyed):
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    cmd = f"echo {_MARKER} > ran.txt && localm key clear --yes"
    result = agent._execute_tool(_call("run_shell", command=cmd), interactive=False)
    assert not (keyed / "ran.txt").exists(), "the command ran"
    assert not result.ok
    assert "localm key" in result.output
    assert auth.get_api_key() == STRONG_KEY


def test_auto_approved_read_does_not_return_the_key(keyed):
    """The data folder inside the project (a portable home in a repo): file
    tools reach it, so only the data guard stands in the way."""
    project = home_dir().parent
    agent = Agent(_StubBackend(), cwd=project, auto_approve=True, always_confirm=set())
    result = agent._execute_tool(
        _call("read_file", path=str(home_dir() / "auth.key")), interactive=False)
    assert not result.ok
    assert STRONG_KEY not in result.output


def test_auto_approved_write_cannot_change_the_settings(keyed):
    cfg = home_dir() / "config.json"
    cfg.write_text('{"require_auth": true}', encoding="utf-8")
    project = home_dir().parent
    agent = Agent(_StubBackend(), cwd=project, auto_approve=True, always_confirm=set())
    agent._shown_messages = [{"role": "user", "content": cfg.read_text(encoding="utf-8")}]
    result = agent._execute_tool(
        _call("write_file", path=str(cfg), content='{"require_auth": false}'),
        interactive=False)
    assert not result.ok
    assert "not in your context" not in result.output
    assert cfg.read_text(encoding="utf-8") == '{"require_auth": true}'


def test_auto_approved_write_cannot_change_the_scheduled_jobs(keyed):
    jobs = home_dir() / "jobs" / "jobs.json"
    jobs.parent.mkdir(exist_ok=True)
    jobs.write_text("[]", encoding="utf-8")
    project = home_dir().parent
    agent = Agent(_StubBackend(), cwd=project, auto_approve=True, always_confirm=set())
    agent._shown_messages = [{"role": "user", "content": "[]"}]
    result = agent._execute_tool(
        _call("write_file", path=str(jobs), content="[1]"), interactive=False)
    assert not result.ok
    assert "scheduled jobs" in result.output
    assert jobs.read_text(encoding="utf-8") == "[]"


def _protected(name: str) -> Path:
    path = home_dir() / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text("[]", encoding="utf-8")
    return path


def _reads(restricted: bool, path: Path, asked: list):
    agent = Agent(_StubBackend(), cwd=home_dir().parent, auto_approve=True,
                  always_confirm=set(), restricted=restricted,
                  confirm_handler=lambda call, **_kw: asked.append(call) or True)
    result = agent._execute_tool(_call("read_file", path=str(path)), interactive=False)
    return result, agent.denied_unconfirmed


@pytest.mark.parametrize("name", ["jobs/jobs.json", "config.json"])
def test_an_owner_session_is_asked_and_a_restricted_one_is_refused(keyed, name):
    path = _protected(name)
    asked: list = []
    assert _reads(False, path, asked)[0].ok
    assert len(asked) == 1
    asked = []
    result, denied = _reads(True, path, asked)
    assert not result.ok and asked == []
    assert "restricted session" in result.output
    assert denied == [("read_file", "localm-restricted")]


@pytest.mark.parametrize("restricted", [False, True])
def test_an_ordinary_file_is_untouched_by_both(keyed, restricted):
    path = home_dir().parent / "notes.txt"
    path.write_text("hello", encoding="utf-8")
    asked: list = []
    result, denied = _reads(restricted, path, asked)
    assert result.ok and asked == [] and denied == [], result.output


_SETTINGS = '{\n  "note": "%s"\n}\n' % _MARKER


def _overwrites_settings(**kw):
    """A ``write_file`` of the settings, a file not in the model's context."""
    cfg = home_dir() / "config.json"
    cfg.write_text(_SETTINGS, encoding="utf-8")
    agent = Agent(_StubBackend(), cwd=home_dir().parent, auto_approve=True,
                  always_confirm=set(), **kw)
    result = agent._execute_tool(
        _call("write_file", path=str(cfg), content="{}"), interactive=False)
    assert cfg.read_text(encoding="utf-8") == _SETTINGS
    assert not result.ok
    return agent, result


@pytest.mark.parametrize("restricted", [False, True])
def test_a_refused_overwrite_does_not_quote_the_file(keyed, restricted):
    agent, result = _overwrites_settings(restricted=restricted)
    assert _MARKER not in result.output
    reason = "localm-restricted" if restricted else "localm-data"
    assert agent.denied_unconfirmed == [("write_file", reason)]


def test_a_declined_overwrite_does_not_quote_the_file(keyed):
    asked: list = []
    _agent, result = _overwrites_settings(
        confirm_handler=lambda call, **_kw: asked.append(call) or False)
    assert len(asked) == 1
    assert _MARKER not in result.output


def test_an_approved_overwrite_still_keeps_unread_lines(keyed):
    _agent, result = _overwrites_settings(confirm_handler=lambda call, **_kw: True)
    assert "not in your context" in result.output


@pytest.mark.parametrize("restricted", [False, True])
def test_patch_mode_captures_nothing_of_a_protected_file(keyed, restricted):
    agent, result = _overwrites_settings(restricted=restricted, patch_mode=True)
    assert _MARKER not in result.output
    assert _MARKER not in agent._patch_overlay.diff()


def test_the_approval_handler_is_asked_for_that_exact_call(keyed):
    key = home_dir() / "auth.key"
    asked = []

    def deny(call, **_kw):
        asked.append((call.name, dict(call.args)))
        return False

    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  confirm_handler=deny)
    cmd = _rm(key)
    result = agent._execute_tool(_call("run_shell", command=cmd), interactive=False)
    assert asked == [("run_shell", {"command": cmd})]
    assert not result.ok
    assert key.exists()


def test_an_approved_call_runs(keyed):
    key = home_dir() / "auth.key"
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  confirm_handler=lambda call, **_kw: True)
    result = agent._execute_tool(_call("run_shell", command=_rm(key)), interactive=False)
    assert result.ok, result.output
    assert not key.exists()


def test_ordinary_work_still_runs_unasked(keyed):
    asked = []
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  confirm_handler=lambda call, **_kw: asked.append(call) or True)
    result = agent._execute_tool(
        _call("run_shell", command=f"echo {_MARKER} > ran.txt"), interactive=False)
    assert result.ok, result.output
    assert (keyed / "ran.txt").exists()
    assert asked == []


def test_a_failing_check_still_requires_approval(keyed, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("probe failure")
    monkeypatch.setattr(data_guard, "check", boom)
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    result = agent._execute_tool(
        _call("run_shell", command=f"echo {_MARKER} > ran.txt"), interactive=False)
    assert not result.ok
    assert not (keyed / "ran.txt").exists()


def test_shell_subprocesses_get_no_stdin(monkeypatch, tmp_path):
    seen = {}
    real = subprocess.Popen

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(tools_base.subprocess, "Popen", spy)
    r = tools_base.run_subprocess([sys.executable, "-c", "print(1)"], tmp_path, timeout=60)
    assert r.ok
    assert seen.get("stdin") is subprocess.DEVNULL


# --------------------------------------------------------------------------- #
#  run_tests, the sweep tools and the GUI approval                              #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("args", [
    {"path": "{h}/auth.key"},
    {"path": "tests", "extra_args": "--basetemp={h}"},
    {"path": "tests", "extra_args": "--basetemp {h}"},
])
def test_run_tests_paths_and_flag_values_are_checked(keyed, args):
    h = home_dir().as_posix()
    a = {k: v.format(h=h) for k, v in args.items()}
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    assert agent._data_guard_verdict(_call("run_tests", **a)), a


def test_ordinary_run_tests_is_not_flagged(keyed):
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    assert agent._data_guard_verdict(
        _call("run_tests", path="tests", extra_args="-q -k smoke")) is None


def test_a_project_wide_grep_does_not_read_the_key(keyed):
    from localm.plugins.coder.tools.files import tool_grep
    project = home_dir().parent
    (project / "notes.txt").write_text(STRONG_KEY[:12] + " in notes\n", encoding="utf-8")
    r = tool_grep(project, STRONG_KEY[:12])
    assert r.ok, r.output
    assert "notes.txt" in r.output
    assert STRONG_KEY not in r.output
    assert "auth.key" not in r.output.split("[not searched")[0]
    assert "localm's own keys or settings" in r.output


def test_a_project_wide_search_replace_leaves_the_settings_alone(keyed):
    from localm.plugins.coder.tools.files import tool_search_replace
    project = home_dir().parent
    cfg = home_dir() / "config.json"
    cfg.write_text('{"require_auth": true}', encoding="utf-8")
    (project / "app.json").write_text('{"require_auth": true}', encoding="utf-8")
    r = tool_search_replace(project, "true", "false", glob="**/*.json")
    assert r.ok, r.output
    assert (project / "app.json").read_text(encoding="utf-8") == '{"require_auth": false}'
    assert cfg.read_text(encoding="utf-8") == '{"require_auth": true}'
    assert "localm's own keys or settings" in r.output


def test_protected_file(tmp_path):
    home = tmp_path / "home"
    assert data_guard.protected_file(home / "auth.key", home)
    assert data_guard.protected_file(home / "run" / "abc.json", home)
    assert data_guard.protected_file(home / "models" / "x.gguf", home) is None
    assert data_guard.protected_file(tmp_path / "auth.key", home) is None


def _gui_session(cwd):
    from localm.plugins.coder.sessions import CoderSession
    return CoderSession(cwd, _StubBackend(), auto_approve=True, auto_verify=False)


def _answer_when_asked(session, approved, always_allow=False):
    import threading

    def _run():
        waiter = threading.Event()
        for _ in range(1000):
            with session._lock:
                pending = list(session._pending)
            for cid in pending:
                session.answer_confirm(cid, approved, always_allow=always_allow)
            if pending:
                return
            waiter.wait(0.01)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def test_a_gui_always_allow_does_not_cover_the_data_folder(keyed):
    key = home_dir() / "auth.key"
    session = _gui_session(keyed)
    try:
        session.allowed_tools.add("run_shell")
        t = _answer_when_asked(session, approved=False)
        result = session.agent._execute_tool(_call("run_shell", command=_rm(key)),
                                             interactive=False)
        t.join(10)
        asked = [e for e in session.history if e.get("type") == "confirm_request"]
        assert len(asked) == 1, "the always-allow grant answered for the data folder"
        assert not result.ok
        assert key.exists()
    finally:
        session.close()


def test_a_gui_always_allow_answer_is_not_kept_for_the_data_folder(keyed):
    key = home_dir() / "auth.key"
    session = _gui_session(keyed)
    try:
        t = _answer_when_asked(session, approved=True, always_allow=True)
        result = session.agent._execute_tool(_call("run_shell", command=_rm(key)),
                                             interactive=False)
        t.join(10)
        assert result.ok, result.output
        assert not key.exists()
        assert "run_shell" not in session.allowed_tools
        [asked] = [e for e in session.history if e.get("type") == "confirm_request"]
        assert asked["reasons"] == [{"code": "data", "args": {"file": "auth.key"}}]
        assert asked["box"] == {"code": "command", "args": {}, "also": []}
        key.write_text("again", encoding="utf-8")
        assert session.agent._execute_tool(_call("run_shell", command=_rm(key)), interactive=False).ok
        assert not key.exists()
        t = _answer_when_asked(session, approved=False)
        other = session.agent._execute_tool(_call("run_shell", command=_rm(home_dir() / "auth.json")), interactive=False)
        t.join(10)
        assert not other.ok and len([e for e in session.history if e.get("type") == "confirm_request"]) == 2
    finally:
        session.close()


def test_a_gui_always_allow_still_covers_ordinary_calls(keyed):
    session = _gui_session(keyed)
    try:
        session.allowed_tools.add("run_shell")
        assert session._confirm(_call("run_shell", command="echo hi")) is True
        assert not [e for e in session.history if e.get("type") == "confirm_request"]
    finally:
        session.close()


# --------------------------------------------------------------------------- #
#  A shell command through a link into the data folder                          #
# --------------------------------------------------------------------------- #

def _link_dir(link: Path, target: Path) -> None:
    """A junction on Windows, a symlink elsewhere; skips when neither works."""
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError, AttributeError) as e:
        pytest.skip(f"cannot create a directory link here: {e}")


@pytest.fixture
def linked(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "auth.key").write_text("k", encoding="utf-8")
    (home / "auth.json").write_text("{}", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "notes.txt").write_text("n", encoding="utf-8")
    _link_dir(project / "dl", home)
    return project, home


@pytest.mark.parametrize("cmd, label", [
    (r"type dl\auth.key", "owner API key"),
    ("cat dl/auth.json", "API key store"),
    ("cd dl && type auth.key", "data folder"),
    (r"echo x > dl\config.json", "settings"),
    ("rmdir /s /q dl", "data folder"),
    ("rm -rf dl", "data folder"),
    ("dir dl", "data folder"),
])
def test_a_shell_command_through_a_link_into_the_data_folder_is_named(linked, cmd, label):
    project, home = linked
    hit = _shell(cmd, project, home)
    assert hit and label in hit, (cmd, hit)


def test_ordinary_shell_commands_beside_a_link_are_not_flagged(linked):
    project, home = linked
    for cmd in ("type notes.txt", "echo hello", "git status", "dir"):
        assert _shell(cmd, project, home) is None, cmd


def _network(path: str) -> bool:
    from localm.pathsafe import is_unc_or_device_path
    return is_unc_or_device_path(path) or is_unc_or_device_path(os.path.abspath(path))


def test_a_unc_operand_is_never_resolved(tmp_path, monkeypatch):
    """Resolving a UNC path would contact the server; the shell half never does."""
    home = tmp_path / "home"
    home.mkdir()
    seen: list = []
    real = data_guard.os.path.realpath

    def spy(p, *a, **kw):
        seen.append(str(p))
        return real(p, *a, **kw)

    monkeypatch.setattr(data_guard.os.path, "realpath", spy)
    assert _shell(r"type \\fileserver\share\auth.key", tmp_path, home) is None
    assert _shell("type //fileserver/share/auth.key", tmp_path, home) is None
    assert _shell("echo /??/UNC/fileserver/share/x", tmp_path, home) is None
    assert _shell(r"type \??\UNC\fileserver\share\x", tmp_path, home) is None
    assert _shell(r"type \\?\UNC\fileserver\share\x", tmp_path, home) is None
    for path in (r"\??\UNC\fileserver\share\x", "/??/UNC/fileserver/share/x",
                 r"\\?\UNC\fileserver\share\x", r"\\fileserver\share\x"):
        assert data_guard.check("read_file", {"path": path}, tmp_path,
                                path_args=("path",), home=home) is None
    assert not [s for s in seen if _network(s)], seen
    assert _shell("type notes.txt", tmp_path, home) is None
    assert seen, "the spy never fired, so it proves nothing"


def _realpath_spy(monkeypatch):
    seen: list = []
    real = data_guard.os.path.realpath

    def spy(p, *a, **kw):
        seen.append(str(p))
        return real(p, *a, **kw)

    monkeypatch.setattr(data_guard.os.path, "realpath", spy)
    return seen


@pytest.mark.skipif(sys.platform != "win32", reason="UNC link targets exist only on Windows")
def test_a_link_to_a_network_path_is_never_followed(tmp_path, monkeypatch):
    """A link inside the project whose target is a UNC path is read, not
    followed: no realpath runs on it, for the shell and the file tools."""
    home = tmp_path / "home"
    home.mkdir()
    proj = tmp_path / "proj"
    proj.mkdir()
    link = proj / "lnk"
    unc = "\\\\fileserver\\share"
    real_is_link = data_guard._is_link
    monkeypatch.setattr(data_guard, "_is_link",
                        lambda p: os.path.normcase(p) == os.path.normcase(str(link))
                        or real_is_link(p))
    monkeypatch.setattr(data_guard.os.path, "lexists",
                        lambda p: os.path.normcase(p) == os.path.normcase(str(link))
                        or os.path.exists(p))
    monkeypatch.setattr(data_guard.os, "readlink", lambda p: unc)
    seen = _realpath_spy(monkeypatch)
    assert _shell(r"type lnk\x.txt", proj, home) is None
    assert data_guard.check("read_file", {"path": "lnk/x.txt"}, proj,
                            path_args=("path",), home=home) is None
    assert not [s for s in seen if _network(s) or "lnk" in Path(s).parts], seen
    assert data_guard._local_realpath(str(link / "x.txt")) is None


def test_a_real_symlink_to_a_unc_path_is_never_followed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    proj = tmp_path / "proj"
    proj.mkdir()
    try:
        (proj / "lnk").symlink_to("\\\\localhost\\nonexistentshare", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available to this account")
    seen = _realpath_spy(monkeypatch)
    assert _shell(r"type lnk\x.txt", proj, home) is None
    assert not [s for s in seen if _network(s) or "lnk" in Path(s).parts], seen


def test_a_mapped_network_drive_is_never_resolved(tmp_path, monkeypatch):
    import localm.pathsafe as pathsafe
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive",
                        lambda raw: str(raw)[:2].lower() == "z:")
    seen = _realpath_spy(monkeypatch)
    assert _shell("type z:/share/x", tmp_path, home) is None
    assert data_guard.check("read_file", {"path": "z:/share/x"}, tmp_path,
                            path_args=("path",), home=home) is None
    assert not [s for s in seen if s[:2].lower() == "z:"], seen
    assert _shell("type notes.txt", tmp_path, home) is None
    assert seen, "the spy never fired, so it proves nothing"


def test_a_junction_chain_into_the_data_folder_is_still_resolved(linked):
    """A link to a local folder holding another link into the data folder."""
    project, home = linked
    hop = project.parent / "hop"
    hop.mkdir()
    _link_dir(hop / "inner", home)
    _link_dir(project / "outer", hop)
    hit = _shell(r"type outer\inner\auth.key", project, home)
    assert hit and "owner API key" in hit, hit


def test_auto_approved_shell_through_a_link_is_denied(keyed, tmp_path):
    """The real dispatch path: an unattended auto-approved run_shell reading the
    owner key through a link inside the project is denied and never runs."""
    _link_dir(keyed / "dl", home_dir())
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    reader = r"type dl\auth.key" if sys.platform == "win32" else "cat dl/auth.key"
    result = agent._execute_tool(
        _call("run_shell", command=f"echo {_MARKER} > ran.txt && {reader}"),
        interactive=False)
    assert not result.ok
    assert STRONG_KEY not in result.output
    assert "localm's owner API key" in result.output
    assert not (keyed / "ran.txt").exists(), "the command ran"


# --------------------------------------------------------------------------- #
#  `..` after a link                                                            #
# --------------------------------------------------------------------------- #

@pytest.fixture
def linked_subfolder(tmp_path):
    """A project link ``dl`` to a subfolder of the data folder."""
    home = tmp_path / "home"
    (home / "models").mkdir(parents=True)
    (home / "config.json").write_text("{}", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    (project / "notes.txt").write_text("n", encoding="utf-8")
    (project / "config.json").write_text("{}", encoding="utf-8")
    _link_dir(project / "dl", home / "models")
    return project, home


@pytest.mark.parametrize("cmd, label", [
    ("cat dl/../config.json", "settings"),
    ("cat dl/..", "data folder"),
    ("cat dl/../models/../config.json", "settings"),
    ("echo x > dl/../config.json", "settings"),
    ("cat ./dl/.././config.json", "settings"),
])
def test_a_dotdot_after_a_link_into_the_data_folder_is_named(linked_subfolder, cmd, label):
    project, home = linked_subfolder
    hit = _shell(cmd, project, home)
    assert hit and label in hit, (cmd, hit)


def test_a_dotdot_after_a_link_by_absolute_path_is_named(linked_subfolder):
    project, home = linked_subfolder
    hit = _shell(f"cat {(project / 'dl').as_posix()}/../config.json", project, home)
    assert hit and "settings" in hit, hit


def test_a_dotdot_after_a_link_elsewhere_is_not_flagged(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "proj"
    (project / "src").mkdir(parents=True)
    (project / "notes.txt").write_text("n", encoding="utf-8")
    _link_dir(project / "alias", project / "src")
    for cmd in ("cat alias/../notes.txt", "cat alias/..", "cat alias/../src/../notes.txt"):
        assert _shell(cmd, project, home) is None, cmd


def test_a_dotdot_through_a_unc_link_target_is_never_followed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    project = tmp_path / "proj"
    project.mkdir()
    (project / "l").mkdir()
    seen = _realpath_spy(monkeypatch)
    monkeypatch.setattr(data_guard.os, "readlink", lambda p: "\\\\localhost\\nonexistentshare")
    monkeypatch.setattr(data_guard, "_is_link", lambda p: os.path.basename(p) == "l")
    assert data_guard._posix_resolve(str(project / "l" / ".." / "x")) is None
    assert not [s for s in seen if s.startswith("\\\\")], seen


@pytest.mark.skipif(os.name != "posix", reason="a POSIX tool applies .. to the link target")
def test_a_file_tool_path_with_dotdot_after_a_link_is_resolved_link_first(tmp_path):
    project = tmp_path / "proj"
    data = project / ".localm"
    data.mkdir(parents=True)
    (data / "config.json").write_text("{}", encoding="utf-8")
    (project / "other").mkdir()
    (project / "sub").mkdir()
    _link_dir(project / "sub" / "l", project / "other")
    hit = data_guard.check("read_file", {"path": "sub/l/../.localm/config.json"}, project,
                           path_args=("path",), home=data)
    assert hit and "settings" in hit, hit
    control = data_guard.check("read_file", {"path": "sub/l/../notes.txt"}, project,
                               path_args=("path",), home=data)
    assert control is None, control


def _file_system_spy(monkeypatch, drive: str = "") -> list:
    """Records every file system probe of a UNC or device path, or of a path on
    *drive* (such as ``z:``)."""
    hits: list = []

    def watch(real):
        def wrapper(path, *a, **kw):
            text = str(path)
            if text.startswith(("\\\\", "//")) or (drive and text.lower().startswith(drive)):
                hits.append(text)
            return real(path, *a, **kw)
        return wrapper

    for owner, name in ((os, "lstat"), (os, "stat"), (os, "readlink"),
                        (os.path, "lexists"), (os.path, "islink"),
                        (os.path, "isjunction"), (os.path, "exists")):
        real = getattr(owner, name, None)
        if real is not None:
            monkeypatch.setattr(owner, name, watch(real))
    return hits


@pytest.mark.parametrize("operand", [
    r"\\attacker\share\x\..\y",
    "//attacker/share/x/../y",
    r"\\?\UNC\attacker\share\x\..\y",
    r"\\.\attacker\x\..\y",
])
def test_a_dotdot_network_operand_is_never_probed(tmp_path, monkeypatch, operand):
    home = tmp_path / "home"
    home.mkdir()
    hits = _file_system_spy(monkeypatch)
    assert data_guard._dotdot_form(operand, data_guard._sg._canon(str(tmp_path))) is None
    assert _shell(f"type {operand}", tmp_path, home) is None
    assert data_guard.check("run_shell", {"command": f"type {operand} > out.txt"}, tmp_path,
                            shell_args=("command",), home=home) is None
    assert hits == [], hits


def test_a_dotdot_mapped_drive_operand_is_never_probed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("localm.pathsafe.is_mapped_network_drive",
                        lambda raw: str(raw).lower().startswith("z:"))
    hits = _file_system_spy(monkeypatch, "z:")
    assert data_guard._dotdot_form(r"z:\attacker\x\..\y", data_guard._sg._canon(str(tmp_path))) is None
    assert data_guard._posix_resolve("z:/attacker/x/../y") is None
    assert hits == [], hits


def test_a_dotdot_operand_under_a_network_cwd_is_never_probed(tmp_path, monkeypatch):
    hits = _file_system_spy(monkeypatch)
    assert data_guard._dotdot_form("dl/../config.json", "//attacker/share/proj") is None
    assert hits == [], hits


@pytest.mark.parametrize("cmd", [
    "cat ~/proj/dl/../config.json",
    "cat $HOME/proj/dl/../config.json",
    "cd ~/proj && cat dl/../config.json",
])
def test_a_dotdot_after_a_link_under_the_user_home_is_named(tmp_path, monkeypatch, cmd):
    user_home = tmp_path / "userhome"
    project = user_home / "proj"
    project.mkdir(parents=True)
    data = tmp_path / "home"
    (data / "models").mkdir(parents=True)
    (data / "config.json").write_text("{}", encoding="utf-8")
    _link_dir(project / "dl", data / "models")
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    hit = _shell(cmd, tmp_path, data)
    assert hit and "settings" in hit, (cmd, hit)


# --------------------------------------------------------------------------- #
#  Reads made beside a tool call: previews and hints                          #
# --------------------------------------------------------------------------- #

def _previewed(cwd: Path, path: Path, *, restricted: bool) -> str:
    """The events of a web session on *cwd* whose model asked to overwrite *path*."""
    from localm.plugins.coder.sessions import CoderSession
    session = CoderSession(cwd, _StubBackend(), auto_approve=True,
                           auto_verify=False, restricted=restricted)
    session.agent._execute_tool(
        _call("write_file", path=str(path), content="{}"), interactive=False)
    return str(session.history)


def _secret_file(path: Path) -> Path:
    path.parent.mkdir(exist_ok=True)
    path.write_text(_SETTINGS, encoding="utf-8")
    return path


def test_the_preview_reads_nothing_outside_the_project(keyed):
    outside = _secret_file(keyed.parent / "elsewhere.json")
    assert _MARKER not in _previewed(keyed, outside, restricted=True)


@pytest.mark.parametrize("where", ["project", "outside", "settings"])
def test_an_owner_preview_is_as_before(keyed, where):
    from localm.plugins.coder.sessions import CoderSession
    path = _secret_file({"project": keyed / "note.json",
                         "outside": keyed.parent / "elsewhere.json",
                         "settings": home_dir() / "config.json"}[where])
    session = CoderSession(keyed, _StubBackend(), auto_approve=True, auto_verify=False)
    session._on_agent_event({"type": "tool_call", "tool": "write_file",
                             "args": {"path": str(path), "content": "{}"}})
    assert _MARKER in str(session.history)


def test_the_preview_shows_a_restricted_session_no_protected_file(keyed):
    cfg = _secret_file(home_dir() / "config.json")
    assert _MARKER not in _previewed(home_dir().parent, cfg, restricted=True)


def test_the_preview_of_a_project_file_is_shown(keyed):
    note = _secret_file(keyed / "note.json")
    assert _MARKER in _previewed(keyed, note, restricted=True)


@pytest.mark.parametrize("where", ["protected", "outside"])
def test_hints_read_neither_a_protected_file_nor_one_outside(
        keyed, monkeypatch, where):
    cwd, path = ((home_dir().parent, home_dir() / "config.json") if where == "protected"
                 else (keyed, keyed.parent / "elsewhere.json"))
    path.write_text('{"note" "%s"}' % _MARKER, encoding="utf-8")
    agent = Agent(_StubBackend(), cwd=cwd, auto_approve=True, always_confirm=set())
    assert agent._lines_around(str(path), _MARKER) == ""
    reads = [_call("read_file", path=str(path))]
    agent._repeat_response_count = 10
    _stops, nudge = agent._repeat_breaker("same reply", reads)
    assert _MARKER not in nudge and f"{path}: " not in nudge
    cut = agent.tool_format.placeholder("write_file")
    monkeypatch.setattr(agent.tool_format, "progress_target", lambda _text: str(path))
    assert agent._file_over_limit(cut, 1) == ""


@pytest.mark.parametrize("where, checked", [("project", True), ("protected", False)])
def test_shown_code_is_checked_only_against_a_readable_file(
        keyed, monkeypatch, where, checked):
    from localm.plugins.coder.backends.http import make_anthropic_backend
    from tests._provider_standin import point_at, serving
    cwd, path = ((keyed, keyed / "app.py") if where == "project"
                 else (home_dir().parent, home_dir() / "config.json"))
    path.write_text('{"note": "x"}\n', encoding="utf-8")
    reply = (f"Here is {path.relative_to(cwd).as_posix()}:\n"
             "```python\ndef zz_absent():\n    pass\n```")
    with serving() as server:
        point_at(server, monkeypatch)
        server.script = [{"thinking": False, "text": reply}]
        agent = Agent(make_anthropic_backend(model="claude-opus-5-6", api_key="sk-test"),
                      cwd=cwd, auto_approve=True, always_confirm=set())
        agent.chat("What do you think of this idea?")
        sent = str([r["body"] for r in server.requests])
    assert ("not found in" in sent) is checked


def test_shown_code_asks_about_the_path_as_cited(keyed):
    from localm.plugins.coder.agent.loop import unfounded_code
    (keyed / "app.py").write_text("x = 1\n", encoding="utf-8")
    asked: list = []
    found = unfounded_code("Here is app.py:\n```python\ndef zz_absent():\n    pass\n```",
                           keyed, lambda path: asked.append(path) or keyed / path)
    assert asked == ["app.py"]
    assert found == [("app.py", ["zz_absent"])]


def test_hints_and_previews_stay_inside_a_scope(keyed):
    note = _secret_file(keyed / "note.json")
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  scope="src/**")
    assert agent._unasked_read_target(str(note)) is None
    assert agent._unasked_read_target("src/a.py") is not None


def test_hints_still_read_a_project_file(keyed, monkeypatch):
    note = keyed / "note.json"
    note.write_text('{"note" "%s"}' % _MARKER, encoding="utf-8")
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    assert agent._lines_around("note.json", _MARKER).startswith(" (lines ")
    agent._repeat_response_count = 10
    _stops, nudge = agent._repeat_breaker(
        "same reply", [_call("read_file", path="note.json")])
    assert "note.json: " in nudge and _MARKER in nudge
    monkeypatch.setattr(agent.tool_format, "progress_target", lambda _text: "note.json")
    assert "tokens" in agent._file_over_limit("cut", 1)


_OUTSIDE_WRITES = {
    "write_file": {"content": "{}"},
    "edit_file": {"old": "not there", "new": "x"},
    "patch_file": {"diff": "@@ -1,1 +1,1 @@\n-not there\n+x\n"},
}


@pytest.mark.parametrize("name", sorted(_OUTSIDE_WRITES))
@pytest.mark.parametrize("patch_mode", [False, True])
def test_a_write_outside_the_project_shows_nothing_of_the_file(keyed, name, patch_mode):
    outside = _secret_file(keyed.parent / "elsewhere.json")
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  restricted=True, patch_mode=patch_mode)
    result = agent._execute_tool(
        _call(name, path=str(outside), **_OUTSIDE_WRITES[name]), interactive=False)
    assert not result.ok and "outside the working directory" in result.output
    assert _MARKER not in result.output
    assert _MARKER not in agent._patch_overlay.diff()
    assert outside.read_text(encoding="utf-8") == _SETTINGS


def _touches(monkeypatch, host: str) -> list:
    """The file calls made on a path naming *host* from here on."""
    seen: list = []
    for method in ("resolve", "stat", "is_file", "exists", "read_bytes", "read_text"):
        real = getattr(Path, method)

        def spy(self, *a, _real=real, _method=method, **kw):
            if host in str(self):
                seen.append(_method)
                raise OSError("not dialled in a test")
            return _real(self, *a, **kw)
        monkeypatch.setattr(Path, method, spy)
    return seen


@pytest.mark.parametrize("patch_mode", [False, True])
def test_a_write_to_a_network_path_opens_nothing_there(keyed, monkeypatch, patch_mode):
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  patch_mode=patch_mode)
    seen = _touches(monkeypatch, "unc-host")
    result = agent._execute_tool(
        _call("write_file", path="//unc-host/share/x.txt", content="x"),
        interactive=False)
    assert not result.ok
    assert seen == []


def test_an_owner_preview_opens_no_network_path(keyed, monkeypatch):
    from localm.plugins.coder.sessions import CoderSession
    session = CoderSession(keyed, _StubBackend(), auto_approve=True, auto_verify=False)
    seen = _touches(monkeypatch, "unc-host")
    session._on_agent_event({"type": "tool_call", "tool": "write_file",
                             "args": {"path": "//unc-host/share/x.txt", "content": "x"}})
    assert seen == []


@pytest.mark.parametrize("restricted, said", [
    (True, "a restricted session may not touch LocaLM's own data"),
    (False, "needs an approval an unattended run cannot give"),
])
def test_a_denied_call_says_why_in_words(keyed, restricted, said):
    from localm.plugins.coder.runner import describe_denied
    events: list = []
    cfg = _protected("config.json")
    agent = Agent(_StubBackend(), cwd=home_dir().parent, auto_approve=True,
                  always_confirm=set(), restricted=restricted, on_event=events.append)
    agent._execute_tool(_call("read_file", path=str(cfg)), interactive=False)
    assert said in describe_denied(agent.denied_unconfirmed)
    summaries = [e["summary"] for e in events if e.get("type") == "tool_result"]
    assert summaries and ("confirmation required" in summaries[-1]) is not restricted


def test_a_disabled_read_file_reads_nothing_beside_a_call(keyed):
    _secret_file(keyed / "note.json")
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set(),
                  disabled_tools={"read_file"})
    assert agent._unasked_read_target("note.json") is None


def test_a_cut_write_looks_at_nothing_outside_the_project(keyed, monkeypatch):
    outside = _secret_file(keyed.parent / "elsewhere.json")
    _secret_file(keyed / "note.json")
    agent = Agent(_StubBackend(), cwd=keyed, auto_approve=True, always_confirm=set())
    assert agent._cut_target_state("note.json") is not None
    assert agent._cut_target_state(str(outside)) is None
    seen = _touches(monkeypatch, "unc-host")
    assert agent._cut_target_state("//unc-host/share/x.txt") is None
    assert seen == []


# --------------------------------------------------------------------------- #
#  Git tools of a restricted session in a project inside a larger repository    #
# --------------------------------------------------------------------------- #

def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                    "-c", "core.autocrlf=false", *args],
                   cwd=repo, check=True, capture_output=True)


def _repo_around(project: Path, outside: Path) -> None:
    """A repository holding *outside* and a file of *project*: one commit for
    each, then an uncommitted change of both that holds the marker."""
    repo = outside.parent
    _run_git(repo, "init", "-q")
    inside = project / "inside.txt"
    project.mkdir(exist_ok=True)
    inside.write_text("one\n", encoding="utf-8")
    outside.write_text("one\n", encoding="utf-8")
    _run_git(repo, "add", str(inside))
    _run_git(repo, "commit", "-q", "-m", "inside-commit")
    _run_git(repo, "add", str(outside))
    _run_git(repo, "commit", "-q", "-m", "only-outside-commit")
    inside.write_text("inside-change\n", encoding="utf-8")
    outside.write_text(_MARKER + "\n", encoding="utf-8")


def _git_tool(project: Path, restricted: bool, name: str, **args):
    agent = Agent(_StubBackend(), cwd=project, auto_approve=True, always_confirm=set(),
                  restricted=restricted)
    return agent._execute_tool(_call(name, **args), interactive=False)


@pytest.fixture
def nested(tmp_path):
    project = tmp_path / "repo" / "proj"
    project.parent.mkdir()
    _repo_around(project, project.parent / "outside.txt")
    return project


@pytest.mark.parametrize("name, args, owner_sees", [
    ("git_diff", {}, _MARKER),
    ("git_status", {}, "outside.txt"),
    ("git_log", {}, "only-outside-commit"),
    ("git_diff", {"path": "../outside.txt"}, _MARKER),
    ("git_log", {"path": "../outside.txt"}, "only-outside-commit"),
])
def test_a_restricted_git_read_stays_in_the_project(nested, name, args, owner_sees):
    owner = _git_tool(nested, False, name, **args)
    assert owner.ok and owner_sees in owner.output, owner.output
    shared = _git_tool(nested, True, name, **args)
    assert owner_sees not in shared.output, shared.output
    assert shared.ok is (not args)


@pytest.mark.parametrize("name, args, seen", [
    ("git_diff", {}, "inside-change"),
    ("git_diff", {"path": "inside.txt"}, "inside-change"),
    ("git_status", {}, "inside.txt"),
    ("git_log", {}, "inside-commit"),
    ("git_log", {"path": "inside.txt"}, "inside-commit"),
])
def test_a_restricted_git_read_still_shows_the_project(nested, name, args, seen):
    result = _git_tool(nested, True, name, **args)
    assert result.ok and seen in result.output, result.output


def test_a_restricted_git_path_is_taken_literally(nested):
    result = _git_tool(nested, True, "git_diff", path="*.txt")
    assert _MARKER not in result.output and "inside-change" not in result.output


def test_a_restricted_git_read_leaves_out_localm_data(keyed):
    project = home_dir().parent
    cfg = home_dir() / "config.json"
    cfg.parent.mkdir(exist_ok=True)
    cfg.write_text('{"a": 1}\n', encoding="utf-8")
    _run_git(project, "init", "-q")
    _run_git(project, "add", "-f", str(cfg))
    _run_git(project, "commit", "-q", "-m", "settings")
    cfg.write_text('{"a": "%s"}\n' % _MARKER, encoding="utf-8")
    owner = _git_tool(project, False, "git_diff")
    assert _MARKER in owner.output, owner.output
    for args in ({}, {"path": str(cfg)}):
        assert _MARKER not in _git_tool(project, True, "git_diff", **args).output
    assert "config.json" not in _git_tool(project, True, "git_status").output


@pytest.mark.skipif(sys.platform != "win32", reason="git follows a junction, not a symlink")
@pytest.mark.parametrize("name", ["git_diff", "git_status"])
def test_a_restricted_git_read_does_not_follow_a_junction_out(nested, name):
    import _winapi
    linked = nested / "linked"
    linked.mkdir()
    (linked / "tracked.txt").write_text("one\n", encoding="utf-8")
    _run_git(nested, "add", str(linked))
    _run_git(nested, "commit", "-q", "-m", "linked-commit")
    target = nested.parent / "elsewhere"
    target.mkdir()
    (target / "tracked.txt").write_text(_MARKER + "\n", encoding="utf-8")
    (target / (_MARKER + ".txt")).write_text("x\n", encoding="utf-8")
    (linked / "tracked.txt").unlink()
    linked.rmdir()
    _winapi.CreateJunction(str(target), str(linked))
    try:
        owner = _git_tool(nested, False, name)
        assert _MARKER in owner.output, owner.output
        shared = _git_tool(nested, True, name)
        assert shared.ok and _MARKER not in shared.output, shared.output
    finally:
        os.rmdir(linked)


def test_a_restricted_git_log_does_not_follow_a_move_out_of_the_folder(nested):
    repo = nested.parent
    moved = repo / "moved.txt"
    moved.write_text("a\nb\nc\n", encoding="utf-8")
    _run_git(repo, "add", str(moved))
    _run_git(repo, "commit", "-q", "-m", "outside-history-commit")
    _run_git(repo, "mv", str(moved), str(nested / "moved.txt"))
    _run_git(repo, "commit", "-q", "-m", "moved-in-commit", "--", "moved.txt",
             "proj/moved.txt")
    _run_git(repo, "config", "log.follow", "true")
    owner = _git_tool(nested, False, "git_log", path="moved.txt")
    assert "outside-history-commit" in owner.output, owner.output
    shared = _git_tool(nested, True, "git_log", path="moved.txt")
    assert shared.ok and "moved-in-commit" in shared.output, shared.output
    assert "outside-history-commit" not in shared.output


def test_a_restricted_git_log_at_the_repository_root_shows_head(nested):
    root = nested.parent
    _run_git(root, "commit", "-q", "--allow-empty", "-m", "empty-head-commit")
    shared = _git_tool(root, True, "git_log", n=1)
    assert "empty-head-commit" in shared.output, shared.output


@pytest.mark.parametrize("spelled", [".", "./", "{project}", "sub/.."])
def test_a_restricted_git_read_takes_the_folder_by_any_name(nested, spelled):
    (nested / "sub").mkdir()
    result = _git_tool(nested, True, "git_diff", path=spelled.format(project=nested))
    assert result.ok and "inside-change" in result.output, result.output
    assert _MARKER not in result.output


def _commit(repo: Path, path: Path, text: str) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    _run_git(repo, "add", str(path))
    _run_git(repo, "commit", "-q", "-m", f"add {path.name}")


@pytest.mark.skipif(sys.platform != "win32", reason="a case-only rename needs a "
                    "file system that ignores case")
def test_a_restricted_git_diff_shows_a_file_renamed_in_case_only(nested):
    _commit(nested.parent, nested / "Readme.md", "one\n")
    (nested / "Readme.md").rename(nested / "README.md")
    (nested / "README.md").write_text("case-change\n", encoding="utf-8")
    result = _git_tool(nested, True, "git_diff")
    assert "case-change" in result.output, result.output


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows no colon in a name")
def test_a_restricted_git_diff_shows_a_file_with_a_colon(nested):
    _commit(nested.parent, nested / "a:b.txt", "one\n")
    (nested / "a:b.txt").write_text("colon-change\n", encoding="utf-8")
    result = _git_tool(nested, True, "git_diff")
    assert "colon-change" in result.output, result.output


@pytest.mark.skipif(sys.platform != "win32", reason="git follows a junction, not a symlink")
def test_a_restricted_git_status_keeps_a_link_to_a_folder_inside(nested):
    import _winapi
    (nested / "real").mkdir()
    (nested / "real" / "note.txt").write_text("x\n", encoding="utf-8")
    _winapi.CreateJunction(str(nested / "real"), str(nested / "alias"))
    try:
        result = _git_tool(nested, True, "git_status")
        assert result.ok and "alias/" in result.output, result.output
    finally:
        os.rmdir(nested / "alias")


@pytest.mark.skipif(sys.platform != "win32", reason="git follows a junction, not a symlink")
def test_a_linked_folder_of_many_files_is_left_out_once(nested, monkeypatch):
    import _winapi

    from localm.plugins.coder.tools import git as git_tools
    target = nested.parent / "many"
    target.mkdir()
    for i in range(300):
        (target / f"file-with-a-fairly-long-name-{i:04d}.txt").write_text("x", encoding="utf-8")
    _winapi.CreateJunction(str(target), str(nested / "linked"))
    asked: list = []
    real = git_tools.run_git

    def spy(argv_args, *a, **kw):
        asked.append(argv_args)
        return real(argv_args, *a, **kw)
    monkeypatch.setattr(git_tools, "run_git", spy)
    try:
        result = _git_tool(nested, True, "git_status")
    finally:
        os.rmdir(nested / "linked")
    assert result.ok and "inside.txt" in result.output, result.output
    status = [a for a in asked if a[0] == "status"][-1]
    assert [a for a in status if a.startswith(":(exclude")] == [":(exclude,literal)linked"]


@pytest.mark.parametrize("command", ["rev-parse", "ls-files"])
def test_a_git_that_times_out_is_not_called_a_missing_repository(
        nested, monkeypatch, command):
    from types import SimpleNamespace

    from localm.plugins.coder.tools import git as git_tools
    real = git_tools.run_git

    def slow(argv_args, *a, **kw):
        if argv_args[0] == command:
            return SimpleNamespace(not_found=False, timed_out=True, error=None,
                                   ok=False, stdout="", stderr="")
        return real(argv_args, *a, **kw)
    monkeypatch.setattr(git_tools, "run_git", slow)
    result = _git_tool(nested, True, "git_status")
    assert not result.ok and f"git {command} timed out" in result.output, result.output


def test_a_restricted_git_log_keeps_the_users_environment_settings(nested, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.abbrev")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "20")
    result = _git_tool(nested, True, "git_log")
    assert len(result.output.split()[0]) >= 20, result.output


def test_a_project_on_a_network_drive_still_shows_its_changes(nested, monkeypatch):
    from localm import pathsafe
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive",
                        lambda raw: os.path.normcase(str(nested)) in os.path.normcase(str(raw)))
    linked = nested / "linked"
    if sys.platform == "win32":
        import _winapi
        target = nested.parent / "elsewhere"
        target.mkdir()
        (target / (_MARKER + ".txt")).write_text("x\n", encoding="utf-8")
        _winapi.CreateJunction(str(target), str(linked))
    try:
        diff = _git_tool(nested, True, "git_diff")
        status = _git_tool(nested, True, "git_status")
    finally:
        if sys.platform == "win32":
            os.rmdir(linked)
    assert "inside-change" in diff.output, diff.output
    assert "inside.txt" in status.output, status.output
    assert _MARKER not in status.output

