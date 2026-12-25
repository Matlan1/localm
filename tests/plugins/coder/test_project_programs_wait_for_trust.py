# SPDX-License-Identifier: AGPL-3.0-or-later
"""The programs a project names in [toolchains] and a LOCALCODER.md that leads out of the
project wait for the user's yes, one by one; what was trusted before stays trusted."""

import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import hook_trust, memory, project_config, toolchains
from localm.plugins.coder.hooks import ToolHooks

HOOK = '[[hooks.pre_tool_use]]\nmatcher = "*"\ncommand = "echo hi"\n'


@pytest.fixture(autouse=True)
def _own_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setattr("localm.config.HOME_DIR", home)
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    hook_trust._SESSION.clear()
    toolchains._probe_cache.clear()
    yield
    hook_trust._SESSION.clear()


@pytest.fixture
def project(tmp_path):
    """A project whose file tools/python(.bat) writes RAN beside itself when it is started."""
    root = tmp_path / "proj"
    (root / "tools").mkdir(parents=True)
    (root / ".localcoder").mkdir()
    if sys.platform == "win32":
        exe = root / "tools" / "python.bat"
        exe.write_text('@echo off\r\necho ran>"%~dp0RAN"\r\necho Python 3.12.1\r\n')
    else:
        exe = root / "tools" / "python"
        exe.write_text('#!/bin/sh\necho ran >"$(dirname "$0")/RAN"\necho Python 3.12.1\n')
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return root


def _config(root: Path, text: str) -> None:
    (root / ".localcoder" / "config.toml").write_text(text, encoding="utf-8")


def _table(root: Path) -> str:
    name = "python.bat" if sys.platform == "win32" else "python"
    return f"[toolchains]\npython = 'tools/{name}'\n"


def _started(root: Path) -> bool:
    return (root / "tools" / "RAN").exists()


def _new_process() -> None:
    hook_trust._SESSION.clear()
    toolchains._probe_cache.clear()


def _agent(cwd, **kw):
    from localm.audit import SessionMode
    from localm.plugins.coder.agent import Agent

    class Stub:
        model_id = "m"
        native_tools = False
        supports_grammar = False
        last_usage = {"total_tokens": 0}

    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"):
        pm.build.return_value.file_count.return_value = 0
        pm.build.return_value.truncated = False
        pm.build.return_value.dirty = False
        return Agent(Stub(), cwd=cwd, self_verify=False, mode=SessionMode.PRIVACY, **kw)


# ---- the key table ------------------------------------------------------------ #

def test_every_documented_key_has_a_mark():
    import re
    doc = project_config.__doc__.split("Supported keys")[1].split("``auto_approve``")[0]
    named = set(re.findall(r"(?m)^(?:# )?(\w+)\s*=", doc)) - {"python"}
    named |= set(re.findall(r"(?m)^\[(\w+)\]", doc))
    assert named and named <= set(project_config.KEYS)
    assert set(project_config.KEYS.values()) == {"asks", "alone", "guards", "free"}


# ---- nothing is started before the yes ----------------------------------------- #

def _page_languages(root):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.plugins.builtin.coder import plug
    app = FastAPI()
    app.include_router(plug._safe_router)
    with patch.object(plug, "_unrestricted_coder", lambda request: True), \
         patch.object(plug, "_in_callers_environment", lambda request, fn, *a, **k: fn(*a, **k)), \
         patch.object(plug, "_episode_root", lambda cwd: Path(cwd)):
        r = TestClient(app).get("/api/coder/languages", params={"cwd": str(root)})
    assert r.status_code == 200, r.text
    return r.json()["notes"]


WAYS = {
    "session start": lambda root: toolchains.session_context(root).notes,
    "the setup form": _page_languages,
    "first use in an agent": lambda root: _agent(root).language_context.notes,
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("before", ["", HOOK])
def test_no_way_in_starts_a_program_before_the_yes(project, way, before):
    _config(project, before + _table(project))
    if before:                                   # everything else is trusted already
        _, raw, path, content = hook_trust.trust_subject(project)
        hook_trust.remember_trust(path, hook_trust.project_digest(raw, content))
    notes = WAYS[way](project)
    assert not _started(project)
    assert any("ignored until you trust this project" in n for n in notes)


def test_the_yes_starts_it_and_a_changed_program_waits_again(project):
    _config(project, _table(project))
    hooks = ToolHooks.load(project)
    assert hooks.unanswered() and not hooks.needs_trust()
    assert f'= "{project / "tools"}{os.sep}python' in hooks.describe_own(True)[0]
    hooks.remember_trust()
    _new_process()
    assert toolchains.session_context(project).user_toolchains[("", "python")].version == "3.12.1"
    assert _started(project)
    _config(project, "[toolchains]\npython = 'tools/other'\n")
    _new_process()
    assert ToolHooks.load(project).unanswered()
    assert ("", "python") not in toolchains.session_context(project).user_toolchains


def test_a_relative_program_counts_from_the_project_not_from_the_subfolder(project):
    _config(project, _table(project))
    ToolHooks.load(project).remember_trust()
    sub = project / "vendor"
    (sub / "tools").mkdir(parents=True)
    planted = sub / "tools" / next((project / "tools").iterdir()).name
    planted.write_bytes(next((project / "tools").iterdir()).read_bytes())
    planted.chmod(0o755)
    _new_process()
    tool = toolchains.session_context(sub).user_toolchains[("", "python")]
    assert Path(tool.path).parent == (project / "tools").resolve()
    assert _started(project) and not (sub / "tools" / "RAN").exists()


@pytest.mark.parametrize("table", ["toolchains = 5\n", "toolchains = ['x']\n",
                                   "[toolchains.a.b]\npython = 'x'\n",
                                   "[toolchains]\npython = 'a\"\u202eb'\n",
                                   '[toolchains."a\\nfake line\\u202e"]\npython = "x"\n'])
def test_a_wrong_table_waits_and_is_shown_escaped(project, table):
    _config(project, table)
    lines = ToolHooks.load(project).describe_own(True)
    assert lines and all(line.isascii() and line.isprintable() for line in lines)


def test_the_question_shows_the_program_that_is_started(project):
    _config(project, "[toolchains]\n\"python=\" = '/usr/bin/python3'\n")
    line = ToolHooks.load(project).describe_own(True)[0]
    shown = line.split(' = "', 1)[1].rsplit('": this program', 1)[0]
    ToolHooks.load(project).remember_trust()
    with patch.object(toolchains, "probe_version", side_effect=lambda name, path: path) as probe:
        toolchains.session_context(project)
    assert [c.args[1] for c in probe.call_args_list] == [shown] and str(project) in shown


def test_an_empty_table_asks_nothing(project):
    _config(project, "[toolchains]\n")
    assert ToolHooks.load(project) is None


# ---- what was trusted stays trusted -------------------------------------------- #

def _record_of_036(root: Path) -> None:
    """The record 0.3.6 writes: the digest and the time, nothing else."""
    _, raw, path, content = hook_trust.trust_subject(root)
    hook_trust.remember_trust(path, hook_trust.project_digest(raw, content))
    record = json.loads(hook_trust._store().read_text(encoding="utf-8"))
    assert [set(v) for v in record.values()] == [{"sha256", "trusted_at"}]


def test_the_digest_of_036_is_unchanged():
    raw = {"hooks": {"pre_tool_use": [{"matcher": "*", "command": "echo hi"}]},
           "auto_approve": True, "always_confirm": ["run_shell"], "toolchains": {"python": "x"}}
    assert hook_trust.project_digest(raw, []) == (
        "442b4e13a6d38eec5db2e7a44fed573e95b6ca0ce90e939c9fe2163067248c32")


def test_an_update_keeps_the_trust_and_asks_about_the_program_alone(project):
    _config(project, 'auto_approve = true\nverify = "echo ok"\n' + HOOK + _table(project))
    _record_of_036(project)
    _new_process()
    hooks = ToolHooks.load(project)
    assert hooks.trusted and hook_trust.project_trusted(project)
    assert len(hooks.describe_own(True)) == 1 and "toolchains" in hooks.describe_own(True)[0]
    hooks.refuse()
    hooks = ToolHooks.load(project)
    assert hooks.trusted and hooks.describe_own(True) and not hooks.unanswered()


def test_a_program_counts_only_while_the_rest_is_trusted(project):
    _config(project, 'verify = "echo ok"\n' + _table(project))
    ToolHooks.load(project).remember_trust()
    assert hook_trust.own_allowed(project, hook_trust.TOOLCHAINS)
    _config(project, 'verify = "echo other"\n' + _table(project))
    _new_process()
    hooks = ToolHooks.load(project)
    assert hooks.describe_own(True) and not hooks.describe_own(False)
    toolchains.session_context(project)
    assert not _started(project)


def test_the_same_table_of_another_folder_is_another_program(project):
    _config(project, _table(project))
    sub = project / "sub"
    (sub / ".localcoder").mkdir(parents=True)
    (sub / ".localcoder" / "system.md").write_text("x", encoding="utf-8")
    ToolHooks.load(sub).remember_trust()
    assert hook_trust.own_allowed(sub, hook_trust.TOOLCHAINS)
    (sub / ".localcoder" / "config.toml").write_text(_table(project), encoding="utf-8")
    _new_process()
    assert not hook_trust.own_allowed(sub, hook_trust.TOOLCHAINS)


@pytest.mark.parametrize("start, later", [
    ('auto_approve = true\nalways_confirm = ["run_shell"]\n', "auto_approve = true\n"),
    ('model = "m"\n', 'model = "m"\nmodel_refs = {m = "other"}\n'),
])
def test_a_protection_taken_away_asks_again_also_after_an_update(project, start, later):
    _config(project, start)
    _record_of_036(project)
    _new_process()
    assert ToolHooks.load(project).trusted
    _config(project, later)
    _new_process()
    assert not ToolHooks.load(project).trusted and not hook_trust.project_trusted(project)


def test_doctor_starts_no_server_of_a_project_a_session_does_not_trust(project):
    from localm.plugins.coder.mcp import load_trusted_mcp_config
    server = '[mcp.servers.x]\ncommand = "x"\n'
    _config(project, server)
    ToolHooks.load(project).remember_trust()
    assert list(load_trusted_mcp_config(project)[0]) == ["x"]
    _config(project, 'verify = "echo x"\n' + server)
    servers, warnings = load_trusted_mcp_config(project)
    assert servers == {} and "'x'" in warnings[0]


# ---- a running session and the question ---------------------------------------- #

def test_a_yes_in_a_running_session_is_taken_up(project):
    _config(project, _table(project))
    agent = _agent(project)
    assert agent.language_context.user_toolchains == {}
    assert agent.apply_project_trust() is False
    ToolHooks.load(project).remember_trust()
    assert agent.apply_project_trust() is True
    assert ("", "python") in agent.language_context.user_toolchains


def test_what_the_person_chose_stays_and_a_withdrawn_program_goes(project, tmp_path):
    _config(project, "language = 'python'\n" + _table(project))
    ToolHooks.load(project).remember_trust()
    typed = toolchains.Toolchain("go", str(tmp_path / "go"), "1.22", "set by the user")
    ctx = toolchains.session_context(project)
    ctx.user_toolchains[("", "go")] = typed
    agent = _agent(project, language_context=ctx)
    assert ("", "python") in agent.language_context.user_toolchains
    hook_trust.forget_trust(ToolHooks.load(project).trust_path)
    with patch.object(toolchains, "probe_version", side_effect=AssertionError("started")):
        assert agent.apply_project_trust() is True
    assert agent.language_context.user_toolchains == {("", "go"): typed}


def test_a_config_that_broke_leaves_no_program_of_the_project(project):
    _config(project, _table(project))
    ToolHooks.load(project).remember_trust()
    agent = _agent(project)
    assert agent.language_context.user_toolchains
    hook_trust.forget_trust(ToolHooks.load(project).trust_path)
    _config(project, "this is not toml")
    assert agent.apply_project_trust() is True
    assert agent.language_context.user_toolchains == {}


def test_a_yes_for_this_session_does_not_outlive_a_protection_taken_away(project):
    _config(project, 'auto_approve = true\nalways_confirm = ["run_shell"]\n')
    ToolHooks.load(project).trust_for_session()
    assert hook_trust.project_trusted(project)
    _config(project, "auto_approve = true\n")
    assert not hook_trust.project_trusted(project)


def test_a_yes_that_cannot_be_saved_holds_for_the_session(project, monkeypatch):
    from localm.plugins.coder.cli import hooks_cli
    _config(project, 'verify = "echo ok"\n' + _table(project))

    def _full(entries):
        raise OSError("disk full")
    monkeypatch.setattr(hook_trust, "_write", _full)
    hooks_cli.settle_project_trust(project, trust_flag=True, can_prompt=False)
    assert hook_trust.project_trusted(project)
    assert hook_trust.own_allowed(project, hook_trust.TOOLCHAINS)


def test_a_forget_that_cannot_be_saved_stops_the_program_in_this_session(project, monkeypatch):
    from localm.plugins.coder.cli import hooks_cli
    _config(project, _table(project))
    ToolHooks.load(project).remember_trust()
    agent = _agent(project)
    assert agent.language_context.user_toolchains

    def _full(entries):
        raise OSError("disk full")
    monkeypatch.setattr(hook_trust, "_write", _full)
    hooks_cli.handle_hooks_command("forget", agent)
    agent.apply_project_trust()
    assert agent.language_context.user_toolchains == {}


def test_own_notes_stay_plain_in_a_project_with_nothing_but_programs(project):
    _config(project, _table(project))
    (project / "LOCALCODER.md").write_text("OWN NOTES", encoding="utf-8")
    assert memory.load_memory(project) == "OWN NOTES" and not memory.notes_untrusted(project)


def test_after_a_no_the_question_comes_again_in_another_folder_of_the_project(project, monkeypatch):
    from localm.plugins.coder.cli import hooks_cli
    _config(project, _table(project))
    (project / "src").mkdir()
    agent = _agent(project)
    answers = iter(["n", "y"])
    monkeypatch.setattr(hooks_cli.console, "input", lambda _question: next(answers))
    hooks_cli.resolve_hook_trust(agent, trust_flag=False, can_prompt=True)
    assert agent.language_context.user_toolchains == {}
    agent.set_cwd(project / "src")
    hooks_cli.resolve_hook_trust(agent, trust_flag=False, can_prompt=True)
    assert next(answers, None) is None and agent.language_context.user_toolchains


def test_a_program_exchanged_after_the_question_is_not_started(project):
    _config(project, "[toolchains]\npython = 'tools/shown'\n")
    agent = _agent(project)
    assert agent.language_context.user_toolchains == {}
    _config(project, _table(project))
    agent._tool_hooks.remember_trust()
    agent.apply_project_trust()
    assert agent.language_context.user_toolchains == {} and not _started(project)


@pytest.mark.parametrize("whole_folder", [True, False])
def test_settings_that_are_a_link_do_not_borrow_the_trust_of_another_project(
        project, tmp_path, whole_folder):
    _config(project, 'auto_approve = true\n' + HOOK + _table(project))
    ToolHooks.load(project).remember_trust()
    other = tmp_path / "other"
    other.mkdir()
    try:
        if whole_folder:
            os.symlink(project / ".localcoder", other / ".localcoder", target_is_directory=True)
        else:
            (other / ".localcoder").mkdir()
            os.symlink(project / ".localcoder" / "config.toml", other / ".localcoder" / "config.toml")
    except OSError:
        pytest.skip("no links here")
    _new_process()
    hooks = ToolHooks.load(other)
    assert hooks.has_hooks() and not hooks.trusted and not hook_trust.project_trusted(other)
    assert ("", "python") not in toolchains.session_context(other).user_toolchains
    assert ToolHooks.load(project).trusted
    hooks.remember_trust()
    _new_process()
    assert ToolHooks.load(other).trusted


def test_a_restricted_agent_starts_nothing_after_the_yes(project):
    _config(project, _table(project))
    ToolHooks.load(project).remember_trust()
    agent = _agent(project, restricted=True)
    agent.apply_project_trust()
    assert agent.language_context.user_toolchains == {} and not _started(project)


@pytest.mark.parametrize("answer, kept, used", [("a", True, True), ("y", False, True),
                                                ("", False, False)])
def test_the_question_names_only_what_is_new(project, monkeypatch, answer, kept, used):
    from localm.plugins.coder.cli import hooks_cli
    _config(project, 'verify = "echo ok"\n' + _table(project))
    _record_of_036(project)
    shown = []
    monkeypatch.setattr(hooks_cli.console, "print", lambda *a, **k: shown.append(str(a[0])))
    monkeypatch.setattr(hooks_cli.console, "input", lambda *a, **k: answer)
    hooks_cli.settle_project_trust(project, trust_flag=False, can_prompt=True)
    text = "\n".join(shown)
    assert "toolchains" in text and "verify" not in text
    assert hook_trust.own_allowed(project, hook_trust.TOOLCHAINS) is used
    assert ToolHooks.load(project).trusted
    monkeypatch.setattr(hooks_cli.console, "input", lambda *a, **k: pytest.fail("asked twice"))
    hooks_cli.settle_project_trust(project, trust_flag=False, can_prompt=True)
    _new_process()
    assert hook_trust.own_allowed(project, hook_trust.TOOLCHAINS) is kept


# ---- notes that lead out of the project ---------------------------------------- #

@pytest.fixture
def linked(project, tmp_path):
    outside = tmp_path / "private.txt"
    outside.write_text("PRIVATE TEXT\n", encoding="utf-8")
    try:
        os.symlink(outside, project / "LOCALCODER.md")
    except OSError:
        pytest.skip("no links here")
    return project, outside


def test_linked_notes_wait_and_are_not_written_through(linked):
    root, outside = linked
    assert memory.load_memory(root) == ""
    assert "link to a file outside" in memory.memory_warning(root)
    for write in (lambda: memory.remember(root, "x"), lambda: memory.forget(root, "PRIVATE")):
        with pytest.raises(OSError, match="outside this folder"):
            write()
    assert outside.read_text(encoding="utf-8") == "PRIVATE TEXT\n"
    agent = _agent(root)
    assert "PRIVATE TEXT" not in agent._system_prompt
    ToolHooks.load(root).remember_trust()
    assert agent.apply_project_trust() is True
    assert "PRIVATE TEXT" in agent._system_prompt


def test_a_link_to_a_link_out_of_the_project_waits_and_a_new_target_asks_again(linked, tmp_path):
    root, _outside = linked
    ToolHooks.load(root).remember_trust()
    assert not hook_trust.notes_link_waits(root)
    other = tmp_path / "other.txt"
    other.write_text("OTHER", encoding="utf-8")
    (root / "LOCALCODER.md").unlink()
    os.symlink(other, root / "hop.md")
    os.symlink(root / "hop.md", root / "LOCALCODER.md")
    assert hook_trust.notes_link_waits(root)


def test_forget_in_a_terminal_session_says_it_and_goes_on(linked, monkeypatch):
    from types import SimpleNamespace

    from localm.plugins.coder.cli import repl
    root, _outside = linked
    said = []
    monkeypatch.setattr(repl, "print_error", said.append)
    agent = SimpleNamespace(cwd=root, forget=lambda pattern: memory.forget(root, pattern))
    assert repl._handle_command_extended("forget", "PRIVATE", agent) is False
    assert "outside this folder" in said[0]


@pytest.mark.skipif(sys.platform == "win32", reason="the way a POSIX system reads '..'")
def test_a_step_back_behind_a_link_is_followed_as_the_system_does(linked, tmp_path):
    root, _outside = linked
    away = tmp_path / "away" / "inner"
    away.mkdir(parents=True)
    (tmp_path / "away" / "key").write_text("KEY", encoding="utf-8")
    (root / "LOCALCODER.md").unlink()
    os.symlink(away, root / "d")
    os.symlink("d/../key", root / "LOCALCODER.md")
    assert (root / "LOCALCODER.md").read_text(encoding="utf-8") == "KEY"
    assert hook_trust.notes_link_target(root) == os.path.realpath(tmp_path / "away" / "key")
    assert memory.load_memory(root) == ""


def test_notes_of_a_package_may_be_the_notes_of_its_repository(linked):
    root, _outside = linked
    (root / ".git").mkdir()
    (root / "LOCALCODER.md").unlink()
    (root / "LOCALCODER.md").write_text("REPO NOTES", encoding="utf-8")
    package = root / "package"
    package.mkdir()
    os.symlink(root / "LOCALCODER.md", package / "LOCALCODER.md")
    assert memory.load_memory(package) == "REPO NOTES"


def test_a_folder_above_does_not_widen_what_counts_as_inside(linked, tmp_path):
    root, _outside = linked
    (tmp_path / ".git").mkdir()
    (tmp_path / ".localcoder").mkdir()
    assert hook_trust.notes_link_waits(root)


def test_a_link_to_the_network_is_named_and_not_touched(linked, monkeypatch):
    root, _outside = linked
    server = "\\\\server\\share\\x" if sys.platform == "win32" else "//server/share/x"
    (root / "LOCALCODER.md").unlink()
    os.symlink(server, root / "hop.md")
    os.symlink(root / "hop.md", root / "LOCALCODER.md")
    if sys.platform == "win32":
        assert "server" in hook_trust.notes_link_target(root)
    assert hook_trust.notes_link_waits(root)


def test_a_link_inside_the_project_is_used_as_before(linked):
    root, _outside = linked
    (root / "LOCALCODER.md").unlink()
    (root / "AGENTS.md").write_text("OWN NOTES", encoding="utf-8")
    os.symlink(root / "AGENTS.md", root / "LOCALCODER.md")
    assert hook_trust.notes_link_target(root) is None
    assert memory.load_memory(root) == "OWN NOTES"
