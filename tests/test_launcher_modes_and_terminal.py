# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Tk launcher reads the session modes from config.json, the one place
every surface reads them from, writes them back there, and says when that write
failed. On POSIX the terminal modes open a terminal window to run in."""

from __future__ import annotations

import importlib.machinery
import importlib.util
from pathlib import Path

import pytest

from tests._tk_root import build_tk_root, collect_tk_garbage  # noqa: F401

_LAUNCHER = Path(__file__).resolve().parents[1] / "launcher.pyw"


def _load():
    loader = importlib.machinery.SourceFileLoader("localm_launcher_modes", str(_LAUNCHER))
    spec = importlib.util.spec_from_file_location("localm_launcher_modes", _LAUNCHER,
                                                  loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def mod():
    return _load()


def _set_config(**values):
    from localm.config import update_config

    def _mutate(cfg):
        cfg.update(values)
    update_config(_mutate)


def _app(mod, monkeypatch, tmp_path, saved=None):
    settings = tmp_path / "launcher.json"
    if saved is not None:
        import json
        settings.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(mod, "SETTINGS_FILE", settings)
    monkeypatch.setattr(mod.Launcher, "_refresh_models", lambda self, sync=True: None)
    app = build_tk_root(mod.Launcher)
    app.withdraw()
    return app


# --------------------------------------------------------------------------- #
#  Session modes                                                               #
# --------------------------------------------------------------------------- #

def test_config_privacy_modes_reads_config_json(mod):
    _set_config(mode="full", chat_mode="log", coder_mode=None)
    assert mod.config_privacy_modes() == ("full", "log", mod.USE_GLOBAL)


def test_an_invalid_config_mode_reads_as_privacy(mod):
    _set_config(mode="bogus", chat_mode="nope", coder_mode="full")
    assert mod.config_privacy_modes() == ("privacy", mod.USE_GLOBAL, "full")


def test_the_dropdowns_start_from_config_not_launcher_json(mod, monkeypatch, tmp_path):
    _set_config(mode="full", chat_mode=None, coder_mode="log")
    app = _app(mod, monkeypatch, tmp_path,
               saved={"privacy_global": "privacy", "privacy_chat": "privacy",
                      "privacy_coder": "privacy"})
    try:
        assert app.privacy_global.get() == "full"
        assert app.privacy_chat.get() == mod.USE_GLOBAL
        assert app.privacy_coder.get() == "log"
    finally:
        app.destroy()


def _launch_capture(mod, monkeypatch, app, *, mode="gui"):
    calls = []
    monkeypatch.setattr(mod, "_spawn_detached",
                        lambda cmd, **kw: calls.append((cmd, kw)))
    monkeypatch.setattr(app, "after", lambda *a, **k: None)
    app.mode.set(mode)
    app.model.set(mod.NO_MODEL_LABEL if mode == "gui" else "m")
    app._launch()
    assert calls, app._status_full
    return calls[-1]


@pytest.mark.parametrize("mode", ["gui", "serve"])
def test_a_launched_server_counts_as_not_typed(mod, monkeypatch, tmp_path, mode):
    app = _app(mod, monkeypatch, tmp_path)
    try:
        _, kwargs = _launch_capture(mod, monkeypatch, app, mode=mode)
    finally:
        app.destroy()
    assert kwargs["env"]["LOCALM_NOT_TYPED"] == "1"


def test_a_launch_keeps_the_mode_in_config(mod, monkeypatch, tmp_path):
    _set_config(mode="full")
    app = _app(mod, monkeypatch, tmp_path)
    try:
        cmd, _ = _launch_capture(mod, monkeypatch, app)
    finally:
        app.destroy()
    assert "--mode" not in cmd
    from localm.config import load_config
    assert load_config().get("mode") == "full"


def _stored_keys() -> dict:
    import json

    from localm.config import CONFIG_FILE
    if not CONFIG_FILE.exists():
        return {}
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("launch", ["gui", "coder"])
def test_a_fresh_config_shows_the_coder_default_and_a_launch_chooses_nothing(
        mod, monkeypatch, tmp_path, launch):
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    app = _app(mod, monkeypatch, tmp_path)
    try:
        shown = (app.privacy_global.get(), app.privacy_chat.get(),
                 app.privacy_coder.get())
        cmd, kw = _launch_capture(mod, monkeypatch, app, mode=launch)
    finally:
        app.destroy()
    assert shown == ("privacy", mod.USE_GLOBAL, "full")
    assert "--mode" not in cmd
    assert "LOCALM_MODE" not in kw["env"]
    stored = _stored_keys()
    assert not {"mode", "chat_mode", "coder_mode"} & set(stored), stored
    from localm.audit import SessionMode, effective_mode
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    assert effective_mode("coder") == SessionMode.FULL
    assert effective_mode("chat") == SessionMode.PRIVACY


def test_only_the_picked_privacy_boxes_are_written(mod, monkeypatch, tmp_path):
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app.privacy_chat.set("log")
        app._pick_privacy("chat_mode")
        _launch_capture(mod, monkeypatch, app, mode="gui")
    finally:
        app.destroy()
    stored = _stored_keys()
    assert stored.get("chat_mode") == "log"
    assert "mode" not in stored and "coder_mode" not in stored, stored


def test_a_picked_global_privacy_is_kept_and_the_coder_follows_it(
        mod, monkeypatch, tmp_path):
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app.privacy_global.set("privacy")
        app._pick_privacy("mode")
        coder_box = app.privacy_coder.get()
        cmd, _ = _launch_capture(mod, monkeypatch, app, mode="coder")
    finally:
        app.destroy()
    assert coder_box == mod.USE_GLOBAL
    assert "--mode" not in cmd
    assert _stored_keys().get("mode") == "privacy"
    from localm.audit import SessionMode, effective_mode
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    assert effective_mode("coder") == SessionMode.PRIVACY


def test_a_use_global_coder_pick_keeps_the_global_mode_shown(mod, monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app.privacy_coder.set(mod.USE_GLOBAL)
        app._pick_privacy("coder_mode")
        shown = app.privacy_global.get()
        _launch_capture(mod, monkeypatch, app, mode="gui")
    finally:
        app.destroy()
    assert _stored_keys().get("mode") == shown == "privacy"
    from localm.audit import SessionMode, effective_mode
    assert effective_mode("coder") == SessionMode.PRIVACY


def test_a_coder_launch_resolves_like_localm_coder_so_a_project_pin_wins(
        mod, monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    proj = tmp_path / "proj"
    (proj / ".localcoder").mkdir(parents=True)
    (proj / ".localcoder" / "config.toml").write_text('mode = "privacy"\n',
                                                      encoding="utf-8")
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app.privacy_coder.set("full")
        app._pick_privacy("coder_mode")
        app.coder_dir.set(str(proj))
        cmd, _ = _launch_capture(mod, monkeypatch, app, mode="coder")
    finally:
        app.destroy()
    assert "--mode" not in cmd
    assert _stored_keys().get("coder_mode") == "full"
    from localm.audit import SessionMode
    from localm.plugins.coder.runner import resolve_task_config
    assert resolve_task_config(proj).session_mode == SessionMode.PRIVACY


def _failed_save_launch(mod, monkeypatch, tmp_path, launch, picks, cwd=None):
    """Launch *launch* after picking *picks* ({config key: value}) with a save
    that fails; returns (the --mode passed or None, the status line)."""
    app = _app(mod, monkeypatch, tmp_path)
    boxes = {"mode": app.privacy_global, "chat_mode": app.privacy_chat,
             "coder_mode": app.privacy_coder}
    try:
        for key, value in picks.items():
            boxes[key].set(value)
            app._pick_privacy(key)
        if cwd is not None:
            app.coder_dir.set(str(cwd))
        monkeypatch.setattr(app, "_save_privacy_config", lambda: "disk full")
        cmd, _ = _launch_capture(mod, monkeypatch, app, mode=launch)
        status = app._status_full
    finally:
        app.destroy()
    return (cmd[cmd.index("--mode") + 1] if "--mode" in cmd else None), status


@pytest.mark.parametrize("launch, picks, expected", [
    ("chat", {"chat_mode": "privacy"}, "privacy"),
    ("coder", {"coder_mode": "privacy"}, "privacy"),
    ("coder", {"mode": "privacy"}, "privacy"),
    ("chat", {"chat_mode": "log"}, None),
    ("coder", {"coder_mode": "full"}, None),
    ("coder", {"chat_mode": "privacy"}, None),
])
def test_a_failed_save_only_ever_tightens_a_terminal_launch(
        mod, monkeypatch, tmp_path, launch, picks, expected):
    got, status = _failed_save_launch(mod, monkeypatch, tmp_path, launch, picks)
    assert got == expected
    assert "disk full" in status
    assert ("runs in privacy mode" if expected else "are not applied") in status


def test_a_failed_save_of_a_full_pick_keeps_a_pinned_project_private(
        mod, monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    proj = tmp_path / "proj"
    (proj / ".localcoder").mkdir(parents=True)
    (proj / ".localcoder" / "config.toml").write_text('mode = "privacy"\n',
                                                      encoding="utf-8")
    got, _ = _failed_save_launch(mod, monkeypatch, tmp_path, "coder",
                                 {"coder_mode": "full"}, cwd=proj)
    assert got is None
    from localm.audit import SessionMode
    from localm.plugins.coder.runner import resolve_task_config
    assert resolve_task_config(proj).session_mode == SessionMode.PRIVACY


def test_a_coder_full_pick_reaches_the_gui_coder_under_a_privacy_global(
        mod, monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    _set_config(mode="privacy")
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app.privacy_coder.set("full")
        app._pick_privacy("coder_mode")
        cmd, kw = _launch_capture(mod, monkeypatch, app, mode="gui")
    finally:
        app.destroy()
    assert "--mode" not in cmd
    from localm.audit import MODE_ENV_VAR, SessionMode, effective_mode
    monkeypatch.delenv(MODE_ENV_VAR, raising=False)
    if MODE_ENV_VAR in kw["env"]:
        monkeypatch.setenv(MODE_ENV_VAR, kw["env"][MODE_ENV_VAR])
    assert effective_mode("coder", cwd=tmp_path) == SessionMode.FULL
    assert effective_mode("chat") == SessionMode.PRIVACY


@pytest.mark.parametrize("picks, expected", [
    ({"mode": "privacy"}, "privacy"),
    ({"chat_mode": "privacy"}, "privacy"),
    ({"coder_mode": "privacy", "mode": "full"}, "privacy"),
    ({"mode": "log"}, None),
    ({"coder_mode": "full"}, None),
    ({}, None),
])
def test_a_failed_save_only_ever_tightens_a_gui_launch(
        mod, monkeypatch, tmp_path, picks, expected):
    got, status = _failed_save_launch(mod, monkeypatch, tmp_path, "gui", picks)
    assert got == expected
    assert ("runs in privacy mode" if expected else "are not applied") in status


def test_a_failed_config_write_of_a_looser_pick_says_it_is_not_applied(
        mod, monkeypatch, tmp_path):
    got, status = _failed_save_launch(mod, monkeypatch, tmp_path, "chat",
                                      {"mode": "log", "chat_mode": "full"})
    assert got is None
    assert "disk full" in status and "are not applied" in status


def test_an_unreadable_config_reads_as_no_privacy_config(mod, tmp_path):
    from localm.config import CONFIG_FILE
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text("{ not json", encoding="utf-8")
    assert mod.read_privacy_config() is None


def test_terminal_modes_ask_for_a_terminal(mod, monkeypatch, tmp_path):
    app = _app(mod, monkeypatch, tmp_path)
    try:
        _, kw_chat = _launch_capture(mod, monkeypatch, app, mode="chat")
        _, kw_gui = _launch_capture(mod, monkeypatch, app, mode="gui")
    finally:
        app.destroy()
    assert kw_chat.get("terminal") is True
    assert kw_gui.get("terminal") is False


# --------------------------------------------------------------------------- #
#  POSIX terminal window                                                       #
# --------------------------------------------------------------------------- #

def _which(found):
    return lambda name: f"/usr/bin/{name}" if name in found else None


def test_linux_uses_the_first_terminal_found(mod):
    argv = mod.terminal_command(["/c/.venv/bin/python", "-m", "localm", "run", "m"],
                                env={}, platform="linux", which=_which({"xterm"}))
    assert argv[:4] == ["/usr/bin/xterm", "-e", "sh", "-c"]
    assert argv[4].startswith("/c/.venv/bin/python -m localm run m || {")


def test_the_terminal_variable_wins(mod):
    argv = mod.terminal_command(["x"], env={"TERMINAL": "foot"}, platform="linux",
                                which=_which({"foot", "xterm"}))
    assert argv[:2] == ["/usr/bin/foot", "-e"]


def test_gnome_terminal_gets_its_separator(mod):
    argv = mod.terminal_command(["x"], env={}, platform="linux",
                                which=_which({"gnome-terminal"}))
    assert argv[:2] == ["/usr/bin/gnome-terminal", "--"]


def test_no_terminal_found_is_none(mod):
    assert mod.terminal_command(["x"], env={}, platform="linux", which=_which(set())) is None


def test_macos_uses_terminal_app_with_the_command_quoted(mod):
    argv = mod.terminal_command(["/Users/a b/.venv/bin/python", "-m", "localm", "run", 'q"m'],
                                env={}, platform="darwin", which=_which({"osascript"}))
    assert argv[0] == "/usr/bin/osascript"
    script = argv[2]
    assert script.startswith('tell application "Terminal" to do script "')
    assert "'/Users/a b/.venv/bin/python'" in script
    assert '\\"' in script


def test_debug_holds_the_terminal_whatever_happened(mod):
    plain = mod._posix_hold_script(["x"], {})
    debug = mod._posix_hold_script(["x", "--debug"], {})
    env_debug = mod._posix_hold_script(["x"], {"LOCALM_DEBUG": "1"})
    assert plain.startswith("x || {")
    assert debug.startswith("x --debug; ")
    assert env_debug.startswith("x; ")


def test_posix_spawn_without_a_terminal_refuses_before_starting(mod, monkeypatch):
    started = []
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod, "terminal_command", lambda cmd, env: None)
    with pytest.raises(RuntimeError, match="no terminal program"):
        mod._spawn_detached(["x"], cwd="/w", terminal=True)
    assert started == []


def test_posix_spawn_with_a_terminal_starts_the_wrapped_command(mod, monkeypatch):
    from localm import procs

    def recorded(*a, **k):
        raise AssertionError("the user's terminal program was recorded")
    started = []
    monkeypatch.setattr(procs, "start", recorded)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda cmd, **k: started.append((cmd, k)))
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod, "terminal_command", lambda cmd, env: ["term", "-e", *cmd])
    mod._spawn_detached(["x"], cwd="/w", terminal=True)
    assert started[0][0] == ["term", "-e", "x"]
    assert started[0][1].get("start_new_session") is True


def test_settings_are_not_saved_when_no_data_folder_is_known(mod, monkeypatch):
    monkeypatch.setattr(mod, "SETTINGS_FILE", None)
    assert mod.load_settings() == {}
    assert "no data folder" in mod.save_settings({"a": 1})
