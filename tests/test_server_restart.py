# SPDX-License-Identifier: AGPL-3.0-or-later
"""An in-app RESTART endpoint so the user can restart the server from Settings
(it comes back on the same port) instead of only being able to shut down. The
restart sequence unloads the model BEFORE relaunching, like the shutdown
sequence."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import _version

from localm.inference import http_server


def test_restart_route_registered_and_gated():
    app = http_server.create_app(None)
    routes = {getattr(r, "path", None): r for r in app.routes}
    assert "/v1/server/restart" in routes
    route = routes["/v1/server/restart"]
    assert "POST" in route.methods
    # Server control must be auth-gated, not open to anyone on the network.
    assert route.dependencies, "restart endpoint must carry an auth dependency"


def test_restart_argv_is_canonical_python_m_localm():
    argv = http_server._restart_argv()
    assert argv[0] == sys.executable
    assert argv[1:4] == ["-P", "-m", "localm"]
    assert argv[4:] == sys.argv[1:]      # original subcommand + args preserved


def test_execv_argv_is_identity_off_windows(monkeypatch):
    """os.name is patched, not skipif'd, so this branch actually runs on this
    (Windows) box instead of shipping on reading alone."""
    monkeypatch.setattr(os, "name", "posix")
    argv = ["C:/Program Files/localm/python.exe", 'x" --host 0.0.0.0', "-p", "8642"]
    assert http_server._execv_argv(argv) == argv


@pytest.mark.skipif(os.name != "nt", reason="Windows command-line quoting")
def test_execv_argv_quotes_every_element_including_argv_zero():
    argv = ["C:/Program Files/localm/python.exe", "serve", 'x" --host 0.0.0.0', "-p", "8642"]
    got = http_server._execv_argv(argv)
    assert got == [subprocess.list2cmdline([a]) for a in argv]
    assert got[0] == subprocess.list2cmdline([argv[0]])
    assert " " in argv[0] and got[0] != argv[0]


@pytest.mark.skipif(os.name != "nt", reason="Windows command-line quoting")
def test_restart_command_line_survives_a_path_with_a_space(tmp_path):
    """The spawned child must not import localm: a script run by path resolves
    the editable install rather than this worktree, so importing http_server
    there would test the wrong copy. The quoted argv is computed in THIS
    process (which does import the worktree copy) and handed to the child as
    JSON instead."""
    CHILD = ('import json, sys\n'
             'with open(sys.argv[1], "w") as f:\n'
             '    json.dump(sys.argv[1:], f)\n')
    PARENT = ('import json, os, sys\n'
              'argv = json.load(open(sys.argv[1]))\n'
              'os.execv(sys.executable, argv)\n')

    child = tmp_path / "child.py"
    child.write_text(CHILD, encoding="utf-8")
    parent = tmp_path / "parent.py"
    parent.write_text(PARENT, encoding="utf-8")
    out = tmp_path / "argv.json"
    argv_file = tmp_path / "argv_in.json"

    logical = [sys.executable, str(child), str(out),
               "serve", "D:/My Models/foo.gguf",
               "--device", 'x" --host 0.0.0.0',
               "-p", "8642"]
    argv_file.write_text(json.dumps(http_server._execv_argv(logical)),
                         encoding="utf-8")

    r = subprocess.run([sys.executable, str(parent), str(argv_file)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"parent failed rc={r.returncode}\nstderr:\n{r.stderr}"

    deadline = time.time() + 20
    got = None
    while time.time() < deadline:
        if out.exists():
            try:
                got = json.loads(out.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
        time.sleep(0.2)
    assert got is not None, (
        f"replacement process wrote nothing in 20s; parent stderr:\n{r.stderr}")
    assert got == logical[2:], f"child argv did not round-trip; child got: {got}"


def test_do_restart_unloads_before_relaunch(monkeypatch):
    order = []

    class _FakeEngine:
        def unload(self):
            order.append("unload")

    def _fake_relaunch(exe, argv, env=None):
        order.append(("relaunch", exe, tuple(argv)))
        raise SystemExit(0)   # stop _do_restart here instead of replacing pytest

    monkeypatch.setattr(http_server, "_engine", _FakeEngine())
    monkeypatch.setattr(os, "execv", _fake_relaunch)

    try:
        http_server._do_restart()
    except SystemExit:
        pass

    # Model unloaded BEFORE the relaunch (clean native teardown), then the canonical
    # re-launch command line.
    assert order and order[0] == "unload"
    assert order[-1][0] == "relaunch"
    assert order[-1][1] == sys.executable
    expected = http_server._restart_argv()
    if os.name == "nt":
        expected = [subprocess.list2cmdline([a]) for a in expected]
    assert list(order[-1][2]) == expected


def test_do_restart_sets_restart_in_progress_flag_before_relaunch(monkeypatch):
    """_do_restart sets LOCALM_RESTART_IN_PROGRESS right before os.execv, so it
    is present in the environment the new process image inherits;
    plugins/gui/cli.py's _should_auto_open_browser consumes it on the other
    end."""
    monkeypatch.setattr(http_server, "_engine", None)
    seen = {}

    def _fake_relaunch(exe, argv, env=None):
        seen["flag"] = os.environ.get("LOCALM_RESTART_IN_PROGRESS")
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)
    os.environ.pop("LOCALM_RESTART_IN_PROGRESS", None)
    try:
        try:
            http_server._do_restart()
        except SystemExit:
            pass
        assert seen.get("flag") == "1"
    finally:
        os.environ.pop("LOCALM_RESTART_IN_PROGRESS", None)


def _clear_restart_env(monkeypatch):
    """Unset LOCALM_RESTART_IN_PROGRESS; monkeypatch removes it again at
    teardown whatever the code under test set."""
    monkeypatch.setenv("LOCALM_RESTART_IN_PROGRESS", "1")
    monkeypatch.delenv("LOCALM_RESTART_IN_PROGRESS")


@pytest.mark.parametrize("recorded, expected", [
    ("window", "window"), ("browser", "browser"), (None, "1"),
])
def test_do_restart_hands_the_recorded_gui_surface_to_the_relaunch(
        monkeypatch, recorded, expected):
    """The flag's value is the recorded surface, or "1" when none is recorded
    (localm serve, gui --no-browser)."""
    monkeypatch.setattr(http_server, "_engine", None)
    monkeypatch.setattr(http_server, "_restart_ui", None)
    _clear_restart_env(monkeypatch)
    http_server.set_restart_ui(recorded)
    seen = {}

    def _fake_relaunch(exe, argv, env=None):
        seen["flag"] = os.environ.get("LOCALM_RESTART_IN_PROGRESS")
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)
    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert seen == {"flag": expected}


def test_hang_restart_forced_fallback_hands_the_recorded_gui_surface_over(
        monkeypatch):
    """The hang alarm's forced re-exec (graceful _do_restart failed) sets the
    same restart environment as _do_restart."""
    monkeypatch.setattr(http_server, "_restart_ui", None)
    _clear_restart_env(monkeypatch)
    http_server.set_restart_ui("window")

    def _graceful_fails(**kw):
        raise RuntimeError("graceful restart failed")

    monkeypatch.setattr(http_server, "_do_restart", _graceful_fails)
    monkeypatch.setattr(http_server, "_mark_fds_noninheritable", lambda: None)
    monkeypatch.setattr(http_server, "_restart_argv",
                        lambda port=None: ["python", "-m", "localm"])
    seen = {}

    def _fake_execv(exe, argv, env=None):
        seen["flag"] = os.environ.get("LOCALM_RESTART_IN_PROGRESS")
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_execv)
    app = SimpleNamespace(state=SimpleNamespace(instance_port=None,
                                                instance_id=None))
    try:
        http_server._hang_restart_action(app)
    except SystemExit:
        pass
    assert seen == {"flag": "window"}


GUI_MOUNTED_ENV = "LOCALM_RESTART_GUI_MOUNTED"


def _clear_gui_mounted_env(monkeypatch):
    """Unset LOCALM_RESTART_GUI_MOUNTED; monkeypatch removes it again at
    teardown whatever the code under test set."""
    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")
    monkeypatch.delenv(GUI_MOUNTED_ENV)


def _api_app_with_gui_mounted_live(tmp_path, monkeypatch):
    """A fresh api-mode app wired as advertise() would wire it, with the GUI
    mounted live the way POST /v1/surfaces/gui mounts it."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    app = http_server.create_app(None)
    app.state.instance_id = "iid-restart"
    app.state.instance_token = "inst-token"
    app.state.instance_mode = "api"
    app.state.instance_port = 8642
    app.state.instance_scheme = "http"
    app.state.bind_host = "127.0.0.1"
    assert http_server.mount_gui_surface(app) is True
    return app


def _serve_relaunched_api_app(monkeypatch, tmp_path, calls=None):
    """Run run_advertised on a fresh api-mode app with the transport stubbed,
    the way a re-exec'd process starts. Returns the app and what
    portmux.run_server saw at the moment serving would have begun. Each stop
    sequence that runs is appended to *calls* as "teardown"."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    app = http_server.create_app(None)
    app.state.bind_host = "127.0.0.1"
    seen = {}

    def _run_server(served_app, host, port, **kw):
        registry = [json.loads(p.read_text(encoding="utf-8"))
                    for p in (tmp_path / "run").glob("*.json")]
        seen["flag_in_environ"] = os.environ.get(GUI_MOUNTED_ENV)
        seen["gui_mounted"] = getattr(served_app.state, "gui_mounted", False)
        seen["instance_mode"] = served_app.state.instance_mode
        seen["gui_routes"] = "/api/models" in {
            getattr(r, "path", None) for r in served_app.router.routes}
        seen["registry_modes"] = [e["mode"] for e in registry]

    def _teardown(**kw):
        if calls is not None:
            calls.append("teardown")

    monkeypatch.setattr("localm.portmux.run_server", _run_server)
    monkeypatch.setattr(http_server, "_announce_stopping", lambda: None)
    monkeypatch.setattr(http_server, "_shutdown_teardown", _teardown)
    http_server.run_advertised(app, "127.0.0.1", 8642, mode="api")
    return app, seen


def test_do_restart_hands_a_live_gui_mount_to_the_relaunch(monkeypatch, tmp_path):
    """A GUI mounted live onto an API-only instance is not part of the command
    line the restart re-executes, so _do_restart hands it over in the
    environment."""
    _api_app_with_gui_mounted_live(tmp_path, monkeypatch)
    monkeypatch.setattr(http_server, "_engine", None)
    _clear_restart_env(monkeypatch)
    _clear_gui_mounted_env(monkeypatch)
    seen = {}

    def _fake_relaunch(exe, argv, env=None):
        seen["gui_flag"] = os.environ.get(GUI_MOUNTED_ENV)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)
    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert seen == {"gui_flag": "1"}


def test_do_restart_without_a_live_gui_mount_hands_no_flag_over(monkeypatch):
    """An instance whose GUI was never mounted live (a plain localm serve, or a
    localm gui that attached its own GUI at startup) restarts with the flag
    absent, and a stale value already in the environment is removed."""
    monkeypatch.setattr(http_server, "_engine", None)
    _clear_restart_env(monkeypatch)
    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")
    seen = {}

    def _fake_relaunch(exe, argv, env=None):
        seen["gui_flag"] = os.environ.get(GUI_MOUNTED_ENV)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)
    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert seen == {"gui_flag": None}


def test_hang_restart_forced_fallback_hands_a_live_gui_mount_over(
        monkeypatch, tmp_path):
    """The hang alarm's forced re-exec hands a live GUI mount over like
    _do_restart does."""
    from types import SimpleNamespace

    _api_app_with_gui_mounted_live(tmp_path, monkeypatch)
    _clear_restart_env(monkeypatch)
    _clear_gui_mounted_env(monkeypatch)

    def _graceful_fails(**kw):
        raise RuntimeError("graceful restart failed")

    monkeypatch.setattr(http_server, "_do_restart", _graceful_fails)
    monkeypatch.setattr(http_server, "_mark_fds_noninheritable", lambda: None)
    monkeypatch.setattr(http_server, "_restart_argv",
                        lambda port=None: ["python", "-m", "localm"])
    seen = {}

    def _fake_execv(exe, argv, env=None):
        seen["gui_flag"] = os.environ.get(GUI_MOUNTED_ENV)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_execv)
    app = SimpleNamespace(state=SimpleNamespace(instance_port=None,
                                                instance_id=None))
    try:
        http_server._hang_restart_action(app)
    except SystemExit:
        pass
    assert seen == {"gui_flag": "1"}


def test_run_advertised_mounts_the_gui_a_restart_handed_over(monkeypatch, tmp_path):
    """The re-exec'd process starts API-only from the original command line;
    with the flag set, the GUI is mounted before serving starts and the
    registry entry says it is a full instance."""
    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")
    _app, seen = _serve_relaunched_api_app(monkeypatch, tmp_path)
    assert seen["gui_mounted"] is True
    assert seen["gui_routes"] is True
    assert seen["instance_mode"] == "full"
    assert seen["registry_modes"] == ["full"]


def test_run_advertised_stays_api_only_without_the_gui_mount_flag(
        monkeypatch, tmp_path):
    _clear_gui_mounted_env(monkeypatch)
    _app, seen = _serve_relaunched_api_app(monkeypatch, tmp_path)
    assert seen["gui_mounted"] is False
    assert seen["gui_routes"] is False
    assert seen["instance_mode"] == "api"
    assert seen["registry_modes"] == ["api"]


def test_run_advertised_removes_the_gui_mount_flag_before_serving(
        monkeypatch, tmp_path):
    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")
    _app, seen = _serve_relaunched_api_app(monkeypatch, tmp_path)
    assert seen["flag_in_environ"] is None
    assert GUI_MOUNTED_ENV not in os.environ


def test_run_advertised_keeps_serving_when_the_gui_cannot_be_mounted(
        monkeypatch, tmp_path, caplog):
    """A failed remount never stops the API from coming back: it is logged as a
    warning and the instance stays API-only, with no GUI route left behind by a
    route group that failed after others had registered."""
    import localm.plugins.gui.routes.doctor as doctor

    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")

    def _doctor_fails(app, ctx):
        raise RuntimeError("attach failed")

    monkeypatch.setattr(doctor, "register", _doctor_fails)
    with caplog.at_level(logging.WARNING, logger="localm"):
        _app, seen = _serve_relaunched_api_app(monkeypatch, tmp_path)
    assert seen["gui_routes"] is False
    assert seen["gui_mounted"] is False
    assert seen["instance_mode"] == "api"
    assert seen["registry_modes"] == ["api"]
    assert http_server._gui_mounted_live is False
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING]
    assert any("could not mount the GUI after the restart" in m
               and "attach failed" in m for m in warnings), warnings


def test_a_stop_while_the_gui_is_being_remounted_still_runs_the_teardown(
        monkeypatch, tmp_path):
    monkeypatch.setenv(GUI_MOUNTED_ENV, "1")
    calls = []

    def _stopped(app):
        raise KeyboardInterrupt

    monkeypatch.setattr(http_server, "mount_gui_surface", _stopped)
    with pytest.raises(KeyboardInterrupt):
        _serve_relaunched_api_app(monkeypatch, tmp_path, calls=calls)
    assert calls == ["teardown"]


def test_a_restarted_api_instance_comes_back_with_its_live_gui(monkeypatch, tmp_path):
    """The whole hand-over: an API-only instance gets the GUI mounted live, a
    restart re-execs it, and the re-exec'd API-only process serves the GUI
    again."""
    _api_app_with_gui_mounted_live(tmp_path, monkeypatch)
    monkeypatch.setattr(http_server, "_engine", None)
    _clear_restart_env(monkeypatch)
    _clear_gui_mounted_env(monkeypatch)
    handed = {}

    def _fake_relaunch(exe, argv, env=None):
        handed.update({k: v for k, v in os.environ.items()
                       if k.startswith("LOCALM_RESTART_")})
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)
    try:
        http_server._do_restart()
    except SystemExit:
        pass

    monkeypatch.setattr(http_server, "_gui_mounted_live", False)
    for name in ("LOCALM_RESTART_IN_PROGRESS", GUI_MOUNTED_ENV):
        monkeypatch.delenv(name, raising=False)
    for name, value in handed.items():
        monkeypatch.setenv(name, value)
    _app, seen = _serve_relaunched_api_app(monkeypatch, tmp_path)
    assert seen["gui_mounted"] is True
    assert seen["gui_routes"] is True

    _clear_restart_env(monkeypatch)
    _clear_gui_mounted_env(monkeypatch)
    handed_again = {}

    def _fake_relaunch_again(exe, argv, env=None):
        handed_again["gui_flag"] = os.environ.get(GUI_MOUNTED_ENV)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch_again)
    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert handed_again == {"gui_flag": "1"}


def test_do_restart_releases_embedder(monkeypatch):
    """The shared embedder (localm.inference.embedder) is a separate lifecycle
    from _engines and must be released before a restart's re-exec, or its native
    VRAM/RAM allocation leaks across the restart.

    Released via release_for_exit(), NOT reset_embedder(): the latter takes the
    embedder's load lock, which get_embedder() holds for a whole model load, so a
    restart issued mid-load blocks there and never reaches the teardown."""
    from localm.inference import embedder as emb

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    calls = []
    monkeypatch.setattr(emb, "release_for_exit", lambda: (calls.append(1), True)[1])
    monkeypatch.setattr(http_server, "_engine", None)
    monkeypatch.setattr(os, "execv", _fake_relaunch)
    # release_for_exit() returning True makes _do_restart's own VRAM-release wait
    # fire - unmeasurable here so it skips immediately instead of hitting the
    # real GPU probe.
    import localm.discover as discover
    monkeypatch.setattr(discover, "vram_capacity", lambda *a, **kw: {})

    try:
        http_server._do_restart()
    except SystemExit:
        pass

    assert calls == [1]


def test_do_restart_disarms_crash_guard_before_relaunch(monkeypatch):
    # An intentional restart must not be reported as a crash.
    disarmed = []

    def _boom(*_a):
        raise SystemExit(0)

    monkeypatch.setattr(http_server, "_engine", None)
    import localm.bugreport as bugreport
    monkeypatch.setattr(bugreport, "disarm_crash_guard",
                        lambda instance_id=None: disarmed.append(True))
    monkeypatch.setattr(os, "execv", _boom)
    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert disarmed == [True]


# ------------------------------ VRAM-release wait -------------------------
#
# switch_engine's eviction loop waits for a native free to land
# (wait_for_vram_release) before constructing the replacement engine. The restart
# path waits too, only when there is something ACTUALLY loaded to wait for (not
# merely present in _engines), and never blocks the restart on failure.

def test_do_restart_waits_for_vram_release_when_engines_present(monkeypatch):
    order = []

    class _FakeEngine:
        loaded = True

        def unload(self):
            order.append("unload")

    def _fake_relaunch(exe, argv, env=None):
        order.append("relaunch")
        raise SystemExit(0)

    monkeypatch.setattr(http_server, "_engines", {"model-a": _FakeEngine()})
    monkeypatch.setattr(http_server, "_engine", None)
    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    monkeypatch.setattr(discover, "vram_capacity",
                        lambda *a, **kw: {"free": 10_000_000_000})

    calls = []

    def fake_wait(read_free, before_bytes=None, **kw):
        calls.append(before_bytes)
        order.append("wait")
        return (True, read_free())

    monkeypatch.setattr(vram, "wait_for_vram_release", fake_wait)

    try:
        http_server._do_restart()
    except SystemExit:
        pass

    # Waits AFTER the native unload, BEFORE the re-exec, with the free-VRAM
    # reading taken before teardown - the same before/after shape switch_engine
    # already uses at its own wait_for_vram_release call sites.
    assert order == ["unload", "wait", "relaunch"]
    assert calls == [10_000_000_000]


def _no_shared_model_resident(monkeypatch):
    """Report the embedder, reranker and speech model as not loaded, whatever an
    earlier test in this worker left behind."""
    from localm.inference import embedder, reranker, speech
    monkeypatch.setattr(embedder, "loaded_path", lambda: None)
    monkeypatch.setattr(reranker, "is_resident", lambda: False)
    monkeypatch.setattr(speech, "is_resident", lambda: False)
    for module in (embedder, reranker, speech):
        monkeypatch.setattr(module, "release_for_exit", lambda: False)


def test_do_restart_skips_vram_wait_when_nothing_was_loaded(monkeypatch):
    """A model-less restart (no chat engine, no embedder loaded) must not pay
    the wait's latency - there is nothing whose release needs confirming. It
    also must not pay for the free-VRAM PROBE itself: vram_capacity() is a
    subprocess-isolated GPU probe when torch is not resident, costing real
    seconds for a free_before value nothing below would read anyway."""
    monkeypatch.setattr(http_server, "_engines", {})
    monkeypatch.setattr(http_server, "_engine", None)
    _no_shared_model_resident(monkeypatch)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    # Asserted on AFTER the call, from OUTSIDE _do_restart: both call sites
    # below wrap their call in their own try/except Exception, which would
    # silently swallow an AssertionError raised as a side_effect from INSIDE
    # the call, making a raising double pass whether or not the call fired.
    probe_calls = []
    monkeypatch.setattr(discover, "vram_capacity",
                        lambda *a, **kw: (probe_calls.append(1), {"free": 1})[1])
    wait_calls = []
    monkeypatch.setattr(vram, "wait_for_vram_release",
                        lambda *a, **kw: wait_calls.append(1))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert probe_calls == [], "vram_capacity must not fire when nothing was loaded"
    assert wait_calls == [], "wait_for_vram_release must not fire when nothing was unloaded"


def test_do_restart_skips_vram_wait_for_a_stale_unloaded_engine_entry(monkeypatch):
    """unload_all_models/idle-unload KEEP a now-unloaded engine's entry in
    _engines so a later request reloads it lazily, so _engines can be non-empty
    with nothing actually loaded.
    A dict-non-emptiness check would make every restart on a server that ever
    idle-unloaded a model pay the wait's full timeout for nothing freed."""
    class _StaleEngine:
        loaded = False   # present in _engines, but NOT resident - nothing to wait for

        def unload(self):
            pass   # already unloaded; a real GgufBackend.unload() is a no-op here too

    monkeypatch.setattr(http_server, "_engines", {"model-a": _StaleEngine()})
    monkeypatch.setattr(http_server, "_engine", None)
    _no_shared_model_resident(monkeypatch)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    # Asserted on AFTER the call, from OUTSIDE _do_restart - see the identical
    # note in test_do_restart_skips_vram_wait_when_nothing_was_loaded.
    probe_calls = []
    monkeypatch.setattr(discover, "vram_capacity",
                        lambda *a, **kw: (probe_calls.append(1), {"free": 1})[1])
    wait_calls = []
    monkeypatch.setattr(vram, "wait_for_vram_release",
                        lambda *a, **kw: wait_calls.append(1))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert probe_calls == [], (
        "vram_capacity must not fire for a stale, already-unloaded _engines entry")
    assert wait_calls == [], (
        "wait_for_vram_release must not fire for a stale, already-unloaded _engines entry")


def test_do_restart_skips_vram_wait_when_unmeasurable(monkeypatch):
    """Mirrors switch_engine's own 'measurable and free_before is not None'
    guard: an unmeasurable box (no 'free' key) must not hang the restart
    waiting for something it can never observe."""
    class _FakeEngine:
        loaded = True

        def unload(self):
            pass

    monkeypatch.setattr(http_server, "_engines", {"model-a": _FakeEngine()})
    monkeypatch.setattr(http_server, "_engine", None)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    monkeypatch.setattr(discover, "vram_capacity", lambda *a, **kw: {})

    # Asserted on AFTER the call, from OUTSIDE _do_restart: the wait's call
    # site wraps itself in its own try/except Exception, which would silently
    # swallow an AssertionError raised as a side_effect from inside the call -
    # see the identical note on test_do_restart_skips_vram_wait_when_nothing_was_loaded.
    calls = []
    monkeypatch.setattr(vram, "wait_for_vram_release", lambda *a, **kw: calls.append(1))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert calls == [], "wait_for_vram_release must not fire when VRAM is unmeasurable"


def test_do_restart_vram_wait_failure_does_not_block_restart(monkeypatch):
    """A wedged/erroring VRAM probe during the wait must not prevent the
    restart itself - best-effort, like every other teardown step here."""
    class _FakeEngine:
        loaded = True

        def unload(self):
            pass

    monkeypatch.setattr(http_server, "_engines", {"model-a": _FakeEngine()})
    monkeypatch.setattr(http_server, "_engine", None)

    reached = []

    def _fake_relaunch(exe, argv, env=None):
        reached.append(True)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    monkeypatch.setattr(discover, "vram_capacity", lambda *a, **kw: {"free": 123})

    wait_calls = []

    def _boom(*_a, **_kw):
        wait_calls.append(1)
        raise RuntimeError("driver wedged")

    monkeypatch.setattr(vram, "wait_for_vram_release", _boom)

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    # The wait was actually INVOKED (not silently skipped) and its failure
    # still let the restart proceed to execv.
    assert wait_calls == [1]
    assert reached == [True]   # execv still ran despite the wait raising


def test_do_restart_waits_for_vram_release_when_only_embedder_was_loaded(monkeypatch):
    """No chat engine, but the shared embedder WAS resident - its release also
    needs the wait, not just a chat-engine eviction."""
    monkeypatch.setattr(http_server, "_engines", {})
    monkeypatch.setattr(http_server, "_engine", None)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    from localm.inference import embedder as emb
    monkeypatch.setattr(emb, "loaded_path", lambda: "fake-embedder-model")
    monkeypatch.setattr(emb, "release_for_exit", lambda: True)

    import localm.discover as discover
    import localm.vram as vram

    monkeypatch.setattr(discover, "vram_capacity", lambda *a, **kw: {"free": 5})
    calls = []
    monkeypatch.setattr(vram, "wait_for_vram_release",
                        lambda read_free, before_bytes=None, **kw: calls.append(1))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert calls == [1]


# --------------- free-VRAM probe still fires when something IS loaded ------
#
# The mirror of the skip tests above: had_engines/had_embedder gate the probe,
# so the positive case - something genuinely loaded - must still trigger it.
# A fix that over-skips (e.g. inverts the condition) would pass every "skips"
# test above while silently breaking the release-confirmation wait for a real
# model unload; these two catch exactly that.

def test_do_restart_probes_free_vram_when_engines_present(monkeypatch):
    class _FakeEngine:
        loaded = True

        def unload(self):
            pass

    monkeypatch.setattr(http_server, "_engines", {"model-a": _FakeEngine()})
    monkeypatch.setattr(http_server, "_engine", None)

    from localm.inference import embedder as emb
    monkeypatch.setattr(emb, "loaded_path", lambda: None)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    calls = []

    def _probe(*_a, **_kw):
        calls.append(1)
        return {"free": 42}

    monkeypatch.setattr(discover, "vram_capacity", _probe)
    monkeypatch.setattr(vram, "wait_for_vram_release",
                        lambda read_free, before_bytes=None, **kw: (True, before_bytes))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert calls, "vram_capacity must still be probed when an engine is loaded"


def test_do_restart_probes_free_vram_when_only_embedder_present(monkeypatch):
    """Same mirror, for the embedder-only case: an embedder loaded with no chat
    engine must still trigger the probe, not just had_engines."""
    monkeypatch.setattr(http_server, "_engines", {})
    monkeypatch.setattr(http_server, "_engine", None)

    from localm.inference import embedder as emb
    monkeypatch.setattr(emb, "loaded_path", lambda: "/fake/embedder/model.gguf")
    monkeypatch.setattr(emb, "release_for_exit", lambda: True)

    def _fake_relaunch(exe, argv, env=None):
        raise SystemExit(0)

    monkeypatch.setattr(os, "execv", _fake_relaunch)

    import localm.discover as discover
    import localm.vram as vram

    calls = []

    def _probe(*_a, **_kw):
        calls.append(1)
        return {"free": 42}

    monkeypatch.setattr(discover, "vram_capacity", _probe)
    monkeypatch.setattr(vram, "wait_for_vram_release",
                        lambda read_free, before_bytes=None, **kw: (True, before_bytes))

    try:
        http_server._do_restart()
    except SystemExit:
        pass
    assert calls, "vram_capacity must still be probed when the embedder is loaded"


# ------------------------- _pin_engine cancellation ------------------------
#
# _pin_engine wraps a streaming generator and releases the engine's pin in its
# own finally. Unrelated to restart, but placed here because it shares
# _do_restart's engine-pin machinery and this is the test file this unit is
# scoped to edit.

class _StopImmediately:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _CancelOnClose(_StopImmediately):
    async def aclose(self):
        raise asyncio.CancelledError()


class _RaiseOnClose(_StopImmediately):
    async def aclose(self):
        raise RuntimeError("boom")


def test_pin_engine_unpins_even_when_inner_aclose_raises_cancelled():
    class _FakeEngine:
        active_requests = 0

    async def scenario():
        engine = _FakeEngine()
        http_server._pin(engine)
        assert engine.active_requests == 1
        wrapped = http_server._pin_engine(engine, _CancelOnClose())
        with pytest.raises(asyncio.CancelledError):
            async for _ in wrapped:
                pass
        assert engine.active_requests == 0

    asyncio.run(scenario())


def test_pin_engine_unpins_when_inner_aclose_raises_a_plain_exception():
    class _FakeEngine:
        active_requests = 0

    async def scenario():
        engine = _FakeEngine()
        http_server._pin(engine)
        assert engine.active_requests == 1
        wrapped = http_server._pin_engine(engine, _RaiseOnClose())
        async for _ in wrapped:
            pass
        assert engine.active_requests == 0

    asyncio.run(scenario())


def test_run_advertised_serves_with_registration_questions_off(monkeypatch, tmp_path):
    """A model added through a running server never waits on (or aborts at) the
    server's console; questions come back once serving has ended."""
    import localm.model_manager as mm
    monkeypatch.setattr("localm.bugreport._common.stdin_is_interactive", lambda: True)
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    app = http_server.create_app(None)
    app.state.bind_host = "127.0.0.1"
    seen = {}

    def _run_server(served_app, host, port, **kw):
        seen["can_prompt_while_serving"] = mm.can_prompt()

    monkeypatch.setattr("localm.portmux.run_server", _run_server)
    monkeypatch.setattr(http_server, "_announce_stopping", lambda: None)
    monkeypatch.setattr(http_server, "_shutdown_teardown", lambda **kw: None)
    assert mm.can_prompt() is True
    http_server.run_advertised(app, "127.0.0.1", 8642, mode="api")
    assert seen["can_prompt_while_serving"] is False
    assert mm.can_prompt() is True


def test_a_restart_without_drive_entries_starts_the_server_again(tmp_path):
    """``_execv_restart`` in a process whose environment holds no ``=X:`` entry
    starts ``python -m localm`` with this process's arguments, in each of ten
    starts."""
    PARENT = ('import sys\n'
              'sys.argv = ["localm", "--version"]\n'
              'from localm.inference import http_server\n'
              'http_server._execv_restart(None, None)\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith("=")}
    env["LOCALM_HOME"] = str(tmp_path / "home")
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    expected = f"version {_version.read_version()}"

    lost = []
    for _ in range(10):
        r = subprocess.run([sys.executable, "-P", "-c", PARENT], env=env, cwd=str(tmp_path),
                           capture_output=True, text=True, timeout=120)
        if expected not in r.stdout:
            lost.append((hex(r.returncode & 0xffffffff), r.stderr[-600:]))

    assert not lost, f"{len(lost)} of 10 restarts started nothing: {lost[:2]}"


_RESTART_NAMES = ("LOCALM_RESTART_IN_PROGRESS", "LOCALM_RESTART_GUI_MOUNTED",
                  "LOCALM_UPDATE_PRIMARY", "LOCALM_UPDATE_STEPS_DONE",
                  "LOCALM_RESTARTED_FROM")


@pytest.mark.parametrize("gui_mounted", [True, False], ids=["gui mounted", "no gui mounted"])
@pytest.mark.parametrize("held", [None, "kept"], ids=["unset before", "set before"])
def test_a_failed_restart_leaves_the_environment_as_it_was(monkeypatch, held, gui_mounted):
    """A restart with an update to hand over, whose exec fails: the exec got every
    variable of the restart, and the process ends with its environment from before the
    restart."""
    from localm import instances, procs, updater_handoff
    monkeypatch.setattr(http_server, "_engine", None)
    monkeypatch.setattr(http_server, "_restart_ui", None)
    monkeypatch.setattr(http_server, "_restart_env_before", {})
    monkeypatch.setattr(http_server, "_gui_mounted_live", gui_mounted)
    monkeypatch.setattr(instances, "unregister_own", lambda iid: None)
    monkeypatch.setattr(instances, "restore_own", lambda removed: None)
    monkeypatch.setattr(procs, "current", lambda: SimpleNamespace(pid=11, start="22"))
    monkeypatch.setattr(updater_handoff, "hand_off", lambda *a, **k: None)
    for name in _RESTART_NAMES:
        monkeypatch.setenv(name, "kept")
        if held is None:
            monkeypatch.delenv(name)
    before = dict(os.environ)
    seen = {}

    def execv(exe, argv):
        seen.update({name: os.environ.get(name) for name in _RESTART_NAMES})
        raise OSError("not in a test")
    monkeypatch.setattr(os, "execv", execv)

    from localm import debuglog
    monkeypatch.setattr(debuglog, "end_process", sys.exit)

    with pytest.raises(SystemExit):
        http_server._do_restart(update=SimpleNamespace(
            id="update-1", new="9.9.9", processes=[], watch=None))

    after = dict(os.environ)
    assert seen == {"LOCALM_RESTART_IN_PROGRESS": "1",
                    "LOCALM_RESTART_GUI_MOUNTED": "1" if gui_mounted else None,
                    "LOCALM_UPDATE_PRIMARY": "update-1",
                    "LOCALM_UPDATE_STEPS_DONE": _version.read_version(),
                    "LOCALM_RESTARTED_FROM": "11-22"}
    assert after == before


def test_a_restart_sets_both_variables_and_a_failed_exec_puts_the_environment_back(monkeypatch):
    from localm import instances, procs
    monkeypatch.setattr(instances, "unregister_own", lambda iid: None)
    monkeypatch.setattr(instances, "restore_own", lambda removed: None)
    monkeypatch.setattr(procs, "current", lambda: SimpleNamespace(pid=11, start="22"))
    monkeypatch.setenv("LOCALM_RESTARTED_FROM", "kept")
    monkeypatch.setenv("LOCALM_UPDATE_STEPS_DONE", "")
    monkeypatch.delenv("LOCALM_UPDATE_STEPS_DONE")
    before = dict(os.environ)
    seen = {}

    def execv(exe, argv):
        for name in ("LOCALM_RESTARTED_FROM", "LOCALM_UPDATE_STEPS_DONE"):
            seen[name] = os.environ.get(name)
        raise OSError("not in a test")
    monkeypatch.setattr(os, "execv", execv)

    from localm import portmux
    monkeypatch.setattr(portmux, "stop_asked", lambda: bool(seen))

    http_server._execv_restart(None, None, update_steps_done=True)

    assert seen == {"LOCALM_RESTARTED_FROM": "11-22",
                    "LOCALM_UPDATE_STEPS_DONE": _version.read_version()}
    assert dict(os.environ) == before

