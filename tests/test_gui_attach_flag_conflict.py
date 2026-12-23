# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm gui` must not silently discard explicit server-config flags by attaching.

These tests drive the real `gui` command (CliRunner), stubbing only the
instance-discovery seam, and assert that a conflicting explicit flag is refused
(with the --new way out) while a compatible invocation still attaches.
"""

import os

import pytest
from click.testing import CliRunner

from localm.plugins.gui import cli as guicli
from tests.conftest import free_loopback_port

pytestmark = pytest.mark.usefixtures("ctrl_c_handler_restored")


@pytest.fixture(autouse=True)
def _clean_mode_env():
    # `gui --mode M` sets LOCALM_MODE in-process; keep it from leaking between tests.
    os.environ.pop("LOCALM_MODE", None)
    yield
    os.environ.pop("LOCALM_MODE", None)


@pytest.fixture
def running(monkeypatch):
    """Pretend a full-mode localm is already serving this directory on port 8793.
    Returns a setter for the running instance's active model (for the probe)."""
    entry = {
        "pid": 26164, "port": 8793, "host": "127.0.0.1", "scheme": "http",
        "mode": "full", "token": "tok", "root_dir": "/proj",
    }
    monkeypatch.setattr("localm.winconsole.disable_quickedit", lambda: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: "/proj")
    monkeypatch.setattr("localm.instances.find_attachable", lambda *a, **k: entry)
    monkeypatch.setattr("localm.plugins.gui.cli._running_session_mode",
                        lambda existing: None)

    def set_active_model(model_id):
        monkeypatch.setattr("localm.inference.http_engine.remote_model_status",
                            lambda *a, **k: ("loaded", model_id))

    # Default: model probe returns "unknown" (no model named in most tests anyway).
    set_active_model(None)
    monkeypatch.setattr("localm.inference.http_engine.remote_model_status",
                        lambda *a, **k: ("unknown", None))
    return set_active_model


def _flat(output: str) -> str:
    return " ".join(output.split()).lower()


def test_gui_different_port_is_refused_not_silently_dropped(running):
    result = CliRunner().invoke(guicli.main, ["--port", "8794", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert "--port 8794" in flat
    assert "8793" in flat                 # names the running server's port
    assert "--new" in flat                # offers the way out
    assert "attaching" not in flat        # did NOT silently attach


def test_gui_explicit_mode_is_refused(running):
    result = CliRunner().invoke(guicli.main, ["--mode", "full", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert "--mode" in flat
    assert "--new" in flat
    assert "attaching" not in flat


def _running_modes(monkeypatch, mode):
    monkeypatch.setattr(
        "localm.plugins.gui.cli._running_session_modes",
        lambda existing: {"effective_mode": mode, "effective_chat_mode": mode,
                          "effective_coder_mode": mode})


@pytest.mark.parametrize("stored, says", [
    ({"mode": "privacy"}, "session persistence setting privacy"),
    ({"coder_mode": "privacy"}, "coder persistence setting privacy"),
])
def test_a_chosen_mode_the_running_server_does_not_apply_is_refused(
        running, monkeypatch, stored, says):
    from localm.config import update_config
    update_config(lambda c: c.update(stored))
    _running_modes(monkeypatch, "log")
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert says in flat and "log mode" in flat
    assert "attaching" not in flat


def test_an_inherited_localm_mode_the_running_server_does_not_apply_is_refused(
        running, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    _running_modes(monkeypatch, "log")
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert "localm_mode=privacy" in flat and "log mode" in flat
    assert "attaching" not in flat


def test_an_inherited_localm_mode_the_running_server_applies_still_attaches(
        running, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "log")
    _running_modes(monkeypatch, "log")
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    assert result.exit_code == 0, result.output
    assert "attaching" in _flat(result.output)


def test_an_unreadable_config_is_privacy_for_the_attach(running, monkeypatch):
    from localm.config import CONFIG_FILE
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text("{ not json", encoding="utf-8")
    _running_modes(monkeypatch, "full")
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert "unreadable config.json (privacy)" in flat and "full mode" in flat
    assert "attaching" not in flat


@pytest.mark.parametrize("stored", [{}, {"coder_mode": "log", "mode": "log"}])
def test_an_unchosen_or_applied_mode_still_attaches(running, monkeypatch, stored):
    if stored:
        from localm.config import update_config
        update_config(lambda c: c.update(stored))
    _running_modes(monkeypatch, "log")
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat


def test_gui_same_port_still_attaches(running):
    # Re-passing the port the server is already on is harmless: attach, do not refuse.
    result = CliRunner().invoke(guicli.main, ["--port", "8793", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "cannot apply" not in flat


def test_gui_no_conflicting_flags_still_attaches(running):
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat


def test_gui_no_model_flag_is_not_a_conflict(running):
    # --no-model only picks a STARTUP model; on an attach nothing starts, so it
    # is moot rather than a conflict: attach, do not refuse.
    result = CliRunner().invoke(guicli.main, ["--no-model", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "cannot apply" not in flat


def test_gui_new_flag_bypasses_the_conflict_and_starts_fresh(running, monkeypatch):
    # --new skips the attach path entirely and starts a separate server with the
    # requested settings. The serve seam is stubbed so no real server runs.
    ran = {}
    monkeypatch.setattr("localm.portmux.run_server",
                        lambda *a, **k: ran.setdefault("ok", True))
    result = CliRunner().invoke(
        guicli.main, ["--new", "--no-model", "--port", str(free_loopback_port()), "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "cannot apply" not in flat     # not refused
    assert "attaching" not in flat        # not attached
    assert ran.get("ok"), "should start a fresh server"


def test_gui_different_model_is_switched_not_refused(running, monkeypatch):
    running("qwen2.5-0.5b")   # the running server serves Y
    switches = []
    monkeypatch.setattr(
        "localm.inference.server_switch.switch_server_model",
        lambda base_url, token, model: switches.append(model) or (model, None))
    result = CliRunner().invoke(guicli.main, ["SmolLM2-135M", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert switches == ["SmolLM2-135M"]
    assert "serves qwen2.5-0.5b; switching it to smollm2-135m" in flat
    assert "attaching" in flat
    assert "cannot apply" not in flat


def test_gui_explicit_load_options_attach_and_are_named(running):
    result = CliRunner().invoke(guicli.main, ["--ctx", "4096", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "not applied to the running server: --ctx" in flat
    assert "cannot apply" not in flat


def test_gui_same_model_still_attaches(running):
    running("SmolLM2-135M")   # the running server already serves X
    result = CliRunner().invoke(guicli.main, ["SmolLM2-135M", "--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "cannot apply" not in flat


def test_gui_attach_no_browser_does_not_claim_it_is_opening(running, monkeypatch):
    opened = {"native": False, "web": False}
    monkeypatch.setattr("localm.appface.run_native_window",
                        lambda *a, **k: opened.__setitem__("native", True))
    monkeypatch.setattr("webbrowser.open",
                        lambda *a, **k: opened.__setitem__("web", True))
    result = CliRunner().invoke(guicli.main, ["--no-browser"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "opening" not in flat
    assert "8793" in result.output
    assert not opened["native"] and not opened["web"], "must not attempt to open anything"


def test_gui_attach_without_no_browser_still_opens(running, monkeypatch):
    opened = {"native": False, "web": False}
    monkeypatch.setattr("localm.appface.run_native_window",
                        lambda *a, **k: opened.__setitem__("native", True) or False)
    monkeypatch.setattr("webbrowser.open",
                        lambda *a, **k: opened.__setitem__("web", True))
    result = CliRunner().invoke(guicli.main, [])
    assert result.exit_code == 0, result.output
    assert opened["native"], "should try a native window first"
    assert opened["web"], "should fall back to the browser when no native window"


def _serve(args):
    from localm.cli import main as root
    return CliRunner().invoke(root, ["serve", *args])


def test_serve_explicit_conflicting_options_are_refused_not_attached(running):
    result = _serve(["--no-model", "--port", "8650", "--ctx", "4096", "--mode", "log"])
    flat = _flat(result.output)
    assert result.exit_code == 1, result.output
    assert "cannot apply" in flat
    assert "--port 8650" in flat
    assert "--mode" in flat
    assert "--new" in flat
    assert "attaching" not in flat


def test_serve_without_conflicting_options_still_attaches(running):
    result = _serve(["--no-model", "--port", "8793"])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "cannot apply" not in flat


def test_serve_forwarded_defaults_are_not_conflicts(running):
    # serve always forwards api_mode=True and no_browser=True; neither was typed.
    result = _serve([])
    flat = _flat(result.output)
    assert result.exit_code == 0, result.output
    assert "attaching" in flat
    assert "--api-mode" not in flat


def test_serve_forwards_its_ctx_value_as_the_context_length(monkeypatch):
    """`serve -c 4096` hands the gui command the integer 4096 as ctx."""
    import click
    seen = {}

    @click.command()
    @click.pass_context
    def fake_gui(_c, **kw):
        seen.update(kw)

    for name in ("model", "host", "port", "ctx", "gpu_layers", "no_browser",
                 "no_model", "pull_spec", "debug", "mode", "insecure", "no_tls",
                 "tls_cert", "tls_key", "show_qr", "project", "force_new",
                 "isolated", "api_mode", "mmproj", "device"):
        fake_gui.params.append(click.Option([f"--{name}"]))
    monkeypatch.setattr(guicli, "main", fake_gui)
    result = _serve(["some-model", "-c", "4096", "-g", "0"])
    assert result.exit_code == 0, result.output
    assert seen["ctx"] == 4096
    assert seen["gpu_layers"] == 0
    assert seen["model"] == "some-model"
