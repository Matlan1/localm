# SPDX-License-Identifier: AGPL-3.0-or-later
"""Launch changes who may use localm only when that was asked for in this window."""

from __future__ import annotations

import pytest

from localm import auth, sessions
from localm.config import load_config, update_config
from tests.test_launcher_modes_and_terminal import _app, _launch_capture
from tests.test_launcher_phase3 import _load_launcher

FIRST, SECOND, TYPED = "first-key-1", "second-key-2", "typed-key-3"
_REAL = ("_launch", "_read_access", "_sync_access", "_show_access", "_save_access",
         "_store_require", "_remove_keys")


class _Var:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


@pytest.fixture(autouse=True)
def _own_keys(monkeypatch):
    for name in ("LOCALM_API_KEY", "LOCALM_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    auth.clear_api_key()
    yield
    auth.clear_api_key()


@pytest.fixture
def mod(monkeypatch):
    m = _load_launcher()
    monkeypatch.setattr(m, "save_settings", lambda data: None)
    return m


@pytest.fixture
def window(mod, monkeypatch):
    """Opens a window without Tk that runs the launcher's own launch code.
    ``started`` holds the environment of each start, ``asked`` the titles of the
    questions, ``answers`` what is answered (no when used up)."""
    class Window:
        def __init__(self, network=False, mode="gui"):
            for name in ("model debug port ctx gpu_layers no_browser coder_dir coder_yes "
                         "keep_diagnostics privacy_global privacy_chat privacy_coder "
                         "show_key").split():
                setattr(self, name, _Var(""))
            self.mode, self.host_lan, self.keep_open = _Var(mode), _Var(network), _Var(True)
            self._key_seen, self._require_seen = self._read_access()
            self._removal_open = False
            self.api_key, self.require_auth = _Var(self._key_seen), _Var(self._require_seen)
            self.started, self.asked, self.answers, self.status = [], [], [], ""

        def _build_command(self):
            return ["localm"]

        def _save_privacy_config(self):
            return None

        def _mode_fallback(self, cmd, problem, surface):
            return cmd, None

        def _toggle_key(self):
            pass

        def status_msg(self, text, error=False):
            self.status = text

        def ask(self, title, text, **kw):
            assert kw["default"] == "no"
            self.asked.append(title)
            return self.answers.pop(0) if self.answers else False

    for name in _REAL:
        setattr(Window, name, mod.Launcher.__dict__[name])

    def opened(**kw):
        w = Window(**kw)
        monkeypatch.setattr(mod, "_spawn_detached",
                            lambda cmd, env, **k: w.started.append(env))
        monkeypatch.setattr(mod.messagebox, "askyesno", w.ask)
        return w
    return opened


def _device():
    auth.create_key("phone", ["chat"])


def _devices():
    return len(auth.list_keys())


def _required():
    return load_config().get("require_auth", False)


def _require(on=True):
    update_config(lambda cfg: cfg.update(require_auth=on))


def test_a_key_made_elsewhere_survives_a_launch(window):
    w = window()
    auth.set_api_key(FIRST)
    _device()
    w._launch()
    assert auth.get_api_key() == FIRST and _devices() == 1
    assert w.api_key.get() == FIRST and len(w.started) == 1 and w.asked == []


def test_a_key_replaced_elsewhere_stays_replaced(window):
    auth.set_api_key(FIRST)
    w = window()
    auth.set_api_key(SECOND)
    w._launch()
    assert auth.get_api_key() == w.api_key.get() == SECOND


def test_a_key_removed_elsewhere_stays_removed(window):
    auth.set_api_key(FIRST)
    w = window()
    auth.clear_api_key()
    w._launch()
    assert auth.get_api_key() is None and w.api_key.get() == ""


def test_a_typed_key_is_stored_once_and_not_written_again(window):
    w = window()
    w.api_key.set(TYPED)
    w._launch()
    assert auth.get_api_key() == TYPED
    auth.set_api_key(SECOND)
    w._launch()
    assert auth.get_api_key() == SECOND and len(w.started) == 2


def test_the_server_reads_the_stored_key_itself(window):
    _require()
    w = window()
    w.api_key.set(TYPED)
    w._launch()
    assert not {"LOCALM_API_KEY", "LOCALM_REQUIRE_AUTH"} & set(w.started[0])


def test_the_persons_own_variable_is_passed_on_and_not_stored(window, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", FIRST)
    w = window()
    w._launch()
    assert w.started[0]["LOCALM_API_KEY"] == FIRST and not auth.key_file().exists()


@pytest.mark.parametrize("bad", ["short", "a key with spaces"])
def test_a_key_that_cannot_be_used_stops_the_launch(window, bad):
    auth.set_api_key(FIRST)
    w = window()
    w.api_key.set(bad)
    w._launch()
    assert auth.get_api_key() == FIRST and w.started == []
    assert w.status.startswith("Not launched")


def test_an_emptied_field_asks_and_no_keeps_everything(window, mod):
    auth.set_api_key(FIRST)
    _device()
    w = window()
    w.api_key.set("")
    w._launch()
    assert w.asked == [mod.REMOVE_KEYS_QUESTION[0]] and w.started == []
    assert auth.get_api_key() == w.api_key.get() == FIRST and _devices() == 1


def test_yes_removes_every_key_and_signs_browsers_out(window, monkeypatch):
    auth.set_api_key(FIRST)
    _device()
    out = []
    monkeypatch.setattr(sessions, "revoke_all", lambda: out.append(1) or 0)
    w = window()
    w.api_key.set("")
    w.answers = [True]
    w._launch()
    assert not auth.any_key_configured() and out == [1] and len(w.started) == 1


@pytest.mark.parametrize("stored", [True, False])
def test_a_required_key_is_asked_about_too(window, mod, stored):
    """*stored* False: the box was only ticked in this window."""
    auth.set_api_key(FIRST)
    _require(stored)
    w = window()
    w.require_auth.set(True)
    w.api_key.set("")
    w.answers = [True, False]
    w._launch()
    assert w.asked == [mod.REMOVE_KEYS_QUESTION[0], mod.REQUIRE_OFF_QUESTION[0]]
    assert auth.get_api_key() == FIRST and _required() is stored and w.started == []
    w.api_key.set("")
    w.answers = [True, True]
    w._launch()
    assert not auth.any_key_configured() and _required() is False
    assert w.require_auth.get() is False and len(w.started) == 1


def test_a_key_the_environment_demands_is_not_removed(window, mod, monkeypatch):
    auth.set_api_key(FIRST)
    monkeypatch.setenv("LOCALM_REQUIRE_AUTH", "1")
    w = window()
    w.api_key.set("")
    w._launch()
    assert w.status == mod.KEY_DEMANDED_TEXT and w.asked == [] and w.started == []
    assert auth.get_api_key() == w.api_key.get() == FIRST


def test_a_key_that_survives_keeps_the_requirement_and_stops_the_launch(window, monkeypatch):
    auth.set_api_key(FIRST)
    _device()
    _require()
    w = window()
    w.api_key.set("")
    w.answers = [True, True]
    with monkeypatch.context() as m:
        def only_the_owner_key():
            auth.key_file().unlink()
            return [{"what": "the keystore", "path": "X", "error": "PermissionError"}]
        m.setattr(auth, "clear_api_key", only_the_owner_key)
        w._launch()
    assert w.started == [] and "the keystore: X" in w.status and _required() is True
    w.answers = [True, True]
    w._launch()                     # asked again, although the field is empty by now
    assert len(w.asked) == 4 and not auth.any_key_configured() and len(w.started) == 1


def test_leftovers_that_let_nobody_in_do_not_lock_everybody_out(window, monkeypatch):
    auth.set_api_key(FIRST)
    _require()
    w = window()
    w.api_key.set("")
    w.answers = [True, True]
    real = auth.clear_api_key
    monkeypatch.setattr(auth, "clear_api_key", lambda: real() + [
        {"what": "the owner key derivation records", "path": "X", "error": "OSError"}])
    w._launch()
    assert w.started == [] and "derivation records" in w.status and _required() is False
    w._launch()
    assert len(w.started) == 1


def test_browsers_still_signed_in_stop_the_launch_without_locking_out(window, monkeypatch):
    auth.set_api_key(FIRST)
    _require()
    monkeypatch.setattr(sessions, "revoke_all", lambda: None)
    w = window()
    w.api_key.set("")
    w.answers = [True, True]
    w._launch()
    assert w.started == [] and sessions.REVOKE_FAILURE_LABEL in w.status
    assert _required() is False and not auth.any_key_configured()
    w.answers = [True]
    w._launch()
    assert w.started == []          # asked and tried again, not skipped
    w._launch()
    w._launch()
    assert len(w.started) == 1      # after a no the next launch starts


def test_a_failed_save_stops_the_launch(window, monkeypatch):
    def refuse(_key):
        raise PermissionError("held open")
    monkeypatch.setattr(auth, "set_api_key", refuse)
    w = window()
    w.api_key.set(TYPED)
    w._launch()
    assert w.started == [] and "held open" in w.status


def test_only_a_changed_box_is_written(window):
    w = window()
    _require()
    w._launch()
    assert _required() is True and w.require_auth.get() is True
    w.require_auth.set(False)
    w._launch()
    assert _required() is False


def test_a_network_launch_uses_the_key_made_elsewhere(window):
    w = window(network=True)
    auth.set_api_key(SECOND)
    w._launch()
    assert auth.get_api_key() == w.api_key.get() == SECOND


def test_requiring_a_key_without_one_is_refused(window):
    w = window()
    w.require_auth.set(True)
    w._launch()
    assert w.started == [] and _required() is False and "Require a key" in w.status


def test_a_made_key_is_shown_when_the_requirement_cannot_be_saved(window, monkeypatch):
    def refuse(_on):
        raise PermissionError("held open")
    w = window(network=True)
    monkeypatch.setattr(w, "_store_require", refuse, raising=False)
    w.require_auth.set(True)
    w._launch()
    assert w.started == [] and "held open" in w.status
    assert w.api_key.get() == auth.get_api_key() and w.show_key.get() is True


def test_without_localm_a_network_launch_says_why_it_does_not_start(window, mod, monkeypatch):
    monkeypatch.setattr(mod, "_auth", lambda: None)
    w = window(network=True)
    w._launch()
    assert w.started == [] and "could not be imported" in w.status


@pytest.mark.parametrize("mode", ["gui", "serve"])
def test_a_network_launch_without_a_key_makes_and_shows_one(window, mode):
    w = window(network=True, mode=mode)
    w._launch()
    assert len(auth.get_api_key()) >= 20 and w.api_key.get() == auth.get_api_key()
    assert w.show_key.get() is True and "shown above" in w.status


def test_an_emptied_field_on_a_network_launch_gets_a_new_owner_key_only(window):
    auth.set_api_key(FIRST)
    _device()
    w = window(network=True)
    w.api_key.set("")
    w._launch()
    assert w.asked == [] and _devices() == 1
    assert auth.get_api_key() not in (None, FIRST) and w.api_key.get() == auth.get_api_key()


def test_the_window_shows_the_stored_key_again_on_focus(mod, monkeypatch, tmp_path):
    app = _app(mod, monkeypatch, tmp_path)
    try:
        auth.set_api_key(FIRST)
        app.event_generate("<FocusIn>")
        app.update()
        assert app.api_key.get() == FIRST
        app.api_key.set(TYPED)
        auth.set_api_key(SECOND)
        app.event_generate("<FocusIn>")
        app.update()
        assert app.api_key.get() == TYPED
        _launch_capture(mod, monkeypatch, app)
        assert auth.get_api_key() == TYPED
    finally:
        app.destroy()


def test_a_key_from_the_environment_cannot_be_edited_here(mod, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALM_API_KEY", FIRST)
    monkeypatch.setenv("LOCALM_REQUIRE_AUTH", "1")
    app = _app(mod, monkeypatch, tmp_path)
    try:
        app._set_busy(True)
        app._set_busy(False)
        states = [str(w.cget("state")) for w in (app.key_entry, app.gen_btn, app.clear_btn)]
        assert states == ["disabled"] * 3
        assert str(app.key_text.cget("text")) == mod.ENV_KEY_TEXT
        assert "disabled" in str(app.require_box.cget("state"))
        assert "LOCALM_REQUIRE_AUTH" in str(app.require_box.cget("text"))
    finally:
        app.destroy()
