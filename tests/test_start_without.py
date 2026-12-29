# SPDX-License-Identifier: AGPL-3.0-or-later
"""A server start with a broken setting or file: what it goes without, and what it says."""

import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import click
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm import datawait, startnotes, tls
from localm.cli import _core
from localm.config import home_dir
from localm.console import console

# The real checks, taken before the fixture that makes a test's start typed.
_REAL_CAN_ASK = startnotes.can_ask
# The real list writer, taken before the fixture that keeps a test's start from writing it.
_record = datawait.record
_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_start_marks(monkeypatch):
    """No mark of a restart, watchdog, update or launcher start is set, before a test and
    after it."""
    for name in (startnotes.NOT_TYPED_ENV, "LOCALM_CRASH_WATCHDOG_HISTORY",
                 "LOCALM_UPDATE_STARTED", "LOCALM_UPDATE_SERVED", "LOCALM_PORT_UNCHOSEN"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _kinds():
    return [n["kind"] for n in startnotes.notes()]


# ------------------------------------------------------------------ #
#  Typed or not                                                       #
# ------------------------------------------------------------------ #

def test_a_start_at_a_terminal_with_no_marks_is_typed():
    startnotes.read_typed()
    assert startnotes.typed()


@pytest.mark.parametrize("mark", ["LOCALM_NOT_TYPED", "LOCALM_RESTART_IN_PROGRESS",
                                  "LOCALM_CRASH_WATCHDOG_HISTORY", "LOCALM_UPDATE_STARTED"])
def test_a_start_a_program_made_is_not_typed(monkeypatch, mark):
    monkeypatch.setenv(mark, "1")
    startnotes.read_typed()
    assert not startnotes.typed()
    assert ("LOCALM_NOT_TYPED" in os.environ) is False


@pytest.mark.parametrize("name, value", [("can_ask", False), ("_console_of_its_own", True)])
def test_a_start_without_a_terminal_of_a_person_is_not_typed(monkeypatch, name, value):
    monkeypatch.setattr(startnotes, name, lambda: value)
    startnotes.read_typed()
    assert not startnotes.typed()


def test_the_null_device_is_not_a_terminal():
    code = "from localm import startnotes; raise SystemExit(0 if not startnotes.can_ask() else 1)"
    proc = subprocess.run([sys.executable, "-P", "-c", code], stdin=subprocess.DEVNULL,
                          env={**os.environ, "PYTHONPATH": str(_REPO)}, timeout=60)
    assert proc.returncode == 0
    assert _REAL_CAN_ASK is not None


# ------------------------------------------------------------------ #
#  Certificate                                                        #
# ------------------------------------------------------------------ #

def _resolve(cert, key, host="127.0.0.1"):
    return _core._resolve_tls(host, no_tls=False, tls_cert=str(cert), tls_key=str(key))


def _loads(cert, key):
    import ssl
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(cert, key)


def test_a_damaged_certificate_of_the_command_line_is_replaced_also_on_loopback(tmp_path):
    (tmp_path / "c.pem").write_text("not a certificate", encoding="ascii")
    (tmp_path / "k.pem").write_text("not a key", encoding="ascii")
    cert, key = _resolve(tmp_path / "c.pem", tmp_path / "k.pem")
    assert Path(cert).parent == tls.tls_dir(home_dir())
    _loads(cert, key)
    assert _kinds() == ["tls_own_unused"]


def test_a_certificate_that_is_gone_is_replaced_when_nobody_typed_the_start(tmp_path, monkeypatch):
    monkeypatch.setattr(startnotes, "_typed", False)
    cert, key = _resolve(tmp_path / "gone.pem", tmp_path / "gone.key")
    _loads(cert, key)
    assert _kinds() == ["tls_own_unused"]


def test_a_certificate_that_is_gone_answers_a_typed_start_with_the_mistake(tmp_path):
    with pytest.raises(click.UsageError, match="gone.pem"):
        _resolve(tmp_path / "gone.pem", tmp_path / "gone.key")


def test_a_key_with_a_password_and_no_terminal_is_not_used(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives import serialization
    pair = tls.ensure_cert(tmp_path / "other")
    key = serialization.load_pem_private_key(Path(pair[1]).read_bytes(), password=None)
    locked = tmp_path / "locked.key"
    locked.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"secret")))
    assert _resolve(pair[0], locked) == (pair[0], str(locked))
    monkeypatch.setattr(startnotes, "can_ask", lambda: False)
    cert, _key = _resolve(pair[0], locked)
    assert cert != pair[0]
    assert _kinds() == ["tls_own_unused"]


def test_a_damaged_built_in_ca_is_replaced_and_the_old_files_are_kept():
    home = home_dir()
    _core._built_in_tls("0.0.0.0")
    tls.ca_cert_path(home).write_text("damaged", encoding="ascii")
    (tls.tls_dir(home) / "server.crt").unlink()
    cert, key = _core._built_in_tls("0.0.0.0")
    _loads(cert, key)
    kept = [p for p in tls.tls_dir(home).iterdir() if p.name.startswith("old-")]
    assert len(kept) == 1
    assert (kept[0] / "ca.crt").read_text(encoding="ascii") == "damaged"
    assert _kinds() == ["tls_new"]


@pytest.mark.parametrize("trouble", ["damaged", "of another certificate"])
def test_a_server_key_that_does_not_fit_is_replaced(tmp_path, trouble):
    home = home_dir()
    cert, key = tls.ensure_cert(home)
    if trouble == "damaged":
        Path(key).write_text("damaged", encoding="ascii")
    else:
        Path(key).write_bytes(Path(tls.ensure_cert(tmp_path / "other")[1]).read_bytes())
    _loads(*tls.ensure_cert(home))


def test_a_ca_that_cannot_be_read_gets_a_stand_in_and_stays_as_it_is(monkeypatch):
    home = home_dir()
    real = tls.ensure_cert

    def ensure(where, **kwargs):
        if Path(where) == home:
            raise tls.CAUnusable("cannot read")
        return real(where, **kwargs)

    monkeypatch.setattr(tls, "ensure_cert", ensure)
    cert, key = _core._built_in_tls("0.0.0.0")
    assert (home / "tmp") in Path(cert).parents
    _loads(cert, key)
    assert not tls.ca_cert_path(home).exists()
    assert _kinds() == ["tls_stand_in"]


def test_a_ca_another_server_just_made_is_not_moved_aside():
    home = home_dir()
    tls.ensure_cert(home)
    before = tls.ca_cert_path(home).read_bytes()
    assert tls.set_aside(home) is None
    assert tls.ca_cert_path(home).read_bytes() == before


def test_a_damaged_ca_that_cannot_be_moved_gets_a_stand_in(monkeypatch):
    home = home_dir()
    _core._built_in_tls("0.0.0.0")
    tls.ca_cert_path(home).write_text("damaged", encoding="ascii")
    (tls.tls_dir(home) / "server.crt").unlink()

    def refused(_home):
        raise PermissionError("access is denied")

    monkeypatch.setattr(tls, "set_aside", refused)
    cert, key = _core._built_in_tls("0.0.0.0")
    assert (home / "tmp") in Path(cert).parents
    _loads(cert, key)
    assert _kinds() == ["tls_stand_in"]


def test_a_key_password_is_not_asked_for_in_a_hidden_console(tmp_path, monkeypatch):
    (tmp_path / "c.pem").write_text("cert", encoding="ascii")
    (tmp_path / "k.pem").write_text("-----BEGIN ENCRYPTED PRIVATE KEY-----", encoding="ascii")
    monkeypatch.setattr(startnotes, "_typed", False)
    assert _core._pair_problem(str(tmp_path / "c.pem"), str(tmp_path / "k.pem")) is None
    monkeypatch.setenv("LOCALM_OWN_CONSOLE", "1")
    kind, _what = _core._pair_problem(str(tmp_path / "c.pem"), str(tmp_path / "k.pem"))
    assert kind == "damaged"


@pytest.mark.parametrize("name, terminal", [
    ("\\msys-1888ae32e00d56aa-pty0-from-master", True),
    ("\\cygwin-e022582115c10879-pty4-from-master", True),
    ("\\msys-1888ae32e00d56aa-pty0-to-master", False),
    ("\\Device\\NamedPipe\\other", False),
])
def test_the_pipe_of_a_git_bash_window_is_known_by_its_name(name, terminal):
    assert bool(startnotes._TERMINAL_PIPE.search(name)) is terminal


def test_the_batch_file_keeps_its_mark_out_of_the_window_it_ran_in():
    lines = (_REPO / "localm.bat").read_text(encoding="utf-8").splitlines()
    assert lines.index("setlocal") < lines.index('set "LOCALM_NOT_TYPED=1"')


# ------------------------------------------------------------------ #
#  Model list                                                         #
# ------------------------------------------------------------------ #

def _damaged_list():
    from localm import config
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = config.MODELS_DIR / "small.gguf"
    model.write_bytes(b"GGUF" + bytes(4096))
    os.utime(model, (time.time() - 60, time.time() - 60))
    config.REGISTRY_FILE.write_text("{ broken", encoding="utf-8")
    config.REGISTRY_FILE.with_name("registry.json.bak").write_text("{ broken", encoding="utf-8")
    return config.REGISTRY_FILE


def test_a_damaged_model_list_and_backup_are_set_aside_and_the_folder_read_again(monkeypatch):
    from localm import config
    from localm.plugins.gui import cli as guicli
    registry = _damaged_list()
    monkeypatch.setattr("localm.model_manager.MODELS_DIR", config.MODELS_DIR)
    monkeypatch.setattr("localm.model_manager.registry.REGISTRY_FILE", config.REGISTRY_FILE)
    guicli._sync_models_folder(console)
    kept = sorted(p.name for p in registry.parent.glob("registry.json*.unreadable-*"))
    assert len(kept) == 2
    assert "small" in json.loads(registry.read_text(encoding="utf-8"))
    assert _kinds() == ["model_list_new"]


@pytest.mark.parametrize("trouble", ["held", "denied"])
def test_a_model_list_that_cannot_be_used_is_left_alone(monkeypatch, trouble):
    from localm import config
    from localm.plugins.gui import cli as guicli
    registry = _damaged_list()

    def denied(**_kwargs):
        raise PermissionError("access is denied")

    if trouble == "held":
        monkeypatch.setattr(config, "registry_lock_busy", lambda *a, **k: True)
    else:
        monkeypatch.setattr("localm.model_manager.sync_models_dir", denied)
    guicli._sync_models_folder(console)
    assert registry.read_text(encoding="utf-8") == "{ broken"
    assert _kinds() == ["model_list_unread"]


def test_a_model_list_with_a_good_backup_is_not_set_aside():
    from localm import config
    registry = _damaged_list()
    registry.with_name("registry.json.bak").write_text("{}", encoding="utf-8")
    assert config.set_aside_damaged_registry() == []
    assert registry.exists()


# ------------------------------------------------------------------ #
#  Data folder                                                        #
# ------------------------------------------------------------------ #

@pytest.fixture
def install(tmp_path, monkeypatch):
    root, data = tmp_path / "clone", tmp_path / "data"
    root.mkdir()
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setattr(datawait, "_STEP_S", 0.01)
    return root, data


def test_a_data_folder_never_used_is_not_waited_for(install):
    root, data = install
    assert datawait.configured_folder(root) == data
    assert not datawait.is_missing(data, root)


def test_an_empty_folder_that_was_in_use_is_waited_for(install, capsys):
    root, data = install
    (data / "registry.json").write_text("{}", encoding="utf-8")
    _record(data, root)
    (data / "registry.json").unlink()
    assert datawait.is_missing(data, root)
    back = threading.Timer(0.2, (data / "config.json").write_text, args=("{}",))
    back.start()
    try:
        datawait.wait(root)
    finally:
        back.cancel()
    assert (data / "config.json").is_file()
    assert "Waiting for the data folder" in capsys.readouterr().err


@pytest.mark.parametrize("holds", [".localm-data", "config.json", "registry.json"])
def test_a_used_folder_that_holds_data_is_not_waited_for(install, holds):
    root, data = install
    (data / holds).write_text("{}", encoding="utf-8")
    _record(data, root)
    assert str(data) in (root / datawait.SEEN).read_text(encoding="utf-8").replace("\\\\", "\\")
    assert not datawait.is_missing(data, root)


def test_an_empty_folder_is_not_listed_and_gets_no_file(install):
    root, data = install
    _record(data, root)
    assert list(data.iterdir()) == []
    assert not (root / datawait.SEEN).exists()


def test_an_empty_folder_is_waited_for_however_its_path_is_written(install, monkeypatch):
    root, data = install
    spelled = data.parent / "other" / ".." / data.name
    (data.parent / "other").mkdir()
    (data / "config.json").write_text("{}", encoding="utf-8")
    _record(spelled, root)
    (data / "config.json").unlink()
    assert datawait.is_missing(data, root)


def test_a_server_start_waits_before_the_configuration_is_read(tmp_path):
    data = tmp_path / "data"
    code = "\n".join([
        "import sys",
        "from localm import datawait",
        "datawait.wait = lambda root=None: print('config read:', 'localm.config' in sys.modules)",
        "sys.argv = ['localm', 'gui']",
        "import localm.cli",
    ])
    proc = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(_REPO), "LOCALM_HOME": str(data)},
                          stdin=subprocess.DEVNULL, timeout=120)
    assert "config read: False" in proc.stdout, proc.stderr


# ------------------------------------------------------------------ #
#  Plugin that ends the start                                         #
# ------------------------------------------------------------------ #

def _manager(tmp_path, body):
    from localm.plugins.engine import PluginManager
    plugins = tmp_path / "plugins"
    folder = plugins / "alpha"
    folder.mkdir(parents=True)
    (folder / "plugin.toml").write_text(
        '[plugin]\nname = "alpha"\nscope = "alpha"\nregister = "plug"\n', encoding="utf-8")
    (folder / "plug.py").write_text(body, encoding="utf-8")
    manager = PluginManager(FastAPI(), external_root=plugins, builtin_root=None)
    return manager


def test_the_mark_of_a_load_that_ended_the_process_names_the_plugin():
    code = ("import os\nfrom localm.plugins import loadmark\n"
            "with loadmark.loading('alpha'):\n    os._exit(3)\n")
    proc = subprocess.run([sys.executable, "-P", "-c", code], timeout=120,
                          env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert proc.returncode == 3
    from localm.plugins import loadmark
    assert loadmark.take_blamed() == ["alpha"]
    assert loadmark.take_blamed() == []


def test_closing_the_console_window_during_a_load_blames_nothing(monkeypatch):
    from localm import winconsole
    from localm.plugins import loadmark
    closers = []
    monkeypatch.setattr(winconsole, "_install_handler", lambda cleanup: closers.append(cleanup) or True)
    monkeypatch.setattr(loadmark, "_watching", False)
    with loadmark.loading("alpha"):
        marks = list(loadmark._held)
        closers[0]()
        assert [m.exists() for m in marks] == [False]


def test_a_stop_after_a_long_load_leaves_the_mark_and_names_the_plugin(monkeypatch, capsys):
    from localm.plugins import loadmark
    monkeypatch.setattr(loadmark, "_SLOW_S", 0.05)
    with pytest.raises(KeyboardInterrupt):
        with loadmark.loading("alpha"):
            mark, = loadmark._held
            time.sleep(0.4)
            raise KeyboardInterrupt
    assert json.loads(mark.read_text(encoding="utf-8"))["name"] == "alpha"
    assert "The plugin alpha has been loading for" in capsys.readouterr().err
    mark.unlink()


def test_a_long_load_that_ends_well_leaves_no_mark(monkeypatch):
    from localm.plugins import loadmark
    monkeypatch.setattr(loadmark, "_SLOW_S", 0.05)
    with loadmark.loading("alpha"):
        time.sleep(0.4)
        folder = loadmark._folder()
    assert list(folder.glob("plugin-loading-*")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="sends a stop signal to a child")
@pytest.mark.parametrize("slow_after, blamed", [(0.2, ["alpha"]), (60.0, [])])
def test_a_stop_signal_during_a_load_blames_only_a_long_one(slow_after, blamed):
    from localm.plugins import loadmark
    code = "\n".join([
        "import time",
        "from localm.plugins import loadmark",
        f"loadmark._SLOW_S = {slow_after}",
        "with loadmark.loading('alpha'):",
        "    print('loading', flush=True)",
        "    time.sleep(60)"])
    child = subprocess.Popen([sys.executable, "-P", "-c", code], stdout=subprocess.PIPE, text=True,
                             env={**os.environ, "PYTHONPATH": str(_REPO)})
    try:
        assert child.stdout.readline().strip() == "loading"
        time.sleep(1.0)
        child.terminate()
        child.wait(30)
    finally:
        child.kill()
    assert loadmark.take_blamed() == blamed


def test_a_load_that_is_interrupted_blames_nothing():
    from localm.plugins import loadmark
    with pytest.raises(KeyboardInterrupt):
        with loadmark.loading("alpha"):
            raise KeyboardInterrupt
    assert loadmark.take_blamed() == []


def test_a_plugin_that_ended_a_start_stays_off_until_it_is_turned_on(tmp_path, monkeypatch):
    from localm.plugins import loadmark
    manager = _manager(tmp_path, "def register(host):\n    pass\n")
    manager.discover()
    manager._set_enabled("alpha", True)
    monkeypatch.setattr(loadmark, "take_blamed", lambda: ["alpha"])
    manager._leave_out_blamed()
    assert "alpha" not in manager._enabled_set()
    monkeypatch.setattr(loadmark, "take_blamed", lambda: [])
    startnotes._notes.clear()
    manager._leave_out_blamed()
    assert startnotes.notes() == [{"kind": "plugin_off", "params": {"name": "alpha"}}]
    manager._set_enabled("alpha", True)
    assert startnotes.notes() == []
    assert loadmark.kept_off() == []


def test_turning_a_plugin_on_holds_the_mark_while_it_loads(tmp_path, monkeypatch):
    from localm.plugins import loadmark
    body = ("from localm.plugins import loadmark\n"
            "def register(host):\n    assert len(loadmark._held) == 1\n")
    manager = _manager(tmp_path, body)
    manager.discover()
    manager.enable("alpha")
    assert "alpha" in manager._loaded
    assert loadmark._held == set()


def test_a_plugin_that_calls_exit_in_register_leaves_nothing_mounted(tmp_path):
    body = ("import sys\nfrom fastapi import APIRouter\n"
            "def register(host):\n    r = APIRouter()\n"
            "    r.add_api_route('/api/alpha/x', lambda: 1)\n"
            "    host.mount_router(r)\n    sys.exit(7)\n")
    manager = _manager(tmp_path, body)
    manager.discover()
    manager._set_enabled("alpha", True)
    manager.load_enabled()
    assert "7" in manager._errors["alpha"]
    assert not any(getattr(route, "path", "") == "/api/alpha/x" for route in manager.app.routes)


def test_a_plugin_that_calls_exit_while_loading_does_not_end_the_start(tmp_path):
    manager = _manager(tmp_path, "import sys\nsys.exit(7)\n")
    manager.discover()
    manager._set_enabled("alpha", True)
    manager.load_enabled()
    assert "alpha" in manager._errors


# ------------------------------------------------------------------ #
#  Update program                                                     #
# ------------------------------------------------------------------ #

def _update_program(monkeypatch, writes, *, before=(), answers_at=None, new_pid=4242):
    """The update program's wait for the new version, with a data folder that holds
    *before* and gets *writes* when the server starts: (outcome, addresses asked)."""
    from localm.update_mechanism import applier
    run = home_dir() / "run"
    run.mkdir(parents=True, exist_ok=True)
    for name, entry in before:
        (run / name).write_text(entry, encoding="utf-8")
    asked = []

    class Process:
        def poll(self):
            return 1 if len(asked) > 3 else None

    def launch(_more):
        for name, entry in writes:
            (run / name).write_text(entry, encoding="utf-8")
        return Process(), None

    def whoami(url):
        asked.append(url)
        if url != answers_at:
            raise OSError("nothing there")
        return "9.9"

    monkeypatch.setattr(applier, "is_older", lambda root, update_id: False)
    one = applier.Applier(home_dir(), "20260101-000000-abcdef", {
        "new": "9.9", "watch": {"host": "127.0.0.1", "port": 1111, "scheme": "http"}},
        relaunch=["x"])
    monkeypatch.setattr(one, "_end_restarted", lambda: None)
    monkeypatch.setattr(one, "_launch", launch)
    # The server's process runs for the first four asks, then it has ended.
    monkeypatch.setattr(one, "_new",
                        lambda procs: [] if len(asked) > 3 else [SimpleNamespace(pid=new_pid)])
    monkeypatch.setattr(one, "say", lambda *a, **k: None)
    monkeypatch.setattr(applier, "whoami", whoami)
    monkeypatch.setattr(applier, "GONE_S", 0.0)
    return one._start_new(), asked


def _entry(port=2222, host="127.0.0.1", scheme="http", pid=4242, version="9.9"):
    return json.dumps({"pid": pid, "port": port, "host": host, "scheme": scheme,
                       "version": version, "token": "secret"})


@pytest.mark.parametrize("name, entry, url", [
    ("a.json", _entry(), "http://127.0.0.1:2222/whoami"),
    ("a.json", _entry(host="192.0.2.7", scheme="https", port=1111),
     "https://192.0.2.7:1111/whoami"),
    ("a.json", _entry(host="0.0.0.0"), "http://127.0.0.1:2222/whoami"),
    ("a.hold", _entry(port=3333), "http://127.0.0.1:3333/whoami"),
])
def test_the_update_program_asks_where_the_new_servers_entry_says(monkeypatch, name, entry, url):
    outcome, asked = _update_program(monkeypatch, [(name, entry)], answers_at=url)
    assert outcome is None
    assert asked == [url]


@pytest.mark.parametrize("before, writes", [
    ([("old.json", _entry(port=9999, version="9.8"))], []),
    ([], []),
    ([], [("other.json", _entry(pid=5))]),
    ([], [("broken.json", "{")]),
])
def test_without_an_entry_of_the_new_server_the_address_before_the_update_is_asked(
        monkeypatch, before, writes):
    url = "http://127.0.0.1:1111/whoami"
    outcome, asked = _update_program(monkeypatch, writes, before=before, answers_at=url)
    assert outcome is None
    assert asked == [url]


# ------------------------------------------------------------------ #
#  A taken port                                                       #
# ------------------------------------------------------------------ #

def test_a_port_that_may_not_be_bound_is_not_waited_for(monkeypatch):
    from localm import netlisten
    from localm.plugins.gui import cli as guicli

    def refused(host, port):
        raise PermissionError(errno.EACCES, "not allowed")

    monkeypatch.setattr("localm.config.port_in_use", lambda *a, **k: False)
    monkeypatch.setattr(netlisten, "create_listen_socket", refused)
    assert not guicli._port_taken(80, "127.0.0.1")


@pytest.mark.parametrize("app, secure, found", [
    ("localm", True, True), ("localm", False, True), ("something", True, False)])
def test_a_localm_on_a_port_is_known_whatever_its_certificate(tmp_path, app, secure, found):
    import http.server
    import ssl

    from localm.plugins.gui import cli as guicli

    class Whoami(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = json.dumps({"app": app}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Whoami)
    if secure:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*tls.ensure_cert(tmp_path / "elsewhere"))
        server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert guicli._held_by_localm(server.server_address[1], "127.0.0.1") is found
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ #
#  What the page is told                                              #
# ------------------------------------------------------------------ #

def test_the_page_is_told_what_the_start_went_without():
    from localm.plugins.gui.routes import system
    startnotes.note("port_moved", "moved", port=1, instead=2)
    app = FastAPI()
    system.register(app, MagicMock())
    body = TestClient(app).get("/api/start-notes").json()
    assert body == {"notes": [{"kind": "port_moved", "params": {"port": 1, "instead": 2}}]}
