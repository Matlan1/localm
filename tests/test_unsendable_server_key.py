"""A server key that cannot be sent in a request header is neither sent nor printed
by LocaLM's own commands."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import localm.config as cfg
from localm import auth
from localm.debuglog import logger

REPO = Path(__file__).resolve().parents[1]
SECRET = "owner-secret-part"
BAD = {"a line break": SECRET + "\nsecond-line", "a control character": SECRET + "\x07x",
       "a character outside Latin-1": SECRET + "-\u0142"}


@pytest.fixture
def said(monkeypatch, tmp_path):
    """The warnings logged, in a home with no key yet."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(auth, "_unsendable_said", False)
    lines: list = []

    class Kept(logging.Handler):
        def emit(self, record):
            if record.levelno >= logging.WARNING:
                lines.append(record.getMessage())

    handler = Kept()
    logger.addHandler(handler)
    yield lines
    logger.removeHandler(handler)


@pytest.mark.parametrize("what", list(BAD))
@pytest.mark.parametrize("source", ["LOCALM_API_KEY", "auth.key"])
def test_it_is_not_sent_and_said_once(said, monkeypatch, what, source):
    if source == "auth.key":
        auth.key_file().write_text(BAD[what], encoding="utf-8")
    else:
        monkeypatch.setenv("LOCALM_API_KEY", BAD[what])
    assert auth.get_api_key() == BAD[what]
    assert auth.sendable_api_key() is None
    assert auth.resolve_bearer_token("instance-token") is None
    assert auth.resolve_bearer_headers("instance-token") == {}
    assert len(said) == 1, said
    assert source in said[0] and what in said[0] and SECRET not in said[0]
    assert ("in the browser works" in said[0]) is (what == "a character outside Latin-1")


def test_a_latin_1_key_goes_out_as_it_is(said, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", "owner-caf\u00e9-key")
    assert auth.resolve_bearer_headers() == {"Authorization": "Bearer owner-caf\u00e9-key"}
    assert said == []


@pytest.fixture
def server():
    """A server that refuses every request and keeps the headers it got."""
    seen: list = []

    class Refuse(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(dict(self.headers))
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

    made = ThreadingHTTPServer(("127.0.0.1", 0), Refuse)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{made.server_port}", seen
    made.shutdown()


@pytest.mark.parametrize("what", list(BAD))
def test_the_media_unload_prints_no_key(said, monkeypatch, server, capsys, what):
    from localm.media.comfy_client import _localm_unload

    url, seen = server
    monkeypatch.setenv("LOCALM_API_KEY", BAD[what])
    failed: list = []
    assert _localm_unload(url, on_failure=failed.append) is None
    assert seen and "Authorization" not in seen[0]
    assert failed and "401" in failed[0]
    out = capsys.readouterr()
    assert SECRET not in out.out + out.err + "".join(said + failed)


@pytest.mark.parametrize("what", list(BAD))
def test_a_rag_query_prints_no_key(said, monkeypatch, server, what):
    from localm.cli.rag import _cli_rag_embed_fn

    url, seen = server
    monkeypatch.setenv("LOCALM_API_KEY", BAD[what])
    with pytest.raises(Exception) as raised:
        _cli_rag_embed_fn(url)(["x"])
    assert "401" in str(raised.value) and SECRET not in str(raised.value) + "".join(said)
    assert "Authorization" not in seen[0]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("source", ["LOCALM_API_KEY", "auth.key"])
def test_serve_gui_and_stop_print_no_key(tmp_path, source):
    home = tmp_path / "home"
    home.mkdir()
    env = dict(os.environ, LOCALM_HOME=str(home), PYTHONUTF8="1", PYTHONPATH=str(REPO))
    env.pop("LOCALM_API_KEY", None)
    key = BAD["a line break"]
    if source == "auth.key":
        (home / "auth.key").write_text(key, encoding="utf-8")
    else:
        env["LOCALM_API_KEY"] = key
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    localm = [sys.executable, "-c", "from localm.cli import console_main; console_main()"]

    def command(*args) -> str:
        done = subprocess.run(localm + list(args), env=env, cwd=tmp_path, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=90, **flags)
        return done.stdout + done.stderr

    port = _free_port()
    console = tmp_path / "serve.log"
    with console.open("w", encoding="utf-8") as out:
        running = subprocess.Popen(localm + ["serve", "--no-model", "--port", str(port)], env=env,
                                   cwd=tmp_path, stdout=out, stderr=subprocess.STDOUT, **flags)
        try:
            end = time.monotonic() + 90
            while time.monotonic() < end and running.poll() is None:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                except OSError:
                    time.sleep(0.5)
            assert running.poll() is None, console.read_text(encoding="utf-8")
            attached = command("gui", "--no-browser", "--no-model")
            stopped = command("stop")
        finally:
            if running.poll() is None:
                import psutil
                for process in psutil.Process(running.pid).children(recursive=True):
                    process.kill()
                running.kill()
            running.wait(timeout=30)
    served = console.read_text(encoding="utf-8")
    for text in (served, attached, stopped):
        assert SECRET not in text, text
    assert "holds a line break" in served, served
