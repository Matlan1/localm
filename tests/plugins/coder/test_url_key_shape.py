"""A key for a server given by address is sent only when a request header can
hold it, and is never printed back."""

from __future__ import annotations

import socket
import threading

import pytest
from click.testing import CliRunner

from localm.inference.http_engine import HttpEngine
from localm.inference.server_switch import switch_server_model
from localm.model_source_credentials import header_key
from localm.plugins.coder.backends.http import CoderAuthError, HTTPBackend

SECRET = "sk-fake-FIRSTPART"
BAD = [f"{SECRET}\nSECONDPART", f"{SECRET}\r\nX-Evil: 1", f"{SECRET}\u0142", f"{SECRET}\x00", f"{SECRET}\x7f"]
BAD_IDS = ["line-break", "header-injection", "not-latin-1", "nul", "delete"]
CLOSED = "http://127.0.0.1:9/v1"


def _clean(said: str) -> None:
    assert "FIRSTPART" not in said and "SECONDPART" not in said
    assert "cannot be sent" in said


@pytest.mark.parametrize("key", BAD, ids=BAD_IDS)
def test_a_key_that_cannot_be_sent_is_refused_without_being_quoted(key):
    with pytest.raises(ValueError) as raised:
        header_key(key)
    _clean(f"{raised.value!s} {raised.value!r}")


def test_outer_line_breaks_are_taken_off_and_blanks_are_kept():
    assert header_key("\r\nabc\r\n") == "abc"
    assert header_key("abc \n") == "abc "
    assert header_key("abc ") == "abc "
    assert header_key(" a b\tc") == " a b\tc"
    assert header_key("  abc", alone=True) == "abc"
    assert header_key("\xa0abc", alone=True) == "abc"
    assert header_key("\u00fc-key") == "\u00fc-key"


@pytest.mark.parametrize("key", BAD, ids=BAD_IDS)
@pytest.mark.parametrize("anthropic", [False, True], ids=["bearer", "x-api-key"])
def test_the_coder_backend_names_no_key(key, anthropic):
    backend = HTTPBackend(CLOSED, "m", api_key=key, anthropic=anthropic)
    with pytest.raises(CoderAuthError) as raised:
        backend.chat([{"role": "user", "content": "hi"}])
    _clean(f"{raised.value!s} {raised.value!r}")


@pytest.mark.parametrize("key", BAD, ids=BAD_IDS)
def test_the_attached_chat_and_the_model_switch_name_no_key(key):
    with pytest.raises(RuntimeError) as raised:
        list(HttpEngine(CLOSED, token=key, model="m").chat_stream([{"role": "user", "content": "hi"}]))
    _clean(f"{raised.value!s} {raised.value!r}")
    served, reason = switch_server_model(CLOSED, key, "m")
    assert served is None
    _clean(str(reason))


def _sent_by(call) -> bytes:
    """The request bytes a server receives from *call*, which is answered 401."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    got: list[bytes] = []

    def serve():
        conn, _ = listener.accept()
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                part = conn.recv(4096)
                if not part:
                    break
                data += part
            got.append(data)
            conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        call(f"http://127.0.0.1:{listener.getsockname()[1]}/v1")
    finally:
        thread.join(10)
        listener.close()
    return got[0]


@pytest.mark.parametrize("key, line", [("abc ", b"Authorization: Bearer abc \r\n"), ("abc\r\n", b"Authorization: Bearer abc\r\n")],
                         ids=["trailing-blank-is-sent-as-it-is", "trailing-line-break-is-taken-off"])
def test_what_the_server_receives(key, line):
    def chat(url):
        with pytest.raises(RuntimeError):
            HTTPBackend(url, "m", api_key=key).chat([{"role": "user", "content": "hi"}])
    assert line in _sent_by(chat)


@pytest.fixture
def coder_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    project = tmp_path / "proj"
    project.mkdir()
    return project


@pytest.mark.parametrize("from_environment", [False, True], ids=["option", "environment"])
def test_the_command_says_it_before_any_request(coder_home, monkeypatch, from_environment):
    from localm.plugins.coder.cli import _main
    args = ["-c", str(coder_home), "--url", CLOSED, "--no-server", "-m", "m"]
    if from_environment:
        monkeypatch.setenv("LOCALM_API_KEY", BAD[0])
    else:
        args += ["--api-key", BAD[0]]
    result = CliRunner().invoke(_main.main, [*args, "say hi"])
    assert result.exit_code != 0
    said = " ".join(result.output.split())
    _clean(said)
    assert "--api-key or LOCALM_API_KEY" in said
