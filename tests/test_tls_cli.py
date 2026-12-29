# SPDX-License-Identifier: AGPL-3.0-or-later
"""TLS wiring in the CLIs: the _resolve_tls decision, and that the
serve/http_server entry points thread ssl params to uvicorn.

LOCALM_HOME is pinned per-test by the autouse conftest fixture, so the local CA
+ leaf land under a throwaway home.
"""

import os

import click
import pytest

from localm.cli import _resolve_tls


def test_loopback_is_plain_http():
    assert _resolve_tls("127.0.0.1", no_tls=False, tls_cert=None, tls_key=None) == (None, None)
    assert _resolve_tls("localhost", no_tls=False, tls_cert=None, tls_key=None) == (None, None)
    assert _resolve_tls("::1", no_tls=False, tls_cert=None, tls_key=None) == (None, None)


def test_network_bind_generates_cert():
    cert, key = _resolve_tls("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)
    assert cert and key
    assert os.path.isfile(cert) and os.path.isfile(key)


def test_a_damaged_ca_is_replaced_and_the_old_one_kept():
    from localm import tls
    from localm.cli._core import _setup_tls_or_exit
    from localm.config import home_dir
    _resolve_tls("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)
    home = home_dir()
    tls._leaf_cert_path(home).unlink()
    tls.ca_cert_path(home).write_text("not a certificate", encoding="utf-8")

    cert, key = _setup_tls_or_exit("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)

    assert cert and key
    kept = [p for p in tls.tls_dir(home).iterdir() if p.name.startswith("old-")]
    assert (kept[0] / "ca.crt").read_text(encoding="utf-8") == "not a certificate"


def test_when_no_certificate_can_be_made_the_network_bind_is_refused(monkeypatch, capsys):
    from localm import tls
    from localm.cli._core import _setup_tls_or_exit

    def broken(*_args, **_kwargs):
        raise RuntimeError("no crypto")

    monkeypatch.setattr(tls, "ensure_cert", broken)
    with pytest.raises(SystemExit) as info:
        _setup_tls_or_exit("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)
    assert info.value.code == 2
    assert "Refusing to serve" in " ".join(capsys.readouterr().out.split())


def test_no_tls_forces_plain_http_even_on_network_bind():
    assert _resolve_tls("0.0.0.0", no_tls=True, tls_cert=None, tls_key=None) == (None, None)


def test_user_supplied_pair_overrides(tmp_path):
    from localm import tls
    cert, key = tls.ensure_cert(tmp_path / "own")
    # An explicit pair is honoured verbatim, even on loopback.
    assert _resolve_tls("127.0.0.1", no_tls=False,
                        tls_cert=str(cert), tls_key=str(key)) == (str(cert), str(key))


def test_half_specified_pair_is_a_usage_error(tmp_path):
    cert = tmp_path / "c.pem"
    cert.write_text("cert")
    with pytest.raises(click.UsageError):
        _resolve_tls("0.0.0.0", no_tls=False, tls_cert=str(cert), tls_key=None)
    with pytest.raises(click.UsageError):
        _resolve_tls("0.0.0.0", no_tls=False, tls_cert=None, tls_key=str(cert))


def test_http_server_serve_passes_ssl_to_runner(monkeypatch):
    """serve() must forward ssl_certfile/ssl_keyfile to the server runner. The
    runner is portmux.run_server (it serves HTTPS and catches a plain-http
    request on the same port with an https redirect); it is patched here so the
    threading is asserted without starting a real server."""
    from localm import portmux
    from localm.inference import http_server

    captured = {}

    def fake_run(app, **kwargs):
        captured.update(kwargs)
        captured["bind_host"] = getattr(app.state, "bind_host", None)

    monkeypatch.setattr(portmux, "run_server", fake_run)
    monkeypatch.setattr(http_server, "create_app", lambda engine, **kw: _FakeApp())

    http_server.serve(object(), host="0.0.0.0", port=9443,
                      ssl_certfile="/x/server.crt", ssl_keyfile="/x/server.key")
    assert captured["ssl_certfile"] == "/x/server.crt"
    assert captured["ssl_keyfile"] == "/x/server.key"
    assert captured["bind_host"] == "0.0.0.0"


class _FakeApp:
    class _State:
        pass

    def __init__(self):
        self.state = _FakeApp._State()


# ------------------------------------------------------------------ #
#  GET /localm-ca.crt                                                #
# ------------------------------------------------------------------ #

def _mock_engine():
    from unittest.mock import MagicMock
    e = MagicMock()
    e.display_name = "test-model"
    type(e).loaded = property(lambda self: True)
    return e


def test_ca_endpoint_404_when_no_ca():
    from fastapi.testclient import TestClient
    from localm.inference.http_server import create_app
    client = TestClient(create_app(_mock_engine()))
    assert client.get("/localm-ca.crt").status_code == 404


def test_ca_endpoint_serves_cert_unauthenticated():
    from fastapi.testclient import TestClient
    from localm import tls
    from localm.config import home_dir
    from localm.inference.http_server import create_app

    tls.ensure_cert(home_dir())   # CA + leaf under the throwaway LOCALM_HOME
    client = TestClient(create_app(_mock_engine()))
    r = client.get("/localm-ca.crt")        # no Authorization header

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-x509-ca-cert")
    assert b"BEGIN CERTIFICATE" in r.content
    # It is exactly the CA cert (a public artifact - carries no secret).
    assert r.content == tls.ca_cert_path(home_dir()).read_bytes()


def _regenerate(args, home):
    from click.testing import CliRunner
    from localm.cli import main
    return CliRunner().invoke(main, ["tls", "regenerate-ca", *args], input="")


def test_regenerate_ca_asks_first_and_changes_nothing_without_a_yes():
    from localm import tls
    from localm.config import home_dir
    _resolve_tls("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)
    before = tls.ca_cert_path(home_dir()).read_bytes()

    r = _regenerate([], home_dir())

    assert r.exit_code == 1, r.output
    assert "must trust the new one" in r.output
    assert tls.ca_cert_path(home_dir()).read_bytes() == before


def test_regenerate_ca_with_yes_makes_a_new_ca_and_says_where_the_old_one_is():
    from localm import tls
    from localm.config import home_dir
    _resolve_tls("0.0.0.0", no_tls=False, tls_cert=None, tls_key=None)
    before = tls.ca_cert_path(home_dir()).read_bytes()

    r = _regenerate(["--yes"], home_dir())

    assert r.exit_code == 0, r.output
    assert tls.ca_cert_path(home_dir()).read_bytes() != before
    (kept,) = tls.tls_dir(home_dir()).glob("old-ca-*")
    assert (kept / "ca.crt").read_bytes() == before
    assert "The old CA is in" in " ".join(r.output.split())
