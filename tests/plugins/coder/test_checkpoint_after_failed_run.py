# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run that ends on an exception (the model server lost mid-reply) leaves an
interrupted checkpoint that ``--resume`` continues; privacy mode, a restricted
session and a sub-agent write nothing."""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.backends.http import CoderServerError, HTTPBackend
from tests.plugins.coder.test_server_lost_mid_reply import _Cutter


@pytest.fixture
def cutting_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Cutter)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _agent(srv, proj: Path, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = HTTPBackend(f"http://127.0.0.1:{srv.server_address[1]}/v1", "stub")
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        pm.build.return_value.truncated = False
        kwargs.setdefault("mode", SessionMode.LOG)
        return Agent(backend, cwd=proj, auto_approve=True, self_verify=False,
                     **kwargs)


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    proj = tmp_path / "proj"
    proj.mkdir()
    return proj


def test_lost_server_leaves_an_interrupted_checkpoint_that_resumes(
        cutting_server, home):
    a = _agent(cutting_server, home)
    with pytest.raises(CoderServerError):
        a.run_task("say hello")
    assert a._checkpoint_path.is_file()

    b = _agent(cutting_server, home)
    data = b.load_checkpoint()
    assert data is not None
    assert data["state"] == "interrupted"
    b.resume_checkpoint(data)
    assert any("say hello" in str(m.get("content")) for m in b._messages)


def test_privacy_mode_saves_nothing_after_a_lost_server(cutting_server, home):
    a = _agent(cutting_server, home, mode=SessionMode.PRIVACY)
    with pytest.raises(CoderServerError):
        a.run_task("say hello")
    assert not a._checkpoint_path.exists()


def test_a_failed_save_does_not_replace_the_error(cutting_server, home,
                                                  monkeypatch):
    a = _agent(cutting_server, home)

    def boom():
        raise OSError("disk full")

    monkeypatch.setattr(a, "save_checkpoint", boom)
    with pytest.raises(CoderServerError):
        a.run_task("say hello")
