# SPDX-License-Identifier: AGPL-3.0-or-later
"""An instance's registry token (or the owner key aimed at its address) goes
only to a listener this OS user runs: `localm run`, `localm rag query --embed`
and a scheduled coder job drop a discovered instance whose listener is
another user's, with a warning and no credential sent."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

import localm.listeners as listeners
import localm.instances as instances

TARGET = {"base_url": "http://127.0.0.1:59999/v1", "token": "INSTANCE-TOKEN",
          "port": 59999, "host": "127.0.0.1", "scheme": "http", "mode": "full"}


@pytest.fixture
def foreign_listener(monkeypatch):
    monkeypatch.setattr(instances, "attach_target", lambda *a, **k: dict(TARGET))
    monkeypatch.setattr(instances, "resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr(listeners, "port_owned_by_current_user",
                        lambda port, dial="127.0.0.1", **kw: False)


@pytest.fixture
def own_listener(monkeypatch):
    monkeypatch.setattr(instances, "attach_target", lambda *a, **k: dict(TARGET))
    monkeypatch.setattr(instances, "resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr(listeners, "port_owned_by_current_user",
                        lambda port, dial="127.0.0.1", **kw: True)


def _run_attach(monkeypatch):
    from localm.audit import SessionMode
    from localm.cli.chat import run
    seen = {"tokens": []}
    engine = MagicMock(name="HttpEngine")
    monkeypatch.setattr("localm.inference.http_engine.HttpEngine", engine)
    monkeypatch.setattr("localm.audit.effective_mode",
                        lambda *a, **k: SessionMode.LOG)

    def status(base_url, token, **kw):
        seen["tokens"].append(token)
        return "loaded", "SmolLM2-135M"

    monkeypatch.setattr("localm.inference.http_engine.remote_model_status", status)
    monkeypatch.setattr("subprocess.Popen",
                        lambda *a, **k: (_ for _ in ()).throw(SystemExit(3)))
    result = CliRunner().invoke(run, ["SmolLM2-135M", "-p", "hi"])
    return seen, engine, result


def test_run_sends_the_instance_token_to_a_listener_that_is_ours(own_listener, monkeypatch):
    seen, engine, _ = _run_attach(monkeypatch)
    assert "INSTANCE-TOKEN" in seen["tokens"]


def test_run_drops_an_instance_whose_listener_is_not_ours(foreign_listener, monkeypatch):
    seen, engine, _ = _run_attach(monkeypatch)
    assert "INSTANCE-TOKEN" not in seen["tokens"]
    for call in engine.call_args_list:
        assert call.kwargs.get("token") != "INSTANCE-TOKEN"


def test_rag_embed_never_aims_the_key_at_a_listener_not_ours(foreign_listener, monkeypatch):
    from localm import auth
    from localm.cli.rag import _cli_rag_embed_fn
    auth.set_api_key("owner-key-0123456789")
    posted = []

    def fake_post(url, **kw):
        posted.append((url, kw.get("headers")))
        raise RuntimeError("stop")

    monkeypatch.setattr("requests.post", fake_post)
    with pytest.raises(RuntimeError):
        _cli_rag_embed_fn(None)(["x"])
    assert posted and ":59999" not in posted[0][0]


def test_rag_embed_uses_the_instance_whose_listener_is_ours(own_listener, monkeypatch):
    from localm.cli.rag import _cli_rag_embed_fn
    posted = []

    def fake_post(url, **kw):
        posted.append(url)
        raise RuntimeError("stop")

    monkeypatch.setattr("requests.post", fake_post)
    with pytest.raises(RuntimeError):
        _cli_rag_embed_fn(None)(["x"])
    assert ":59999" in posted[0]


def test_scheduled_job_drops_an_instance_whose_listener_is_not_ours(
        foreign_listener, monkeypatch, tmp_path):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    monkeypatch.delenv("LOCALM_SELF_URL", raising=False)
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    captured = {}

    class _Backend:
        def __init__(self, url, model=None, api_key=None, **kw):
            captured.update(url=url, api_key=api_key)

    monkeypatch.setattr("localm.plugins.coder.backends.http.HTTPBackend", _Backend)
    runner._coder_backend(Job(name="t", task_kind="coder", prompt="hi",
                              schedule_kind="interval", schedule=60,
                              cwd=str(tmp_path)))
    assert captured["api_key"] != "INSTANCE-TOKEN"
    assert ":59999" not in captured["url"]


def test_scheduled_job_uses_the_instance_whose_listener_is_ours(
        own_listener, monkeypatch, tmp_path):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    monkeypatch.delenv("LOCALM_SELF_URL", raising=False)
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    captured = {}

    class _Backend:
        def __init__(self, url, model=None, api_key=None, **kw):
            captured.update(url=url, api_key=api_key)

    monkeypatch.setattr("localm.plugins.coder.backends.http.HTTPBackend", _Backend)
    runner._coder_backend(Job(name="t", task_kind="coder", prompt="hi",
                              schedule_kind="interval", schedule=60,
                              cwd=str(tmp_path)))
    assert captured["api_key"] == "INSTANCE-TOKEN"
    assert ":59999" in captured["url"]
