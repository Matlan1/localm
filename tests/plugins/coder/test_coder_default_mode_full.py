# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder runs in full mode when no setting names a mode: a run keeps its
checkpoint and ``--resume`` continues it. Every explicit privacy route (the
``--mode`` flag, ``LOCALM_MODE``, ``coder_mode``, a chosen global ``mode`` and
the project's ``.localcoder/config.toml``) still wins and the run writes no
file. Chat keeps privacy as its default."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.audit import SessionMode, effective_mode
from localm.plugins.coder.agent.checkpoint import list_checkpoints
from localm.plugins.coder.cli import _main


class _Backend:
    """Answers every call with one plain reply and records the messages."""

    model_id = "stub-model"
    native_tools = False
    supports_grammar = False

    def __init__(self):
        self.seen: list = []
        self.last_usage: dict = {}
        self.last_reasoning = ""

    def chat(self, messages, **kwargs):
        self.seen.append([dict(m) for m in messages])
        return "Done."

    def chat_stream(self, messages, on_reasoning=None, **kwargs):
        yield self.chat(messages)

    def set_tools(self, tool_defs):
        pass

    def context_capacity(self):
        return None


@pytest.fixture
def proj(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    p = tmp_path / "proj"
    p.mkdir()
    return p


def _run(proj: Path, monkeypatch, *args):
    backend = _Backend()
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
    result = CliRunner().invoke(
        _main.main, ["-m", "stub-model", "--cwd", str(proj), *args, "--yes"],
        catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return backend


def _files(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_with_no_mode_set_a_coder_run_keeps_a_checkpoint_and_resumes(proj, monkeypatch):
    assert effective_mode("coder", cwd=proj) == SessionMode.FULL
    _run(proj, monkeypatch, "what is in this project?")
    saved = list_checkpoints(proj)
    assert [e["state"] for e in saved] == ["finished"], saved
    assert list((proj / ".localcoder" / "sessions").glob("*.md")), \
        "a full-mode run writes its transcript"

    backend = _run(proj, monkeypatch, "also list the tests", "--resume")
    sent = "\n".join(str(m.get("content")) for m in backend.seen[0])
    assert "what is in this project?" in sent and "also list the tests" in sent


def _set(**values):
    from localm.config import update_config
    update_config(lambda c: c.update(values))


@pytest.mark.parametrize("route", ["flag", "env", "coder_mode", "global", "project"])
def test_each_explicit_privacy_route_wins_and_writes_nothing(proj, monkeypatch, route):
    args: list = []
    if route == "flag":
        args = ["--mode", "privacy"]
    elif route == "env":
        monkeypatch.setenv("LOCALM_MODE", "privacy")
    elif route == "coder_mode":
        _set(coder_mode="privacy")
    elif route == "global":
        _set(mode="privacy")
    else:
        (proj / ".localcoder").mkdir()
        (proj / ".localcoder" / "config.toml").write_text(
            'mode = "privacy"\n', encoding="utf-8")
    root = proj.parent
    before = _files(root)

    _run(proj, monkeypatch, *args, "what is in this project?")

    assert _files(root) == before
    assert list_checkpoints(proj) == []


def test_a_chosen_global_full_or_log_still_applies_to_the_coder(proj):
    _set(mode="log")
    assert effective_mode("coder", cwd=proj) == SessionMode.LOG


def test_the_doctor_probe_is_built_in_the_project_pinned_mode(proj, monkeypatch):
    (proj / ".localcoder").mkdir()
    (proj / ".localcoder" / "config.toml").write_text('mode = "privacy"\n',
                                                     encoding="utf-8")
    seen: dict = {}

    def _capture(*args, **kwargs):
        seen.update(kwargs)
        raise SystemExit(0)
    monkeypatch.setattr(_main, "_build_backend", _capture)
    with pytest.raises(SystemExit):
        _main._run_doctor(proj, "stub-model", "http://192.0.2.10:8642/v1", None,
                          False, None, None, None, "text")
    assert seen.get("session_mode") == SessionMode.PRIVACY


def test_the_settings_route_reports_and_keeps_a_chosen_privacy_mode(proj, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", "u39-route-test-key")
    from localm.inference.http_server import create_app
    headers = {"Authorization": "Bearer u39-route-test-key"}
    with TestClient(create_app(None)) as client:
        def chosen():
            fields = client.get("/v1/config/schema", headers=headers).json()["fields"]
            return next(f for f in fields if f["key"] == "mode")["chosen"]
        assert chosen() is False
        assert effective_mode("coder") == SessionMode.FULL
        r = client.patch("/v1/config", json={"mode": "privacy"}, headers=headers)
        assert r.status_code == 200, r.text
        assert chosen() is True
    assert effective_mode("coder") == SessionMode.PRIVACY


def test_chat_and_the_server_keep_privacy_as_their_default(proj):
    assert effective_mode("chat") == SessionMode.PRIVACY
    assert effective_mode("server") == SessionMode.PRIVACY
    from localm.plugins.builtin.chat.plug import _persist_enabled
    assert _persist_enabled() is False


def _coder_app(tmp_path, monkeypatch):
    home_dir = tmp_path / "home"
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    from localm.plugins.engine import PluginManager
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    from localm.plugins.gui.web import attach_gui
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    assert home_dir.is_dir()
    return app


@pytest.mark.parametrize("stored, expected", [
    ({}, SessionMode.FULL),
    ({"coder_mode": "privacy"}, SessionMode.PRIVACY),
    ({"mode": "privacy"}, SessionMode.PRIVACY),
])
def test_a_gui_coder_session_starts_in_the_resolved_mode(
        proj, tmp_path, monkeypatch, stored, expected):
    if stored:
        _set(**stored)
    app = _coder_app(tmp_path, monkeypatch)
    app.state.root_dir = str(proj)
    owner = {"Authorization": "Bearer ownersecret"}
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=owner, json={"cwd": str(proj)})
        assert r.status_code == 200, r.text
        sess = app.state.coder_sessions.get(r.json()["id"])
        assert sess.agent.mode == expected
        client.delete(f"/api/coder/sessions/{r.json()['id']}", headers=owner)
