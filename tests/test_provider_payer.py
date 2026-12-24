# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude and OpenAI are paid for by the LocaLM key that started the run: the
owner's saved or environment key is used for the owner and for a key created
with that permission, and for nobody else."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from localm import auth
from localm.model_source_credentials import set_credentials
from localm.plugins.builtin.coder.plug import CreateSessionRequest, _resolve_backend
from localm.plugins.coder.providers import OWNER, Payer, saved_key

pytestmark = pytest.mark.usefixtures("close_coder_sessions")

OWNER_KEY = "owner-admin-key-payer-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    import localm.netpolicy as np
    monkeypatch.setattr(np, "check_url", lambda url: None)
    return h


def _made(name, scopes, **kw):
    made = auth.create_key(name, scopes, allow_privileged=True, **kw)
    return made["key"], auth.key_hash_of(made["id"])


def _resolve(payer, **kw):
    req = CreateSessionRequest(cwd=".", **kw)
    return _resolve_backend(req, self_url="http://127.0.0.1:9/v1",
                            model_name="local-model", restricted=False,
                            session_mode="log", payer=payer)


# ---- whose key ------------------------------------------------------------- #

def test_the_owner_uses_the_saved_key_before_the_environment(home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-owner")
    assert saved_key("anthropic")() == "sk-env-owner"
    assert saved_key("anthropic").source() == "env"
    set_credentials({"anthropic_api_key": "sk-saved-owner"})
    assert saved_key("anthropic")() == "sk-saved-owner"
    assert saved_key("anthropic", OWNER).source() == "saved"


def test_a_key_without_the_permission_gets_no_owner_key(home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-owner")
    set_credentials({"anthropic_api_key": "sk-saved-owner"})
    for scopes in (["coder:full"], ["admin"]):
        _, key_hash = _made("k", scopes)
        key = saved_key("anthropic", Payer(key_hash))
        assert key() == ""
        assert key.source() is None
        assert "save yours in the Coder tab" in key.advice()


def test_a_permitted_key_gets_the_owners_key_and_a_revoked_one_stops(home):
    set_credentials({"openai_api_key": "sk-saved-owner"})
    made = auth.create_key("k", ["coder:full"], allow_privileged=True,
                           owner_provider_keys=True)
    key = saved_key("openai", Payer(auth.key_hash_of(made["id"])))
    assert key() == "sk-saved-owner"
    auth.revoke_key(made["id"])
    assert key() == ""


def test_the_owner_keys_own_identity_is_the_owner(home):
    set_credentials({"openai_api_key": "sk-saved-owner"})
    assert saved_key("openai", Payer(auth._hash_key(OWNER_KEY)))() == "sk-saved-owner"


def test_a_page_refusal_names_no_command(home):
    _, key_hash = _made("k", ["coder:full"])
    for payer in (Payer(page=True), Payer(key_hash, page=True)):
        advice = saved_key("anthropic", payer).advice()
        assert "localm " not in advice, advice


# ---- the web coder's backend ------------------------------------------------ #

def test_a_typed_key_is_used_and_named(home):
    backend, info, notes = _resolve(Payer(page=True), backend="anthropic",
                                    backend_api_key="sk-typed")
    assert backend._current_key() == "sk-typed"
    assert any("with the key you typed" in n for n in notes)


def test_the_owner_session_uses_the_saved_key_and_remembered_model(home):
    set_credentials({"anthropic_api_key": "sk-saved-owner"})
    from localm.config import update_config
    update_config(lambda c: c.__setitem__("coder_anthropic_model", "claude-remembered"))
    backend, info, notes = _resolve(Payer(page=True), backend="anthropic")
    assert backend._current_key() == "sk-saved-owner"
    assert info["model"] == "claude-remembered"
    assert any("with your saved key" in n for n in notes)


def test_no_model_named_means_the_providers_default(home):
    set_credentials({"openai_api_key": "sk-saved-owner"})
    from localm.plugins.coder.providers import PROVIDERS
    _, info, _ = _resolve(Payer(page=True), backend="openai")
    assert info["model"] == PROVIDERS["openai"].default_model


def test_a_key_without_the_permission_is_refused_a_provider_session(home, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-owner")
    _, key_hash = _made("k", ["coder:full"])
    with pytest.raises(HTTPException) as e:
        _resolve(Payer(key_hash, page=True), backend="openai")
    assert e.value.status_code == 400
    assert "No OpenAI API key" in e.value.detail
    assert "save yours in the Coder tab" in e.value.detail
    assert "sk-env-owner" not in e.value.detail


def test_a_typed_key_that_cannot_be_sent_is_refused_without_being_repeated(home):
    with pytest.raises(HTTPException) as e:
        _resolve(Payer(page=True), backend="openai", backend_api_key="sk has spaces")
    assert e.value.status_code == 400
    assert "sk has spaces" not in e.value.detail


# ---- reviewer, sub-agents, jobs, leftover notes ----------------------------- #

class _Own:
    model_id = "local-model"


def _reviewer(payer, warnings):
    from localm.plugins.coder.reviewer import reviewer_for_agent
    return reviewer_for_agent(_Own(), "log", False, force=True,
                              warn=warnings.append, payer=payer)


def test_the_cloud_reviewer_spends_the_payers_key_or_stays_local(home, monkeypatch):
    from localm.config import update_config
    update_config(lambda c: c.__setitem__("coder_reviewer", "openai"))
    set_credentials({"openai_api_key": "sk-saved-owner"})

    warnings: list = []
    cloud = _reviewer(OWNER, warnings)
    assert cloud.heterogeneous is True
    assert cloud.backend._current_key() == "sk-saved-owner"
    assert warnings == []

    _, key_hash = _made("k", ["coder:full"])
    for payer in (Payer(key_hash), None):
        warnings = []
        local = _reviewer(payer, warnings)
        assert local.heterogeneous is False
        assert len(warnings) == 1 and "local model" in warnings[0]


def test_a_sub_agent_has_its_parents_payer(tmp_path):
    from localm.plugins.coder.tools.agents import inherited_child_kwargs
    payer = Payer("abc")

    class _Parent:
        pass

    parent = _Parent()
    parent.payer = payer
    kwargs = inherited_child_kwargs(parent, backend=None, cwd=tmp_path, name="c",
                                    max_turns=1, confirm_handler=None)
    assert kwargs["payer"] is payer


def test_a_jobs_payer_is_its_creator(home, tmp_path):
    from localm.plugins.builtin.jobs.runner import _payer
    from localm.plugins.builtin.jobs.store import Job
    _, key_hash = _made("k", ["coder:full"])

    def job(owner):
        return Job(name="j", task_kind="coder", prompt="p", schedule_kind="interval",
                   schedule="60", cwd=str(tmp_path), owner=owner)

    assert _payer(job(None)) == OWNER
    assert _payer(job(auth._hash_key(OWNER_KEY))) == OWNER
    assert _payer(job(key_hash)) == Payer(key_hash)


def test_leftover_notes_of_another_payer_are_not_sent_on_a_paid_model(home, tmp_path):
    from localm.plugins.coder import pending_lessons
    root = tmp_path / "pending"
    written = pending_lessons.write(
        cwd=tmp_path, task="t", diff="d", outcome="done", files=[], turns=1,
        errors="", ts=1.0, root=root, payer="somebody")
    sent: list = []

    def complete(prompt):
        sent.append(prompt)
        return "{}"

    pending_lessons.recover(complete, root=root, store_root=tmp_path / "store",
                            payer="", paid=True)
    assert sent == [] and written.exists()
    pending_lessons.recover(complete, root=root, store_root=tmp_path / "store",
                            payer="", paid=False)
    assert len(sent) == 1


# ---- another caller's provider session ------------------------------------- #

def _app(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    from localm.plugins.engine import PluginManager
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    from localm.plugins.gui.web import attach_gui
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    proj = tmp_path / "proj"
    proj.mkdir()
    app.state.root_dir = str(proj)
    return app, proj


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def _open(client, key, proj, **kw):
    r = client.post("/api/coder/sessions", headers=_h(key),
                    json={"cwd": str(proj), "mode": "log", **kw})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_an_admin_key_without_the_permission_cannot_drive_the_owners_provider_session(
        home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    without, _ = _made("a", ["admin"])
    having, _ = _made("b", ["admin"], owner_provider_keys=True)
    with TestClient(app) as client:
        sid = _open(client, OWNER_KEY, proj, backend="openai",
                    backend_api_key="sk-typed")
        base = f"/api/coder/sessions/{sid}"
        for path, body in (("/message", {"text": "hi"}), ("/estimate", {"text": "hi"}),
                           ("/compact", {}), ("/model", {"model": "gpt-4o"})):
            r = client.post(base + path, headers=_h(without), json=body)
            assert r.status_code == 403, (path, r.status_code, r.text)
            assert "may not work in it" in r.json()["detail"]
        assert client.post(base + "/stop", headers=_h(without)).status_code != 403
        assert client.get(base + "/log", headers=_h(without)).status_code != 403
        for key in (having, OWNER_KEY):
            assert client.post(base + "/undo", headers=_h(key)).status_code != 403
        assert client.delete(base, headers=_h(without)).status_code == 200


def test_a_local_session_stays_open_to_an_admin_key(home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    without, _ = _made("a", ["admin"])
    with TestClient(app) as client:
        sid = _open(client, OWNER_KEY, proj)
        r = client.post(f"/api/coder/sessions/{sid}/undo", headers=_h(without))
        assert r.status_code != 403, r.text


def test_a_session_records_who_pays(home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    full, key_hash = _made("dev", ["coder:full"])
    with TestClient(app) as client:
        sid = _open(client, full, proj)
        session = app.state.coder_sessions.get(sid)
        assert session.agent.payer == Payer(key_hash, page=True)
        assert session.agent._provider_env_withheld is True
        sid = _open(client, OWNER_KEY, proj)
        session = app.state.coder_sessions.get(sid)
        assert session.agent.payer == Payer(page=True)
        assert session.agent._provider_env_withheld is False


# ---- the owner's cloud jobs ------------------------------------------------- #

def test_a_job_reviewed_on_the_owners_key_is_not_run_or_edited_by_others(
        home, tmp_path):
    from localm.config import update_config
    from localm.plugins.builtin.jobs.runner import reviewer_key_source
    from localm.plugins.builtin.jobs.store import Job

    def job(**kw):
        kw.setdefault("allow_shell", True)
        kw.setdefault("owner", None)
        return Job(name="j", task_kind="coder", prompt="p", schedule_kind="interval",
                   schedule="60", cwd=str(tmp_path), **kw)

    assert reviewer_key_source(job()) is None          # no reviewer configured
    set_credentials({"anthropic_api_key": "sk-saved-owner"})
    update_config(lambda c: c.update({"coder_review": True,
                                      "coder_reviewer": "anthropic"}))
    assert reviewer_key_source(job()) == "saved"
    assert reviewer_key_source(job(allow_shell=False)) is None
    assert reviewer_key_source(job(allow_shell=False), {"allow_shell": True}) == "saved"
    _, key_hash = _made("k", ["coder:full"])
    assert reviewer_key_source(job(owner=key_hash)) is None


def test_an_admin_key_without_the_permission_cannot_switch_the_cloud_reviewer_on(home):
    from localm.config import load_config
    from localm.inference.http_server import create_app
    without, _ = _made("a", ["admin"])
    wanted = {"coder_review": True, "coder_reviewer": "anthropic"}
    with TestClient(create_app(None)) as client:
        r = client.patch("/v1/config", headers=_h(without), json=wanted)
        assert r.status_code == 403, r.text
        assert load_config().get("coder_reviewer") != "anthropic"
        r = client.patch("/v1/config", headers=_h(without),
                         json={"coder_reviewer": ""})
        assert r.status_code == 200, r.text
        r = client.patch("/v1/config", headers=_h(OWNER_KEY), json=wanted)
        assert r.status_code == 200, r.text
