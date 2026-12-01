# SPDX-License-Identifier: AGPL-3.0-or-later
"""A sub-agent or parallel child that asks for another model runs on the
parent's own server: the same base URL, TLS setting, pinning and credential,
with only the model changed. A parent that cannot offer another model keeps
its own backend, and a build that fails is said in the result."""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.plugins.coder.backends.http import HTTPBackend
from localm.plugins.coder.tools import agents as ag
from localm.plugins.coder.tools import parallel as par

OWNER_KEY = "OWNER-KEY-must-never-reach-a-child"


@pytest.fixture(autouse=True)
def _owner_key_configured(monkeypatch):
    monkeypatch.setattr("localm.auth.get_api_key", lambda *a, **k: OWNER_KEY)
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)


def _parent(**kw):
    kw.setdefault("localm_server", True)
    kw.setdefault("api_key", "scoped-key")
    return HTTPBackend("http://127.0.0.1:9123/v1", "parent-model", **kw)


def test_a_child_uses_the_parents_url_key_tls_and_pinning_never_the_owner_key():
    parent = _parent(pinned=True, verify="/ca/bundle.pem", timeout=77,
                     required_capabilities=("tool_use",))
    parent.session_mode = "privacy"
    child, detail = par._child_backend(parent, "other-model")
    assert detail == ""
    assert child is not parent
    assert child.model_id == "other-model"
    assert child._base_url == "http://127.0.0.1:9123/v1"
    assert child._api_key == "scoped-key"
    assert child._headers()["Authorization"] == "Bearer scoped-key"
    assert OWNER_KEY not in str(child._headers())
    assert child._verify == "/ca/bundle.pem"
    assert child._pinned is True
    assert child._timeout == 77
    assert child.required_capabilities == ("tool_use",)
    assert child._headers()["X-Localm-Session-Mode"] == "privacy"


def test_a_parent_without_a_credential_hands_none_on():
    parent = _parent(api_key="localm")
    child, _detail = par._child_backend(parent, "other-model")
    assert child._api_key == "localm"
    assert OWNER_KEY not in str(child._headers())


def test_a_child_of_a_known_localm_is_known_with_no_second_probe():
    parent = HTTPBackend("http://127.0.0.1:9123/v1", "parent-model",
                         api_key="scoped-key")
    parent.assume_ctx_window = False
    parent._identify_armed = True
    probes = []

    def answer(url):
        probes.append(url)
        return {"app": "localm"}
    parent._read_identity = answer
    child, _detail = par._child_backend(parent, "other-model")
    assert child._is_local_server is True
    assert child.supports_grammar is True
    assert child._is_local_server is True
    assert len(probes) == 1


def test_a_server_that_is_not_a_localm_is_refused_and_builds_nothing():
    parent = HTTPBackend("http://127.0.0.1:9123/v1", "parent-model",
                         api_key="their-key")
    with patch.object(HTTPBackend, "for_model") as built:
        child, detail, refused = ag.child_backend(parent, "other-model")
    assert built.call_count == 0
    assert child is parent and refused is True
    assert "not available" in detail and "parent's model" in detail


def test_a_backend_that_refuses_overrides_builds_nothing_and_keeps_the_parent_model():
    parent = SimpleNamespace(model_id="parent-model", supports_model_override=False,
                             for_model=lambda m: pytest.fail("built"))
    backend, detail = par._child_backend(parent, "other-model")
    assert backend is parent
    assert "not available" in detail and "parent's model" in detail


def test_no_override_or_the_same_model_keeps_the_parent_backend():
    parent = _parent()
    assert par._child_backend(parent, None) == (parent, "")
    assert par._child_backend(parent, "parent-model") == (parent, "")


def test_a_backend_that_cannot_be_built_falls_back_to_the_parent(monkeypatch):
    def fail(self, model):
        raise RuntimeError("no server")
    monkeypatch.setattr(HTTPBackend, "for_model", fail)
    parent = _parent()
    backend, detail = par._child_backend(parent, "other-model")
    assert backend is parent
    assert "unavailable (no server)" in detail


def test_agents_and_parallel_share_one_helper_and_build_no_backend_of_their_own():
    for mod in (ag, par):
        assert "make_localm_backend" not in inspect.getsource(mod)
    assert "child_backend(parent.backend" in inspect.getsource(ag._prepare_child)
    assert "child_backend(backend" in inspect.getsource(par._child_backend)


def _spawn(tmp_path, parent_backend, model):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.audit import SessionMode
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""), \
         patch.object(Agent, "run_task", return_value="child answer"):
        MockPM.build.return_value.file_count.return_value = 0
        parent = Agent(backend=parent_backend, cwd=tmp_path,
                       mode=SessionMode.LOG, auto_approve=True)
        try:
            return ag.tool_spawn_agent(tmp_path, "do it", name="kid",
                                       model=model, _parent_agent=parent)
        finally:
            parent.close()


def test_a_spawned_agent_on_another_model_carries_the_parents_key(tmp_path):
    from localm.plugins.coder.agent import Agent
    seen = {}
    real_init = Agent.__init__

    def spy(self, *a, **kw):
        seen.setdefault("backends", []).append(kw.get("backend"))
        real_init(self, *a, **kw)
    with patch.object(Agent, "__init__", spy):
        res = _spawn(tmp_path, _parent(), "other-model")
    child_backend = seen["backends"][-1]
    assert res.ok, res.output
    assert child_backend.model_id == "other-model"
    assert child_backend._api_key == "scoped-key"
    assert child_backend._base_url == "http://127.0.0.1:9123/v1"
    assert "ran on the parent's model" not in res.output


def test_a_spawned_agent_whose_backend_cannot_be_built_says_so_in_its_result(
        tmp_path, monkeypatch):
    def fail(self, model):
        raise RuntimeError("boom")
    monkeypatch.setattr(HTTPBackend, "for_model", fail)
    res = _spawn(tmp_path, _parent(), "other-model")
    assert res.ok, res.output
    assert "requested model 'other-model' unavailable (boom)" in res.output
    assert "ran on the parent's model instead" in res.output
    assert "child answer" in res.output


def test_a_spawned_agent_on_a_server_that_is_not_a_localm_is_refused(tmp_path):
    third = HTTPBackend("http://127.0.0.1:9123/v1", "parent-model", api_key="k")
    res = _spawn(tmp_path, third, "other-model")
    assert not res.ok
    assert "'model' override is not available" in res.output


def test_the_mcp_peer_coder_backend_refuses_overrides():
    from localm.plugins.mcpserver.tools.media_coder import PeerCoderBackend
    assert PeerCoderBackend.supports_model_override is False
