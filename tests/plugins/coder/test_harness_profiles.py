# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-model harness profiles: a weak/small model and a long-reasoning model run
with gen-kwarg defaults tuned to them, while an explicit caller value always wins.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from localm.plugins.coder.harness_profiles import (
    CLI_DEFAULT_MAX_TOKENS,
    agent_gen_overrides,
    cli_max_tokens,
    family_profile,
)


# --------------------------------------------------------------------------- #
#  Pure profile lookups                                                        #
# --------------------------------------------------------------------------- #

def test_family_profile_small_and_thinking():
    assert family_profile("phi3-mini") == {"temperature": 0.3}
    assert family_profile("deepseek-r1-7b") == {"max_tokens": 4096}


def test_family_profile_baseline_families_have_no_overrides():
    assert family_profile("llama3.1-8b") == {}
    assert family_profile("gemma4-12b") == {}
    assert family_profile("") == {}            # unknown/empty -> default family


def test_agent_gen_overrides_only_universal_safe_keys():
    # temperature is safe to fill anywhere...
    assert agent_gen_overrides("phi3-mini") == {"temperature": 0.3}
    # ...but max_tokens is NOT filled by the Agent path.
    assert "max_tokens" not in agent_gen_overrides("deepseek-r1-7b")
    assert agent_gen_overrides("deepseek-r1-7b") == {}
    assert agent_gen_overrides("llama3-8b") == {}


def test_cli_max_tokens_thinking_gets_more_room():
    assert cli_max_tokens("deepseek-r1-7b") == 4096
    assert cli_max_tokens("qwq-32b") == 4096


def test_cli_max_tokens_baseline_for_other_families():
    assert cli_max_tokens("llama3-8b") == CLI_DEFAULT_MAX_TOKENS
    assert cli_max_tokens("phi3-mini") == CLI_DEFAULT_MAX_TOKENS   # small has no max_tokens
    assert cli_max_tokens("") == CLI_DEFAULT_MAX_TOKENS
    assert cli_max_tokens(None) == CLI_DEFAULT_MAX_TOKENS          # type: ignore[arg-type]


def test_cli_max_tokens_respects_an_explicit_baseline_arg():
    assert cli_max_tokens("llama3-8b", baseline=999) == 999
    # A thinking override still wins over a passed baseline.
    assert cli_max_tokens("qwq-32b", baseline=999) == 4096


# --------------------------------------------------------------------------- #
#  Agent integration: the profile fills gen kwargs, explicit values win        #
# --------------------------------------------------------------------------- #

def _make_agent(tmp_path: Path, model_id: str, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = model_id
    backend.native_tools = False
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def test_small_model_gets_steadier_temperature(tmp_path):
    agent = _make_agent(tmp_path, "phi3-mini")
    assert agent.gen_kwargs.get("temperature") == 0.3


def test_explicit_temperature_wins_over_profile(tmp_path):
    agent = _make_agent(tmp_path, "phi3-mini", temperature=0.9)
    assert agent.gen_kwargs["temperature"] == 0.9


def test_default_model_gets_no_temperature_injected(tmp_path):
    agent = _make_agent(tmp_path, "llama3.1-8b")
    assert "temperature" not in agent.gen_kwargs


def test_agent_does_not_inject_max_tokens(tmp_path):
    # Even a thinking model gets no max_tokens from the Agent path (CLI owns that).
    agent = _make_agent(tmp_path, "deepseek-r1-7b")
    assert "max_tokens" not in agent.gen_kwargs


# --------------------------------------------------------------------------- #
#  repeat_penalty for code (CD-03)                                             #
# --------------------------------------------------------------------------- #

def _agent_over(tmp_path: Path, backend, **kwargs):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _body_of(agent, backend) -> dict:
    return backend._body([{"role": "user", "content": "x"}], False,
                         **agent._llm_kwargs())


def test_localm_server_body_carries_repeat_penalty_1(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend)
    assert _body_of(agent, backend)["repeat_penalty"] == 1.0


def test_explicit_repeat_penalty_wins_over_the_code_default(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend, repeat_penalty=1.15)
    assert _body_of(agent, backend)["repeat_penalty"] == 1.15


def test_third_party_server_body_has_no_repeat_penalty(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m")
    agent = _agent_over(tmp_path, backend)
    assert "repeat_penalty" not in _body_of(agent, backend)


def test_model_switch_keeps_the_code_default(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend)
    agent.gen_kwargs.pop("repeat_penalty")
    with patch.object(backend, "set_model", create=True):
        agent.set_model("other-model")
    assert agent.gen_kwargs["repeat_penalty"] == 1.0


def test_localm_server_body_carries_a_low_temperature(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend)
    assert _body_of(agent, backend)["temperature"] == 0.2


def test_explicit_temperature_wins_over_the_code_default(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend, temperature=0.7)
    assert _body_of(agent, backend)["temperature"] == 0.7


def test_third_party_server_body_has_no_temperature(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m")
    agent = _agent_over(tmp_path, backend)
    assert "temperature" not in _body_of(agent, backend)


def test_model_switch_keeps_the_code_temperature(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(tmp_path, backend)
    agent.gen_kwargs.pop("temperature")
    with patch.object(backend, "set_model", create=True):
        agent.set_model("other-model")
    assert agent.gen_kwargs["temperature"] == 0.2


def _project_with(tmp_path: Path, monkeypatch, toml: str) -> Path:
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    proj = tmp_path / "proj"
    (proj / ".localcoder").mkdir(parents=True)
    (proj / ".localcoder" / "config.toml").write_text(toml, encoding="utf-8")
    return proj


def test_project_config_repeat_penalty_reaches_the_request_body(tmp_path, monkeypatch):
    from localm.plugins.coder import runner
    from localm.plugins.coder.backends.http import HTTPBackend
    proj = _project_with(tmp_path, monkeypatch, "repeat_penalty = 1.15\n")
    gen_kw = runner.resolve_task_config(proj).gen_kw
    assert gen_kw["repeat_penalty"] == 1.15
    backend = HTTPBackend("http://127.0.0.1:8080/v1", "m", localm_server=True)
    agent = _agent_over(proj, backend, **gen_kw)
    assert _body_of(agent, backend)["repeat_penalty"] == 1.15


def test_project_config_bad_repeat_penalty_warns_and_keeps_default(
        tmp_path, monkeypatch, caplog):
    from localm.plugins.coder import runner
    proj = _project_with(tmp_path, monkeypatch, 'repeat_penalty = "high"\n')
    with caplog.at_level("WARNING"):
        gen_kw = runner.resolve_task_config(proj).gen_kw
    assert "repeat_penalty" not in gen_kw
    assert any("repeat_penalty" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
#  An explicit --url server identified after the agent was built              #
# --------------------------------------------------------------------------- #

def _late_url_backend(answer: dict):
    """An HTTPBackend for an explicit off-machine --url whose identity probe has
    not run yet, answering *answer* when it does; returns (backend, probes)."""
    from localm.plugins.coder.backends.http import HTTPBackend
    probes: list = []
    with patch("localm.netpolicy.check_url", lambda url, **kw: None):
        backend = HTTPBackend("http://192.0.2.10:8080/v1", "m", gate_mode="full",
                              user_typed_remote=True)

    def _answer(url):
        probes.append(url)
        return answer
    backend._read_identity = _answer
    backend.assume_ctx_window = True
    return backend, probes


def test_url_server_identified_late_gets_code_sampling(tmp_path):
    backend, probes = _late_url_backend({"app": "localm"})
    agent = _agent_over(tmp_path, backend)
    assert probes == [] and "repeat_penalty" not in agent.gen_kwargs
    body = _body_of(agent, backend)
    assert probes == ["http://192.0.2.10:8080/whoami"]
    assert body["repeat_penalty"] == 1.0
    assert body["temperature"] == 0.2


def test_url_server_identified_late_keeps_explicit_values(tmp_path):
    backend, _ = _late_url_backend({"app": "localm"})
    agent = _agent_over(tmp_path, backend, repeat_penalty=1.15, temperature=0.7)
    body = _body_of(agent, backend)
    assert body["repeat_penalty"] == 1.15
    assert body["temperature"] == 0.7


def test_url_server_identified_late_keeps_the_family_temperature(tmp_path):
    backend, _ = _late_url_backend({"app": "localm"})
    backend._model = "phi3-mini"
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path)
    body = _body_of(agent, backend)
    assert body["temperature"] == 0.3
    assert body["repeat_penalty"] == 1.0


def test_url_server_that_is_not_localm_gets_no_code_sampling(tmp_path):
    backend, probes = _late_url_backend({"app": "something-else"})
    agent = _agent_over(tmp_path, backend)
    body = _body_of(agent, backend)
    assert len(probes) == 1
    assert "repeat_penalty" not in body
    assert "temperature" not in body
