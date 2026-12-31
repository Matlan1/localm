# SPDX-License-Identifier: AGPL-3.0-or-later
"""What `localm coder` says on its edge paths: a server that does not answer or
refuses, a provider key, a resumed id that matches nothing, an unknown episode
id, --estimate, --ci colours, a disabled plugin, and a reply another model gave."""

from __future__ import annotations

import json
import re
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from urllib3.exceptions import MaxRetryError, NameResolutionError
from click.testing import CliRunner

from localm.plugins.coder.backends.http import (
    CoderAuthError,
    CoderServerError,
    HTTPBackend,
    _raise_for_status,
)
from localm.plugins.coder import which_tests
from localm.plugins.coder.cli import _main


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("TERM", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    return home


@pytest.fixture
def proj(home, tmp_path, monkeypatch):
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    p = tmp_path / "proj"
    p.mkdir()
    backend = MagicMock()
    backend.model_id = "stub-model"
    backend._base_url = "http://127.0.0.1:9/v1"
    agent = MagicMock()
    agent._patch_chunks = []
    agent.notes_news.return_value = None
    agent.has_patch.return_value = False
    agent.tests_at_end.return_value = which_tests.Choice(which_tests.ALL, False)
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
    monkeypatch.setattr(_main, "build_agent", lambda *a, **k: agent)
    monkeypatch.setattr(_main, "run_single_task", MagicMock())
    monkeypatch.setattr(_main, "finish_agent", lambda a: None)
    monkeypatch.setattr(_main, "_repl", MagicMock())
    return SimpleNamespace(path=p, agent=agent)


def _flat(output: str) -> str:
    """*output* with panel borders and line wrapping collapsed to single spaces."""
    return re.sub(r"[\u2502\u256d\u256e\u256f\u2570\u2500\s]+", " ", output)


def _invoke(proj, *args):
    return CliRunner().invoke(_main.main, ["-m", "stub-model", "--cwd", str(proj.path), *args])


class TestAOneShotThatCannotReachOrIsRefused:
    def test_no_server_answering_is_one_line_not_a_crash(self, proj, monkeypatch):
        monkeypatch.setattr(_main, "run_single_task", MagicMock(
            side_effect=requests.ConnectionError("Max retries exceeded")))
        r = _invoke(proj, "--yes", "do x")
        assert r.exit_code == 1
        assert "No model server answers at http://127.0.0.1:9/v1" in r.output
        assert not isinstance(r.exception, requests.ConnectionError)

    @pytest.mark.parametrize("named, said", [
        (True, "Could not reach Anthropic: the name api.anthropic.com was not found."),
        (False, "Could not reach Anthropic: no connection to api.anthropic.com."),
    ])
    def test_an_unreachable_provider_is_named_without_a_local_server(
            self, proj, monkeypatch, named, said):
        _main._build_backend()._base_url = "https://api.anthropic.com/v1"
        cause = NameResolutionError("api.anthropic.com", None,
                                    socket.gaierror(11001, "getaddrinfo failed"))
        error = requests.ConnectionError(
            MaxRetryError(None, "/v1/messages", cause) if named
            else "Connection refused")
        monkeypatch.setattr(_main, "run_single_task", MagicMock(side_effect=error))
        r = _invoke(proj, "--yes", "do x")
        assert r.exit_code == 1
        output = _flat(r.output)
        assert f"{said} Check the internet connection." in output
        assert "--no-server" not in output and "model server" not in output

    def test_a_server_refusal_is_one_line_not_a_crash(self, proj, monkeypatch):
        monkeypatch.setattr(_main, "run_single_task", MagicMock(
            side_effect=CoderServerError("HTTP 302 redirect from x refused")))
        r = _invoke(proj, "--yes", "--ci", "do x")
        assert r.exit_code == 2
        assert "HTTP 302 redirect from x refused" in r.output


class TestMessages:
    def test_estimate_has_no_unattended_warning(self, proj, monkeypatch):
        monkeypatch.setattr(_main, "_run_estimate", MagicMock())
        r = _invoke(proj, "--estimate", "do x")
        assert r.exit_code == 0, r.output
        assert "Unattended one-shot" not in r.output

    def test_a_resumed_id_that_matches_nothing_explains_the_task_order(self, proj):
        proj.agent.resume_session.return_value = None
        r = _invoke(proj, "-r", "fix")
        text = _flat(r.output)
        assert "No saved session with id 'fix'" in text
        assert 'localm coder "fix" --resume' in text

    def test_ci_turns_off_colour_on_the_existing_consoles(self, proj, monkeypatch):
        from localm.plugins.coder import display
        monkeypatch.setattr(display.console, "no_color", False)
        monkeypatch.setattr(display.err_console, "no_color", False)
        r = _invoke(proj, "--ci", "do x")
        assert r.exit_code == 0, r.output
        assert display.console.no_color is True and display.err_console.no_color is True


class TestEpisodeIdsThatDoNotExist:
    @pytest.mark.parametrize("flag", ["--forget-episode", "--restore-episode"])
    def test_exit_code_is_one(self, home, tmp_path, flag):
        from localm.plugins.engine import PluginManager
        PluginManager(None).set_installed_state("coder", True)
        r = CliRunner().invoke(_main.main, ["--cwd", str(tmp_path), flag, "nope"])
        assert r.exit_code == 1, r.output
        assert "nope" in r.output


def test_an_installed_but_disabled_plugin_is_told_to_enable(home, monkeypatch, tmp_path):
    from localm.plugins.engine import PluginManager
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: False)
    monkeypatch.setattr(PluginManager, "is_installed", lambda self, name: True)
    r = CliRunner().invoke(_main.main, ["--cwd", str(tmp_path), "do x"])
    assert r.exit_code == 1
    assert "localm plugin enable coder" in r.output
    assert "plugin install" not in r.output


class _Resp:
    def __init__(self, code, url):
        self.status_code = code
        self.url = url


class TestKeyAdvice:
    def test_openai_names_its_key_variable(self):
        be = HTTPBackend("https://api.openai.com/v1", "gpt-4o", trusted_peer=True)
        with pytest.raises(CoderAuthError) as exc:
            _raise_for_status(_Resp(401, "https://api.openai.com/v1/chat"),
                              be._auth_advice())
        assert "OPENAI_API_KEY" in str(exc.value) and "localm key" not in str(exc.value)

    def test_anthropic_names_its_key_variable(self):
        be = HTTPBackend("https://api.anthropic.com/v1", "claude", anthropic=True,
                         trusted_peer=True)
        assert "ANTHROPIC_API_KEY" in be._auth_advice()

    def test_localm_keeps_its_key_advice(self):
        be = HTTPBackend("http://127.0.0.1:8642/v1", "m", localm_server=True,
                         trusted_peer=True)
        assert "localm key show --reveal" in be._auth_advice()

    def test_a_custom_url_names_the_flag_the_variable_and_the_localm_command(self):
        be = HTTPBackend("http://127.0.0.1:9000/v1", "m", trusted_peer=True)
        advice = be._auth_advice()
        assert "--api-key <key>" in advice
        assert "LOCALM_API_KEY" in advice
        assert "localm key show --reveal" in advice
        assert "OPENAI_API_KEY" not in advice and "ANTHROPIC_API_KEY" not in advice


class TestAnotherModelAnswered:
    def _headers(self, **payload):
        return {"X-Localm-Model-Routing": json.dumps(payload)}

    def test_a_routed_reply_is_said_once_per_model(self):
        be = HTTPBackend("http://127.0.0.1:8642/v1", "small", localm_server=True,
                         trusted_peer=True)
        seen = []
        be.on_routing_note = seen.append
        routed = self._headers(resolved="big-vision", requested="small", routed=True,
                               pinned=False)
        be._note_routing(routed)
        be._note_routing(routed)
        assert len(seen) == 1 and "big-vision" in seen[0] and "small" in seen[0]
        assert be.routing_note is None

    def test_a_reply_from_the_named_model_says_nothing(self):
        be = HTTPBackend("http://127.0.0.1:8642/v1", "small", localm_server=True,
                         trusted_peer=True)
        seen = []
        be.on_routing_note = seen.append
        be._note_routing(self._headers(resolved="small", requested="small",
                                       routed=False, pinned=True))
        assert seen == []
