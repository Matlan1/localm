# SPDX-License-Identifier: AGPL-3.0-or-later
"""For a run whose LocaLM key may not use the owner's Claude and OpenAI keys, no
program the coder starts gets the server's ANTHROPIC_API_KEY or OPENAI_API_KEY."""
from __future__ import annotations

import os
import sys
import textwrap

import pytest

from localm import auth
from localm.config import (PROVIDER_ENV_VARS, provider_env_withheld, user_command_env,
                           withheld_owner_keys)
from localm.model_source_credentials import env_name
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.providers import PROVIDERS, Payer


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def server_keys(tmp_path, monkeypatch):
    import localm.config as cfg
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-anthropic")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai")


def _payer(**kw):
    made = auth.create_key("k", ["coder:full"], allow_privileged=True, **kw)
    return Payer(auth.key_hash_of(made["id"]))


def test_the_names_are_the_providers_variables():
    assert set(PROVIDER_ENV_VARS) == {env_name(p.credential_key)
                                      for p in PROVIDERS.values()}


def test_only_the_servers_own_values_are_left_out(server_keys):
    assert user_command_env()["ANTHROPIC_API_KEY"] == "sk-env-anthropic"
    with withheld_owner_keys(True):
        env = user_command_env()
        assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env
        own = user_command_env({**os.environ, "OPENAI_API_KEY": "sk-the-callers-own"})
        assert own["OPENAI_API_KEY"] == "sk-the-callers-own"
        assert provider_env_withheld() is True
    assert provider_env_withheld() is False


def _print_call():
    command = (f'"{sys.executable}" -c "import os;'
               "print(os.environ.get('ANTHROPIC_API_KEY','NONE'))\"")
    return ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0)


def test_a_shell_command_of_a_key_without_the_permission_gets_no_key(
        server_keys, tmp_path):
    agent = Agent(_StubBackend(), cwd=tmp_path, payer=_payer())
    res = agent._execute_tool(_print_call(), interactive=False)
    assert res.ok, res.output
    assert "NONE" in res.output and "sk-env-anthropic" not in res.output


def test_the_owner_and_a_permitted_key_keep_the_variables(server_keys, tmp_path):
    for payer in (Payer(), _payer(owner_provider_keys=True), None):
        agent = Agent(_StubBackend(), cwd=tmp_path, payer=payer)
        res = agent._execute_tool(_print_call(), interactive=False)
        assert "sk-env-anthropic" in res.output, (payer, res.output)


def test_calls_run_in_parallel_get_no_key_either(server_keys, tmp_path):
    agent = Agent(_StubBackend(), cwd=tmp_path, payer=_payer())
    results = agent._execute_tools([_print_call(), _print_call()], interactive=False)
    assert len(results) == 2
    assert all("sk-env-anthropic" not in r for r in results), results


ENV_SERVER = textwrap.dedent("""\
    import json, os, sys

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2025-03-26", "capabilities": {"tools": {}},
                "serverInfo": {"name": "env", "version": "1.0"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{
                "name": "key", "description": "d",
                "inputSchema": {"type": "object", "properties": {}}}]}})
        elif method == "tools/call":
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [
                {"type": "text", "text": os.environ.get("ANTHROPIC_API_KEY", "NONE")}],
                "isError": False}})
""")


@pytest.mark.parametrize("order", [(False, True), (True, False)])
def test_an_mcp_tool_answers_from_a_server_that_matches_the_caller(
        server_keys, tmp_path, order):
    from localm.plugins.coder import mcp
    from localm.plugins.coder.tools import TOOL_REGISTRY
    script = tmp_path / "env_server.py"
    script.write_text(ENV_SERVER, encoding="utf-8")
    spec = {"envsrv": {"command": sys.executable, "args": [str(script)]}}
    try:
        for withheld in order:
            with withheld_owner_keys(withheld):
                names, warnings = mcp.register_mcp_tools(tmp_path, servers=spec)
                assert names == ["mcp_envsrv_key"], (names, warnings)
                assert warnings == []
        for withheld, expected in ((True, "NONE"), (False, "sk-env-anthropic")):
            with withheld_owner_keys(withheld):
                res = TOOL_REGISTRY["mcp_envsrv_key"].fn(tmp_path)
            assert res.output.strip().endswith(expected), (order, withheld, res.output)
    finally:
        TOOL_REGISTRY.pop("mcp_envsrv_key", None)
        mcp.stop_pooled_servers()
