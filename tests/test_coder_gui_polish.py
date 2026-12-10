# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coder wording fixes: the resume feed line, the MCP server line and the
extract refusal list."""

from __future__ import annotations

from pathlib import Path

import pytest

from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.sessions import count_turns, format_saved_time
from localm.rag.extract import ExtractError, extract_bytes
from tests.test_coder_resume import _coder_app, _seed_checkpoint
from fastapi.testclient import TestClient


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


def test_turn_count_has_a_singular():
    assert count_turns(1) == "1 turn"
    assert count_turns(2) == "2 turns"
    assert count_turns(0) == "0 turns"
    assert count_turns(None) == "0 turns"


def test_saved_time_is_readable_and_never_raw_iso():
    assert format_saved_time("2026-11-20T10:05:33") == "2026-11-20 10:05"
    assert format_saved_time(None) == "earlier"
    assert format_saved_time("not a time") == "not a time"


def test_the_resume_feed_line_uses_both(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    proj.mkdir()
    app = _coder_app(tmp_path, monkeypatch, api_key="ownersecret")
    app.state.root_dir = str(proj)
    owner = {"Authorization": "Bearer ownersecret"}
    with TestClient(app) as client:
        a = client.post("/api/coder/sessions", headers=owner,
                        json={"cwd": str(proj), "mode": "log"})
        sess = _seed_checkpoint(app, a.json()["id"],
                                [{"role": "user", "content": "hi"}])
        pushed = []
        monkeypatch.setattr(sess, "_push", pushed.append)
        assert sess.resume_from_checkpoint() is True
    text = next(e["text"] for e in pushed if e["type"] == "info")
    assert "T" not in text.split("(saved ", 1)[1].split(",", 1)[0], text
    assert "1 turn)" in text, text


def _mcp_project(tmp_path: Path) -> Path:
    project = tmp_path / "p"
    (project / ".localcoder").mkdir(parents=True)
    (project / ".localcoder" / "config.toml").write_text(
        '[mcp.servers.s]\ncommand = "c"\ntrusted = true\n', encoding="utf-8")
    return project


def test_the_server_line_carries_the_trust_note_only_when_asked(tmp_path):
    hooks = ToolHooks.load(_mcp_project(tmp_path))
    assert hooks is not None
    assert "trusted = true" in hooks.describe_mcp()[0]
    assert "trusted" not in hooks.describe_mcp(trust_note=False)[0]


def test_the_extract_refusal_lists_no_image_types_without_an_image_reader():
    with pytest.raises(ExtractError) as plain:
        extract_bytes(b"\x00\x01\x02\x03" * 8, "pic.bmp")
    assert ".png" not in str(plain.value) and ".txt" in str(plain.value)
    with pytest.raises(ExtractError) as described:
        extract_bytes(b"\x00\x01\x02\x03" * 8, "pic.bmp",
                      describe_image_fn=lambda data, name: None)
    assert ".png" in str(described.value)


def test_the_hooks_route_server_line_has_no_trust_note(tmp_path, monkeypatch):
    from tests.test_coder_mcp_trust import _owner_app

    project = _mcp_project(tmp_path)
    app, owner = _owner_app(tmp_path, monkeypatch, project)
    with TestClient(app) as client:
        data = client.get("/api/coder/hooks", headers=owner,
                          params={"cwd": str(project)}).json()
    (srv,) = data["mcp_servers"]
    assert srv["trusted_calls"] is True
    assert "trusted" not in srv["line"], srv["line"]
