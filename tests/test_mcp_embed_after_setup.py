# SPDX-License-Identifier: AGPL-3.0-or-later
"""The MCP ``embed`` tool is always listed and answers right after ``setup_embeddings``,
also when no chat model is registered, and the downloaded model joins the model list."""

import json
from unittest.mock import MagicMock

import pytest

from localm.config import load_registry
from localm.inference import embedder
from localm.model_manager.embedding_entry import register_embedding_download
from localm.plugins.mcpserver.server import EngineCache, build_tools


@pytest.fixture
def downloaded(monkeypatch):
    folder = embedder._embeddings_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "small.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 64)
    monkeypatch.setattr(embedder, "resolve_embedding_model_path", lambda **k: str(path))
    monkeypatch.setattr(embedder, "probe_embedding_model", lambda *a, **k: 2)
    return path


def _text(result):
    return result["content"][0]["text"]


def test_embed_works_after_setup_without_a_chat_model(downloaded, monkeypatch):
    tools = build_tools(EngineCache())
    monkeypatch.setattr(embedder, "embed_texts", lambda texts: None)
    before = tools["embed"]["handler"]({"texts": ["a"]})
    assert before["isError"] and "setup_embeddings" in _text(before)
    assert "ready" in _text(tools["setup_embeddings"]["handler"]({}))
    monkeypatch.setattr(embedder, "embed_texts", lambda texts: [[0.5, 1.0] for _ in texts])
    after = tools["embed"]["handler"]({"texts": ["a", "b"]})
    assert not after["isError"], _text(after)
    assert json.loads(_text(after)) == [[0.5, 1.0], [0.5, 1.0]]


def test_embed_with_a_chat_model_and_no_search_model_names_the_tool_to_call():
    engine = MagicMock(active_requests=0, unloading=False)
    engine.embed.side_effect = NotImplementedError(
        "No embedding model. Run 'localm setup-embeddings'.")

    tools = build_tools(EngineCache(default_model="m", engine_factory=lambda name: engine))
    result = tools["embed"]["handler"]({"texts": ["a"]})
    assert result["isError"] and "Call setup_embeddings first" in _text(result)


def test_setup_adds_the_model_to_the_list_once(downloaded):
    setup = build_tools(EngineCache())["setup_embeddings"]["handler"]
    setup({})
    setup({})
    entries = [e for e in load_registry().values() if e.get("model_type") == "embedding"]
    assert len(entries) == 1 and entries[0]["source"] == "setup-embeddings"


def test_a_file_of_the_user_is_not_registered(tmp_path):
    own = tmp_path / "own.gguf"
    own.write_bytes(b"GGUF")
    assert register_embedding_download(str(own), "x") is None
    assert not load_registry()
