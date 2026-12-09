# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every switch of the embedding model is real and verified.

* ``localm setup-embeddings`` and the MCP ``setup_embeddings`` tool load the model
  and embed a test string BEFORE they write ``embedding_model`` or say "ready";
  a file that cannot produce embeddings is reported with the reason, and the
  setting stays as it was.
* A running process follows the ``embedding_model`` config: when another process
  changes it, the next ``get_embedder()`` unloads the old model and loads the
  configured one, because RAG labels new vectors with the configured name.
"""

from __future__ import annotations

import math

import pytest

from localm.inference import embedder as emb


@pytest.fixture(autouse=True)
def _reset():
    emb.reset_embedder()
    yield
    emb.reset_embedder()


# --------------------------------------------------------------------------- #
#  probe_embedding_model                                                       #
# --------------------------------------------------------------------------- #

def _fake_embedder(monkeypatch, *, boom=None, vecs=None, pooling=None):
    made = []

    class _Fake:
        def __init__(self, path, **kw):
            if boom is not None:
                raise boom
            self.model_path = path
            self.kw = kw
            self.effective_pooling = pooling
            self.closed = False
            made.append(self)

        def embed(self, texts):
            return vecs if vecs is not None else [[0.1, 0.2, 0.3]]

        def close(self):
            self.closed = True

    monkeypatch.setattr(emb, "IsolatedEmbedder", _Fake)
    return made


def test_probe_loads_on_the_cpu_and_returns_the_dimension(monkeypatch, tmp_path):
    made = _fake_embedder(monkeypatch, vecs=[[0.5] * 384])
    assert emb.probe_embedding_model(str(tmp_path / "m.gguf")) == 384
    assert made[0].kw["n_gpu_layers"] == 0, "the probe never touches the GPU"
    assert made[0].closed, "the probe unloads what it loaded"
    assert emb.loaded_path() is None, "the shared embedder is left alone"


@pytest.mark.parametrize("kwargs, said", [
    ({"boom": RuntimeError("bad magic")}, "could not be loaded (bad magic)"),
    ({"vecs": []}, "empty vector"),
    ({"vecs": [[]]}, "empty vector"),
    ({"vecs": [[0.1, math.nan]]}, "non-finite"),
    ({"pooling": emb._POOLING_RANK}, "reranker"),
])
def test_probe_names_why_a_model_cannot_embed(monkeypatch, tmp_path, kwargs, said):
    made = _fake_embedder(monkeypatch, **kwargs)
    with pytest.raises(emb.EmbeddingProbeFailed) as exc:
        emb.probe_embedding_model(str(tmp_path / "m.gguf"))
    assert said in str(exc.value)
    assert all(m.closed for m in made)


# --------------------------------------------------------------------------- #
#  localm setup-embeddings                                                     #
# --------------------------------------------------------------------------- #

def _junk(tmp_path):
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"\x00" * 1024)
    return junk


def _probe_refuses(monkeypatch):
    calls = []

    def probe(path):
        calls.append(path)
        raise emb.EmbeddingProbeFailed("it could not be loaded (not a GGUF file)")
    monkeypatch.setattr(emb, "probe_embedding_model", probe)
    return calls


def test_cli_refuses_a_junk_model_and_keeps_the_setting(cli_runner, monkeypatch, tmp_path):
    from localm.cli.maintenance import setup_embeddings
    from localm.config import load_config, update_config
    update_config(lambda c: c.update({"embedding_model": "bge-small-en-v1.5"}))
    junk = _junk(tmp_path)
    calls = _probe_refuses(monkeypatch)

    result = cli_runner.invoke(setup_embeddings, ["--model", str(junk), "--yes"])

    assert load_config().get("embedding_model") == "bge-small-en-v1.5", \
        "a model that cannot embed must not be written"
    assert result.exit_code == 1, result.output
    flat = " ".join(result.output.split())
    assert "Embedding model ready" not in flat
    assert "cannot be used as the embedding model" in flat
    assert "not a GGUF file" in flat
    assert "stays bge-small-en-v1.5" in flat
    assert calls == [str(junk)]


def test_cli_without_model_reports_a_broken_configured_model(cli_runner, monkeypatch, tmp_path):
    from localm.cli.maintenance import setup_embeddings
    from localm.config import update_config
    junk = _junk(tmp_path)
    update_config(lambda c: c.update({"embedding_model": str(junk)}))
    _probe_refuses(monkeypatch)

    result = cli_runner.invoke(setup_embeddings, [])

    assert result.exit_code == 1, result.output
    assert "Embedding model ready" not in result.output
    assert "not a GGUF file" in " ".join(result.output.split())


def test_cli_writes_the_setting_only_after_the_probe_passed(cli_runner, monkeypatch, tmp_path):
    from localm.cli.maintenance import setup_embeddings
    from localm.config import load_config
    model = tmp_path / "good.gguf"
    model.write_bytes(b"x")
    seen = []

    def probe(path):
        seen.append(load_config().get("embedding_model"))
        return 384
    monkeypatch.setattr(emb, "probe_embedding_model", probe)

    result = cli_runner.invoke(setup_embeddings, ["--model", str(model), "--yes"])

    assert result.exit_code == 0, result.output
    assert seen and seen[0] != str(model), "the probe runs before the write"
    assert load_config().get("embedding_model") == str(model)
    flat = " ".join(result.output.split())
    assert "Embedding model ready" in flat and "384-dim" in flat
    assert "running localm server switches to it" in flat


# --------------------------------------------------------------------------- #
#  MCP setup_embeddings                                                        #
# --------------------------------------------------------------------------- #

def test_mcp_tool_refuses_a_model_that_cannot_embed(cli_runner, monkeypatch, tmp_path):
    from localm.config import load_config
    from localm.model_manager import update_registry
    from localm.plugins.mcpserver.server import EngineCache, build_tools
    junk = _junk(tmp_path)
    update_registry(lambda reg: reg.__setitem__("junk", {
        "path": str(junk), "source": "local", "model_type": "embedding"}))
    _probe_refuses(monkeypatch)
    tools = build_tools(EngineCache(default_model=None,
                                    engine_factory=lambda *a, **k: None),
                        enable_images=False, enable_coder=False)
    before = load_config().get("embedding_model")

    out = tools["setup_embeddings"]["handler"]({"model": "junk"})

    assert load_config().get("embedding_model") == before
    assert out.get("isError") is True, out
    assert "not a GGUF file" in str(out)
    assert "ready" not in str(out).lower()


# --------------------------------------------------------------------------- #
#  A running process follows the embedding_model config                        #
# --------------------------------------------------------------------------- #

class _Loaded:
    instances: list = []

    def __init__(self, path, **kw):
        self.model_path = path
        self.dim = 3
        self.active_requests = 0
        self.closed = False
        self.stopped = False
        type(self).instances.append(self)

    def close(self):
        self.closed = True

    def stop(self):
        self.stopped = True


@pytest.fixture
def two_models(cli_runner, monkeypatch, tmp_path):
    from localm.config import update_config
    _Loaded.instances = []
    monkeypatch.setattr(emb, "IsolatedEmbedder", _Loaded)
    monkeypatch.setattr(emb, "_maybe_swap_for_embedder", lambda path, ngl: None)
    monkeypatch.setattr(emb, "_choose_embedder_gpu_layers", lambda path, cfg: (0, None))
    a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    update_config(lambda c: c.update({"embedding_model": str(a)}))

    def configure(spec):
        update_config(lambda c: c.update({"embedding_model": spec}))
    return a, b, configure


def test_a_config_change_from_another_process_switches_the_model(two_models):
    a, b, configure = two_models
    first = emb.get_embedder()
    assert first.model_path == str(a)

    configure(str(b))
    second = emb.get_embedder()

    assert second is not first and second.model_path == str(b)
    assert first.closed, "the old model is unloaded"
    assert emb.get_embedder() is second, "and the new one is kept"


def test_the_same_file_under_another_name_keeps_the_loaded_model(two_models):
    a, _b, configure = two_models
    first = emb.get_embedder()

    configure(str(a.parent / "." / a.name))

    assert emb.get_embedder() is first
    assert not first.closed


def test_a_busy_old_model_is_stopped_so_no_caller_gets_its_vectors(two_models):
    _a, b, configure = two_models
    first = emb.get_embedder()
    first.active_requests = 1

    configure(str(b))
    second = emb.get_embedder()

    assert second.model_path == str(b)
    assert first.stopped, "an in-flight embed on the old model is stopped"


def test_an_unreadable_config_keeps_the_loaded_model(two_models, monkeypatch):
    _a, _b, _configure = two_models
    first = emb.get_embedder()
    import localm.config as cfg
    monkeypatch.setattr(cfg, "load_config_checked",
                        lambda: ({"embedding_model": "bge-small-en-v1.5"}, False))

    assert emb.get_embedder() is first
    assert not first.closed


def test_reset_with_expected_leaves_another_embedder_alone(two_models):
    first = emb.get_embedder()
    assert emb.reset_embedder(expected=object()) is False
    assert emb.get_embedder() is first and not first.closed
    assert emb.reset_embedder(expected=first) is True
    assert first.closed
