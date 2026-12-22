# SPDX-License-Identifier: AGPL-3.0-or-later
"""The known embedding models download from a pinned commit and are refused when the
file's sha256 is not the pinned one."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from localm.inference import embedder


@pytest.fixture
def allow(monkeypatch):
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "allow")
    monkeypatch.setattr("localm.netpolicy.download_refusal", lambda url: None)


def _fake_download(content: bytes, seen: dict):
    def _download(repo, filename, local_dir=None, endpoint=None, **kw):
        seen.update(kw)
        out = Path(local_dir) / filename
        out.write_bytes(content)
        return str(out)
    return _download


class TestPinTable:
    def test_every_known_model_is_pinned_to_a_commit_and_a_sha256(self):
        for name, key in embedder.KNOWN_EMBEDDING_MODELS.items():
            assert key in embedder._EMBEDDING_PINS, f"{name} has no pin"
            revision, digest = embedder._EMBEDDING_PINS[key]
            assert re.fullmatch(r"[0-9a-f]{40}", revision), (name, revision)
            assert re.fullmatch(r"[0-9a-f]{64}", digest), (name, digest)

    def test_no_pin_names_a_model_that_is_not_known(self):
        assert set(embedder._EMBEDDING_PINS) == set(embedder.KNOWN_EMBEDDING_MODELS.values())


class TestPinnedDownload:
    def _pin(self, monkeypatch, content: bytes):
        digest = hashlib.sha256(content).hexdigest()
        monkeypatch.setattr(embedder, "_EMBEDDING_PINS",
                            {("org/repo", "model.gguf"): ("a" * 40, digest)})

    def test_the_download_is_made_from_the_pinned_commit(self, tmp_path, monkeypatch, allow):
        self._pin(monkeypatch, b"the real bytes")
        seen: dict = {}
        monkeypatch.setattr("huggingface_hub.hf_hub_download",
                            _fake_download(b"the real bytes", seen))
        (tmp_path / "embeddings").mkdir()
        dest = tmp_path / "embeddings" / "model.gguf"
        got = embedder._download_known("m", "org/repo", "model.gguf", dest, True)
        assert got == str(dest) and dest.is_file()
        assert dest.read_bytes() == b"the real bytes"
        assert seen["revision"] == "a" * 40
        assert [p.name for p in dest.parent.iterdir()] == ["model.gguf"]

    def test_a_file_with_another_sha256_is_deleted_and_refused(self, tmp_path, monkeypatch, allow):
        self._pin(monkeypatch, b"the real bytes")
        monkeypatch.setattr("huggingface_hub.hf_hub_download",
                            _fake_download(b"swapped bytes", {}))
        dest = tmp_path / "model.gguf"
        assert embedder._download_known("m", "org/repo", "model.gguf", dest, True) is None
        assert list(tmp_path.iterdir()) == []
        assert "sha256" in (embedder.last_error() or "")

    def test_a_model_without_a_pin_downloads_as_before(self, tmp_path, monkeypatch, allow):
        monkeypatch.setattr(embedder, "_EMBEDDING_PINS", {})
        seen: dict = {}
        monkeypatch.setattr("huggingface_hub.hf_hub_download",
                            _fake_download(b"anything", seen))
        dest = tmp_path / "model.gguf"
        assert embedder._download_known("m", "org/repo", "model.gguf", dest, True) == str(dest)
        assert "revision" not in seen


class TestSetupEmbeddingsRegistration:
    def _register_with_file(self, tmp_path, monkeypatch, content):
        from click.testing import CliRunner

        from localm.cli.maintenance import setup_embeddings
        from localm.config import load_registry

        repo_file = embedder.KNOWN_EMBEDDING_MODELS[embedder.DEFAULT_EMBEDDING_MODEL]
        pin = embedder._EMBEDDING_PINS[repo_file]
        monkeypatch.setattr(embedder, "_EMBEDDING_PINS", {
            repo_file: (pin[0], hashlib.sha256(b"the real bytes").hexdigest())})
        model_file = tmp_path / repo_file[1]
        model_file.write_bytes(content)
        monkeypatch.setattr(embedder, "_embeddings_dir", lambda: tmp_path)
        monkeypatch.setattr(embedder, "resolve_embedding_model_path",
                            lambda **_: str(model_file))
        monkeypatch.setattr(embedder, "probe_embedding_model", lambda path: 384)
        result = CliRunner().invoke(setup_embeddings, [])
        assert result.exit_code == 0, result.output
        return [e for n, e in load_registry().items() if n.startswith("embedding-")]

    def test_a_file_that_matches_the_pin_is_registered_with_its_digest(
            self, tmp_path, monkeypatch):
        entries = self._register_with_file(tmp_path, monkeypatch, b"the real bytes")
        assert len(entries) == 1
        assert entries[0]["sha256"] == hashlib.sha256(b"the real bytes").hexdigest()

    def test_a_file_that_does_not_match_is_registered_without_a_digest(
            self, tmp_path, monkeypatch):
        entries = self._register_with_file(tmp_path, monkeypatch, b"some other bytes")
        assert len(entries) == 1 and "sha256" not in entries[0]


class TestSetupEmbeddingsBackfillConsole:
    def test_the_memory_backfill_runs_with_the_native_console_paused(
            self, tmp_path, monkeypatch):
        from click.testing import CliRunner

        from localm.cli.maintenance import setup_embeddings
        from localm.debuglog import native_console_is_paused

        model_file = tmp_path / "model.gguf"
        model_file.write_bytes(b"x")
        monkeypatch.setattr(embedder, "_embeddings_dir", lambda: tmp_path)
        monkeypatch.setattr(embedder, "resolve_embedding_model_path",
                            lambda **_: str(model_file))
        monkeypatch.setattr(embedder, "probe_embedding_model", lambda path: 384)
        monkeypatch.setattr("localm.memory.store._memory_root", lambda ns: tmp_path)
        monkeypatch.setattr("localm.memory.backfill.vectorless_scan",
                            lambda root: (1, 0))
        seen = []

        def fake_backfill(root, embed_fn):
            seen.append(native_console_is_paused())
            return {"embedded": 1, "remaining": 0, "unreadable": 0}
        monkeypatch.setattr("localm.memory.backfill.backfill_all", fake_backfill)

        result = CliRunner().invoke(setup_embeddings, [])

        assert result.exit_code == 0, result.output
        assert seen == [True]
        assert native_console_is_paused() is False


class _Hub:
    """A local server that answers like the model hub for one file; *cut* ends the
    transfer half way."""

    def __init__(self, content: bytes, cut: bool = False):
        import http.server
        import threading
        self.asked: list = []
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _head(self):
                hub.asked.append((self.command, self.path))
                self.send_response(200)
                self.send_header("ETag", '"' + hashlib.sha256(content).hexdigest() + '"')
                self.send_header("X-Repo-Commit", "a" * 40)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()

            do_HEAD = _head

            def do_GET(self):
                self._head()
                self.wfile.write(content[:len(content) // 2] if cut else content)
                self.close_connection = True

            def log_message(self, *_a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"


class TestADownloadedModelIsListed:
    @pytest.fixture
    def models(self, tmp_path, monkeypatch):
        import localm.config as config
        from localm import model_manager as mm
        (tmp_path / "models").mkdir()
        monkeypatch.setattr(mm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(config, "REGISTRY_FILE", tmp_path / "registry.json")
        monkeypatch.setattr(embedder, "_embeddings_dir", lambda: tmp_path / "models" / "embeddings")
        monkeypatch.setattr(embedder, "KNOWN_EMBEDDING_MODELS", {"small": ("org/repo", "small-q4.gguf")})
        return mm

    def _run(self, tmp_path, monkeypatch, *, cut=False, pin=None, **kw):
        from tests.test_model_removal import gguf
        content = gguf(tmp_path / "source.gguf", "bert").read_bytes()
        digest = pin or hashlib.sha256(content).hexdigest()
        monkeypatch.setattr(embedder, "_EMBEDDING_PINS",
                            {("org/repo", "small-q4.gguf"): ("a" * 40, digest)})
        with _Hub(content, cut) as hub:
            monkeypatch.setattr(embedder, "_HF_ENDPOINT", hub.url)
            got = embedder.resolve_embedding_model_path(allow_download=True, spec="small", **kw)
        assert any(method == "GET" for method, _path in hub.asked)
        return got, digest

    @pytest.mark.parametrize("list_as", [None, "embedding-small"])
    def test_with_its_source_before_any_scan(self, tmp_path, monkeypatch, allow, models, list_as):
        got, digest = self._run(tmp_path, monkeypatch, list_as=list_as)
        [(name, entry)] = models.load_registry().items()
        assert name == (list_as or "small-q4") and entry["path"] == got
        assert (entry["source"], entry["sha256"]) == ("hf:org/repo", digest)
        models.sync_models_dir(backfill_mmproj=False)
        assert list(models.load_registry()) == [name]
        assert entry["model_type"] == models.load_registry()[name]["model_type"] == "embedding"

    @pytest.mark.parametrize("how", ["cut off", "wrong file"])
    def test_and_a_failed_download_is_not(self, tmp_path, monkeypatch, allow, models, how):
        got, _ = self._run(tmp_path, monkeypatch, cut=how == "cut off",
                           pin="0" * 64 if how == "wrong file" else None)
        assert got is None and models.load_registry() == {}
        assert not (tmp_path / "models" / "embeddings" / "small-q4.gguf").exists()
