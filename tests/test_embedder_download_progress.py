# SPDX-License-Identifier: AGPL-3.0-or-later
"""A one-time embedding-model download reports its progress (bytes received of
the total) to the caller instead of drawing a bar on the server console."""

from __future__ import annotations

import io
import logging

import pytest

from localm.inference import embedder
from tests._net_config import set_config

MB = 1024 * 1024


def _fake_hf_download(chunks, total):
    """An ``hf_hub_download`` stand-in that drives ``tqdm_class`` through
    huggingface_hub's own progress-bar factory, as its HTTP download does."""
    def _download(repo, filename, local_dir=None, endpoint=None, tqdm_class=None,
                  token=None):
        from pathlib import Path
        from huggingface_hub.utils.tqdm import _create_progress_bar, tqdm
        bar = _create_progress_bar(cls=tqdm_class or tqdm, log_level=logging.INFO,
                                   name="huggingface_hub.http_get", unit="B",
                                   unit_scale=True, total=total, initial=0,
                                   desc=filename)
        with bar:
            for n in chunks:
                bar.update(n)
        out = Path(local_dir) / filename
        out.write_bytes(b"gguf")
        return str(out)
    return _download


class TestProgressLine:
    def test_with_total(self):
        assert (embedder.download_progress_line("the embedding model x", 13 * MB, 130 * MB)
                == "Downloading the embedding model x: 13 of 130 MB (10%)...")

    def test_without_total(self):
        assert (embedder.download_progress_line("m", 5 * MB, None)
                == "Downloading m: 5 MB...")


class TestReporter:
    def test_each_update_is_counted_and_reported_when_due(self):
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        bar = cls(total=4 * MB, initial=MB, desc="f")
        bar.update(MB)
        bar.update(2 * MB)
        bar.close()
        assert lines == ["Downloading m: 2 of 4 MB (50%)...",
                         "Downloading m: 4 of 4 MB (100%)..."]

    def test_a_raising_callback_does_not_break_the_download(self):
        def _boom(text):
            raise RuntimeError("sink gone")
        cls = embedder._download_progress_class("m", _boom, every=0.0)
        bar = cls(total=MB)
        bar.update(MB)
        bar.close()


class TestDownloadKnown:
    @pytest.fixture
    def allow(self, monkeypatch):
        monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "allow")
        monkeypatch.setattr("localm.netpolicy.download_refusal", lambda url: None)

    def test_progress_reaches_the_caller(self, tmp_path, monkeypatch, allow):
        monkeypatch.setattr("huggingface_hub.hf_hub_download",
                            _fake_hf_download([MB, MB, MB], 3 * MB))
        lines = []
        dest = tmp_path / "model.gguf"
        got = embedder._download_known("bge", "org/repo", "model.gguf", dest, True,
                                       on_progress=lines.append)
        assert got and dest.is_file()
        assert lines and lines[0].startswith("Downloading the embedding model bge: ")
        assert "of 3 MB" in lines[0]

    def test_without_a_callback_the_download_draws_no_bar(self, tmp_path, monkeypatch, allow):
        seen = {}

        def _download(repo, filename, local_dir=None, endpoint=None, **kw):
            seen.update(kw)
            from pathlib import Path
            out = Path(local_dir) / filename
            out.write_bytes(b"gguf")
            return str(out)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
        embedder._download_known("bge", "org/repo", "model.gguf",
                                 tmp_path / "model.gguf", True)
        buf = io.StringIO()
        bar = seen["tqdm_class"](total=100, unit="B", disable=False, file=buf, mininterval=0)
        bar.update(50)
        bar.close()
        assert buf.getvalue() == ""


class TestWillDownloadOnFirstUse:
    @pytest.fixture
    def fresh(self, monkeypatch, tmp_path):
        monkeypatch.setattr(embedder, "_EMBEDDER", None)
        monkeypatch.setattr(embedder, "_TRIED_DOWNLOAD", False)
        monkeypatch.setattr(embedder, "_embeddings_dir", lambda: tmp_path)
        monkeypatch.setattr(embedder, "_current_spec", lambda: "bge-small-en-v1.5")
        monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "allow")
        return tmp_path

    def test_a_missing_known_model_under_allow_will_download(self, fresh):
        assert embedder.will_download_on_first_use() is True

    def test_a_missing_known_model_under_ask_will_not_download(self, fresh, monkeypatch):
        monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "ask")
        assert embedder.will_download_on_first_use() is False

    def test_a_model_on_disk_will_not(self, fresh):
        _repo, filename = embedder.KNOWN_EMBEDDING_MODELS["bge-small-en-v1.5"]
        (fresh / filename).write_bytes(b"gguf")
        assert embedder.will_download_on_first_use() is False

    @pytest.mark.parametrize("change", ["loaded", "tried", "off", "path"])
    def test_any_other_state_will_not(self, fresh, monkeypatch, change):
        if change == "loaded":
            monkeypatch.setattr(embedder, "_EMBEDDER", object())
        elif change == "tried":
            monkeypatch.setattr(embedder, "_TRIED_DOWNLOAD", True)
        elif change == "off":
            monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "off")
        else:
            monkeypatch.setattr(embedder, "_current_spec", lambda: "/path/to/x.gguf")
        assert embedder.will_download_on_first_use() is False


class TestXetDownloads:
    def test_a_xet_download_reports_through_one_bar(self):
        from huggingface_hub.utils._xet_progress_reporting import (
            XetDownloadProgressReporter,
        )
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        reporter = XetDownloadProgressReporter(
            reconstruction_desc="model.gguf", total=4 * MB, log_level=logging.INFO,
            name="huggingface_hub.xet_get", tqdm_class=cls)
        assert reporter.transfer_bar is reporter.reconstruction_bar

    def test_a_xet_progress_update_with_transfer_bytes_reports_and_does_not_raise(self):
        from types import SimpleNamespace

        from huggingface_hub.utils._xet_progress_reporting import (
            XetDownloadProgressReporter,
        )
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        reporter = XetDownloadProgressReporter(
            reconstruction_desc="model.gguf", total=4 * MB, log_level=logging.INFO,
            name="huggingface_hub.xet_get", tqdm_class=cls)
        report = SimpleNamespace(
            total_bytes=4 * MB, total_transfer_bytes=4 * MB,
            total_bytes_completed=2 * MB, total_bytes_completion_rate=1.0 * MB,
            total_transfer_bytes_completed=1 * MB,
            total_transfer_bytes_completion_rate=0.5 * MB)
        reporter.update_progress(report, {})
        assert lines and "2 of 4 MB" in lines[-1], lines


    def test_xet_transfer_bytes_report_progress_before_the_file_is_reconstructed(self):
        from types import SimpleNamespace

        from huggingface_hub.utils._xet_progress_reporting import (
            XetDownloadProgressReporter,
        )
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        reporter = XetDownloadProgressReporter(
            reconstruction_desc="model.gguf", total=4 * MB, log_level=logging.INFO,
            name="huggingface_hub.xet_get", tqdm_class=cls)
        report = SimpleNamespace(
            total_bytes=4 * MB, total_transfer_bytes=4 * MB,
            total_bytes_completed=0, total_bytes_completion_rate=0.0,
            total_transfer_bytes_completed=1 * MB,
            total_transfer_bytes_completion_rate=0.5 * MB)
        reporter.update_progress(report, {})
        assert lines == ["Downloading m: 1 of 4 MB (25%)..."], lines
        later = SimpleNamespace(**{**vars(report), "total_transfer_bytes_completed": 3 * MB})
        reporter.update_progress(later, {})
        assert lines[-1] == "Downloading m: 3 of 4 MB (75%)...", lines

    def test_http_chunks_counted_by_both_methods_are_not_doubled(self):
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        bar = cls(total=4 * MB, desc="f")
        bar.update(MB)
        bar.update_transfer(MB)
        bar.close()
        assert lines and all("2 of 4 MB" not in line for line in lines), lines
        assert lines[-1] == "Downloading m: 1 of 4 MB (25%)..."

    def test_a_resumed_download_never_reports_negative_progress(self):
        lines = []
        cls = embedder._download_progress_class("m", lines.append, every=0.0)
        bar = cls(total=4 * MB, initial=MB, desc="f")
        bar.update(-MB)
        bar.update_transfer(-MB)
        bar.close()
        assert lines and all("Downloading m: 0 of 4 MB" in line for line in lines), lines


class TestGetEmbedderForwardsProgress:
    def test_a_first_use_download_reports_to_the_caller(self, monkeypatch):
        monkeypatch.setattr(embedder, "_EMBEDDER", None)
        monkeypatch.setattr(embedder, "_TRIED_DOWNLOAD", False)
        monkeypatch.setattr(embedder, "_LOAD_FAILED_SPEC", None)
        set_config(monkeypatch, lambda: {"embedding_model": "bge-small-en-v1.5",
                                     "net_mode": "allow"})

        def _resolve(*, allow_download=None, on_progress=None, spec=None):
            if allow_download is False:
                return None
            on_progress("Downloading the embedding model bge: 1 of 24 MB (4%)...")
            return None

        monkeypatch.setattr(embedder, "resolve_embedding_model_path", _resolve)
        messages = []
        assert embedder.get_embedder(on_progress=messages.append) is None
        assert any("1 of 24 MB" in m for m in messages), messages
