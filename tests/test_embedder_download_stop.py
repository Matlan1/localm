# SPDX-License-Identifier: AGPL-3.0-or-later
"""The download of a search model gives its figures, can be stopped, and goes on from where it
was: over a real HTTP transfer from a server of the test."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localm.cancellation import Cancelled
from localm.inference import embedder

BODY = bytes(range(256)) * 400
PIECE = 20_000


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A folder for the model and the byte ranges the server was asked for."""
    asked = []

    class Hub(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:].split("-")[0])
            asked.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{len(BODY) - 1}/{len(BODY)}")
            self.end_headers()
            try:
                self.wfile.write(BODY[start:])
            except OSError:
                self.close_connection = True

        def log_message(self, *_a):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/model.gguf"

    def download(_repo, filename, *, local_dir, tqdm_class, **_kw):
        from pathlib import Path

        import huggingface_hub.file_download as fd
        folder = Path(local_dir) / ".cache" / "huggingface" / "download"
        out = Path(local_dir) / filename
        fd._download_to_tmp_and_move(
            incomplete_path=folder / "model.etag.incomplete", destination_path=out, url_to_download=url, headers={},
            expected_size=len(BODY), filename=filename, force_download=True, etag="etag", xet_file_data=None,
            tqdm_class=tqdm_class)
        return str(out)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr("huggingface_hub.constants.DOWNLOAD_CHUNK_SIZE", PIECE)
    monkeypatch.setattr("localm.netpolicy.download_refusal", lambda _url: None)
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "allow")
    monkeypatch.setattr(embedder, "_embeddings_dir", lambda: tmp_path)
    monkeypatch.setattr(embedder, "KNOWN_EMBEDDING_MODELS", {"m": ("org/repo", "model.gguf")})
    monkeypatch.setattr(embedder, "_EMBEDDING_PINS", {("org/repo", "model.gguf"): ("a" * 40, hashlib.sha256(BODY).hexdigest())})
    real = embedder._download_progress_class
    monkeypatch.setattr(embedder, "_download_progress_class",
                        lambda label, on_progress, on_bytes=None: real(label, on_progress, 0.0, on_bytes))
    yield tmp_path, asked
    server.shutdown()
    server.server_close()


def _load(on_bytes=None, on_progress=None):
    return embedder.resolve_embedding_model_path(allow_download=True, spec="m", on_bytes=on_bytes, on_progress=on_progress)


@pytest.mark.parametrize("by", ["on_bytes", "on_progress"])
def test_a_stopped_download_goes_on_where_it_was(hub, by):
    folder, asked = hub
    calls = []

    def stop(*_a):
        calls.append(1)
        if len(calls) == 6:
            raise Cancelled("stopped")
    with pytest.raises(Cancelled):
        _load(**{by: stop})
    left = embedder.partial_download_bytes("m")
    assert 0 < left < len(BODY) and not (folder / "model.gguf").exists()
    figures = []
    assert _load(on_bytes=lambda done, total: figures.append((done, total))) == str(folder / "model.gguf")
    assert asked == [0, left]
    assert figures[0][0] > left and figures[-1] == (len(BODY), len(BODY))
    assert (folder / "model.gguf").read_bytes() == BODY
    assert not embedder._scratch_folder(folder / "model.gguf").exists() and embedder.partial_download_bytes("m") == 0


def test_another_error_in_a_report_does_not_end_the_download(hub):
    def broken(*_a):
        raise ValueError("no")
    assert _load(on_bytes=broken, on_progress=broken) is not None


def test_the_second_of_two_downloads_finds_the_file(hub):
    _folder, asked = hub
    dest = hub[0] / "model.gguf"
    pin = embedder._EMBEDDING_PINS[("org/repo", "model.gguf")]
    extra = {"tqdm_class": embedder._download_progress_class("m", lambda _t: None)}
    for _ in range(2):
        assert embedder._download_pinned("m", "org/repo", "model.gguf", dest, pin, extra) == str(dest)
    assert asked == [0]


def test_a_download_that_waits_for_another_one_can_be_stopped(hub):
    seen = []

    def stop(done, total):
        seen.append((done, total))
        raise Cancelled("stopped")
    with embedder._PINNED_DOWNLOAD_LOCK, pytest.raises(Cancelled):
        _load(on_bytes=stop)
    assert seen == [(0, 0)] and hub[1] == []
    assert _load() is not None


def test_an_installed_file_that_cannot_be_read_is_fetched_again(hub, monkeypatch):
    folder, asked = hub
    dest = folder / "model.gguf"
    dest.write_bytes(b"old")
    real = embedder.file_sha256

    def unreadable(path):
        if path == dest and path.read_bytes() == b"old":
            raise PermissionError("no")
        return real(path)
    monkeypatch.setattr(embedder, "file_sha256", unreadable)
    assert embedder._download_known("m", "org/repo", "model.gguf", dest, True) == str(dest)
    assert asked == [0] and dest.read_bytes() == BODY


def test_a_file_that_another_program_finished_meanwhile_is_taken(hub, monkeypatch):
    dest = hub[0] / "model.gguf"

    tries = []

    def held(_src, _dst):
        tries.append(1)
        if len(tries) == 3:
            dest.write_bytes(BODY)
        raise PermissionError("in use")
    monkeypatch.setattr("os.replace", held)
    extra = {"tqdm_class": embedder._download_progress_class("m", lambda _t: None)}
    pin = embedder._EMBEDDING_PINS[("org/repo", "model.gguf")]
    assert embedder._download_pinned("m", "org/repo", "model.gguf", dest, pin, extra) == str(dest)


def test_a_cancelled_job_ends_its_download_and_shows_its_figures(hub):
    from localm.jobmanager import Job, JobCancelled
    from localm.plugins.builtin.rag.plug import _download_reports
    job = Job(id="j", kind="embedding-model-download", argv=[])
    reports = _download_reports(job)
    seen = []

    def figures(done, total):
        reports["on_bytes"](done, total)
        seen.append(done)
        if len(seen) == 3:
            job.cancel_event.set()
    with pytest.raises(JobCancelled):
        _load(on_bytes=figures, on_progress=reports["on_progress"])
    shown = [e for e in job._history if e.get("type") == "progress"]
    assert [e["done"] for e in shown] == seen and shown[0]["total"] == len(BODY) and shown[0]["unit"] == "bytes"
