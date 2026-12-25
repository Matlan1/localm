# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a Hugging Face download shows a person: localm's own lines.

The Hub server's ``X-HF-Warning`` header is logged by huggingface_hub itself
(``_warn_on_warning_headers``); these tests feed that real function a response
carrying the header and read what its logger hands to a handler. The progress
bars are checked by drawing them into a buffer.
"""

from __future__ import annotations

import io
import logging

import httpx2
import pytest
from huggingface_hub.utils import _http
from huggingface_hub.utils.tqdm import tqdm as hf_tqdm

from localm import hf_output

_UNAUTH = ("You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN "
           "to enable higher rate limits and faster downloads.")


@pytest.fixture
def hub_log(monkeypatch):
    """The messages huggingface_hub's HTTP logger emits, with no filter of
    localm's on it at the start and the server warnings not yet seen."""
    log = logging.getLogger(hf_output.HUB_HTTP_LOGGER)
    monkeypatch.setattr(log, "filters", [])
    monkeypatch.setattr(_http, "_WARNED_TOPICS", set())
    seen: list[str] = []

    class Grab(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Grab()
    log.addHandler(handler)
    yield seen
    log.removeHandler(handler)


def _server_says(*warnings: str) -> None:
    response = httpx2.Response(200, headers=[("X-HF-Warning", w) for w in warnings])
    _http._warn_on_warning_headers(response)


def test_without_localm_the_raw_server_warning_is_printed(hub_log):
    _server_says(f"auth; {_UNAUTH}")
    assert hub_log == [_UNAUTH]


def test_the_token_warning_becomes_localms_own_line(hub_log):
    hf_output.use_localm_hub_notices()
    _server_says(f"auth; {_UNAUTH}")
    assert hub_log == [hf_output.TOKEN_NOTE]
    assert "localm config hf_token" in hf_output.TOKEN_NOTE
    assert "Settings > Model > Hugging Face API token." in hf_output.TOKEN_NOTE


@pytest.mark.parametrize("warning", [
    "The repo is busy, try later.",
    "Your HF_TOKEN is about to expire; create a new one.",
])
def test_another_server_warning_is_kept_and_named(hub_log, warning):
    hf_output.use_localm_hub_notices()
    _server_says(f"other; {warning}")
    assert hub_log == [f"Hugging Face: {warning}"]


def test_the_filter_is_installed_once(hub_log):
    for _ in range(3):
        hf_output.use_localm_hub_notices()
    log = logging.getLogger(hf_output.HUB_HTTP_LOGGER)
    assert sum(isinstance(f, hf_output._HubNoticeFilter) for f in log.filters) == 1
    _server_says(f"auth; {_UNAUTH}")
    assert hub_log == [hf_output.TOKEN_NOTE]


def test_other_records_of_the_logger_pass_unchanged(hub_log):
    hf_output.use_localm_hub_notices()
    logging.getLogger(hf_output.HUB_HTTP_LOGGER).warning("retrying %s", "x")
    assert hub_log == ["retrying x"]


def test_asking_for_the_token_installs_localms_wording(hub_log, monkeypatch):
    from localm import model_source_credentials as creds
    monkeypatch.setattr(creds, "get_credential", lambda key: None)
    assert creds.get_hf_token() is None
    _server_says(f"auth; {_UNAUTH}")
    assert hub_log == [hf_output.TOKEN_NOTE]


def _draws(cls) -> str:
    buf = io.StringIO()
    bar = cls(total=100, unit="B", desc="Downloading bytes", disable=False, file=buf,
              mininterval=0)
    bar.update(50)
    bar.close()
    return buf.getvalue()


def test_the_speech_model_download_draws_no_library_bar(monkeypatch, tmp_path):
    from localm import voice
    seen = {}

    def fake_snapshot(repo, **kw):
        seen.update(kw)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr("localm.netpolicy.download_refusal", lambda url: None)
    monkeypatch.setattr(voice, "stt_cache_dir", lambda: tmp_path / "stt")
    monkeypatch.setattr(voice, "stt_model_cached", lambda: (False, "base"))
    voice.prefetch_stt_model(allow_download=True)
    assert _draws(hf_tqdm), "control: the library's bar draws"
    assert _draws(seen["tqdm_class"]) == ""


def test_installing_voice_from_the_cli_shows_localms_progress_line(monkeypatch):
    from localm.model_manager import pull
    from localm.model_manager._transfer import MeterBar
    from localm.plugins.builtin.voice import plug
    seen = {}
    runs = []

    def fake_prefetch(allow_download=None, name=None, tqdm_class=None):
        seen.update(name=name, tqdm_class=tqdm_class)
        return True, ""

    real = pull._snapshot_progress

    def spy(measure, total, label=""):
        runs.append(label)
        return real(measure, total, label=label)

    monkeypatch.setattr("localm.voice.prefetch_stt_model", fake_prefetch)
    monkeypatch.setattr(pull, "_snapshot_progress", spy)
    assert plug._prefetch_with_progress("small") == (True, "")
    assert seen == {"name": "small", "tqdm_class": MeterBar}
    assert runs == ["Whisper small"]


def test_an_embedding_download_without_a_listener_draws_no_library_bar(monkeypatch, tmp_path):
    from localm.inference import embedder
    seen = {}

    def fake_download(repo, filename, **kw):
        seen.update(kw)
        out = tmp_path / filename
        out.write_bytes(b"x")
        return str(out)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("localm.netpolicy.download_refusal", lambda url: None)
    monkeypatch.setattr("localm.netpolicy.automatic_download_allowed", lambda: True)
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda: "allow")
    monkeypatch.setattr(embedder, "_EMBEDDING_PINS", {})
    embedder._download_known("nomic", "o/r", "e.gguf", tmp_path / "e.gguf", True)
    assert _draws(seen["tqdm_class"]) == ""
