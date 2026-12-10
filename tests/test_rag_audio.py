# SPDX-License-Identifier: AGPL-3.0-or-later
"""An audio file is indexed by its transcript: through the given transcriber,
skipped with its own reason without one or with no speech, and transcribed
through this server's own transcription route from a Knowledge job."""

import os
import types

import pytest

from localm.rag import extract


@pytest.fixture(autouse=True)
def _whole_audio_files(monkeypatch):
    from localm.rag import audio_split
    monkeypatch.setattr(audio_split, "can_split", lambda: False)


def _audio(n=512):
    return os.urandom(n)


class TestExtract:
    def test_audio_without_a_transcriber_is_skipped_as_audio(self):
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(_audio(), "memo.opus")
        assert exc.value.reason == extract.AUDIO_NO_TRANSCRIBER_REASON

    @pytest.mark.parametrize("name", sorted(f"memo{s}" for s in extract.AUDIO_SUFFIXES))
    def test_audio_is_indexed_by_its_transcript(self, name):
        heard = []

        def transcribe(data, filename):
            heard.append((len(data), filename))
            return "the gearbox needs new bearings"

        text = extract.extract_bytes(_audio(), name, transcribe_audio_fn=transcribe)
        assert text == "the gearbox needs new bearings"
        assert heard == [(512, name)]

    def test_a_transcript_with_no_words_is_skipped_as_no_speech(self):
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(_audio(), "memo.wav", transcribe_audio_fn=lambda d, f: "  ")
        assert exc.value.reason == extract.AUDIO_NO_SPEECH_REASON

    def test_a_failed_transcription_is_a_failure_not_a_skip(self):
        def broken(data, filename):
            raise RuntimeError("the decoder crashed")

        with pytest.raises(extract.ExtractError) as exc:
            extract.extract_bytes(_audio(), "memo.mp3", transcribe_audio_fn=broken)
        assert not isinstance(exc.value, extract.NoTextToIndex)
        assert "the decoder crashed" in str(exc.value)

    def test_a_transcriber_may_skip_the_file_itself(self):
        def none_installed(data, filename):
            raise extract.NoTextToIndex("no speech model", extract.AUDIO_NO_SPEECH_MODEL_REASON)

        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(_audio(), "memo.flac", transcribe_audio_fn=none_installed)
        assert exc.value.reason == extract.AUDIO_NO_SPEECH_MODEL_REASON

    def test_audio_over_the_limit_is_not_read(self, tmp_path, monkeypatch):
        big = tmp_path / "talk.mp3"
        with open(big, "wb") as f:
            f.truncate(extract.MAX_TRANSCRIBE_BYTES + 1)
        monkeypatch.setattr(type(big), "read_bytes",
                            lambda self: pytest.fail("an oversized audio file was read"))
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_text(big, transcribe_audio_fn=lambda d, f: "words")
        assert exc.value.reason == extract.AUDIO_TOO_LARGE_REASON

    def test_audio_bytes_over_the_limit_are_not_sent(self):
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(b"\0" * (extract.MAX_TRANSCRIBE_BYTES + 1), "talk.mp3",
                                  transcribe_audio_fn=lambda d, f: pytest.fail("sent"))
        assert exc.value.reason == extract.AUDIO_TOO_LARGE_REASON

    def test_the_limit_is_the_transcription_routes_own(self):
        from localm.plugins.builtin.voice import transcriptions
        assert extract.MAX_TRANSCRIBE_BYTES == transcriptions.MAX_AUDIO_BYTES

    def test_video_is_still_not_indexed(self):
        assert ".mp4" in extract.UNINDEXABLE_SUFFIXES
        assert not extract.AUDIO_SUFFIXES & extract.UNINDEXABLE_SUFFIXES


def test_a_folder_add_indexes_audio_by_its_transcript(tmp_path):
    from localm.rag.store import Collection
    d = tmp_path / "docs"
    d.mkdir()
    (d / "memo.opus").write_bytes(_audio())
    (d / "silence.wav").write_bytes(_audio())
    words = {"memo.opus": "turbine gearbox bearings", "silence.wav": ""}
    coll = Collection("kb", base=tmp_path / "rag").create()
    res = coll.add_paths([d], transcribe_audio_fn=lambda data, name: words[name])
    assert res["added"] == 1 and res["failed"] == []
    assert [(os.path.basename(f["path"]), f["reason"]) for f in res["not_indexed"]] == [
        ("silence.wav", extract.AUDIO_NO_SPEECH_REASON)]
    hits = coll.query("gearbox bearings", k=1)
    assert hits and "gearbox" in hits[0]["text"]


class _Response:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body or {}
        self.headers = headers or {}
        self.text = str(self._body)

    def json(self):
        return self._body


class TestSelfTranscriber:
    @pytest.fixture
    def sent(self, monkeypatch):
        import localm.selfclient as selfclient
        calls = []
        replies = []

        def self_request(method, path, **kw):
            calls.append((method, path, kw))
            return replies.pop(0)

        monkeypatch.setattr(selfclient, "self_request", self_request)
        monkeypatch.setattr("localm.jsonreply.response_json", lambda r: r.json())
        return types.SimpleNamespace(calls=calls, replies=replies)

    def test_the_audio_goes_to_the_transcription_route_sparing_models_in_use(self, sent):
        from localm.plugins.builtin.rag import plug as ragplug
        sent.replies.append(_Response(200, {"text": "hello there"}))
        transcribe = ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")
        assert transcribe(b"abc", "sub/memo.opus") == "hello there"
        method, path, kw = sent.calls[0]
        assert (method, path) == ("POST", "/audio/transcriptions")
        assert kw["files"] == {"file": ("memo.opus", b"abc")}
        assert kw["data"] == {"response_format": "json", "spare_models_in_use": "true"}
        assert kw["base_url"] == "http://127.0.0.1:9/v1"

    def test_no_speech_model_on_the_server_skips_the_file(self, sent):
        from localm.plugins.builtin.rag import plug as ragplug
        sent.replies.append(_Response(501, {"detail": "faster-whisper is not installed"}))
        transcribe = ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")
        with pytest.raises(extract.NoTextToIndex) as exc:
            transcribe(b"abc", "memo.opus")
        assert exc.value.reason == extract.AUDIO_NO_SPEECH_MODEL_REASON
        assert "faster-whisper is not installed" in str(exc.value)

    def test_any_other_error_is_raised_with_the_servers_message(self, sent):
        from localm.plugins.builtin.rag import plug as ragplug
        sent.replies.append(_Response(400, {"detail": "The audio could not be decoded"}))
        transcribe = ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")
        with pytest.raises(RuntimeError, match="could not be decoded"):
            transcribe(b"abc", "memo.opus")

    @pytest.mark.parametrize("parsed", [RecursionError("nested"), ["not", "an", "object"]],
                             ids=["deeply-nested", "not-an-object"])
    def test_an_error_body_that_is_not_a_json_object_is_raised_as_its_text(self, sent, parsed):
        from localm.plugins.builtin.rag import plug as ragplug

        class _Odd(_Response):
            def json(self):
                if isinstance(parsed, BaseException):
                    raise parsed
                return parsed

        reply = _Odd(500)
        reply.text = "gateway exploded"
        sent.replies.append(reply)
        transcribe = ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")
        with pytest.raises(RuntimeError) as exc:
            transcribe(b"abc", "memo.opus")
        assert type(exc.value) is RuntimeError
        assert "gateway exploded" in str(exc.value)

    def test_it_waits_while_a_model_is_in_use_and_says_so(self, sent, monkeypatch):
        from localm.plugins.builtin.rag import plug as ragplug
        monkeypatch.setattr(ragplug, "_wait_retry_after",
                            lambda r, on_wait: on_wait("") if on_wait else None)
        busy = _Response(503, {"detail": "in use"},
                         {"X-Localm-Model-In-Use": "chat-model", "Retry-After": "1"})
        sent.replies.extend([busy, busy, _Response(200, {"text": "hello"})])
        lines = []
        transcribe = ragplug._transcriber_reporting(
            ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1"), lines.append)
        assert transcribe(b"abc", "memo.opus") == "hello"
        assert len(sent.calls) == 3
        assert [ln for ln in lines if ln] == [
            "waiting: transcribing audio loads an audio model, which unloads chat-model; "
            "it is in use, so audio is transcribed once it is idle",
            "chat-model is idle; transcribing audio goes on",
        ]

    def test_a_job_without_a_known_self_url_gets_no_transcriber(self):
        from localm.plugins.builtin.rag import plug as ragplug
        assert ragplug._transcriber_reporting(None, print) is None


def test_models_in_use_unloaded_by_measures_with_routing(monkeypatch):
    import localm.inference.http_server as hs
    from localm.inference import capability_routing as cr
    monkeypatch.setattr(hs, "_engines", {"chat-model": types.SimpleNamespace(
        active_requests=1, loaded=True, unloading=False)})
    monkeypatch.setattr(hs, "routing_fit_assessor", lambda peers=(): (
        lambda names: {n: cr.Fit(cr.FIT_GPU, evicts_user=("chat-model",)) for n in names}))
    assert hs.models_in_use_unloaded_by("asr-model") == ["chat-model"]
    monkeypatch.setattr(hs, "routing_fit_assessor", lambda peers=(): (
        lambda names: {n: cr.Fit(cr.FIT_GPU) for n in names}))
    assert hs.models_in_use_unloaded_by("asr-model") == []


def test_the_knowledge_picker_offers_every_file_kind_a_folder_add_reads():
    import re
    from pathlib import Path
    js = (Path(__file__).resolve().parent.parent / "localm" / "plugins" / "gui" / "static"
          / "pages" / "knowledge.js").read_text(encoding="utf-8")
    listed = re.search(r"const RAG_EXTS = \[(.*?)\];", js, re.S)
    assert listed, "RAG_EXTS not found in knowledge.js"
    offered = set(re.findall(r'"(\.[a-z0-9]+)"', listed.group(1)))
    assert offered == extract.EXTRACTABLE_SUFFIXES | extract.AUDIO_SUFFIXES
