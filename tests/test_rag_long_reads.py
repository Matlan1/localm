# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reads that take a model a long time: audio is transcribed in pieces and never
read whole, a scanned PDF reports each page and stops between pages on cancel,
model reads happen before the collection is locked, a description the model's
output limit cut short is continued or recorded as cut short, and an audio
outcome that depends only on the file is not read again while it is unchanged."""

import contextlib
import io
import os
import struct
import types
import wave
from pathlib import Path

import pytest

from localm.jobmanager import JobCancelled
from localm.rag import audio_split, extract, store
from localm.rag._store import indexing
from localm.rag.store import Collection


@pytest.fixture
def whole_files(monkeypatch):
    monkeypatch.setattr(audio_split, "can_split", lambda: False)


def _coll(tmp_path, name="kb"):
    return Collection(name, base=tmp_path / "rag").create()


def _docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir(exist_ok=True)
    return d


# ---- B1: audio is never read whole -------------------------------------------

def test_a_big_audio_file_is_transcribed_in_pieces_without_being_read_whole(
        tmp_path, monkeypatch):
    d = _docs(tmp_path)
    big = d / "lecture.flac"
    with open(big, "wb") as f:
        f.truncate(extract.MAX_TRANSCRIBE_BYTES * 3)
    real_read_bytes = Path.read_bytes

    def read_bytes(self):
        if Path(self).name == "lecture.flac":
            pytest.fail("the audio file was read whole")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    import builtins

    def bounded_open(path, mode="r", *a, **k):
        fh = builtins.open(path, mode, *a, **k)
        if Path(path).name == "lecture.flac":
            real_read = fh.read

            def read(n=-1):
                if n is None or n < 0 or n > 4 << 20:
                    pytest.fail(f"the audio file was read {n} bytes at once")
                return real_read(n)
            fh.read = read
        return fh

    monkeypatch.setattr(indexing, "open", bounded_open, raising=False)

    def pieces(source, seconds=audio_split.PIECE_SECONDS):
        assert isinstance(source, Path)
        with bounded_open(source, "rb") as fh:
            for n in range(3):
                block = fh.read(1 << 20)
                yield block, float(n * seconds), 3.0 * seconds

    monkeypatch.setattr(audio_split, "can_split", lambda: True)
    monkeypatch.setattr(audio_split, "decoder_error", lambda: None)
    monkeypatch.setattr(audio_split, "wav_pieces", pieces)
    heard, lines = [], []

    def transcribe(data, name):
        heard.append((len(data), name))
        return f"part {len(heard)} about turbines"

    res = _coll(tmp_path).add_paths([d], transcribe_audio_fn=transcribe,
                                    on_progress=lambda t, **_: lines.append(t))
    assert res["added"] == 1, res
    assert heard == [(1 << 20, "lecture.wav")] * 3
    assert sum("lecture.flac: transcribing from" in ln for ln in lines) == 3


def test_audio_over_the_limit_without_a_decoder_is_skipped_unread(
        tmp_path, monkeypatch, whole_files):
    d = _docs(tmp_path)
    big = d / "talk.mp3"
    with open(big, "wb") as f:
        f.truncate(extract.MAX_TRANSCRIBE_BYTES + 1)
    opened = []
    real_hash = indexing._sha256_file
    monkeypatch.setattr(indexing, "_sha256_file",
                        lambda p: opened.append(p.name) or real_hash(p))
    real_read_bytes = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: pytest.fail(f"{self} was read")
                        if Path(self).name == "talk.mp3" else real_read_bytes(self))
    res = _coll(tmp_path).add_paths(
        [d], transcribe_audio_fn=lambda data, name: pytest.fail("transcribed"))
    assert opened == []
    assert [(Path(f["path"]).name, f["reason"]) for f in res["not_indexed"]] == [
        ("talk.mp3", extract.AUDIO_TOO_LARGE_REASON)]


def test_audio_with_no_transcriber_is_skipped_unread(tmp_path, monkeypatch):
    d = _docs(tmp_path)
    (d / "memo.opus").write_bytes(os.urandom(4096))
    opened = []
    real_hash = indexing._sha256_file
    monkeypatch.setattr(indexing, "_sha256_file",
                        lambda p: opened.append(p.name) or real_hash(p))
    res = _coll(tmp_path).add_paths([d])
    assert opened == []
    assert [f["reason"] for f in res["not_indexed"]] == [extract.AUDIO_NO_TRANSCRIBER_REASON]


def test_a_file_is_hashed_in_blocks(tmp_path, monkeypatch):
    import builtins
    import hashlib
    f = tmp_path / "notes.txt"
    f.write_bytes(os.urandom(3 * 1024 + 5))
    monkeypatch.setattr(indexing, "_HASH_BLOCK", 1024)
    reads = []

    def spy_open(path, mode="r", *a, **k):
        fh = builtins.open(path, mode, *a, **k)
        real_read = fh.read

        def read(n=-1):
            reads.append(n)
            return real_read(n)

        fh.read = read
        return fh

    monkeypatch.setattr(indexing, "open", spy_open, raising=False)
    assert indexing._sha256_file(f) == hashlib.sha256(f.read_bytes()).hexdigest()
    assert reads and all(0 < n <= 1024 for n in reads)


def _tone_wav(path: Path, seconds: float, rate: int = 8000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(b"".join(struct.pack("<hh", (i * 37) % 2000, -(i * 37) % 2000)
                               for i in range(frames)))


def test_wav_pieces_decodes_a_recording_into_bounded_wav_pieces(tmp_path):
    pytest.importorskip("av")
    src = tmp_path / "memo.wav"
    _tone_wav(src, 12.0)
    pieces = list(audio_split.wav_pieces(src, seconds=5))
    assert [start for _, start, _ in pieces] == [0.0, 5.0, 10.0]
    assert all(total == pytest.approx(12.0, abs=0.1) for _, _, total in pieces)
    lengths = []
    for data, _, _ in pieces:
        with wave.open(io.BytesIO(data)) as w:
            assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (
                1, 2, audio_split.SAMPLE_RATE)
            lengths.append(w.getnframes() / w.getframerate())
    assert lengths[:2] == [5.0, 5.0]
    assert lengths[2] == pytest.approx(2.0, abs=0.05)


def test_undecodable_audio_is_a_remembered_failure(tmp_path):
    pytest.importorskip("av")
    with pytest.raises(extract.ExtractError) as exc:
        extract.extract_bytes(b"this is not audio at all" * 40, "memo.mp3",
                              transcribe_audio_fn=lambda d, n: pytest.fail("sent"))
    assert not isinstance(exc.value, extract.NoTextToIndex)
    assert exc.value.remember
    assert "could not be decoded" in str(exc.value)


# ---- M3: an audio outcome is remembered while the file is unchanged -----------

def test_audio_with_no_speech_is_not_transcribed_again_until_it_changes(
        tmp_path, whole_files):
    d = _docs(tmp_path)
    memo = d / "hum.wav"
    memo.write_bytes(os.urandom(2048))
    calls = []

    def transcribe(data, name):
        calls.append(name)
        return ""

    coll = _coll(tmp_path)
    first = coll.add_paths([d], transcribe_audio_fn=transcribe)
    again = _coll(tmp_path).add_paths([d], transcribe_audio_fn=transcribe)
    assert len(calls) == 1
    for res in (first, again):
        assert [f["reason"] for f in res["not_indexed"]] == [extract.AUDIO_NO_SPEECH_REASON]
    memo.write_bytes(os.urandom(2048))
    _coll(tmp_path).add_paths([d], transcribe_audio_fn=transcribe)
    assert len(calls) == 2
    _coll(tmp_path).add_paths([d], transcribe_audio_fn=transcribe, force=True)
    assert len(calls) == 3


def test_a_failed_transcription_is_tried_again_on_the_next_add(tmp_path, whole_files):
    d = _docs(tmp_path)
    (d / "memo.mp3").write_bytes(os.urandom(2048))
    calls = []

    def broken(data, name):
        calls.append(name)
        raise TimeoutError("the speech worker timed out")

    first = _coll(tmp_path).add_paths([d], transcribe_audio_fn=broken)
    again = _coll(tmp_path).add_paths([d], transcribe_audio_fn=broken)
    assert len(calls) == 2
    for res in (first, again):
        assert "the speech worker timed out" in res["failed"][0]["error"]
        assert "a repair reads it again" not in res["failed"][0]["error"]
    res = _coll(tmp_path).add_paths([d], transcribe_audio_fn=lambda data, name: "turbine notes")
    assert res["added"] == 1 and res["failed"] == []


def test_a_file_indexed_after_a_remembered_outcome_forgets_it(tmp_path, whole_files):
    d = _docs(tmp_path)
    (d / "memo.mp3").write_bytes(os.urandom(2048))
    _coll(tmp_path).add_paths([d], transcribe_audio_fn=lambda data, name: "")
    before = _coll(tmp_path)
    before._load()
    assert before._meta.get("tried")
    res = _coll(tmp_path).add_paths([d], force=True,
                                    transcribe_audio_fn=lambda data, name: "turbine notes")
    assert res["added"] + res["updated"] == 1
    coll = _coll(tmp_path)
    coll._load()
    assert not coll._meta.get("tried")


def test_a_speech_model_that_cannot_be_downloaded_is_not_remembered(
        tmp_path, whole_files):
    d = _docs(tmp_path)
    (d / "memo.mp3").write_bytes(os.urandom(2048))
    calls = []

    def blocked(data, name):
        calls.append(name)
        raise extract.NoTextToIndex("not downloaded",
                                    extract.AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON)

    for _ in range(2):
        res = _coll(tmp_path).add_paths([d], transcribe_audio_fn=blocked)
        assert [f["reason"] for f in res["not_indexed"]] == [
            extract.AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON]
        assert res["failed"] == []
    assert len(calls) == 2


# ---- M5: a speech model the network mode keeps from downloading ---------------

def test_the_cli_skips_audio_whose_whisper_model_cannot_download(monkeypatch):
    from localm import voice
    from localm.cli import rag as cli_rag

    def blocked(data, *a, **k):
        raise voice.VoiceError("net_mode=ask does not download", code="download-blocked")

    monkeypatch.setattr(voice, "transcribe_detailed", blocked)
    with pytest.raises(extract.NoTextToIndex) as exc:
        cli_rag._transcribe_audio(b"abc", "memo.mp3")
    assert exc.value.reason == extract.AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON
    assert "net_mode=ask" in str(exc.value)


def test_the_gui_transcriber_skips_audio_on_a_blocked_download(monkeypatch):
    import localm.selfclient as selfclient
    from localm.plugins.builtin.rag import plug as ragplug

    class _R:
        status_code, ok, headers, text = 409, False, {}, ""

        def json(self):
            return {"detail": "The Whisper 'base' speech model is not downloaded yet"}

    monkeypatch.setattr(selfclient, "self_request", lambda *a, **k: _R())
    with pytest.raises(extract.NoTextToIndex) as exc:
        ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")(b"abc", "memo.mp3")
    assert exc.value.reason == extract.AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON


# ---- B2: a scanned PDF reports each page and stops between pages --------------

def _scanned_pdf(pages: int) -> bytes:
    PIL = pytest.importorskip("PIL.Image")
    pytest.importorskip("pypdf")
    pics = [PIL.new("RGB", (240, 120), (255, 255 - 40 * i, 255)) for i in range(pages)]
    buf = io.BytesIO()
    pics[0].save(buf, "PDF", save_all=True, append_images=pics[1:])
    return buf.getvalue()


def test_a_scanned_pdf_names_each_page_and_a_cancel_stops_between_pages(tmp_path):
    d = _docs(tmp_path)
    (d / "manual.pdf").write_bytes(_scanned_pdf(3))
    described, lines = [], []

    def describe(data, mime):
        described.append(mime)
        return "torque the housing bolts"

    def progress(text, **_):
        lines.append(text)
        if text == "manual.pdf: describing page 2 of 3":
            raise JobCancelled()

    coll = _coll(tmp_path)
    with pytest.raises(JobCancelled):
        coll.add_paths([d], describe_image_fn=describe, on_progress=progress)
    assert len(described) == 1
    assert "manual.pdf: describing page 1 of 3" in lines
    fresh = _coll(tmp_path)
    fresh._load()
    assert fresh._meta["docs"] == {}


@pytest.mark.parametrize("where", ["pdf-page", "image", "zip-member", "audio"])
def test_a_cancel_raised_while_reading_is_not_reported_as_a_failure(where, monkeypatch):
    monkeypatch.setattr(audio_split, "can_split", lambda: False)

    def cancelled(*_a):
        raise JobCancelled()

    if where == "pdf-page":
        with pytest.raises(JobCancelled):
            extract.extract_bytes(_scanned_pdf(1), "scan.pdf", describe_image_fn=cancelled)
    elif where == "image":
        with pytest.raises(JobCancelled):
            extract.extract_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64, "pic.png",
                                  describe_image_fn=cancelled)
    elif where == "zip-member":
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("pic.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        with pytest.raises(JobCancelled):
            extract.extract_bytes(buf.getvalue(), "pics.zip", describe_image_fn=cancelled)
    else:
        with pytest.raises(JobCancelled):
            extract.extract_bytes(b"abc", "memo.mp3", transcribe_audio_fn=cancelled)


# ---- B2: model reads happen before the collection is locked ------------------

@pytest.fixture
def lock_watch(monkeypatch):
    held = types.SimpleNamespace(now=False, during_reads=[])
    real = store._collection_lock

    @contextlib.contextmanager
    def watched(name):
        with real(name):
            held.now = True
            try:
                yield
            finally:
                held.now = False

    monkeypatch.setattr(store, "_collection_lock", watched)
    return held


@pytest.mark.parametrize("entry", ["add", "resync", "upload"])
def test_model_reads_happen_before_the_collection_is_locked(entry, tmp_path, lock_watch,
                                                            whole_files):
    d = _docs(tmp_path)
    (d / "notes.md").write_text("plain text read under the lock")
    (d / "scan.pdf").write_bytes(_scanned_pdf(2))
    (d / "memo.mp3").write_bytes(os.urandom(2048))

    def describe(data, mime):
        lock_watch.during_reads.append(lock_watch.now)
        return "a described page"

    def transcribe(data, name):
        lock_watch.during_reads.append(lock_watch.now)
        return "a spoken memo"

    coll = _coll(tmp_path)
    if entry == "add":
        res = coll.add_paths([d], describe_image_fn=describe, transcribe_audio_fn=transcribe)
    elif entry == "resync":
        coll.add_paths([d / "notes.md"])
        coll.add_paths([d])
        lock_watch.during_reads.clear()
        (d / "scan.pdf").write_bytes(_scanned_pdf(3))
        (d / "memo.mp3").write_bytes(os.urandom(2048))
        res = coll.resync(describe_image_fn=describe, transcribe_audio_fn=transcribe)
    else:
        res = coll.add_uploads(
            [{"filename": n, "data": (d / n).read_bytes()}
             for n in ("notes.md", "scan.pdf", "memo.mp3")],
            describe_image_fn=describe, transcribe_audio_fn=transcribe)
    assert res["failed"] == [], res
    assert lock_watch.during_reads and not any(lock_watch.during_reads)
    assert res["added"] + res["updated"] >= 2


def test_a_file_changed_after_it_was_read_is_read_again_under_the_lock(
        tmp_path, monkeypatch, whole_files):
    d = _docs(tmp_path)
    memo = d / "memo.mp3"
    memo.write_bytes(os.urandom(2048))
    heard = []
    real_prepare = Collection._prepare_model_reads

    def prepare(self, *a, **k):
        out = real_prepare(self, *a, **k)
        memo.write_bytes(os.urandom(4096))
        return out

    monkeypatch.setattr(Collection, "_prepare_model_reads", prepare)
    res = _coll(tmp_path).add_paths(
        [d], transcribe_audio_fn=lambda data, name: heard.append(len(data)) or "words")
    assert heard == [2048, 4096]
    assert res["added"] == 1


# ---- M1: a description cut short by the output limit -------------------------

class _Reply:
    def __init__(self, content, finish="stop", status=200):
        self.status_code = status
        self.ok = status == 200
        self.headers = {}
        self.text = ""
        self._body = {"choices": [{"message": {"content": content},
                                   "finish_reason": finish}]}

    def json(self):
        return self._body


@pytest.fixture
def chat(monkeypatch):
    import localm.selfclient as selfclient
    sent, replies = [], []

    def self_request(method, path, **kw):
        sent.append(kw["json"])
        return replies.pop(0)

    monkeypatch.setattr(selfclient, "self_request", self_request)
    monkeypatch.setattr("localm.jsonreply.response_json", lambda r: r.json())
    return types.SimpleNamespace(sent=sent, replies=replies)


def _describer():
    from localm.plugins.builtin.rag import plug as ragplug
    return ragplug._make_self_describe_image("http://127.0.0.1:9/v1", lambda: "vl")


def test_a_description_cut_short_is_continued(chat):
    chat.replies.extend([_Reply("Step 1: drain the oil", "length"),
                         _Reply("every 500 hours. Step 2: replace BX-42.")])
    text = _describer()(b"img", "image/png")
    assert text == "Step 1: drain the oil every 500 hours. Step 2: replace BX-42."
    assert not isinstance(text, extract.PartialDescription)
    follow = chat.sent[1]["messages"]
    assert follow[0] == chat.sent[0]["messages"][0]
    assert follow[1] == {"role": "assistant", "content": "Step 1: drain the oil"}
    assert follow[2]["role"] == "user" and "Continue" in follow[2]["content"]


@pytest.mark.parametrize("first,second,joined", [
    ("drain the o", "oil every 500 hours.", "drain the oil every 500 hours."),
    ("drain the oil", "oil every 500 hours.", "drain the oil every 500 hours."),
    ("drain the oil", "every 500 hours.", "drain the oil every 500 hours."),
    ("drain the oil.", " Then wait.", "drain the oil. Then wait."),
])
def test_a_continuation_is_joined_without_splitting_or_repeating_a_word(first, second, joined):
    from localm.plugins.builtin.rag import plug as ragplug
    assert ragplug._joined([first, second]) == joined


def test_a_description_still_cut_short_is_returned_as_partial(chat):
    from localm.plugins.builtin.rag import plug as ragplug
    chat.replies.extend([_Reply(f"part{i}", "length")
                         for i in range(ragplug._DESCRIBE_CONTINUATIONS + 1)])
    text = _describer()(b"img", "image/png")
    assert isinstance(text, extract.PartialDescription)
    assert text.startswith("part0 part1")
    assert len(chat.sent) == ragplug._DESCRIBE_CONTINUATIONS + 1


def test_a_failed_continuation_keeps_the_part_as_partial(chat):
    chat.replies.extend([_Reply("first half", "length"), _Reply("", status=500)])
    text = _describer()(b"img", "image/png")
    assert isinstance(text, extract.PartialDescription) and text == "first half"


def test_a_page_cut_short_is_marked_and_listed_as_cut_short(tmp_path):
    d = _docs(tmp_path)
    (d / "manual.pdf").write_bytes(_scanned_pdf(2))
    answers = iter([extract.PartialDescription("page one text"), "page two text"])
    res = _coll(tmp_path).add_paths([d], describe_image_fn=lambda b, m: next(answers))
    assert res["added"] == 1
    assert [(Path(t["path"]).name, t["parts"]) for t in res["truncated"]] == [
        ("manual.pdf", ["page 1"])]
    coll = _coll(tmp_path)
    coll._load()
    text = "\n".join(c["text"] for c in coll._chunks)
    assert "page one text\n" + extract.DESCRIPTION_CUT_NOTE in text
    assert "page two text" in text and "\\n" not in text


def test_the_job_summary_lists_documents_cut_short():
    from localm.plugins.builtin.rag import plug as ragplug
    pushed = []
    job = types.SimpleNamespace(push=pushed.append)
    ragplug._push_index_summary(job, {
        "added": 1, "updated": 0, "skipped": 0, "failed": [], "not_indexed": [],
        "chunks": 3, "truncated": [{"path": "manual.pdf", "parts": ["page 1", "page 4"]}]})
    texts = [p["text"] for p in pushed]
    assert any(t.startswith("  cut short (1)") for t in texts)
    assert "    manual.pdf: page 1, page 4" in texts


def test_a_transcript_reply_that_is_not_an_object_is_named_as_such(monkeypatch):
    import localm.selfclient as selfclient
    from localm.plugins.builtin.rag import plug as ragplug

    class _R:
        status_code, ok, headers, text = 200, True, {}, "[]"

        def json(self):
            return ["not", "an", "object"]

    monkeypatch.setattr(selfclient, "self_request", lambda *a, **k: _R())
    monkeypatch.setattr("localm.jsonreply.response_json", lambda r: r.json())
    with pytest.raises(RuntimeError, match="answered with list, not a JSON object"):
        ragplug._make_self_transcribe_audio("http://127.0.0.1:9/v1")(b"abc", "memo.mp3")


# ---- round 2 review: joins, decoder, re-sync ----------------------------------

def _two_pieces(monkeypatch):
    monkeypatch.setattr(audio_split, "can_split", lambda: True)
    monkeypatch.setattr(audio_split, "decoder_error", lambda: None)
    monkeypatch.setattr(audio_split, "wav_pieces",
                        lambda source, seconds=audio_split.PIECE_SECONDS: iter(
                            [(b"one", 0.0, 400.0), (b"two", 300.0, 400.0)]))


def test_a_transcript_of_several_pieces_is_joined_by_lines(monkeypatch):
    _two_pieces(monkeypatch)
    heard = iter(["the gearbox hums", "the bearings are worn"])
    text = extract.extract_bytes(b"audio", "memo.mp3",
                                 transcribe_audio_fn=lambda data, name: next(heard))
    assert text == "the gearbox hums\nthe bearings are worn"


def test_an_image_cut_short_ends_with_the_note_on_its_own_line():
    from tests import media_bytes
    text = extract.extract_bytes(
        media_bytes.png_bytes(), "plan.png",
        describe_image_fn=lambda data, mime: extract.PartialDescription("a floor plan"))
    assert text == "a floor plan\n" + extract.DESCRIPTION_CUT_NOTE
    assert text.cut_short == ("the image",)


def _unloadable_pyav(monkeypatch):
    import sys
    monkeypatch.setattr(audio_split, "can_split", lambda: True)
    monkeypatch.setattr(audio_split, "_load_tried", False)
    monkeypatch.setattr(audio_split, "_load_error", None)
    for name in [m for m in sys.modules if m == "av" or m.startswith("av.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "av", None)


def test_a_pyav_that_cannot_load_skips_the_audio_with_one_warning(
        tmp_path, monkeypatch, caplog):
    _unloadable_pyav(monkeypatch)
    d = _docs(tmp_path)
    (d / "one.mp3").write_bytes(os.urandom(2048))
    (d / "two.wav").write_bytes(os.urandom(2048))
    (d / "notes.md").write_text("# Notes\n\nturbine gearbox", encoding="utf-8")
    with caplog.at_level("WARNING", logger="localm"):
        res = _coll(tmp_path).add_paths(
            [d], transcribe_audio_fn=lambda data, name: pytest.fail("transcribed"))
    assert res["added"] == 1 and res["failed"] == []
    assert sorted((Path(f["path"]).name, f["reason"]) for f in res["not_indexed"]) == [
        ("one.mp3", extract.AUDIO_DECODER_BROKEN_REASON),
        ("two.wav", extract.AUDIO_DECODER_BROKEN_REASON)]
    warnings = [r for r in caplog.records
                if "PyAV is installed but cannot load" in r.getMessage()]
    assert len(warnings) == 1


def test_a_pyav_that_cannot_load_does_not_end_an_upload(monkeypatch):
    _unloadable_pyav(monkeypatch)
    with pytest.raises(extract.NoTextToIndex) as exc:
        extract.extract_bytes(b"audio", "memo.mp3",
                              transcribe_audio_fn=lambda data, name: pytest.fail("sent"))
    assert exc.value.reason == extract.AUDIO_DECODER_BROKEN_REASON
    assert not exc.value.remember


def test_a_resync_without_a_transcriber_keeps_indexed_audio_as_unchanged(
        tmp_path, whole_files):
    d = _docs(tmp_path)
    memo = d / "memo.mp3"
    memo.write_bytes(os.urandom(2048))
    first = _coll(tmp_path).add_paths([d], transcribe_audio_fn=lambda data, name: "turbine")
    assert first["added"] == 1
    res = _coll(tmp_path).resync()
    assert res["skipped"] == 1 and res["not_indexed"] == [] and res["failed"] == []
    memo.write_bytes(os.urandom(2048))
    res = _coll(tmp_path).resync()
    assert [f["reason"] for f in res["not_indexed"]] == [extract.AUDIO_NO_TRANSCRIBER_REASON]


def test_a_resync_probes_its_roots_once(tmp_path, monkeypatch, whole_files):
    from localm.rag._store import resync
    d = _docs(tmp_path)
    (d / "memo.mp3").write_bytes(os.urandom(2048))
    gone = tmp_path / "gone"
    gone.mkdir()
    (gone / "a.md").write_text("alpha", encoding="utf-8")
    _coll(tmp_path).add_paths([d, gone], transcribe_audio_fn=lambda data, name: "turbine")
    (gone / "a.md").unlink()
    gone.rmdir()
    probes = []
    real = resync._CollectionResync._partition_roots
    monkeypatch.setattr(resync._CollectionResync, "_partition_roots",
                        lambda self, *a, **k: probes.append(1) or real(self, *a, **k))
    lines = []
    _coll(tmp_path).resync(transcribe_audio_fn=lambda data, name: "turbine",
                           on_progress=lambda t, **_: lines.append(t), force=True)
    assert len(probes) == 1
    assert sum(1 for t in lines if t.startswith(f"skipping {gone}")) == 1

