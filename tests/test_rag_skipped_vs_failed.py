# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adding a folder to a collection: a file with no text to index (binary data,
an unsupported format, an empty file) is reported as skipped with its reason,
not as a failure, while a file that could not be read stays a failure. Every
file reports its place in the run (done/total) so a client can show progress."""

from __future__ import annotations

import os

import pytest
from click.testing import CliRunner

from localm.rag import extract
from localm.rag.store import Collection, not_indexed_summary


@pytest.fixture(autouse=True)
def _whole_audio_files(monkeypatch):
    from localm.rag import audio_split
    monkeypatch.setattr(audio_split, "can_split", lambda: False)


@pytest.fixture
def mixed(tmp_path):
    """A folder like a runtime or source tree: text, binaries the walk does not
    know, empty files, a file the walk filters by extension, and one corrupt
    document."""
    d = tmp_path / "tree"
    (d / "pkg").mkdir(parents=True)
    (d / "notes.md").write_text("# Notes\n\nalpha turbine gearbox", encoding="utf-8")
    (d / "pkg" / "blob.dat").write_bytes(os.urandom(2048))
    (d / "pkg" / "kernels.kpack").write_bytes(os.urandom(2048))
    (d / "pkg" / "__init__.py").write_bytes(b"")
    (d / "pkg" / ".gitkeep").write_bytes(b"")
    (d / "pkg" / "song.mp3").write_bytes(b"ID3" + os.urandom(64))
    (d / "broken.docx").write_bytes(b"PK\x03\x04 this is not a real zip")
    return d


def _coll(tmp_path):
    return Collection("kb", base=tmp_path / "rag").create()


class TestExtract:
    def test_binary_data_is_no_text_with_its_extension_as_the_reason(self):
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(b"\x00\xff\x13\x88" * 64, "blob.dat")
        assert exc.value.reason == "binary or unsupported format (.dat)"
        assert "Supported:" in str(exc.value)

    @pytest.mark.parametrize("data", [b"", b"  \n\t "])
    def test_an_empty_file_is_no_text_as_an_empty_file(self, data):
        with pytest.raises(extract.NoTextToIndex) as exc:
            extract.extract_bytes(data, "__init__.py")
        assert exc.value.reason == "empty file"

    def test_a_corrupt_document_is_a_failure_not_a_skip(self):
        with pytest.raises(extract.ExtractError) as exc:
            extract.extract_bytes(b"PK\x03\x04 not a zip", "broken.docx")
        assert not isinstance(exc.value, extract.NoTextToIndex)


class TestAddFolder:
    def test_binaries_and_empty_files_are_skipped_and_the_corrupt_one_failed(
            self, tmp_path, mixed):
        res = _coll(tmp_path).add_paths([mixed])
        assert res["added"] == 1
        assert [f["path"] for f in res["failed"]] == [str((mixed / "broken.docx").resolve())]
        skipped = {os.path.basename(f["path"]): f["reason"] for f in res["not_indexed"]}
        assert skipped == {
            "blob.dat": "binary or unsupported format (.dat)",
            "kernels.kpack": "binary or unsupported format (.kpack)",
            "__init__.py": "empty file",
            ".gitkeep": "empty file",
            "song.mp3": extract.AUDIO_NO_TRANSCRIBER_REASON,
        }

    def test_every_file_reports_its_place_in_the_run(self, tmp_path, mixed,
                                                     monkeypatch):
        from localm.rag._store import indexing
        monkeypatch.setattr(indexing, "_PROGRESS_EVERY_S", 0.0)
        coll = _coll(tmp_path)
        coll.add_paths([mixed])
        calls = []
        coll.add_paths([mixed], on_progress=lambda t, **kw: calls.append((t, kw)))
        dones = [kw["done"] for _t, kw in calls if "done" in kw]
        n = len(dones)
        assert dones == list(range(1, n + 1)) and n == 7
        assert {kw["total"] for _t, kw in calls if "done" in kw} == {n}
        assert {kw["unit"] for _t, kw in calls if "done" in kw} == {"files"}
        unchanged = [t for t, kw in calls if kw.get("done") and not t]
        assert len(unchanged) == 1, "notes.md is unchanged and carries no line"

    def test_progress_reports_are_spaced_and_the_last_file_always_reported(
            self, tmp_path, monkeypatch):
        from localm.rag._store import indexing
        monkeypatch.setattr(indexing, "_PROGRESS_EVERY_S", 3600.0)
        d = tmp_path / "many"
        d.mkdir()
        for i in range(20):
            (d / f"n{i:02d}.txt").write_text(f"note {i} gearbox", encoding="utf-8")
        calls = []
        _coll(tmp_path).add_paths([d], on_progress=lambda t, **kw: calls.append((t, kw)))
        assert [kw["done"] for _t, kw in calls if "done" in kw] == [1, 20]
        assert sum(1 for t, _kw in calls if t.startswith("indexed ")) == 20
        assert all(t for t, _kw in calls), "no empty line without numbers"

    def test_the_summary_groups_by_reason_most_frequent_first(self):
        items = ([{"path": "a", "reason": "empty file"}] * 3
                 + [{"path": "b", "reason": "binary or unsupported format (.opus)"}] * 5
                 + [{"path": "c", "reason": f"r{i}"} for i in range(4)])
        lines = not_indexed_summary(items, limit=3)
        assert lines == ["5 binary or unsupported format (.opus)", "3 empty file",
                         "1 r0", "3 more for other reasons"]


class _Job:
    def __init__(self):
        self.lines = []

    def push(self, event):
        self.lines.append(event["text"])


def test_the_job_summary_counts_skipped_apart_from_failed(tmp_path, mixed):
    from localm.plugins.builtin.rag import plug as ragplug
    res = _coll(tmp_path).add_paths([mixed])
    job = _Job()
    ragplug._push_index_summary(job, res)
    assert job.lines[0].startswith("done: 1 added, 0 updated, 0 unchanged, "
                                   "5 skipped, 1 failed")
    assert job.lines[1] == "  skipped, nothing to index (5):"
    assert job.lines[2:6] == ["    2 empty file",
                              f"    1 {extract.AUDIO_NO_TRANSCRIBER_REASON}",
                              "    1 binary or unsupported format (.dat)",
                              "    1 binary or unsupported format (.kpack)"]
    assert [ln for ln in job.lines if ln.startswith("  failed:")] == [
        f"  failed: {(mixed / 'broken.docx').resolve()}: "
        f"{res['failed'][0]['error']}"]
    assert not any("Supported:" in ln for ln in job.lines)


def test_cli_add_exits_zero_when_files_are_only_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("COLUMNS", "400")
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    from localm.cli import rag as ragcli
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("alpha notes", encoding="utf-8")
    (d / "x.dat").write_bytes(os.urandom(512))
    (d / ".gitkeep").write_bytes(b"")
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(d)])
    assert r.exit_code == 0, r.output
    assert "2 skipped (nothing to index):" in r.output
    assert "1 binary or unsupported format (.dat)" in r.output
    assert "failed" not in r.output


def _cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("COLUMNS", "400")
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    from localm.cli import rag as ragcli
    return ragcli


def test_cli_add_of_a_named_file_that_is_not_added_says_so_and_exits_one(tmp_path, monkeypatch):
    ragcli = _cli_home(tmp_path, monkeypatch)
    blob = tmp_path / "blob.dat"
    blob.write_bytes(os.urandom(512))
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(blob)])
    assert r.exit_code == 1, r.output
    assert f"not added: {blob}: binary or unsupported format (.dat)" in r.output


def test_cli_add_exits_one_when_one_of_several_named_files_is_not_added(tmp_path, monkeypatch):
    ragcli = _cli_home(tmp_path, monkeypatch)
    notes = tmp_path / "notes.md"
    notes.write_text("# Notes\n\nalpha turbine", encoding="utf-8")
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(notes), str(empty)])
    assert r.exit_code == 1, r.output
    assert "1 added" in r.output
    assert f"not added: {empty}: empty file" in r.output


def _faster_whisper_installed(monkeypatch, installed: bool) -> None:
    import importlib.machinery
    import importlib.util
    real = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "faster_whisper":
            return importlib.machinery.ModuleSpec(name, None) if installed else None
        return real(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_cli_add_of_named_audio_without_faster_whisper_skips_it_unread_and_exits_one(
        tmp_path, monkeypatch):
    ragcli = _cli_home(tmp_path, monkeypatch)
    import localm.voice as voice
    from localm.rag._store import indexing
    _faster_whisper_installed(monkeypatch, False)
    calls = []
    monkeypatch.setattr(voice, "transcribe_detailed", lambda *a, **k: calls.append("transcribe"))
    real_hash = indexing._sha256_file
    monkeypatch.setattr(indexing, "_sha256_file",
                        lambda f: calls.append(f"hash {f.name}") or real_hash(f))
    song = tmp_path / "voice.opus"
    song.write_bytes(os.urandom(512))
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(song)])
    assert r.exit_code == 1, r.output
    assert f"not added: {song}: {extract.AUDIO_NO_TRANSCRIBER_REASON}" in r.output
    assert calls == []


def test_the_cli_transcribes_only_with_faster_whisper_installed(monkeypatch):
    import localm.cli.rag as ragcli
    _faster_whisper_installed(monkeypatch, False)
    assert ragcli._audio_transcriber() is None
    _faster_whisper_installed(monkeypatch, True)
    assert ragcli._audio_transcriber() is ragcli._transcribe_audio


def test_cli_add_indexes_audio_by_its_transcript(tmp_path, monkeypatch):
    ragcli = _cli_home(tmp_path, monkeypatch)
    import localm.voice as voice
    _faster_whisper_installed(monkeypatch, True)
    heard = []

    def whisper(data, *a, **kw):
        heard.append(len(data))
        return {"text": "the turbine gearbox needs new bearings"}

    monkeypatch.setattr(voice, "transcribe_detailed", whisper)
    song = tmp_path / "memo.opus"
    song.write_bytes(os.urandom(512))
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(song)])
    assert r.exit_code == 0, r.output
    assert heard == [512]
    from localm.rag.store import Collection
    hits = Collection("kb").query("gearbox bearings", k=1)
    assert hits and "gearbox" in hits[0]["text"]
