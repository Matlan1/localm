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


@pytest.fixture
def mixed(tmp_path):
    """A folder like a runtime or source tree: text, binaries the walk does not
    know, empty files, a file the walk filters by extension, and one corrupt
    document."""
    d = tmp_path / "tree"
    (d / "pkg").mkdir(parents=True)
    (d / "notes.md").write_text("# Notes\n\nalpha turbine gearbox", encoding="utf-8")
    (d / "pkg" / "voice.opus").write_bytes(os.urandom(2048))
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
            extract.extract_bytes(b"\x00\xff\x13\x88" * 64, "voice.opus")
        assert exc.value.reason == "binary or unsupported format (.opus)"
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
            "voice.opus": "binary or unsupported format (.opus)",
            "kernels.kpack": "binary or unsupported format (.kpack)",
            "__init__.py": "empty file",
            ".gitkeep": "empty file",
            "song.mp3": "binary or unsupported format (.mp3)",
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
        assert dones == list(range(1, n + 1)) and n == 6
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
    assert job.lines[1] == "  skipped, no text to index (5):"
    assert job.lines[2:6] == ["    2 empty file",
                              "    1 binary or unsupported format (.kpack)",
                              "    1 binary or unsupported format (.mp3)",
                              "    1 binary or unsupported format (.opus)"]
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
    (d / "x.opus").write_bytes(os.urandom(512))
    (d / ".gitkeep").write_bytes(b"")
    r = CliRunner().invoke(ragcli.rag_group, ["add", "kb", str(d)])
    assert r.exit_code == 0, r.output
    assert "2 file(s) skipped, no text to index" in r.output
    assert "1 binary or unsupported format (.opus)" in r.output
    assert "failed" not in r.output
