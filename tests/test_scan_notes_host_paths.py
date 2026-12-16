# SPDX-License-Identifier: AGPL-3.0-or-later
"""The notes of a model's integrity scan name no host folder: the scan stores
the system's description of a failed read, not the path, and a caller without
the owner scope gets any note stored with a path (a record from before) with
its folders replaced, in the model detail route and in the model list rows,
while the owner still reads the reason in full."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from localm.model_manager import gguf, model_scan
from localm.model_manager.template_lint import exception_reason
from tests.test_gguf_integrity_scan import basic_tensors, write_gguf
from tests.test_scoped_key_host_paths import (  # noqa: F401  (fixtures)
    _assert_no_folder, _gui_app, _h, _key, _register, home, spaced)


def _denied(path: Path) -> PermissionError:
    return PermissionError(13, "Permission denied", str(path))


def test_the_reason_of_an_os_error_is_the_system_description_without_the_path(tmp_path):
    path = tmp_path / "secret-account" / "m.gguf"
    assert exception_reason(_denied(path)) == "Permission denied"
    assert exception_reason(OSError("no errno")) in ("OSError", "no errno")
    assert exception_reason(ValueError("bad value")) == "bad value"
    assert exception_reason(KeyError(str(path))) == "KeyError"


def test_a_gguf_that_cannot_be_read_gives_a_note_without_its_folder(tmp_path):
    (tmp_path / "sub-dir-x").mkdir()
    path = write_gguf(tmp_path / "sub-dir-x" / "m.gguf", basic_tensors(), template="{{ messages }}")
    with patch.object(Path, "stat", side_effect=_denied(path)):
        report = gguf.scan_gguf(path)
    assert report.incomplete == ["the file could not be read (Permission denied)"]


def test_a_model_folder_that_cannot_be_read_gives_notes_without_its_folder(tmp_path):
    folder = tmp_path / "hf-folder-x"
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (folder / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    with patch.object(Path, "read_text", side_effect=_denied(folder / "chat_template.jinja")):
        report = model_scan.scan_model_path(folder)
    assert report.incomplete
    for note in report.incomplete:
        assert "hf-folder-x" not in note and str(tmp_path) not in note, note
    assert any("Permission denied" in n for n in report.incomplete)


def test_keeping_a_model_whose_files_cannot_be_read_names_no_path(tmp_path):
    record = {"verdict": "findings", "findings": [{"code": "c", "severity": "high", "message": "m"}],
              "finding_count": 1, "codes": ["c"], "incomplete": [], "sampled": [], "stamp": None,
              "severity": "high", "scanner": model_scan.SCANNER_VERSION}
    with patch.object(model_scan, "file_stamp", return_value=None):
        with pytest.raises(OSError) as err:
            model_scan.acknowledge(["x"], tmp_path / "gone-dir" / "m.gguf", record)
    assert "gone-dir" not in str(err.value)


@pytest.mark.parametrize("verdict", [["x"], {"a": 1}, 7, None, True])
def test_a_stored_verdict_of_any_type_reads_as_unreadable_and_never_raises(tmp_path, verdict):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    rec = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path), False)
    rec["verdict"] = verdict
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: rec}
    state, stored = model_scan.integrity_state(entry, path)
    assert state == model_scan.STATE_UNREADABLE and stored is None
    summary = model_scan.integrity_summary(entry, path)
    assert model_scan.state_words(summary) == ("scan record unreadable", "warn")
    assert model_scan.state_words({"state": "fresh", "verdict": verdict}) == ("scan record unreadable", "warn")
    assert model_scan.problem_state(summary)[0] == "unreadable"


def test_scrub_summary_passes_every_note_through_the_formatter_and_keeps_the_rest():
    summary = {"state": "fresh", "verdict": "incomplete", "findings": ["f1"], "incomplete": ["i1", "i2"],
               "sampled": ["s1"], "scanned_at": "2026-01-01T00:00:00Z", "acknowledged": None}
    out = model_scan.scrub_summary(summary, lambda text: f"<{text}>")
    assert out["findings"] == ["<f1>"] and out["incomplete"] == ["<i1>", "<i2>"] and out["sampled"] == ["<s1>"]
    assert out["state"] == "fresh" and out["scanned_at"] == summary["scanned_at"]
    assert summary["incomplete"] == ["i1", "i2"], "the original is not changed"
    assert model_scan.scrub_summary(None, str) is None
    assert model_scan.scrub_summary({"state": "missing"}, str) == {"state": "missing"}


# ---- the routes -------------------------------------------------------------

@pytest.fixture
def stored_note(home, spaced):  # noqa: F811
    """A registered model whose stored scan result says it could not read the
    file, with the full path in the note as an older localm wrote it."""
    path = write_gguf(spaced / "bge-small-en-v1.5-q4_k_m.gguf", basic_tensors(), template="{{ messages }}")
    rec = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path), False)
    rec["verdict"] = "incomplete"
    rec["incomplete"] = [f"the file could not be read ([Errno 13] Permission denied: {str(path)!r})"]
    _register(home, {"bge": {"path": str(path), "source": "local", "model_type": "llm",
                             model_scan.INTEGRITY_KEY: rec}})
    return spaced, path


def _app():
    from localm.inference.http_server import create_app
    engine = MagicMock()
    engine.display_name = "m"
    engine.loaded = True
    return create_app(engine)


def test_a_scoped_key_gets_no_host_folder_in_the_detail_route_and_the_owner_keeps_the_reason(stored_note):
    folder, path = stored_note
    scoped, admin = _key(["models:read"]), _key(["admin"])
    with TestClient(_app()) as c:
        mine = c.get("/v1/models/bge", headers=_h(scoped))
        full = c.get("/v1/models/bge", headers=_h(admin))
    assert mine.status_code == 200 and full.status_code == 200
    _assert_no_folder(json.dumps(mine.json()["integrity"]), folder)
    assert any("Permission denied" in n for n in mine.json()["integrity"]["incomplete"]), "the reason is kept"
    assert mine.json()["integrity"]["verdict"] == "incomplete"
    assert any(path.name in n and "Permission denied" in n for n in full.json()["integrity"]["incomplete"])
    assert full.json()["integrity"]["incomplete"] != mine.json()["integrity"]["incomplete"], \
        "the owner's copy carries the path the scoped copy lost"


def test_a_scoped_key_gets_no_host_folder_in_the_model_list_rows(stored_note, tmp_path):
    folder, path = stored_note
    scoped, admin = _key(["models:read"]), _key(["admin"])
    with TestClient(_gui_app(tmp_path)) as c:
        mine = next(m for m in c.get("/api/models", headers=_h(scoped)).json()["models"] if m["name"] == "bge")
        full = next(m for m in c.get("/api/models", headers=_h(admin)).json()["models"] if m["name"] == "bge")
    assert mine["scan_problem"] == "incomplete" and "load_warning" in mine
    _assert_no_folder(json.dumps(mine["integrity"]), folder)
    _assert_no_folder(mine["load_warning"], folder)
    assert "Permission denied" in mine["load_warning"]
    assert "Permission denied" in full["load_warning"] and path.name in full["load_warning"]
