# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model found in the models folder or a ComfyUI folder is checked for hidden content by a
running server without anybody asking, one after another, and never holds up a load, an
answer, or a deletion."""

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from localm import model_manager as mm
from localm.cli import main
from localm.config import load_registry
from localm.model_manager import found_scan, model_scan, placing
from tests.test_gguf_integrity_scan import basic_tensors, write_gguf


@pytest.fixture
def folder(tmp_path, monkeypatch):
    models = tmp_path / "home" / "models"
    models.mkdir(parents=True)
    monkeypatch.setattr(mm, "MODELS_DIR", models)
    return models


def _drop(folder, name="new", bad=True):
    path = write_gguf(folder / f"{name}.gguf", basic_tensors())
    if bad:
        with open(path, "ab") as f:
            f.write(b"MZ" + b"payload" * 600)
    os.utime(path, (time.time() - 600,) * 2)
    return path


def _sync(folder):
    mm.sync_models_dir(backfill_mmproj=False)
    return load_registry()


def _no_result(*_a):
    pass


def test_a_dropped_model_is_marked_checked_once_and_its_finding_shown(folder):
    path = _drop(folder)
    reg = _sync(folder)
    assert found_scan.waiting(reg) == ["new"]
    assert "not been checked for hidden content yet" in model_scan.load_warning_for(reg["new"], path, "new")
    r = CliRunner().invoke(main, ["scan", "--found"])
    assert r.exit_code == 0 and "1 new model checked." in r.output
    reg = load_registry()
    assert reg["new"]["integrity"]["verdict"] == "findings" and found_scan.FOUND_KEY not in reg["new"]
    assert "found" in model_scan.load_warning_for(reg["new"], path, "new")
    assert path.is_file() and "new" in _sync(folder)
    assert found_scan.waiting(load_registry()) == [] and found_scan.check_waiting(_no_result) == 0


def test_a_model_the_person_added_or_had_before_is_not_marked(folder):
    path = _drop(folder)
    mm._register("own", path)
    assert found_scan.waiting(_sync(folder)) == []


def test_the_comfyui_import_marks_what_it_adds(folder, tmp_path):
    from tests.test_weight_integrity_scan import write_ckpt
    comfy = tmp_path / "comfy"
    (comfy / "models" / "loras").mkdir(parents=True)
    write_ckpt(comfy / "models" / "loras" / "style.pt")
    from localm.model_manager.scan import scan_comfy_models
    assert scan_comfy_models(workdir=str(comfy)).added == 1
    assert found_scan.waiting(load_registry()) == ["style"]


def test_the_list_says_how_many_wait(folder):
    _drop(folder)
    out = " ".join(CliRunner().invoke(main, ["list"]).output.split())
    assert "1 new model not checked for hidden content yet" in out
    found_scan.check_waiting(_no_result)
    assert "not checked for hidden content" not in CliRunner().invoke(main, ["list"]).output


class _Jobs:
    def __init__(self):
        self.started = []

    def start_cli(self, kind, args, **kw):
        self.started.append(SimpleNamespace(kind=kind, args=args, status="running", **kw))
        return self.started[-1]


def test_the_server_starts_one_job_and_none_again_after_it_was_stopped(folder):
    from localm.inference import http_server
    jobs = _Jobs()
    app = SimpleNamespace(state=SimpleNamespace(jobs=jobs))
    http_server.offer_found_models(app, {})
    assert jobs.started == []
    _drop(folder, "a")
    http_server.offer_found_models(app, _sync(folder))
    _drop(folder, "b")
    http_server.offer_found_models(app, _sync(folder))
    assert [(j.args, j.host_label) for j in jobs.started] == [(["scan", "--found"], "Check of new models")]
    jobs.started[0].status = "cancelled"
    http_server.offer_found_models(app, {"a": load_registry()["a"]})
    assert len(jobs.started) == 1
    http_server.offer_found_models(app, load_registry())
    assert len(jobs.started) == 2
    jobs.started[1].status = "done"


def test_the_server_is_busy_while_a_model_loads_or_answers(monkeypatch):
    from localm.inference import http_server as hs
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_switch_loading", None)
    assert hs._loads_or_answers() is False
    monkeypatch.setattr(hs, "_engines", {"m": SimpleNamespace(active_requests=1)})
    assert hs._loads_or_answers() is True
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_switch_loading", "m")
    assert hs._loads_or_answers() is True


def _until(what, seconds=15.0):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.02)


@pytest.fixture
def reading(folder, monkeypatch):
    """The check in a thread, inside the file of the model ``new`` until it is told to stop."""
    path = _drop(folder)
    _sync(folder)
    inside = threading.Event()

    def read(p, progress=None):
        with open(p, "rb"):
            while True:
                inside.set()
                progress(1, 2)
                time.sleep(0.02)
    monkeypatch.setattr(model_scan, "scan_model_path", read)
    thread = threading.Thread(target=found_scan.check_waiting, args=(_no_result,), daemon=True)
    thread.start()
    assert inside.wait(15)
    yield path
    found_scan._file("stop").touch()
    thread.join(15)
    assert not thread.is_alive()


def test_a_model_being_checked_says_so_and_can_be_deleted_at_once(reading):
    assert "right now" in model_scan.load_warning_for(load_registry()["new"], reading, "new")
    assert mm.registry._delete_files(reading) is None
    assert not reading.exists()


def test_a_file_that_is_wanted_is_let_go_and_waits_for_a_later_check(reading):
    assert found_scan.let_go(reading.parent / "other.gguf") is False
    assert found_scan.let_go(reading) is True
    assert found_scan.waiting(load_registry()) == ["new"]
    assert not found_scan._file("json").exists() and not found_scan._file("stop").exists()


def test_a_second_check_does_nothing_beside_the_first(reading):
    assert found_scan.check_waiting(_no_result) == 0


def test_it_waits_while_the_server_is_busy_and_not_for_a_server_that_is_gone(folder):
    _drop(folder)
    _sync(folder)
    wait = found_scan._file("wait")
    wait.touch()
    done = []
    thread = threading.Thread(target=lambda: done.append(found_scan.check_waiting(_no_result)), daemon=True)
    thread.start()
    _until(lambda: found_scan._reading() is not None)
    time.sleep(1.0)
    assert done == [] and "integrity" not in load_registry()["new"]
    os.utime(wait, (time.time() - 60,) * 2)
    _until(lambda: done == [1])


def test_the_record_of_a_process_that_is_gone_holds_nothing_up(folder):
    path = _drop(folder)
    _sync(folder)
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    found_scan._file("json").write_text(json.dumps({"path": str(path), "owner": {"pid": gone.pid}}),
                                        encoding="utf-8")
    assert found_scan.let_go(path) is False
    assert found_scan.check_waiting(_no_result) == 1


@pytest.mark.parametrize("lets_go", [True, False])
def test_a_change_of_a_file_in_use_is_tried_again_only_when_it_was_let_go(tmp_path, monkeypatch, lets_go):
    src, dest = tmp_path / "a", tmp_path / "b"
    src.write_text("x", encoding="utf-8")
    calls = []

    def rename(a, b):
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError(13, "in use")
        os.rename(a, b)
        return True
    monkeypatch.setattr(placing, "_rename_exclusive", rename)
    monkeypatch.setattr(found_scan, "let_go", lambda path: lets_go)
    if lets_go:
        placing.move_new(src, dest)
        assert dest.exists() and len(calls) == 2
    else:
        with pytest.raises(PermissionError):
            placing.move_new(src, dest)
        assert src.exists() and len(calls) == 1
