# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model found in the models folder or a ComfyUI folder is checked for hidden content by a
running server without anybody asking, one after another, and never holds up a load, an
answer, or a deletion."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from localm import model_manager as mm
from localm.cli import main
from localm.config import load_registry
from localm.model_manager import found_scan, model_scan, placing
from tests.test_gguf_integrity_scan import basic_tensors, write_gguf


@pytest.fixture
def folder(monkeypatch):
    models = Path(os.environ["LOCALM_HOME"]) / "models"
    models.mkdir(parents=True, exist_ok=True)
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


def test_a_dropped_model_is_marked_checked_once_and_its_finding_shown(folder):
    path = _drop(folder)
    reg = _sync(folder)
    assert found_scan.waiting(reg) == {str(path): "new"}
    assert "not been checked for hidden content yet" in model_scan.load_warning_for(reg["new"], path, "new")
    page = model_scan.load_warning_for(reg["new"], path, "new", page=True)
    assert "not been checked for hidden content yet" in page and "localm scan" not in page
    assert found_scan._start("new").wait(100) == 0
    reg = load_registry()
    assert reg["new"]["integrity"]["verdict"] == "findings" and found_scan.FOUND_KEY not in reg["new"]
    assert "found" in model_scan.load_warning_for(reg["new"], path, "new")
    assert path.is_file() and "new" in _sync(folder)
    assert found_scan.waiting(load_registry()) == {} and found_scan._reading() is None


def test_a_model_the_person_added_or_had_before_is_not_marked(folder):
    path = _drop(folder)
    mm._register("own", path)
    assert found_scan.waiting(_sync(folder)) == {}


def test_the_comfyui_import_marks_what_it_adds(folder, tmp_path):
    from tests.test_weight_integrity_scan import write_ckpt
    comfy = tmp_path / "comfy"
    (comfy / "models" / "loras").mkdir(parents=True)
    write_ckpt(comfy / "models" / "loras" / "style.pt")
    from localm.model_manager.scan import scan_comfy_models
    assert scan_comfy_models(workdir=str(comfy)).added == 1
    assert list(found_scan.waiting(load_registry()).values()) == ["style"]


def test_the_list_says_how_many_wait(folder):
    _drop(folder)
    out = " ".join(CliRunner().invoke(main, ["list"]).output.split())
    assert "1 new model not checked for hidden content yet" in out
    model_scan.scan_registered(["new"])
    assert "not checked for hidden content" not in CliRunner().invoke(main, ["list"]).output


class _Jobs:
    def __init__(self):
        self.started = []

    def start_fn(self, kind, fn, **kw):
        self.started.append(SimpleNamespace(kind=kind, fn=fn, status="running", **kw))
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
    assert [j.label for j in jobs.started] == ["Check of new models"]
    jobs.started[0].status = "cancelled"
    http_server.offer_found_models(app, {"a": load_registry()["a"]})
    assert len(jobs.started) == 1
    http_server.offer_found_models(app, load_registry())
    assert len(jobs.started) == 2
    jobs.started[1].status = "done"
    http_server.offer_found_models(app, {})
    http_server.offer_found_models(app, load_registry())
    assert len(jobs.started) == 3


def test_the_server_is_busy_while_a_model_loads_or_answers(monkeypatch):
    from localm.inference import http_server as hs
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_loads_in_flight", {})
    assert hs._loads_or_answers() is False
    monkeypatch.setattr(hs, "_engines", {"m": SimpleNamespace(active_requests=1)})
    assert hs._loads_or_answers() is True
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", SimpleNamespace(loading=True))
    assert hs._loads_or_answers() is True
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_loads_in_flight", {"m": 1})
    assert hs._loads_or_answers() is True
    monkeypatch.setattr(hs, "_loads_in_flight", {})
    assert hs._loads_or_answers() is False
    from localm import vram
    monkeypatch.setattr(vram, "PROCESS_ENDING", SimpleNamespace(is_set=lambda: True))
    assert hs._loads_or_answers() is True


def _until(what, seconds=15.0):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.02)


# Holds the model's file open in a process below the one that is started, as llama.cpp's own
# reading of it does.
_HOLDS = """
import json, subprocess, sys, time
from localm.model_manager import found_scan
from localm.model_manager.pending_pulls import _owner_record
below = subprocess.Popen([sys.executable, "-c", "import sys, time; f = open(sys.argv[1], 'rb'); "
                          "print('open', flush=True); time.sleep(120)", sys.argv[1]], stdout=subprocess.PIPE)
below.stdout.readline()
found_scan._record().write_text(json.dumps({"path": sys.argv[1], "owner": _owner_record()}), encoding="utf-8")
print("open", flush=True)
time.sleep(120)
"""


@pytest.fixture
def reading(folder, monkeypatch):
    """The check at work in a job: for each waiting model a real process that has its file
    open and ends only when it is ended. ``reading(*names)`` returns once the first is open."""
    from localm.jobmanager import JobManager
    opened, busy, jobs = [], [], JobManager()

    def start(name):
        proc = found_scan._Process([sys.executable, "-c", _HOLDS, load_registry()[name]["path"]],
                                   stdout=subprocess.PIPE)
        assert proc.stdout.readline().strip() == b"open"
        opened.append((name, proc))
        return proc
    monkeypatch.setattr(found_scan, "_start", start)
    monkeypatch.setattr(found_scan, "_QUIET_S", 0.6)
    checker = found_scan.Checker(jobs, lambda: bool(busy))

    def go(*names):
        paths = [_drop(folder, name) for name in names]
        checker.offer(_sync(folder))
        _until(lambda: opened, 60)
        return paths
    go.opened, go.busy = opened, busy
    go.job = lambda: checker._job
    yield go
    checker._job.cancel()
    _until(lambda: checker._job.finished_at is not None, 60)


def _written(path):
    new = path.with_name("written.tmp")
    new.write_bytes(path.read_bytes())
    return new


def _repack(path):
    from localm.model_manager import gguf_repack
    gguf_repack._put_in_place({0: _written(path)}, {0: path})


def _moved_away(path):
    kept = path.with_name("kept.gguf")
    kept.write_bytes(path.read_bytes())
    placing.drop_name(path, kept, copy=True)


@pytest.mark.parametrize("change,stays", [
    (lambda p: mm.registry._delete_files(p), False),
    (lambda p: placing.move_new(p, p.with_name("other.gguf")), False),
    (_moved_away, False),
    (lambda p: placing.put_over(_written(p), p, placing.stamp(p)), True),
    (_repack, True)], ids=["delete", "move", "moved away", "replace", "convert"])
def test_a_change_of_the_file_wins_over_its_check_at_once(reading, change, stays):
    (path,) = reading("new")
    placing.note_own(path)
    assert "right now" in model_scan.load_warning_for(load_registry()["new"], path, "new")
    change(path)
    assert path.exists() is stays


def test_a_wanted_file_is_free_and_the_next_model_has_its_turn(reading):
    a, b = reading("a", "b")
    assert found_scan.let_go(a.parent / "other.gguf") is False
    assert found_scan.let_go(a) is True
    assert reading.opened[0][1].wait(10) is not None
    _until(lambda: found_scan.being_checked(b), 60)
    assert found_scan.let_go(b) is True
    _until(lambda: reading.job().status == "done")
    assert [name for name, _proc in reading.opened] == ["a", "b"]
    assert sorted(found_scan.waiting(load_registry()).values()) == ["a", "b"]


def test_a_busy_server_ends_the_check_and_it_starts_again_after_that(reading):
    (path,) = reading("new")
    reading.busy.append(1)
    assert reading.opened[0][1].wait(20) is not None
    time.sleep(1.0)
    assert len(reading.opened) == 1 and not found_scan.being_checked(path)
    reading.busy.clear()
    _until(lambda: len(reading.opened) == 2, 60)
    assert found_scan.being_checked(path)


def test_a_check_that_was_ended_lets_the_others_go_first(reading):
    reading("a", "b")
    reading.busy.append(1)
    assert reading.opened[0][1].wait(20) is not None
    reading.busy.clear()
    _until(lambda: len(reading.opened) == 2, 60)
    assert [name for name, _proc in reading.opened] == ["a", "b"]


def test_stopping_the_job_ends_the_check_and_starts_no_other_model(reading):
    a, _b = reading("a", "b")
    reading.job().cancel()
    _until(lambda: reading.job().finished_at is not None, 60)
    assert reading.job().status == "cancelled" and len(reading.opened) == 1
    assert mm.registry._delete_files(a) is None and not a.exists()


def test_the_process_of_a_second_server_leaves_the_first_alone(folder):
    from localm.storekit import store_lock
    _drop(folder)
    _sync(folder)
    with store_lock(found_scan._record()):
        assert found_scan._start("new").wait(100) == 0
    assert list(found_scan.waiting(load_registry()).values()) == ["new"]


def test_a_file_replaced_during_its_check_stays_to_be_checked(folder, monkeypatch):
    path = _drop(folder)
    _sync(folder)
    real = model_scan.scan_model_path

    def read(p, progress=None):
        report = real(p, progress=progress)
        path.write_bytes(path.read_bytes() + b"more")
        return report
    monkeypatch.setattr(model_scan, "scan_model_path", read)
    model_scan.scan_registered(["new"])
    assert list(found_scan.waiting(load_registry()).values()) == ["new"]


@pytest.mark.parametrize("change", [
    {"start": "another"}, {"start": None}, {"space": "another", "host": "another"}, {"pid": os.getpid()}, {"pid": "x"}])
def test_only_the_process_that_wrote_the_record_is_ended(folder, change):
    """The number of a process that ended goes to another program."""
    from localm.instances import process_start_identity
    from localm.model_manager.pending_pulls import _owner_record
    path = _drop(folder)
    _sync(folder)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        owner = {**_owner_record(), "pid": other.pid, "start": process_start_identity(other.pid)}

        def write(**kw):
            found_scan._record().write_text(json.dumps({"path": str(path), "owner": {**owner, **kw}}), encoding="utf-8")
        write(**change)
        assert found_scan.let_go(path) is False and found_scan.being_checked(path) is False
        assert other.poll() is None
        write()
        assert found_scan.let_go(path) is True and other.wait(10) is not None
    finally:
        other.kill()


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


def test_a_restart_does_not_count_the_check_as_work_it_ends(monkeypatch):
    from localm.inference import http_server as hs
    from localm.plugins.gui.routes.setup_card import _ends
    monkeypatch.setattr(hs, "_coder_session_manager", None)
    monkeypatch.setattr(hs, "_engines", {})
    rows = [{"id": "1", "kind": found_scan.JOB_KIND, "status": "running"}, {"id": "2", "kind": "pull", "status": "running"}]
    assert _ends(SimpleNamespace(snapshot=lambda visible: rows), None)["jobs"] == 1
