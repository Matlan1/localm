# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm.comgr_temp``: the empty ``comgr-<pid>-...`` folders of localm's own
ended GPU processes are removed, and nothing else in the temp folder is."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import comgr_temp

_REPO = Path(__file__).resolve().parents[1]
_LOCALM = _REPO / "localm"


@pytest.fixture
def temp(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(comgr_temp, "_home", lambda: home)
    t = tmp_path / "temp"
    t.mkdir()
    monkeypatch.setattr(comgr_temp, "_temp_folder", lambda: str(t))
    return t


@pytest.fixture
def process(temp):
    """A recorded process: (pid, end) where end() kills it and returns."""
    procs = []

    def start():
        proc = subprocess.Popen(
            [sys.executable, "-c", "import os,sys; print(os.getpid(), flush=True); sys.stdin.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        procs.append(proc)
        pid = int(proc.stdout.readline())
        comgr_temp._record(pid, time.time() - 5, str(os.getpid()))

        def end():
            import psutil
            for p in psutil.Process(proc.pid).children(recursive=True):
                p.kill()
            proc.kill()
            proc.wait(30)
            deadline = time.monotonic() + 10
            while psutil.pid_exists(pid) and time.monotonic() < deadline:
                time.sleep(0.05)
        return pid, end
    yield start
    for proc in procs:
        proc.kill()
        proc.wait(30)


def _folder(temp, pid, tail="2-abcdef"):
    d = temp / f"comgr-{pid}-{tail}"
    (d / "output").mkdir(parents=True)
    return d


def _records():
    d = comgr_temp.records_dir()
    return list(d.glob("*.json")) if d.is_dir() else []


def test_the_folders_of_a_running_process_stay_and_go_when_it_ends(temp, process):
    pid, end = process()
    d = _folder(temp, pid)
    assert comgr_temp.sweep() == [str(os.getpid())] and d.is_dir()
    end()
    assert comgr_temp.sweep() == []
    assert not d.exists() and _records() == []


def test_folders_of_processes_localm_did_not_record_are_never_touched(temp, process):
    pid, end = process()
    others = [_folder(temp, os.getpid()), _folder(temp, int(f"{pid}7")), _folder(temp, 2 ** 30)]
    end()
    comgr_temp.sweep()
    assert all((d / "output").is_dir() for d in others)


def test_a_folder_that_holds_a_file_stays(temp, process):
    pid, end = process()
    d = _folder(temp, pid)
    (d / "output" / "kernel.o").write_bytes(b"x")
    (d / "a_empty").mkdir()
    end()
    comgr_temp.sweep()
    assert (d / "output" / "kernel.o").is_file() and (d / "a_empty").is_dir()


def _link(link: Path, target: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_nothing_is_followed_or_removed_through_a_link(temp, process, tmp_path):
    pid, end = process()
    target = tmp_path / "target"
    (target / "output").mkdir(parents=True)
    _link(temp / f"comgr-{pid}-9-link", target)
    inner = temp / f"comgr-{pid}-8-inner"
    inner.mkdir()
    _link(inner / "output", target)
    end()
    comgr_temp.sweep()
    assert (target / "output").is_dir()
    assert os.path.lexists(temp / f"comgr-{pid}-9-link") and os.path.lexists(inner / "output")


def test_a_folder_older_or_younger_than_the_process_is_not_its_own(temp, process):
    pid, end = process()
    old, young, own = _folder(temp, pid, "1-old"), _folder(temp, pid, "1-new"), _folder(temp, pid)
    now = time.time()
    os.utime(old, (now - 3600, now - 3600))
    os.utime(young, (now + 3600, now + 3600))
    end()
    comgr_temp.sweep()
    assert old.is_dir() and young.is_dir() and not own.exists()


def test_a_pid_that_another_process_has_by_now_keeps_everything(temp):
    pid = os.getpid()
    mine = _folder(temp, pid)
    comgr_temp._record(pid, 1.0, "x")
    path = _records()[0]
    rec = json.loads(path.read_text())
    rec["start"] = {"created": 1.0} if "created" in (rec["start"] or {}) else {
        "boot": "another-boot", "ticks": 1}
    path.write_text(json.dumps(rec))
    os.utime(path, (time.time() + 60, time.time() + 60))
    seen = path.stat().st_mtime
    assert comgr_temp.sweep() == []
    assert mine.is_dir() and path.stat().st_mtime == seen


def test_a_record_of_another_machine_is_left_alone(temp, process):
    pid, end = process()
    d = _folder(temp, pid)
    path = _records()[0]
    path.write_text(json.dumps({**json.loads(path.read_text()), "space": "elsewhere"}))
    end()
    comgr_temp.sweep()
    assert d.is_dir() and path.is_file()
    old = time.time() - 2 * comgr_temp._FOREIGN_RECORD_SECONDS
    os.utime(path, (old, old))
    comgr_temp.sweep()
    assert d.is_dir() and not path.exists()


def test_no_records_folder_is_nothing_to_do(temp):
    assert comgr_temp.sweep() == [] and not comgr_temp.records_dir().exists()


@pytest.mark.parametrize("pid", ["1", 0, -5, True, 2 ** 70, 1.5, None, [1], {"a": 1},
                                 "1-*", "../1"])
def test_a_record_without_a_usable_pid_is_never_acted_on(temp, monkeypatch, pid):
    monkeypatch.setattr(comgr_temp, "_remove_folders",
                        lambda *a: pytest.fail("acted on a bad record"))
    rec = {"pid": pid, "start": None, "space": comgr_temp.procid.pid_space_id(),
           "since": 1.0}
    comgr_temp.records_dir().mkdir(parents=True)
    (comgr_temp.records_dir() / "5-a.json").write_text(json.dumps(rec), encoding="utf-8")
    assert comgr_temp.sweep() == []


@pytest.mark.parametrize("raw", [
    b"", b"[]", b"null", b"\xff\xfe", b"[" * 4000, b'{"pid": ' + b"9" * 4000 + b"}",
    b" " * 100_000])
def test_a_file_that_is_no_record_is_ignored(temp, raw):
    comgr_temp.records_dir().mkdir(parents=True)
    path = comgr_temp.records_dir() / "5-a.json"
    path.write_bytes(raw)
    (comgr_temp.records_dir() / "6-folder.json").mkdir()
    assert comgr_temp.sweep() == [] and path.is_file()
    os.utime(path, (1, 1))
    assert comgr_temp.sweep() == [] and not path.exists()


@pytest.mark.parametrize("field,value", [
    ("since", float("nan")), ("since", "x"), ("since", [1]), ("since", 10 ** 400), ("start", "x"),
    ("start", {"created": float("inf")}), ("start", {"boot": 1, "ticks": "a"}), ("space", 7)])
def test_a_wrong_optional_field_never_raises(temp, process, field, value):
    pid, end = process()
    path = _records()[0]
    path.write_text(json.dumps({**json.loads(path.read_text()), field: value}))
    end()
    comgr_temp.sweep()


def test_a_path_in_a_record_is_not_used(temp, process, tmp_path):
    pid, end = process()
    elsewhere = tmp_path / "elsewhere"
    other, own = _folder(elsewhere, pid), _folder(temp, pid)
    path = _records()[0]
    path.write_text(json.dumps({**json.loads(path.read_text()), "temp": str(elsewhere)}))
    end()
    comgr_temp.sweep()
    assert other.is_dir() and not own.exists()


def test_one_bad_record_does_not_stop_the_others(temp, process):
    pid, end = process()
    d = _folder(temp, pid)
    (comgr_temp.records_dir() / "0-bad.json").write_text(
        json.dumps({**json.loads(_records()[0].read_text()), "since": 10 ** 400}))
    end()
    comgr_temp.finish(wait=0)
    assert not d.exists()


def test_the_watcher_removes_them_without_being_asked(temp, process, monkeypatch):
    monkeypatch.setattr(comgr_temp, "_POLL_SECONDS", 0.05)
    monkeypatch.setattr(comgr_temp, "_IDLE_POLLS", 3)
    monkeypatch.setattr(comgr_temp, "_watcher", None)
    pid, end = process()
    d = _folder(temp, pid)
    comgr_temp.watch()
    thread = comgr_temp._watcher
    end()
    deadline = time.monotonic() + 15
    while d.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not d.exists()
    thread.join(15)
    assert not thread.is_alive()


def test_finish_waits_for_the_processes_it_started(temp, process):
    pid, end = process()
    d = _folder(temp, pid)
    import threading
    threading.Timer(0.5, end).start()
    comgr_temp.finish(wait=10)
    assert not d.exists()


def test_finish_does_not_wait_for_what_another_process_started(temp, process, monkeypatch):
    pid, _end = process()
    path = _records()[0]
    path.write_text(json.dumps({**json.loads(path.read_text()), "starter": "1"}))
    waited: list = []
    monkeypatch.setattr(comgr_temp, "time", SimpleNamespace(
        time=time.time, monotonic=time.monotonic, sleep=waited.append))
    comgr_temp.finish(wait=1)
    assert waited == []


def test_the_starter_is_handed_to_the_processes_started(temp, monkeypatch):
    monkeypatch.setattr(comgr_temp, "_watch_loop", lambda: None)
    monkeypatch.setattr(comgr_temp, "_registered_pid", None)
    monkeypatch.setenv(comgr_temp._STARTER_VAR, "1")
    comgr_temp.watch()
    comgr_temp.register()
    assert json.loads(_records()[0].read_text())["starter"] == str(os.getpid())


def test_a_process_registers_once(temp, monkeypatch):
    monkeypatch.setattr(comgr_temp, "_registered_pid", None)
    comgr_temp.register()
    comgr_temp.register()
    assert [json.loads(p.read_text())["pid"] for p in _records()] == [os.getpid()]


@pytest.mark.parametrize("name,files,expected", [
    ("master-1-rocm", [], 1), ("lib", ["ggml-hip.dll"], 1), ("lib", ["amdhip64_7.dll"], 1),
    ("master-1-vulkan", ["ggml-vulkan.dll"], 0)])
def test_only_a_hip_runtime_is_recorded(temp, tmp_path, monkeypatch, name, files, expected):
    monkeypatch.setattr(comgr_temp, "_registered_pid", None)
    d = tmp_path / name
    d.mkdir()
    for f in files:
        (d / f).write_bytes(b"")
    comgr_temp.register_if_hip(d)
    assert len(_records()) == expected


def _calls(path: Path, func: str | None) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if func is not None:
        tree = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == func)
    return {n.func.attr for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == "comgr_temp"}


@pytest.mark.parametrize("file,func,call", [
    ("inference/backends/llamacpp/_loader.py", "load_lib", "register_if_hip"),
    ("media/sdcpp/_binding.py", "load_library", "register_if_hip"),
    ("inference/backends/_hf_runner.py", "prepare_worker_process", "register"),
    ("_torch_gpu_probe.py", "main", "register"),
    ("_mp_spawn.py", "ensure_spawn_uses_venv_python", "watch"),
    ("inference/backends/llamacpp/_loader.py", "_spawn_probe_daemon", "watch"),
    ("discover.py", "_ask_torch_probe_child", "watch"),
    ("media/comfy_client.py", "_kill_process_tree", "adopt_tree"),
    ("inference/http_server.py", "_finish_comgr_temp", "finish"),
])
def test_every_place_that_loads_or_starts_a_hip_runtime_takes_part(file, func, call):
    assert call in _calls(_LOCALM / file, func)


def test_starting_the_server_removes_what_a_killed_one_left(temp, process):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from localm.inference.http_server import create_app
    pid, end = process()
    d = _folder(temp, pid)
    end()
    engine = MagicMock()
    engine.display_name = "test-model"
    with TestClient(create_app(engine)):
        assert not d.exists()


@pytest.fixture
def temp_env(tmp_path, monkeypatch):
    """The process-wide temp state, restored after the test; the data folder is
    ``tmp_path/home``."""
    import tempfile
    for var in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(var, str(tmp_path / "ok"))
    (tmp_path / "ok").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(comgr_temp, "_home", lambda: tmp_path / "home")
    monkeypatch.setattr(comgr_temp, "_fallback_note", None)
    monkeypatch.setattr(comgr_temp, "_note_logged", False)
    return tmp_path


def _set_temp(monkeypatch, value):
    for var in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(var, str(value))


def test_a_usable_temp_folder_is_left_alone(temp_env, capsys):
    before = os.environ["TMP"]
    assert comgr_temp.ensure_usable_temp_folder() is None
    assert os.environ["TMP"] == before
    assert capsys.readouterr().err == ""
    assert not (temp_env / "home").exists()


@pytest.mark.parametrize("kind", ["missing", "a_file"])
def test_a_temp_folder_that_cannot_be_used_falls_back_to_the_data_folder(
        temp_env, monkeypatch, capsys, kind):
    bad = temp_env / "gone"
    if kind == "a_file":
        bad.write_text("x")
    _set_temp(monkeypatch, bad)
    note = comgr_temp.ensure_usable_temp_folder()
    fallback = (temp_env / "home" / "tmp").resolve()
    assert note and "cannot be written to" in note and repr(str(fallback)) in note
    assert note in capsys.readouterr().err
    for var in ("TMP", "TEMP", "TMPDIR"):
        assert Path(os.environ[var]).resolve() == fallback
    assert comgr_temp._unwritable_reason(os.environ["TMP"]) is None


def test_a_fallback_that_cannot_be_made_says_so_and_changes_nothing(
        temp_env, monkeypatch, capsys):
    (temp_env / "home").write_text("a file where the data folder should be")
    bad = temp_env / "gone"
    _set_temp(monkeypatch, bad)
    assert comgr_temp.ensure_usable_temp_folder() is None
    assert os.environ["TMP"] == str(bad)
    assert "fallback under the data folder cannot be used" in capsys.readouterr().err


def test_the_fallback_is_logged_where_a_runtime_is_loaded(temp_env, monkeypatch, caplog):
    _set_temp(monkeypatch, temp_env / "gone")
    comgr_temp.ensure_usable_temp_folder()
    with caplog.at_level("WARNING", logger="localm"):
        comgr_temp._log_fallback_note()
        comgr_temp._log_fallback_note()
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert "cannot be written to" in caplog.records[0].getMessage()


@pytest.mark.parametrize("kind", ["missing", "a_file"])
def test_importing_localm_with_a_bad_temp_folder_gives_every_child_a_good_one(tmp_path, kind):
    """The real start-up path: ``localm.config`` is imported in a fresh process whose
    TMP, TEMP and TMPDIR name a folder that cannot be used; the process and what it
    starts see a writable folder under the data folder."""
    bad = tmp_path / "gone"
    if kind == "a_file":
        bad.write_text("x")
    home = tmp_path / "home"
    env = {**os.environ, "LOCALM_HOME": str(home), "PYTHONPATH": str(_REPO),
           "TMP": str(bad), "TEMP": str(bad), "TMPDIR": str(bad)}
    code = ("import os, subprocess, sys, tempfile; import localm.config; "
            "child = subprocess.run([sys.executable, '-c', "
            "'import os; print(os.environ[\"TMP\"])'], capture_output=True, text=True); "
            "print(os.environ['TMP']); print(child.stdout.strip()); "
            "print(tempfile.gettempdir())")
    r = subprocess.run([sys.executable, "-P", "-c", code], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    fallback = (home / "tmp").resolve()
    lines = r.stdout.split("\n")
    assert [Path(p).resolve() for p in lines[:3]] == [fallback] * 3
    assert "cannot be written to" in r.stderr
    assert fallback.is_dir()


@pytest.mark.skipif(sys.platform != "win32", reason="a folder ACL that denies writing to its owner")
def test_a_folder_that_denies_writing_is_found_unusable_without_a_stall(tmp_path):
    """``tempfile.mkstemp`` retries such a folder thousands of times; the probe
    does a few exclusive creates and answers at once."""
    folder = tmp_path / "denied"
    folder.mkdir()
    user = os.environ["USERNAME"]
    subprocess.run(["icacls", str(folder), "/deny", f"{user}:(OI)(CI)(W,AD,WD)"],
                   check=True, capture_output=True)
    try:
        code = ("import sys; from localm import comgr_temp; "
                "print(comgr_temp._unwritable_reason(sys.argv[1]))")
        r = subprocess.run([sys.executable, "-P", "-c", code, str(folder)],
                           env={**os.environ, "PYTHONPATH": str(_REPO)},
                           capture_output=True, text=True, timeout=60)
    finally:
        subprocess.run(["icacls", str(folder), "/remove:d", user],
                       check=True, capture_output=True)
    assert r.returncode == 0, r.stderr
    assert "Permission denied" in r.stdout


def test_the_probe_leaves_no_file_in_a_usable_folder(tmp_path):
    assert comgr_temp._unwritable_reason(str(tmp_path)) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="delete-on-close is a Windows open flag")
def test_a_probe_file_goes_even_when_the_process_ends_before_it_closes_it(tmp_path):
    code = ("import os, sys; from localm import comgr_temp; "
            "os.open(os.path.join(sys.argv[1], '.localm-probe-killed'), comgr_temp._PROBE_FLAGS); "
            "os._exit(3)")
    r = subprocess.run([sys.executable, "-P", "-c", code, str(tmp_path)],
                       env={**os.environ, "PYTHONPATH": str(_REPO)},
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 3, r.stderr
    assert list(tmp_path.iterdir()) == []


def test_a_probe_file_that_stays_is_reported_on_stderr_and_in_the_log(
        temp_env, monkeypatch, capsys, caplog):
    seen = set()
    real = os.path.lexists

    def lexists(path):
        if os.path.basename(str(path)).startswith(".localm-probe-"):
            first = path not in seen
            seen.add(path)
            return not first
        return real(path)

    monkeypatch.setattr(comgr_temp.os.path, "lexists", lexists)
    monkeypatch.setattr(comgr_temp, "_pending_notes", [])
    assert comgr_temp._unwritable_reason(str(temp_env / "ok")) is None
    assert "is still there" in capsys.readouterr().err
    with caplog.at_level("WARNING", logger="localm"):
        comgr_temp._log_fallback_note()
    assert any("is still there" in r.getMessage() for r in caplog.records)
