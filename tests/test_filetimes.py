# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm.filetimes``: ``os.utime`` that lets other threads run on Windows."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from localm import filetimes

windows = pytest.mark.skipif(sys.platform != "win32", reason="os.utime holds the lock on Windows only")
ROOT = Path(filetimes.__file__).parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _outcome(call, path, *args, **kwargs):
    """The times *call* gives the file at *path*, or what it raised."""
    try:
        assert call(path, *args, **kwargs) is None
        st = os.stat(path)
        return st.st_atime_ns, st.st_mtime_ns
    except Exception as e:  # noqa: BLE001 - compared below
        return type(e), str(e), getattr(e, "errno", None), getattr(e, "winerror", None), getattr(e, "filename", None)


def _same(path, *args, **kwargs):
    assert _outcome(filetimes.utime, path, *args, **kwargs) == \
        _outcome(filetimes._original, path, *args, **kwargs), (path, args, kwargs)


@pytest.fixture
def file(tmp_path):
    p = tmp_path / "a file \u00e4.txt"
    p.write_text("x")
    return p


def test_the_times_are_those_os_utime_sets(file):
    rng = random.Random(1)
    seconds = [0, 1, -1, 0.0, -1.5, 1.9999999999, 1797941378.123456789, 4e10, -11644473600,
               -11644473601, 2 ** 40, 2 ** 70, float("nan"), float("inf"), True, "x", None]
    for value in seconds + [rng.uniform(-1e9, 3e9) for _ in range(300)]:
        _same(file, (value, 1))
        _same(file, (2, value))
    for value in (0, 1, -1, -100, -101, 99, 100, 1797941378123456789, 2 ** 80, 1.5, True):
        _same(file, ns=(5, value))


def test_arguments_os_utime_refuses_are_refused_alike(file):
    _same(file, (1, 2), ns=(1, 2))
    _same(file, ns=None)
    _same(file, [1, 2])
    _same(file, (1,))
    if sys.platform == "win32":
        _same(file, follow_symlinks=False)
        _same(file, dir_fd=3)


def test_every_kind_of_path(file, tmp_path):
    for path in (file, str(file), os.fsencode(file), tmp_path):
        _same(path, (10, 20))
    for path in (tmp_path / "none", os.fsencode(tmp_path / "none"), str(tmp_path / "no" / "x"), "a\0b", None):
        _same(path, (10, 20))
        _same(path)


def test_without_times_it_is_now(file):
    os.utime(file, (1, 1))
    before = time.time()
    filetimes.utime(file)
    assert before - 1 <= file.stat().st_mtime <= time.time() + 1


def test_an_open_file_gets_its_time(file):
    with open(file, "rb"):
        _same(file, (10, 20))
    assert file.stat().st_mtime == 20


@windows
def test_the_audit_event_is_the_one_of_os_utime(tmp_path):
    code = (
        "import os, sys\n"
        "from localm import filetimes\n"
        "seen = []\n"
        "sys.addaudithook(lambda e, a: seen.append(a) if e == 'os.utime' else None)\n"
        "for call in (filetimes._original, filetimes.utime):\n"
        "    call(sys.argv[1]); call(sys.argv[1], (1, 2)); call(sys.argv[1], ns=(3, 4))\n"
        "print(len(seen), seen[:3] == seen[3:])\n")
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True,
                         timeout=60, cwd=ROOT.parent, creationflags=NO_WINDOW)
    assert out.stdout.split() == ["6", "True"], out.stdout + out.stderr


@windows
def test_other_threads_run_while_windows_works_on_the_times(file, monkeypatch):
    """``SetFileTime`` stands still for a second: a native ``Sleep`` of the very DLL
    object the module calls."""
    real = filetimes._load_kernel32()
    sleep = real["Sleep"]
    sleep.argtypes, sleep.restype = [filetimes.ctypes.c_uint32], None

    class Slow:
        CreateFileW, CloseHandle = real.CreateFileW, real.CloseHandle
        GetSystemTimeAsFileTime = real.GetSystemTimeAsFileTime

        @staticmethod
        def SetFileTime(*_args):
            sleep(1000)
            return 1

    monkeypatch.setattr(filetimes, "_kernel32", Slow)
    ticks, stop = [], threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.01)

    other = threading.Thread(target=tick)
    other.start()
    try:
        while not ticks:
            time.sleep(0.001)
        started = time.perf_counter()
        filetimes.utime(file)
        took = time.perf_counter() - started
    finally:
        stop.set()
        other.join()
    longest = max(b - a for a, b in zip(ticks, ticks[1:], strict=False))
    assert took >= 0.9
    assert longest < 0.5, f"another thread stood still for {longest:.2f} s"


@pytest.fixture
def restored(monkeypatch):
    monkeypatch.setattr(os, "utime", filetimes._original)


@windows
def test_the_standard_library_uses_it_once_installed(restored, file, tmp_path, monkeypatch):
    assert filetimes.install() and filetimes.install()
    assert os.utime is filetimes.utime
    calls = []
    opened = filetimes._load_kernel32()

    class Counting:
        CreateFileW, CloseHandle = opened.CreateFileW, opened.CloseHandle
        GetSystemTimeAsFileTime = opened.GetSystemTimeAsFileTime

        @staticmethod
        def SetFileTime(*args):
            calls.append(1)
            return opened.SetFileTime(*args)

    monkeypatch.setattr(filetimes, "_kernel32", Counting)
    os.utime(file, (100, 200))
    assert len(calls) == 1
    other = tmp_path / "other"
    other.write_text("y")
    shutil.copystat(file, other)
    assert other.stat().st_mtime == 200 and len(calls) == 2
    other.touch()
    assert len(calls) == 3
    folder = tmp_path / "folder"
    folder.mkdir()
    shutil.copytree(folder, tmp_path / "tree")
    assert len(calls) == 4


@pytest.mark.skipif(os.name == "nt", reason="os.utime is replaced on Windows")
@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_off_windows_nothing_is_installed(restored, monkeypatch, file, platform):
    monkeypatch.setattr(filetimes.sys, "platform", platform)
    assert filetimes.install() is False
    assert os.utime is filetimes._original
    filetimes.utime(file, (10, 20))
    assert file.stat().st_mtime == 20


@windows
def test_a_localm_process_installs_it_at_its_start(restored):
    from localm import _mp_spawn
    _mp_spawn.prepare_localm_process("test")
    assert os.utime is filetimes.utime


def test_the_update_program_takes_it_along_and_installs_it(tmp_path):
    from localm.update_mechanism import shared
    run = shared.copy_applier(ROOT, tmp_path / "applier")
    assert (run.parent / "filetimes.py").is_file()
    code = ("import os, runpy, sys\n"
            "sys.argv = [sys.argv[1], 'restore', sys.argv[2]]\n"
            "try: runpy.run_path(sys.argv[0], run_name='__main__')\n"
            "except SystemExit: pass\n"
            "print(os.utime.__module__)\n")
    (tmp_path / "root").mkdir()
    out = subprocess.run([sys.executable, "-I", "-S", "-c", code, str(run), str(tmp_path / "root")],
                         capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    expected = "_localm_update_mechanism_filetimes" if sys.platform == "win32" else "posix"
    assert out.stdout.split()[-1:] == [expected], out.stdout + out.stderr
