# SPDX-License-Identifier: AGPL-3.0-or-later
"""What is read of the system's crash record on Linux, and the trace of the two workers
that take ``debuglog.arm_child_crash_trace``."""

import functools
import os
import signal
import subprocess
import time
from types import SimpleNamespace

import pytest

from localm import bugreport, debuglog
from localm.bugreport import coredump, crash_recovery

#: Output of ``coredumpctl info`` of systemd 259 for a Python that aborted in a library.
_INFO = """
           PID: 4242 (python3)
        Signal: 6 (ABRT)
     Timestamp: Wed 2026-12-23 05:05:15 UTC (931ms ago)
    Executable: /home/someone/localm/.venv/bin/python3.14
  Size on Disk: 816.7K
       Package: python3.14/3.14.4-1ubuntu0.2
  Command Line: python3 -m localm --secret
      Hostname: a-computer
       Message: Process 4242 (python3) of user 1002 dumped core.
                
                Module linux-vdso.so.1 from deb linux-azure-7.0.0-1024.25.amd64
                Module libgcc_s.so.1 from deb gcc-16-16-20260322-1ubuntu1.1.amd64v3
                Module libffi.so.8 from deb libffi-3.5.2-4.amd64
                Module _ctypes.cpython-314-x86_64-linux-gnu.so from deb python3.14-3.14.4-1ubuntu0.2.amd64
                Module libexpat.so.1 from deb expat-2.7.4-1ubuntu0.5.amd64v3
                Module libz.so.1 from deb zlib-1:1.3.dfsg+really1.3.1-1ubuntu3.2.amd64
                Module python3.14 from deb python3.14-3.14.4-1ubuntu0.2.amd64
                Stack trace of thread 4242:
                #0  0x00007fd4232ae20c pthread_kill (libc.so.6 + 0xae20c)
                #1  0x00007fd423247c9e raise (libc.so.6 + 0x47c9e)
                #2  0x00007fd423247dd0 n/a (libc.so.6 + 0x47dd0)
                #3  0x00007fd423247f9b kill (libc.so.6 + 0x47f9b)
                #4  0x00000000007085e4 n/a (python3.14 + 0x3085e4)
                #5  0x00000000005364c3 PyObject_Vectorcall (python3.14 + 0x1364c3)
                #6  0x0000000000551898 _PyEval_EvalFrameDefault (python3.14 + 0x151898)
                #7  0x0000000000548bc6 PyEval_EvalCode (python3.14 + 0x148bc6)
                #8  0x00000000006c9731 n/a (python3.14 + 0x2c9731)
                #9  0x00000000006c62d1 n/a (python3.14 + 0x2c62d1)
                #10 0x00000000006c597b n/a (python3.14 + 0x2c597b)
                #11 0x00000000006c5449 n/a (python3.14 + 0x2c5449)
                #12 0x00000000006c2e59 Py_RunMain (python3.14 + 0x2c2e59)
                #13 0x00000000006746c5 Py_BytesMain (python3.14 + 0x2746c5)
                #14 0x00007fd42322a8c1 n/a (libc.so.6 + 0x2a8c1)
                #15 0x00007fd42322a9d8 __libc_start_main (libc.so.6 + 0x2a9d8)
                #16 0x0000000000673a95 _start (python3.14 + 0x273a95)
                
                Stack trace of thread 4243:
                #0  0x00007fd4232b4852 n/a (libc.so.6 + 0xb4852)
                #1  0x00007fd4232a83bc n/a (libc.so.6 + 0xa83bc)
                #2  0x00007fd4232f7d42 clock_nanosleep (libc.so.6 + 0xf7d42)
                #3  0x00000000006f2a48 n/a (python3.14 + 0x2f2a48)
                #4  0x0000000000553861 _PyEval_EvalFrameDefault (python3.14 + 0x153861)
                #5  0x000000000058de24 n/a (python3.14 + 0x18de24)
                #6  0x00000000005eeaca n/a (python3.14 + 0x1eeaca)
                #7  0x000000000070df33 n/a (python3.14 + 0x30df33)
                #8  0x00000000005364c3 PyObject_Vectorcall (python3.14 + 0x1364c3)
                #9  0x0000000000551898 _PyEval_EvalFrameDefault (python3.14 + 0x151898)
                #10 0x000000000058de24 n/a (python3.14 + 0x18de24)
                #11 0x00000000005eeaca n/a (python3.14 + 0x1eeaca)
                #12 0x000000000070c2e5 n/a (python3.14 + 0x30c2e5)
                #13 0x0000000000678c1c n/a (python3.14 + 0x278c1c)
                #14 0x00007fd4232abf2b n/a (libc.so.6 + 0xabf2b)
                #15 0x00007fd42333f65c n/a (libc.so.6 + 0x13f65c)
"""


@pytest.fixture
def linux(monkeypatch, tmp_path):
    """A Linux with a ``coredumpctl`` that gives ``said.answers`` one after the other."""
    said = SimpleNamespace(answers=[], asked=[])

    def run(args, **kw):
        said.asked.append((args, kw))
        answer = said.answers.pop(0) if len(said.answers) > 1 else said.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(stdout=answer.encode("utf-8"))

    monkeypatch.setattr(coredump, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(coredump, "shutil", SimpleNamespace(which=lambda name: "/usr/bin/" + name))
    monkeypatch.setattr(coredump, "subprocess", SimpleNamespace(
        run=run, DEVNULL=None, PIPE=None, STDOUT=None, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(coredump, "os", SimpleNamespace(
        environ={}, getpid=os.getpid, path=SimpleNamespace(exists=lambda path: False)))
    return said


def test_only_the_crashed_thread_s_levels_are_taken():
    levels, reason = coredump.parse_info(_INFO)
    assert reason == "" and len(levels) == 17
    assert levels[0] == "#0 pthread_kill (libc.so.6 + 0xae20c)"
    assert levels[2] == "#2 n/a (libc.so.6 + 0x47dd0)"
    assert levels[-1] == "#16 _start (python3.14 + 0x273a95)"
    taken = "\n".join(levels)
    assert not any(word in taken for word in ("secret", "a-computer", "someone", "clock_nanosleep"))


def test_a_long_stack_and_a_library_with_its_folder():
    text = "Stack trace of thread 1:\n" + "\n".join(
        f"  #{n}  0x00007f0000000000 f(int, char const*) (/home/someone/lib/libggml.so + 0x{n:x})"
        for n in range(60))
    levels, _reason = coredump.parse_info(text)
    assert len(levels) == 40
    assert levels[3] == "#3 f(int, char const*) (libggml.so + 0x3)"


@pytest.mark.parametrize("text, words", [
    ("No match found.\n", "no crash record"),
    ("No journal files were opened due to insufficient permissions.\n", "no crash record"),
    ("        Signal: 11 (SEGV)\n       Message: Process 1 (python) of user 1000 terminated "
     "abnormally without generating a coredump.\n", "kept no crash file"),
    ("        Signal: 11 (SEGV)\n       Message: Process 1 (python) of user 1000 dumped core.\n",
     "holds no stack"),
])
def test_why_there_is_no_stack(monkeypatch, text, words):
    monkeypatch.setattr(coredump.os.path, "exists", lambda path: False)
    assert coredump.parse_info(text)[0] == []
    assert words in coredump.parse_info(text)[1]


def test_the_question_names_process_and_time_and_waits_only_so_long(linux):
    linux.answers = [_INFO]
    assert len(coredump.crashed_thread(4242, 1000.7, 2000.2, timeout=3.0)[0]) == 17
    args, kw = linux.asked[0]
    assert args == ["/usr/bin/coredumpctl", "info", "-1", "4242", "--no-pager", "-q",
                    "--since", "@1000", "--until", "@2001"]
    assert kw["timeout"] == 3.0 and kw["env"]["LC_ALL"] == "C"
    linux.answers = [subprocess.TimeoutExpired("coredumpctl", 3.0)]
    assert coredump.crashed_thread(4242, 1.0) == ([], "coredumpctl did not answer within 3 s")
    linux.answers = [PermissionError()]
    assert coredump.crashed_thread(4242, 1.0) == (
        [], "coredumpctl could not be asked (PermissionError)")


def test_systems_without_the_record(linux, monkeypatch):
    monkeypatch.setattr(coredump.shutil, "which", lambda name: None)
    assert "no coredumpctl" in coredump.crashed_thread(1, 1.0)[1]
    monkeypatch.setattr(coredump.sys, "platform", "darwin")
    assert "does not read" in coredump.crashed_thread(1, 1.0)[1]
    monkeypatch.setattr(coredump.sys, "platform", "win32")
    assert coredump.crashed_thread(1, 1.0) == ([], "")
    assert linux.asked == []


def _logged(caplog, words, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(words in r.getMessage() for r in caplog.records):
            return "\n".join(r.getMessage() for r in caplog.records)
        time.sleep(0.01)
    raise AssertionError([r.getMessage() for r in caplog.records])


def test_a_worker_s_record_is_asked_for_until_it_is_there(linux, monkeypatch, caplog):
    monkeypatch.setattr(coredump, "_ASK_AGAIN_S", (0.0, 0.01, 0.01))
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: True)
    linux.answers = ["No match found.", "No match found.", _INFO]
    with caplog.at_level("INFO", logger="localm"):
        coredump.log_worker_crash("gguf worker", SimpleNamespace(pid=4242, exitcode=-signal.SIGABRT))
        text = _logged(caplog, "#16 _start")
    assert len(linux.asked) == 3
    assert text.count("gguf worker: the crashed thread, recorded by the system:") == 2
    assert text.index("#0 pthread_kill") < text.index("#15 ")


def test_a_worker_s_missing_record_is_named_once(linux, monkeypatch, caplog):
    monkeypatch.setattr(coredump, "_ASK_AGAIN_S", (0.0, 0.01, 0.01))
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: True)
    linux.answers = ["No match found."]
    with caplog.at_level("INFO", logger="localm"):
        coredump.log_worker_crash("gguf worker", SimpleNamespace(pid=4242, exitcode=-signal.SIGABRT))
        text = _logged(caplog, "no crash record")
    assert len(linux.asked) == 3 and text.count("gguf worker:") == 1


@pytest.mark.parametrize("code, allowed", [
    (None, True), (0, True), (1, True), (-9, True), (-15, True), (-signal.SIGABRT, False)])
def test_no_question_without_a_crash_or_in_privacy_mode(linux, monkeypatch, code, allowed):
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: allowed)
    monkeypatch.setattr(coredump.threading, "Thread", lambda **k: pytest.fail("asked"))
    coredump.log_worker_crash("gguf worker", SimpleNamespace(pid=4242, exitcode=code))


def test_the_server_s_report_shows_the_stack_or_why_not(monkeypatch):
    for answer, words in (((["#0 f (libx.so + 0x1)"], ""), "```\n#0 f (libx.so + 0x1)\n```"),
                          (([], "a reason"), "(not collected: a reason)")):
        monkeypatch.setattr(coredump, "crashed_thread", lambda pid, since, a=answer: a)
        monkeypatch.setattr("localm.bugreport.winevent.faulting_module", lambda *a: (None, ""))
        ctx: dict = {"prior_run": {}}
        crash_recovery._native_fault_facts(
            ctx, pid=1, started=1.0, trace="Fatal Python error: Segmentation fault", exit_code=None)
        text = bugreport.build_report(summary="s", reason="r", context=ctx)
        assert "## Crashed thread (recorded by the system)\n" + words in text


def test_every_worker_asks_for_the_record():
    import inspect

    from localm import voice
    from localm.inference import _embedder_runner, _speech_runner
    from localm.inference.backends import _hf_runner
    from localm.inference.backends.llamacpp import _runner
    from localm.media.acestep_v1 import runner as music
    from localm.media.sdcpp import runner as images
    for module in (voice, _embedder_runner, _speech_runner, _hf_runner, _runner, music, images):
        assert "log_worker_crash(" in inspect.getsource(module), module.__name__


# -- a real fault in the two workers ----------------------------------------- #

@pytest.fixture
def diagnostics(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(debuglog, "logs_dir", lambda: tmp_path / "logs")
    return tmp_path / "logs"


def test_a_fault_in_the_music_worker_leaves_its_trace_in_the_log(
        diagnostics, monkeypatch, tmp_path, caplog):
    pytest.importorskip("numpy")
    from localm.media.acestep_v1 import V1Error, runner
    from tests._acestep_v1_fake_job import fake_job
    monkeypatch.setattr(runner, "check_dependencies", lambda *a, **k: None)
    music = runner.V1Runner(worker_job=functools.partial(fake_job, "fault"))
    request = {"tags": "lofi", "lyrics": "", "duration": 10, "seed": 1,
               "options": {"steps": 8, "guidance": 5.0}}
    with caplog.at_level("ERROR", logger="localm"), pytest.raises(V1Error, match="crashed"):
        music.generate("m.safetensors", request, str(tmp_path / "x.wav"))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "ACE-Step v1 worker native fault trace:" in text and "in fake_job" in text
    assert list(diagnostics.glob("crash_*")) == []


def test_a_fault_in_the_speech_to_text_worker_leaves_its_trace_in_the_log(
        diagnostics, monkeypatch, caplog):
    from localm import voice
    monkeypatch.setenv(voice._FAULT_ENV, "abort")
    with voice._mgr_lock:
        voice._kill_worker()
    with caplog.at_level("ERROR", logger="localm"), pytest.raises(voice.VoiceError) as failed:
        voice._run_in_worker(b"x", "tiny", None, 60)
    assert failed.value.code == "crash"
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "speech-to-text worker native fault trace:" in text and "in _simulate_fault" in text
    assert list(diagnostics.glob("crash_*")) == []


def _trace_file(folder, name):
    """Waits until the started worker has made its trace file."""
    end = time.monotonic() + 60
    while not list(folder.glob(name)):
        assert time.monotonic() < end, "the worker made no trace file"
        time.sleep(0.05)


@pytest.mark.parametrize("busy", [False, True])
def test_a_stop_ends_the_speech_to_text_worker_and_its_trace_file(diagnostics, busy):
    from localm import voice
    with voice._mgr_lock:
        voice._kill_worker()
        voice._spawn_worker()
        proc = voice._proc
    _trace_file(diagnostics, "crash_stt-worker_*")
    if busy:
        voice._mgr_lock.acquire()
    try:
        voice.release_for_exit()
    finally:
        if busy:
            voice._mgr_lock.release()
    assert not proc.is_alive() and list(diagnostics.glob("crash_*")) == []


def test_a_stop_ends_the_music_worker_and_its_trace_file(diagnostics, monkeypatch):
    from localm.media.acestep_v1 import shared
    shared.runner._spawn()
    proc = shared.runner._proc
    _trace_file(diagnostics, "crash_acestep-v1-worker_*")
    shared.release_for_exit()
    assert not proc.is_alive() and list(diagnostics.glob("crash_*")) == []


def test_the_server_s_stop_releases_both_workers():
    import inspect

    from localm.inference import http_server
    source = inspect.getsource(http_server)
    assert '("localm.voice", "localm.media.acestep_v1.shared")' in source


def test_privacy_mode_asks_for_no_worker_trace(monkeypatch):
    monkeypatch.setattr(bugreport, "_diagnostics_allowed", lambda: False)
    assert coredump.worker_crash_trace_path("stt-worker") is None
