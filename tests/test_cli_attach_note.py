# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm run` never loads the model in-process silently when it fails to attach
to a background server: it says why, or that none was found. --no-server stays
quiet."""

import os
import signal
import subprocess
import sys

import pytest

from localm.cli import _attach_fallback_note
from tests._thread_sleep import own_thread_only


@pytest.fixture
def fake_model(tmp_path, monkeypatch):
    """A registered model named ``fake-model`` whose file exists. Its file is
    no real GGUF, so an in-process load of it raises."""
    from unittest.mock import MagicMock

    from localm import model_manager as mm
    monkeypatch.setattr("localm.inference.engine.Engine", MagicMock(
        side_effect=RuntimeError("no in-process load in this test")))
    path = tmp_path / "fake-model.gguf"
    path.write_bytes(b"GGUF")
    mm.save_registry({"fake-model": {"path": str(path), "source": "local",
                                     "type": "llm"}})
    return "fake-model"


def _running_child():
    """A stand-in for the auto-started server process: still running."""
    from unittest.mock import MagicMock
    child = MagicMock()
    child.poll.return_value = None
    return child


def test_no_server_opt_out_is_silent():
    assert _attach_fallback_note(no_server=True, attach_error=None) is None
    # --no-server stays quiet even when attaching errored.
    assert _attach_fallback_note(no_server=True, attach_error=RuntimeError("x")) is None


def test_no_running_server_explains_fallback():
    note = _attach_fallback_note(no_server=False, attach_error=None)
    assert note is not None
    assert "this process" in note.lower()
    assert "localm serve" in note.lower()


def test_attach_error_is_surfaced():
    note = _attach_fallback_note(
        no_server=False, attach_error=RuntimeError("whoami timed out"))
    assert note is not None
    assert "could not attach" in note.lower()
    assert "whoami timed out" in note


def test_autostart_timeout_is_acknowledged():
    # After a background auto-start that timed out, the note acknowledges the
    # timeout.
    note = _attach_fallback_note(no_server=False, attach_error=None,
                                 autostart_attempted=True)
    assert note is not None
    low = note.lower()
    assert "background" in low            # acknowledges the auto-start
    assert "in time" in low               # names the timeout
    assert "this process" in low          # still explains the in-process fallback
    assert "no localm server is serving this directory" not in low   # no contradiction


def test_run_autostart_timeout_note(monkeypatch, fake_model):
    # Drives the real `run` command so run() enters the auto-start block and the
    # poll times out. Only the subprocess and server discovery are stubbed.

    from click.testing import CliRunner

    from localm.audit import SessionMode
    from localm.cli.chat import run

    monkeypatch.setattr("localm.instances.attach_target", lambda *a, **k: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: _running_child())
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)
    monkeypatch.setattr("localm.audit.effective_mode", lambda *a, **k: SessionMode.LOG)

    runner = CliRunner()
    result = runner.invoke(run, [fake_model, "-p", "hi"])
    # Collapse rich's line-wrapping into a single line.
    flat = " ".join(result.output.split()).lower()
    assert "starting one in the background" in flat          # auto-start was attempted
    assert "background server did not come up in time" in flat   # timeout acknowledged
    assert "no localm server is serving this directory" not in flat   # no contradiction


def test_chat_cli_sys_unbound_error(monkeypatch, fake_model):
    from click.testing import CliRunner
    from localm.cli.chat import run
    from unittest.mock import MagicMock, patch
    
    fake_target = {"base_url": "http://127.0.0.1:8642", "token": "tok"}
    mock_engine = MagicMock()
    
    with patch("localm.instances.attach_target", return_value=fake_target), \
         patch("localm.inference.http_engine.remote_model_status", return_value=("ready", fake_model)), \
         patch("localm.inference.http_engine.HttpEngine", return_value=mock_engine), \
         patch("localm.config.load_config", return_value={"max_tokens": 10, "temperature": 0.7, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1}), \
         patch("localm.audit.effective_mode", return_value=MagicMock()):
        
        runner = CliRunner()
        result = runner.invoke(run, [fake_model, "-p", "hello"])
        assert result.exit_code == 0


@pytest.mark.skipif(os.name == "nt", reason="the POSIX detached-server launch")
def test_run_autostart_gives_the_server_no_shared_stdio(monkeypatch, fake_model):

    from click.testing import CliRunner

    from localm.audit import SessionMode
    from localm.cli.chat import run

    seen = {}

    def fake_popen(cmd, **kw):
        seen.update(kw)
        return _running_child()

    monkeypatch.setattr("localm.instances.attach_target", lambda *a, **k: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)
    monkeypatch.setattr("localm.audit.effective_mode", lambda *a, **k: SessionMode.LOG)
    CliRunner().invoke(run, [fake_model, "-p", "hi"])
    assert seen["start_new_session"] is True
    for stream in ("stdin", "stdout", "stderr"):
        assert seen[stream] == subprocess.DEVNULL


@pytest.mark.skipif(os.name != "nt", reason="the Windows own-console server launch")
def test_run_autostart_gives_the_server_no_console_window_on_windows(monkeypatch,
                                                                    fake_model):

    from click.testing import CliRunner

    from localm.audit import SessionMode
    from localm.cli.chat import run

    seen = {}

    def fake_popen(cmd, **kw):
        seen["cmd"] = cmd
        seen.update(kw)
        return _running_child()

    monkeypatch.setenv("LOCALM_OWN_CONSOLE", "0")
    monkeypatch.setattr("localm.instances.attach_target", lambda *a, **k: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)
    monkeypatch.setattr("localm.audit.effective_mode", lambda *a, **k: SessionMode.LOG)
    CliRunner().invoke(run, [fake_model, "-p", "hi"])
    assert seen["creationflags"] == (subprocess.CREATE_NO_WINDOW
                                     | subprocess.CREATE_NEW_PROCESS_GROUP)
    assert seen["env"]["LOCALM_OWN_CONSOLE"] == "1"
    assert "start_new_session" not in seen
    assert seen["stdin"] is seen["stdout"] is seen["stderr"] is subprocess.DEVNULL
    assert os.environ["LOCALM_OWN_CONSOLE"] == "0"


@pytest.mark.skipif(os.name == "nt", reason="the POSIX detached-server launch")
def test_a_detached_server_does_not_hold_the_callers_pipe_open(tmp_path):
    pidfile = tmp_path / "pid"
    script = "; ".join([
        "import subprocess, sys",
        "from localm.cli.chat import _detached_stdio_kwargs",
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],"
        " **_detached_stdio_kwargs())",
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))",
        "print('reply')",
    ])
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE)
    try:
        out, _ = proc.communicate(timeout=30)
        assert out.strip() == b"reply"
    finally:
        proc.kill()
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


def _stub_autostart(monkeypatch, child=None):
    """Stub server discovery and the background start; returns the list of
    commands passed to Popen and the number of poll sleeps."""
    from localm.audit import SessionMode
    started: list = []
    sleeps: list = []

    def fake_popen(cmd, **kw):
        started.append(cmd)
        return child if child is not None else _running_child()

    monkeypatch.setattr("localm.instances.attach_target", lambda *a, **k: None)
    monkeypatch.setattr("localm.instances.resolve_root_dir", lambda *a, **k: ".")
    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr("time.sleep", own_thread_only(lambda *a, **k: sleeps.append(1)))
    monkeypatch.setattr("localm.audit.effective_mode", lambda *a, **k: SessionMode.LOG)
    return started, sleeps


def test_run_unknown_model_fails_before_any_server_start(monkeypatch):
    from click.testing import CliRunner

    from localm.cli.chat import run

    started, sleeps = _stub_autostart(monkeypatch)
    result = CliRunner().invoke(run, ["definitely-not-a-real-model-xyz", "-p", "hi"])
    flat = " ".join(result.output.split()).lower()
    assert result.exit_code == 1
    assert "model not found" in flat
    assert started == []
    assert sleeps == []
    assert "starting one in the background" not in flat
    assert "did not come up in time" not in flat


def test_run_autostart_stops_waiting_when_the_server_exits(monkeypatch, fake_model):
    from click.testing import CliRunner

    from localm.cli.chat import run

    child = _running_child()
    child.poll.return_value = 3
    started, sleeps = _stub_autostart(monkeypatch, child)
    result = CliRunner().invoke(run, [fake_model, "-p", "hi"])
    flat = " ".join(result.output.split()).lower()
    assert len(started) == 1
    assert len(sleeps) == 1
    assert "background server exited (code 3)" in flat
    assert "did not come up in time" not in flat


def test_exited_autostart_note():
    note = _attach_fallback_note(no_server=False, attach_error=None,
                                 autostart_attempted=True, autostart_exit=2)
    assert note is not None
    assert "exited (code 2)" in note
    assert "in time" not in note


def _register_shortcut_pull(tmp_path, shortcut: str, reg_name: str) -> str:
    """Register a file the way ``localm pull <shortcut>`` does: under
    *reg_name*, with the shortcut's repo as its source and its file name."""
    from localm import model_manager as mm
    repo, _sep, filename = mm.MODEL_SHORTCUTS[shortcut].partition(":")
    path = tmp_path / filename
    path.write_bytes(b"GGUF")
    mm.save_registry({reg_name: {"path": str(path), "source": f"hf:{repo}",
                                 "type": "llm"}})
    return reg_name


def test_a_pulled_shortcut_names_its_registered_model(tmp_path):
    from localm.model_manager.registry import operator_model_name
    name = _register_shortcut_pull(tmp_path, "llama3.2-1b",
                                   "Llama-3.2-1B-Instruct-Q4_K_M")
    assert operator_model_name("llama3.2-1b") == name
    assert operator_model_name(name) == name
    assert operator_model_name("llama3.2-3b") == "llama3.2-3b"
    assert operator_model_name("not-a-shortcut") == "not-a-shortcut"


def test_a_shortcut_pulled_under_another_name_still_resolves(tmp_path):
    from localm.model_manager.registry import operator_model_name
    _register_shortcut_pull(tmp_path, "llama3.2-1b", "my-llama")
    assert operator_model_name("llama3.2-1b") == "my-llama"


def test_a_shortcut_from_another_repo_does_not_resolve(tmp_path):
    from localm import model_manager as mm
    from localm.model_manager.registry import operator_model_name
    path = tmp_path / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    path.write_bytes(b"GGUF")
    mm.save_registry({"other": {"path": str(path), "source": "hf:someone/else",
                                "type": "llm"}})
    assert operator_model_name("llama3.2-1b") == "llama3.2-1b"


def test_run_with_a_pulled_shortcut_starts_the_registered_model(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    from click.testing import CliRunner

    from localm.cli.chat import run

    monkeypatch.setattr("localm.inference.engine.Engine", MagicMock(
        side_effect=RuntimeError("no in-process load in this test")))
    name = _register_shortcut_pull(tmp_path, "llama3.2-1b",
                                   "Llama-3.2-1B-Instruct-Q4_K_M")
    started, _sleeps = _stub_autostart(monkeypatch)
    result = CliRunner().invoke(run, ["llama3.2-1b", "-p", "hi"])
    flat = " ".join(result.output.split())
    assert "model not found" not in flat.lower()
    assert f"llama3.2-1b is the shortcut for the registered model {name}" in flat
    assert len(started) == 1
    assert started[0][-1] == name


import pytest as _pytest_for_listener  # noqa: E402

@_pytest_for_listener.fixture(autouse=True)
def _the_stubbed_instance_listener_is_ours(monkeypatch):
    """The instance these tests fake has no listening socket; the attach
    drops an instance whose listener this OS user does not run."""
    monkeypatch.setattr("localm.peer_routing.peer_listener_is_ours",
                        lambda host, port: True)
