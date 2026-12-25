# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a ComfyUI started by LocaLM prints is in no file that stays in privacy mode, and
LocaLM still reads it: for the reason of a failed start and for skipped adapters."""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pytest

from localm.audit import request_privacy
from localm.config import home_dir
from localm.media import comfy_client as cc

URL = "http://127.0.0.1:18931"
LINE = "lora key not loaded: SECRET"


def _named() -> list:
    return sorted(p.name for p in home_dir().glob("comfy-launch-*"))


def _until(check, what: str):
    deadline = time.monotonic() + 60
    while not (found := check()):
        assert time.monotonic() < deadline, what
        time.sleep(0.05)
    return found


@pytest.fixture
def program(tmp_path, monkeypatch):
    """Starts a program in ComfyUI's place, itself started by a program: it prints a line,
    then one more each time ``next()`` is called."""
    home_dir().mkdir(parents=True, exist_ok=True)
    up, go, script = tmp_path / "up", tmp_path / "go", tmp_path / "main.py"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "if len(sys.argv) == 1:\n"
        "    sys.exit(subprocess.call([sys.executable, __file__, 'inner']))\n"
        f"up, go = pathlib.Path({str(up)!r}), pathlib.Path({str(go)!r})\n"
        "print('SECRET first', flush=True)\n"
        "up.touch()\n"
        "while True:\n"
        "    if go.exists():\n"
        f"        print({LINE!r}, flush=True)\n"
        "        go.unlink()\n"
        "    time.sleep(0.05)\n", encoding="utf-8")
    monkeypatch.setattr(cc, "_comfy_alive", lambda *a, **k: up.exists())
    monkeypatch.setattr(cc, "comfy_port_holder", lambda _url: None)
    monkeypatch.setattr(cc, "interrupt_comfy", lambda _url: True)
    monkeypatch.setattr(cc, "free_comfy_vram", lambda _url: True)

    class Program:
        def start(self):
            ok, said = cc.ensure_comfy(URL, launch_cmd=f'"{sys.executable}" "{script}"',
                                       workdir=str(tmp_path))
            assert ok, said

        def next(self):
            go.touch()
            _until(lambda: not go.exists(), "the program printed nothing")
    yield Program()
    cc.stop_comfy(URL)
    cc.mark_comfy_dead(URL)


def _mode(monkeypatch, mode: str) -> None:
    monkeypatch.setenv("LOCALM_MODE", mode)


def test_a_private_start_leaves_no_file_and_the_output_is_still_read(program, monkeypatch):
    _mode(monkeypatch, "privacy")
    log = cc.comfy_launch_log_path(URL)
    log.write_text("SECRET of an earlier start", encoding="utf-8")
    log.with_name(log.name + ".prev").write_text("SECRET before that", encoding="utf-8")
    cc.comfy_launch_log_path(URL + "1").write_text("SECRET of another address", encoding="utf-8")

    program.start()
    assert _named() == []
    tail = cc.comfy_console_tail_start(URL)
    program.next()
    checked, said = cc.comfy_console_warnings_since(URL, tail)
    assert checked and len(said) == 1
    assert "SECRET first" in cc._launch_log_tail(URL) and _named() == []

    assert cc.stop_comfy(URL)[0] and URL not in cc._nameless_logs
    assert _named() == []


def test_the_first_private_picture_takes_the_file_of_a_running_comfyui_away(
        program, monkeypatch):
    _mode(monkeypatch, "log")
    program.start()
    assert len(_named()) == 1 and "SECRET first" in cc.comfy_launch_log_path(URL).read_text("utf-8")
    assert cc.comfy_console_tail_start(URL) and len(_named()) == 1
    assert _named()[0] in cc.launch_log_hint(URL)
    other = cc.comfy_launch_log_path(URL + "1")
    other.write_text("of work that is not private", encoding="utf-8")

    with request_privacy():
        tail = cc.comfy_console_tail_start(URL)
    assert _named() == [other.name] and cc.launch_log_hint(URL) == ""
    program.next()
    assert cc.comfy_console_warnings_since(URL, tail)[0] and _named() == [other.name]


@pytest.mark.parametrize("private", [True, False])
def test_a_picture_of_a_private_coder_session_is_private_work(tmp_path, monkeypatch, private):
    from types import SimpleNamespace

    from localm.audit import request_is_privacy
    from localm.plugins.coder.tools import media
    seen = []

    def generate_media(*_args, **_kwargs):
        seen.append(request_is_privacy())
        return False, "no picture", None
    monkeypatch.setattr("localm.plugins.lookup.plugin_api",
                        lambda *_a: SimpleNamespace(generate_media=generate_media))
    media.tool_generate_image(tmp_path, "a cat", "cat.png", _privacy=private)
    assert seen == [private]


def test_a_failed_private_start_says_why_and_leaves_no_file(tmp_path, monkeypatch):
    _mode(monkeypatch, "privacy")
    home_dir().mkdir(parents=True, exist_ok=True)
    script = tmp_path / "main.py"
    script.write_text("import sys\nprint('no module named torch', flush=True)\nsys.exit(3)\n",
                      encoding="utf-8")
    monkeypatch.setattr(cc, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(cc, "comfy_port_holder", lambda _url: None)
    ok, said = cc.ensure_comfy(URL, launch_cmd=f'"{sys.executable}" "{script}"',
                               workdir=str(tmp_path))
    assert not ok and "code 3" in said and "no module named torch" in said
    assert _named() == [] and URL not in cc._nameless_logs


def test_a_file_that_keeps_its_name_gets_nothing(program, monkeypatch, caplog):
    _mode(monkeypatch, "privacy")
    real = Path.unlink

    def held(self, *args, **kwargs):
        if self.name.startswith("comfy-launch-") and self.suffix == ".log":
            raise PermissionError(13, "in use")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", held)
    with caplog.at_level(logging.WARNING, logger="localm"):
        program.start()
    program.next()
    assert cc.comfy_launch_log_path(URL).read_bytes() == b""
    assert "ComfyUI's output could not be deleted" in caplog.text


def test_keep_diagnostics_keeps_the_file(program, monkeypatch):
    _mode(monkeypatch, "privacy")
    monkeypatch.setenv("LOCALM_KEEP_DIAGNOSTICS", "1")
    program.start()
    assert cc.comfy_console_tail_start(URL) and len(_named()) == 1
