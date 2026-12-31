# SPDX-License-Identifier: AGPL-3.0-or-later
"""A refused ``ensure_comfy`` names its reason, and the jobs of the three pages pass it on."""
import copy
import json
import os
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localm.media import comfy_client, comfy_launch_record
from tests.test_media_paths import _media_app

URL = "http://127.0.0.1:18188"


@pytest.fixture(autouse=True)
def _nothing_runs(request, monkeypatch, tmp_path):
    """No ComfyUI answers, nothing is configured, and LocaLM has none of its own. The test of the
    pages' jobs has an app of its own instead."""
    if "plugin" in request.fixturenames:
        return
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")   # the output file has a name, a sign of the start
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    monkeypatch.setattr("localm.media.managed_comfy.is_managed_comfy_installed", lambda: False)
    monkeypatch.setattr(comfy_client, "comfy_launch_log_path", lambda url: tmp_path / "launch.log")


def _script(folder, *lines):
    path = folder / ("launch-comfyui.bat" if os.name == "nt" else "launch-comfyui.sh")
    path.write_text("\n".join(["@echo off" if os.name == "nt" else "#!/bin/sh", *lines]) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_nothing_to_start_names_the_folder_and_the_files_looked_for(tmp_path):
    ok, said = comfy_client.ensure_comfy(URL)
    assert not ok and said.facts["reason"] == "noStart" and "folder" not in said.facts
    assert _script(tmp_path).name in said.facts["starters"] and said.startswith("ComfyUI is not reachable at")
    (tmp_path / "empty").mkdir()
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path / "empty"))
    assert said.facts["folder"] == str(tmp_path / "empty")


def test_a_start_file_that_ends_with_an_error_names_its_code_and_output(tmp_path):
    _script(tmp_path, "echo no module named torchsde", "exit 3")
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path))
    assert not ok and said.facts == {"reason": "ended", "api_url": URL, "code": 3, "detail": "no module named torchsde"}


def _stop_from_another_process():
    code = "from localm.media import comfy_client; print(comfy_client.stop_recorded_comfy())"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "Stopped the ComfyUI" in done.stdout, done.stdout + done.stderr


def test_a_start_that_dies_while_localm_waits_is_told_at_once(tmp_path):
    _script(tmp_path, "echo loading torch", "ping -n 4 127.0.0.1 >nul" if os.name == "nt" else "sleep 3",
            "echo no module named torchsde", "exit 3")
    began = time.monotonic()
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path), wait_seconds=120)
    assert not ok and said.facts["reason"] == "ended" and said.facts["code"] == 3
    assert said.facts["detail"].splitlines() == ["loading torch", "no module named torchsde"]
    assert 2 < time.monotonic() - began < 60
    assert URL not in comfy_client._spawned_procs
    assert not comfy_launch_record.record_path(URL).exists()


@pytest.mark.parametrize("stop", [lambda: comfy_client.stop_comfy(URL), _stop_from_another_process])
def test_a_start_that_localm_stops_is_not_told_as_an_error(tmp_path, stop):
    _script(tmp_path, "ping -n 90 127.0.0.1 >nul" if os.name == "nt" else "sleep 89")

    def when_started():
        while not comfy_launch_record.record_path(URL).exists():
            time.sleep(0.1)
        time.sleep(1)
        stop()

    stopper = threading.Thread(target=when_started, daemon=True)
    stopper.start()
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path), wait_seconds=60)
    stopper.join(30)
    assert not ok and said.facts == {"reason": "stopped", "api_url": URL}


def test_a_start_file_that_leaves_comfyui_running_is_waited_for(tmp_path, monkeypatch):
    leave = 'start "" /b ping -n 7 127.0.0.1 >nul' if os.name == "nt" else "sleep 6 &"
    _script(tmp_path, leave, "exit 3")
    looks = []

    def answers_later(*a, **k):
        if (tmp_path / "launch.log").exists():
            looks.append(time.monotonic())
        return bool(looks) and looks[-1] - looks[0] > 3

    monkeypatch.setattr(comfy_client, "_comfy_alive", answers_later)
    assert comfy_client.ensure_comfy(URL, workdir=str(tmp_path)) == (True, "ComfyUI is up.")
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    comfy_client.mark_comfy_dead(URL)
    began = time.monotonic()
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path), wait_seconds=60)
    assert not ok and said.facts["reason"] == "ended" and 4 < time.monotonic() - began < 40


def test_localms_own_comfyui_is_told_from_the_persons(tmp_path, monkeypatch):
    from localm.media import managed_comfy
    script = _script(tmp_path, "exit 3")
    monkeypatch.setattr(managed_comfy, "is_managed_comfy_installed", lambda: True)
    monkeypatch.setattr(managed_comfy, "managed_comfy_workdir", lambda *a: str(tmp_path))
    monkeypatch.setattr(managed_comfy, "managed_comfy_launch_cmd", lambda *a: f'"{script}"')
    for cfg in ({}, {"comfy_disable_auto_launch": True}):
        monkeypatch.setattr("localm.config.load_config", lambda cfg=cfg: cfg)
        assert comfy_client.ensure_comfy(URL)[1].facts == {"reason": "ended", "api_url": URL, "code": 3, "own": True}
    monkeypatch.setattr(managed_comfy, "managed_comfy_launch_cmd", lambda *a: f'"{tmp_path / "gone" / "python"}" main.py')
    said = comfy_client.ensure_comfy(URL)[1]
    assert said.facts["reason"] == "cannotStart" and said.facts["own"] is True


def test_a_command_that_cannot_run_is_named(tmp_path):
    ok, said = comfy_client.ensure_comfy(URL, launch_cmd=f'"{tmp_path / "gone" / "python"}" main.py')
    assert not ok and said.facts["reason"] == "cannotStart" and "main.py" in said.facts["command"] and said.facts["detail"]
    assert "own" not in said.facts


def test_no_answer_in_time_and_an_address_that_leads_elsewhere(tmp_path, monkeypatch):
    _script(tmp_path, "echo starting")

    def launch():
        return comfy_client._launch_and_wait(URL, None, str(tmp_path), 30, lambda text: None, already_spent=60)

    ok, said = launch()
    assert not ok and said.facts == {"reason": "tooSlow", "api_url": URL, "seconds": 1, "detail": "starting"}
    monkeypatch.setitem(comfy_client._last_redirect, URL, "to /login")
    assert launch()[1].facts["reason"] == "redirect"
    assert comfy_client.ensure_comfy(URL)[1].facts == {"reason": "redirect", "api_url": URL}


def test_a_port_that_stays_taken_names_who_holds_it(monkeypatch):
    monkeypatch.setattr(comfy_client, "_wait_for_port_release", lambda url: False)
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda url: {"port": 18188, "pid": 4711, "name": "python.exe"})
    ok, said = comfy_client._stop_own_comfy_for_relaunch(URL)
    assert not ok and said.facts == {"reason": "held", "api_url": URL, "holder": "python.exe", "pid": 4711}


def test_a_port_taken_before_the_start_names_who_holds_it(tmp_path, monkeypatch):
    _script(tmp_path, "exit 0")
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda url: {"port": 18188, "pid": 4711, "name": "python.exe"})
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(tmp_path))
    assert not ok and said.facts == {"reason": "held", "api_url": URL, "holder": "python.exe", "pid": 4711}
    assert said.startswith("Port 18188 at http://127.0.0.1:18188 is held by process 4711 (python.exe)")


def test_an_unfinished_install_of_localms_own_is_named(monkeypatch):
    from localm.media import managed_comfy
    monkeypatch.setattr(managed_comfy, "why_managed_comfy_is_unsettled", lambda: "the files are being replaced")
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(managed_comfy.managed_comfy_paths().root))
    assert not ok and said.facts["reason"] == "unsettled" and said.facts["detail"] == "the files are being replaced"


def test_the_text_stays_a_text():
    said = comfy_client.ComfyNotRunning("no", "held", URL, pid=1)
    assert said == "no" and json.dumps({"text": said}) == '{"text": "no"}' and copy.deepcopy(said).facts == said.facts
    events = []
    comfy_client.push_not_running(type("Job", (), {"push": lambda self, event: events.append(event)})(), "ComfyUI is up.")
    assert events == []


@pytest.mark.parametrize("plugin, route, body", [("image", "/api/imagine", {"prompt": "a boat"}), ("music", "/api/music", {"tags": "piano"}),
                                                ("video", "/api/video", {"prompt": "a boat"})])
def test_the_job_of_each_page_sends_the_reason_ahead_of_its_line(tmp_path, monkeypatch, plugin, route, body):
    app, _home = _media_app(tmp_path, monkeypatch, plugin)
    backend = __import__(f"localm.plugins.builtin.{plugin}.backend", fromlist=["backend"])
    said = comfy_client.ComfyNotRunning("the text", "noStart", URL, starters=["run.sh"])
    monkeypatch.setattr(backend, "ensure_available", lambda s, *a, **k: (False, said))
    monkeypatch.setattr(backend, "supports", lambda s, name: name == "NEEDS_COMFY_SERVER")
    with TestClient(app) as client:
        started = client.post(route, json=body)
        assert started.status_code == 200, started.text
        job = app.state.jobs.get(started.json()["job_id"])
        until = time.monotonic() + 20
        while job.status == "running" and time.monotonic() < until:
            time.sleep(0.05)
    sent = [e for e in job._history if e.get("type") == "comfy_missing" or e.get("text") == "the text"]
    assert [e["type"] for e in sent] == ["comfy_missing", "line"]
    assert sent[0]["reason"] == "noStart" and sent[0]["starters"] == ["run.sh"] and sent[0]["text"] == "the text"


@pytest.mark.parametrize("plugin, route, body", [("image", "/api/imagine", {"prompt": "a boat", "lora_name": "ink.safetensors"}),
                                                ("music", "/api/music", {"tags": "piano"}), ("video", "/api/video", {"prompt": "a boat"})])
def test_the_job_of_each_page_says_which_model_files_are_missing(tmp_path, monkeypatch, plugin, route, body):
    from localm.config import load_config, save_config
    app, _home = _media_app(tmp_path, monkeypatch, plugin)
    cfg = load_config()
    cfg.setdefault("plugins", {}).setdefault(plugin, {})["backend"] = "comfy"
    save_config(cfg)
    backend = __import__(f"localm.plugins.builtin.{plugin}.backend", fromlist=["backend"])
    generator = __import__(f"localm.{plugin}_gen.comfy", fromlist=["comfy"])
    said = comfy_client._with_warning(comfy_client._format_missing([("VAELoader", "vae_name", "ae.safetensors", [])]), "a note")
    picks = {"4": {"vae_name": "ae.safetensors"}}
    monkeypatch.setattr(backend, "ensure_available", lambda s, *a, **k: (True, "ComfyUI is up."))
    monkeypatch.setattr(generator, "ensure_comfy", lambda *a, **k: (True, "ComfyUI is up."))
    monkeypatch.setattr(generator, "preflight_models", lambda *a, **k: (False, said))
    with TestClient(app) as client:
        started = client.post(route, json={**body, "model_overrides": picks})
        assert started.status_code == 200, started.text
        job = app.state.jobs.get(started.json()["job_id"])
        until = time.monotonic() + 20
        while job.status == "running" and time.monotonic() < until:
            time.sleep(0.05)
    sent = [e for e in job._history if str(e.get("text")).startswith(said)]
    assert [e["type"] for e in sent] == ["missing_model", "line"], job._history
    lora = {"lora_name": body["lora_name"]} if "lora_name" in body else {}
    assert sent[0] == {**sent[0], "comfy": plugin, "files": ["ae.safetensors"], "ask": {"model_overrides": picks, **lora}}
    assert sent[0]["text"] == sent[1]["text"]
    assert said.endswith("a note")
