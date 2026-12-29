# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a ComfyUI start says to the owner and to a key that is not the owner's.

Every answer a key with one media scope (or ``config:write``) gets about a start is searched
for the start command, its folder, ComfyUI's output and the program that holds the port."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localm import auth, procs
from localm.media import comfy_client
from localm.pathscrub import map_strings, scoped_path_scrubber

URL = "http://127.0.0.1:1"
OWNER_KEY = "owner-key-for-this-test-0001"
PRIVATE = ("OwnerPrivate", "--owner-flag", "CONSOLE-SECRET", "owner-holder", "4711")
PAGES = {"image": ("imagine", {"prompt": "a boat"}), "music": ("music", {"tags": "piano"}),
         "video": ("video", {"prompt": "a boat"})}


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


class _Program:
    pid = 3999999999

    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def served(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    folder = tmp_path / "OwnerPrivate" / "ComfyUI"
    folder.mkdir(parents=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("FLUX_API_URL", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    command = f"{(folder / 'python').as_posix()} main.py --owner-flag"
    (home / "config.json").write_text(json.dumps(
        {"mode": "log", "comfy_launch_cmd": command, "comfy_workdir": str(folder),
         "comfy_api_url": URL, "update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")

    from localm.inference.http_server import create_app
    from localm.plugins.gui.web import attach_gui
    app = create_app(None)

    async def switch(model, **kw):
        return None

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch, active_model=lambda: "")
    for plugin in PAGES:
        app.state.plugin_manager.install(plugin)
    keys = {p: auth.create_key(f"guest-{p}", [p], plugin_scopes=[p])["key"] for p in PAGES}
    keys["config"] = auth.create_key("guest-config", ["config:read", "config:write"], allow_privileged=True)["key"]
    keys["owner"] = OWNER_KEY

    monkeypatch.setattr(comfy_client, "_spawned_procs", {})
    monkeypatch.setattr(comfy_client, "_left_running", lambda pid, since: False)
    monkeypatch.setattr(comfy_client, "_wait_for_port_release", lambda url: True)
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda url, **kw: None)
    with TestClient(app, base_url="http://127.0.0.1:8642") as client:
        yield app, client, keys, folder


def _outcome(monkeypatch, outcome, folder):
    """Make the next start end as *outcome*; returns what the owner must still be told."""
    running: list = []
    monkeypatch.setattr(comfy_client, "_comfy_alive",
                        lambda *a, **k: outcome == "up" and bool(running))

    def start(argv, *, purpose, **kw):
        if outcome == "cannot-start":
            raise FileNotFoundError(f"no program at {folder}")
        running.append(argv)
        out = kw.get("stdout")
        if hasattr(out, "write"):
            out.write(f"{folder}/main.py token=CONSOLE-SECRET\n")
            out.flush()
        return _Program(None if outcome == "up" else 1)

    monkeypatch.setattr(procs, "start", start)
    if outcome == "held":
        monkeypatch.setattr(comfy_client, "comfy_port_holder",
                            lambda url, **kw: {"port": 1, "pid": 4711, "name": "owner-holder.exe"})
    return {"ends": "CONSOLE-SECRET", "cannot-start": "--owner-flag",
            "held": "owner-holder", "up": "ComfyUI is up."}[outcome]


def _fresh():
    comfy_client.mark_comfy_dead(URL)
    comfy_client._spawned_procs.clear()


def _no_private(text):
    assert not [marker for marker in PRIVATE if marker in text], text


@pytest.mark.parametrize("outcome", ["ends", "cannot-start", "held", "up"])
def test_the_start_answers_of_each_media_page(served, monkeypatch, outcome):
    _app, client, keys, folder = served
    for plugin, (route, _body) in PAGES.items():
        owners = _outcome(monkeypatch, outcome, folder)
        said = {}
        for who in (plugin, "owner"):
            _fresh()
            _outcome(monkeypatch, outcome, folder)
            answer = client.post(f"/api/{route}/comfy-launch", headers=_bearer(keys[who]))
            assert answer.status_code == 200, answer.text
            said[who] = answer.json()["message"]
        _no_private(said[plugin])
        assert said[plugin].startswith(("ComfyUI", "Another program", "The command")), said[plugin]
        assert owners in said["owner"], said["owner"]


@pytest.mark.parametrize("outcome", ["ends", "cannot-start", "held"])
def test_the_restart_answer(served, monkeypatch, outcome):
    _app, client, keys, folder = served
    said = {}
    for who in ("config", "owner"):
        _fresh()
        owners = _outcome(monkeypatch, outcome, folder)
        answer = client.post("/v1/comfy/restart", headers=_bearer(keys[who]))
        assert answer.status_code == 200, answer.text
        said[who] = answer.json()["message"]
    _no_private(said["config"])
    assert owners in said["owner"], said["owner"]


@pytest.mark.parametrize("outcome", ["ends", "cannot-start", "held", "up"])
def test_the_events_of_each_media_job(served, monkeypatch, outcome):
    app, client, keys, folder = served
    for plugin, (route, body) in PAGES.items():
        said = {}
        for who in (plugin, "owner"):
            _fresh()
            _outcome(monkeypatch, outcome, folder)
            started = client.post(f"/api/{route}", headers=_bearer(keys[who]), json=body)
            assert started.status_code == 200, started.text
            job = app.state.jobs.get(started.json()["job_id"])
            until = time.monotonic() + 30
            while job.status == "running" and time.monotonic() < until:
                time.sleep(0.05)
            events = client.get(f"/api/jobs/{job.id}/events", headers=_bearer(keys[who]))
            assert events.status_code == 200, events.text
            said[who] = events.text
        _no_private(said[plugin])
        assert "ComfyUI" in said[plugin], said[plugin]
        private_to_owner = "--owner-flag" if outcome != "held" else "owner-holder"
        assert private_to_owner in said["owner"], said["owner"]


@pytest.mark.parametrize("outcome", ["ends", "cannot-start", "held"])
def test_the_openai_images_answer(served, monkeypatch, outcome):
    _app, client, keys, folder = served
    said = {}
    for who in ("image", "owner"):
        _fresh()
        owners = _outcome(monkeypatch, outcome, folder)
        answer = client.post("/v1/images/generations", headers=_bearer(keys[who]),
                             json={"prompt": "a boat", "response_format": "b64_json"})
        assert answer.status_code == 502, answer.text
        said[who] = answer.json()["error"]["message"]
    _no_private(said["image"])
    assert "ComfyUI" in said["image"] or "Another program" in said["image"], said["image"]
    assert owners in said["owner"], said["owner"]


def test_the_status_and_stop_answers_of_a_held_port(served, monkeypatch):
    _app, client, keys, folder = served
    said = {}
    for who in ("config", "owner"):
        _fresh()
        _outcome(monkeypatch, "held", folder)
        status = client.get("/v1/comfy/status", headers=_bearer(keys[who]))
        stopped = client.post("/v1/comfy/stop", headers=_bearer(keys[who]))
        assert status.status_code == 200 and stopped.status_code == 200, (status.text, stopped.text)
        said[who] = (status.json()["port_held"], stopped.json()["message"])
    _no_private(json.dumps(said["config"]))
    assert set(said["config"][0]) == {"message"}
    assert said["config"][0]["message"].startswith("Another program") and said["config"][1].startswith("Another program")
    assert (said["owner"][0]["pid"], said["owner"][0]["name"]) == (4711, "owner-holder.exe")
    assert "4711" in said["owner"][0]["message"] and "4711" in said["owner"][1]


def test_another_key_still_learns_that_the_folder_holds_nothing_to_start(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    monkeypatch.setattr("localm.media.managed_comfy.is_managed_comfy_installed", lambda: False)
    folder = tmp_path / "OwnerPrivate"
    folder.mkdir()
    events: list = []
    ok, said = comfy_client.ensure_comfy(URL, workdir=str(folder))
    comfy_client.push_not_running(type("Job", (), {"push": lambda self, event: events.append(event)})(), said)

    shown = map_strings(events[0], scoped_path_scrubber())

    assert not ok and shown["no_file"] is True and "folder" not in shown
    _no_private(json.dumps(shown))


def test_a_comfyui_that_cannot_be_stopped_is_not_called_another_program(monkeypatch):
    class _Stuck:
        pid = 3999999999

        def poll(self):
            return None

    def refuse(proc):
        raise PermissionError("OwnerPrivate")

    monkeypatch.setattr(comfy_client, "_spawned_procs", {URL: _Stuck()})
    monkeypatch.setattr(comfy_client, "_kill_process_tree", refuse)

    ok, said = comfy_client._stop_own_comfy_for_relaunch(URL)

    assert not ok and "OwnerPrivate" in said
    assert said.public == "The ComfyUI that LocaLM launched could not be stopped."
