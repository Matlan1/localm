# SPDX-License-Identifier: AGPL-3.0-or-later
"""After a restart by localm itself the model that was loaded comes back."""

import json
import os
from types import SimpleNamespace

import pytest

import localm.inference.http_server as hs
from localm import startnotes
from localm.config import load_registry, update_config
from tests.test_gui_cli_startup_characterization import gui  # noqa: F401


@pytest.fixture
def server(monkeypatch):
    """The names a running server holds, all unset; call it to set some."""
    def names(active=None, last=None, default=None, loading=None, engines=None):
        monkeypatch.setattr(hs, "_active_model_name", active)
        monkeypatch.setattr(hs, "_last_active_model_name", last)
        monkeypatch.setattr(hs, "_default_model_name", default)
        monkeypatch.setattr(hs, "_switch_loading", loading)
        monkeypatch.setattr(hs, "_engines", engines or {})
    monkeypatch.setattr(hs, "_restart_env_before", {})
    names()
    return names


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(startnotes, "_notes", [])
    return startnotes.notes


def _listed(*names):
    update = {name: {"path": f"{name}.gguf", "model_type": "llm"} for name in names}
    from localm.config import save_registry
    save_registry({**load_registry(), **update})


@pytest.mark.parametrize("names, told", [
    ({}, ("", False)),
    ({"active": "alpha", "default": "beta"}, ("alpha", True)),
    ({"loading": "alpha", "default": "beta"}, ("alpha", True)),
    ({"last": "alpha", "default": "beta"}, ("alpha", False)),
    ({"default": "beta"}, ("beta", False))])
def test_the_next_server_is_told_what_was_loaded(server, names, told):
    _listed("alpha", "beta")
    server(**names)
    before = {name: os.environ.get(name) for name in ("LOCALM_RESTART_IN_PROGRESS", hs.RESTART_MODEL_ENV)}
    hs._set_restart_env()
    assert json.loads(os.environ[hs.RESTART_MODEL_ENV]) == {"model": told[0], "loaded": told[1]}
    hs._put_restart_env_back()
    assert {name: os.environ.get(name) for name in before} == before


def test_a_model_outside_the_list_goes_by_the_full_path_of_its_file(server):
    server(active="loose", engines={"loose": SimpleNamespace(model_path="m/loose.gguf")})
    assert json.loads(hs.model_for_restart()) == {"model": os.path.abspath("m/loose.gguf"), "loaded": True}
    server(active="gone")
    assert json.loads(hs.model_for_restart()) == {"model": "gone", "loaded": True}


def test_a_restart_goes_on_when_the_model_cannot_be_told(server, monkeypatch, caplog):
    monkeypatch.setattr(hs, "model_for_restart", lambda: (_ for _ in ()).throw(OSError("held")))
    monkeypatch.setenv(hs.RESTART_MODEL_ENV, "old")
    hs._set_restart_env()
    assert hs.RESTART_MODEL_ENV not in os.environ and "could not be told" in caplog.text
    hs._put_restart_env_back()


def _restarted(gui, model, loaded, *args):  # noqa: F811
    gui.restarting("browser")
    gui.mp.setenv(hs.RESTART_MODEL_ENV, json.dumps({"model": model, "loaded": loaded}))
    seen = {}
    gui.during_serve = lambda app: seen.update(answers=hs._resolve_unnamed_model_name())
    done = gui.invoke(*args, "--no-browser")
    assert done.exit_code == 0, done.output
    assert hs.RESTART_MODEL_ENV not in os.environ, "nothing started later inherits it"
    return [e.display_name for e in gui.engines if e.load_calls], seen["answers"]


@pytest.mark.parametrize("args", [(), ("beta",), ("--no-model",)])
@pytest.mark.parametrize("model, loaded, comes", [("alpha", True, ["alpha"]), ("", False, []), ("alpha", False, [])])
def test_the_model_that_was_loaded_comes_back_and_no_other(gui, args, model, loaded, comes):  # noqa: F811
    for name in ("alpha", "beta", "gamma"):
        gui.register_model(name)
    update_config(lambda c: c.update(start_model="gamma"))
    assert _restarted(gui, model, loaded, *args) == (comes, model or None)


@pytest.mark.parametrize("listed, status", [(True, 200), (False, 503)])
def test_health_names_the_unloaded_model_a_request_would_load(server, monkeypatch, listed, status):
    from fastapi.testclient import TestClient
    app = hs.create_app(None)
    if listed:
        _listed("alpha")
    with TestClient(app) as client:
        hs.remember_unloaded_model("alpha")
        answer = client.get("/health")
    assert answer.status_code == status
    assert not listed or answer.json() == {"status": "ok", "model": "alpha", "loaded": False}


def test_a_model_that_is_gone_is_said_and_no_other_loads(gui, notes):  # noqa: F811
    gui.register_model("beta")
    update_config(lambda c: c.update(start_model="beta"))
    assert _restarted(gui, "alpha", True, "beta") == ([], None)
    assert [(n["kind"], n["params"]) for n in notes()] == [("start_model_gone", {"model": "alpha", "instead": ""})]


def test_an_unloaded_model_that_is_gone_is_forgotten(gui, notes):  # noqa: F811
    gui.register_model("beta")
    assert _restarted(gui, "alpha", False) == ([], None) and notes() == []


@pytest.mark.parametrize("told", ["", "x", "[]", "{}", '{"model": "alpha"}'])
def test_a_value_that_cannot_be_read_starts_as_set(gui, told):  # noqa: F811
    gui.register_model("alpha")
    gui.register_model("beta")
    update_config(lambda c: c.update(start_model="beta"))
    gui.restarting("browser")
    gui.mp.setenv(hs.RESTART_MODEL_ENV, told)
    assert gui.invoke("--no-browser").exit_code == 0
    assert gui.engine.display_name == "beta"


@pytest.mark.parametrize("model, gets", [("alpha", None), ("beta", "own.gguf"), ("file", "own.gguf")])
def test_the_projector_of_the_command_line_stays_with_its_model(gui, tmp_path, model, gets):  # noqa: F811
    projector = tmp_path / "own.gguf"
    projector.write_bytes(b"GGUF")
    for name in ("alpha", "beta"):
        gui.register_model(name)
    loose = tmp_path / "loose.gguf"
    loose.write_bytes(b"GGUF" + b"\x00" * 64)
    named = os.path.relpath(loose) if model == "file" else "beta"
    came, _ = _restarted(gui, str(loose) if model == "file" else model, True, named, "--mmproj", str(projector))
    assert came == [gui.engine.display_name]
    assert gui.engine.kwargs["mmproj_path"] == (str(projector) if gets else None)
    if model == "alpha":
        assert gui.app.state.engine_factory("beta").kwargs["mmproj_path"] == str(projector)


def test_an_update_hands_it_on_to_the_version_it_starts(monkeypatch, tmp_path):
    import sys

    from localm import updater_handoff
    from localm.update_mechanism import applier
    told, out = json.dumps({"model": "alpha", "loaded": True}), tmp_path / "started.txt"
    monkeypatch.setenv(hs.RESTART_MODEL_ENV, told)
    program = updater_handoff._env(tmp_path)
    monkeypatch.setattr(os, "environ", program)
    server = [sys.executable, "-c", f"import os, sys; open(sys.argv[1], 'w').write(os.environ['{hs.RESTART_MODEL_ENV}'])"]
    process, why = applier.Applier(tmp_path, "id", {"old": "1", "new": "2"}, [*server, out])._launch({"MORE": "1"})
    assert process is not None and process.wait(60) == 0, why
    assert out.read_text() == told
