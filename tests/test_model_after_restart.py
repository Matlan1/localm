# SPDX-License-Identifier: AGPL-3.0-or-later
"""After a restart by localm itself the model that was loaded comes back."""

import json
import os
from types import SimpleNamespace

import pytest

import localm.inference.http_server as hs
from localm import _version, startnotes
from localm.config import load_registry, update_config
from tests.test_gui_cli_startup_characterization import _FakeEngine, gui  # noqa: F401
from tests.test_restart_failed_exec import quiet  # noqa: F401


@pytest.fixture
def server(monkeypatch):
    """The names a running server holds, all unset; call it to set some."""
    def names(active=None, last=None, default=None, loading=(), engines=None):
        monkeypatch.setattr(hs, "_active_model_name", active)
        monkeypatch.setattr(hs, "_last_active_model_name", last)
        monkeypatch.setattr(hs, "_default_model_name", default)
        monkeypatch.setattr(hs, "_loads_in_flight", dict.fromkeys(loading, 1))
        monkeypatch.setattr(hs, "_engines", engines or {})
    monkeypatch.setattr(hs, "_restart_env_before", {})
    monkeypatch.setattr(hs, "_model_at_restart", None)
    names()
    return names


@pytest.fixture
def notes(monkeypatch):
    monkeypatch.setattr(startnotes, "_notes", [])
    return startnotes.notes


def _listed(*names, **others):
    update = {name: {"path": f"{name}.gguf", "model_type": kind}
              for name, kind in {**dict.fromkeys(names, "llm"), **others}.items()}
    from localm.config import save_registry
    save_registry({**load_registry(), **update})


@pytest.mark.parametrize("names, told", [
    ({}, ("", False)),
    ({"active": "alpha", "default": "beta"}, ("alpha", True)),
    ({"loading": ["alpha"], "default": "beta"}, ("alpha", True)),
    ({"loading": ["beta"], "active": "alpha"}, ("alpha", True)),
    ({"loading": ["emb"], "last": "beta"}, ("beta", False)),
    ({"last": "alpha", "default": "beta"}, ("alpha", False)),
    ({"default": "beta"}, ("beta", False))])
def test_the_next_server_is_told_what_was_loaded(server, names, told):
    _listed("alpha", "beta", emb="embedding")
    server(**names)
    before = {name: os.environ.get(name) for name in ("LOCALM_RESTART_IN_PROGRESS", hs.RESTART_MODEL_ENV)}
    hs._note_loaded_model()
    hs._set_restart_env()
    assert json.loads(os.environ[hs.RESTART_MODEL_ENV]) == {
        "model": told[0], "loaded": told[1], "ended": False, "by": _version.AT_START}
    hs._put_restart_env_back()
    assert {name: os.environ.get(name) for name in before} == before


def test_a_model_outside_the_list_goes_by_the_full_path_of_its_file(server):
    server(active="loose", engines={"loose": SimpleNamespace(model_path="m/loose.gguf")})
    assert json.loads(hs.model_for_restart())["model"] == os.path.abspath("m/loose.gguf")
    server(active="gone")
    assert json.loads(hs.model_for_restart())["model"] == "gone"


def test_a_load_that_the_restart_ends_is_told(server, monkeypatch):
    _listed("alpha")
    server(loading=["alpha"], last="beta")
    monkeypatch.setattr(hs, "_end_private_media_runs", server)
    monkeypatch.setattr(hs, "_mark_fds_noninheritable", lambda: None)
    told = []
    monkeypatch.setattr(hs, "_execv_restart", lambda *a, **k: told.append(os.environ[hs.RESTART_MODEL_ENV]))
    assert hs._do_restart() is True
    hs._put_restart_env_back()
    assert [(t["model"], t["loaded"]) for t in map(json.loads, told)] == [("alpha", True)]


def test_a_start_that_was_refused_is_told_the_model_at_the_next_try(server, quiet, monkeypatch):  # noqa: F811
    _listed("alpha")
    server(active="alpha")
    hs._note_loaded_model()
    server()
    tried = []

    def execv(*args):
        tried.append(json.loads(os.environ[hs.RESTART_MODEL_ENV])["model"])
        if len(tried) < 3:
            raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", execv)
    hs._set_restart_env()
    hs._execv_restart(8642, "abc")
    hs._put_restart_env_back()
    assert tried == ["alpha"] * 3 and hs.RESTART_MODEL_ENV not in os.environ


def test_a_restart_goes_on_when_the_model_cannot_be_told(server, monkeypatch, caplog):
    monkeypatch.setattr(hs, "model_for_restart", lambda: (_ for _ in ()).throw(OSError("held")))
    monkeypatch.setenv(hs.RESTART_MODEL_ENV, "old")
    hs._note_loaded_model()
    hs._set_restart_env()
    assert hs.RESTART_MODEL_ENV not in os.environ and "could not be told" in caplog.text
    hs._put_restart_env_back()


def _restarted(gui, model, loaded, *args):  # noqa: F811
    gui.restarting("browser")
    gui.mp.setenv(hs.RESTART_MODEL_ENV, json.dumps({"model": model, "loaded": loaded}))
    seen = {}
    gui.during_serve = lambda app: seen.update(answers=hs._resolve_unnamed_model_name(), active=hs._active_model_name)
    done = gui.invoke(*args, "--no-browser")
    assert done.exit_code == 0, done.output
    assert hs.RESTART_MODEL_ENV not in os.environ, "nothing started later inherits it"
    came = [e.display_name for e in gui.engines if e.load_calls]
    assert seen["active"] == (came[0] if came else None)
    return came, seen["answers"]


@pytest.mark.parametrize("args", [(), ("beta",), ("--no-model",)])
@pytest.mark.parametrize("model, loaded, comes", [("alpha", True, ["alpha"]), ("", False, []), ("alpha", False, [])])
def test_the_model_that_was_loaded_comes_back_and_no_other(gui, args, model, loaded, comes):  # noqa: F811
    for name in ("alpha", "beta", "gamma"):
        gui.register_model(name)
    update_config(lambda c: c.update(start_model="gamma"))
    assert _restarted(gui, model, loaded, *args) == (comes, model or None)


def test_health_names_the_unloaded_model_that_a_request_would_load():
    from fastapi.testclient import TestClient
    _listed("alpha")
    app = hs.create_app(_FakeEngine("alpha.gguf", display_name="alpha"))
    hs.set_active_model_aside()
    with TestClient(app) as client:
        answer = client.get("/health")
    assert answer.json() == {"status": "ok", "model": "alpha", "loaded": False}
    assert hs._resolve_unnamed_model_name() == "alpha"


def test_an_unloaded_model_file_outside_the_list_stays_the_one_a_request_loads(gui, tmp_path):  # noqa: F811
    loose = tmp_path / "loose.gguf"
    loose.write_bytes(b"GGUF" + b"\x00" * 64)
    projector = tmp_path / "own.gguf"
    projector.write_bytes(b"GGUF")
    came, answers = _restarted(gui, str(loose), False, str(loose), "--mmproj", str(projector))
    assert came == [] and answers == gui.engine.display_name
    assert (gui.engine.model_path, gui.engine.kwargs["mmproj_path"]) == (str(loose), str(projector))


@pytest.mark.parametrize("told, kept", [
    ({"model": "alpha", "loaded": True, "by": "1"}, True), ({"model": "alpha", "loaded": True, "by": "3"}, False),
    ({"model": "alpha", "loaded": True}, False), ("x", False), ([], False), ("[" * 10000, False)],
    ids=["same", "other", "unsaid", "word", "list", "nested"])
def test_an_update_drops_what_the_replaced_version_did_not_say(monkeypatch, tmp_path, told, kept):
    from localm.update_mechanism import applier
    monkeypatch.setenv(hs.RESTART_MODEL_ENV, told if isinstance(told, str) else json.dumps(told))
    update = applier.Applier(tmp_path, "0" * 32, {"old": "1", "new": "2"})
    assert (hs.RESTART_MODEL_ENV in update.env) is kept


def test_a_model_that_is_gone_is_said_and_no_other_loads(gui, notes):  # noqa: F811
    gui.register_model("beta")
    update_config(lambda c: c.update(start_model="beta"))
    assert _restarted(gui, "alpha", True, "beta") == ([], None)
    assert [(n["kind"], n["params"]) for n in notes()] == [("start_model_gone", {"model": "alpha", "instead": ""})]


def test_an_unloaded_model_that_is_gone_is_forgotten(gui, notes):  # noqa: F811
    gui.register_model("beta")
    assert _restarted(gui, "alpha", False) == ([], None) and notes() == []


@pytest.mark.parametrize("told", ["", "x", "[]", "{}", '{"model": "alpha"}', "[" * 10000],
                         ids=["empty", "word", "list", "nothing", "half", "nested"])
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
    told, out = json.dumps({"model": "alpha", "loaded": True, "by": "1"}), tmp_path / "started.txt"
    monkeypatch.setenv(hs.RESTART_MODEL_ENV, told)
    program = updater_handoff._env(tmp_path)
    monkeypatch.setattr(os, "environ", program)
    server = [sys.executable, "-c", f"import os, sys; open(sys.argv[1], 'w').write(os.environ['{hs.RESTART_MODEL_ENV}'])"]
    process, why = applier.Applier(tmp_path, "0" * 32, {"old": "1", "new": "2"}, [*server, out])._launch({"MORE": "1"})
    assert process is not None and process.wait(60) == 0, why
    assert out.read_text() == told
