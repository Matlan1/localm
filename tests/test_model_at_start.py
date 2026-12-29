# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "Model at start" setting: what a start that names no model loads."""
import importlib.machinery
import importlib.util
import io
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rich.console import Console

import localm.config as cfg
from localm.config import load_config, save_registry
from localm.inference import load_notices
from localm.model_ids import START_WITH_LAST, START_WITHOUT_MODEL
from localm.model_manager.registry import rename_model
from localm.model_manager.start_model import note_loaded, print_double_click_model
from localm.plugins.gui.cli import _select_startup_model
from localm.plugins.gui.web import attach_gui
from localm.settings_schema import validate_update
from tests._tk_root import collect_tk_garbage  # noqa: F401
from tests.test_model_capabilities import _model_gguf
from tests.test_openai_chat_conformance import home  # noqa: F401

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _clean():
    load_notices.reset()
    yield
    load_notices.reset()


@pytest.fixture
def models(home, tmp_path):  # noqa: F811
    def register(*names, **types):
        registry = {}
        for name in (*names, *types):
            path = _model_gguf(tmp_path / f"{name}.gguf", arch="llama", ctx=4096)
            registry[name] = {"path": str(path), "model_type": types.get(name, "llm")}
        save_registry(registry)
        return registry
    return register


def _set(value):
    cfg.update_config(lambda c: c.update(validate_update({"start_model": value})))


def _start(model=None, no_model=False):
    out = io.StringIO()
    picked = _select_startup_model(Console(file=out, width=400), model, no_model=no_model,
                                   pull_spec=None, api_mode=True)
    return picked[1], picked[2], out.getvalue()


def _held():
    return list(load_notices._NOTICES.values())


@pytest.mark.parametrize("setting", ["", START_WITHOUT_MODEL])
def test_nothing_loads_unless_a_model_was_chosen(models, setting):
    models("beta", "alpha")
    said = ("", True, "No model is set to load at start.\n")
    assert _start() == said
    _set("beta")
    assert _start()[:2] == ("beta", False)
    _set(setting)
    assert _start() == said and not _held()
    models()
    assert _start()[1:] == (True, "No models registered yet.\n"), "an empty list is said once"


def test_the_set_model_loads_and_a_named_one_comes_before_it(models):
    models("alpha", "beta", "gamma")
    _set("beta")
    assert _start()[:2] == ("beta", False)
    assert _start("gamma")[:2] == ("gamma", False)
    assert _start(no_model=True)[:2] == ("", True)
    assert not _held()


def test_a_model_called_none_is_a_model(models):
    models("alpha", "none")
    _set("none")
    assert _start()[:2] == ("none", False)
    assert not _held()


def test_the_set_model_follows_a_rename(models):
    models("alpha", "beta")
    _set("beta")
    rename_model("beta", "zeta")
    assert load_config()["start_model"] == "zeta"
    assert _start()[:2] == ("zeta", False)


def _kept():
    return load_config()["last_model"]


def _on_disk():
    return "".join(p.read_text(encoding="utf-8") for p in cfg.CONFIG_FILE.parent.glob("config.json*") if p.is_file())


def test_the_model_loaded_last_is_kept_only_while_it_is_chosen(models):
    models("alpha", "beta", "whisper-small", odd="unknown", emb="embedding", vae="vae")
    note_loaded("alpha")
    _set("beta")
    note_loaded("alpha")
    assert _kept() is None and "last_model" not in cfg.CONFIG_FILE.read_text(encoding="utf-8")
    _set(START_WITH_LAST)
    assert _start() == ("", True, "No model is set to load at start.\n"), "nothing loaded since"
    for name, kept in (("beta", "beta"), ("emb", "beta"), ("vae", "beta"), ("whisper-small", "beta"),
                       ("not-registered", "beta"), ("odd", "odd"), ("alpha", "alpha")):
        note_loaded(name)
        assert _kept() == kept, name
    assert _start()[:2] == ("alpha", False)
    rename_model("alpha", "zeta")
    assert _start()[:2] == ("zeta", False), "a rename is followed"
    for other in ("alpha", START_WITHOUT_MODEL, ""):
        _set(START_WITH_LAST)
        note_loaded("odd")
        note_loaded("beta")
        assert "odd" not in _on_disk(), "nor the one before"
        _set(other)
        assert "last_model" not in _on_disk() and "beta" not in _on_disk()


def test_a_name_that_stays_in_the_backup_is_said(models, monkeypatch):
    from localm.inference.http_server import create_app
    models("beta")
    _set(START_WITH_LAST)
    note_loaded("beta")

    def held(*args, **kwargs):
        raise PermissionError("held")
    monkeypatch.setattr(cfg, "_copy_to_backup", held)
    app = create_app(None)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.shell_token}"}) as client:
        cfg.CONFIG_FILE.with_name("config.json.bak").unlink()
        assert client.patch("/v1/config", json={"start_model": START_WITHOUT_MODEL}).status_code == 200
        _set(START_WITH_LAST)
        note_loaded("beta")
        cfg.CONFIG_FILE.with_name("config.json.bak").mkdir()
        refill, record, finished = cfg._refill_after_write, cfg._record_config_saved, []
        monkeypatch.setattr(cfg, "_refill_after_write", lambda: (finished.append("refill"), refill()))
        monkeypatch.setattr(cfg, "_record_config_saved", lambda *args: (finished.append("record"), record(*args)))
        answer = client.patch("/v1/config", json={"start_model": START_WITHOUT_MODEL})
        assert answer.status_code == 200 and answer.json()["start_model"] == START_WITHOUT_MODEL
        assert finished == ["refill", "record"], "the save is complete"
        (warning,) = answer.json()["warnings"]
        assert "config.json.bak still holds the name" in warning and str(cfg.CONFIG_FILE.parent) not in warning
        assert load_config()["start_model"] == START_WITHOUT_MODEL and _kept() is None

        def busy(change):
            raise cfg.ConfigLockTimeout("held by another")
        monkeypatch.setattr(cfg, "update_config", busy)
        answer = client.patch("/v1/config", json={"start_model": "beta"})
        assert answer.status_code == 503 and answer.headers["Retry-After"]


def test_the_terminal_says_that_a_name_stays_in_the_backup(models, monkeypatch):
    from click.testing import CliRunner

    from localm.cli import main
    models("beta")
    _set(START_WITH_LAST)
    note_loaded("beta")
    monkeypatch.setattr(cfg, "_drop_model_name_from_backup", lambda: "The backup still holds it.")
    done = CliRunner().invoke(main, ["config", "start_model", START_WITHOUT_MODEL])
    assert done.exit_code == 0 and "The backup still holds it." in done.output, done.output
    assert load_config()["start_model"] == START_WITHOUT_MODEL


def test_the_settings_are_written_only_when_the_name_changes(models, monkeypatch):
    models("alpha", "beta", emb="embedding")
    real, writes = cfg.update_config, []
    monkeypatch.setattr(cfg, "update_config", lambda change: (writes.append(1), real(change))[1])
    for setting, loaded, written in (("", "alpha", 0), ("beta", "alpha", 0), (START_WITH_LAST, "alpha", 1),
                                     (None, "alpha", 0), (None, "emb", 0), (None, "beta", 1), (None, "beta", 0)):
        if setting is not None:
            _set(setting)
        writes.clear()
        note_loaded(loaded)
        assert len(writes) == written, (setting, loaded)


def test_a_name_that_cannot_be_kept_does_not_stop_the_load(models, monkeypatch, caplog):
    models("alpha")
    _set(START_WITH_LAST)
    monkeypatch.setattr(cfg, "update_config", lambda change: (_ for _ in ()).throw(cfg.ConfigUnreadable("held")))
    note_loaded("alpha")
    assert "could not be kept for the next start: held" in caplog.text


@pytest.mark.parametrize("result, options, kept", [
    ("loaded", {}, True), ("already_active", {}, True), ("already_active", {"preempt": False}, False),
    ("loaded", {"preempt": False}, True), ("cancelled", {}, False),
    ("loaded", {"activate": False}, False), ("loaded", {"routed": True}, False)])
def test_a_switch_to_a_model_keeps_it(models, monkeypatch, result, options, kept):
    import asyncio

    import localm.inference.http_server as hs
    models("alpha")
    _set(START_WITH_LAST)

    async def leased(*args, **kwargs):
        return {"status": result}
    monkeypatch.setattr(hs, "_switch_engine_leased", leased)
    assert asyncio.run(hs.switch_engine("alpha", None, **options)) == {"status": result}
    assert _kept() == ("alpha" if kept else None)


PROBLEMS = {"removed": "no longer in LocaLM", "file": "file not found", "kind": "cannot chat"}


def _break(registry, problem, name="beta"):
    if problem == "removed":
        registry.pop(name)
    elif problem == "file":
        Path(registry[name]["path"]).unlink()
    else:
        registry[name]["model_type"] = "vae"
    save_registry(registry)


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("problem", PROBLEMS)
def test_nothing_loads_in_place_of_a_set_model_that_cannot_and_it_says_so(models, problem, last):
    registry = models("alpha", "beta")
    _set(START_WITH_LAST if last else "beta")
    note_loaded("beta")
    _break(registry, problem)

    picked, model_less, said = _start()
    assert (picked, model_less) == ("", True)
    assert (f"beta ({PROBLEMS[problem]}) is set to load at start. LocaLM starts without a model. "
            "You can choose another one in Settings > Model > Model at start.") in said
    (held,) = _held()
    assert (held.model, held.code, held.problem, held.kind) == ("beta", "start_gone", problem, "start")
    load_notices.loaded("alpha")
    assert _held(), "a load of another model does not take the notice away"
    assert _start("alpha")[:2] == ("alpha", False), "a named one still loads"
    if last:
        note_loaded("alpha")
        assert _start()[:2] == ("alpha", False), "the next one loaded takes its place"


def test_a_set_model_is_named_when_no_model_is_left(models):
    registry = models("beta")
    _set("beta")
    _break(registry, "removed")
    picked, model_less, said = _start()
    assert (picked, model_less) == (None, True)
    assert "beta (no longer in LocaLM) is set to load at start." in said and "No models registered yet" in said
    assert [n.problem for n in _held()] == ["removed"]


def test_a_model_of_unknown_type_that_can_run_is_a_start_model(models):
    models("alpha", odd="unknown")
    _set("odd")
    assert _start()[:2] == ("odd", False) and not _held()


def test_a_file_that_cannot_be_looked_at_counts_as_not_found(models, monkeypatch):
    from localm.model_manager import registry as names
    from localm.model_manager.start_model import start_problem
    registry = models("beta")

    def refused(*args, **kwargs):
        raise PermissionError("no access")
    monkeypatch.setattr(names, "get_model_info", refused)
    assert start_problem("beta", registry) == "file"


def test_the_settings_say_why_the_set_model_cannot_load(models, monkeypatch):
    from localm.inference.http_server import create_app
    registry = models("alpha", "beta", "gamma")
    app = create_app(None)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.shell_token}"}) as client:
        def field():
            fields = client.get("/v1/config/schema").json()["fields"]
            (found,) = [f for f in fields if f["key"] == "start_model"]
            return found["default"], found["problem"]
        assert field() == (None, "")
        _set(START_WITHOUT_MODEL)
        assert field() == (START_WITHOUT_MODEL, "")
        for name, problem in (("alpha", "removed"), ("beta", "file"), ("gamma", "kind")):
            _set(name)
            assert field() == (name, "")
            _break(registry, problem, name)
            assert field() == (name, problem)

        _set(START_WITH_LAST)
        assert field() == (START_WITH_LAST, "")
        cfg.update_config(lambda c: c.update(last_model="gamma"))
        assert field() == (START_WITH_LAST, "kind")

        def unreadable():
            raise cfg.ConfigUnreadable("registry.json")
        monkeypatch.setattr(cfg, "load_registry", unreadable)
        assert client.get("/v1/config/schema").status_code == 200
        assert field() == (START_WITH_LAST, ""), "no claim about a list that cannot be read"


def test_choosing_the_last_one_on_the_page_takes_the_one_in_use(models, monkeypatch):
    import localm.inference.http_server as hs
    models("alpha", "beta")
    app = hs.create_app(None)
    with TestClient(app, headers={"Authorization": f"Bearer {app.state.shell_token}"}) as client:
        for active, loaded, before, routed, kept in (
                (None, False, None, (), None), ("beta", True, None, (), "beta"),
                ("beta", False, None, (), None), (None, False, "beta", (), "beta"),
                ("beta", True, None, ("beta",), None)):
            _set("alpha")
            monkeypatch.setattr(hs, "_active_model_name", active)
            monkeypatch.setattr(hs, "_engines", {"beta": SimpleNamespace(loaded=loaded, display_name="beta")})
            monkeypatch.setattr(hs, "_last_active_model_name", before)
            monkeypatch.setattr(hs, "_routing_loaded", set(routed))
            assert client.patch("/v1/config", json={"start_model": START_WITH_LAST}).status_code == 200
            assert _kept() == kept
            hidden = [f for f in client.get("/v1/config/schema").json()["fields"] if f["key"] == "last_model"]
            assert [(f["widget"], f["default"]) for f in hidden] == [("hidden", kept)]


@pytest.mark.parametrize("last", [False, True])
def test_the_page_gets_the_notice_until_another_model_is_set(models, last):
    models("alpha")
    _set(START_WITH_LAST if last else "beta")
    if last:
        cfg.update_config(lambda c: c.update(last_model="beta"))
    _start()
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=None, active_model=lambda: "alpha")
    with TestClient(app) as client:
        (shown,) = client.get("/api/load-notices").json()["notices"]
        assert (shown["model"], shown["problem"], shown["code"], shown["previous"]) == (
            "beta", "removed", "start_gone", None)
        note_loaded("alpha") if last else _set("alpha")
        assert client.get("/api/load-notices").json()["notices"] == []


# ------------------------------------------------------------------ the start menu


@pytest.fixture
def launcher():
    loader = importlib.machinery.SourceFileLoader("localm_launcher_start", str(REPO / "launcher.pyw"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(
        "localm_launcher_start", REPO / "launcher.pyw", loader=loader))
    loader.exec_module(module)
    return module


def _menu(launcher, monkeypatch, tmp_path, saved):
    import json

    from tests._tk_root import build_tk_root
    (tmp_path / "launcher.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(launcher, "SETTINGS_FILE", tmp_path / "launcher.json")
    monkeypatch.setattr(launcher, "sync_models_dir_safe", lambda: (None, None))
    monkeypatch.setattr(launcher.Launcher, "_run_in_background", lambda self, work, done: done(work()))
    app = build_tk_root(launcher.Launcher)
    app.withdraw()
    return app


def _args(app):
    """What the menu starts localm with."""
    cmd = app._build_command()
    return cmd[max(i for i, a in enumerate(cmd) if a in ("gui", "run", "coder")):]


@pytest.mark.parametrize("setting, shown", [("beta", "beta"), ("odd", "odd"), (START_WITHOUT_MODEL, None),
                                            ("", None), ("gone", None), (START_WITH_LAST, "beta")])
def test_the_menu_shows_the_setting_and_starts_what_it_shows(
        launcher, models, monkeypatch, tmp_path, setting, shown):
    models("alpha", "beta", odd="unknown")
    _set(setting)
    note_loaded("beta")
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "gui", "model": "alpha"})
    try:
        assert app.model.get() == (shown or launcher.NO_MODEL_LABEL)
        assert _args(app) == ["gui"], "the server reads the setting"
        _set("alpha")
        assert _args(app) == ["gui", shown or "--no-model"], "what the window shows"
        _set(setting)
        note_loaded("beta")
        assert (app.model_warn.cget("text") == "gone (no longer in LocaLM) is set to load at start. "
                "You can choose another one here or in Settings."
                and bool(app.model_warn.grid_info())) is (setting == "gone")
        if shown:
            app.model_display.set(shown)
            app._model_picked()
            app._refresh_models()
            assert _args(app) == ["gui"], "picked again and read again it stays"
        app.model_display.set("alpha")
        app._model_picked()
        app._refresh_models()
        assert _args(app) == ["gui", "alpha"] and not app.model_warn.grid_info()
        app.model_display.set(launcher.NO_MODEL_LABEL)
        app._model_picked()
        assert _args(app) == ["gui", "--no-model"]
    finally:
        app.destroy()


@pytest.mark.parametrize("mode", ["gui", "serve", "chat", "coder"])
def test_the_menu_picks_nothing_in_place_of_a_start_model_whose_file_is_gone(
        launcher, models, monkeypatch, tmp_path, mode):
    registry = models("alpha", "beta")
    path = Path(registry["beta"]["path"])
    content = path.read_bytes()
    _set("beta")
    path.unlink()
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": mode, "model": "alpha"})
    try:
        assert app.model.get() == launcher.NO_MODEL_LABEL
        assert app.model_warn.cget("text").startswith("beta (file not found) is set to load at start.")
        command = app._build_command()
        if mode in ("gui", "serve"):
            assert "--no-model" not in command and not {"alpha", "beta"} & set(command)
            for changed in ("alpha", ""):
                _set(changed)
                assert "--no-model" in app._build_command(), "what the window shows"
            _set("beta")
        else:
            assert command is None
        path.write_bytes(content)
        app._refresh_models(sync=False)
        assert app.model.get() == "beta" and not app.model_warn.grid_info()
        path.unlink()
        monkeypatch.setattr(launcher.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "", ""))
        app._register_path("alpha.gguf")
        assert app.model.get() == launcher.NO_MODEL_LABEL and app.model_warn.grid_info()
        app.model_display.set("alpha")
        app._model_picked()
        app._refresh_models()
        assert app.model.get() == "alpha" and not app.model_warn.grid_info()
    finally:
        app.destroy()


@pytest.mark.parametrize("mode", ["gui", "serve", "chat", "coder"])
def test_the_menu_picks_none_by_itself(launcher, models, monkeypatch, tmp_path, mode):
    models("alpha", "beta")
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": mode})
    try:
        assert app.model.get() == launcher.NO_MODEL_LABEL and not app.model_warn.grid_info()
        command = app._build_command()
        assert command is None if mode in ("chat", "coder") else not {"--no-model", "alpha", "beta"} & set(command)
        app.model_display.set("beta")
        app._model_picked()
        app._refresh_models()
        assert "beta" in app._build_command()
    finally:
        app.destroy()


def test_the_menu_keeps_the_model_of_the_chat_over_a_launch_without_one(launcher, models, monkeypatch, tmp_path):
    import json
    models("alpha", "beta")
    started = []
    monkeypatch.setattr(launcher, "_spawn_detached", lambda cmd, **kwargs: started.append(cmd))
    monkeypatch.setattr(launcher.Launcher, "_save_access", lambda self: False)
    monkeypatch.setattr(launcher.Launcher, "_save_privacy_config", lambda self: None)
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "gui", "model": "beta", "keep_open": True})
    try:
        app._launch()
        assert len(started) == 1 and "beta" not in started[0]
        assert json.loads((tmp_path / "launcher.json").read_text(encoding="utf-8"))["model"] == "beta"
        app.mode.set("chat")
        app._on_mode_change()
        assert _args(app)[:2] == ["run", "beta"]
        for gone in (["alpha"], []):
            models(*gone)
            app.mode.set("gui")
            app._on_mode_change()
            app._refresh_models()
            app.mode.set("chat")
            app._on_mode_change()
            assert app.model.get() == launcher.NO_MODEL_LABEL and app._build_command() is None, "a removed one"
    finally:
        app.destroy()


@pytest.mark.parametrize("mode", ["chat", "coder"])
def test_the_menu_takes_no_other_model_when_the_remembered_one_goes(launcher, models, monkeypatch, tmp_path, mode):
    models("alpha", "beta")
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": mode, "model": "beta"})
    try:
        assert app.model.get() == "beta"
        models("alpha")
        app._refresh_models()
        assert app.model.get() == launcher.NO_MODEL_LABEL and app._build_command() is None, "while it is open"
    finally:
        app.destroy()
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": mode, "model": "beta"})
    try:
        assert app.model.get() == launcher.NO_MODEL_LABEL and app._build_command() is None, "before it opens"
    finally:
        app.destroy()


def test_the_menu_remembers_a_model_for_the_chat_only(launcher, models, monkeypatch, tmp_path):
    models("alpha", "beta")
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "chat", "model": "beta"})
    try:
        assert _args(app)[:2] == ["run", "beta"], "a chat needs a model: the remembered one stays"
        app.mode.set("gui")
        app._on_mode_change()
        assert _args(app) == ["gui"]
        app.model_display.set("alpha")
        app._model_picked()
        app._on_mode_change()
        assert _args(app) == ["gui", "alpha"]
    finally:
        app.destroy()


@pytest.mark.parametrize("setting, picked", [("", ":no-chat"), ("beta", "beta"), ("odd", "odd"),
                                             ("gone", ":no-chat"), (START_WITHOUT_MODEL, ":no-chat"),
                                             (START_WITH_LAST, "beta")])
def test_the_double_click_chat_takes_it_too(models, capsys, setting, picked):
    models("alpha", "beta", odd="unknown", aaa="embedding")
    _set(setting)
    note_loaded("beta")
    print_double_click_model()
    out, err = capsys.readouterr()
    assert out.strip() == picked
    assert err.strip() == {
        "gone": "gone (no longer in LocaLM) is set to load at start. No chat was started.",
        "": "No model is set to load at start. No chat was started.",
        START_WITHOUT_MODEL: "No model is set to load at start. No chat was started."}.get(setting, "")
    _set("")
    models(aaa="embedding")
    print_double_click_model()
    assert capsys.readouterr() == ("", ""), "localm.bat then says how to get one"
