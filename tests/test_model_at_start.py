# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "Model at start" setting: what a start that names no model loads."""
import contextlib
import importlib.machinery
import importlib.util
import io
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rich.console import Console

import localm.config as cfg
from localm.config import load_config, save_registry
from localm.inference import load_notices
from localm.model_ids import START_WITHOUT_MODEL
from localm.model_manager.registry import rename_model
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


def _notices():
    return [(n.model, n.code, n.other, n.kind) for n in load_notices.snapshot(lambda m: "")]


def _held():
    return list(load_notices._NOTICES.values())


def test_without_the_setting_the_first_one_loads(models):
    models("beta", "alpha")
    assert _start()[:2] == ("alpha", False)
    _set("beta")
    _set("")
    assert _start()[:2] == ("alpha", False) and not _held()


def test_the_set_model_loads_and_a_named_one_comes_before_it(models):
    models("alpha", "beta", "gamma")
    _set("beta")
    assert _start()[:2] == ("beta", False)
    assert _start("gamma")[:2] == ("gamma", False)
    assert _start(no_model=True)[:2] == ("", True)
    assert not _held()


def test_a_start_without_a_model_and_a_model_called_none(models):
    models("alpha", "none")
    _set(START_WITHOUT_MODEL)
    picked, model_less, said = _start()
    assert (picked, model_less) == ("", True) and "no model loaded" in said
    _set("none")
    assert _start()[:2] == ("none", False)
    assert not _held()


def test_the_set_model_follows_a_rename(models):
    models("alpha", "beta")
    _set("beta")
    rename_model("beta", "zeta")
    assert load_config()["start_model"] == "zeta"
    assert _start()[:2] == ("zeta", False)


@pytest.mark.parametrize("how", ["removed", "file missing", "not a chat model"])
def test_a_set_model_that_cannot_load_gives_way_to_the_first_one_and_says_so(models, how):
    registry = models("alpha", "beta")
    _set("beta")
    if how == "removed":
        registry.pop("beta")
    elif how == "file missing":
        Path(registry["beta"]["path"]).unlink()
    else:
        registry["beta"]["model_type"] = "vae"
    save_registry(registry)

    picked, model_less, said = _start()
    assert (picked, model_less) == ("alpha", False)
    assert "beta should load at the start, but it is not there any more. alpha was loaded instead." in said
    (held,) = _held()
    assert (held.model, held.code, held.other, held.kind) == ("beta", "start_gone", "alpha", "start")
    load_notices.loaded("alpha")
    assert _held(), "the load of the other model does not take the notice away"


def test_with_no_other_model_the_notice_names_none(models):
    registry = models(vae="vae")
    save_registry(registry)
    _set("beta")
    picked, model_less, said = _start()
    assert (picked, model_less) == (None, True) and "instead" not in said
    (held,) = _held()
    assert (held.code, held.other) == ("start_gone_alone", "")


def test_the_page_gets_the_notice_until_another_model_is_set(models):
    models("alpha")
    _set("beta")
    _start()
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=None, active_model=lambda: "alpha")
    with TestClient(app) as client:
        (shown,) = client.get("/api/load-notices").json()["notices"]
        assert (shown["model"], shown["other"], shown["code"], shown["previous"]) == (
            "beta", "alpha", "start_gone", None)
        _set("alpha")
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
    monkeypatch.setattr(launcher.Launcher, "_refresh_models", lambda self, sync=True: None)
    app = build_tk_root(launcher.Launcher)
    app.withdraw()
    app._apply_models(launcher.load_models(), {})
    return app


def _args(app):
    """What the menu starts localm with."""
    cmd = app._build_command()
    return cmd[max(i for i, a in enumerate(cmd) if a in ("gui", "run", "coder")):]


@pytest.mark.parametrize("setting, shown", [("beta", "beta"), (START_WITHOUT_MODEL, None), ("gone", "alpha")])
def test_the_menu_shows_the_setting_and_starts_what_it_shows(
        launcher, models, monkeypatch, tmp_path, setting, shown):
    models("alpha", "beta")
    _set(setting)
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "gui", "model": "alpha"})
    try:
        assert app.model.get() == (shown or launcher.NO_MODEL_LABEL)
        assert _args(app) == ["gui", shown or "--no-model"]
        assert (app.model_warn.cget("text").startswith("gone should load at the start")
                and bool(app.model_warn.grid_info())) is (setting == "gone")
        app.model_display.set("alpha")
        app._model_picked()
        assert _args(app) == ["gui", "alpha"] and not app.model_warn.grid_info()
        app.model_display.set(launcher.NO_MODEL_LABEL)
        app._model_picked()
        assert _args(app) == ["gui", "--no-model"]
    finally:
        app.destroy()


def test_the_menu_without_the_setting_and_a_chat_with_no_model_set(launcher, models, monkeypatch, tmp_path):
    models("alpha", "beta")
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "gui", "model": "beta"})
    try:
        assert _args(app) == ["gui", "beta"]
    finally:
        app.destroy()
    _set(START_WITHOUT_MODEL)
    app = _menu(launcher, monkeypatch, tmp_path, {"mode": "chat", "model": "beta"})
    try:
        assert _args(app)[:2] == ["run", "beta"], "a chat needs a model: the remembered one stays"
        app.mode.set("gui")
        app._on_mode_change()
        assert _args(app) == ["gui", "--no-model"]
        app.model_display.set("alpha")
        app._model_picked()
        app._on_mode_change()
        assert _args(app) == ["gui", "alpha"]
    finally:
        app.destroy()


@pytest.mark.parametrize("setting, picked", [("", "alpha"), ("beta", "beta"), ("gone", "alpha"),
                                             (START_WITHOUT_MODEL, "alpha")])
def test_the_double_click_chat_takes_it_too(models, setting, picked):
    models("alpha", "beta")
    _set(setting)
    code = re.search(r'-c "(from localm\.config import.*?)"`', (REPO / "localm.bat").read_text()).group(1)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})  # noqa: S102
    assert out.getvalue().strip() == picked
