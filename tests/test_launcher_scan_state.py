# SPDX-License-Identifier: AGPL-3.0-or-later
"""The launcher's model dropdown shows the integrity-scan state of a model that
has a problem before the user picks it, and the line under the dropdown shows
the warning the load would print."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from tests._tk_root import collect_tk_garbage  # noqa: F401
from tests.test_launcher_scan_thread import _load_launcher, _real_launcher, _run_until
from tests.test_scan_state_surfaces import build_entries

PROBLEM = {
    "unsafe-file": "unsafe file",
    "check-file": "check file",
    "incomplete": "scan incomplete",
    "unreadable": "scan record unreadable",
    "kept": "kept as is",
    "not-finished": "scan not finished",
}
QUIET = ["not-scanned", "changed-since", "clean", "partly-checked"]
WARNING = {
    "unsafe-file": "its integrity scan found",
    "check-file": "its integrity scan found",
    "incomplete": "could not check everything",
    "not-finished": "did not finish",
    "unreadable": "scan record unreadable; details: localm scan unreadable",
    "kept": "kept as is; details: localm scan kept",
}


@pytest.fixture
def entries(tmp_path):
    return build_entries(tmp_path)


@pytest.fixture
def launcher_mod(entries):
    mod = _load_launcher()
    with patch("localm.config.load_registry", return_value=dict(entries)):
        yield mod


def test_every_problem_state_has_a_label_and_no_other_state_does(launcher_mod):
    assert launcher_mod.load_model_labels() == PROBLEM


def test_a_dropdown_entry_names_the_state_before_the_name(launcher_mod):
    assert launcher_mod.model_display_name("m", "unsafe file") == "[unsafe file] m"
    assert launcher_mod.model_display_name("m", None) == "m"


@pytest.mark.parametrize("state", sorted(WARNING))
def test_the_warning_under_the_dropdown_says_what_the_load_would(launcher_mod, state):
    assert WARNING[state] in launcher_mod.model_warning(state)


@pytest.mark.parametrize("state", QUIET)
def test_a_model_with_nothing_to_warn_about_has_no_warning(launcher_mod, state):
    assert launcher_mod.model_warning(state) == ""


def test_a_registry_that_cannot_be_read_gives_no_labels_and_no_warning():
    mod = _load_launcher()
    with patch("localm.config.load_registry", side_effect=OSError("locked")):
        assert mod.load_model_labels() == {}
        assert mod.model_warning("m") == ""


def test_the_warning_text_is_the_text_the_load_prints(launcher_mod, entries):
    from localm.model_manager.model_scan import unchecked_load_warning
    entry = entries["unsafe-file"]
    assert launcher_mod.model_warning("unsafe-file") == unchecked_load_warning(
        Path(entry["path"]), "unsafe-file", log=False)


def test_asking_for_the_warning_without_logging_logs_nothing(entries):
    from localm.model_manager import model_scan
    entry = entries["unsafe-file"]
    with patch("localm.config.load_registry", return_value=dict(entries)), \
            patch.object(model_scan.logger, "warning") as warn:
        assert model_scan.unchecked_load_warning(Path(entry["path"]), "unsafe-file", log=False)
        warn.assert_not_called()
        assert model_scan.unchecked_load_warning(Path(entry["path"]), "unsafe-file")
        warn.assert_called_once()


# ---- the real window --------------------------------------------------------

def _window(mod, monkeypatch, names, labels, warnings):
    monkeypatch.setattr(mod, "load_model_labels", lambda: dict(labels))
    monkeypatch.setattr(mod, "model_warning", lambda name: warnings.get(name, ""))
    app = _real_launcher(mod, monkeypatch, models=names)
    _run_until(app, lambda: not app._ticker_active)
    return app


def test_the_dropdown_lists_a_flagged_model_with_its_state_and_picking_it_stores_the_name(monkeypatch):
    mod = _load_launcher()
    app = _window(mod, monkeypatch, ["clean-model", "flagged-model"],
                  {"flagged-model": "unsafe file"},
                  {"flagged-model": "loading model flagged-model although x"})
    try:
        values = list(app.model_box["values"])
        assert "[unsafe file] flagged-model" in values and "clean-model" in values
        assert "flagged-model" not in values
        app.model_display.set("[unsafe file] flagged-model")
        app.model_box.event_generate("<<ComboboxSelected>>")
        app.update()
        assert app.model.get() == "flagged-model"
        assert app.model_display.get() == "[unsafe file] flagged-model"
        assert app.model_warn.winfo_manager() == "grid"
        assert "flagged-model although x" in app.model_warn.cget("text")
        cmd = app._build_command()
        assert "flagged-model" in cmd and "[unsafe file] flagged-model" not in cmd
    finally:
        app.destroy()


def test_a_model_with_nothing_to_warn_about_hides_the_warning_line(monkeypatch):
    mod = _load_launcher()
    app = _window(mod, monkeypatch, ["clean-model", "flagged-model"],
                  {"flagged-model": "unsafe file"}, {"flagged-model": "warn"})
    try:
        app.model.set("flagged-model")
        app.update()
        assert app.model_warn.winfo_manager() == "grid"
        app.model.set("clean-model")
        app.update()
        assert app.model_warn.winfo_manager() == ""
        assert app.model_display.get() == "clean-model"
    finally:
        app.destroy()
