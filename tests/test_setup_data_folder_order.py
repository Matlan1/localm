# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every installer settles where data lives before it runs any LocaLM code.

`localm setup-llama` records the builds it installs in the data folder's
config.json. If it ran before the data folder was chosen, it wrote into
`<clone>/home` even when the user then picked another folder: the build
history was lost to that install and uninstall left the folder behind.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import pytest

from localm import setup_spec as spec

ROOT = Path(__file__).resolve().parents[1]


def _localm_runs(lines, *, comment, runner):
    """Indexes of lines that run LocaLM code other than install_manifest: the
    console script invoked as a command, `python -m localm <command>` or
    `python -m localm.<module>`."""
    hits = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or re.match(comment, s):
            continue
        if re.search(runner, s) or re.search(
                r"python[\w.]*\s+-m\s+localm(?:\s|\.(?!install_manifest))", s):
            hits.append(i)
    return hits


@pytest.mark.parametrize("script,comment,runner,dispatch", [
    ("setup.bat", r"(?i)(rem\b|echo\b|::)",
     r"(^|[(&|]\s*)\.venv\\Scripts\\localm\s+[a-z]", r"call :portable_home$"),
    ("setup.sh", r"(#|say\b|echo\b)",
     r"(^|\$\(\s*|[;&|]\s*|\b(then|do|else)\s+)\.venv/bin/localm\s+[a-z]", r"^portable_home$"),
])
def test_data_folder_is_chosen_before_the_runtime_is_provisioned(script, comment,
                                                                 runner, dispatch):
    lines = (ROOT / script).read_text(encoding="utf-8").splitlines()
    chosen = [i for i, ln in enumerate(lines) if re.search(dispatch, ln.strip())]
    assert chosen, f"{script}: the data-folder step moved"
    runs = _localm_runs(lines, comment=comment, runner=runner)
    provision = [i for i in runs if "setup-llama --backend" in lines[i]]
    assert provision, f"{script}: the provisioning command moved"
    early = [lines[i].strip() for i in runs if i < chosen[-1]]
    assert early == [], f"{script} runs LocaLM code before the data folder is chosen"
    assert chosen[-1] < min(provision)


@pytest.mark.parametrize("script", ["setup.bat", "setup.sh"])
@pytest.mark.parametrize("question", ["keep-data", "data-offline", "data-folder"])
def test_localm_home_is_named_directly_above_each_data_folder_choice(script, question):
    lines = [ln.strip() for ln in (ROOT / script).read_text(encoding="utf-8").splitlines()]
    asked = next(i for i, ln in enumerate(lines)
                 if ln in (f"rem SETUP-Q: {question}", f"# SETUP-Q: {question}"))
    noted = max(i for i, ln in enumerate(lines[:asked])
                if "localm.install_manifest data-note" in ln)
    between = lines[noted + 1:asked]
    assert not [ln for ln in between if "SETUP-Q:" in ln], (script, question)
    assert len(between) <= 20, (script, question, between)


def _printed(script: str) -> str:
    """The text *script* prints, each echo or say line joined into one string."""
    out = []
    for line in (ROOT / script).read_text(encoding="utf-8").splitlines():
        found = re.match(r'\s*(?:echo |say ")(.*?)"?\s*$', line)
        if found:
            out.append(found.group(1))
    return " ".join(" ".join(out).split())


@pytest.mark.parametrize("script", ["setup.bat", "setup.sh"])
def test_the_consoles_word_the_data_choices_as_the_window_does(script):
    printed = _printed(script)
    assert "[1] " + spec.DATA_PORTABLE_TEXT in printed
    assert "[2] " + spec.DATA_CUSTOM_TEXT in printed


def test_the_window_shows_the_spec_wording_of_the_data_choices():
    text = (ROOT / "installer" / "gui.py").read_text(encoding="utf-8")
    assert "spec.DATA_PORTABLE_TEXT" in text and "spec.DATA_CUSTOM_TEXT" in text
    assert spec.DATA_PORTABLE_TEXT == (
        "Portable: your models, chats and settings are kept inside the LocaLM folder "
        "(in home). If you delete the LocaLM folder, they are deleted too.")


@pytest.mark.parametrize("name", ["setup.bat", "setup.sh", "installer/gui.py",
                                  "localm/setup_spec.py"])
def test_no_setup_text_claims_what_localm_home_makes_false(name):
    text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
    text = text.replace('" "', "")
    for claim in ("it is all gone", "everything is gone", "everything in this folder",
                  "self-contained install", "This clone is self-contained",
                  "data for this folder is", "the data folder this install uses",
                  "The data folder this install uses", "keeps the install self-contained"):
        assert claim not in text, f"{name}: {claim!r}"


@pytest.mark.parametrize("script,plugins", [
    ("setup.bat", r"Scripts\localm plugin setup"),
    ("setup.sh", ".venv/bin/localm plugin setup"),
])
def test_shortcut_and_global_command_are_recorded_before_plugin_setup(script, plugins):
    """Plugin setup can take long or be interrupted; what setup created before
    it outside the install folder is already in the install record."""
    text = (ROOT / script).read_text(encoding="utf-8")
    at = text.index(plugins)
    for flag in ("--shortcut", "--command-shim"):
        hits = [m.start() for m in re.finditer(
            r"install_manifest record(?:[^\n]|\\\r?\n)*?" + flag, text)]
        assert any(h < at for h in hits), f"{script} records {flag} only after plugin setup"


def _load_gui(tmp_path, monkeypatch):
    name = "localm_installer_gui_order"
    spec = importlib.util.spec_from_file_location(name, ROOT / "installer" / "gui.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    return mod


def test_the_window_prepares_the_data_folder_before_provisioning(tmp_path, monkeypatch):
    gui = _load_gui(tmp_path, monkeypatch)
    data = tmp_path / "elsewhere" / "data"
    seen = {}

    def fake_run(cmd, emit, plan, **kw):
        flat = [str(c) for c in cmd]
        if "setup-llama" in flat:
            cfg = tmp_path / "localm-home.cfg"
            seen["cfg"] = cfg.read_text(encoding="utf-8").strip() if cfg.is_file() else None
            seen["data_exists"] = data.is_dir()
        return 0

    (tmp_path / ".venv").mkdir()
    monkeypatch.setattr(gui, "_run", fake_run)
    monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
    monkeypatch.setattr(gui, "make_shortcut", lambda plan, emit: "")
    monkeypatch.setattr(gui, "torch_spec_for", lambda b: ("", ""))
    monkeypatch.setattr(gui, "_query", lambda args: "")
    plan = gui.Plan(backend="cpu", portable_data=False, data_path=str(data),
                    shortcut="none")
    for step in gui.build_steps(plan):
        step.run(lambda _s: None)
    assert seen == {"cfg": str(data), "data_exists": True}
    assert not (tmp_path / "home").exists()


def test_the_window_records_the_shortcut_and_command_before_the_plugins(tmp_path, monkeypatch):
    gui = _load_gui(tmp_path, monkeypatch)
    lnk = tmp_path / "Desktop" / "LocaLM.lnk"
    shim = tmp_path / "bin" / "localm.cmd"
    seen = {}

    def fake_run(cmd, emit, plan, **kw):
        flat = [str(c) for c in cmd]
        if "plugin" in flat and "setup" in flat:
            m = json.loads((tmp_path / ".localm-install.json").read_text(encoding="utf-8"))
            seen["at_plugins"] = (m.get("shortcut"), m.get("command_shim"))
        return 0

    (tmp_path / ".venv").mkdir()
    monkeypatch.setattr(gui, "_run", fake_run)
    monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
    monkeypatch.setattr(gui, "make_shortcut", lambda plan, emit: str(lnk))
    monkeypatch.setattr(gui, "torch_spec_for", lambda b: ("", ""))
    monkeypatch.setattr(gui, "_query",
                        lambda args: str(shim.parent) if "path-dir" in args else str(shim))
    plan = gui.Plan(backend="own", shortcut="launcher", add_to_path=True, plugins=("image",))
    failures, fatal = gui.run_steps(gui.build_steps(plan), lambda _s: None)
    assert fatal is None, fatal
    assert [f for f in failures if "no model can load" not in f] == [], failures
    got = seen["at_plugins"]
    assert got[0] and os.path.normcase(got[0]) == os.path.normcase(str(lnk.resolve()))
    assert got[1] and os.path.normcase(got[1]) == os.path.normcase(str(shim))
