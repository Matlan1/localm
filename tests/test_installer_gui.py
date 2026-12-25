# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphical installer's decision logic (installer/gui.py).

The installer runs BEFORE localm is installed, on uv's managed CPython, so it
is not an importable part of the package: these load it by path. Its tkinter
import lives inside main(), so everything below runs headlessly.

What is pinned here is the part that decides what gets DONE to a machine - the
step list, and the data-directory write - not the widgets.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from tests._tk_root import build_tk_root, collect_tk_garbage  # noqa: F401
from tests._exe_stub import write_exe_stub

_GUI_PATH = Path(__file__).resolve().parents[1] / "installer" / "gui.py"
_REPO_ROOT = _GUI_PATH.parents[1]
_MOD_NAME = "localm_installer_gui"


def _load():
    spec = importlib.util.spec_from_file_location(_MOD_NAME, _GUI_PATH)
    mod = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: @dataclass resolves annotations through
    # sys.modules[cls.__module__], which is None for a module that was only
    # ever exec'd, and every dataclass in the installer then fails to build.
    sys.modules[_MOD_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def gui(tmp_path, monkeypatch):
    """The installer module with its ROOT pointed at a throwaway directory, so
    no test can write into the real clone."""
    mod = _load()
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    from localm import runtime_location
    monkeypatch.setattr(runtime_location, "installed_record", runtime_location.Installed)
    return mod


def _record(root):
    import json
    return json.loads((root / ".localm-install.json").read_text(encoding="utf-8"))


def _step(gui, plan, prefix):
    matches = [s for s in gui.build_steps(plan) if s.label.startswith(prefix)]
    assert len(matches) == 1, f"expected one {prefix!r} step, got {len(matches)}"
    return matches[0]


# --------------------------------------------------------------------------- #
#  What gets installed                                                         #
# --------------------------------------------------------------------------- #

def test_desktop_extra_only_when_an_app_window_was_asked_for(gui):
    """pythonnet arrives with the desktop extra, so a default install must not
    take it on unasked."""
    assert "desktop" not in gui.Plan().extras
    assert "desktop" in gui.Plan(app_window=True).extras


def test_own_backend_skips_provisioning(gui):
    """'I will provide my own build' must not then download one."""
    labels = [s.label for s in gui.build_steps(gui.Plan(backend="own"))]
    assert not any("Provisioning" in l for l in labels)
    labels = [s.label for s in gui.build_steps(gui.Plan(backend="cpu"))]
    assert any("Provisioning" in l for l in labels)


def test_shortcut_and_path_steps_are_opt_in(gui):
    """Neither the Desktop nor the user's PATH is touched unless asked."""
    labels = [s.label for s in gui.build_steps(
        gui.Plan(shortcut="none", add_to_path=False))]
    assert not any("shortcut" in l for l in labels)
    assert not any("PATH" in l for l in labels)

    labels = [s.label for s in gui.build_steps(
        gui.Plan(shortcut="gui", add_to_path=True))]
    assert any("shortcut" in l for l in labels)
    assert any("PATH" in l for l in labels)


@pytest.mark.parametrize("plat, expected", [("darwin", False), ("linux", True)])
def test_macos_gets_no_launcher_or_shortcut(gui, monkeypatch, plat, expected):
    monkeypatch.setattr(gui.sys, "platform", plat)
    labels = [s.label for s in gui.build_steps(gui.Plan(shortcut="gui"))]
    assert ("Building the launcher" in labels) is expected
    assert any("shortcut" in l for l in labels) is expected


def test_optional_steps_cannot_fail_the_install(gui):
    """A machine with no working torch wheel still gets a usable GGUF install,
    so those steps are marked non-fatal; the ones that define the install are
    not."""
    steps = {s.label: s for s in gui.build_steps(
        gui.Plan(backend="cpu", shortcut="gui", add_to_path=True))}
    assert not [s for l, s in steps.items() if "PyTorch" in l][0].fatal
    assert not [s for l, s in steps.items() if "shortcut" in l][0].fatal
    assert not [s for l, s in steps.items() if "PATH" in l][0].fatal
    assert [s for l, s in steps.items() if "Creating the Python" in l][0].fatal
    assert [s for l, s in steps.items() if l.startswith("Recording")][0].fatal


# --------------------------------------------------------------------------- #
#  Where the data goes                                                         #
# --------------------------------------------------------------------------- #

def test_portable_creates_home_and_clears_a_stale_marker(gui, tmp_path):
    (tmp_path / "localm-home.cfg").write_text("/somewhere/old", encoding="utf-8")
    _step(gui, gui.Plan(portable_data=True), "Recording").run(lambda _l: None)
    assert (tmp_path / "home").is_dir()
    assert not (tmp_path / "localm-home.cfg").exists(), \
        "a leftover marker would still win over ./home at the next start"


def test_custom_path_is_created_and_recorded(gui, tmp_path):
    target = tmp_path / "elsewhere" / "data"
    _step(gui, gui.Plan(portable_data=False, data_path=str(target)),
          "Recording").run(lambda _l: None)
    assert target.is_dir()
    assert (tmp_path / "localm-home.cfg").read_text(encoding="utf-8").strip() == str(target)
    rec = _record(tmp_path)
    assert Path(rec["data_dir"]) == target and rec["data_created"] is True


def test_an_existing_custom_folder_is_recorded_as_existing(gui, tmp_path):
    """A folder that was already there is not the install's to delete; only
    the entries LocaLM adds to it are."""
    shared = tmp_path / "Shared models"
    (shared / "models").mkdir(parents=True)
    _step(gui, gui.Plan(portable_data=False, data_path=str(shared)),
          "Recording").run(lambda _l: None)
    rec = _record(tmp_path)
    assert rec["data_created"] is False
    assert rec["data_preexisting"] == ["models"]


def test_a_relative_path_is_refused_and_writes_no_marker(gui, tmp_path):
    """A relative path would resolve against whatever directory localm is
    started from. Refusing it is not enough - the marker must not be written
    either, or the next start reads a path that was rejected."""
    with pytest.raises(gui.StepFailed):
        _step(gui, gui.Plan(portable_data=False, data_path="relative/dir"),
              "Recording").run(lambda _l: None)
    assert not (tmp_path / "localm-home.cfg").exists()


def test_an_uncreatable_directory_writes_no_marker(gui, tmp_path):
    """The directory is made BEFORE the marker for this reason: a marker must
    never point at something that could not be created."""
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file", encoding="utf-8")
    with pytest.raises(gui.StepFailed):
        _step(gui, gui.Plan(portable_data=False, data_path=str(blocker / "sub")),
              "Recording").run(lambda _l: None)
    assert not (tmp_path / "localm-home.cfg").exists()


# --------------------------------------------------------------------------- #
#  Running commands                                                            #
# --------------------------------------------------------------------------- #

def test_a_failing_command_raises_rather_than_reporting_success(gui):
    lines = []
    with pytest.raises(gui.StepFailed):
        gui._run([gui.sys.executable, "-c", "import sys; sys.exit(3)"],
                 lines.append, gui.Plan())


def test_allow_fail_reports_the_failure_instead_of_hiding_it(gui):
    """An optional step that fails must still SAY so in the log."""
    lines = []
    code = gui._run([gui.sys.executable, "-c", "import sys; sys.exit(3)"],
                    lines.append, gui.Plan(), allow_fail=True)
    assert code == 3
    assert any("exited 3" in l for l in lines)


def test_command_output_is_streamed_into_the_log(gui):
    lines = []
    gui._run([gui.sys.executable, "-c", "print('hello from the step')"],
             lines.append, gui.Plan())
    assert any("hello from the step" in l for l in lines)


def test_the_uv_being_used_is_on_the_path_the_steps_inherit(gui, tmp_path,
                                                            monkeypatch):
    """localm's own plugin dependency installer shells out to a bare uv, and a
    portable copy is not on PATH. Its fallback cannot help: an environment uv
    created has no pip."""
    d = tmp_path / ".uv"
    d.mkdir()
    exe = d / ("uv.exe" if gui.IS_WINDOWS else "uv")
    exe.write_bytes(b"")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    env = gui._env_for(gui.Plan())
    first = env["PATH"].split(os.pathsep)[0]
    assert first == str(d), env["PATH"]


def test_no_uv_leaves_the_path_alone(gui, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    env = gui._env_for(gui.Plan())
    assert env["PATH"] == str(tmp_path / "nothing")


def test_a_shared_install_drops_the_launchers_own_containment(gui, tmp_path,
                                                             monkeypatch):
    """The launcher points uv at the clone for the window's own interpreter.
    A shared install must not inherit that, or the answer never takes effect."""
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / ".python"))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / ".cache"))
    env = gui._env_for(gui.Plan(portable_store=False))
    assert "UV_PYTHON_INSTALL_DIR" not in env
    assert "UV_CACHE_DIR" not in env


def test_a_shared_install_keeps_a_directory_the_user_chose(gui, tmp_path,
                                                           monkeypatch):
    """Only the launcher's own value is dropped. A machine-wide choice is the
    user's and is left alone."""
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "D:/elsewhere/pythons")
    env = gui._env_for(gui.Plan(portable_store=False))
    assert env["UV_PYTHON_INSTALL_DIR"] == "D:/elsewhere/pythons"


def test_portable_store_contains_uv_inside_the_install(gui, tmp_path):
    """Portable means nothing is written to the user profile: uv's managed
    interpreter and its wheel cache both land inside the install.

    Non-portable does not CLEAR an inherited UV_* setting (setup.bat does not
    either - a machine-wide choice is the user's), it simply does not point
    them into the install, so the assertion is about the install-local paths
    rather than the keys being absent."""
    env = gui._env_for(gui.Plan(portable_store=True))
    assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".python")
    assert env["UV_CACHE_DIR"] == str(tmp_path / ".cache")

    plain = gui._env_for(gui.Plan(portable_store=False))
    assert plain.get("UV_PYTHON_INSTALL_DIR") != str(tmp_path / ".python")
    assert plain.get("UV_CACHE_DIR") != str(tmp_path / ".cache")


# --------------------------------------------------------------------------- #
#  The native certificate store                                                #
# --------------------------------------------------------------------------- #

def test_the_native_certificate_store_is_used_like_the_console_installers(
        gui, monkeypatch):
    monkeypatch.delenv("UV_SYSTEM_CERTS", raising=False)
    env = gui._env_for(gui.Plan())
    assert env.get("UV_SYSTEM_CERTS") == "1"


def test_the_wrappers_set_the_native_certificate_store_before_opening_the_window():
    bat = (_REPO_ROOT / "setup-gui.bat").read_text(encoding="utf-8")
    sh = (_REPO_ROOT / "setup-gui.sh").read_text(encoding="utf-8")
    bat_run = bat.index('"%UVEXE%" run')
    bat_set = bat.index('set "UV_SYSTEM_CERTS=1"')
    assert bat_set < bat_run, "setup-gui.bat opens the window before the store is set"
    sh_run = sh.index('"$UVEXE" run')
    sh_set = sh.index("export UV_SYSTEM_CERTS=1")
    assert sh_set < sh_run, "setup-gui.sh opens the window before the store is set"


def test_setup_bat_still_sets_the_native_certificate_store():
    text = (_REPO_ROOT / "setup.bat").read_text(encoding="utf-8")
    assert re.search(r'(?m)^set "UV_SYSTEM_CERTS=1"\s*$', text)


# --------------------------------------------------------------------------- #
#  Finding uv                                                                  #
# --------------------------------------------------------------------------- #

class TestUvResolution:
    """The installer runs before anything is installed, so uv is the one tool
    it cannot assume. setup-gui.bat bootstraps a portable copy into ./.uv when
    the machine has none, and Astral's installer updates the PERSISTENT PATH
    rather than the shell that is already running - so on a fresh clone uv is
    routinely present in the folder and absent from PATH.

    What is pinned here is that the entry check and the steps resolve the SAME
    uv. When they disagreed, the window opened and died on its first command
    with "could not start uv: [WinError 2]"."""

    @pytest.fixture()
    def machine(self, gui, tmp_path, monkeypatch):
        """A machine with no uv at all: none on PATH, none in the clone, and a
        home directory that cannot contain one either."""
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        return gui

    @staticmethod
    def _portable_uv(gui, root):
        d = root / ".uv"
        d.mkdir(parents=True, exist_ok=True)
        exe = write_exe_stub(d / ("uv.exe" if gui.IS_WINDOWS else "uv"))
        exe.chmod(0o755)
        return exe

    @staticmethod
    def _commands(gui, monkeypatch, plan=None):
        """Every command the install would run, without running any of them."""
        seen = []

        def fake_run(cmd, emit, plan, **kw):
            seen.append([str(c) for c in cmd])
            if [str(c) for c in cmd][1:2] == ["venv"]:
                (gui.ROOT / ".venv").mkdir(exist_ok=True)
            return 0

        monkeypatch.setattr(gui, "_run", fake_run)
        monkeypatch.setattr(gui, "make_shortcut",
                            lambda plan, emit: str(gui.ROOT / "LocaLM.lnk"))
        monkeypatch.setattr(gui, "torch_spec_for", lambda backend: ("torch", ""))
        for step in gui.build_steps(plan or gui.Plan()):
            try:
                step.run(lambda s: None)
            except gui.StepFailed:
                raise
            except Exception:
                pass
        return seen

    def test_the_steps_run_the_portable_uv_when_it_is_not_on_path(
            self, machine, tmp_path, monkeypatch):
        """The reported failure: a fresh clone whose uv lives in ./.uv."""
        exe = self._portable_uv(machine, tmp_path)
        venv_cmd = self._commands(machine, monkeypatch)[0]
        assert venv_cmd[0] == str(exe), (
            f"the install ran {venv_cmd[0]!r}, which is not the uv that exists")
        assert venv_cmd[1:3] == ["venv", "--python"]

    def test_no_step_invokes_a_bare_uv(self, machine, tmp_path, monkeypatch):
        """Swept across every step, not only the one that was reported: a bare
        'uv' resolves through PATH, which is exactly where it is not."""
        self._portable_uv(machine, tmp_path)
        for cmd in self._commands(
                machine, monkeypatch,
                machine.Plan(app_window=True, add_to_path=True, shortcut="gui")):
            assert cmd[0] != "uv", f"{cmd} searches PATH for uv"

    def test_the_entry_check_and_the_steps_agree(
            self, machine, tmp_path, monkeypatch):
        """One resolver, so a uv good enough to OPEN the window is always a uv
        the steps can run."""
        exe = self._portable_uv(machine, tmp_path)
        assert machine.find_uv(tmp_path) == str(exe)
        assert self._commands(machine, monkeypatch)[0][0] == machine.find_uv(tmp_path)



    def test_the_portable_uv_wins_over_one_on_path(
            self, machine, tmp_path, monkeypatch):
        """Portable means the install uses its own copy, not the machine's."""
        exe = self._portable_uv(machine, tmp_path)
        onpath = tmp_path / "sysbin"
        onpath.mkdir()
        write_exe_stub(onpath / ("uv.exe" if machine.IS_WINDOWS else "uv"))
        monkeypatch.setenv("PATH", str(onpath))
        assert machine.find_uv(tmp_path) == str(exe)


    def test_a_machine_with_no_uv_reports_it_instead_of_running_nothing(
            self, machine, tmp_path, monkeypatch):
        """No uv anywhere is a step that FAILS, never a command handed to the
        OS that cannot start."""
        assert machine.find_uv(tmp_path) is None
        with pytest.raises(machine.StepFailed) as excinfo:
            self._commands(machine, monkeypatch)
        assert "uv was not found" in str(excinfo.value)

    def test_a_uv_only_on_path_is_still_found(
            self, machine, tmp_path, monkeypatch):
        """The launcher puts the uv it used on PATH for this process, so one
        that lives nowhere the search looks is still reachable."""
        onpath = tmp_path / "sysbin"
        onpath.mkdir()
        exe = write_exe_stub(onpath / ("uv.exe" if machine.IS_WINDOWS else "uv"))
        exe.chmod(0o755)
        monkeypatch.setenv("PATH", str(onpath))
        found = machine.find_uv(tmp_path)
        assert found is not None
        assert self._commands(machine, monkeypatch)[0][0] == found


# --------------------------------------------------------------------------- #
#  The same install the console performs                                       #
# --------------------------------------------------------------------------- #

def _commands_for(gui, monkeypatch, plan, spec="torch", code_for=None):
    """Every command the install would run, without running any of them.

    code_for maps a substring of the command to the exit code it returns, so a
    test can drive one step's outcome without affecting the others."""
    seen = []

    def fake_run(cmd, emit, plan, **kw):
        flat = [str(c) for c in cmd]
        seen.append(flat)
        if flat[1:2] == ["venv"]:
            (gui.ROOT / ".venv").mkdir(exist_ok=True)
        for needle, code in (code_for or {}).items():
            if any(needle in part for part in flat):
                return code
        return 0

    monkeypatch.setattr(gui, "_run", fake_run)
    monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
    # make_shortcut does NOT go through _run: it shells out to PowerShell on
    # Windows and writes under Path.home() elsewhere, so stubbing _run alone
    # lets it touch the real machine.
    monkeypatch.setattr(gui, "make_shortcut",
                        lambda plan, emit: str(gui.ROOT / "LocaLM.lnk"))
    monkeypatch.setattr(gui, "torch_spec_for", lambda b: (spec, ""))
    monkeypatch.setattr(gui, "_query", lambda args: "queried")
    monkeypatch.setattr(gui, "_query_lines", lambda args: [])
    for step in gui.build_steps(plan):
        try:
            step.run(lambda s: None)
        except gui.StepFailed:
            pass
    return seen


def _creates_venv(root):
    """A _run stand-in for which every `uv venv` creates root/.venv."""
    def fake_run(cmd, emit, plan, **kw):
        if [str(c) for c in cmd][1:2] == ["venv"]:
            (root / ".venv").mkdir(exist_ok=True)
        return 0
    return fake_run


def _labels(gui, plan):
    return [s.label for s in gui.build_steps(plan)]


class TestInstallParity:
    """setup.bat and setup.sh do these; the window claims to do the same."""

    def test_the_venv_marker_is_written(self, gui, tmp_path, monkeypatch):
        """uninstall removes .venv only when this marker says setup made it."""
        monkeypatch.setattr(gui, "_run", _creates_venv(tmp_path))
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        step = _step(gui, gui.Plan(), "Creating the Python environment")
        step.run(lambda s: None)
        assert (tmp_path / ".venv" / ".localm-venv").is_file()

    def test_the_chosen_plugins_are_installed(self, gui, tmp_path, monkeypatch):
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(plugins=("coder", "rag"), backend="own"))
        setup = [c for c in cmds if "plugin" in c and "setup" in c]
        assert len(setup) == 1, "the chosen features are never installed"
        assert "--plugins" in setup[0]
        assert setup[0][setup[0].index("--plugins") + 1] == "coder,rag"

    def test_no_plugin_step_when_none_were_chosen(self, gui):
        assert not any("optional features" in lb
                       for lb in _labels(gui, gui.Plan(plugins=())))

    def test_the_deps_answer_is_always_explicit(self, gui, tmp_path, monkeypatch):
        """The flag's default is to ASK, and a window has no console to answer."""
        for deps, flag in ((True, "--with-deps"), (False, "--no-deps")):
            cmds = _commands_for(gui, monkeypatch,
                                 gui.Plan(plugins=("coder",), plugin_deps=deps,
                                          backend="own"))
            setup = [c for c in cmds if "plugin" in c and "setup" in c][0]
            assert flag in setup, f"{setup} lets the deps prompt decide"

    def test_the_global_command_never_waits_for_an_answer(
            self, gui, tmp_path, monkeypatch):
        """globalcmd install prompts on a PATH conflict; nothing can reply."""
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(add_to_path=True, backend="own"))
        gc = [c for c in cmds if "localm.globalcmd" in c]
        assert gc and "--yes" in gc[0], f"{gc} can block on stdin"

    def test_the_install_is_recorded(self, gui, tmp_path, monkeypatch):
        """Without this, uninstall cannot remove what setup created."""
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(backend="own", shortcut="none"))
        rec = [c for c in cmds if "localm.install_manifest" in c]
        assert len(rec) == 1, "nothing records what was installed"
        assert "record" in rec[0]
        assert str(tmp_path / ".venv") in rec[0]
        # The data step recorded the folder itself; the final record must not
        # overwrite what it found.
        assert "--data-dir" not in rec[0] and "--data-created" not in rec[0]
        assert Path(_record(tmp_path)["data_dir"]) == tmp_path / "home"

    def test_the_environment_is_recorded_as_soon_as_it_exists(
            self, gui, tmp_path, monkeypatch):
        """An install that stops later can then still be uninstalled."""
        (tmp_path / ".python").mkdir()
        monkeypatch.setattr(gui, "_run", _creates_venv(tmp_path))
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        _step(gui, gui.Plan(), "Creating the Python environment").run(lambda s: None)
        rec = _record(tmp_path)
        assert Path(rec["venv"]) == (tmp_path / ".venv").resolve()
        assert rec["runtime_contained"] is True
        assert Path(rec["python_dir"]) == (tmp_path / ".python").resolve()

    def test_the_linux_launcher_entry_is_recorded(self, gui, tmp_path, monkeypatch):
        """make-launcher writes LocaLM.desktop into the folder on Linux."""
        (tmp_path / "LocaLM.desktop").write_text("[Desktop Entry]\n", encoding="utf-8")
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="own"))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert rec[rec.index("--file") + 1] == str(tmp_path / "LocaLM.desktop")

    def test_the_recorded_shortcut_is_the_one_created(
            self, gui, tmp_path, monkeypatch):
        monkeypatch.setattr(gui, "make_shortcut",
                            lambda plan, emit: str(tmp_path / "LocaLM.lnk"))
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(backend="own", shortcut="launcher"))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert rec[rec.index("--shortcut") + 1] == str(tmp_path / "LocaLM.lnk")

    def test_the_portable_home_is_recorded_even_when_it_already_existed(
            self, gui, tmp_path, monkeypatch):
        """An earlier step can create ./home first; ./home is the install's own
        folder either way."""
        (tmp_path / "home").mkdir()
        _commands_for(gui, monkeypatch, gui.Plan(backend="own"))
        assert Path(_record(tmp_path)["data_dir"]) == tmp_path / "home"
        assert (tmp_path / "home" / ".localm-data").is_file()

    def test_the_record_step_notes_the_uv_cache(self, gui, tmp_path, monkeypatch):
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="own"))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert "--note-uv-cache" in rec

    def test_the_tooling_inside_the_folder_is_recorded(
            self, gui, tmp_path, monkeypatch):
        """On Portable the tooling lives inside the folder, so uninstall has to
        know about it."""
        (tmp_path / ".python").mkdir()
        (tmp_path / ".uv").mkdir()
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(backend="own", portable_store=True))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert "--runtime-contained" in rec
        assert rec[rec.index("--python-dir") + 1] == str(tmp_path / ".python")
        assert rec[rec.index("--uv-dir") + 1] == str(tmp_path / ".uv")
        assert "--cache-dir" not in rec, "a directory that does not exist"

    def test_a_shared_install_never_records_tooling_left_in_the_folder(
            self, gui, tmp_path, monkeypatch):
        """setup.bat's Shared choice records no tooling inside the folder, so a
        .python or .uv left by an earlier Portable install is not claimed."""
        (tmp_path / ".python").mkdir()
        (tmp_path / ".uv").mkdir()
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(backend="own", portable_store=False))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert "--runtime-contained" not in rec
        assert "--python-dir" not in rec and "--uv-dir" not in rec

    def test_nothing_outside_the_folder_is_ever_claimed(
            self, gui, tmp_path, monkeypatch):
        """Uninstall must never delete a runtime other installs share, so a
        folder holding none of its own tooling records none."""
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(backend="own", portable_store=False))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert "--runtime-contained" not in rec
        assert "--python-dir" not in rec
        assert "--cache-dir" not in rec

    def test_the_hf_stack_comes_from_the_hf_extra_not_an_inline_pin(
            self, gui, monkeypatch):
        """A non-gfx103x backend's torch install must resolve the HF stack
        from pyproject's [hf] extra, matching setup.sh/setup.bat, never from
        its own inline transformers[ specifier."""
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="cuda"),
                             spec="torch torchvision --index-url https://x")
        hf_install = [c for c in cmds if any(".[hf" in part for part in c)]
        assert len(hf_install) == 1, f"expected one [hf] install, found {hf_install}"
        assert ".[hf,audio]" in hf_install[0]
        assert not any(part.startswith("transformers[") for part in hf_install[0]), (
            f"an inline transformers[ specifier is back: {hf_install[0]}")


    def test_the_hf_install_is_held_to_the_torch_the_pytorch_step_left(
            self, gui, monkeypatch):
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="cuda"),
                             spec="torch torchvision --torch-backend=cu126")
        hf = next(i for i, c in enumerate(cmds) if any(".[hf" in part for part in c))
        pins = next(i for i, c in enumerate(cmds) if "torch-pins" in c)
        torch = next(i for i, c in enumerate(cmds) if "--torch-backend=cu126" in c)
        assert torch < pins < hf
        assert cmds[pins][1:] == ["-m", "localm.hwdetect", "torch-pins", "--out",
                                  gui.TORCH_PINS_FILE]
        assert Path(cmds[pins][0]).parent.parent == gui.ROOT / ".venv"
        assert cmds[hf][-2:] == ["-c", gui.TORCH_PINS_FILE]

    def test_the_bundled_rocm_build_is_installed_with_the_locked_packages(self, gui, monkeypatch):
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="amd-rocm"), spec="-e .[gpu]")
        at = next(i for i, c in enumerate(cmds) if ".[gpu,audio]" in c)
        assert cmds[at][-2:] == ["-c", gui.TORCH_PINS_FILE]
        assert cmds[at - 1][1:] == ["-m", "localm.hwdetect", "torch-pins", "--out",
                                    gui.TORCH_PINS_FILE, "--without-torch"]

    def test_a_failed_torch_pins_step_fails_the_pytorch_step(self, gui, monkeypatch):
        ran = []

        def fake_run(cmd, emit, plan, **kw):
            ran.append([str(c) for c in cmd])
            return 1 if "torch-pins" in ran[-1] else 0
        monkeypatch.setattr(gui, "_run", fake_run)
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        monkeypatch.setattr(gui, "torch_spec_for",
                            lambda b: ("torch torchvision --torch-backend=cu126", ""))
        monkeypatch.setattr(gui, "make_shortcut",
                            lambda plan, emit: str(gui.ROOT / "LocaLM.lnk"))
        monkeypatch.setattr(gui, "_query", lambda args: "queried")
        step = next(s for s in gui.build_steps(gui.Plan(backend="cuda")) if s.key == "torch")
        with pytest.raises(gui.StepFailed):
            step.run(lambda s: None)
        assert any("torch-pins" in c for c in ran)

    def test_a_failed_coupled_install_is_named_and_does_not_fail_the_pytorch_step(
            self, gui, monkeypatch):
        ran, said = [], []

        def fake_run(cmd, emit, plan, **kw):
            ran.append([str(c) for c in cmd])
            return 1 if "torch-coupled" in ran[-1] else 0
        monkeypatch.setattr(gui, "_run", fake_run)
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        monkeypatch.setattr(gui, "torch_spec_for",
                            lambda b: ("torch torchvision --torch-backend=cu126", ""))
        monkeypatch.setattr(gui, "make_shortcut",
                            lambda plan, emit: str(gui.ROOT / "LocaLM.lnk"))
        monkeypatch.setattr(gui, "_query", lambda args: "queried")
        step = next(s for s in gui.build_steps(gui.Plan(backend="cuda")) if s.key == "torch")
        step.run(said.append)
        assert any("timm / open_clip install failed" in m for m in said)
        assert not any("PyTorch stack did not install" in m for m in said)


class TestGlobalCommandConflict:
    """With another `localm` on PATH the window asks which one runs, as setup.bat
    and setup.sh do, and passes the answer to globalcmd."""

    def _install(self, gui, monkeypatch, conflict_lines, answer):
        asked = []

        def fake_ask(question):
            asked.append(question)
            return answer
        monkeypatch.setattr(gui, "ASK", fake_ask)
        ran = []

        def fake_run(cmd, emit, plan, **kw):
            ran.append([str(c) for c in cmd])
            return 0
        monkeypatch.setattr(gui, "_run", fake_run)
        monkeypatch.setattr(gui, "_query", lambda args: "queried")
        monkeypatch.setattr(gui, "_query_lines", lambda args: list(conflict_lines))
        monkeypatch.setattr(gui, "_record_now", lambda emit, **f: None)
        logged = []
        step = [s for s in gui.build_steps(gui.Plan(add_to_path=True, backend="own"))
                if s.label.startswith("Adding 'localm' to your PATH")][0]
        step.run(logged.append)
        installs = [c for c in ran if "localm.globalcmd" in c and "install" in c]
        return asked, installs, logged

    def test_the_answer_is_passed_and_nothing_is_kept_without_asking(self, gui, monkeypatch):
        asked, installs, _ = self._install(gui, monkeypatch, ["/usr/bin/localm"], "priority")
        assert len(asked) == 1 and asked[0]["kind"] == "choose"
        assert [c[0] for c in asked[0]["choices"]] == ["priority", "keep", "skip"]
        assert "/usr/bin/localm" in asked[0]["text"]
        assert len(installs) == 1
        assert installs[0][-2:] == ["--choice", "priority"] and "--yes" not in installs[0]

    def test_a_command_on_the_machine_path_is_never_offered_priority(self, gui, monkeypatch):
        asked, installs, _ = self._install(
            gui, monkeypatch, ["C:/Tools/localm.exe", "system-path"], "priority")
        assert [c[0] for c in asked[0]["choices"]] == ["keep", "skip"]
        assert installs[0][-2:] == ["--choice", "keep"]

    def test_neither_adds_nothing_and_is_not_a_failure(self, gui, monkeypatch):
        _, installs, logged = self._install(gui, monkeypatch, ["/usr/bin/localm"], "skip")
        assert installs == []
        assert any("Nothing added" in line for line in logged)

    def test_without_another_command_nothing_is_asked(self, gui, monkeypatch):
        asked, installs, _ = self._install(gui, monkeypatch, [], "priority")
        assert asked == []
        assert "--yes" in installs[0] and "--choice" not in installs[0]


class TestGlobalCommandExitCodes:
    """globalcmd exit 20 means the command WAS created and its directory was
    already on PATH. Both console installers record the shim on 20 and add
    --path-modified only on 0."""

    def test_the_command_is_recorded_when_path_already_had_its_directory(
            self, gui, tmp_path, monkeypatch):
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(add_to_path=True, backend="own"),
                             code_for={"localm.globalcmd": 20})
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert rec[rec.index("--command-shim") + 1] == "queried", (
            "the shim was created and is not recorded, so uninstall leaves it")
        assert "--path-modified" not in rec, (
            "exit 20 did not change PATH, so nothing should claim it did")

    def test_a_path_change_is_recorded_on_zero(self, gui, tmp_path, monkeypatch):
        cmds = _commands_for(gui, monkeypatch,
                             gui.Plan(add_to_path=True, backend="own"),
                             code_for={"localm.globalcmd": 0})
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert "--path-modified" in rec

    def test_a_real_failure_still_reaches_the_summary(
            self, gui, tmp_path, monkeypatch):
        monkeypatch.setattr(gui, "_run", lambda *a, **k: 1)
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        with pytest.raises(gui.StepFailed):
            _step(gui, gui.Plan(add_to_path=True, backend="own"),
                  "Adding 'localm'").run(lambda s: None)


class TestToolingLocation:
    """setup.sh and setup.bat pass --python-preference only-managed only for a
    contained install, so a shared one may reuse an existing Python."""

    def test_a_contained_install_forces_the_managed_python(
            self, gui, tmp_path, monkeypatch):
        venv_cmd = _commands_for(gui, monkeypatch,
                                 gui.Plan(backend="own", portable_store=True))[0]
        assert "--python-preference" in venv_cmd
        assert venv_cmd[venv_cmd.index("--python-preference") + 1] == "only-managed"

    def test_sharing_the_tooling_lets_uv_reuse_an_existing_python(
            self, gui, tmp_path, monkeypatch):
        venv_cmd = _commands_for(gui, monkeypatch,
                                 gui.Plan(backend="own", portable_store=False))[0]
        assert "--python-preference" not in venv_cmd, (
            "the shared choice never reaches uv, so it always downloads one")


class TestHonestFailures:
    """A step that failed is never reported as done."""

    def test_an_unanswerable_torch_probe_is_not_no_torch_needed(
            self, gui, monkeypatch):
        """The probe exiting non-zero says nothing about needing PyTorch."""
        class Failed:
            returncode = 3
            stdout = ""
            stderr = "ModuleNotFoundError: No module named 'localm'"
        monkeypatch.setattr(gui.subprocess, "run", lambda *a, **k: Failed())
        spec, problem = gui.torch_spec_for("cuda")
        assert spec is None
        assert "could not ask" in problem
        step = _step(gui, gui.Plan(backend="cuda"), "Installing PyTorch")
        with pytest.raises(gui.StepFailed) as e:
            step.run(lambda s: None)
        assert "could not ask" in str(e.value)

    def test_a_genuinely_torch_free_backend_still_says_so(
            self, gui, monkeypatch):
        monkeypatch.setattr(gui, "torch_spec_for", lambda b: (None, ""))
        lines = []
        _step(gui, gui.Plan(backend="vulkan"), "Installing PyTorch").run(lines.append)
        assert any("No PyTorch stack needed" in line for line in lines)

    def test_a_failed_torch_install_reaches_the_summary(self, gui, monkeypatch):
        """It used to scroll past in the log and end on an unqualified success."""
        monkeypatch.setattr(gui, "torch_spec_for", lambda b: ("torch", ""))
        monkeypatch.setattr(gui, "_run", lambda *a, **k: 1)
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        with pytest.raises(gui.StepFailed) as e:
            _step(gui, gui.Plan(backend="cuda"), "Installing PyTorch").run(
                lambda s: None)
        assert "PyTorch" in str(e.value)

    def test_a_failed_path_step_reaches_the_summary(self, gui, monkeypatch):
        monkeypatch.setattr(gui, "_run", lambda *a, **k: 1)
        monkeypatch.setattr(gui, "find_uv", lambda root: "uv")
        with pytest.raises(gui.StepFailed):
            _step(gui, gui.Plan(add_to_path=True, backend="own"),
                  "Adding 'localm'").run(lambda s: None)


class TestBackendMenu:
    """hwdetect can recommend metal and hip, and setup_llama accepts both."""

    def test_every_offered_backend_is_one_the_provisioner_accepts(self, gui):
        from localm import setup_llama
        for key, _ in gui.backend_choices():
            if key == "own":
                continue
            assert key in setup_llama.BACKENDS, f"{key} is not a real backend"

    def test_metal_is_offered_on_macos_and_nowhere_else(self, gui, monkeypatch):
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "arm64")
        monkeypatch.setattr(gui.sys, "platform", "darwin")
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        assert "metal" in [k for k, _ in gui.backend_choices()]
        monkeypatch.setattr(gui.sys, "platform", "win32")
        monkeypatch.setattr(gui, "IS_WINDOWS", True)
        assert "metal" not in [k for k, _ in gui.backend_choices()]

    @pytest.mark.parametrize("arch, expected", [
        ("arm64", ["cpu", "metal", "own"]),
        ("x64", ["cpu", "own"]),
    ])
    def test_macos_offers_only_backends_with_a_macos_build(self, gui, monkeypatch,
                                                           arch, expected):
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
        monkeypatch.setattr(gui.sys, "platform", "darwin")
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        assert [k for k, _ in gui.backend_choices()] == expected

    def test_arm64_linux_offers_only_backends_with_an_arm64_build(self, gui, monkeypatch):
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "arm64")
        monkeypatch.setattr(gui.sys, "platform", "linux")
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        assert [k for k, _ in gui.backend_choices()] == ["vulkan", "cuda", "cpu", "own"]

    def test_the_x64_lists_for_a_card_that_was_not_read(self, gui, monkeypatch):
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
        monkeypatch.setattr(gui.sys, "platform", "linux")
        assert [k for k, _ in gui.backend_choices()] == [
            "vulkan", "hip", "cuda", "sycl", "cpu", "own"]
        monkeypatch.setattr(gui.sys, "platform", "win32")
        assert [k for k, _ in gui.backend_choices()] == [
            "vulkan", "amd-rocm", "hip", "cuda", "sycl", "cpu", "own"]

    def test_hip_is_offered(self, gui):
        """An AMD box with a ROCm toolkit is recommended hip by hwdetect."""
        assert "hip" in [k for k, _ in gui.backend_choices()]

    def test_sycl_is_offered_on_x64_windows_and_linux(self, gui, monkeypatch):
        # sycl has an upstream x64 asset for both win32 and linux, so it is
        # offered on both; it is not auto-recommended on Linux.
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
        monkeypatch.setattr(gui.sys, "platform", "linux")
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        assert "sycl" in [k for k, _ in gui.backend_choices()]
        monkeypatch.setattr(gui.sys, "platform", "win32")
        monkeypatch.setattr(gui, "IS_WINDOWS", True)
        assert "sycl" in [k for k, _ in gui.backend_choices()]

    def test_the_menu_can_show_whatever_hwdetect_recommends(self, gui, monkeypatch):
        """A recommendation with no matching row leaves the group unselected."""
        from localm import hwdetect
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "arm64")
        monkeypatch.setattr(gui.sys, "platform", "darwin")
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        mac = {k for k, _ in gui.backend_choices()}
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
        monkeypatch.setattr(gui.sys, "platform", "win32")
        monkeypatch.setattr(gui, "IS_WINDOWS", True)
        win = {k for k, _ in gui.backend_choices()}
        import inspect
        import re
        src = (inspect.getsource(hwdetect.recommended_install_backend)
               + inspect.getsource(hwdetect._hardware_install_backend))
        for rec in set(re.findall(r'return "([a-z-]+)"', src)):
            assert rec in mac or rec in win, f"nothing offers {rec}"


class TestPluginChoices:
    def test_the_picker_reads_the_real_catalog(self, gui):
        from localm.plugins import catalog
        offered = [n for n, _ in gui.plugin_choices()]
        assert offered, "no optional features are offered"
        assert offered == [n for n in catalog.names()
                           if n not in catalog.preinstalled() and catalog.offered(n)]

    def test_exllama_follows_the_machine(self, gui, monkeypatch):
        from localm.plugins import catalog
        monkeypatch.setattr(catalog, "_nvidia_linux", lambda: False)
        assert "exllama" not in [n for n, _ in gui.plugin_choices()]
        monkeypatch.setattr(catalog, "_nvidia_linux", lambda: True)
        assert "exllama" in [n for n, _ in gui.plugin_choices()]

    def test_chat_is_never_offered_because_it_is_always_installed(self, gui):
        assert "chat" not in [n for n, _ in gui.plugin_choices()]

    def test_the_recommended_set_matches_the_console_installer(self, gui):
        from localm.cli import plugins as cli_plugins
        assert set(gui.RECOMMENDED_PLUGINS) == set(cli_plugins._SETUP_DEFAULTS)


class TestPosixShortcut:
    def test_the_launcher_choice_is_honoured(self, gui, tmp_path, monkeypatch):
        """It used to write the same GUI entry whatever the user picked."""
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        entry = home / ".local/share/applications" / gui.MENU_ENTRY
        gui.make_shortcut(gui.Plan(shortcut="launcher"), lambda s: None)
        launcher = entry.read_text(encoding="utf-8")
        gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        straight = entry.read_text(encoding="utf-8")
        assert launcher != straight, "both choices wrote the same entry"
        assert "localm-launcher.sh" in launcher
        assert launcher.count("Exec=") == 1

    def test_a_quote_in_the_path_is_escaped_for_powershell(
            self, gui, tmp_path, monkeypatch):
        """An unescaped quote ends the PowerShell string early and the command
        fails to parse. A folder under a name like O'Brien reaches this."""
        if not gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", True)
        root = tmp_path / "O'Brien" / "localm"
        root.mkdir(parents=True)
        monkeypatch.setattr(gui, "ROOT", root)
        seen = {}

        class Done:
            stdout = "C:\\Users\\x\\Desktop\\LocaLM.lnk"

        def fake(cmd, **kw):
            seen["ps"] = cmd[-1]
            return Done()

        monkeypatch.setattr(gui.subprocess, "run", fake)
        gui.make_shortcut(gui.Plan(shortcut="launcher"), lambda s: None)
        ps = seen["ps"]
        assert "O''Brien" in ps, ps
        assert "O'Brien'" not in ps.replace("O''Brien", "")

    def test_the_written_path_is_returned_for_the_manifest(
            self, gui, tmp_path, monkeypatch):
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        written = gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        assert written and Path(written).is_file()
        # One entry only: the manifest carries a single shortcut path, so a
        # second file written here could never be removed on uninstall.
        assert not (home / "Desktop" / "LocaLM.desktop").exists()

    def test_categories_matches_the_console_installer(
            self, gui, tmp_path, monkeypatch):
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        entry = home / ".local/share/applications" / gui.MENU_ENTRY
        text = entry.read_text(encoding="utf-8")
        assert "Categories=Utility;Development;Science;\n" in text

    def test_icon_prefers_the_svg_when_both_assets_exist(
            self, gui, tmp_path, monkeypatch):
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        assets = tmp_path / "assets"
        assets.mkdir()
        (assets / "localm.svg").write_bytes(b"")
        (assets / "localm.ico").write_bytes(b"")
        gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        entry = home / ".local/share/applications" / gui.MENU_ENTRY
        text = entry.read_text(encoding="utf-8")
        assert f"Icon={(assets / 'localm.svg').as_posix()}\n" in text

    def test_icon_falls_back_to_the_ico_when_only_that_exists(
            self, gui, tmp_path, monkeypatch):
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        assets = tmp_path / "assets"
        assets.mkdir()
        (assets / "localm.ico").write_bytes(b"")
        gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        entry = home / ".local/share/applications" / gui.MENU_ENTRY
        text = entry.read_text(encoding="utf-8")
        assert f"Icon={(assets / 'localm.ico').as_posix()}\n" in text

    def test_no_icon_line_when_neither_asset_exists(
            self, gui, tmp_path, monkeypatch):
        if gui.IS_WINDOWS:
            monkeypatch.setattr(gui, "IS_WINDOWS", False)
        home = tmp_path / "h"
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: home))
        gui.make_shortcut(gui.Plan(shortcut="gui"), lambda s: None)
        entry = home / ".local/share/applications" / gui.MENU_ENTRY
        text = entry.read_text(encoding="utf-8")
        assert "Icon=" not in text


# --------------------------------------------------------------------------- #
#  The data-folder text box                                                    #
# --------------------------------------------------------------------------- #

class TestCustomFolderText:
    """The typing-side predicate the path_var write-trace consults."""

    def test_nonempty_text_means_the_custom_option(self, gui):
        assert gui._is_custom_folder_text("D:/Models") is True

    def test_empty_text_leaves_the_choice_alone(self, gui):
        assert gui._is_custom_folder_text("") is False
        assert gui._is_custom_folder_text("   ") is False


# --------------------------------------------------------------------------- #
#  The dialogue                                                                #
# --------------------------------------------------------------------------- #

@pytest.fixture()
def wizard(gui):
    """A real Tk wizard, skipped where there is no display to build one on."""
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        yield gui.Wizard(root, tk, ttk, filedialog)
    finally:
        root.destroy()


def _to_page(wizard, title):
    """Click Next until the page called *title* shows; its index."""
    for _ in range(len(wizard.pages)):
        if wizard.pages[wizard.index][0] == title:
            return wizard.index
        wizard.next_page()
    raise AssertionError(f"never reached the {title!r} page")


class TestWizard:
    """It is a multi-page dialogue, so every question actually gets asked."""

    def test_it_has_a_page_per_group_of_questions(self, wizard):
        titles = [t for t, _ in wizard.pages]
        assert titles == ["Python tooling", "Inference runtime", "Where things live",
                          "Optional features", "Options", "Installing"]

    def test_next_and_back_walk_the_pages(self, wizard):
        assert wizard.index == 0
        wizard.next_page()
        assert wizard.index == 1
        wizard.next_page()
        assert wizard.index == 2
        wizard.prev_page()
        assert wizard.index == 1
        wizard.prev_page()
        assert wizard.index == 0

    def test_back_does_nothing_on_the_first_page(self, wizard):
        wizard.prev_page()
        assert wizard.index == 0

    def test_the_last_question_page_installs_rather_than_advancing(
            self, wizard, monkeypatch):
        started = []
        monkeypatch.setattr(wizard, "start_install", lambda: started.append(True))
        for _ in range(len(wizard.pages)):
            wizard.next_page()
        assert started, "the dialogue never reaches the install"

    def test_an_empty_custom_data_folder_is_refused_without_advancing(
            self, wizard):
        here = _to_page(wizard, "Where things live")
        wizard.portable_var.set(False)
        wizard.path_var.set("")
        wizard.next_page()
        assert wizard.index == here, "advanced with no data folder chosen"
        assert "folder" in wizard.status.cget("text")

    @pytest.mark.parametrize("which, says", [
        ("relative", "is not a full path"),
        ("install folder", "cannot be the data folder"),
        ("a file", "is a file, not a folder"),
    ])
    def test_an_unsafe_custom_data_folder_is_refused_on_its_page(
            self, wizard, gui, tmp_path, which, says):
        plain = tmp_path.parent / f"{tmp_path.name}-plain.txt"
        plain.write_text("x", encoding="utf-8")
        path = {"relative": "some/data",
                "install folder": str(gui.ROOT),
                "a file": str(plain)}[which]
        here = _to_page(wizard, "Where things live")
        wizard.portable_var.set(False)
        wizard.path_var.set(path)
        wizard.next_page()
        assert wizard.index == here, f"advanced with {which} as the data folder"
        assert says in wizard.status.cget("text")

    def test_a_safe_custom_data_folder_goes_on_and_writes_nothing(self, wizard, tmp_path):
        target = tmp_path.parent / f"{tmp_path.name}-elsewhere" / "data"
        here = _to_page(wizard, "Where things live")
        wizard.portable_var.set(False)
        wizard.path_var.set(str(target))
        wizard.next_page()
        assert wizard.index == here + 1
        assert not target.exists()

    def test_typing_a_data_folder_selects_the_custom_option(self, wizard):
        _to_page(wizard, "Where things live")
        wizard.path_var.set("D:/Models")
        assert wizard.portable_var.get() is False
        assert wizard.current_plan().portable_data is False
        assert wizard.current_plan().data_path == "D:/Models"

    def test_choosing_portable_after_typing_is_not_overridden(self, wizard):
        _to_page(wizard, "Where things live")
        wizard.path_var.set("D:/Models")
        assert wizard.portable_var.get() is False
        wizard.portable_var.set(True)
        assert wizard.current_plan().portable_data is True

    def test_an_answer_survives_leaving_its_page(self, wizard):
        _to_page(wizard, "Inference runtime")
        wizard.backend_var.set("cpu")
        wizard.next_page()
        wizard.prev_page()
        assert wizard.backend_var.get() == "cpu"
        assert wizard.current_plan().backend == "cpu"

    def test_every_page_feeds_the_plan(self, wizard):
        wizard.backend_var.set("cpu")
        wizard.store_var.set(False)
        wizard.appwin_var.set(True)
        wizard.path_cmd_var.set(True)
        wizard.shortcut_var.set("gui")
        wizard.deps_var.set(False)
        for name in wizard.plugin_vars:
            wizard.plugin_vars[name].set(False)
        if "coder" in wizard.plugin_vars:
            wizard.plugin_vars["coder"].set(True)
        plan = wizard.current_plan()
        assert plan.backend == "cpu"
        assert plan.portable_store is False
        assert plan.app_window is True
        assert plan.add_to_path is True
        assert plan.shortcut == "gui"
        assert plan.plugin_deps is False
        assert plan.plugins == ("coder",)

    def test_the_default_plan_matches_the_console_recommendation(self, wizard, gui):
        assert set(wizard.current_plan().plugins) == set(gui.RECOMMENDED_PLUGINS)

    def test_a_fresh_folder_opens_on_the_install_questions(self, wizard):
        assert wizard.mode == "install" and wizard.index == 0


# --------------------------------------------------------------------------- #
#  Uninstalling from the window                                                #
# --------------------------------------------------------------------------- #

class _Answer:
    """A messagebox stand-in that records the question and answers it."""

    def __init__(self, yes=True):
        self.yes = yes
        self.asked = []
        self.told = []

    def askyesno(self, title, message, **kw):
        self.asked.append(message)
        return self.yes

    def showinfo(self, title, message):
        self.told.append(message)


@pytest.fixture()
def installed(gui, tmp_path, monkeypatch):
    """A recorded Portable install in the throwaway ROOT, with the machine
    (home folder, user PATH, process list) kept out of reach."""
    from localm import globalcmd
    from localm import install_manifest as im
    home = tmp_path / "userhome"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    for var in ("APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(home))
    monkeypatch.setattr(globalcmd, "_win_read_user_path", lambda: ("", 2))
    monkeypatch.setattr(globalcmd, "_win_write_user_path", lambda v, t: None)
    monkeypatch.setattr(im, "list_processes", lambda: [])
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / ".localm-venv").write_text("", encoding="utf-8")
    for name in (".python", ".cache", ".uv"):
        (tmp_path / name).mkdir()
    lib = tmp_path / "runtime" / "localm_llama_runtime" / "lib"
    lib.mkdir(parents=True)
    (lib / "llama.dll").write_bytes(b"x")
    im.record(tmp_path, venv=str(tmp_path / ".venv"), lib_dir=str(lib),
              runtime_contained=True, python_dir=str(tmp_path / ".python"),
              cache_dir=str(tmp_path / ".cache"), uv_dir=str(tmp_path / ".uv"))
    data = im.prepare_data(tmp_path, portable=True)
    (data / "chats").mkdir()
    return {"lib": lib, "data": data}


@pytest.fixture()
def uninstall_wizard(gui, installed):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    root = build_tk_root(tk.Tk)
    root.withdraw()
    answer = _Answer()
    try:
        yield gui.Wizard(root, tk, ttk, filedialog, messagebox=answer), answer, root
    finally:
        root.destroy()


def _wait(wizard, root, timeout=60):
    import time
    deadline = time.monotonic() + timeout
    while wizard.installing and time.monotonic() < deadline:
        root.update()
        time.sleep(0.05)
    root.update()
    assert not wizard.installing, "the uninstall never finished"


def test_a_repair_offers_the_data_folder_in_use(gui, installed, tmp_path):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    from localm import install_manifest as im
    custom = tmp_path / "my data"
    im.prepare_data(tmp_path, data_dir=str(custom))
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=_Answer())
        assert wizard.portable_var.get() is False
        assert wizard.current_plan().data_path == str(custom)
    finally:
        root.destroy()


def test_a_repair_of_a_portable_install_stays_portable(uninstall_wizard, tmp_path):
    wizard, _, _ = uninstall_wizard
    assert wizard.portable_var.get() is True
    assert wizard.current_plan().portable_data is True


class TestUninstallFromTheWindow:
    def test_an_existing_install_opens_on_repair_or_uninstall(self, uninstall_wizard):
        wizard, _, _ = uninstall_wizard
        assert wizard.mode == "choose"
        assert wizard.choice_var.get() == "repair"

    def test_repair_goes_to_the_install_questions_and_back_returns(self, uninstall_wizard):
        wizard, _, _ = uninstall_wizard
        wizard.next_page()
        assert wizard.mode == "install" and wizard.index == 0
        wizard.prev_page()
        assert wizard.mode == "choose"

    def test_the_uninstall_page_shows_what_will_go(self, uninstall_wizard, installed, tmp_path):
        wizard, _, _ = uninstall_wizard
        wizard.choice_var.set("uninstall")
        wizard.next_page()
        assert wizard.mode == "uninstall"
        plan = wizard.plan_text.get("1.0", "end")
        assert "Will be removed:" in plan
        assert str(installed["lib"] / "llama.dll") in plan
        assert "KEPT:" in plan
        wizard.purge_var.set(True)
        wizard._refresh_plan()
        assert "WILL BE DELETED:" in wizard.plan_text.get("1.0", "end")
        wizard.prev_page()
        assert wizard.mode == "choose"

    def test_uninstall_removes_the_install_and_leaves_the_runtime_for_the_script(
            self, uninstall_wizard, installed, tmp_path, gui):
        wizard, answer, root = uninstall_wizard
        wizard.choice_var.set("uninstall")
        wizard.next_page()
        wizard.next_page()                              # the Uninstall button
        _wait(wizard, root)
        assert answer.asked and "saved data is kept" in answer.asked[0]
        assert wizard.exit_code == gui.EXIT_FINISH_UNINSTALL
        assert not (installed["lib"] / "llama.dll").exists()
        assert (installed["data"] / "chats").is_dir()
        assert (tmp_path / ".python").is_dir()          # still running the window
        names = (tmp_path / ".localm-uninstall-pending").read_text(encoding="ascii").split()
        assert sorted(names) == [".cache", ".python", ".uv", ".venv"]

    def test_deleting_the_saved_data_too(self, uninstall_wizard, installed):
        wizard, answer, root = uninstall_wizard
        wizard.choice_var.set("uninstall")
        wizard.next_page()
        wizard.purge_var.set(True)
        wizard.next_page()
        _wait(wizard, root)
        assert "DELETED" in answer.asked[0]
        assert not installed["data"].exists()

    def test_saying_no_changes_nothing(self, uninstall_wizard, installed):
        wizard, answer, _ = uninstall_wizard
        answer.yes = False
        wizard.choice_var.set("uninstall")
        wizard.next_page()
        wizard.next_page()
        assert not wizard.installing and wizard.mode == "uninstall"
        assert (installed["lib"] / "llama.dll").exists()
        assert wizard.exit_code == 0

    @pytest.mark.parametrize("report, pending, expected", [
        ({"exit": 0}, True, "EXIT_FINISH_UNINSTALL"),
        ({"exit": 2}, True, "EXIT_FINISH_UNINSTALL_PARTIAL"),
        ({"exit": 2}, False, "EXIT_UNINSTALL_PARTIAL"),
        ({"exit": 0}, False, None),
        ({"exit": 1}, True, "EXIT_UNINSTALL_FAILED"),
        ({"exit": 3}, False, "EXIT_UNINSTALL_FAILED"),
        ({"exit": 4}, False, "EXIT_UNINSTALL_FAILED"),
        ({"exit": 1, "error": "boom"}, False, "EXIT_UNINSTALL_FAILED"),
    ])
    def test_each_uninstall_result_has_its_own_exit_code(
            self, uninstall_wizard, gui, tmp_path, report, pending, expected):
        wizard, _, _ = uninstall_wizard
        if pending:
            (tmp_path / ".localm-uninstall-pending").write_text(".venv\n", encoding="ascii")
        wizard.installing = True
        wizard._finish_uninstall(report)
        assert wizard.exit_code == (getattr(gui, expected) if expected else 0)
        assert not wizard.installing
        said = wizard.step_label.cget("text")
        if expected == "EXIT_UNINSTALL_FAILED":
            assert said == "Uninstall could not finish."
        else:
            assert (report["exit"] == 2) == ("were not deleted" in said), said

    def test_an_uninstall_that_keeps_saved_data_it_cannot_delete_says_so(
            self, gui, installed, tmp_path):
        """A data folder reached through a link is never deleted, so asking
        for the saved data to go leaves the window with the partial result."""
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        from localm import install_manifest as im
        real = tmp_path / "real-data"
        real.mkdir()
        link = tmp_path / "data-link"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(real), str(link))
        else:
            link.symlink_to(real, target_is_directory=True)
        im.prepare_data(tmp_path, data_dir=str(link))
        (link / "chats").mkdir()
        root = build_tk_root(tk.Tk)
        root.withdraw()
        try:
            wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=_Answer())
            wizard.choice_var.set("uninstall")
            wizard.next_page()
            wizard.purge_var.set(True)
            wizard.next_page()
            _wait(wizard, root)
            assert (real / "chats").is_dir()
            assert wizard.exit_code == gui.EXIT_FINISH_UNINSTALL_PARTIAL
            assert "were not deleted" in wizard.step_label.cget("text")
        finally:
            root.destroy()

    def test_the_window_cannot_be_closed_while_the_uninstall_runs(self, uninstall_wizard):
        """Runs the handler the window manager calls when the window is closed."""
        wizard, answer, root = uninstall_wizard
        wizard.installing = True
        wizard.mode = "uninstalling"
        root.tk.call(root.protocol("WM_DELETE_WINDOW"))
        assert root.winfo_exists()
        assert len(answer.told) == 1 and "still running" in answer.told[0]

    def test_the_window_closes_when_no_uninstall_is_running(self, gui, installed):
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        root = build_tk_root(tk.Tk)
        root.withdraw()
        answer = _Answer()
        wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=answer)
        wizard.installing = True                    # an install, not an uninstall
        root.tk.call(root.protocol("WM_DELETE_WINDOW"))
        assert answer.told == []
        with pytest.raises(tk.TclError):
            root.winfo_exists()

    def test_the_window_cannot_be_closed_while_the_install_runs(self, gui, installed):
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        root = build_tk_root(tk.Tk)
        root.withdraw()
        answer = _Answer()
        wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=answer)
        try:
            wizard.install_running = True
            root.tk.call(root.protocol("WM_DELETE_WINDOW"))
            assert root.winfo_exists()
            assert len(answer.told) == 1 and "Setup is still running" in answer.told[0]
            wizard._finish(None)
            assert wizard.install_running is False
        finally:
            root.destroy()


def test_a_repair_says_when_the_data_folder_in_use_is_unavailable(gui, installed, tmp_path):
    """The folder the install uses is kept as the choice, and the location page
    says it is not available instead of silently choosing another one."""
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    from localm import install_manifest as im
    custom = tmp_path / "offline drive" / "data"
    im.prepare_data(tmp_path, data_dir=str(custom))
    shutil.rmtree(custom.parent)
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=_Answer())
        assert wizard.missing_data == str(custom)
        assert wizard.portable_var.get() is False
        assert wizard.current_plan().data_path == str(custom)
        location = dict(wizard.pages)["Where things live"]
        texts = [w.cget("text") for w in location.winfo_children()
                 if w.winfo_class() == "TLabel"]
        warning = [t for t in texts if "is not available right now" in t]
        assert len(warning) == 1 and warning[0].startswith("[!]")
        assert str(custom) in warning[0]
        styles = [str(w.cget("style")) for w in location.winfo_children()
                  if w.winfo_class() == "TLabel"
                  and "is not available right now" in w.cget("text")]
        assert styles == ["Warn.TLabel"]
    finally:
        root.destroy()


def test_a_repair_with_its_data_folder_present_shows_no_warning(uninstall_wizard):
    wizard, _, _ = uninstall_wizard
    assert wizard.missing_data == ""
    location = dict(wizard.pages)["Where things live"]
    texts = [w.cget("text") for w in location.winfo_children()
             if w.winfo_class() == "TLabel"]
    assert not any("is not available right now" in t for t in texts)


# --------------------------------------------------------------------------- #
#  Following the system's dark or light mode                                   #
# --------------------------------------------------------------------------- #

_MAC_STYLE = ("defaults", "read", "-g", "AppleInterfaceStyle")
_GNOME_SCHEME = ("gsettings", "get", "org.gnome.desktop.interface", "color-scheme")
_GNOME_GTK = ("gsettings", "get", "org.gnome.desktop.interface", "gtk-theme")


def _runner(outputs, calls=None):
    """A command runner answering from outputs (argv tuple -> stdout); None
    for any other command."""
    def run(argv):
        if calls is not None:
            calls.append(tuple(argv))
        return outputs.get(tuple(argv))
    return run


class TestThemeDetection:
    def test_windows_dark_apps_mean_dark(self, gui):
        assert gui.detect_theme(env={}, platform="win32",
                                read_windows=lambda: 0) == "dark"

    def test_windows_light_apps_mean_light(self, gui):
        assert gui.detect_theme(env={}, platform="win32",
                                read_windows=lambda: 1) == "light"

    def test_windows_without_the_setting_means_light(self, gui):
        def missing():
            raise FileNotFoundError(2, "The system cannot find the file specified")
        assert gui.detect_theme(env={}, platform="win32",
                                read_windows=missing) == "light"

    def test_macos_dark_mode_means_dark(self, gui):
        calls = []
        run = _runner({_MAC_STYLE: "Dark\n"}, calls)
        assert gui.detect_theme(env={}, platform="darwin", run=run) == "dark"
        assert calls == [_MAC_STYLE]

    def test_macos_without_the_setting_means_light(self, gui):
        assert gui.detect_theme(env={}, platform="darwin",
                                run=_runner({})) == "light"

    def test_gnome_prefer_dark_means_dark(self, gui):
        run = _runner({_GNOME_SCHEME: "'prefer-dark'\n"})
        assert gui.detect_theme(env={}, platform="linux", run=run) == "dark"

    def test_gnome_prefer_light_means_light_whatever_the_gtk_theme(self, gui):
        run = _runner({_GNOME_SCHEME: "'prefer-light'\n",
                       _GNOME_GTK: "'Adwaita-dark'\n"})
        assert gui.detect_theme(env={}, platform="linux", run=run) == "light"

    @pytest.mark.parametrize("scheme", ["'default'\n", None])
    def test_a_dark_gtk_theme_means_dark_without_a_colour_scheme(self, gui, scheme):
        outputs = {_GNOME_GTK: "'Adwaita-Dark'\n"}
        if scheme is not None:
            outputs[_GNOME_SCHEME] = scheme
        assert gui.detect_theme(env={}, platform="linux",
                                run=_runner(outputs)) == "dark"

    def test_no_dark_setting_means_light(self, gui):
        run = _runner({_GNOME_SCHEME: "'default'\n", _GNOME_GTK: "'Adwaita'\n"})
        assert gui.detect_theme(env={}, platform="linux", run=run) == "light"
        assert gui.detect_theme(env={}, platform="linux",
                                run=_runner({})) == "light"

    @pytest.mark.parametrize("value,expected", [("dark", "dark"),
                                                ("LIGHT", "light"),
                                                (" Dark ", "dark")])
    def test_localm_theme_wins_without_asking_the_system(self, gui, value, expected):
        asked = []

        def read():
            asked.append(True)
            return 0 if expected == "light" else 1

        assert gui.detect_theme(env={gui.THEME_ENV: value}, platform="win32",
                                read_windows=read) == expected
        assert asked == []

    @pytest.mark.parametrize("value", ["", "blue", "auto"])
    def test_any_other_localm_theme_value_is_ignored(self, gui, value):
        assert gui.detect_theme(env={gui.THEME_ENV: value}, platform="win32",
                                read_windows=lambda: 0) == "dark"

    def test_the_real_environment_is_read(self, gui, monkeypatch):
        monkeypatch.setenv("LOCALM_THEME", "dark")
        assert gui.detect_theme(platform="win32", read_windows=lambda: 1) == "dark"
        monkeypatch.setenv("LOCALM_THEME", "light")
        assert gui.detect_theme(platform="win32", read_windows=lambda: 0) == "light"

    @pytest.mark.parametrize("platform", ["win32", "darwin", "linux"])
    def test_a_reader_that_fails_means_light(self, gui, platform):
        def broken(*_args):
            raise RuntimeError("reader broke")
        assert gui.detect_theme(env={}, platform=platform, read_windows=broken,
                                run=broken) == "light"


class TestCommandOutput:
    def test_the_output_of_a_command_that_succeeds(self, gui):
        out = gui._command_output([sys.executable, "-c", "print('Dark')"])
        assert out is not None and out.strip() == "Dark"

    def test_a_command_that_fails_gives_none(self, gui):
        assert gui._command_output(
            [sys.executable, "-c", "import sys; print('Dark'); sys.exit(1)"]) is None

    def test_a_missing_program_gives_none(self, gui, tmp_path):
        assert gui._command_output([str(tmp_path / "no-such-program")]) is None

    def test_a_command_that_hangs_gives_none_at_the_timeout(self, gui):
        import time
        started = time.monotonic()
        assert gui._command_output(
            [sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5) is None
        assert time.monotonic() - started < 30


@pytest.mark.skipif(sys.platform != "win32", reason="reads the Windows registry")
def test_the_windows_reader_matches_the_registry(gui):
    import subprocess
    proc = subprocess.run(
        ["reg", "query",
         r"HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
         "/v", "AppsUseLightTheme"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        with pytest.raises(OSError):
            gui._apps_use_light_theme()
        assert gui.detect_theme(env={}) == "light"
        return
    expected = int(proc.stdout.split()[-1], 16)
    assert gui._apps_use_light_theme() == expected
    assert gui.detect_theme(env={}) == ("dark" if expected == 0 else "light")


def _luminance(colour):
    """WCAG relative luminance of a #rrggbb colour."""
    channels = []
    for i in (1, 3, 5):
        c = int(colour[i:i + 2], 16) / 255
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b):
    """WCAG contrast ratio between two #rrggbb colours."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


_TEXT_PAIRS = [("text", "bg"), ("dim", "bg"), ("warn", "bg"),
               ("text", "surface"), ("text", "field"), ("on_accent", "accent")]
_CONTROL_PAIRS = [("outline", "bg"), ("accent", "field"), ("accent", "bg")]


class TestPalettes:
    def test_the_contrast_helper_gives_known_ratios(self):
        assert _contrast("#000000", "#ffffff") == pytest.approx(21.0)
        assert _contrast("#ffffff", "#777777") == pytest.approx(4.48, abs=0.01)
        assert _contrast("#123456", "#123456") == pytest.approx(1.0)

    def test_both_themes_name_the_same_colours(self, gui):
        assert set(gui.PALETTES) == {"dark", "light"}
        assert set(gui.PALETTES["dark"]) == set(gui.PALETTES["light"])

    def test_the_dark_theme_is_dark_and_the_light_theme_is_light(self, gui):
        dark, light = gui.PALETTES["dark"], gui.PALETTES["light"]
        assert _luminance(dark["bg"]) < 0.05 < _luminance(dark["text"])
        assert _luminance(light["bg"]) > 0.8 > _luminance(light["text"])

    @pytest.mark.parametrize("theme", ["dark", "light"])
    @pytest.mark.parametrize("fg,bg", _TEXT_PAIRS)
    def test_text_is_readable(self, gui, theme, fg, bg):
        p = gui.PALETTES[theme]
        ratio = _contrast(p[fg], p[bg])
        assert ratio >= 4.5, f"{theme}: {fg} on {bg} is {ratio:.2f}:1"

    @pytest.mark.parametrize("theme", ["dark", "light"])
    @pytest.mark.parametrize("fg,bg", _CONTROL_PAIRS)
    def test_control_edges_and_marks_are_visible(self, gui, theme, fg, bg):
        p = gui.PALETTES[theme]
        ratio = _contrast(p[fg], p[bg])
        assert ratio >= 3.0, f"{theme}: {fg} on {bg} is {ratio:.2f}:1"


def _tk_root():
    tk = pytest.importorskip("tkinter")
    root = build_tk_root(tk.Tk)
    root.withdraw()
    return root


def _all_widgets(widget):
    for child in widget.winfo_children():
        yield child
        yield from _all_widgets(child)


@pytest.fixture(params=["dark", "light"])
def themed(request, gui):
    """A real Tk wizard built with each theme forced: (wizard, style, palette)."""
    from tkinter import filedialog, ttk
    import tkinter as tk
    root = _tk_root()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog, theme=request.param)
        yield wizard, ttk.Style(root), gui.PALETTES[request.param]
    finally:
        root.destroy()


class TestThemedWindow:
    def test_the_window_uses_clam(self, themed):
        _, style, _ = themed
        assert style.theme_use() == "clam"

    def test_the_window_and_its_frames_take_the_background(self, themed):
        wizard, style, p = themed
        assert str(wizard.root.cget("background")) == p["bg"]
        assert style.lookup("TFrame", "background") == p["bg"]
        assert style.lookup("TLabel", "background") == p["bg"]
        assert style.lookup("TLabel", "foreground") == p["text"]

    def test_the_dim_and_warning_label_styles(self, themed):
        _, style, p = themed
        assert style.lookup("Dim.TLabel", "foreground") == p["dim"]
        assert style.lookup("Dim.TLabel", "background") == p["bg"]
        assert style.lookup("Warn.TLabel", "foreground") == p["warn"]
        assert style.lookup("Warn.TLabel", "background") == p["bg"]

    def test_no_label_keeps_a_fixed_colour(self, themed):
        wizard, _, _ = themed
        labels = [w for w in _all_widgets(wizard.root) if w.winfo_class() == "TLabel"]
        assert labels
        fixed = [(w.cget("text"), str(w.cget("foreground"))) for w in labels
                 if str(w.cget("foreground"))]
        assert fixed == []

    def test_subheadings_and_the_folder_path_use_the_dim_style(self, themed):
        wizard, _, _ = themed
        dim = [w.cget("text") for w in _all_widgets(wizard.root)
               if w.winfo_class() == "TLabel" and str(w.cget("style")) == "Dim.TLabel"]
        assert any(t.startswith("Both of these can stay inside this folder") for t in dim)
        assert any(t.endswith("home") for t in dim)

    def test_the_log_and_the_uninstall_list_use_the_palette(self, themed):
        wizard, _, p = themed
        for text in (wizard.log, wizard.plan_text):
            assert str(text.cget("background")) == p["surface"]
            assert str(text.cget("foreground")) == p["text"]
            assert str(text.cget("insertbackground")) == p["text"]
            assert str(text.cget("selectbackground")) == p["accent"]
            assert str(text.cget("selectforeground")) == p["on_accent"]

    def test_controls_use_the_palette(self, themed):
        _, style, p = themed
        assert style.lookup("TButton", "background") == p["surface"]
        assert style.lookup("TButton", "foreground") == p["text"]
        assert style.lookup("TEntry", "fieldbackground") == p["field"]
        assert style.lookup("TEntry", "foreground") == p["text"]
        assert style.lookup("TProgressbar", "background") == p["accent"]
        assert style.lookup("TProgressbar", "troughcolor") == p["field"]
        assert style.lookup("TScrollbar", "troughcolor") == p["bg"]
        for cls in ("TCheckbutton", "TRadiobutton"):
            assert style.lookup(cls, "foreground") == p["text"]
            assert style.lookup(cls, "indicatorbackground") == p["field"]
            assert style.lookup(cls, "indicatorforeground") == p["accent"]

    def test_hovered_pressed_and_disabled_controls_stay_in_the_palette(self, themed):
        _, style, p = themed
        for cls in ("TCheckbutton", "TRadiobutton", "TLabel", "TFrame"):
            assert style.lookup(cls, "background", ["active"]) == p["bg"]
        assert style.lookup("TButton", "background", ["active"]) == p["field"]
        assert style.lookup("TButton", "background", ["pressed"]) == p["border"]
        assert style.lookup("TButton", "background", ["disabled"]) == p["bg"]
        assert style.lookup("TButton", "foreground", ["disabled"]) == p["outline"]
        assert style.lookup("TScrollbar", "background", ["active"]) == p["field"]
        assert style.lookup("TEntry", "bordercolor", ["focus"]) == p["accent"]

    def test_every_widget_class_in_the_window_is_one_the_theme_styles(self, themed):
        wizard, _, _ = themed
        styled = {"TFrame", "TLabel", "TButton", "TCheckbutton", "TRadiobutton",
                  "TEntry", "TProgressbar", "TScrollbar", "Text"}
        classes = {w.winfo_class() for w in _all_widgets(wizard.root)}
        assert classes <= styled, f"not themed: {sorted(classes - styled)}"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_feature_list_warning_uses_the_warning_style(gui, monkeypatch, theme):
    import tkinter as tk
    from tkinter import filedialog, ttk
    monkeypatch.setattr(gui, "plugin_choices", lambda: [])
    root = _tk_root()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog, theme=theme)
        features = dict(wizard.pages)["Optional features"]
        warnings = [w for w in features.winfo_children()
                    if w.winfo_class() == "TLabel"
                    and "could not be read" in w.cget("text")]
        assert len(warnings) == 1
        assert str(warnings[0].cget("style")) == "Warn.TLabel"
    finally:
        root.destroy()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_window_follows_localm_theme_when_no_theme_is_given(
        gui, monkeypatch, theme):
    import tkinter as tk
    from tkinter import filedialog, ttk
    monkeypatch.setenv("LOCALM_THEME", theme)
    root = _tk_root()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog)
        assert wizard.theme == theme
        assert ttk.Style(root).lookup("TFrame", "background") == \
            gui.PALETTES[theme]["bg"]
    finally:
        root.destroy()


@pytest.mark.parametrize("theme,dark", [("dark", True), ("light", False)])
def test_the_window_asks_for_a_matching_title_bar(gui, monkeypatch, theme, dark):
    import tkinter as tk
    from tkinter import filedialog, ttk
    asked = []
    monkeypatch.setattr(gui, "set_title_bar_theme",
                        lambda root, want: asked.append((root, want)) or True)
    root = _tk_root()
    try:
        gui.Wizard(root, tk, ttk, filedialog, theme=theme)
        assert asked == [(root, dark)]
    finally:
        root.destroy()


class _FakeRoot:
    def __init__(self, idle_error=None):
        self.idle_error = idle_error
        self.idle = 0

    def update_idletasks(self):
        self.idle += 1
        if self.idle_error is not None:
            raise self.idle_error

    def winfo_id(self):
        return 4242


class _FakeWindll:
    """ctypes.windll stand-in recording DwmSetWindowAttribute calls as
    (hwnd, attribute, value, size)."""

    def __init__(self, parent=777, results=(0,), parent_error=None):
        self.calls = []
        self.parent_of = None
        fake = self

        class User32:
            def GetParent(self, window_id):
                if parent_error is not None:
                    raise parent_error
                fake.parent_of = window_id
                return parent

        class Dwmapi:
            def DwmSetWindowAttribute(self, hwnd, attribute, value, size):
                fake.calls.append((hwnd.value, attribute, value._obj.value, size))
                return results[min(len(fake.calls), len(results)) - 1]

        self.user32 = User32()
        self.dwmapi = Dwmapi()


_E_INVALIDARG = -2147024809


class TestTitleBar:
    @pytest.mark.parametrize("dark,value", [(True, 1), (False, 0)])
    def test_the_frame_window_is_asked_for_the_theme(self, gui, dark, value):
        root, windll = _FakeRoot(), _FakeWindll(parent=777)
        assert gui.set_title_bar_theme(root, dark, windll=windll) is True
        assert root.idle == 1
        assert windll.parent_of == 4242
        assert windll.calls == [(777, 20, value, 4)]

    def test_the_older_attribute_is_tried_when_the_current_one_is_refused(self, gui):
        windll = _FakeWindll(results=(_E_INVALIDARG, 0))
        assert gui.set_title_bar_theme(_FakeRoot(), True, windll=windll) is True
        assert [c[1] for c in windll.calls] == [20, 19]

    def test_a_title_bar_that_cannot_be_set_is_reported_not_raised(self, gui):
        refused = _FakeWindll(results=(_E_INVALIDARG,))
        assert gui.set_title_bar_theme(_FakeRoot(), True, windll=refused) is False
        assert [c[1] for c in refused.calls] == [20, 19]

        no_parent = _FakeWindll(parent_error=OSError("GetParent failed"))
        assert gui.set_title_bar_theme(_FakeRoot(), True, windll=no_parent) is False

        assert gui.set_title_bar_theme(
            _FakeRoot(idle_error=RuntimeError("window gone")), True,
            windll=_FakeWindll()) is False

    def test_no_frame_window_means_nothing_is_set(self, gui):
        windll = _FakeWindll(parent=0)
        assert gui.set_title_bar_theme(_FakeRoot(), True, windll=windll) is False
        assert windll.calls == []

    def test_other_systems_do_not_try(self, gui, monkeypatch):
        monkeypatch.setattr(gui, "IS_WINDOWS", False)
        root = _FakeRoot()
        assert gui.set_title_bar_theme(root, True) is False
        assert root.idle == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows title bars only")
@pytest.mark.parametrize("dark", [True, False])
def test_the_title_bar_setting_reaches_the_real_window(gui, dark):
    import ctypes
    root = _tk_root()
    try:
        assert gui.set_title_bar_theme(root, dark) is True
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        value = ctypes.c_int(-1)
        hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            ctypes.c_void_p(hwnd), 20, ctypes.byref(value), ctypes.sizeof(value))
        assert hr == 0
        assert value.value == int(dark)
    finally:
        root.destroy()


class TestContainedUv:
    """Portable means uv itself lives in the folder (setup.bat's wording), whatever
    uv the launcher used to open the window."""

    @staticmethod
    def _uv(directory, gui):
        directory.mkdir(parents=True, exist_ok=True)
        exe = directory / ("uv.exe" if gui.IS_WINDOWS else "uv")
        exe.write_bytes(b"")
        exe.chmod(0o755)
        return exe

    def test_portable_with_only_an_outside_uv_installs_the_contained_one_first(
            self, gui, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(self._uv(tmp_path / "sysbin", gui).parent))
        steps = gui.all_steps(gui.Plan(backend="own", portable_store=True))
        assert steps[0].label == "Installing uv into this folder"
        assert steps[0].key == "uv-portable" and steps[0].fatal
        assert [s.label for s in steps[1:]] == [s.label for s in gui.build_steps(
            gui.Plan(backend="own", portable_store=True))]

    def test_the_step_installs_into_the_folder_and_reports_a_failure(
            self, gui, tmp_path, monkeypatch):
        calls = []
        tool = gui.uv_tool()

        def fake(root, **kw):
            calls.append(Path(root))
            return self._uv(Path(root) / ".uv", gui)

        monkeypatch.setattr(tool, "bootstrap_uv", fake)
        gui.all_steps(gui.Plan(portable_store=True))[0].run(lambda s: None)
        assert calls == [tmp_path]

        def failing(root, **kw):
            raise tool.UvBootstrapError("offline")

        monkeypatch.setattr(tool, "bootstrap_uv", failing)
        shutil.rmtree(tmp_path / ".uv")
        with pytest.raises(gui.StepFailed, match="offline"):
            gui.all_steps(gui.Plan(portable_store=True))[0].run(lambda s: None)

    def test_no_step_when_the_contained_uv_is_already_there(self, gui, tmp_path):
        self._uv(tmp_path / ".uv", gui)
        assert gui.contained_uv_step(gui.Plan(portable_store=True)) is None

    def test_no_step_for_the_shared_choice(self, gui, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(self._uv(tmp_path / "sysbin", gui).parent))
        assert gui.contained_uv_step(gui.Plan(portable_store=False)) is None
        assert [s.label for s in gui.all_steps(gui.Plan(portable_store=False))] == [
            s.label for s in gui.build_steps(gui.Plan(portable_store=False))]

    def test_a_uv_outside_the_folder_is_reported_as_shared(self, gui, tmp_path, monkeypatch):
        own = self._uv(tmp_path.parent / (tmp_path.name + "-outside") / "sysbin", gui)
        monkeypatch.setenv("PATH", str(own.parent))
        assert Path(gui.shared_uv()).samefile(own)
        self._uv(tmp_path / ".uv", gui)
        assert gui.shared_uv() is None, "a contained uv wins and is not a shared one"

    def test_a_shared_uv_is_recorded_by_its_full_path(self, gui, tmp_path, monkeypatch):
        own = tmp_path / "sysbin" / "uv"
        monkeypatch.setattr(gui, "shared_uv", lambda: str(own))
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="own", portable_store=False))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert rec[rec.index("--uv-exe") + 1] == str(own)

    def test_a_contained_uv_is_recorded_as_uv_dir_and_not_as_a_shared_one(
            self, gui, tmp_path, monkeypatch):
        self._uv(tmp_path / ".uv", gui)
        cmds = _commands_for(gui, monkeypatch, gui.Plan(backend="own", portable_store=True))
        rec = [c for c in cmds if "localm.install_manifest" in c][0]
        assert rec[rec.index("--uv-dir") + 1] == str(tmp_path / ".uv")
        assert "--uv-exe" not in rec

    def test_the_launcher_preset_starts_the_window_on_shared(self, gui, monkeypatch):
        assert gui.STORE_ENV == "LOCALM_GUI_STORE"
        monkeypatch.setenv(gui.STORE_ENV, "shared")
        assert os.environ.get(gui.STORE_ENV) == "shared"

    def test_a_missing_uv_names_every_place_it_looked(self, gui, tmp_path, monkeypatch):
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        monkeypatch.setattr(gui.Path, "home", classmethod(lambda cls: tmp_path / "nohome"))
        with pytest.raises(gui.StepFailed) as ei:
            gui.uv_argv("venv")
        assert str(tmp_path / ".uv") in str(ei.value) and "PATH" in str(ei.value)


class TestLauncherStorePreset:
    """setup-gui.bat / setup-gui.sh pass the Portable or Shared answer to the window."""

    @staticmethod
    def _wizard(gui):
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        root = build_tk_root(tk.Tk)
        root.withdraw()
        return root, gui.Wizard(root, tk, ttk, filedialog)

    def test_the_window_starts_on_portable_by_default(self, gui, monkeypatch):
        monkeypatch.delenv(gui.STORE_ENV, raising=False)
        root, wizard = self._wizard(gui)
        try:
            assert wizard.store_var.get() is True
            assert wizard.current_plan().portable_store is True
        finally:
            root.destroy()

    def test_the_window_starts_on_shared_when_the_launcher_says_so(
            self, gui, tmp_path, monkeypatch):
        monkeypatch.setenv(gui.STORE_ENV, "shared")
        home = tmp_path.parent / f"{tmp_path.name}-home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        monkeypatch.setenv("PATH", str(tmp_path / "emptypath"))
        monkeypatch.delenv("XDG_BIN_HOME", raising=False)
        monkeypatch.delenv(gui.UV_ENV, raising=False)
        root, wizard = self._wizard(gui)
        try:
            assert wizard.store_var.get() is False
            assert wizard.current_plan().portable_store is False
        finally:
            root.destroy()


class _Errors:
    """A messagebox stand-in that records errors shown."""

    def __init__(self):
        self.errors = []

    def showerror(self, title, message):
        self.errors.append(message)


class TestToolingPage:
    """The first page asks Portable or Shared. Shared on the folder's own
    tooling ends the window with 46 or 47 for the launcher to open it again on
    the per-user uv."""

    @pytest.fixture()
    def home(self, gui, tmp_path, monkeypatch):
        for name in (gui.STORE_ENV, gui.UV_ENV, gui.UV_INSTALLED_ENV, gui.BOOTSTRAP_ENV,
                     gui.REPOINTED_ENV, gui.SPLASH_ENV, "XDG_BIN_HOME"):
            monkeypatch.delenv(name, raising=False)
        home = tmp_path.parent / f"{tmp_path.name}-home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        monkeypatch.setenv("PATH", str(tmp_path / "emptypath"))
        return home

    @staticmethod
    def _build(gui, monkeypatch, messagebox=None):
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        root = build_tk_root(tk.Tk)
        root.withdraw()
        destroyed = []
        monkeypatch.setattr(root, "destroy", lambda: destroyed.append(True), raising=False)
        wizard = gui.Wizard(root, tk, ttk, filedialog, messagebox=messagebox)
        return root, wizard, destroyed, tk

    @staticmethod
    def _folder_uv(gui, tmp_path, monkeypatch):
        exe = TestContainedUv._uv(tmp_path / ".uv", gui)
        monkeypatch.setenv(gui.UV_ENV, str(exe))
        return exe

    @staticmethod
    def _texts(widget) -> list:
        found, stack = [], [widget]
        while stack:
            w = stack.pop()
            stack.extend(w.winfo_children())
            try:
                found.append(str(w.cget("text")))
            except Exception:
                continue
        return found

    @staticmethod
    def _pump(root, done, timeout=30):
        import time
        deadline = time.monotonic() + timeout
        while not done() and time.monotonic() < deadline:
            root.update()
            time.sleep(0.02)
        root.update()

    def test_the_first_page_asks_the_tooling_question_in_the_spec_words(
            self, gui, home, monkeypatch):
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            assert wizard.pages[0][0] == "Python tooling" and wizard.index == 0
            texts = self._texts(wizard.pages[0][1])
            spec = gui.spec
            for said in (spec.TOOLING_STORE_TEXT, spec.TOOLING_PORTABLE_TEXT,
                         spec.tooling_shared_text(),
                         f"{spec.UV_MISSING_TEXT} {spec.UV_INSTALL_TEXT}"):
                assert said in texts, said
            assert wizard.get_uv_var.get() is spec.default_yes("uv-install")
        finally:
            tk.Tk.destroy(root)

    def test_building_the_window_and_going_on_with_portable_looks_up_no_uv(
            self, gui, home, monkeypatch):
        looked = []
        monkeypatch.setattr(gui, "window_runs_on_folder_tooling",
                            lambda: looked.append("folder tooling") or True)
        monkeypatch.setattr(gui.uv_tool(), "per_user_uv",
                            lambda root: looked.append("per-user uv"))
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            wizard.next_page()
            assert wizard.index == 1
            assert looked == [], f"a uv lookup ran without Shared chosen: {looked}"
            wizard.store_var.set(False)
            wizard._on_store_changed()
            assert looked == ["folder tooling", "per-user uv"]
        finally:
            tk.Tk.destroy(root)

    def test_portable_goes_on_without_ending_the_window(self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        root, wizard, destroyed, tk = self._build(gui, monkeypatch)
        try:
            wizard.next_page()
            assert wizard.index == 1 and wizard.exit_code == 0 and not destroyed
        finally:
            tk.Tk.destroy(root)

    def test_shared_with_a_per_user_uv_ends_the_window_for_the_launcher(
            self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        TestContainedUv._uv(home / ".local" / "bin", gui)
        root, wizard, destroyed, tk = self._build(gui, monkeypatch)
        try:
            wizard.store_var.set(False)
            wizard.next_page()
            assert wizard.exit_code == gui.EXIT_USE_SHARED_UV == 46
            assert destroyed, "the window stayed open"
        finally:
            tk.Tk.destroy(root)

    def test_the_install_question_shows_only_for_shared_with_no_per_user_uv(
            self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            assert wizard.get_uv_box.winfo_manager() == ""
            wizard.store_var.set(False)
            wizard._on_store_changed()
            assert wizard.get_uv_box.winfo_manager() == "pack"
            wizard.store_var.set(True)
            wizard._on_store_changed()
            assert wizard.get_uv_box.winfo_manager() == ""
        finally:
            tk.Tk.destroy(root)

    def test_shared_with_the_install_question_cleared_stays_and_says_why(
            self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        root, wizard, destroyed, tk = self._build(gui, monkeypatch)
        try:
            wizard.store_var.set(False)
            wizard.get_uv_var.set(False)
            wizard.next_page()
            assert wizard.index == 0 and wizard.exit_code == 0 and not destroyed
            assert wizard.status.cget("text") == gui.SHARED_NEEDS_UV
        finally:
            tk.Tk.destroy(root)

    def test_shared_installs_the_per_user_uv_and_then_ends_the_window(
            self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        tool = gui.uv_tool()
        calls = []

        def fake(root, **kw):
            calls.append(kw.get("shared"))
            return TestContainedUv._uv(home / ".local" / "bin", gui)

        monkeypatch.setattr(tool, "bootstrap_uv", fake)
        root, wizard, destroyed, tk = self._build(gui, monkeypatch)
        try:
            wizard.store_var.set(False)
            wizard.next_page()
            assert wizard.installing, "the window was not locked while uv installs"
            assert all(c.instate(["disabled"]) for c in wizard.tooling_controls), (
                "the choice could still be changed while uv installs")
            self._pump(root, lambda: destroyed)
            assert calls == [True]
            assert wizard.exit_code == gui.EXIT_USE_NEW_SHARED_UV == 47
            assert destroyed
        finally:
            tk.Tk.destroy(root)

    def test_a_failed_per_user_install_says_so_and_stays(self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        tool = gui.uv_tool()

        def failing(root, **kw):
            raise tool.UvBootstrapError("could not download the uv 9.9.9 installer: offline")

        monkeypatch.setattr(tool, "bootstrap_uv", failing)
        box = _Errors()
        root, wizard, destroyed, tk = self._build(gui, monkeypatch, messagebox=box)
        try:
            wizard.store_var.set(False)
            wizard.next_page()
            self._pump(root, lambda: not wizard.installing)
            assert not wizard.installing and not destroyed
            assert wizard.exit_code == 0 and wizard.index == 0
            assert "offline" in wizard.status.cget("text")
            assert box.errors and "offline" in box.errors[0]
            assert str(wizard.action.cget("state")) == "normal"
            assert not any(c.instate(["disabled"]) for c in wizard.tooling_controls)
        finally:
            tk.Tk.destroy(root)

    def test_shared_on_tooling_outside_the_folder_just_goes_on(
            self, gui, home, tmp_path, monkeypatch):
        outside = TestContainedUv._uv(home / ".local" / "bin", gui)
        monkeypatch.setenv(gui.UV_ENV, str(outside))
        root, wizard, destroyed, tk = self._build(gui, monkeypatch)
        try:
            wizard.store_var.set(False)
            wizard.next_page()
            assert wizard.index == 1 and wizard.exit_code == 0 and not destroyed
            assert wizard.current_plan().portable_store is False
        finally:
            tk.Tk.destroy(root)

    def test_a_reopened_window_starts_on_the_runtime_page_and_names_its_uv(
            self, gui, home, monkeypatch):
        outside = TestContainedUv._uv(home / ".local" / "bin", gui)
        monkeypatch.setenv(gui.UV_ENV, str(outside))
        monkeypatch.setenv(gui.STORE_ENV, "shared")
        monkeypatch.setenv(gui.REPOINTED_ENV, "1")
        monkeypatch.setenv(gui.UV_INSTALLED_ENV, "1")
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            assert wizard.mode == "install" and wizard.index == 1
            assert wizard.store_var.get() is False
            note = wizard.tooling_note.cget("text")
            assert str(outside) in note and "user PATH" in note
            wizard.prev_page()
            assert wizard.index == 0
        finally:
            tk.Tk.destroy(root)

    def test_the_page_names_what_the_launcher_put_in_the_folder(
            self, gui, home, tmp_path, monkeypatch):
        self._folder_uv(gui, tmp_path, monkeypatch)
        monkeypatch.setenv(gui.BOOTSTRAP_ENV, "uv python cache")
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            note = wizard.tooling_note.cget("text")
            for name in (".uv", ".python", ".cache"):
                assert str(tmp_path / name) in note, note
            assert "Shared removes them again" in note
        finally:
            tk.Tk.destroy(root)

    def test_nothing_put_in_the_folder_means_no_note(self, gui, home, monkeypatch):
        root, wizard, _, tk = self._build(gui, monkeypatch)
        try:
            assert wizard.tooling_note.cget("text") == ""
        finally:
            tk.Tk.destroy(root)


class TestBootstrapRecord:
    def test_a_portable_install_takes_the_launchers_folders_over(self, gui, tmp_path):
        record = tmp_path / gui.BOOTSTRAP_RECORD
        record.write_text("uv python cache\n", encoding="ascii")
        assert gui.take_over_bootstrap() == ""
        assert not record.exists()

    def test_no_record_is_nothing_to_do(self, gui, tmp_path):
        assert gui.take_over_bootstrap() == ""

    def test_starting_a_portable_install_removes_the_record_and_shared_keeps_it(
            self, gui, tmp_path, monkeypatch):
        tk = pytest.importorskip("tkinter")
        from tkinter import filedialog, ttk
        for name in (gui.STORE_ENV, gui.UV_ENV, gui.BOOTSTRAP_ENV, gui.REPOINTED_ENV):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(gui, "begin_journal", lambda emit: {})
        monkeypatch.setattr(gui, "window_steps", lambda plan, resume: [])
        monkeypatch.setattr(gui.threading, "Thread",
                            lambda *a, **kw: type("T", (), {"start": lambda self: None})())
        record = tmp_path / gui.BOOTSTRAP_RECORD
        for portable, kept in ((False, True), (True, False)):
            record.write_text("uv\n", encoding="ascii")
            root = build_tk_root(tk.Tk)
            root.withdraw()
            try:
                wizard = gui.Wizard(root, tk, ttk, filedialog)
                wizard.store_var.set(portable)
                wizard.start_install()
                assert record.exists() is kept, f"portable={portable}"
            finally:
                root.destroy()


class TestWindowPlacement:
    @pytest.mark.parametrize("screen, window", [((1520, 823), (676, 639)),
                                                ((1366, 768), (676, 639)),
                                                ((1920, 1080), (676, 639))])
    def test_the_window_opens_centred_above_the_taskbar(self, gui, screen, window):
        x, y = gui.window_position(*screen, *window)
        assert abs((x + window[0] / 2) - screen[0] / 2) <= 1
        assert y >= 0 and y + window[1] <= screen[1] - 40

    def test_a_window_taller_than_the_screen_keeps_its_title_bar_on_screen(self, gui):
        assert gui.window_position(800, 500, 676, 639) == (62, 0)

    def test_the_window_is_placed_after_it_is_brought_to_front(self, gui):
        import inspect
        source = inspect.getsource(gui.main)
        assert source.index("bring_to_front(root)") < source.index("place_on_screen(root)")


class TestSplash:
    def test_the_getting_ready_file_in_the_folder_is_removed(self, gui, tmp_path):
        marker = tmp_path / (gui.SPLASH_PREFIX + "1")
        marker.write_bytes(b"")
        assert gui.close_splash({gui.SPLASH_ENV: str(marker)}) is True
        assert not marker.exists()

    @pytest.mark.parametrize("where", ["elsewhere", "other name"])
    def test_any_other_file_is_left_alone(self, gui, tmp_path, where):
        if where == "elsewhere":
            target = tmp_path.parent / f"{tmp_path.name}-x" / (gui.SPLASH_PREFIX + "1")
            target.parent.mkdir()
        else:
            target = tmp_path / "notes.txt"
        target.write_bytes(b"keep")
        assert gui.close_splash({gui.SPLASH_ENV: str(target)}) is False
        assert target.read_bytes() == b"keep"

    def test_no_file_named_is_nothing_to_do(self, gui):
        assert gui.close_splash({}) is False


def test_cpu_only_selects_the_cpu_runtime_and_gpu_brings_the_recommendation_back(
        gui, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    from localm import hwdetect, runtime_location
    monkeypatch.setattr(gui, "detect_machine", lambda: hwdetect.Detection(vendors=["nvidia"]))
    monkeypatch.setattr(runtime_location, "installed_record", lambda: ("", ""))
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog)
        assert wizard.gpu_var.get() is True and wizard.current_plan().backend == "cuda"
        wizard.gpu_var.set(False)
        wizard._on_gpu_toggled()
        assert wizard.current_plan().backend == "cpu"
        wizard.gpu_var.set(True)
        wizard._on_gpu_toggled()
        assert wizard.current_plan().backend == "cuda"
        for backend, ticked in (("cpu", False), ("vulkan", True), ("cpu", False), ("own", True)):
            wizard.backend_var.set(backend)
            assert wizard.gpu_var.get() is ticked, backend
    finally:
        root.destroy()


@pytest.mark.parametrize("installed, backend, keep_choice", [
    (("cpu", "", ""), "cuda", False), (("vulkan", "", "cuda"), "cuda", False),
    (("vulkan", "", ""), "vulkan", False), (("vulkan", "", "sycl"), "cuda", False),
    (("vulkan", "", "cpu"), "cuda", True),
    (("custom", "", ""), "own-build", False)])
def test_the_window_preselects_what_enter_takes_and_ticks_the_gpu_box(
        gui, monkeypatch, installed, backend, keep_choice):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk

    from localm import hwdetect, runtime_location
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(gui, "detect_machine", lambda: hwdetect.Detection(vendors=["nvidia"]))
    monkeypatch.setattr(runtime_location, "installed_record", lambda: installed)
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog)
        plan = wizard.current_plan()
        assert (plan.backend, plan.keep_choice) == (backend, keep_choice)
        assert wizard.gpu_var.get() is True
    finally:
        root.destroy()


@pytest.mark.parametrize("plan, args", [
    (dict(backend="vulkan"), ["--backend", "vulkan"]),
    (dict(backend="vulkan", keep_choice=True), ["--backend", "vulkan", "--keep-choice"]),
    (dict(backend="own-build"), ["--yes"])])
def test_the_window_hands_setup_llama_the_entrys_options(gui, monkeypatch, plan, args):
    calls = []
    monkeypatch.setattr(gui, "_run", lambda cmd, *a, **k: calls.append(cmd) or 0)
    monkeypatch.setattr(gui, "installed_backend", lambda root: "custom"
                        if plan["backend"] == "own-build" else plan["backend"])
    _step(gui, gui.Plan(**plan), f"Provisioning the {plan['backend']}").run(lambda s: None)
    assert calls[0][1:] == ["setup-llama", *args]


def test_an_own_build_that_does_not_load_ends_with_the_recommended_one(gui, monkeypatch):
    said = []
    monkeypatch.setattr(gui, "_run", lambda cmd, *a, **k: 1)
    monkeypatch.setattr(gui, "detect_machine", lambda: None)
    monkeypatch.setattr(gui, "recommended_backend", lambda det: "cuda")
    monkeypatch.setattr(gui, "ask_yes", lambda *a, **k: True)
    with pytest.raises(gui.StepFailed, match="setup-llama --backend cuda"):
        _step(gui, gui.Plan(backend="own-build"), "Provisioning the own-build").run(said.append)
    assert "Your own llama.cpp build did not pass the load test. It stays installed." in said[0]


def test_the_retry_after_a_failure_keeps_the_recorded_choice(gui, monkeypatch):
    hints = []
    monkeypatch.setattr(gui, "_run", lambda cmd, *a, **k: 1)
    monkeypatch.setattr(gui, "runtime_failed", lambda emit, retry, detail: hints.append(retry))
    monkeypatch.setattr(gui, "installed_backend", lambda root: "vulkan")
    for keep in (False, True):
        _step(gui, gui.Plan(backend="vulkan", keep_choice=keep), "Provisioning the vulkan").run(
            lambda s: None)
    assert [h.split("setup-llama ")[1] for h in hints] == [
        "--backend vulkan --force", "--backend vulkan --force --keep-choice"]


class TestReportProblem:
    """The window offers a bug report when setup could not finish, as the console
    installers do; nothing is sent without a second yes."""

    def _reporter(self, gui, *, says_where=True):
        script = gui.reporter_script()
        script.parent.mkdir(parents=True, exist_ok=True)
        saved = "print('SAVED_REPORT=' + sys.argv[0] + '.md')\n" if says_where else ""
        script.write_text("import sys\nprint('REPORTER', ' '.join(sys.argv[1:]))\n"
                          "if '--save-only' in sys.argv:\n    " + (saved or "pass\n"),
                          encoding="utf-8")
        return str(script) + ".md"

    def test_yes_then_send_sends_the_one_saved_report(self, gui):
        saved = self._reporter(gui)
        asked, logged = [], []

        def confirm(text, default, buttons=()):
            asked.append((text, default))
            return True
        code = gui.report_problem("setup broke", "uv exited 2", confirm, logged.append)
        assert code == 0
        assert asked[0] == ("Report this problem to the maintainer (no GitHub account "
                            "needed)?", gui.spec.default_yes("report-problem"))
        assert asked[1] == ("Send this report so the problem can be fixed? It will be public: "
                            "anyone can read it on GitHub.", False)
        runs = [line for line in logged if line.startswith("REPORTER")]
        assert runs == ["REPORTER --summary setup broke --detail uv exited 2 --save-only",
                        "REPORTER --summary setup broke --detail uv exited 2 "
                        f"--send-saved {saved} --confirmed"]
        assert not [line for line in logged if line.startswith("SAVED_REPORT=")]

    def _net_off_reporter(self, gui):
        script = gui.reporter_script()
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(
            "import sys\nprint('REPORTER', ' '.join(sys.argv[1:]))\n"
            "if '--save-only' in sys.argv:\n    print('SAVED_REPORT=' + sys.argv[0] + '.md')\n"
            "elif '--send-anyway' not in sys.argv:\n    sys.exit(3)\n",
            encoding="utf-8")
        return str(script) + ".md"

    @pytest.mark.parametrize("anyway", [True, False])
    def test_network_off_asks_to_send_anyway_and_defaults_to_no(self, gui, anyway):
        saved = self._net_off_reporter(gui)
        asked, logged = [], []

        def confirm(text, default, buttons=()):
            asked.append((text, default))
            return anyway if len(asked) == 3 else True
        code = gui.report_problem("s", "d", confirm, logged.append)
        assert len(asked) == 3
        assert "Send this one report anyway?" in asked[2][0]
        assert "Network access stays off" in asked[2][0]
        assert asked[2][1] is False
        runs = [line for line in logged if line.startswith("REPORTER")]
        if anyway:
            assert code == 0
            assert runs[-1] == f"REPORTER --summary s --detail d --send-saved {saved} --send-anyway"
        else:
            assert code == 3
            assert not [line for line in runs if "--send-anyway" in line]

    def test_the_net_off_exit_code_matches_the_reporter(self, gui):
        path = _REPO_ROOT / "scripts" / "report_issue.py"
        spec = importlib.util.spec_from_file_location("report_issue_exit_pin", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert gui._NET_OFF_EXIT == mod.NET_OFF_EXIT

    def test_saved_but_not_sent_without_the_second_yes(self, gui):
        self._reporter(gui)
        answers = iter([True, False])
        logged = []
        gui.report_problem("s", "d", lambda t, d, b=(): next(answers), logged.append)
        assert [line for line in logged if "--send-saved" in line] == []
        assert len([line for line in logged if line.startswith("REPORTER")]) == 1

    def test_a_reporter_that_does_not_say_where_it_saved_is_not_asked_to_send(self, gui):
        self._reporter(gui, says_where=False)
        asked, logged = [], []
        code = gui.report_problem("s", "d", lambda t, d, b=(): asked.append(t) or True,
                                  logged.append)
        assert code == 1
        assert len(asked) == 1
        assert any("cannot be sent from here" in line for line in logged)

    def test_no_runs_nothing(self, gui):
        self._reporter(gui)
        logged = []
        assert gui.report_problem("s", "d", lambda t, d, b=(): False, logged.append) is None
        assert logged == []

    def test_without_the_reporter_nothing_is_asked(self, gui):
        asked = []
        assert gui.report_problem("s", "d", lambda t, d, b=(): asked.append(t) or True,
                                  lambda s: None) is None
        assert asked == []


def test_the_problem_report_runs_off_the_window_thread(gui, monkeypatch):
    import queue
    import threading
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    threads, done = [], threading.Event()

    def fake_report(summary, detail, confirm, emit):
        threads.append(threading.current_thread())
        done.set()
        return 0
    monkeypatch.setattr(gui, "report_problem", fake_report)
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog)
        wizard.lines = queue.Queue()
        wizard._start_report("setup broke")
        assert done.wait(10)
        assert threads and threads[0] is not threading.main_thread()
    finally:
        root.destroy()


# --------------------------------------------------------------------------- #
#  LOCALM_HOME names the folder localm uses, whatever is chosen here           #
# --------------------------------------------------------------------------- #

def _widget_texts(widget):
    for child in widget.winfo_children():
        try:
            yield str(child.cget("text"))
        except Exception:
            pass
        yield from _widget_texts(child)


def test_the_data_step_names_the_folder_localm_home_points_at(gui, tmp_path, monkeypatch):
    env_home = tmp_path / "from-env"
    monkeypatch.setenv("LOCALM_HOME", str(env_home))
    out = []
    _step(gui, gui.Plan(portable_data=True), "Recording").run(out.append)
    assert out[0] == f"Data directory: {env_home} (set by LOCALM_HOME)"
    assert str(tmp_path / "home") in out[1] and "LOCALM_HOME is not set" in out[1]


def test_the_data_step_names_the_chosen_folder_without_localm_home(gui, tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    out = []
    _step(gui, gui.Plan(portable_data=True), "Recording").run(out.append)
    assert out == [f"Data directory: {tmp_path / 'home'} (portable)"]


@pytest.mark.parametrize("env_set", [True, False])
def test_the_data_folder_page_and_closing_page_name_the_folder(gui, tmp_path, monkeypatch,
                                                              env_set):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    env_home = tmp_path / "from-env"
    if env_set:
        monkeypatch.setenv("LOCALM_HOME", str(env_home))
    else:
        monkeypatch.delenv("LOCALM_HOME", raising=False)
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        wizard = gui.Wizard(root, tk, ttk, filedialog)
        page = dict(wizard.pages)["Where things live"]
        noted = [t for t in _widget_texts(page) if str(env_home) in t]
        assert bool(noted) is env_set
        _step(gui, gui.Plan(portable_data=True), "Recording").run(lambda _l: None)
        wizard._finish(None)
        closing = str(wizard.data_label.cget("text"))
        used = env_home if env_set else tmp_path / "home"
        assert closing.splitlines()[0].startswith(f"Data directory: {used}")
    finally:
        root.destroy()
