#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM graphical installer - the windowed alternative to setup.bat/setup.sh.

Run by `setup-gui.bat` (Windows) or `setup-gui.sh` via:

    uv run --no-project --isolated --python 3.12 python installer/gui.py

SEPARATE FROM THE INSTALL IT CREATES. This script is not part of the `localm`
package and never imports the installed distribution: it runs on a managed
CPython that uv provides, before `.venv` exists, and imports only stdlib-only
modules from this source tree: `localm.setup_spec` (the questions, defaults,
backend menu and plugin list every setup variant shares), `localm.hwdetect`,
`localm.uv_tool` and `localm.install_manifest`.

DEPENDENCIES: none. tkinter ships with the managed CPython uv installs, so the
window costs nothing to provision. If tkinter is genuinely unavailable the
launcher scripts fall back to the console installer and say why.

WHAT IT DOES is exactly what setup.bat's prompts decide, in setup.bat's own
order and with its own commands: create (or keep) the venv, install localm
and the native-runtime wheel, install the PyTorch stack that matches the
chosen backend, provision llama.cpp, record where data lives, build the
launcher, optionally create a desktop shortcut, optionally put `localm` on
PATH, and install the chosen plugins. The first page asks the tooling question
(Portable or Shared). The launcher opens the window on the folder's own uv and
Python; choosing Shared there ends the window with EXIT_USE_SHARED_UV or
EXIT_USE_NEW_SHARED_UV once the per-user uv is in place, and the launcher
removes what it put in the folder and opens the window again on that uv.
Questions setup-llama asks while it runs are shown as dialogs.

When setup has run in the folder before, it first offers to repair the
install or uninstall it. Uninstall runs localm.install_manifest in the window
and leaves the Python runtime the window runs on to setup-gui.bat /
setup-gui.sh, which remove it after the window closes (exit code 42).
"""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _update_gate() -> None:
    """Wait for an unfinished update of this install or undo it, before anything of localm
    is imported, then start this file anew, which may have been replaced."""
    if ("LOCALM_GATE" in os.environ
            or not os.path.lexists(ROOT / ".localm-update" / "job.json")):
        os.environ.pop("LOCALM_GATE", None)
        return
    code = subprocess.call([sys.executable, "-I", "-S",
                            str(ROOT / "scripts" / "update_gate.pyw")])
    if code == 0:
        code = subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                               env={**os.environ, "LOCALM_GATE": "1"})
    sys.exit(code)


if __name__ == "__main__":
    os.environ["LOCALM_SETUP"] = "1"
    _update_gate()
from localm import selfcmd  # noqa: E402
from localm import setup_spec as spec  # noqa: E402

APP_NAME = "LocaLM"
PYVER = "3.12"

# Set by setup-gui.bat / setup-gui.sh: the choice the tooling page starts on
# ("portable" or "shared"), the full path of the uv in use, "1" when the window
# installed that uv at its per-user location, what the launcher put into the
# folder to open the window (space-separated: uv, python, cache), "1" when the
# window was opened again on the per-user uv after Shared was chosen, and the
# file whose removal closes the launcher's "getting ready" window.
STORE_ENV = "LOCALM_GUI_STORE"
UV_ENV = "LOCALM_GUI_UV"
UV_INSTALLED_ENV = "LOCALM_GUI_UV_INSTALLED"
BOOTSTRAP_ENV = "LOCALM_GUI_BOOTSTRAP"
REPOINTED_ENV = "LOCALM_GUI_REPOINTED"
SPLASH_ENV = "LOCALM_GUI_SPLASH"
SPLASH_PREFIX = ".localm-setup-starting-"
# The file setup-gui.bat sends this window's output to when there is no console.
LOG_ENV = "LOCALM_GUI_LOG"
# What the launcher put into the folder and no install has taken over yet; a
# Portable install takes those folders over, so it is removed when one starts.
BOOTSTRAP_RECORD = ".localm-gui-bootstrap"

# Exit codes telling the launcher that Shared was chosen on the tooling page and
# the per-user uv is in place: 46 when it was already there, 47 when this
# window installed it.
EXIT_USE_SHARED_UV = 46
EXIT_USE_NEW_SHARED_UV = 47

TOOLING_PAGE = "Python tooling"
SHARED_NEEDS_UV = ("Shared needs uv at its per-user location: tick the box to install it, "
                   "or choose Portable.")


def launcher_store() -> str:
    """The choice the tooling page starts on: "portable" or "shared" from the
    launcher, the spec's default otherwise."""
    value = os.environ.get(STORE_ENV, "").strip().lower()
    return value if value in ("portable", "shared") else spec.default_choice("tooling-store")


def launcher_bootstrap() -> list[str]:
    """What the launcher put into the folder to open this window, in the order
    uv, python, cache; only those three names are read from BOOTSTRAP_ENV."""
    named = os.environ.get(BOOTSTRAP_ENV, "").split()
    return [n for n in ("uv", "python", "cache") if n in named]


def window_runs_on_folder_tooling() -> bool:
    """Whether this window runs on tooling inside the folder: the uv in use, or
    the interpreter running this script, lies inside ROOT."""
    tool = uv_tool()
    exe = find_uv(ROOT)
    return bool((exe and tool.is_inside(exe, ROOT)) or tool.is_inside(sys.executable, ROOT))


def take_over_bootstrap() -> str:
    """Remove ROOT/BOOTSTRAP_RECORD: a Portable install keeps the folders the
    launcher put there. Returns an empty string, or a warning line when the
    file is there and could not be removed."""
    try:
        (ROOT / BOOTSTRAP_RECORD).unlink(missing_ok=True)
    except OSError as e:
        return (f"[!] Could not remove {ROOT / BOOTSTRAP_RECORD} ({e}); choosing Shared in a "
                "later setup removes the uv, Python and cache folders in this folder.")
    return ""


def close_splash(env=None) -> bool:
    """Remove the launcher's "getting ready" file (SPLASH_ENV) so its window
    closes. Only a file directly in ROOT whose name starts with SPLASH_PREFIX is
    removed. Returns True when a file was removed; never raises."""
    env = os.environ if env is None else env
    value = env.get(SPLASH_ENV, "").strip()
    if not value:
        return False
    path = Path(value)
    try:
        if (not path.name.startswith(SPLASH_PREFIX)
                or os.path.normcase(str(path.parent.resolve()))
                != os.path.normcase(str(ROOT.resolve()))):
            return False
        path.unlink()
    except OSError:
        return False
    return True

# Exit codes telling setup-gui.bat / setup-gui.sh how an uninstall in the window
# ended. 42 and 43: the Python runtime folders named in
# .localm-uninstall-pending are theirs to remove now that the window has closed;
# 43 and 44: something the user asked to delete was kept; 45: the uninstall did
# not finish.
EXIT_FINISH_UNINSTALL = 42
EXIT_FINISH_UNINSTALL_PARTIAL = 43
EXIT_UNINSTALL_PARTIAL = 44
EXIT_UNINSTALL_FAILED = 45

BASE_EXTRAS = spec.BASE_EXTRAS


def backend_rows(det=None) -> list:
    """The list of runtimes for the machine *det* (an ``hwdetect.Detection``; None:
    one whose card could not be read), from localm.setup_spec: the console list's
    entries and headings, with the recommended entry named instead of numbered."""
    from localm import hwdetect, runtime_location
    det = hwdetect.Detection(probe_ok=False) if det is None else det
    return spec.backend_rows(det, installed=runtime_location.installed_record(), numbered=False)


def backend_choices(det=None) -> list[tuple]:
    """``(backend, text)`` for every entry of :func:`backend_rows`, in its order."""
    return [(r.key, r.text if r.key == spec.OWN else
             f"{r.key} - {r.text}" + (f"   {r.mark}" if r.mark else ""))
            for r in backend_rows(det) if r.key]


RECOMMENDED_PLUGINS = spec.RECOMMENDED_PLUGINS


def plugin_choices() -> list[tuple]:
    """(name, description) for every plugin setup offers
    (localm.setup_spec.setup_plugins). Returns an empty list when the catalog
    cannot be read, and the Features page says so."""
    try:
        return spec.setup_plugins()
    except Exception:
        return []


# Answers questions the steps ask: called with a question dict (kind "confirm"
# or "choose", text, default, and for "choose" the choices) and returns the
# answer string. None answers every question with its default. The window sets
# it while an install runs.
ASK: Optional[Callable[[dict], str]] = None


def ask(question: dict) -> str:
    """The answer to *question* from ASK, or its default when ASK is unset or
    fails."""
    if ASK is not None:
        try:
            answer = ASK(question)
        except Exception:
            answer = None
        if answer is not None:
            return str(answer)
    return str(question.get("default", ""))


def ask_yes(qid: str, text: str) -> bool:
    """A yes/no question with the spec default of *qid*."""
    default = "y" if spec.default_yes(qid) else "n"
    return ask({"kind": "confirm", "id": qid, "text": text,
                "default": default}).strip().lower()[:1] == "y"

IS_WINDOWS = sys.platform == "win32"

#: What the app window needs on Linux, as setup.sh says it.
LINUX_APP_WINDOW_NOTE = ("On Linux the app window needs a couple of small base Qt/X11 "
                         "runtime libraries (e.g. libxcb-cursor0) that are commonly already "
                         "present on a desktop install. If the window fails to open, "
                         "localm gui still works - just via the browser.")

#: The global-command option, naming what it changes on this platform.
GLOBAL_COMMAND_TEXT = ("Make 'localm' runnable from any terminal (adds .\\bin to your "
                       "user PATH)" if IS_WINDOWS else
                       "Make 'localm' runnable from any terminal (symlink into "
                       "~/.local/bin, which is added to your shell startup files when it "
                       "is not on PATH)")


def venv_bin(root: Path) -> Path:
    return root / ".venv" / ("Scripts" if IS_WINDOWS else "bin")


def venv_python(root: Path) -> Path:
    return venv_bin(root) / ("python.exe" if IS_WINDOWS else "python")


def uv_tool():
    """localm.uv_tool from this source tree (stdlib only, so it imports on the
    window's own interpreter)."""
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from localm import uv_tool as module
    return module


def find_uv(root: Path) -> Optional[str]:
    """The full path of the uv to run, or None if there is none.

    The uv the launcher chose (LOCALM_GUI_UV) when it names an existing file;
    otherwise the same lookup the updater uses (localm.uv_tool.find_uv): the
    contained copy in the folder, the shared uv the install record names, a uv
    on PATH, then Astral's default install directories. Every uv invocation and
    the entry check below both go through this, so a uv that starts the
    installer is always a uv the steps can run. See tests/test_installer_gui.py
    TestUvResolution."""
    chosen = os.environ.get(UV_ENV, "").strip()
    if chosen and os.path.isfile(chosen):
        return chosen
    return uv_tool().find_uv(root)


def install_manifest():
    """localm.install_manifest from this source tree (stdlib only, so it
    imports on the window's own interpreter)."""
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from localm import install_manifest as im
    return im


def existing_install(root: Path) -> bool:
    """Whether setup has run in *root* before: an install record, or an
    environment carrying setup's marker."""
    return ((root / ".localm-install.json").is_file()
            or (root / ".venv" / ".localm-venv").is_file())


def _tooling_fields(root: Path, portable: bool = True) -> dict:
    """install_manifest.record() keywords for the tooling folders inside
    *root*; empty when there are none or the tooling is shared."""
    fields = {}
    if not portable:
        return fields
    for key, name in (("python_dir", ".python"), ("cache_dir", ".cache"),
                      ("uv_dir", ".uv")):
        if (root / name).exists():
            fields[key] = str(root / name)
    if fields:
        fields["runtime_contained"] = True
    return fields


def detect_machine():
    """This machine's ``hwdetect.Detection``, imported straight out of this source
    tree. Never raises: a detection that fails is one whose card could not be read."""
    sys.path.insert(0, str(ROOT))
    from localm import hwdetect
    try:
        return hwdetect.detect(venv=ROOT / ".venv")
    except Exception as e:
        return hwdetect.Detection(probe_ok=False, probe_error=str(e))


def recommended_backend(det) -> str:
    """The backend localm recommends for the machine *det*."""
    from localm import hwdetect
    return hwdetect.recommended_install_backend(det)


def torch_spec_for(backend: str) -> tuple:
    """The PyTorch install arguments for *backend*, from the SAME policy
    setup.bat consults (`python -m localm.hwdetect torch-args`).

    Returns (spec, problem). A spec of None with an empty problem means this
    machine needs no torch stack. A non-empty problem means the policy could
    not be asked, which is never reported as "no torch needed"."""
    try:
        out = subprocess.run(
            [sys.executable, "-m", "localm.hwdetect", "torch-args", backend],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    except Exception as e:
        return None, f"could not ask which PyTorch build this machine needs: {e}"
    if out.returncode != 0:
        detail = (out.stderr or "").strip().splitlines()
        return None, ("could not ask which PyTorch build this machine needs "
                      f"(exited {out.returncode}"
                      + (f": {detail[-1]}" if detail else "") + ")")
    return ((out.stdout or "").strip() or None), ""


# The constraints file the step after the PyTorch install uses (relative to ROOT;
# localm.hwdetect.TORCH_PINS_FILE).
TORCH_PINS_FILE = ".venv/localm-torch-pins.txt"
TORCH_COUPLED_FILE = ".venv/localm-torch-coupled.txt"


@dataclass
class Plan:
    """Every decision the installer needs, all collected before any work runs."""
    backend: str = "vulkan"
    app_window: bool = False          # installs the `desktop` extra
    portable_data: bool = True        # ./home  vs  a custom directory
    data_path: str = ""
    shortcut: str = "launcher"        # launcher | gui | none
    add_to_path: bool = False
    portable_store: bool = True       # keep uv's python + cache inside the clone
    plugins: tuple = ()               # optional features to install
    plugin_deps: bool = True          # install the pip extras those need
    replace_venv: bool = False        # recreate an existing .venv
    own_build_dir: str = ""           # with backend "own": the build to copy in
    keep_choice: bool = False         # setup-llama --keep-choice

    @property
    def extras(self) -> str:
        return spec.extras(self.app_window)


class StepFailed(Exception):
    """A step that must not be reported as success."""


class StopSetup(StepFailed):
    """The user chose to stop setup at this step; ends the run like a failed
    required step, whatever the step's own fatal flag says."""


# Whether uv verifies against the platform's certificate store
# (UV_SYSTEM_CERTS=1). Turned off (false) for the rest of the run after a certificate
# error, the console installers' fallback to uv's bundled roots.
_CERTS = {"system": True}


def uv_argv(*args: str) -> list[str]:
    """A uv command line, resolved when the step runs. Raises StepFailed when
    uv cannot be found, so a missing uv is reported as the step it broke."""
    exe = find_uv(ROOT)
    if exe is None:
        raise StepFailed(
            "uv was not found. Looked in: " + uv_tool().describe_search(ROOT)
            + ". Close this window and run setup.bat / setup.sh instead.")
    return [exe, *args]


@dataclass
class Step:
    label: str
    run: Callable[[Callable[[str], None]], None]
    fatal: bool = True
    key: str = ""             # the name this step goes by in the setup journal


def journal(emit: Callable[[str], None], event: str, name: str = "", path: str = "") -> None:
    """Append *event* to the setup journal, saying so once if it cannot be written."""
    try:
        install_manifest().journal_event(ROOT, event, name, path)
    except Exception as e:
        _warn_journal(emit, e)


def _warn_journal(emit: Callable[[str], None], error: Exception) -> None:
    if not getattr(journal, "warned", False):
        journal.warned = True
        emit(f"[!] Could not write the setup journal ({error}); if this setup is "
             "interrupted it cannot say where it stopped.")


def begin_journal(emit: Callable[[str], None]) -> dict:
    """Start (or pick up) the journal for this run and return the state it found.

    A journal that ends in ``complete`` belongs to a finished setup and is replaced.
    One that does not is the trace of an interrupted setup: it is reported, a
    ``resume`` is recorded, and the returned state lists the steps it left open."""
    journal.warned = False
    try:
        im = install_manifest()
        state = im.journal_state(ROOT)
    except Exception as e:
        _warn_journal(emit, e)
        return {"exists": False, "complete": False, "done": [], "started": []}
    if state["exists"] and state["complete"]:
        try:
            im.journal_reset(ROOT)
        except OSError as e:
            _warn_journal(emit, e)
            return {"exists": False, "complete": False, "done": [], "started": []}
        return im.journal_state(ROOT)
    if state["exists"]:
        emit(f"A previous setup in this folder was interrupted: {im.describe_journal(state)}.")
        emit("Picking it up: every step is run again, and an interrupted download is redone.")
        journal(emit, "resume")
    return state


def _env_for(plan: Plan) -> dict:
    """uv's environment. Portable keeps the managed interpreter AND the wheel
    cache inside the clone, so nothing is written to the user profile - the
    same containment setup.bat's Portable option gives."""
    env = dict(os.environ)
    env["LOCALM_SETUP"] = "1"
    env["LOCALM_SETUP_FAILURE_LOG"] = str(failure_log())
    env["UV_SYSTEM_CERTS"] = "1" if _CERTS["system"] else "false"
    # Put the uv being used on PATH for everything the steps run. localm's own
    # plugin dependency installer shells out to a bare uv, and a portable copy
    # inside the folder is not on PATH; its fallback cannot help either,
    # because a uv-created environment has no pip.
    exe = find_uv(ROOT)
    uv_bin = os.path.dirname(exe) if exe else ""
    if uv_bin:
        env["PATH"] = uv_bin + os.pathsep + env.get("PATH", "")
    ours = {"UV_PYTHON_INSTALL_DIR": str(ROOT / ".python"),
            "UV_CACHE_DIR": str(ROOT / ".cache")}
    for key, value in ours.items():
        if plan.portable_store:
            env[key] = value
        elif env.get(key) == value:
            # Inherited from the launcher, not chosen by the user.
            env.pop(key)
    if plan.portable_store:
        scratch = ROOT / ".cache" / "tmp"
        try:
            scratch.mkdir(parents=True, exist_ok=True)
        except OSError:
            return env
        for key in ("TEMP", "TMP", "TMPDIR"):
            env[key] = str(scratch)
    return env


def _run(cmd: list[str], emit: Callable[[str], None], plan: Plan,
         *, allow_fail: bool = False, collect: Optional[list] = None,
         answers: bool = False) -> int:
    """Run a command, streaming its output into the log a line at a time.

    Returns the exit code. Raises StepFailed on a non-zero exit unless
    *allow_fail*, so a step can never be silently skipped and still reported as
    done. *collect*, when given, receives every output line. With *answers*,
    the command's questions (localm.setup_spec ASK protocol) are answered
    through ask(); without it stdin is closed."""
    emit("$ " + " ".join(str(c) for c in cmd))
    env = _env_for(plan)
    if answers:
        env[spec.ASK_ENV] = "stdio"
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=str(ROOT), env=env,
            stdin=subprocess.PIPE if answers else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1)
    except OSError as e:
        if allow_fail:
            emit(f"[!] could not start: {e}")
            return 1
        raise StepFailed(f"could not start {cmd[0]}: {e}") from e
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        if answers and line.startswith(spec.ASK_PREFIX):
            _answer(proc, line[len(spec.ASK_PREFIX):], emit)
            continue
        if collect is not None:
            collect.append(line)
        emit(line.rstrip())
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except OSError as e:
            emit(f"[!] could not close the command's input: {e}")
    code = proc.wait()
    if code != 0 and not allow_fail:
        raise StepFailed(f"{cmd[0]} exited {code}")
    if code != 0:
        emit(f"[!] {cmd[0]} exited {code}")
    return code


def _answer(proc, payload: str, emit: Callable[[str], None]) -> None:
    """Answer one ASK-protocol question from *proc* through ask(), echoing the
    question and the answer into the log. A question that cannot be parsed is
    answered with an empty line, which the asker reads as its default."""
    try:
        question = json.loads(payload)
        if not isinstance(question, dict):
            raise ValueError("not an object")
    except ValueError:
        question = {}
    reply = ask(question) if question else ""
    if question:
        emit(f"? {question.get('text', '')}  -> {reply or question.get('default', '')}")
    try:
        assert proc.stdin is not None
        proc.stdin.write(reply + "\n")
        proc.stdin.flush()
    except (OSError, ValueError) as e:
        emit(f"[!] could not send the answer: {e}")


def _query_lines(args: list[str]) -> list[str]:
    """The lines the installed localm prints for *args*, or an empty list."""
    try:
        out = subprocess.run([str(venv_python(ROOT)), *args], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=60)
        return (out.stdout or "").strip().splitlines()
    except Exception:
        return []


def _query(args: list[str]) -> str:
    """The first line the installed localm prints for *args*, or empty."""
    lines = _query_lines(args)
    return lines[0] if lines else ""


def global_command_choice() -> Optional[str]:
    """When another ``localm`` command is on PATH (``localm.globalcmd conflict``),
    ask which one should run, as setup.bat and setup.sh do, and return the
    answer: ``priority``, ``keep`` or ``skip`` (``priority`` is not offered when
    the other command is on the machine PATH). None when there is no other
    command."""
    lines = _query_lines(["-m", "localm.globalcmd", "conflict", "--root", "."])
    if not lines:
        return None
    other = lines[0]
    choices = [["keep", "Keep the existing one - add this install behind it"],
               ["skip", "Neither - do not touch my PATH"]]
    if "system-path" not in lines[1:]:
        choices.insert(0, ["priority", f"This install ({ROOT})"])
    pick = ask({"kind": "choose", "id": "global-command-conflict",
                "text": (f"A different 'localm' command already exists:\n{other}\n\n"
                         "Which one should run when you type 'localm'?"),
                "choices": choices, "default": "keep"}).strip()
    return pick if pick in [c[0] for c in choices] else "keep"


def _record_now(emit: Callable[[str], None], **fields) -> None:
    """Record what a step just created in the install record; the manifest step
    at the end records everything again."""
    try:
        install_manifest().record(ROOT, **fields)
    except Exception as e:
        emit(f"[!] could not record this step yet: {e}")


def run_steps(steps: list[Step], emit: Callable[[str], None],
              on_step: Callable[[int, int, str], None] = lambda i, n, label: None,
              ) -> tuple:
    """Run *steps* in order, journaling each by its key.

    Returns ``(failures, fatal)``: the messages of the optional steps that failed,
    and the message of the required step that stopped the run (None when it ran to
    the end). A step that fails stays open in the journal; ``complete`` is written
    only when the run reaches the end."""
    failures: list[str] = []
    _RECORDED.clear()
    for i, step in enumerate(steps):
        on_step(i, len(steps), step.label)
        if step.key:
            journal(emit, "begin", step.key)
        try:
            step.run(emit)
        except Exception as e:                # never leave the UI hanging
            if step.fatal or isinstance(e, StopSetup):
                return failures, f"{step.label}: {e}"
            failures.append(f"{step.label}: {e}")
            emit(f"[!] {step.label} did not finish: {e}")
        else:
            if step.key:
                journal(emit, "done", step.key)
    journal(emit, "complete")
    if not failures and not _RECORDED:
        try:
            failure_log().unlink(missing_ok=True)
        except OSError as e:
            emit(f"[!] could not remove the record of an earlier failure: {e}")
    return failures, None


def shared_uv() -> Optional[str]:
    """The uv in use when it is not the contained copy in the folder (the user's
    own), or None. The install record stores it."""
    exe = find_uv(ROOT)
    if exe is None or not os.path.isabs(exe) or uv_tool().is_inside(exe, ROOT):
        return None
    return exe


def contained_uv_step(plan: Plan) -> Optional[Step]:
    """The step that puts uv itself inside the folder when the Portable choice
    was made and the uv found is not already there; None when there is nothing
    to do. setup.bat's Portable option does the same ("uv, Python, and
    downloads all under this folder")."""
    if not plan.portable_store or uv_tool().contained_uv(ROOT) is not None:
        return None

    def install(emit):
        tool = uv_tool()
        try:
            exe = tool.bootstrap_uv(ROOT, emit=emit)
        except tool.UvBootstrapError as e:
            failure_tools().record(failure_log(), "Installing uv", 1, "unknown", str(e))
            raise StepFailed(str(e)) from None
        emit(f"uv is installed in the folder: {exe}")
    return Step("Installing uv into this folder", install, key="uv-portable")


def venv_is_ours(root: Path) -> bool:
    """Whether root/.venv was made by setup: its marker, or localm's entry point."""
    venv = root / ".venv"
    return ((venv / ".localm-venv").is_file()
            or (venv_bin(root) / ("localm.exe" if IS_WINDOWS else "localm")).exists())


def find_venv_lockers(root: Path) -> list[tuple]:
    """(pid, name) of every process whose executable lies inside root/.venv, on
    Windows, except this process and its parents; empty elsewhere or when the
    process list cannot be read."""
    if not IS_WINDOWS:
        return []
    prefix = str(root / ".venv").rstrip("\\") + "\\"
    ps = ("$root = $env:LOCALM_VENV_PREFIX.ToLowerInvariant();"
          "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
          "$_.ExecutablePath.ToLowerInvariant().StartsWith($root) } | "
          "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.Name }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60,
                             env={**os.environ, "LOCALM_VENV_PREFIX": prefix})
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    own = _own_process_tree()
    for line in (out.stdout or "").splitlines():
        pid, _, name = line.strip().partition("|")
        if pid.isdigit() and int(pid) not in own:
            found.append((int(pid), name))
    return found


def _own_process_tree() -> set:
    """This process and its parents (up to the launcher), which are never
    reported as holding .venv."""
    own = {os.getpid(), os.getppid()}
    ps = ("$p = $env:LOCALM_OWN_PID; $seen = @();"
          "while ($p -and $seen.Count -lt 16) { $seen += $p;"
          "$p = (Get-CimInstance Win32_Process -Filter \"ProcessId=$p\").ParentProcessId };"
          "$seen -join ' '")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=60,
                             env={**os.environ, "LOCALM_OWN_PID": str(os.getpid())})
        own.update(int(t) for t in (out.stdout or "").split() if t.isdigit())
    except (OSError, subprocess.SubprocessError):
        # This process and its parent stay excluded. See test_the_window_never_lists_itself.
        pass
    return own


def onedrive_root(root: Path) -> str:
    """The OneDrive folder (OneDrive, OneDriveConsumer or OneDriveCommercial)
    that contains *root*, or empty."""
    here = os.path.normcase(str(root)).rstrip("\\/") + os.sep
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        value = os.environ.get(name, "")
        if value and here.startswith(os.path.normcase(value).rstrip("\\/") + os.sep):
            return value
    return ""


def create_venv(plan: Plan, emit: Callable[[str], None]) -> None:
    """``uv venv --clear .venv``, recovering the way setup.bat does: one retry
    with uv's bundled certificates after a certificate error, and on Windows,
    for a locked .venv, an attribute reset, stopping this folder's own
    processes (asked first), one short wait, then the question whether to try
    again. Raises StepFailed when the user stops trying."""
    args = ["venv", "--python", PYVER]
    if plan.portable_store:
        args += ["--python-preference", "only-managed"]
    args += ["--clear", ".venv"]
    attrib_tried = wait_tried = False
    while True:
        lines: list = []
        code = _run(uv_argv(*args), emit, plan, allow_fail=True, collect=lines)
        if code == 0:
            return
        text = "\n".join(lines)
        if _CERTS["system"] and "certificate" in text.lower():
            emit("[i] Your system's certificate store did not verify a required "
                 "download. Falling back to uv's own verified certificate bundle ...")
            _CERTS["system"] = False
            continue
        reason = "generic"
        if IS_WINDOWS and ("os error 5" in text or "os error 32" in text):
            if not attrib_tried:
                attrib_tried = True
                subprocess.run(["attrib", "-R", "-H", str(ROOT / ".venv" / "*.*"),
                                "/S", "/D"], capture_output=True)
                continue
            lockers = find_venv_lockers(ROOT)
            if lockers:
                emit("One or more LocaLM processes from this folder are still "
                     "running and holding .venv locked:")
                for pid, name in lockers:
                    emit(f"  - PID {pid}  {name}")
                # SETUP-Q: venv-lockers
                if ASK is not None and ask_yes("venv-lockers", "Stop them and retry now?"):
                    for pid, _ in lockers:
                        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                       capture_output=True)
                    time.sleep(2)
                    continue
                reason = "lockers_declined"
            elif not wait_tried:
                wait_tried = True
                emit("[i] .venv looks locked but nothing obvious owns it; it may be "
                     "a brief antivirus or search-indexer scan. Waiting a moment "
                     "and retrying once more ...")
                time.sleep(3)
                continue
            else:
                reason = "unknown_lock"
        emit("[!] Could not create the environment.")
        tools = failure_tools()
        cause = tools.classify(tools.clean_text(text), code)
        if cause not in ("file_in_use", "unknown", "stop"):
            # No try by itself has happened for a broken download here.
            words_ = ("The download broke off." if cause == "download_broke"
                      else tools.describe(cause, text, again=True))
            for words in words_.splitlines():
                emit("    " + words)
        if reason == "lockers_declined":
            emit("    A LocaLM process from this folder was still running and "
                 "holding .venv locked. Close it, then try again.")
        elif reason == "unknown_lock" and onedrive_root(ROOT):
            emit(f"    This folder is inside a OneDrive-synced location "
                 f"({onedrive_root(ROOT)}), which can briefly lock a file while "
                 "it syncs. Pausing OneDrive syncing for this folder, or moving "
                 "it outside OneDrive, usually fixes this.")
        else:
            emit("    If a LocaLM process is still running it may be locking the "
                 "folder. Close any open LocaLM windows and check your antivirus "
                 "is not scanning this folder.")
        # SETUP-Q: venv-retry
        if ASK is None or not ask_yes("venv-retry",
                                      "Could not create the environment. Try again?"):
            _RECORDED.append("venv")
            tools.record(failure_log(), "Creating .venv", code, tools.classify(text, code), text)
            raise StepFailed("the Python environment could not be created")
        attrib_tried = wait_tried = False


def installed_backend(root: Path) -> str:
    """The backend setup-llama recorded as installed in root's runtime, or
    empty when none is recorded."""
    marker = root / "runtime" / "localm_llama_runtime" / "lib" / ".localm-backend"
    try:
        words = marker.read_text(encoding="utf-8").split()
    except OSError:
        return ""
    return words[0] if words else ""


def runtime_failed(emit: Callable[[str], None], retry: str, detail: str) -> None:
    """After a failed setup-llama: say so with the exact retry command, then ask
    whether to continue without a working runtime (setup.sh's question). Raises
    StepFailed (the install goes on, and the summary names it) on continue,
    StopSetup on stop."""
    emit(f"[!] {detail}")
    emit("    No model can load until this is fixed. Retry any time with:")
    emit(f"      {retry}")
    # SETUP-Q: runtime-failed
    if ask_yes("runtime-failed",
               "Continue the rest of setup without a working runtime?"):
        raise StepFailed(f"no model can load until the runtime is provisioned: {retry}")
    raise StopSetup(f"stopped after the runtime failed. Retry with: {retry}")


def vc_runtime_absent(localm_exe: str) -> None:
    """After setup-llama exited with :data:`localm.setup_spec.VC_RUNTIME_ABSENT_EXIT`
    (the runtime is in place, Windows lacks the Microsoft Visual C++
    Redistributable, and setup-llama printed the remedy): raises StepFailed, so
    the install goes on and the summary names it, with no problem report
    offered."""
    raise StepFailed("no model can load until the Microsoft Visual C++ Redistributable is "
                     "installed: get it from https://learn.microsoft.com/cpp/windows/"
                     f"latest-supported-vc-redist or run \"{localm_exe}\" setup-llama, "
                     "which offers to install it")


#: The line scripts/report_issue.py --save-only ends with: this, then the saved path.
_SAVED_REPORT_PREFIX = "SAVED_REPORT="

#: The exit code of scripts/report_issue.py --send-saved when Network access is off.
_NET_OFF_EXIT = 3


def failure_tools():
    """scripts/setup_failure.py of this clone: it names the cause of a failed uv
    command and keeps its output for the report."""
    name = "localm_setup_failure"
    module = sys.modules.get(name)
    if module is None:
        spec_ = importlib.util.spec_from_file_location(name, _SRC / "scripts" / "setup_failure.py")
        module = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(module)
        sys.modules[name] = module
    return module


# Whether a step of this run has written to the record of failed steps.
_RECORDED: list = []
# Whether this run resumes an unfinished setup or repairs an install.
_REPAIR = {"on": False}
# The uv steps of this run that were given up.
_GAVE_UP: list = []

# Shown under the summary when a uv step was given up; {script} is report-issue's file.
MISSING_HINT = ("To add what is missing, run setup again and pick install again / repair. "
                "If that fails too, please send a report with {script}, it helps us fix this.")


# A timm / open_clip install that is given up leaves its step successful; this names it.
COUPLED_FAILED = "timm / open_clip install failed. Image and CLIP models need them."


def missing_hint() -> str:
    """:data:`MISSING_HINT` for this platform when a uv step was given up, else ""."""
    if not _GAVE_UP:
        return ""
    return MISSING_HINT.format(script="report-issue.bat" if IS_WINDOWS else "report-issue.sh")


def unfinished_lines() -> list:
    """What the window adds under its summary for the uv steps that were given up."""
    note = COUPLED_FAILED if "Installing timm and open_clip" in _GAVE_UP else ""
    return [line for line in (note, missing_hint()) if line]


def failure_log() -> Path:
    """Where the output of a failed step is kept for the problem report."""
    return ROOT / ".localm-setup-failure.log"


def run_uv(args: list[str], emit: Callable[[str], None], plan: Plan, *, step: str,
           allow_fail: bool = False, uv: Optional[Path] = None) -> int:
    """``uv ARGS`` for the step named *step*, as :func:`_run` runs it, with the uv at *uv*
    when that is there. Each try
    also reinstalls the packages that are only partly there. After a failure the
    cause is named in the log and recorded, and the command is tried again: by
    itself when waiting can help, else when the person says yes. Returns 0 when
    it worked. When it
    is given up: the exit code with *allow_fail*, else raises StepFailed."""
    tools = failure_tools()
    again = False
    def argv(*given: str) -> list[str]:
        return [str(uv), *given] if uv is not None and uv.is_file() else uv_argv(*given)

    while True:
        lines: list = []
        broken_possible = _REPAIR["on"] or failure_log().is_file()
        extra = tools.repair_args(["uv", *args], ROOT) if broken_possible else []
        if extra:
            emit(tools.FETCHED_AGAIN + ", ".join(tools.forget_args(extra)[2:]))
            _run(argv(*tools.forget_args(extra)), emit, plan, allow_fail=True)
        code = _run(argv(*args, *extra), emit, plan, allow_fail=True, collect=lines)
        if code == 0:
            return 0
        text = tools.clean_text("\n".join(lines))
        cause = tools.classify(text, code)
        if cause == "cert_unknown_issuer" and not _CERTS["system"]:
            again = True
        _RECORDED.append(step)
        if not tools.record(failure_log(), step, code, cause, text):
            emit(tools.NOT_RECORDED)
        words = tools.describe(cause, text, again=again, offer=not allow_fail)
        for line in words.splitlines():
            emit(line)
        action = tools.action(cause, again)
        if action == tools.EXIT_CERT:
            _CERTS["system"] = False
        if action in (tools.EXIT_AUTO, tools.EXIT_CERT):
            again = True
            continue
        if action in (tools.EXIT_ASK_YES, tools.EXIT_ASK_NO) and ASK is not None:
            if action == tools.EXIT_ASK_YES:
                # SETUP-Q: step-retry
                retry = ask_yes("step-retry", f"{words}\n\nTry again?")
            else:
                # SETUP-Q: step-retry-unsure
                retry = ask_yes("step-retry-unsure", f"{words}\n\nTry again?")
            if retry:
                continue
        _GAVE_UP.append(step)
        if allow_fail:
            return code
        said = tools.describe(cause, text, again=True, yes=True)
        raise StepFailed(" ".join(said.split()) or f"uv exited {code}")


def reporter_script() -> Path:
    """The standalone problem reporter of this clone, scripts/report_issue.py."""
    return ROOT / "scripts" / "report_issue.py"


def report_problem(summary: str, detail: str, confirm: Callable[..., bool],
                   emit: Callable[[str], None]) -> Optional[int]:
    """Offer to file a bug report for a setup that could not finish, as the
    console installers do: on yes, scripts/report_issue.py (stdlib only) builds
    the report and saves it without sending (``--save-only``), its output goes
    to *emit*, and a second question sends that saved file as it is
    (``--send-saved``), so one report is saved. When Network access is off that
    send is refused, and a third question (default no) sends it anyway
    (``--send-anyway``). *confirm(text, default, buttons)* asks a
    yes/no question; *buttons* are the words for yes and no, "Yes" and "No"
    when it is not given. Runs the reporter in a subprocess and waits for it, so
    call it off the window thread. Returns the reporter's last exit code, or
    None when nothing ran (no reporter, or the person declined)."""
    script = reporter_script()
    if not script.is_file():
        return None
    # SETUP-Q: report-problem
    if not confirm("Report this problem to the maintainer (no GitHub account needed)?",
                   spec.default_yes("report-problem")):
        return None

    saved: list = []

    def reporter(*extra: str) -> int:
        try:
            out = subprocess.run([sys.executable, str(script), "--summary", summary,
                                  "--detail", detail, *extra], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=180,
                                 encoding="utf-8", errors="replace",
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                                 stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError) as e:
            emit(f"[!] the problem reporter could not run: {e}")
            return 1
        for line in (out.stdout or "").splitlines() + (out.stderr or "").splitlines():
            if line.startswith(_SAVED_REPORT_PREFIX):
                saved.append(line[len(_SAVED_REPORT_PREFIX):].strip())
            else:
                emit(line)
        return out.returncode

    code = reporter("--save-only")
    if code != 0:
        return code
    if not saved:
        emit("[!] the problem reporter did not say where it saved the report, so it "
             "cannot be sent from here.")
        return 1
    if not confirm("Send this report so the problem can be fixed? It will be public: "
                   "anyone can read it on GitHub.", False, ("Send", "Only save")):
        return code
    code = reporter("--send-saved", saved[-1], "--confirmed")
    if code != _NET_OFF_EXIT:
        return code
    if not confirm("Network access is off, so the report was not sent. Send this one "
                   "report anyway? Sending anyway makes one connection to the "
                   "bug-report server to send this report only. Network access stays "
                   "off.", False):
        return code
    return reporter("--send-saved", saved[-1], "--send-anyway")


def all_steps(plan: Plan, resume: Optional[dict] = None) -> list[Step]:
    """What the window runs: the install, preceded by the contained-uv step when
    the Portable choice needs it."""
    steps = build_steps(plan, resume)
    first = contained_uv_step(plan)
    return [first, *steps] if first else steps


def window_steps(plan: Plan, resume: Optional[dict] = None) -> list[Step]:
    """Every step the window runs: the running-programs check, then all_steps."""
    return [running_programs_step(), *all_steps(plan, resume)]


def running_programs_step() -> Step:
    """The first step: LocaLM programs running from this folder are listed, and
    stopped when the user agrees; if not, the run ends with nothing changed."""
    def check(emit):
        im = install_manifest()
        found = im.running_from([ROOT])
        if not found:
            return
        emit("LocaLM is running from this folder:")
        for pid, exe in found:
            emit(f"  - {exe} (PID {pid})")
        # SETUP-Q: running-localm
        if ASK is None or not ask_yes("running-localm", "Stop them and go on?"):
            raise StepFailed("LocaLM is running from this folder, so nothing was "
                             "changed. Close it, then run setup again.")
        if im.running_in_folder(ROOT, stop=True, log=emit) != 0:
            raise StepFailed("a LocaLM program running from this folder could not be "
                             "stopped, so nothing was changed. Close it by hand, then "
                             "run setup again.")
        emit("Stopped them.")
    return Step("Checking for running LocaLM programs", check, key="")


def build_steps(plan: Plan, resume: Optional[dict] = None) -> list[Step]:
    """The install, as setup.bat performs it, in setup.bat's order. *resume* is the
    journal state of an interrupted earlier run (see begin_journal)."""
    steps: list[Step] = []
    cut_short = set((resume or {}).get("started") or [])
    _GAVE_UP.clear()
    _REPAIR["on"] = bool((resume or {}).get("exists")
                         or (ROOT / ".localm-install.json").is_file()
                         or (ROOT / ".venv" / ".localm-venv").is_file()
                         or venv_is_ours(ROOT))
    # What earlier steps created, so the manifest records exactly that.
    state: dict = {}

    # An update that could not be undone; the new .venv ends it.
    left_update = ROOT / ".localm-update" / "job.json"
    left = os.path.lexists(left_update)

    def venv(emit):
        # A .venv file can point uv at another environment.
        if (ROOT / ".venv").is_file():
            raise StepFailed(".venv in this folder is a file, not a folder. Setup stops "
                             "so that the environment it may point to is not changed. "
                             "Move or delete the file, then run setup again.")
        if left:
            emit("An update of LocaLM was interrupted: .venv is made again.")
        elif (ROOT / ".venv").exists() and not plan.replace_venv and not (
                "venv" in cut_short and not venv_is_ours(ROOT)):
            emit("Keeping the existing .venv.")
            return
        elif "venv" in cut_short and not plan.replace_venv:
            emit("The previous setup stopped while creating .venv; recreating it.")
        create_venv(plan, emit)
        # uninstall removes .venv only when this marker says setup created it.
        try:
            (ROOT / ".venv" / ".localm-venv").write_text("", encoding="utf-8")
        except OSError as e:
            raise StepFailed(f"the environment was not created where it was "
                             f"expected: {e}") from e
        # Recorded now; the manifest step at the end records again.
        try:
            install_manifest().record(ROOT, venv=str(ROOT / ".venv"),
                                      **_tooling_fields(ROOT, plan.portable_store))
        except Exception as e:
            emit(f"[!] could not record the environment yet: {e}")
    steps.append(Step("Creating the Python environment", venv, key="venv"))

    # Runs before anything writes data: setup-llama records its builds in this
    # folder. See test_data_folder_is_chosen_before_the_runtime_is_provisioned.
    def data_dir(emit):
        # prepare_data creates the folder before writing localm-home.cfg, and
        # records it for uninstall with what was already in it.
        try:
            if plan.portable_data:
                target = install_manifest().prepare_data(ROOT, portable=True)
            else:
                target = install_manifest().prepare_data(ROOT, data_dir=plan.data_path)
        except (OSError, ValueError) as e:
            raise StepFailed(f"could not use that data folder: {e}") from e
        state["data_dir"] = str(target)
        lines = install_manifest().data_dir_lines(target)
        if plan.portable_data and len(lines) == 1:
            lines[0] += " (portable)"
        for line in lines:
            emit(line)
    steps.append(Step("Recording where data lives", data_dir, key="data-folder"))

    def install_localm(emit):
        try:
            locked = spec.install_args(plan.extras, ROOT)
            if locked is None:
                emit("uv.lock was not found in this folder: installing the newest "
                     "versions the project allows instead of the locked set.")
                run_uv(["pip", "install", "-p", ".venv", "-e", f".[{plan.extras}]"],
                       emit, plan, step="Installing LocaLM")
            else:
                run_uv(locked, emit, plan, step="Installing LocaLM")
        except StepFailed as e:
            said = str(e).rstrip('.')
            # The cause's own words may already say to run setup again.
            how = ("In setup, pick" if "run setup again" in said else "Run setup again and pick")
            raise StepFailed(f"{said}. {how} install again / repair; until then this folder is "
                             "partly updated. Your chats, settings and models are untouched."
                             ) from None
        if left and _run([str(venv_python(ROOT)), "-I", "-S", str(ROOT / "localm" / "update_mechanism"),
                          "setup-done", str(ROOT)], emit, plan, allow_fail=True):
            emit("[!] Setup goes on. Run it again to end the interrupted update.")
    steps.append(Step("Installing LocaLM", install_localm, key="install-localm"))

    def install_runtime_pkg(emit):
        # Carries llama.dll + ggml inside the venv; setup-llama fills it below.
        run_uv(["pip", "install", "-p", ".venv", "-e", "./runtime"],
               emit, plan, step="Installing the native runtime package")
    steps.append(Step("Installing the native runtime package", install_runtime_pkg,
                      key="runtime-package"))

    def install_torch(emit):
        spec, problem = torch_spec_for(plan.backend)
        if problem:
            raise StepFailed(problem)
        if not spec:
            emit("No PyTorch stack needed for this backend (GGUF chat does not use it).")
            return
        # The uv of LocaLM's own list, whatever uv this PC has.
        listed = venv_python(ROOT).with_name("uv.exe" if os.name == "nt" else "uv")

        def torch_uv(args: list[str], step: str) -> int:
            return run_uv(args, emit, plan, step=step, allow_fail=True, uv=listed)

        if spec == "-e .[gpu]":
            codes = [torch_uv(["pip", "install", "-p", ".venv", "-e", ".[gpu,audio]"],
                              "Installing PyTorch")]
        else:
            codes = [torch_uv(["pip", "install", "-p", ".venv", *spec.split()],
                              "Installing PyTorch")]
            codes.append(_run([str(venv_python(ROOT)), "-m", "localm.hwdetect", "torch-pins",
                               "--out", TORCH_PINS_FILE], emit, plan, allow_fail=True))
            codes.append(torch_uv(["pip", "install", "-p", ".venv", "-e", ".[hf,audio]",
                                   "-c", TORCH_PINS_FILE], "Installing transformers"))
            coupled = [_run([str(venv_python(ROOT)), "-m", "localm.hwdetect", "torch-coupled",
                             "--out", TORCH_COUPLED_FILE], emit, plan, allow_fail=True)]
            coupled.append(torch_uv(["pip", "install", "-p", ".venv", "-r",
                                     TORCH_COUPLED_FILE, "-c", TORCH_PINS_FILE],
                                    "Installing timm and open_clip"))
            if any(coupled):
                emit(f"[!] {COUPLED_FAILED} (see docs/gpu-setup.md)")
        if any(codes):
            raise StepFailed("the PyTorch stack did not install; GGUF chat still "
                             "works, models that need PyTorch will not")
    # Not fatal: a failed torch stack still leaves a working GGUF chat install,
    # which is what setup.bat also says at this point.
    steps.append(Step("Installing PyTorch and transformers", install_torch, fatal=False,
                      key="torch"))

    localm_exe = str(venv_bin(ROOT) / "localm")
    if plan.backend != spec.OWN:
        def provision(emit):
            force = ["--force"] if "native-runtime" in cut_short else []
            args = ["--backend", plan.backend, *force]
            if plan.keep_choice:
                args.append("--keep-choice")
            if plan.backend == spec.OWN_INSTALLED:
                args = ["--yes"]
            code = _run([localm_exe, "setup-llama", *args],
                        emit, plan, allow_fail=True, answers=True)
            if code == spec.VC_RUNTIME_ABSENT_EXIT:
                vc_runtime_absent(localm_exe)
            if code != 0 and plan.backend == spec.OWN_INSTALLED:
                runtime_failed(
                    emit, f'"{localm_exe}" setup-llama --backend '
                          f"{recommended_backend(detect_machine())}",
                    "Your own llama.cpp build did not pass the load test. It stays installed.")
            if code != 0:
                runtime_failed(
                    emit, f'"{localm_exe}" setup-llama --backend {plan.backend} --force'
                          + (" --keep-choice" if plan.keep_choice else ""),
                    f"Provisioning the native llama.cpp runtime (--backend "
                    f"{plan.backend}) failed during setup.")
            installed = installed_backend(ROOT)
            if installed and plan.backend not in (installed, spec.OWN_INSTALLED):
                raise StepFailed(
                    f"the {plan.backend} runtime did not load here; {installed} is "
                    f"installed and in use. Retry: \"{localm_exe}\" setup-llama "
                    f"--backend {plan.backend} --force")
        steps.append(Step(f"Provisioning the {plan.backend} inference runtime", provision,
                          fatal=False, key="native-runtime"))
    elif plan.own_build_dir:
        def provision_own(emit):
            code = _run([localm_exe, "setup-llama", "--from", plan.own_build_dir,
                         "--force"], emit, plan, allow_fail=True, answers=True)
            if code == spec.VC_RUNTIME_ABSENT_EXIT:
                vc_runtime_absent(localm_exe)
            if code != 0:
                runtime_failed(
                    emit, f'"{localm_exe}" setup-llama --from "{plan.own_build_dir}" --force',
                    "Provisioning the native llama.cpp runtime with --from failed "
                    "during setup.")
        steps.append(Step("Copying in your own llama.cpp build", provision_own,
                          fatal=False, key="native-runtime"))
    else:
        def skip_runtime(emit):
            later = f'"{localm_exe}" setup-llama --backend <{spec.backend_hint()}>'
            emit(f"Skipped. Provision later:  {later}")
            raise StepFailed(f"no model can load until the runtime is provisioned: {later}")
        steps.append(Step("Skipping the inference runtime download", skip_runtime,
                          fatal=False))

    # macOS has no launcher or shortcut; see test_macos_gets_no_launcher_or_shortcut.
    on_macos = sys.platform == "darwin"
    if not on_macos:
        def launcher(emit):
            if _run([str(venv_python(ROOT)), "-m", "localm", "make-launcher",
                     "--force", "--quiet"], emit, plan, allow_fail=True):
                raise StepFailed("the LocaLM launcher was not built; 'localm gui' "
                                 "still works")
        steps.append(Step("Building the launcher", launcher, fatal=False, key="launcher"))

    if plan.shortcut != "none" and not on_macos:
        def shortcut(emit):
            intended = intended_shortcut_path()
            if intended:
                journal(emit, "intend", "shortcut", intended)
            state["shortcut"] = make_shortcut(plan, emit) or ""
            if state["shortcut"]:
                _record_now(emit, shortcut=state["shortcut"])
            elif not intended:
                emit("[!] Where the shortcut is could not be read: uninstall will not "
                     "remove it.")
        steps.append(Step("Creating the desktop shortcut", shortcut, fatal=False,
                          key="menu-entry"))

    if plan.add_to_path:
        def global_cmd(emit):
            choice = global_command_choice()
            if choice == "skip":
                emit("Nothing added: your existing 'localm' is untouched, and this "
                     "install is still usable through its own folder.")
                return
            journal(emit, "intend", "command", str(intended_command_path()))
            answer = ["--choice", choice] if choice else ["--yes"]
            code = _run([str(venv_python(ROOT)), "-m", "localm.globalcmd",
                         "install", "--root", ".", *answer], emit, plan,
                        allow_fail=True)
            # 20 = the command was created and its directory was already on
            # PATH. Only 0 also changed PATH.
            if code not in (0, 20):
                raise StepFailed("the global localm command was not added")
            state["path_dir"] = _query(["-m", "localm.globalcmd",
                                        "path-dir", "--root", "."])
            state["command_shim"] = _query(["-m", "localm.globalcmd",
                                            "shim", "--root", "."])
            state["path_modified"] = code == 0
            _record_now(emit, path_dir=state["path_dir"], command_shim=state["command_shim"],
                        path_modified=state["path_modified"])
        steps.append(Step("Adding 'localm' to your PATH", global_cmd,
                          fatal=False, key="global-command"))

    if plan.plugins:
        def plugins(emit):
            # An explicit deps flag: the default asks, and nothing can answer.
            _run([localm_exe, "plugin", "setup",
                  "--plugins", ",".join(plan.plugins),
                  "--with-deps" if plan.plugin_deps else "--no-deps",
                  "--remember-deps"],
                 emit, plan)
        steps.append(Step("Installing the optional features you chose",
                          plugins, fatal=False, key="plugins"))

    def manifest(emit):
        # The data folder was recorded by the data step (prepare_data).
        args = [str(venv_python(ROOT)), "-m", "localm.install_manifest",
                "record", "--root", ".", "--note-uv-cache",
                "--venv", str(ROOT / ".venv"),
                "--lib-dir", str(ROOT / "runtime" / "localm_llama_runtime" / "lib"),
                "--shortcut", state.get("shortcut", ""),
                "--path-dir", state.get("path_dir", ""),
                "--command-shim", state.get("command_shim", ""),
                "--stamp",
                datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")]
        if (ROOT / "LocaLM.desktop").is_file():
            args += ["--file", str(ROOT / "LocaLM.desktop")]
        if state.get("path_modified"):
            args.append("--path-modified")
        if plan.portable_store:
            contained = [("--python-dir", ROOT / ".python"),
                         ("--cache-dir", ROOT / ".cache"),
                         ("--uv-dir", ROOT / ".uv")]
            present = [(flag, d) for flag, d in contained if d.exists()]
            if present:
                args.append("--runtime-contained")
                for flag, d in present:
                    args += [flag, str(d)]
        own_uv = shared_uv()
        if own_uv:
            args += ["--uv-exe", own_uv]
            if os.environ.get(UV_INSTALLED_ENV) == "1":
                args.append("--uv-shared-installed")
        _run(args, emit, plan)
        emit("Recorded what this install created, so uninstall removes only that.")
    steps.append(Step("Writing the install record", manifest, fatal=False, key="record"))

    return steps


# The Desktop folder, as a PowerShell expression.
_PS_DESKTOP = "[Environment]::GetFolderPath('Desktop')"
# Prints $p as base64 of its UTF-8 bytes, the same under every console code page.
_PS_PRINT_P = "Write-Output ([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($p)))"


def _printed_text(stdout: str) -> str:
    """The text a PowerShell program printed with _PS_PRINT_P, or "" when its last
    line is no such text."""
    lines = (stdout or "").strip().splitlines()
    try:
        return base64.b64decode(lines[-1].strip(), validate=True).decode("utf-8") if lines else ""
    except ValueError:
        return ""


def intended_shortcut_path() -> str:
    """Where make_shortcut will write the shortcut, or empty when that cannot be
    worked out. Journaled before the file exists so an interruption between
    creating and recording it still lets uninstall remove it."""
    if IS_WINDOWS:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f"$p = {_PS_DESKTOP};{_PS_PRINT_P}"],
                capture_output=True, text=True, errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError):
            return ""
        desktop = _printed_text(out.stdout)
        return str(Path(desktop) / "LocaLM.lnk") if desktop else ""
    return str(Path.home() / ".local/share/applications" / MENU_ENTRY)


# The Linux menu entry setup.sh writes, and the name this window used before.
MENU_ENTRY = "localm.desktop"
OLD_MENU_ENTRY = "LocaLM.desktop"


def intended_command_path() -> Path:
    """The file the global command step creates for this folder."""
    if IS_WINDOWS:
        return ROOT / "bin" / "localm.cmd"
    return Path.home() / ".local" / "bin" / "localm"


def make_shortcut(plan: Plan, emit: Callable[[str], None]) -> str:
    """A desktop shortcut, by the same means setup.bat uses on each platform:
    a .lnk on Windows, a freedesktop .desktop file elsewhere.

    Returns the path written, which the install manifest records so uninstall
    removes this shortcut and no other."""
    if IS_WINDOWS:
        exe = ROOT / ".venv" / "localm-app" / "LocaLM.exe"
        if plan.shortcut == "gui" and exe.exists():
            target, args = str(exe), " ".join(selfcmd.argv("gui", python=str(exe))[1:])
        elif plan.shortcut == "gui":
            target, args = str(venv_bin(ROOT) / "localm.exe"), "gui"
        else:
            target, args = str(ROOT / "localm-launcher.bat"), ""
        opens = ("opens the GUI as LocaLM.exe" if plan.shortcut == "gui" and exe.exists()
                 else "opens the GUI" if plan.shortcut == "gui" else "opens the launcher")
        description = ("LocaLM - open the web GUI" if plan.shortcut == "gui"
                       else "LocaLM - open the launcher")
        ico = ROOT / "assets" / "localm.ico"
        # The values reach PowerShell in environment variables, never as program
        # text: a folder name may hold any quote character.
        values = {"Path": target, "Arguments": args, "WorkingDirectory": str(ROOT),
                  "Description": description}
        fields = "".join(f"$l.{name} = [string]$env:LOCALM_SHORTCUT_{name.upper()};"
                         for name in values)
        if ico.exists():
            values["Icon"] = str(ico)
            fields += "$l.SetIconLocation($env:LOCALM_SHORTCUT_ICON, 0);"
        # Shell.Application writes a link under any folder name; WScript.Shell
        # cannot under one outside the code page. A copy of the old link is filled,
        # so its own settings (hotkey, window) stay, and the old link stays when a
        # step fails. An old link that cannot be read is made anew.
        ps = (
            "$ErrorActionPreference = 'Stop';"
            f"$d = {_PS_DESKTOP};"
            "$p = $d + '\\LocaLM.lnk'; $t = $d + '\\LocaLM.new.lnk';"
            "function Open-Link { (New-Object -ComObject Shell.Application).NameSpace($d)"
            ".ParseName('LocaLM.new.lnk').GetLink };"
            "try {"
            "$l = $null;"
            "if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination $t -Force;"
            "try { $l = Open-Link } catch { $l = $null } };"
            "if (-not $l) { [IO.File]::WriteAllBytes($t, [byte[]]@()); $l = Open-Link };"
            f"{fields}$l.Save();"
            "Move-Item -LiteralPath $t -Destination $p -Force"
            f"}} catch {{ $p = $_.Exception.Message; {_PS_PRINT_P}; throw }}"
            " finally { if (Test-Path -LiteralPath $t) { Remove-Item -LiteralPath $t -Force } };"
            f"{_PS_PRINT_P}"
        )
        env = {**os.environ,
               **{f"LOCALM_SHORTCUT_{name.upper()}": value for name, value in values.items()}}
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=env,
                                 check=True, capture_output=True, text=True, errors="replace")
        except subprocess.CalledProcessError as e:
            why = _printed_text(e.stdout) or f"PowerShell ended with status {e.returncode}"
            raise StepFailed(f"the desktop shortcut was not made: {why}") from e
        emit(f"Shortcut created: Desktop\\LocaLM.lnk  ({opens})")
        return _printed_text(out.stdout)

    text = spec.menu_entry("gui" if plan.shortcut == "gui" else "launcher", ROOT)
    d = Path.home() / ".local/share/applications"
    old = d / OLD_MENU_ENTRY
    try:
        if old.is_file() and f"Path={ROOT}" in old.read_text(
                encoding="utf-8", errors="replace").splitlines():
            old.unlink()
            emit(f"Removed the older menu entry {old}")
    except OSError as e:
        emit(f"[!] could not remove the older menu entry {old}: {e}")
    try:
        d.mkdir(parents=True, exist_ok=True)
        f = d / MENU_ENTRY
        f.write_text(text, encoding="utf-8")
        f.chmod(0o755)
    except OSError as e:
        raise StepFailed(f"no desktop entry could be written: {e}") from e
    emit(f"Wrote {f}")
    return str(f)


# --------------------------------------------------------------------------- #
#  The window                                                                  #
# --------------------------------------------------------------------------- #

def _is_custom_folder_text(text: str) -> bool:
    """Whether text typed into the data-folder box means the custom option."""
    return bool(text.strip())


# The environment variable that forces the window's theme: "dark" or "light".
THEME_ENV = "LOCALM_THEME"

# The window's colours for each theme.
PALETTES = {
    "dark": {
        "bg": "#0e1014",
        "surface": "#171c26",
        "field": "#1e242f",
        "border": "#2c3341",
        "outline": "#5c6473",
        "text": "#dce2ec",
        "dim": "#98a2b4",
        "accent": "#5aa2fb",
        "on_accent": "#0e1014",
        "warn": "#e25d5d",
    },
    "light": {
        "bg": "#f5f6f8",
        "surface": "#ffffff",
        "field": "#eef0f4",
        "border": "#d8dce4",
        "outline": "#858c99",
        "text": "#23272f",
        "dim": "#5f6675",
        "accent": "#2563eb",
        "on_accent": "#ffffff",
        "warn": "#c2410c",
    },
}

_PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 = 19


def _apps_use_light_theme():
    """The current user's AppsUseLightTheme setting (0 means dark apps).
    Raises OSError when Windows has no such setting."""
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PERSONALIZE_KEY) as key:
        return winreg.QueryValueEx(key, "AppsUseLightTheme")[0]


def _command_output(argv: list[str], timeout: float = 2.0) -> Optional[str]:
    """stdout of argv, or None when it cannot start, exits non-zero or runs
    longer than timeout seconds."""
    try:
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=timeout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def detect_theme(env=None, platform: Optional[str] = None,
                 read_windows: Optional[Callable[[], object]] = None,
                 run: Optional[Callable[[list[str]], Optional[str]]] = None) -> str:
    """Return "dark" or "light" for the setup window.

    LOCALM_THEME wins when it is "dark" or "light" (any case). Otherwise:
    Windows reads AppsUseLightTheme (0 is dark), macOS reads
    AppleInterfaceStyle ("Dark" is dark), and every other system reads GNOME's
    color-scheme ("prefer-dark" or "prefer-light"), then whether the GTK theme
    name contains "dark". A setting that is missing or cannot be read means
    light.

    env replaces os.environ, platform replaces sys.platform, read_windows
    replaces the registry read and run replaces the command runner, which
    returns a command's stdout or None."""
    env = os.environ if env is None else env
    forced = str(env.get(THEME_ENV) or "").strip().lower()
    if forced in PALETTES:
        return forced
    platform = sys.platform if platform is None else platform
    run = _command_output if run is None else run
    # Any failure leaves the light theme. See
    # test_a_reader_that_fails_means_light.
    try:
        if platform == "win32":
            read = _apps_use_light_theme if read_windows is None else read_windows
            return "dark" if read() == 0 else "light"
        if platform == "darwin":
            style = run(["defaults", "read", "-g", "AppleInterfaceStyle"]) or ""
            return "dark" if style.strip().lower() == "dark" else "light"
        scheme = run(["gsettings", "get", "org.gnome.desktop.interface",
                      "color-scheme"]) or ""
        scheme = scheme.strip().strip("'\"").lower()
        if scheme in ("prefer-dark", "prefer-light"):
            return scheme[len("prefer-"):]
        gtk = run(["gsettings", "get", "org.gnome.desktop.interface",
                   "gtk-theme"]) or ""
        return "dark" if "dark" in gtk.lower() else "light"
    except Exception:
        return "light"


def apply_theme(root, ttk, palette: dict) -> None:
    """Switch ttk to the "clam" theme and colour the root window and every ttk
    widget class the wizard uses from palette. Adds the Dim.TLabel and
    Warn.TLabel label styles."""
    p = palette
    root.configure(background=p["bg"])
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=p["bg"], foreground=p["text"],
                    bordercolor=p["border"], lightcolor=p["bg"],
                    darkcolor=p["bg"], troughcolor=p["field"],
                    fieldbackground=p["field"], insertcolor=p["text"],
                    selectbackground=p["accent"],
                    selectforeground=p["on_accent"],
                    focuscolor=p["accent"], arrowcolor=p["dim"])
    style.map(".",
              background=[("disabled", p["bg"]), ("active", p["bg"])],
              foreground=[("disabled", p["outline"])],
              selectbackground=[("!focus", p["border"])],
              selectforeground=[("!focus", p["text"])])

    style.configure("Dim.TLabel", foreground=p["dim"])
    style.configure("Warn.TLabel", foreground=p["warn"])

    style.configure("TButton", background=p["surface"], foreground=p["text"],
                    bordercolor=p["outline"], lightcolor=p["surface"],
                    darkcolor=p["surface"])
    style.map("TButton",
              background=[("disabled", p["bg"]), ("pressed", p["border"]),
                          ("active", p["field"])],
              lightcolor=[("disabled", p["bg"]), ("pressed", p["border"]),
                          ("active", p["field"])],
              darkcolor=[("disabled", p["bg"]), ("pressed", p["border"]),
                         ("active", p["field"])],
              bordercolor=[("disabled", p["border"]), ("focus", p["accent"])],
              foreground=[("disabled", p["outline"])])

    for cls in ("TCheckbutton", "TRadiobutton"):
        style.configure(cls, background=p["bg"], foreground=p["text"],
                        indicatorbackground=p["field"],
                        indicatorforeground=p["accent"],
                        upperbordercolor=p["outline"],
                        lowerbordercolor=p["outline"])
        style.map(cls,
                  background=[("active", p["bg"])],
                  foreground=[("disabled", p["outline"])],
                  indicatorbackground=[("pressed", p["surface"]),
                                       ("disabled", p["bg"]),
                                       ("alternate", p["accent"])])

    style.configure("TEntry", fieldbackground=p["field"], foreground=p["text"],
                    insertcolor=p["text"], bordercolor=p["outline"],
                    lightcolor=p["field"], darkcolor=p["field"])
    style.map("TEntry",
              background=[("readonly", p["bg"])],
              fieldbackground=[("disabled", p["bg"]), ("readonly", p["bg"])],
              foreground=[("disabled", p["outline"])],
              bordercolor=[("focus", p["accent"])],
              lightcolor=[("focus", p["accent"])],
              darkcolor=[("focus", p["accent"])])

    style.configure("TProgressbar", background=p["accent"],
                    troughcolor=p["field"], bordercolor=p["border"],
                    lightcolor=p["accent"], darkcolor=p["accent"])

    style.configure("TScrollbar", background=p["surface"],
                    troughcolor=p["bg"], bordercolor=p["border"],
                    lightcolor=p["surface"], darkcolor=p["surface"],
                    arrowcolor=p["dim"], gripcount=0)
    style.map("TScrollbar",
              background=[("disabled", p["bg"]), ("active", p["field"])],
              lightcolor=[("disabled", p["bg"]), ("active", p["field"])],
              darkcolor=[("disabled", p["bg"]), ("active", p["field"])],
              arrowcolor=[("disabled", p["outline"])])


def text_options(palette: dict) -> dict:
    """Colour and border options for a plain tk.Text widget in palette."""
    p = palette
    return {
        "background": p["surface"],
        "foreground": p["text"],
        "insertbackground": p["text"],
        "selectbackground": p["accent"],
        "selectforeground": p["on_accent"],
        "inactiveselectbackground": p["border"],
        "relief": "flat",
        "borderwidth": 0,
        "highlightthickness": 1,
        "highlightbackground": p["border"],
        "highlightcolor": p["accent"],
        "padx": 4,
        "pady": 4,
    }


def set_title_bar_theme(root, dark: bool, windll=None) -> bool:
    """On Windows, ask the window manager to draw root's title bar dark (dark
    is True) or light. Returns True when it accepted the setting and False on
    any other system or when any call fails. Never raises.

    windll replaces ctypes.windll."""
    # A failure leaves the system's default title bar. See
    # test_a_title_bar_that_cannot_be_set_is_reported_not_raised.
    try:
        import ctypes
        if windll is None:
            if not IS_WINDOWS:
                return False
            windll = ctypes.windll
        root.update_idletasks()
        hwnd = windll.user32.GetParent(root.winfo_id())
        if not hwnd:
            return False
        value = ctypes.c_int(1 if dark else 0)
        for attribute in (DWMWA_USE_IMMERSIVE_DARK_MODE,
                          DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1):
            result = windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), attribute, ctypes.byref(value),
                ctypes.sizeof(value))
            if result == 0:
                return True
    except Exception:
        return False
    return False


class Wizard:
    """The setup dialogue: one page per group of questions, then the install.

    Every page is built up front and shown one at a time, so Back never has to
    rebuild anything and an answer survives moving away from its page.

    next_page/prev_page and current_plan are the whole navigation surface, so a
    test can drive the dialogue without a person clicking. See
    tests/test_installer_gui.py TestWizard.

    When setup has run in this folder before, the dialogue opens on a choice
    between repairing the install and uninstalling it. The uninstall page
    shows exactly what will be removed, with an option to delete the saved
    data too; exit_code is EXIT_FINISH_UNINSTALL (or
    EXIT_FINISH_UNINSTALL_PARTIAL) when the runtime folders are left for the
    launcher script to remove after the window closes, EXIT_UNINSTALL_PARTIAL
    when something asked for was kept and nothing is left to remove, and
    EXIT_UNINSTALL_FAILED when the uninstall did not finish. While an
    uninstall runs, closing the window is refused.

    theme is "dark" or "light"; None follows detect_theme()."""

    def __init__(self, root, tk, ttk, filedialog, *, existing=None,
                 messagebox=None, theme: Optional[str] = None):
        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.theme = detect_theme() if theme is None else theme
        self.palette = PALETTES[self.theme]
        self.machine = detect_machine()
        self.recommended = recommended_backend(self.machine)
        entries = [r for r in backend_rows(self.machine) if r.key]
        self.first_backend = entries[0].key
        self.keep_choice_for = {r.key for r in entries if r.keep_choice}
        self.plugin_rows = plugin_choices()
        self.index = 0
        self.installing = False
        self.install_running = False
        self.existing = existing_install(ROOT) if existing is None else bool(existing)
        self.mode = "choose" if self.existing else "install"
        self.exit_code = 0

        root.title(f"{APP_NAME} Setup")
        root.geometry("660x600")
        root.minsize(580, 520)
        apply_theme(root, ttk, self.palette)

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.container = ttk.Frame(root, padding=18)
        self.container.pack(fill="both", expand=True)

        # SETUP-Q: backend
        self.backend_var = tk.StringVar(value=self.first_backend)
        # SETUP-Q: gpu-use
        self.gpu_var = tk.BooleanVar(value=spec.default_yes("gpu-use"))
        self.backend_var.trace_add("write", self._on_backend_picked)
        # SETUP-Q: data-folder
        self.portable_var = tk.BooleanVar(
            value=spec.default_choice("data-folder") == "portable")
        self.path_var = tk.StringVar(value=str(ROOT / "home"))
        self.path_var.trace_add("write", self._on_path_typed)
        self.missing_data = ""
        # SETUP-Q: keep-data
        if self.existing and spec.default_yes("keep-data"):
            current, exists = install_manifest().configured_data_dir(ROOT)
            if current and os.path.normcase(current) != os.path.normcase(str(ROOT / "home")):
                self.path_var.set(current)
                self.portable_var.set(False)
                if not exists:
                    self.missing_data = current
        # SETUP-Q: tooling-store
        self.store_var = tk.BooleanVar(value=launcher_store() == "portable")
        self.bootstrap = launcher_bootstrap()
        self.repointed = os.environ.get(REPOINTED_ENV, "") == "1"
        # Looked up on first need (only once Shared is chosen): None = not yet.
        self._folder_tooling: Optional[bool] = None
        self.per_user_uv: Optional[str] = None
        self._per_user_looked = False
        # SETUP-Q: uv-install
        self.get_uv_var = tk.BooleanVar(value=spec.default_yes("uv-install"))
        # SETUP-Q: window-mode
        self.appwin_var = tk.BooleanVar(
            value=spec.default_choice("window-mode") == "app-window")
        # SETUP-Q: global-command
        self.path_cmd_var = tk.BooleanVar(value=spec.default_yes("global-command"))
        # SETUP-Q: shortcut
        self.shortcut_var = tk.StringVar(value=spec.default_choice("shortcut"))
        # SETUP-Q: plugin-deps
        self.deps_var = tk.BooleanVar(value=spec.default_yes("plugin-deps"))
        # SETUP-Q: plugins
        self.plugin_vars = {
            name: tk.BooleanVar(value=name in RECOMMENDED_PLUGINS)
            for name, _ in self.plugin_rows
        }
        # SETUP-Q: replace-venv
        self.replace_venv_var = tk.BooleanVar(value=spec.default_yes("replace-venv"))
        # SETUP-Q: own-build-dir
        self.own_dir_var = tk.StringVar(value=spec.question("own-build-dir").default)
        # SETUP-Q: existing-install
        self.choice_var = tk.StringVar(value=spec.default_choice("existing-install"))
        # SETUP-Q: uninstall-data
        self.purge_var = tk.BooleanVar(value=spec.default_yes("uninstall-data"))

        self.pages = []
        self._build_tooling_page()
        self._build_runtime_page()
        self._build_location_page()
        self._build_features_page()
        self._build_options_page()
        self._build_install_page()
        self._build_choice_frame()
        self._build_uninstall_frame()
        self._build_footer()
        if self.repointed:
            self.mode = "install"
            self._show(1)
        elif self.existing:
            self._show_choice()
        else:
            self._show(0)
        set_title_bar_theme(root, self.theme == "dark")

    # -- pages --------------------------------------------------------------

    def _page(self, title):
        frame = self.ttk.Frame(self.container)
        self.pages.append((title, frame))
        return frame

    def _heading(self, parent, text, sub=""):
        self.ttk.Label(parent, text=text,
                       font=("Segoe UI", 15, "bold")).pack(anchor="w")
        if sub:
            self.ttk.Label(parent, text=sub, wraplength=590,
                           style="Dim.TLabel").pack(anchor="w", pady=(2, 12))

    def _build_tooling_page(self):
        ttk = self.ttk
        page = self._page(TOOLING_PAGE)
        self._heading(page, f"Install {APP_NAME}",
                      "Every answer has a sensible default, so you can click "
                      "through this.")
        ttk.Label(page, text=spec.TOOLING_STORE_TEXT, wraplength=590,
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Style(self.root).configure("Wrap.TRadiobutton", wraplength=560)
        portable = ttk.Radiobutton(page, text=spec.TOOLING_PORTABLE_TEXT, value=True,
                                   variable=self.store_var, command=self._on_store_changed,
                                   style="Wrap.TRadiobutton")
        portable.pack(anchor="w", pady=(4, 0))
        shared = ttk.Radiobutton(page, text=spec.tooling_shared_text(), value=False,
                                 variable=self.store_var, command=self._on_store_changed,
                                 style="Wrap.TRadiobutton")
        shared.pack(anchor="w")
        self.get_uv_box = ttk.Checkbutton(
            page, text=f"{spec.UV_MISSING_TEXT} {spec.UV_INSTALL_TEXT}",
            variable=self.get_uv_var)
        self.tooling_controls = (portable, shared, self.get_uv_box)
        self.tooling_note = ttk.Label(page, text=self.tooling_note_text(),
                                      wraplength=560, style="Dim.TLabel")
        self.tooling_note.pack(anchor="w", pady=(14, 0), side="bottom")
        self._on_store_changed()

    def tooling_note_text(self) -> str:
        """What the tooling page says about the tooling already in use: what the
        launcher put into the folder to open this window, or the per-user uv
        the window was opened on again after Shared was chosen."""
        if self.repointed:
            exe = find_uv(ROOT) or "uv"
            said = f"Shared: this window runs on {exe}."
            if os.environ.get(UV_INSTALLED_ENV) == "1":
                said += (" Setup installed it at its per-user location and added that "
                         "to your user PATH.")
            return said
        if not self.bootstrap:
            return ""
        try:
            version = uv_tool().read_pin(ROOT)[0]
        except Exception:
            version = ""
        named = {"uv": f"uv {version}".rstrip() + f" in {ROOT / '.uv'}",
                 "python": f"Python {PYVER} in {ROOT / '.python'}",
                 "cache": f"its downloads in {ROOT / '.cache'}"}
        return ("To open this window, setup put " + ", ".join(named[n] for n in self.bootstrap)
                + ". Portable keeps using them; Shared removes them again and uses "
                  "the per-user uv and its Python instead.")

    def on_folder_tooling(self) -> bool:
        """window_runs_on_folder_tooling(), looked up once."""
        if self._folder_tooling is None:
            self._folder_tooling = window_runs_on_folder_tooling()
        return self._folder_tooling

    def _find_per_user_uv(self) -> Optional[str]:
        """uv_tool.per_user_uv(ROOT), stored in per_user_uv."""
        self.per_user_uv = uv_tool().per_user_uv(ROOT)
        self._per_user_looked = True
        return self.per_user_uv

    def _shared_needs_install(self) -> bool:
        """Whether choosing Shared now would have to install the per-user uv.
        Looks nothing up while Portable is chosen."""
        if self.store_var.get() or not self.on_folder_tooling():
            return False
        if not self._per_user_looked:
            self._find_per_user_uv()
        return self.per_user_uv is None

    def _on_store_changed(self) -> None:
        """Show the uv-install question only while Shared is chosen and there
        is no per-user uv to switch to."""
        if self._shared_needs_install():
            self.get_uv_box.pack(anchor="w", pady=(8, 0), padx=(22, 0))
        else:
            self.get_uv_box.pack_forget()

    def _leave_tooling_page(self) -> bool:
        """Whether the dialogue may go on from the tooling page. Portable, or a
        window that already runs on tooling outside the folder, goes on. Shared
        on the folder's own tooling ends the window for the launcher to open
        it again on the per-user uv: at once when there is one, after
        installing it (asked by the uv-install box) when there is none; with
        the box cleared the page says Shared needs it and stays."""
        if self.store_var.get() or not self.on_folder_tooling():
            return True
        if self._find_per_user_uv() is not None:
            self._repoint(EXIT_USE_SHARED_UV)
            return False
        if not self.get_uv_var.get():
            self._on_store_changed()
            self.status.configure(text=SHARED_NEEDS_UV)
            return False
        self._install_shared_uv()
        return False

    def _repoint(self, code: int) -> None:
        """End the window with *code* for the launcher to open it again on the
        per-user uv."""
        self.exit_code = code
        self.root.destroy()

    def _install_shared_uv(self) -> None:
        """Install the pinned uv at its per-user location on a worker thread,
        with the window locked meanwhile; then _repoint, or say why not."""
        self.installing = True
        self.install_running = True
        self.back.configure(state="disabled")
        self.action.configure(state="disabled")
        for control in self.tooling_controls:
            control.state(["disabled"])
        self.status.configure(text="Installing uv at its per-user location ...")
        self.lines = queue.Queue()

        def work():
            tool = uv_tool()
            try:
                exe = tool.bootstrap_uv(ROOT, shared=True,
                                        emit=lambda s: self.lines.put(("log", s)))
            except tool.UvBootstrapError as e:
                self.lines.put(("shared-uv", (None, str(e))))
                return
            except Exception as e:              # never leave the UI hanging
                self.lines.put(("shared-uv", (None, f"the uv installer could not run: {e}")))
                return
            self.lines.put(("shared-uv", (str(exe), "")))
        threading.Thread(target=work, daemon=True).start()
        self.root.after(80, self._pump_shared_uv)

    def _pump_shared_uv(self) -> None:
        """Window-thread side of _install_shared_uv."""
        try:
            while True:
                kind, payload = self.lines.get_nowait()
                if kind == "log":
                    self.status.configure(text=str(payload))
                    continue
                exe, error = payload
                self.installing = False
                self.install_running = False
                self.action.configure(state="normal")
                self.back.configure(state="normal" if self.existing else "disabled")
                for control in self.tooling_controls:
                    control.state(["!disabled"])
                if exe:
                    self.per_user_uv = exe
                    self._repoint(EXIT_USE_NEW_SHARED_UV)
                    return
                said = (f"uv was not installed at its per-user location: {error}. "
                        "Choose Portable, or install uv yourself "
                        "(winget install astral-sh.uv / Astral's installer) and run setup again.")
                self.status.configure(text=said)
                show = getattr(self.messagebox, "showerror", None)
                if show is not None:
                    show(f"{APP_NAME} Setup", said)
                return
        except queue.Empty:
            pass
        self.root.after(80, self._pump_shared_uv)

    def _build_runtime_page(self):
        ttk = self.ttk
        page = self._page("Inference runtime")
        self._heading(page, "Inference runtime")
        if self.machine.vendors and self.recommended != "cpu":
            ttk.Checkbutton(page, text="Use GPU acceleration - clear for CPU only",
                            variable=self.gpu_var,
                            command=self._on_gpu_toggled).pack(anchor="w", pady=(4, 4))
        ttk.Label(page, text="Which inference runtime should LocaLM use?",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Style(self.root).configure("Wrap.TRadiobutton", wraplength=560)
        texts = dict(backend_choices(self.machine))
        for entry in backend_rows(self.machine):
            if entry.key:
                ttk.Radiobutton(page, text=texts[entry.key], value=entry.key,
                                variable=self.backend_var, style="Wrap.TRadiobutton").pack(
                    anchor="w", pady=(8 if entry.key == spec.OWN else 0, 0))
            else:
                ttk.Label(page, text=entry.text, wraplength=590,
                          style="Dim.TLabel").pack(anchor="w", pady=(6, 0))
        row = ttk.Frame(page)
        ttk.Label(row, text="Your build folder (with the last option; blank = "
                            "skip):").pack(side="left")
        ttk.Entry(row, textvariable=self.own_dir_var, width=26).pack(side="left", padx=6)
        ttk.Button(row, text="Browse...", command=self._browse_build).pack(side="left")
        row.pack(anchor="w", pady=(6, 0), padx=(22, 0))

    def _on_backend_picked(self, *_event) -> None:
        """The GPU box is ticked for every runtime but cpu."""
        self.gpu_var.set(self.backend_var.get() != "cpu")

    def _on_gpu_toggled(self) -> None:
        """CPU only selects the cpu runtime; GPU again selects the recommendation
        when cpu was selected."""
        if not self.gpu_var.get():
            self.backend_var.set("cpu")
        elif self.backend_var.get() == "cpu":
            self.backend_var.set(self.first_backend if self.first_backend != "cpu"
                                 else self.recommended)

    def _build_location_page(self):
        ttk = self.ttk
        page = self._page("Where things live")
        self._heading(page, "Where things live",
                      "Both of these can stay inside this folder, which keeps "
                      "the install self-contained.")

        ttk.Label(page, text="Models and data",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Style(self.root).configure("Wrap.TRadiobutton", wraplength=560)
        ttk.Radiobutton(page, text=spec.DATA_PORTABLE_TEXT, value=True,
                        variable=self.portable_var,
                        style="Wrap.TRadiobutton").pack(anchor="w")
        ttk.Label(page, text=str(ROOT / "home"), style="Dim.TLabel",
                  wraplength=560).pack(anchor="w", padx=(22, 0))
        row = ttk.Frame(page)
        ttk.Radiobutton(row, text="A folder I choose:", value=False,
                        variable=self.portable_var).pack(side="left")
        ttk.Entry(row, textvariable=self.path_var, width=30).pack(side="left", padx=6)
        ttk.Button(row, text="Browse...", command=self._browse).pack(side="left")
        row.pack(anchor="w", pady=(2, 0))
        note = install_manifest().env_data_dir_note()
        if note:
            ttk.Label(page, text=f"[!] {note}", wraplength=560,
                      style="Warn.TLabel").pack(anchor="w", pady=(4, 0))
        if self.missing_data:
            ttk.Label(page, text=f"[!] The data folder this install uses, "
                                 f"{self.missing_data}, is not available right now "
                                 "(a drive that is not connected, or a network folder "
                                 "that is offline). Connect it before you continue, "
                                 "or choose another folder.",
                      wraplength=560, style="Warn.TLabel").pack(anchor="w", pady=(4, 0))

        if (ROOT / ".venv").exists():
            kind = "LocaLM" if venv_is_ours(ROOT) else "Foreign"
            ttk.Label(page, text="Python environment",
                      font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(16, 0))
            ttk.Checkbutton(page, text=f"{kind} .venv found. Replace it (reinstall "
                                       "from scratch)",
                            variable=self.replace_venv_var).pack(anchor="w")

    def _build_features_page(self):
        ttk = self.ttk
        page = self._page("Optional features")
        self._heading(page, "Optional features",
                      "Chat is always installed. Pick anything else you want; "
                      "you can add or remove these later in Settings.")
        if not self.plugin_rows:
            ttk.Label(page, text="The feature list could not be read, so none "
                                 "are preselected. Choose them after setup "
                                 "with:  localm plugin setup",
                      wraplength=590, style="Warn.TLabel").pack(anchor="w")
            return
        for name, desc in self.plugin_rows:
            ttk.Checkbutton(page, text=f"{name} - {desc}",
                            variable=self.plugin_vars[name]).pack(anchor="w")
        ttk.Checkbutton(page, text="Also install what these features need "
                                   "(downloads more)",
                        variable=self.deps_var).pack(anchor="w", pady=(14, 0))

    def _build_options_page(self):
        ttk = self.ttk
        page = self._page("Options")
        self._heading(page, "Options", "The last few. None of these is required.")
        ttk.Checkbutton(page, text="Open LocaLM in its own app window instead of "
                                   "a browser tab",
                        variable=self.appwin_var).pack(anchor="w")
        if sys.platform.startswith("linux"):
            ttk.Label(page, text=LINUX_APP_WINDOW_NOTE, style="Dim.TLabel",
                      wraplength=520).pack(anchor="w", padx=(22, 0))
        ttk.Checkbutton(page, text=GLOBAL_COMMAND_TEXT,
                        variable=self.path_cmd_var).pack(anchor="w")
        if sys.platform == "darwin":
            ttk.Label(page, text="macOS gets no shortcut: start LocaLM with "
                                 "./localm-launcher.sh or ./localm.sh gui.",
                      wraplength=520).pack(anchor="w", pady=(14, 0))
            return
        ttk.Label(page, text="Desktop shortcut:" if IS_WINDOWS else "Shortcut:",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(14, 0))
        for key, text in (("launcher", "Launcher menu (GUI / chat / server / coder)"),
                          ("gui", "Straight to the GUI"),
                          ("none", "No shortcut")):
            ttk.Radiobutton(page, text=text, value=key,
                            variable=self.shortcut_var).pack(anchor="w")

    def _build_install_page(self):
        ttk = self.ttk
        tk = self.tk
        page = self._page("Installing")
        self.step_label = ttk.Label(page, text="", font=("Segoe UI", 11, "bold"))
        self.data_label = ttk.Label(page, text="", wraplength=590, style="Dim.TLabel")
        self.bar = ttk.Progressbar(page, mode="determinate")
        self.log = tk.Text(page, height=18, wrap="none", font=("Consolas", 9),
                           **text_options(self.palette))
        self.log_scroll = ttk.Scrollbar(page, command=self.log.yview)
        self.log.configure(yscrollcommand=self.log_scroll.set, state="disabled")

    def _build_choice_frame(self):
        ttk = self.ttk
        frame = self.choice_frame = ttk.Frame(self.container)
        self._heading(frame, f"{APP_NAME} is already set up here",
                      f"{ROOT}\nWhat would you like to do?")
        ttk.Radiobutton(frame, text="Repair or reinstall - your chats, settings "
                                    "and models are kept",
                        value="repair", variable=self.choice_var).pack(anchor="w")
        ttk.Radiobutton(frame, text=f"Uninstall {APP_NAME} from this computer",
                        value="uninstall", variable=self.choice_var).pack(anchor="w")

    def _build_uninstall_frame(self):
        ttk = self.ttk
        tk = self.tk
        frame = self.uninstall_frame = ttk.Frame(self.container)
        self._heading(frame, f"Uninstall {APP_NAME}",
                      "This removes what setup installed in this folder and "
                      "anything it added elsewhere (shortcut, PATH entry).")
        ttk.Checkbutton(frame, text="Also delete my saved data - chats, settings, "
                                    "downloaded models, generated images",
                        variable=self.purge_var,
                        command=self._refresh_plan).pack(anchor="w", pady=(0, 8))
        self.plan_text = tk.Text(frame, height=16, wrap="none", font=("Consolas", 9),
                                 **text_options(self.palette))
        self.plan_text.pack(fill="both", expand=True)
        self.plan_text.configure(state="disabled")

    def _refresh_plan(self) -> None:
        """Show what uninstall would do with the current choices."""
        try:
            im = install_manifest()
            rep = im.uninstall(ROOT, purge_data=bool(self.purge_var.get()),
                               dry_run=True, defer_runtime=True)
            lines = im.format_report(rep)
        except Exception as e:
            lines = [f"[!] Could not work out what to remove: {e}"]
        self.plan_text.configure(state="normal")
        self.plan_text.delete("1.0", "end")
        self.plan_text.insert("end", "\n".join(lines) + "\n")
        self.plan_text.configure(state="disabled")

    def _build_footer(self):
        ttk = self.ttk
        footer = ttk.Frame(self.container)
        footer.pack(fill="x", side="bottom", pady=(12, 0))
        self.status = ttk.Label(footer, text="", wraplength=480, justify="left")
        self.status.pack(side="left")
        self.action = ttk.Button(footer, text="Next", command=self.next_page)
        self.action.pack(side="right")
        self.back = ttk.Button(footer, text="Back", command=self.prev_page)
        self.back.pack(side="right", padx=(0, 8))

    # -- navigation ---------------------------------------------------------

    @property
    def last_question_page(self) -> int:
        return len(self.pages) - 2

    def _hide_all(self) -> None:
        for _, frame in self.pages:
            frame.pack_forget()
        self.choice_frame.pack_forget()
        self.uninstall_frame.pack_forget()

    def _show(self, i: int) -> None:
        self._hide_all()
        self.pages[i][1].pack(fill="both", expand=True)
        self.index = i
        self.status.configure(text="")
        self.back.configure(state="disabled" if i == 0 and not self.existing
                            else "normal")
        self.action.configure(
            text="Install" if i == self.last_question_page else "Next")

    def _show_choice(self) -> None:
        self._hide_all()
        self.mode = "choose"
        self.choice_frame.pack(fill="both", expand=True)
        self.status.configure(text="")
        self.back.configure(state="disabled")
        self.action.configure(text="Next")

    def _show_uninstall(self) -> None:
        self._hide_all()
        self.mode = "uninstall"
        self.uninstall_frame.pack(fill="both", expand=True)
        self.status.configure(text="")
        self.back.configure(state="normal")
        self.action.configure(text="Uninstall")
        self._refresh_plan()

    def _problem(self) -> str:
        """Why the current page cannot be left, or empty."""
        if (self.pages[self.index][0] == "Inference runtime"
                and self.own_dir_var.get().strip() and self.backend_var.get() != spec.OWN):
            return ("A build folder is set: choose 'I will build or provide my own', "
                    "or clear the folder.")
        if self.pages[self.index][0] == "Where things live":
            if not self.portable_var.get() and not self.path_var.get().strip():
                return "Choose a data folder, or pick the one inside this folder."
            # SETUP-Q: data-offline
            if (self.missing_data and not self.portable_var.get()
                    and os.path.normcase(self.path_var.get().strip())
                    == os.path.normcase(self.missing_data)
                    and not os.path.isdir(self.missing_data)):
                return "That data folder is not available: connect it, or choose another."
            if not self.portable_var.get():
                try:
                    install_manifest().check_data_dir(ROOT, self.path_var.get())
                except ValueError as e:
                    return str(e)
        return ""

    def next_page(self) -> None:
        if self.installing:
            return
        if self.mode == "choose":
            if self.choice_var.get() == "uninstall":
                self._show_uninstall()
            else:
                self.mode = "install"
                self._show(0)
            return
        if self.mode == "uninstall":
            self.start_uninstall()
            return
        problem = self._problem()
        if problem:
            self.status.configure(text=problem)
            return
        if self.pages[self.index][0] == TOOLING_PAGE and not self._leave_tooling_page():
            return
        if self.index == self.last_question_page:
            self.start_install()
            return
        self._show(self.index + 1)

    def prev_page(self) -> None:
        if self.installing:
            return
        if self.mode == "uninstall" or (self.mode == "install" and self.index == 0
                                        and self.existing):
            self._show_choice()
            return
        if self.mode != "install" or self.index == 0:
            return
        self._show(self.index - 1)

    def current_plan(self) -> Plan:
        """Everything the pages have collected so far."""
        return Plan(
            backend=self.backend_var.get(),
            app_window=bool(self.appwin_var.get()),
            portable_data=bool(self.portable_var.get()),
            data_path=self.path_var.get().strip(),
            shortcut=self.shortcut_var.get(),
            add_to_path=bool(self.path_cmd_var.get()),
            portable_store=bool(self.store_var.get()),
            plugins=tuple(n for n, _ in self.plugin_rows
                          if self.plugin_vars[n].get()),
            plugin_deps=bool(self.deps_var.get()),
            replace_venv=bool(self.replace_venv_var.get()),
            own_build_dir=self.own_dir_var.get().strip(),
            keep_choice=self.backend_var.get() in self.keep_choice_for,
        )

    def _browse_build(self) -> None:
        chosen = self.filedialog.askdirectory(title="Choose your llama.cpp build folder")
        if chosen:
            self.own_dir_var.set(chosen)
            self.backend_var.set(spec.OWN)

    def _browse(self) -> None:
        chosen = self.filedialog.askdirectory(title="Choose a data folder")
        if chosen:
            self.path_var.set(chosen)
            self.portable_var.set(False)

    def _on_path_typed(self, *_args) -> None:
        if _is_custom_folder_text(self.path_var.get()):
            self.portable_var.set(False)

    # -- running the install ------------------------------------------------

    def start_install(self) -> None:
        plan = self.current_plan()
        record_error = take_over_bootstrap() if plan.portable_store else ""
        self.installing = True
        self.install_running = True
        self._show(len(self.pages) - 1)
        self.step_label.pack(anchor="w")
        self.data_label.pack(anchor="w")
        self.bar.pack(fill="x", pady=(8, 10))
        self.log.pack(side="left", fill="both", expand=True)
        self.log_scroll.pack(side="right", fill="y")
        self.back.configure(state="disabled")
        self.action.configure(state="disabled", text="Installing...")

        self.lines = queue.Queue()
        global ASK
        ASK = self._ask_from_worker
        if record_error:
            self._emit(record_error)
        resume = begin_journal(self._emit)
        steps = window_steps(plan, resume)
        threading.Thread(target=self._worker, args=(steps,), daemon=True).start()
        self.root.after(80, self._pump)

    def _emit(self, text: str) -> None:
        self.lines.put(("log", text))

    def _log_line(self, text: str) -> None:
        """Append *text* to the install log (window thread only)."""
        self.log.configure(state="normal")
        self.log.insert("end", str(text) + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _confirm(self, text: str, default: bool) -> bool:
        """A yes/no dialog; *default* when the window has no dialogs."""
        if self.messagebox is None:
            return default
        return bool(self.messagebox.askyesno(f"{APP_NAME} Setup", text,
                                             default="yes" if default else "no"))

    def _ask_from_worker(self, question: dict) -> str:
        """ASK for the install thread: hands *question* to the window thread and
        waits for the answer."""
        box: list = []
        done = threading.Event()
        self.lines.put(("ask", (question, box, done)))
        done.wait()
        return box[0] if box else str(question.get("unanswered", question.get("default", "")))

    def _show_question(self, question: dict) -> str:
        """Ask *question* in a dialog and return the answer; its default when
        the window has no dialogs."""
        default = str(question.get("default", ""))
        text = str(question.get("text", ""))
        if self.messagebox is None:
            return default
        if question.get("kind") == "choose":
            return self._choose_dialog(text, question.get("choices") or [], default)
        if question.get("buttons"):
            return self._button_dialog(text, question["buttons"], default)
        yes = self.messagebox.askyesno(f"{APP_NAME} Setup", text,
                                       default="yes" if default == "y" else "no")
        return "y" if yes else "n"

    def _choose_dialog(self, text: str, choices: list, default: str) -> str:
        """A modal pick from *choices* ``[answer, label]``; *default* when the
        dialog is closed."""
        tk, ttk = self.tk, self.ttk
        top = tk.Toplevel(self.root)
        top.title(f"{APP_NAME} Setup")
        top.transient(self.root)
        picked = tk.StringVar(value=default)
        ttk.Label(top, text=text, wraplength=420).pack(anchor="w", padx=14, pady=(12, 6))
        for answer, label in choices:
            ttk.Radiobutton(top, text=str(label), value=str(answer),
                            variable=picked).pack(anchor="w", padx=14)
        result = [default]

        def ok():
            result[0] = picked.get()
            top.destroy()
        ttk.Button(top, text="OK", command=ok).pack(anchor="e", padx=14, pady=12)
        top.protocol("WM_DELETE_WINDOW", top.destroy)
        top.grab_set()
        self.root.wait_window(top)
        return result[0]

    def _button_dialog(self, text: str, buttons: tuple, default: str) -> str:
        """A modal question with *buttons*, the words for "y" and for "n". The one
        for *default* has the focus; closing the dialog or Esc is "n"."""
        tk, ttk = self.tk, self.ttk
        top = tk.Toplevel(self.root)
        top.title(f"{APP_NAME} Setup")
        top.transient(self.root)
        ttk.Label(top, text=text, wraplength=420).pack(anchor="w", padx=14, pady=(12, 6))
        result = ["n"]

        def answer(value: str) -> None:
            result[0] = value
            top.destroy()
        row = ttk.Frame(top)
        row.pack(anchor="e", padx=14, pady=12)
        for value, label in zip("yn", buttons, strict=True):
            button = ttk.Button(row, text=label, command=lambda v=value: answer(v),
                                default="active" if value == default else "normal")
            button.bind("<Return>", lambda _e, v=value: answer(v))
            button.pack(side="left", padx=(8, 0))
            if value == default:
                button.focus_set()
        top.bind("<Escape>", lambda _e: answer("n"))
        top.grab_set()
        self.root.wait_window(top)
        return result[0]

    def _worker(self, steps: list[Step]) -> None:
        def on_step(i: int, total: int, label: str) -> None:
            self.lines.put(("step", (i, total, label)))

        failures, fatal = run_steps(steps, self._emit, on_step)
        if fatal:
            self.lines.put(("done", fatal))
            return
        self.lines.put(("done", None if not failures
                        else "PARTIAL:" + "; ".join(failures)))

    def _pump(self) -> None:
        try:
            while True:
                kind, payload = self.lines.get_nowait()
                if kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert("end", str(payload) + "\n")
                    self.log.see("end")
                    self.log.configure(state="disabled")
                elif kind == "step":
                    i, total, label = payload
                    self.step_label.configure(
                        text=f"Step {i + 1} of {total}: {label}")
                    self.bar.configure(maximum=total, value=i)
                elif kind == "ask":
                    question, box, done = payload
                    try:
                        box.append(self._show_question(question))
                    except Exception as e:
                        self.lines.put(("log", f"[!] could not show the question "
                                               f"({e}); using its default"))
                    finally:
                        done.set()
                elif kind == "done":
                    self._finish(payload)
                    return
                elif kind == "uninstalled":
                    self._finish_uninstall(payload)
                    return
                elif kind == "reported":
                    self.action.configure(state="normal")
                    return
        except queue.Empty:
            pass
        self.root.after(80, self._pump)

    def _on_close(self) -> None:
        if self.install_running:
            if self.messagebox is not None:
                self.messagebox.showinfo(
                    f"{APP_NAME} Setup",
                    "Setup is still running. Close this window when it has "
                    "finished; stopping it now would leave this folder half "
                    "installed.")
            return
        if self.installing and self.mode == "uninstalling":
            if self.messagebox is not None:
                self.messagebox.showinfo(
                    f"Uninstall {APP_NAME}",
                    "The uninstall is still running. Close this window when it "
                    "has finished.")
            return
        self.root.destroy()

    # -- running the uninstall ----------------------------------------------

    def start_uninstall(self) -> None:
        purge = bool(self.purge_var.get())
        if self.messagebox is not None:
            question = (f"Remove {APP_NAME} from this folder?\n\n"
                        + ("Your saved data will be DELETED too."
                           if purge else "Your saved data is kept."))
            # SETUP-Q: uninstall-confirm
            default = "yes" if spec.default_yes("uninstall-confirm") else "no"
            if not self.messagebox.askyesno(f"Uninstall {APP_NAME}", question,
                                            default=default):
                return
        self.installing = True
        self.mode = "uninstalling"
        self._hide_all()
        self.pages[-1][1].pack(fill="both", expand=True)
        self.step_label.configure(text=f"Uninstalling {APP_NAME} ...")
        self.step_label.pack(anchor="w")
        self.log.pack(side="left", fill="both", expand=True)
        self.log_scroll.pack(side="right", fill="y")
        self.back.configure(state="disabled")
        self.action.configure(state="disabled", text="Uninstalling...")
        self.lines = queue.Queue()
        threading.Thread(target=self._uninstall_worker, args=(purge,),
                         daemon=True).start()
        self.root.after(80, self._pump)

    def _uninstall_worker(self, purge: bool) -> None:
        try:
            im = install_manifest()
            rep = im.uninstall(ROOT, purge_data=purge, force=True,
                               stop_running=True, defer_runtime=True)
            for line in im.format_report(rep):
                self.lines.put(("log", line))
        except Exception as e:                  # never leave the UI hanging
            rep = {"exit": 1, "error": str(e)}
            self.lines.put(("log", f"[!] Uninstall failed: {e}"))
        self.lines.put(("uninstalled", rep))

    def _finish_uninstall(self, rep: dict) -> None:
        self.installing = False
        self.action.configure(text="Close", state="normal", command=self.root.destroy)
        if rep.get("exit") not in (0, 2):
            self.exit_code = EXIT_UNINSTALL_FAILED
            self.step_label.configure(text="Uninstall could not finish.")
            self.status.configure(text=(rep.get("error") or
                                        f"See above. Close any {APP_NAME} window "
                                        "and try again."))
            return
        pending = (ROOT / ".localm-uninstall-pending").is_file()
        partial = rep.get("exit") == 2
        if pending:
            self.exit_code = EXIT_FINISH_UNINSTALL_PARTIAL if partial else EXIT_FINISH_UNINSTALL
        else:
            self.exit_code = EXIT_UNINSTALL_PARTIAL if partial else 0
        self.step_label.configure(
            text=f"{APP_NAME} is removed"
                 + (", but some things you asked to delete were not deleted."
                    if partial else ".")
                 + (" Close this window to finish." if pending else ""))
        if partial:
            self.status.configure(text="See REFUSED in the list above for what was kept and why.")
        else:
            self.status.configure(
                text="The Python runtime this window runs on is removed after it "
                     "closes." if pending else "Done.")

    def _finish(self, error: Optional[str]) -> None:
        self.install_running = False
        self.bar.configure(value=self.bar["maximum"])
        if error is None or str(error).startswith("PARTIAL:"):
            own, _exists = install_manifest().configured_data_dir(ROOT)
            if own:
                self.data_label.configure(
                    text="\n".join(install_manifest().data_dir_lines(own)))
        if error is None:
            self.step_label.configure(text=f"{APP_NAME} is installed.")
            self.status.configure(text="\n".join(["Done.", *unfinished_lines()]))
            self.action.configure(text=f"Start {APP_NAME}", state="normal",
                                  command=self._launch)
        elif str(error).startswith("PARTIAL:"):
            detail = str(error)[len("PARTIAL:"):]
            self.step_label.configure(
                text=f"{APP_NAME} is installed, but some optional steps did "
                     "not finish.")
            self.status.configure(text="\n".join([detail, *unfinished_lines()]))
            self.action.configure(text=f"Start {APP_NAME}", state="normal",
                                  command=self._launch)
        else:
            self.step_label.configure(text="Setup could not finish.")
            self.status.configure(text=str(error))
            self.action.configure(text="Close", state="normal",
                                  command=self.root.destroy)
            if self.messagebox is not None:
                self._start_report(str(error))

    def _start_report(self, error: str) -> None:
        """Run report_problem on a worker thread: its questions are asked on the
        window thread through the queue, its output goes to the log."""
        self.action.configure(state="disabled")
        threading.Thread(target=self._report_worker, args=(error,), daemon=True).start()
        self.root.after(80, self._pump)

    def _confirm_from_worker(self, text: str, default: bool, buttons: tuple = ()) -> bool:
        """A yes/no question for a worker thread, asked on the window thread. A
        question that could not be shown counts as no."""
        return self._ask_from_worker(
            {"kind": "yesno", "text": text, "default": "y" if default else "n", "buttons": buttons,
             "unanswered": "n"}) == "y"

    def _report_worker(self, error: str) -> None:
        try:
            report_problem("localm setup could not finish", error,
                           self._confirm_from_worker, self._emit)
        except Exception as e:                  # never leave the UI hanging
            self._emit(f"[!] the problem report could not be made: {e}")
        self.lines.put(("reported", None))

    def _launch(self) -> None:
        exe = venv_bin(ROOT) / ("localm.exe" if IS_WINDOWS else "localm")
        # With LOG_ENV set, LocaLM gets no handle on this window's output file.
        quiet = ({"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                  "stderr": subprocess.DEVNULL} if os.environ.get(LOG_ENV) else {})
        try:
            subprocess.Popen([str(exe), "gui"], cwd=str(ROOT), **quiet, env={
                k: v for k, v in os.environ.items() if k not in ("LOCALM_SETUP", "UV_SYSTEM_CERTS")})
        except OSError:
            pass
        self.root.destroy()


def main() -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    wizard = Wizard(root, tk, ttk, filedialog, messagebox=messagebox)
    bring_to_front(root)
    place_on_screen(root)
    root.after(150, close_splash)
    root.mainloop()
    return wizard.exit_code


def window_position(screen_w: int, screen_h: int, w: int, h: int) -> tuple:
    """(x, y) that centres a w x h window on a screen_w x screen_h screen, 40
    pixels above the middle (room for a taskbar), never off the top left."""
    return max(0, (screen_w - w) // 2), max(0, (screen_h - h) // 2 - 40)


def place_on_screen(root) -> None:
    """Move *root* to window_position on its screen."""
    root.update_idletasks()
    x, y = window_position(root.winfo_screenwidth(), root.winfo_screenheight(),
                           root.winfo_width(), root.winfo_height())
    root.geometry(f"+{x}+{y}")


def bring_to_front(root) -> None:
    """Raise *root* above other windows and give it the focus once it shows;
    a window manager that refuses leaves it where it opened."""
    try:
        root.lift()
        root.attributes("-topmost", True)
        root.after(400, lambda: root.attributes("-topmost", False))
        root.focus_force()
    except Exception:
        return


def no_uv_exit() -> int:
    """Say in a dialog (and on stderr) that uv was not found; returns exit
    code 2."""
    said = "uv is required and was not found. Run setup.bat / setup.sh instead."
    print(said, file=sys.stderr)
    close_splash()
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(f"{APP_NAME} Setup", said)
        root.destroy()
    except Exception as e:
        print(f"[!] the message could not be shown in a window: {e}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    if find_uv(ROOT) is None:
        raise SystemExit(no_uv_exit())
    raise SystemExit(main())
