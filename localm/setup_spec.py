# SPDX-License-Identifier: AGPL-3.0-or-later
"""What every setup variant asks and installs.

setup.bat, setup.sh, setup-gui.bat, setup-gui.sh and installer/gui.py offer the
same install. This module holds the parts they share as data: the questions with
their choices and defaults, the extras installed, the llama.cpp backend menu and
the plugin list with its preselected set.

Standard library only: setup.bat and setup.sh call it as
``python -m localm.setup_spec ...`` on the bare interpreter of a fresh ``.venv``
before localm is installed into it, and installer/gui.py imports it on uv's
managed Python.

Every prompt in a variant carries a ``SETUP-Q: <id>`` marker naming its
question here.

CLI (one answer per line on stdout, exit 0; exit 2 on a usage error):

    python -m localm.setup_spec backend-menu <recommended>
        "<number>\\t<backend>\\t<label>" per menu entry, in menu order
    python -m localm.setup_spec backend-hint
        the offered backends as "a|b|c", or "backend" when there are none
    python -m localm.setup_spec extras [app-window]
        the pip extras to install, comma-separated
    python -m localm.setup_spec install-args <extras>
        the uv arguments that install localm and those comma-separated extras from
        the uv.lock in the current folder; exit 1, with a note on stderr, when
        there is no uv.lock
    python -m localm.setup_spec plugins
        the plugins a user can choose, space-separated
    python -m localm.setup_spec plugin-defaults
        the preselected plugins, comma-separated
    python -m localm.setup_spec menu-entry launcher|gui <install folder>
        the Linux application menu entry (.desktop file text) for that choice
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ALL_PLATFORMS = ("win32", "linux", "darwin")
POSIX = ("linux", "darwin")

CONSOLE = "console"
GUI = "gui"

RECOMMENDED_PLUGINS = ("coder", "rag", "web", "tts")

# The graphical installer runs `localm setup-llama` with ASK_ENV=stdio; each
# question it asks is one ASK_PREFIX + JSON line on stdout, answered by one line
# on stdin.
ASK_ENV = "LOCALM_SETUP_ASK"
ASK_PREFIX = "@@localm-ask "

# The exit code of `localm setup-llama` when the runtime is in place but cannot
# load because Windows lacks the Microsoft Visual C++ Redistributable (declined,
# refused, failed, or not offered in an unattended run). setup.bat tests the
# same number.
VC_RUNTIME_ABSENT_EXIT = 3


@dataclass(frozen=True)
class Question:
    """One question setup asks.

    ``default`` is the answer Enter (console) or an untouched control (window)
    gives: a menu number for a numbered menu, ``y`` or ``n`` for a yes/no
    question, ``""`` for a blank-means-skip text answer. ``choices`` are the
    ``(answer, meaning)`` pairs of a numbered menu. ``variants`` are the kinds of
    setup that ask it: ``console`` (setup.bat, setup.sh) and ``gui``
    (setup-gui.bat or setup-gui.sh plus installer/gui.py)."""
    id: str
    default: str
    choices: tuple = ()
    platforms: tuple = ALL_PLATFORMS
    variants: tuple = (CONSOLE, GUI)


QUESTIONS: tuple = (
    Question("existing-install", "1",
             (("1", "repair"), ("2", "uninstall"), ("3", "cancel"))),
    Question("running-localm", "y"),
    Question("uninstall-data", "n"),
    Question("uninstall-confirm", "n"),
    Question("uninstall-no-python", "n", variants=(CONSOLE,)),
    Question("tooling-store", "1", (("1", "portable"), ("2", "shared"))),
    Question("uv-install", "y"),
    Question("replace-venv", "n"),
    Question("venv-lockers", "y", platforms=("win32",)),
    Question("venv-retry", "y"),
    Question("keep-data", "y"),
    Question("data-offline", "1", (("1", "stop"), ("2", "choose"))),
    Question("data-folder", "1", (("1", "portable"), ("2", "custom"))),
    Question("custom-path-confirm", "y", variants=(CONSOLE,)),
    Question("window-mode", "1", (("1", "browser"), ("2", "app-window"))),
    Question("gpu-use", "y"),
    Question("backend", "1"),
    Question("own-build-dir", ""),
    Question("runtime-failed", "y"),
    Question("shortcut", "1", (("1", "launcher"), ("2", "gui"), ("3", "none")),
             platforms=("win32", "linux")),
    Question("global-command", "n"),
    Question("plugins", ",".join(RECOMMENDED_PLUGINS)),
    Question("plugin-deps", "y"),
    Question("report-problem", "y"),
)

_BY_ID = {q.id: q for q in QUESTIONS}

# The data folder choices every variant shows: setup.bat and setup.sh print
# them, the window's data folder page shows them.
DATA_PORTABLE_TEXT = ("Portable: your models, chats and settings are kept inside the LocaLM folder "
                      "(in home). If you delete the LocaLM folder, they are deleted too.")
DATA_CUSTOM_TEXT = ("Your own folder: your models, chats and settings are kept in a folder you "
                    "choose, for example on a shared models drive. If it is outside the LocaLM "
                    "folder, they stay when you delete the LocaLM folder.")

# The tooling-store and uv-install wording every variant shows: setup.bat and
# setup.sh print it, the window's first page shows it.
TOOLING_STORE_TEXT = ("Keep localm's Python tooling (uv itself, its runtime, and downloads) "
                      "inside this folder?")
TOOLING_PORTABLE_TEXT = ("Portable: the Python tools LocaLM needs are kept inside the LocaLM folder. "
                         "If you delete the LocaLM folder, they are deleted too, and another "
                         "LocaLM folder downloads them again.")
TOOLING_SHARED_TEXT = {
    "win32": ("Shared - reuse/install uv at its normal per-user location (faster; lives in "
              "your user profile; a new install adds it to your user PATH)"),
    "": ("Shared - reuse/install uv at its normal per-user location (faster; lives in "
         "~/.local; a new install adds ~/.local/bin to your shell startup files)"),
}
UV_MISSING_TEXT = "uv (the Python package manager localm builds on) is not installed."
UV_INSTALL_TEXT = "Install it now with Astral's official installer?"


def tooling_shared_text(plat: str | None = None) -> str:
    """The Shared choice of the tooling-store question on *plat* (default: this
    machine): Windows names the user profile and PATH, every other platform
    ~/.local and the shell startup files."""
    plat = sys.platform if plat is None else plat
    return TOOLING_SHARED_TEXT.get(plat, TOOLING_SHARED_TEXT[""])


def question(qid: str) -> Question:
    """The question named *qid*. Raises KeyError for an unknown id."""
    return _BY_ID[qid]


def default_choice(qid: str) -> str:
    """The meaning of *qid*'s default menu answer (``"portable"`` for
    tooling-store). Raises KeyError for an unknown id or a question that is not
    a numbered menu."""
    q = _BY_ID[qid]
    return dict(q.choices)[q.default]


def default_yes(qid: str) -> bool:
    """Whether *qid*'s default answer is yes. Raises KeyError for an unknown id,
    ValueError for a question that is not yes/no."""
    d = _BY_ID[qid].default
    if d not in ("y", "n"):
        raise ValueError(f"{qid} is not a yes/no question")
    return d == "y"


BASE_EXTRAS = "coder,voice,monitor"
DESKTOP_EXTRA = "desktop"


def extras(app_window: bool = False) -> str:
    """The pip extras setup installs into the venv; ``desktop`` only with the app
    window."""
    return BASE_EXTRAS + ("," + DESKTOP_EXTRA if app_window else "")


#: The lock file shipped beside ``pyproject.toml``.
LOCK_NAME = "uv.lock"

#: The uv arguments that install the project from its lock: exact versions,
#: each file checked against the lock's sha256, the lock left unchanged,
#: packages the lock does not name left installed, no user uv config.
SYNC_ARGS = ("sync", "--frozen", "--inexact", "--no-config")


def lock_file(root):
    """The ``uv.lock`` beside the ``pyproject.toml`` at *root*, or None when
    either is missing."""
    from pathlib import Path
    root = Path(root)
    lock = root / LOCK_NAME
    return lock if lock.is_file() and (root / "pyproject.toml").is_file() else None


def sync_args(extras) -> list:
    """:data:`SYNC_ARGS` plus ``--extra <name>`` for each of *extras*."""
    args = list(SYNC_ARGS)
    for e in extras:
        args += ["--extra", str(e)]
    return args


def install_args(extras_csv: str, root=".") -> list | None:
    """The uv arguments (after the program) that install localm and *extras_csv*
    from the ``uv.lock`` in *root*. None when *root* has no ``uv.lock``."""
    if lock_file(root) is None:
        return None
    return sync_args(e.strip() for e in extras_csv.split(",") if e.strip())


def detected_amd_family() -> str:
    """The AMD family of this machine's GPU (a key of
    ``hwdetect.AMD_ROCM_FAMILIES``), or "" when none is recognised. Runs a
    hardware detection on every call: an entry point calls it once and passes
    the result to ``backend_menu`` / ``backend_label``, which never detect."""
    hw = _hw()
    return hw.amd_rocm_family(hw.detect())


def _amd_rocm_label(family: str) -> str:
    """The amd-rocm label for *family*, or naming every family in
    ``hwdetect.AMD_ROCM_FAMILIES`` when *family* is not one of them."""
    return _hw().amd_rocm_label(family)


# Backend menu order, with each label; a dict maps a platform to its own label
# and a function of the AMD family ("" when unknown) computes it.
BACKENDS: tuple[tuple[str, str | dict[str, str] | Callable[[str], str]], ...] = (
    ("vulkan", "any GPU (AMD/NVIDIA/Intel), no vendor toolkit"),
    ("cuda", "NVIDIA, peak performance (fetches the CUDA runtime for you)"),
    ("hip", {"win32": "AMD ROCm/HIP, peak performance (fetches the ROCm libraries for you)",
             "": "AMD ROCm/HIP, peak performance (needs the ROCm runtime)"}),
    ("amd-rocm", _amd_rocm_label),
    ("sycl", {"win32": "Intel GPU (incl. integrated), often faster than Vulkan, self-contained",
              "": "Intel GPU (incl. integrated), often faster than Vulkan "
                  "(needs a system oneAPI install)"}),
    ("metal", "Apple Silicon, native GPU acceleration"),
    ("cpu", "no GPU"),
)
OWN = "own"
OWN_LABEL = "I will build / provide my own (skip the download)"
RECOMMENDED_SUFFIX = "(recommended for your hardware)"
SAME_SUFFIX = "(same as [1])"


def _hw():
    from localm import hwdetect
    return hwdetect


def backend_label(key: str, plat: str | None = None, family: str = "") -> str:
    """The menu label of backend *key* on *plat* (default: this machine);
    *family* is the detected AMD family for the amd-rocm label. Never detects
    hardware. Raises KeyError for an unknown key."""
    if key == OWN:
        return OWN_LABEL
    label = dict(BACKENDS)[key]
    if callable(label):
        return label(family)
    if isinstance(label, dict):
        plat = plat if plat is not None else _hw().platform_key()
        return label.get(plat, label[""])
    return label


def offered_backends(plat: str | None = None, arch: str | None = None) -> list:
    """The BACKENDS keys setup-llama has a prebuilt build of for *plat* and
    *arch* (default: this machine), in menu order."""
    hw = _hw()
    return [k for k, _ in BACKENDS if hw.has_prebuilt(k, plat, arch)]


def backend_menu(recommended: str, plat: str | None = None,
                 arch: str | None = None, family: str = "") -> list:
    """The backend menu as ``(number, key, label)`` rows: 1 is *recommended*,
    then every offered backend in BACKENDS order (the twin of 1 marked), then
    ``own``. Numbers are consecutive strings starting at ``"1"``."""
    rec_label = (backend_label(recommended, plat, family)
                 if recommended in dict(BACKENDS) else recommended)
    rows = [("1", recommended, f"{recommended} - {rec_label}   {RECOMMENDED_SUFFIX}")]
    for key in offered_backends(plat, arch):
        same = f"   {SAME_SUFFIX}" if key == recommended else ""
        rows.append((str(len(rows) + 1), key, f"{key} - {backend_label(key, plat, family)}{same}"))
    rows.append((str(len(rows) + 1), OWN, OWN_LABEL))
    return rows


def backend_hint(plat: str | None = None, arch: str | None = None) -> str:
    """The offered backends joined with ``|`` for a "provision later" hint, or
    ``backend`` when none is offered."""
    return "|".join(offered_backends(plat, arch)) or "backend"


def setup_plugins() -> list:
    """``(name, description)`` for every plugin setup offers: the catalog's
    entries that are offered on this machine and not preinstalled, in catalog
    order."""
    from localm.plugins import catalog
    return [(e.name, e.description) for e in catalog.CATALOG
            if catalog.offered_entry(e) and not e.preinstalled]


# Characters that make a Desktop Entry Exec= argument need double quotes, and the
# ones that must be backslash-escaped inside them (freedesktop Desktop Entry
# Specification, "The Exec key").
_EXEC_RESERVED = frozenset(' \t\n"\'\\><~|&;$*?#()`')
_EXEC_ESCAPED = frozenset('"`$\\')

MENU_ENTRY_NAME = "LocaLM"
MENU_ENTRY_COMMENT = "Local LLM - chat, coder, models, images"
MENU_ENTRY_FILE = "localm.desktop"


def desktop_exec(argv) -> str:
    """The Exec= value that runs *argv*: each argument holding a reserved
    character (a space among them) in double quotes with ``"`` `` ` `` ``$``
    and ``\\`` backslash-escaped, ``%`` doubled, and then every backslash
    doubled for the string-value escape the spec applies first (a newline or
    tab inside an argument is written as ``\\n`` or ``\\t``)."""
    parts = []
    for arg in argv:
        arg = str(arg).replace("%", "%%")
        if not arg or any(c in _EXEC_RESERVED for c in arg):
            arg = '"' + "".join("\\" + c if c in _EXEC_ESCAPED else c for c in arg) + '"'
        parts.append(arg)
    return (" ".join(parts).replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\t", "\\t"))


def desktop_unstring(value: str) -> str:
    """A Desktop Entry string value with its escapes (``\\s``, ``\\n``,
    ``\\t``, ``\\r``, ``\\\\``) undone."""
    out, i = [], 0
    while i < len(value):
        if value[i] == "\\" and i + 1 < len(value):
            out.append({"s": " ", "n": "\n", "t": "\t", "r": "\r",
                        "\\": "\\"}.get(value[i + 1], value[i:i + 2]))
            i += 2
            continue
        out.append(value[i])
        i += 1
    return "".join(out)


def desktop_string(value) -> str:
    """*value* as a Desktop Entry string value (backslash, newline and tab escaped)."""
    return (str(value).replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\t", "\\t"))


def menu_entry_argv(kind: str, root) -> list:
    """The command a menu entry of *kind* starts for the install at *root*:
    ``gui`` runs the branded ``.venv/bin/LocaLM -m localm gui`` when it is
    executable, else ``.venv/bin/localm gui``; ``launcher`` runs
    ``localm-launcher.sh``. ValueError for another kind."""
    root = Path(root)
    if kind == "gui":
        branded = root / ".venv" / "bin" / "LocaLM"
        if os.access(branded, os.X_OK):
            return [branded.as_posix(), "-m", "localm", "gui"]
        return [(root / ".venv" / "bin" / "localm").as_posix(), "gui"]
    if kind == "launcher":
        return [(root / "localm-launcher.sh").as_posix()]
    raise ValueError(f"unknown menu entry kind: {kind!r}")


def menu_entry(kind: str, root) -> str:
    """The text of the Linux application menu entry of *kind* (``launcher`` or
    ``gui``) for the install at *root*, every value escaped per the Desktop
    Entry Specification. The icon is the bundled SVG, else the .ico, else none."""
    root = Path(root)
    exec_line = desktop_exec(menu_entry_argv(kind, root))
    icon = next((p for p in (root / "assets" / "localm.svg", root / "assets" / "localm.ico")
                 if p.is_file()), None)
    lines = ["[Desktop Entry]", "Type=Application", f"Name={MENU_ENTRY_NAME}",
             f"Comment={MENU_ENTRY_COMMENT}", f"Exec={exec_line}",
             f"Path={desktop_string(root.as_posix())}"]
    if icon is not None:
        lines.append(f"Icon={desktop_string(icon.as_posix())}")
    lines += ["Terminal=false", "Categories=Utility;Development;Science;"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else ""
    if cmd == "backend-menu" and len(args) == 2:
        for row in backend_menu(args[1], family=detected_amd_family()):
            print("\t".join(row))
        return 0
    if cmd == "backend-hint" and len(args) == 1:
        print(backend_hint())
        return 0
    if cmd == "extras" and len(args) in (1, 2):
        if len(args) == 2 and args[1] != "app-window":
            print(f"unknown option: {args[1]}", file=sys.stderr)
            return 2
        print(extras(len(args) == 2))
        return 0
    if cmd == "install-args" and len(args) == 2:
        argv = install_args(args[1])
        if argv is None:
            print("uv.lock was not found in this folder.", file=sys.stderr)
            return 1
        print(" ".join(argv))
        return 0
    if cmd == "plugins" and len(args) == 1:
        print(" ".join(n for n, _ in setup_plugins()))
        return 0
    if cmd == "plugin-defaults" and len(args) == 1:
        print(",".join(RECOMMENDED_PLUGINS))
        return 0
    if cmd == "menu-entry" and len(args) == 3 and args[1] in ("launcher", "gui"):
        sys.stdout.write(menu_entry(args[1], args[2]))
        return 0
    print("usage: python -m localm.setup_spec backend-menu <recommended> | "
          "backend-hint | extras [app-window] | install-args <extras> | plugins | plugin-defaults | "
          "menu-entry launcher|gui <install folder>",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
