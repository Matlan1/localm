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

    python -m localm.setup_spec backend-menu [cpu] --keys <file>
        prints the list of llama.cpp builds for this machine as setup shows it and
        writes "<number> <backend>" per entry to <file>, followed by --keep-choice
        where ``setup-llama`` is to get that option; with ``cpu`` the processor build
        comes first, as the user's choice. The backend is ``own`` for a build the user
        will name and ``own-build`` for one that is installed and stays
    python -m localm.setup_spec backend-hint
        the offered backends as "a|b|c", or "backend" when there are none
    python -m localm.setup_spec app-window-note
        why the app window cannot be installed on this computer, as one sentence;
        nothing when it can or when the install has one
    python -m localm.setup_spec extras [app-window]
        the pip extras to install, comma-separated; without the one of the app window
        where that cannot be installed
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
import platform
import re
import sys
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
    Question("step-retry", "y"),
    Question("step-retry-unsure", "n"),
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

# The portable data folder choice: setup.bat and setup.sh print it, the
# window's data folder page shows it.
DATA_PORTABLE_TEXT = ("Portable: your models, chats and settings are kept inside the LocaLM folder "
                      "(in home). If you delete the LocaLM folder, they are deleted too.")

# The tooling-store and uv-install wording every variant shows: setup.bat and
# setup.sh print it, the window's first page shows it.
TOOLING_STORE_TEXT = ("Keep localm's Python tooling (uv itself, its runtime, and downloads) "
                      "inside this folder?")
TOOLING_PORTABLE_TEXT = "Portable - everything in this folder (self-contained; re-downloads per clone)"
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


#: The lock file shipped beside ``pyproject.toml``.
LOCK_NAME = "uv.lock"


def _window_glibc(root, machine: str) -> int:
    """The minor version of the oldest glibc 2 the lock in *root* has a file of each Linux
    app window package (``pyqt6*``) for on *machine*; 0 when it names none."""
    lock = lock_file(root)
    if lock is None:
        return 0
    needs = 0
    for package in lock.read_text(encoding="utf-8").split("[[package]]"):
        if not re.search(r'^name = "pyqt6[a-z0-9-]*"', package, re.M):
            continue
        minors = [int(m) for m in re.findall(rf"manylinux_2_(\d+)_{re.escape(machine)}\b", package)]
        needs = max(needs, min(minors, default=0))
    return needs


def app_window_refusal(root=".", plat: str | None = None, machine: str | None = None,
                       libc: tuple | None = None) -> str:
    """Why the app window cannot be installed on this computer, as one sentence, "" when it
    can or when the glibc version is not known: on Linux its packages in the ``uv.lock`` of
    *root* need a certain glibc."""
    if (sys.platform if plat is None else plat) != "linux":
        return ""
    name, version = platform.libc_ver() if libc is None else libc
    found = re.match(r"2\.(\d+)", version) if name == "glibc" else None
    needs = _window_glibc(root, platform.machine() if machine is None else machine)
    if found is None or int(found[1]) >= needs:
        return ""
    return (f"The app window needs glibc 2.{needs} or newer and this system has {version}. "
            "LocaLM opens in your browser.")


def app_window_note(root=".") -> str:
    """What setup says in place of its question about the app window:
    :func:`app_window_refusal`, or "" when the install in *root* has a window already."""
    if any(Path(root).glob(".venv/lib/python3*/site-packages/webview")):
        return ""
    return app_window_refusal(root)


def extras(app_window: bool = False, root=".") -> str:
    """The pip extras setup installs into the venv; ``desktop`` only with the app
    window, and only where that can be installed (:func:`app_window_refusal`)."""
    return BASE_EXTRAS + ("," + DESKTOP_EXTRA if app_window and not app_window_refusal(root) else "")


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


OWN = "own"
OWN_LABEL = "I will build or provide my own (skip the download)"
#: The entry that keeps a build of the user's own that is installed.
OWN_INSTALLED = "own-build"
OWN_INSTALLED_LABEL = "your own build; it stays as it is, nothing is downloaded"
#: The marks behind an entry, in the order they are written.
CHOSEN, INSTALLED, RECOMMENDED = "my earlier choice", "installed", "recommended"

CARD_LINE = "My graphics card: {card}"
CARDS_LINE = "My graphics cards: {card}"
RUNS_HEADING = "Runs on this PC:"
OTHER_HEADING = "For other hardware:"
UNREAD_LINE = "LocaLM could not read your graphics card. Pick the build that fits it:"

#: The sentence of each reason of ``runtime_choice.judge_builds``. ``{card}`` is the
#: card's short name, ``{first}`` the recommended entry, ``{needs}`` the version it takes.
REASONS = {
    "amd-build": "the build for your {card}, everything included",
    "amd-no-build": "has no build for your {card}",
    "needs-amd-rx6000": "needs an AMD card, RX 6000 or newer",
    "for-amd-rx6000": "for AMD cards, RX 6000 or newer",
    "amd-if-rx6000": "runs if your card is an RX 6000 or newer",
    "amd-if-rx5000": "runs if your card is an RX 5000 or newer",
    "hip-downloads": "AMD's ROCm for your {card}; setup downloads the libraries it needs",
    "hip-installed-rocm": "runs on your {card} with the ROCm on this PC",
    "hip-beside-amd-rocm": "for AMD cards without an amd-rocm build, such as RX 5000; "
                           "also runs on yours",
    "hip-needs-rocm": "runs on your {card} once AMD's ROCm 7 or newer is installed",
    "hip-no-support": "does not support your {card}",
    "needs-amd": "needs an AMD card",
    "for-amd": "for AMD cards",
    "nvidia-build": "for NVIDIA cards, everything included",
    "nvidia-arm": "needs a Blackwell card or newer on this ARM PC",
    "nvidia-no-code": "does not support your {card}",
    "nvidia-driver": "runs on your {card} with a newer NVIDIA driver, one for CUDA {needs} or newer",
    "nvidia-old-linux": "needs a newer Linux, with glibc {needs} or newer",
    "nvidia-nouveau": "needs NVIDIA's own driver instead of nouveau",
    "needs-nvidia": "needs an NVIDIA card",
    "for-nvidia": "for NVIDIA cards",
    "intel-build": "for Intel graphics, everything included",
    "intel-older-installed": "the build you have now; officially for Intel graphics from the "
                             "11th generation on",
    "intel-needs-oneapi": "for Intel graphics once Intel's oneAPI is installed",
    "intel-older": "made for Intel graphics from the 11th generation on",
    "needs-intel": "needs Intel graphics",
    "for-intel": "for Intel graphics",
    "driver-only": "runs on your {card} with just its normal driver",
    "driver-only-linux": "runs on your {card} with its normal driver and Vulkan installed",
    "driver-only-beside": "also runs on your {card}, with just its normal driver; "
                          "try it if {first} has problems",
    "driver-only-beside-linux": "also runs on your {card}, with its normal driver and Vulkan "
                                "installed; try it if {first} has problems",
    "any-card": "uses your graphics card if its driver supports Vulkan, otherwise the processor",
    "needs-card": "needs a graphics card",
    "needs-driver": "needs a graphics card with a working driver",
    "apple": "for Apple Silicon",
    "processor": "runs on the processor only",
    "no-card": "no graphics card found; runs on the processor",
}
FOUND_SUFFIX = "; found: {found}"
CPU_CHOSEN = "my choice: runs on the processor only"
NO_CARD_NAME = "graphics card"
UNNAMED_CARD = "{maker} graphics chip"


def reason_text(build, first: str = "", installed: bool = False) -> str:
    """The sentence of one ``runtime_choice.Build``; *first* names the recommended
    entry ("[1]" or "amd-rocm"), *installed* says that it is the installed build."""
    maker = build.params.get("maker")
    card = build.card or (UNNAMED_CARD.format(maker=maker) if maker else NO_CARD_NAME)
    reason = build.reason
    if installed and f"{reason}-installed" in REASONS:
        reason += "-installed"
    text = REASONS[reason].format(card=card, first=first, needs=build.params.get("needs", ""))
    return text + FOUND_SUFFIX.format(**build.params) if build.params.get("found") else text


def build_text(key: str, det) -> tuple:
    """``(verdict, sentence)`` of the build *key* on the machine *det*, or
    ``("", "")`` when this system has no such build."""
    from localm import runtime_choice
    builds = runtime_choice.judge_builds(det)
    best = next((b.key for b in builds if b.verdict == runtime_choice.BEST), "")
    row = next((b for b in builds if b.key == key), None)
    return (row.verdict, reason_text(row, best)) if row else ("", "")


def what_keeps_cuda_off() -> str:
    """Why the NVIDIA card of this PC cannot use CUDA ("cuda: does not support your
    GT 730"), "" when it can or there is none. Detects the hardware."""
    det = _hw().detect()
    return f"cuda: {build_text('cuda', det)[1]}" if _hw().cuda_obstacle(det) else ""


def card_names(det) -> list:
    """The graphics cards of *det* (an ``hwdetect.Detection``) by name, a maker whose
    card has none as "AMD graphics chip"."""
    hw = _hw()
    named = {hw.label_vendor(n) for n in det.gpu_labels}
    return [*det.gpu_labels, *(UNNAMED_CARD.format(maker=hw.vendor_label(v))
                               for v in det.vendors if v not in named), *det.other_gpus]


@dataclass(frozen=True)
class MenuRow:
    """One line of the list of builds: an entry (``number``, ``key``, ``text`` and
    ``mark``) or, with an empty ``key``, a heading. ``keep_choice``: taking this entry
    leaves the recorded choice of another backend as it is (``setup-llama
    --keep-choice``), one that is not for other hardware than this machine's."""
    text: str
    number: str = ""
    key: str = ""
    mark: str = ""
    keep_choice: bool = False


def _uses_a_card(build, family: str, det) -> bool:
    """Whether *build* can come first as the installed or chosen one: not when it is
    the processor build, cannot use a card of this machine (``runtime_choice.CANNOT_RUN``), nor when it was made for
    another AMD family (*family*, from the marker) than the chip read now."""
    from localm import runtime_choice
    if build.key == "cpu" or build.reason in runtime_choice.CANNOT_RUN:
        return False
    if build.key in ("amd-rocm", "hip") and family and det.gpu_archs:
        return any(_hw().family_of_arch(a) == family for a in det.gpu_archs)
    return True


def _lead(builds: list, det, cpu_only: bool, installed):
    """The build of *builds* that comes first: cpu when *cpu_only*; the backend the user
    chose while a different one is installed, when it runs here as it is; without such a
    choice the installed one, when it can use a card of this machine. None for the
    recommended one."""
    from localm import runtime_choice as rc
    by_key = {b.key: b for b in builds}
    if cpu_only:
        return by_key.get("cpu")
    if installed.choice:
        chosen = by_key.get(installed.choice)
        runs = chosen is not None and chosen.verdict not in (rc.OTHER, rc.NEEDS)
        return chosen if runs and _uses_a_card(chosen, "", det) else None
    have = by_key.get(installed.backend)
    return have if have is not None and _uses_a_card(have, installed.family, det) else None


def backend_rows(det, cpu_only: bool = False, installed: tuple = (),
                 numbered: bool = True) -> list:
    """The list of llama.cpp builds for the machine *det* (an ``hwdetect.Detection``)
    as :class:`MenuRow` lines: the card, the builds that run here, the ones for other
    hardware, then ``own``.

    The first entry is what Enter takes. *installed* (``runtime_location.Installed``)
    decides it: a build of the user's own stays; a recorded choice that is not in use
    is offered again when it runs here; without a recorded choice the installed build
    stays when it can use a card of this machine; otherwise it is the recommended one. With *cpu_only* (the user wants no
    graphics card) it is cpu. An entry is marked as earlier choice, installed and
    recommended. A sentence names the recommended entry by its number, or by its
    backend without *numbered*. Never detects hardware."""
    from localm import runtime_choice as rc
    from localm import runtime_location
    installed = runtime_location.Installed(*installed)
    builds = rc.judge_builds(det)
    unread = det.gpu_state == "unknown"
    own = installed.backend == "custom"
    chosen = next((b for b in builds if b.key == installed.choice), None)
    lead = _lead(builds, det, cpu_only, installed)
    if lead is not None:
        builds = [lead] + [b for b in builds if b is not lead]
    runs = [b for b in builds if b is lead or b.verdict != rc.OTHER]
    other = [b for b in builds if b not in runs]
    keys = [b.key for b in runs + other]
    if own:
        keys.insert(1 if cpu_only else 0, OWN_INSTALLED)
    number = {key: str(n) for n, key in enumerate([*keys, OWN], 1)}
    first = next((f"[{number[b.key]}]" if numbered else b.key for b in builds
                  if b.verdict == rc.BEST), "")

    def entry(b) -> MenuRow:
        for_cpu = cpu_only and b is lead
        have = b.key == installed.backend
        marks = [m for m, on in ((CHOSEN, b.key == installed.choice), (INSTALLED, have),
                                 (RECOMMENDED, b.verdict == rc.BEST and not unread and not for_cpu))
                 if on]
        keeps = (b.key == keys[0] and not cpu_only and installed.choice != b.key
                 and chosen is not None and chosen.verdict != rc.OTHER)
        return MenuRow(CPU_CHOSEN if for_cpu else reason_text(b, first, have), number[b.key],
                       b.key, f"({', '.join(marks)})" if marks else "", keeps)

    entries = [entry(b) for b in runs]
    if own:
        entries.insert(1 if cpu_only else 0, MenuRow(
            OWN_INSTALLED_LABEL, number[OWN_INSTALLED], OWN_INSTALLED, f"({INSTALLED})"))
    rows = []
    if unread:
        rows.append(MenuRow(UNREAD_LINE))
    else:
        cards = card_names(det)
        if _hw().waits_for_driver(det):
            rows.append(MenuRow(_hw().driver_missing(det)))
        if cards:
            line = CARDS_LINE if len(cards) > 1 else CARD_LINE
            rows.append(MenuRow(line.format(card=", ".join(cards))))
        if entries:
            rows.append(MenuRow(RUNS_HEADING))
    rows += entries
    if other:
        rows.append(MenuRow(OTHER_HEADING))
        rows += [entry(b) for b in other]
    return rows + [MenuRow(OWN_LABEL, number[OWN], OWN)]


def menu_text(rows: list) -> str:
    """*rows* of :func:`backend_rows` as setup prints them on the console."""
    width = max((len(r.key) for r in rows if r.key != OWN), default=0)
    out = []
    for r in rows:
        if not r.key:
            out += ["", f"  {r.text}"]
        elif r.key == OWN:
            out += ["", f"    [{r.number}] {r.text}"]
        else:
            mark = f"   {r.mark}" if r.mark else ""
            out.append(f"    [{r.number}] {r.key:<{width}} - {r.text}{mark}")
    return "\n".join(out) + "\n"


def _hw():
    from localm import hwdetect
    return hwdetect


def offered_backends(plat: str | None = None, arch: str | None = None) -> list:
    """The backends setup-llama has a prebuilt build of for *plat* and *arch*
    (default: this machine), vulkan first."""
    hw = _hw()
    return [k for k in ("vulkan", "cuda", "hip", "amd-rocm", "sycl", "metal", "cpu")
            if hw.has_prebuilt(k, plat, arch)]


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
    ``gui`` runs the branded ``.venv/bin/LocaLM -P -m localm gui`` when it is
    executable, else ``.venv/bin/localm gui``; ``launcher`` runs
    ``localm-launcher.sh``. ValueError for another kind."""
    root = Path(root)
    if kind == "gui":
        branded = root / ".venv" / "bin" / "LocaLM"
        if os.access(branded, os.X_OK):
            from localm import selfcmd
            return selfcmd.argv("gui", python=branded.as_posix())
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
    if cmd == "backend-menu" and args[-2:-1] == ["--keys"] and args[1:-2] in ([], ["cpu"]):
        from localm import runtime_location
        rows = backend_rows(_hw().detect(), cpu_only=args[1] == "cpu",
                            installed=runtime_location.installed_record())
        Path(args[-1]).write_text("".join(
            f"{r.number} {r.key}{' --keep-choice' if r.keep_choice else ''}\n" for r in rows if r.key),
                                  encoding="ascii")
        sys.stdout.write(menu_text(rows))
        return 0
    if cmd == "backend-hint" and len(args) == 1:
        print(backend_hint())
        return 0
    if cmd == "app-window-note" and len(args) == 1:
        if note := app_window_note():
            print(note)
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
    print("usage: python -m localm.setup_spec backend-menu [cpu] --keys <file> | "
          "backend-hint | app-window-note | extras [app-window] | install-args <extras> | plugins | plugin-defaults | "
          "menu-entry launcher|gui <install folder>",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
