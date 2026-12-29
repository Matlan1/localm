"""
localm launcher - double-click to configure and start localm.

Pick a mode (Web GUI, terminal chat, API server, coder agent), a model,
and options like debug logging or the context window, then Launch. Each
mode opens in its own console window; the launcher remembers your choices
in launcher.json in the data folder.

Pure tkinter - no extra dependencies, works offline.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import shlex
import shutil
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
except ImportError:
    sys.exit("The LocaLM launcher needs Tk, which this Python does not have. Install "
             "it (Debian/Ubuntu: sudo apt install python3-tk; Fedora: sudo dnf install "
             "python3-tkinter; macOS: brew install python-tk), or start LocaLM with "
             "'localm gui'.")

REPO_DIR = Path(__file__).resolve().parent


def _update_gate() -> None:
    """Wait for an unfinished update of this install or undo it, before anything of localm
    is imported, then start this file anew, which may have been replaced."""
    if ("LOCALM_GATE" in os.environ
            or not os.path.lexists(REPO_DIR / ".localm-update" / "job.json")):
        os.environ.pop("LOCALM_GATE", None)
        return
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    code = subprocess.call([sys.executable, "-I", "-S",
                            str(REPO_DIR / "scripts" / "update_gate.pyw")], creationflags=hidden)
    if code == 0:
        code = subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                               env={**os.environ, "LOCALM_GATE": "1"}, creationflags=hidden)
    sys.exit(code)


if __name__ == "__main__":
    _update_gate()


def _settings_file() -> Path | None:
    """The launcher's settings file in the localm data dir (``localm info`` shows it).
    None when localm cannot be imported (no data dir is known, so nothing is saved)."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import HOME_DIR
        return HOME_DIR / "launcher.json"
    except Exception:
        return None


SETTINGS_FILE = _settings_file()

# ----- palette (matches the web GUI's dark theme) -----
BG = "#0f1115"
BG_RAISED = "#161a21"
BG_INPUT = "#1c212b"
BORDER = "#262c38"
TEXT = "#d7dde7"
TEXT_DIM = "#8b94a5"
ACCENT = "#4f9cf9"
GREEN = "#3fb68b"
YELLOW = "#d9a741"

MODES = [
    ("gui", "Web GUI", "Chat, coder agent, models, and images in your browser"),
    ("chat", "Chat (terminal)", "Interactive chat in a console window"),
    ("serve", "API server", "OpenAI-compatible server only, no UI"),
    ("coder", "Coder agent", "AI coding agent in a project folder"),
]

# What is kept (privacy modes) - see localm/audit.py
PRIVACY_MODES = ["privacy", "log", "full"]
USE_GLOBAL = "(use global)"

# Dropdown sentinel: start the Web GUI or the API server with nothing loaded.
# Chat and coder modes need a real model.
NO_MODEL_LABEL = "(no model - choose later)"

#: Milliseconds between checks for a background task's result.
_POLL_MS = 100

# Wordmark treatments, shared with the web GUI through the logo_style config key
# (see localm/config.py). The blue half is the accent colour; the rest is normal
# text. Mirrors LOGO_STYLES in localm/plugins/gui/static/app.js. The console
# command, app icon, and desktop shortcut are fixed regardless of this.
LOGO_STYLES = {
    "local-m": ("LocaL", "M"),    # default: single blue M, matches the icon
    "loca-lm": ("Loca", "LM"),
    "localm": ("local", "m"),
}
LOGO_DEFAULT = "local-m"


# The launcher window must keep a FIXED width: neither a long status message
# nor a long model name in the dropdown may grow it. Status text is ellipsized
# to this many characters; the window width is also hard-pinned after build.
_STATUS_MAX_CHARS = 46


def _ellipsize(text: str, limit: int = _STATUS_MAX_CHARS) -> str:
    """Clip *text* to *limit* characters with a trailing ellipsis, so a long
    status line cannot widen the launcher window."""
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: max(1, limit - 1)].rstrip() + "…"


def _log_launcher_error(text: str) -> None:
    """Append *text* with a timestamp to ``logs/launcher.log`` in the data
    folder. Best-effort: a failed write is ignored, the status line already
    shows the message."""
    try:
        logs = SETTINGS_FILE.parent / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / "launcher.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    except OSError:
        pass


def logo_parts() -> tuple:
    """(white_part, blue_part) of the wordmark for the configured logo style."""
    style = LOGO_DEFAULT
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import load_config
        style = load_config().get("logo_style", LOGO_DEFAULT)
    except Exception:
        pass
    return LOGO_STYLES.get(style, LOGO_STYLES[LOGO_DEFAULT])


def _always_held(cmd: list, env: dict | None) -> bool:
    """Whether the window of *cmd* stays open however it ends: in debug mode, and
    for the problem reporter, whose last line says where the report is."""
    source = env if env is not None else os.environ
    return ("--debug" in cmd or str(source.get("LOCALM_DEBUG", "")) == "1"
            or os.path.basename(str(cmd[-1])) == "report_issue.py")


def _console_hold(cmd: list, env: dict | None) -> str:
    """The cmd.exe tail that decides whether the child's console window stays
    open after the child exits.

    :func:`_always_held` holds it whatever happened. Otherwise it is held for any
    non-zero exit, testing both signs: "errorlevel 1" alone is a >= test on a
    signed value and misses a native fault's negative code.

    Debug is read from BOTH signals the launcher uses - the --debug flag, and
    LOCALM_DEBUG for the coder mode, which has no such flag.
    See tests/test_launcher_console_hold.py."""
    if _always_held(cmd, env):
        return " & pause"
    return " || pause"


def _quote_arg_for_cmd(arg: str) -> str:
    """One argument, always wrapped in double quotes, with any trailing
    backslashes doubled per the MS C runtime rule so they cannot escape the
    closing quote. Every cmd.exe metacharacter in the argument
    (``& | < > ^ ( )``) ends up inside that quoted region, never
    caret-escaped. See test_cmd_line_survives_a_space_and_an_ampersand.

    Raises ValueError if *arg* contains a literal double quote: cmd.exe
    toggles its own quoting state on every quote character regardless of any
    backslash escaping applied for the child process's argv parser, so an
    embedded quote cannot be represented safely through both parsers at
    once. See test_an_embedded_quote_is_refused_not_corrupted. A legitimate
    Windows path can never contain one, since it is a reserved character."""
    if '"' in arg:
        raise ValueError(
            "cannot safely quote an argument containing a literal quote "
            f"character for cmd.exe: {arg!r}")
    trailing_backslashes = len(arg) - len(arg.rstrip("\\"))
    return '"' + arg + ("\\" * trailing_backslashes) + '"'


def _windows_command_line(cmd: list, env: dict | None) -> str:
    """The full ``cmd.exe /c`` command line for *cmd*: every argument quoted
    with ``_quote_arg_for_cmd``, joined with a single space and wrapped in one
    outer double-quote pair for cmd.exe's own ``/c`` unquoting, with the
    console hold from ``_console_hold`` appended after that pair closes. See
    test_cmd_line_survives_a_space_and_an_ampersand and
    test_the_hold_is_not_escaped."""
    inner = " ".join(_quote_arg_for_cmd(a) for a in cmd)
    # The hold is appended after the outer quote, unescaped. See test_the_hold_is_not_escaped.
    return f'cmd.exe /c "{inner}"{_console_hold(cmd, env)}'


def _spawn_detached(cmd: list, *, cwd: str, env: dict | None = None,
                    terminal: bool = False):
    """Start a child mode process detached from the launcher, cross-platform.

    On Windows we open the child in its own console window via
    ``creationflags=CREATE_NEW_CONSOLE`` so the user sees its output. That flag
    (and the ``CREATE_NEW_CONSOLE`` attribute itself) is Windows-only:
    referencing it on Linux/macOS raises ``AttributeError``, which the callers'
    bare ``except`` would swallow into a silent "Launch failed" - making the
    setup.sh ``.desktop`` entry a dead button (BUG-15). On POSIX we instead use
    ``start_new_session=True`` so the child survives the launcher closing,
    without touching the Windows-only flag.

    On Windows the child runs through ``cmd.exe /c`` with a trailing hold
    rather than directly: a console window closes the instant its owning
    process exits, so a crash closed the window before its last lines -
    including the error itself - could be read.

    The hold is ``|| pause``, which runs on any non-zero exit whatever its
    sign. ``if errorlevel 1`` is a >= test against a signed value and never
    matched a native fault's negative exit code (an access violation exits
    -1073741819), and chaining a second ``if`` after ``&`` does not help: cmd
    folds it into the first one's branch, so neither test runs.

    In debug mode the window is held unconditionally: the log is the reason
    the console is open, and a clean exit would otherwise take it away.
    Outside debug mode a clean exit still closes normally.

    With *terminal* on POSIX, *cmd* is started inside a terminal window
    (:func:`terminal_command`, the same hold rule); RuntimeError when no
    terminal program is found.

    The command line comes from ``_windows_command_line``, a raw string that
    ``Popen`` passes straight to ``CreateProcess`` without reprocessing it
    through ``list2cmdline`` a second time.
    """
    kwargs: dict = {"cwd": cwd}
    if env is not None:
        kwargs["env"] = env
    if sys.platform == "win32":
        cmd = _windows_command_line(cmd, env)
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
    elif terminal:
        return _open_terminal(cmd, **kwargs)
    else:
        kwargs["start_new_session"] = True
    try:
        from localm import procs
    except ImportError:
        return subprocess.Popen(cmd, **kwargs)
    return procs.start(cmd, purpose="launcher window", **kwargs)


def _open_terminal(cmd: list, *, env: dict | None = None, **kwargs):
    """Start *cmd* in a terminal window. The terminal program is the user's and may hold
    other windows, so it is not recorded; the localm in it records itself."""
    wrapped = terminal_command(cmd, env)
    if wrapped is None:
        raise RuntimeError(
            "no terminal program was found to open it in; run "
            f"{shlex.join(cmd)} in a terminal, or set TERMINAL")
    return subprocess.Popen(wrapped, env=env, start_new_session=True, **kwargs)


def _invalid_numeric_fields(port: str, ctx: str, gpu: str):
    """Return a human-readable message if any numeric launcher field is invalid,
    else None. A stray letter or an out-of-range port used to crash the spawned
    server in pick_port ("connect_ex: port must be 0-65535") before the bug
    reporter could catch it - validate here and refuse with a clear message."""
    if port:
        try:
            p = int(port)
        except ValueError:
            return f"Port must be a whole number (got '{port}')."
        if not (1 <= p <= 65535):
            return f"Port must be between 1 and 65535 (got {p})."
    if ctx:
        try:
            if int(ctx) <= 0:
                return f"Context must be a positive whole number (got {ctx})."
        except ValueError:
            return f"Context must be a whole number (got '{ctx}')."
    if gpu:
        try:
            int(gpu)
        except ValueError:
            return f"GPU layers must be a whole number (got '{gpu}')."
    return None


def python_exe() -> str:
    """Prefer the repo venv's interpreter; fall back to the one running us.
    Handles both the Windows (Scripts/) and POSIX (bin/) venv layouts."""
    if sys.platform == "win32":
        candidates = (REPO_DIR / ".venv" / "Scripts" / "python.exe",)
    else:
        candidates = (REPO_DIR / ".venv" / "bin" / "python3",
                      REPO_DIR / ".venv" / "bin" / "python")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable.replace("pythonw.exe", "python.exe")


def launch_exe() -> str:
    """The interpreter to SPAWN modes with. Prefer the branded LocaLM launcher
    (built by ``localm make-launcher`` into the venv) so the running mode shows as
    LocaLM in Task Manager / a process monitor, not python. Falls back to the plain
    venv interpreter when the launcher was not built."""
    if sys.platform == "win32":
        cand = REPO_DIR / ".venv" / "localm-app" / "LocaLM.exe"
    else:
        cand = REPO_DIR / ".venv" / "bin" / "LocaLM"
    try:
        if cand.is_file():
            return str(cand)
    except OSError:
        pass
    return python_exe()


def _auth():
    """The localm.auth module (file-backed API key), or None if unavailable."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm import auth
        return auth
    except Exception:
        return None


def _repo_on_path() -> None:
    """Put the repo folder on ``sys.path`` once."""
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))


def load_model_scan() -> dict:
    """``{registered name: (scan state word, warning)}`` for each registered
    model whose integrity scan state is a problem (``model_scan.problem_state``):
    ``unsafe file``, ``check file``, ``scan incomplete``, ``scan record
    unreadable``, ``kept as is`` or ``scan not finished``. The warning is the
    text to show before loading it (``model_scan.pick_warning``), "" when there
    is none. The state word is "" when the scan-mark settings keep it off the list
    (``model_scan.list_mark_shown``). A model that was checked clean, was not scanned or was partly
    checked has no entry. Reads the registry and stats each model's files, so
    call it off the UI thread. Never raises."""
    try:
        _repo_on_path()
        from localm.config import load_config, load_registry
        from localm.model_manager import _entry_path
        from localm.model_manager.model_scan import (integrity_summary, list_mark_shown, pick_warning,
                                                     problem_state)
        config = load_config()
        out = {}
        for name, entry in load_registry().items():
            ep = _entry_path(entry)
            if ep is None:
                continue
            try:
                problem = problem_state(integrity_summary(entry, Path(ep)))
                warning = pick_warning(entry, Path(ep), name) if problem is not None else ""
            except Exception:  # noqa: BLE001 - a record that cannot be read lists as unreadable.
                problem = ("unreadable", "scan record unreadable")
                warning = f"{name}: scan record unreadable; details: localm scan {name}"
            if problem is not None:
                label = problem[1] if list_mark_shown(problem[0], config) else ""
                out[name] = (label, warning or "")
        return out
    except Exception:
        return {}


def start_model_setting() -> str:
    """The model "Model at start" of Settings stands for (start_model.chosen), or ":none",
    also when the settings cannot be read."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import load_config
        from localm.model_manager.start_model import chosen
        return chosen(load_config()) or ":none"
    except Exception:
        return ":none"


def start_model_problem(name: str) -> tuple:
    """``(usable, note)`` for *name*, the start_model_setting(): whether it names a model that
    can load at the start, and the sentence saying why it cannot, "" when it can or when
    the model list cannot be read. ``(False, "")`` for none and for a start without a
    model. Reads the file system."""
    if not name or name.startswith(":"):
        return False, ""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import load_registry
        from localm.model_manager.start_model import set_at_start, start_problem
        problem = start_problem(name, load_registry())
        return not problem, set_at_start(name, problem) if problem else ""
    except Exception:
        return False, ""


def model_display_name(name: str, label: str | None) -> str:
    """The dropdown entry of model *name*: the scan state word *label* in
    brackets before the name, or the bare name when *label* is empty."""
    return f"[{label}] {name}" if label else name


def load_models() -> list:
    """The launcher's chat-model dropdown entries: registered LLM names, deduped
    and sorted. A plain registry read - call sync_models_dir_safe() first to
    pick up files added to (or gone missing from) the models folder."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import load_registry
        reg = load_registry()
        # Only LLM (chat) models belong in the launcher's selector: this dropdown
        # launches a chat model, so an embedding / LoRA / VAE / diffusion component
        # or an unclassified 'unknown' entry must not appear here. Mirror the GUI's
        # own isLlm rule (model_type 'llm', or a legacy entry with no model_type).
        try:
            from localm.model_manager import is_llm
            names = [n for n, e in reg.items() if is_llm(e)]
        except Exception:
            # Older localm without is_llm (e.g. a mixed tree mid self-update): inline
            # the same rule so the selector still filters, not shows everything.
            names = [n for n, e in reg.items()
                     if isinstance(e, dict) and e.get("model_type", "llm") == "llm"]
        return sorted(set(names))
    except Exception:
        return []


def sync_models_dir_safe():
    """Reconcile the models folder with the registry - the same local, no-network
    scan `localm gui`/`serve` runs at startup.

    Returns ``(result, error)``: the sync_models_dir() result (a
    ModelSyncResult) and None, or None and a one-line description of why the
    scan could not run."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.model_manager import sync_models_dir
        return sync_models_dir(backfill_mmproj=False), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def is_models_root(path: str) -> bool:
    """True when *path* is the data directory or its models folder, not a
    specific model to import."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.config import HOME_DIR, MODELS_DIR
        p = Path(path).resolve()
        return p in {HOME_DIR.resolve(), MODELS_DIR.resolve()}
    except Exception:
        return False


def _anchor_home(p: str) -> str:
    """Store a path home-anchored ('~/...') so launcher.json does not persist the
    absolute machine layout / OS username into a file that could be shared
    (REC-CODER-CWD-LEAK). A path outside home keeps its form (no username in it)."""
    if not p:
        return p
    try:
        rel = Path(p).resolve().relative_to(Path.home().resolve())
        return "~/" + rel.as_posix()
    except Exception:
        return p


def _expand_home(p: str) -> str:
    """Inverse of _anchor_home: expand a stored '~/...' back to an absolute path."""
    if not p:
        return p
    try:
        return str(Path(p).expanduser())
    except Exception:
        return p


def load_settings() -> dict:
    """The saved launcher choices, or {} when there are none or the file cannot
    be read."""
    if SETTINGS_FILE is None:
        return {}
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


ENV_KEY_TEXT = ("This key comes from the environment variable LOCALM_API_KEY, which counts "
                "before the stored one. Change it there.")
KEY_DEMANDED_TEXT = ("The key was not removed: the environment variable LOCALM_REQUIRE_AUTH "
                     "demands one, so without it nobody could use this LocaLM any more.")
#: (title, text) of the questions asked before every key is removed.
REMOVE_KEYS_QUESTION = (
    "Remove the API key?",
    "The key field is empty. The owner key and all device keys, for example your "
    "phone's, will be deleted, and every browser is signed out. After that LocaLM needs "
    "no key on this computer. Remove them and launch?")
REQUIRE_OFF_QUESTION = (
    "Switch off \"Require a key\" as well?",
    "\"Require a key\" is on. Without a key, nobody could use this LocaLM any more, not "
    "even you. Switch it off as well?")


def save_settings(data: dict) -> str | None:
    """Save the launcher choices. Returns None on success, else why they were
    not saved."""
    if SETTINGS_FILE is None:
        return "localm could not be imported, so no data folder is known"
    try:
        SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        return str(e) or type(e).__name__
    return None


def read_privacy_config() -> tuple | None:
    """``(global, chat, coder, global_chosen, coder_is_default)`` from localm's
    config.json, or None when it cannot be read. *chat* and *coder* are
    USE_GLOBAL for a surface with no mode of its own, except that *coder* is the
    coder's own default mode (``localm.audit.default_mode``) while no global mode
    is stored either; *coder_is_default* says so. *global_chosen* says whether
    config.json stores a global mode."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from localm.audit import default_mode
        from localm.config import config_keys_stored_checked, load_config_checked
        cfg, read_ok = load_config_checked()
        stored, keys_ok = config_keys_stored_checked()
        coder_default = default_mode("coder").value
    except Exception:
        return None
    if not (read_ok and keys_ok):
        return None
    global_chosen = "mode" in stored
    glob = cfg.get("mode") if cfg.get("mode") in PRIVACY_MODES else "privacy"

    def _surface(key):
        value = cfg.get(key)
        return value if value in PRIVACY_MODES else USE_GLOBAL
    coder = _surface("coder_mode")
    coder_is_default = coder == USE_GLOBAL and not global_chosen
    if coder_is_default:
        coder = coder_default
    return glob, _surface("chat_mode"), coder, global_chosen, coder_is_default


def config_privacy_modes() -> tuple | None:
    """``(global, chat, coder)`` as :func:`read_privacy_config` gives them, or
    None when the config cannot be read."""
    read = read_privacy_config()
    return None if read is None else read[:3]


# Terminal programs tried on Linux for the terminal modes, with the argument
# that starts a command in them.
_LINUX_TERMINALS = (
    ("x-terminal-emulator", ["-e"]),
    ("gnome-terminal", ["--"]),
    ("konsole", ["-e"]),
    ("xfce4-terminal", ["-x"]),
    ("mate-terminal", ["-x"]),
    ("lxterminal", ["-e"]),
    ("kitty", []),
    ("alacritty", ["-e"]),
    ("xterm", ["-e"]),
)


def _posix_hold_script(cmd: list, env: dict | None) -> str:
    """The sh line that runs *cmd* in a terminal and keeps the terminal open
    when the child fails, or always (:func:`_always_held`), like the Windows hold."""
    line = shlex.join(cmd)
    wait = "printf '\\nPress Enter to close this window. '; read _"
    if _always_held(cmd, env):
        return f"{line}; {wait}"
    return f"{line} || {{ {wait}; }}"


def terminal_command(cmd: list, env: dict | None = None,
                     platform: str | None = None, which=shutil.which) -> list | None:
    """The argv that opens a terminal window running *cmd* on POSIX, or None
    when no terminal program is found. macOS uses Terminal.app; Linux uses
    $TERMINAL when set, else the first program of _LINUX_TERMINALS on PATH."""
    platform = platform or sys.platform
    script = _posix_hold_script(cmd, env)
    if platform == "darwin":
        osa = which("osascript")
        if not osa:
            return None
        quoted = script.replace("\\", "\\\\").replace('"', '\\"')
        return [osa, "-e", f'tell application "Terminal" to do script "{quoted}"',
                "-e", 'tell application "Terminal" to activate']
    source = env if env is not None else os.environ
    chosen = []
    own = (source.get("TERMINAL") or "").strip()
    if own:
        chosen.append((own, ["-e"]))
    chosen.extend(_LINUX_TERMINALS)
    for name, start in chosen:
        exe = which(name)
        if exe:
            return [exe, *start, "sh", "-c", script]
    return None


class Launcher(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("LocaLM launcher")
        try:
            _ico = REPO_DIR / "assets" / "localm.ico"
            if _ico.is_file():
                self.iconbitmap(str(_ico))
        except Exception:
            pass  # cosmetic; a missing/blocked icon must not stop the launcher
        self.configure(bg=BG)
        self.resizable(False, False)
        self._style()

        saved = load_settings()
        read = read_privacy_config()
        if read is None:
            modes = (saved.get("privacy_global", "privacy"),
                     saved.get("privacy_chat", USE_GLOBAL),
                     saved.get("privacy_coder", USE_GLOBAL))
            self._global_chosen, self._coder_is_default = True, False
        else:
            modes = read[:3]
            self._global_chosen, self._coder_is_default = read[3], read[4]
        # The config keys of the privacy boxes the user picked in this window.
        self._privacy_picked: set = set()
        self.mode = tk.StringVar(value=saved.get("mode", "gui"))
        # The model set in Settings comes before the one remembered here, until the user
        # picks another.
        self._start_model = start_model_setting()
        self._remembered_model = saved.get("model", "")
        self._start_note = ""   # says that the model set in Settings is gone
        self._display_to_name: dict = {}
        self.model = tk.StringVar(value=self._model_to_show())
        # The dropdown shows model_display_name() entries; self.model always
        # holds the registered name.
        self.model_display = tk.StringVar(value=self.model.get())
        self._model_scan: dict = {}
        self.debug = tk.BooleanVar(value=saved.get("debug", False))
        self.keep_diagnostics = tk.BooleanVar(
            value=saved.get("keep_diagnostics", False))
        self.port = tk.StringVar(value=saved.get("port", ""))
        self.ctx = tk.StringVar(value=saved.get("ctx", ""))
        self.gpu_layers = tk.StringVar(value=saved.get("gpu_layers", ""))
        self.host_lan = tk.BooleanVar(value=False)   # deliberately not persisted
        self.no_browser = tk.BooleanVar(value=saved.get("no_browser", False))
        self.coder_dir = tk.StringVar(value=_expand_home(saved.get("coder_dir", "")))
        self.coder_yes = tk.BooleanVar(value=saved.get("coder_yes", False))
        self.keep_open = tk.BooleanVar(value=saved.get("keep_open", False))
        self.privacy_global = tk.StringVar(value=modes[0])
        self.privacy_chat = tk.StringVar(value=modes[1])
        self.privacy_coder = tk.StringVar(value=modes[2])

        # The stored key and "Require a key" as last read; a field that differs
        # from them was changed in this window.
        self._key_seen, self._require_seen = self._read_access()
        self._removal_open = False   # keys or sign-ins survived a removal
        self.api_key = tk.StringVar(value=self._key_seen)
        self.show_key = tk.BooleanVar(value=False)
        self.require_auth = tk.BooleanVar(value=self._require_seen)
        # Set by the person's own environment variables, which count before the
        # stored values: shown, not editable.
        self._env_key = bool(os.environ.get("LOCALM_API_KEY", "").strip())
        _a = _auth()
        self._env_demands = _a is not None and _a.require_auth_source() == "environment"

        self._ticker_active = False

        self._build()
        self.bind("<FocusIn>", self._on_focus)
        self._on_mode_change()
        self._pin_width()
        self._center()

    def _pin_width(self) -> None:
        """Lock the window to its built width so nothing can widen it later.

        tkinter auto-fits a non-resizable window to its content, so a long model
        name in the dropdown or a long status line would otherwise stretch it.
        We compute the natural width once (after the layout settles) and clamp
        min == max width; height stays free so mode-switch rows can show/hide.
        The model combobox is a fixed character width and the status label is
        ellipsized, so the content never needs more than this width anyway."""
        try:
            self.update_idletasks()
            w = self.winfo_reqwidth()
            self.minsize(w, self.winfo_reqheight())
            self.maxsize(w, self.winfo_screenheight())
        except Exception:
            pass

    def _center(self) -> None:
        """Open centered on the screen (upper third) so the launcher does not land
        in a random corner. Best-effort; never blocks startup."""
        try:
            self.update_idletasks()
            w, h = self.winfo_reqwidth(), self.winfo_reqheight()
            sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
            x, y = max(0, (sw - w) // 2), max(0, (sh - h) // 3)
            self.geometry(f"+{x}+{y}")
        except Exception:
            pass

    # ------------------------------------------------------------- #

    def _style(self) -> None:
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        s.configure("Card.TFrame", background=BG_RAISED)
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=TEXT)
        s.configure("Card.TLabel", background=BG_RAISED, foreground=TEXT)
        s.configure("Dim.TLabel", background=BG_RAISED, foreground=TEXT_DIM,
                    font=("Segoe UI", 9))
        s.configure("Warn.TLabel", background=BG_RAISED, foreground=YELLOW,
                    font=("Segoe UI", 9))
        s.configure("Title.TLabel", background=BG, foreground=TEXT,
                    font=("Segoe UI", 16, "bold"))
        s.configure("TCheckbutton", background=BG_RAISED, foreground=TEXT,
                    focuscolor=BG_RAISED)
        s.map("TCheckbutton",
              background=[("active", BG_RAISED)],
              foreground=[("active", TEXT)])
        s.configure("TRadiobutton", background=BG_RAISED, foreground=TEXT,
                    focuscolor=BG_RAISED, font=("Segoe UI", 10, "bold"))
        s.map("TRadiobutton",
              background=[("active", BG_RAISED)],
              foreground=[("selected", ACCENT), ("active", TEXT)])
        s.configure("TEntry", fieldbackground=BG_INPUT, foreground=TEXT,
                    insertcolor=TEXT, bordercolor=BORDER)
        s.configure("TCombobox", fieldbackground=BG_INPUT, foreground=TEXT,
                    background=BG_INPUT, arrowcolor=TEXT_DIM,
                    bordercolor=BORDER)
        s.map("TCombobox",
              fieldbackground=[("readonly", BG_INPUT)],
              foreground=[("readonly", TEXT)])
        s.configure("Launch.TButton", background=ACCENT, foreground="#ffffff",
                    font=("Segoe UI", 11, "bold"), padding=(24, 8),
                    borderwidth=0)
        s.map("Launch.TButton", background=[("active", "#3d86e0")])
        s.configure("Quiet.TButton", background=BG_INPUT, foreground=TEXT_DIM,
                    borderwidth=0, padding=(10, 4))
        s.map("Quiet.TButton", background=[("active", BORDER)],
              foreground=[("active", TEXT)])
        self.option_add("*TCombobox*Listbox.background", BG_INPUT)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    def _card(self, parent) -> ttk.Frame:
        outer = tk.Frame(parent, bg=BORDER, padx=1, pady=1)
        inner = ttk.Frame(outer, style="Card.TFrame", padding=14)
        inner.pack(fill="both", expand=True)
        outer.pack(fill="x", pady=(0, 12))
        return inner

    def _build(self) -> None:
        root = ttk.Frame(self, padding=20)
        root.pack(fill="both", expand=True)

        header = ttk.Frame(root)
        header.pack(fill="x", pady=(0, 14))
        # Two labels (white + accent half) with the wordmark drawn as one word:
        # zero each label's internal padx/border so the halves butt together with
        # no gap (a tk.Label defaults to padx=1 + a 1px border, which otherwise
        # shows as a space between, e.g., "LocaL" and "M").
        white, blue = logo_parts()
        tk.Label(header, text=white, bg=BG, fg=TEXT, padx=0, bd=0,
                 highlightthickness=0, font=("Segoe UI", 18, "bold")).pack(side="left")
        tk.Label(header, text=blue, bg=BG, fg=ACCENT, padx=0, bd=0,
                 highlightthickness=0, font=("Segoe UI", 18, "bold")).pack(side="left")
        tk.Label(header, text="  launcher", bg=BG, fg=TEXT_DIM, padx=0, bd=0,
                 highlightthickness=0, font=("Segoe UI", 12)).pack(side="left", pady=(5, 0))

        # ----- mode -----
        mode_card = self._card(root)
        for value, label, hint in MODES:
            row = ttk.Frame(mode_card, style="Card.TFrame")
            row.pack(fill="x", pady=2)
            ttk.Radiobutton(row, text=label, value=value, variable=self.mode,
                            command=self._on_mode_change).pack(side="left")
            ttk.Label(row, text="  " + hint, style="Dim.TLabel").pack(side="left")

        # ----- model -----
        model_card = self._card(root)
        ttk.Label(model_card, text="Model", style="Card.TLabel").grid(
            row=0, column=0, sticky="w")
        self.model_box = ttk.Combobox(model_card, textvariable=self.model_display,
                                      state="readonly", width=46)
        self.model_box.grid(row=1, column=0, sticky="we", pady=(4, 0))
        self.model_box.bind("<<ComboboxSelected>>", self._model_picked)
        self.model.trace_add("write", lambda *_a: self._model_changed())
        self.model_warn = ttk.Label(model_card, text="", style="Warn.TLabel",
                                    wraplength=440, justify="left")
        self.model_warn.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.model_warn.grid_remove()
        self.refresh_btn = ttk.Button(model_card, text="rescan",
                                      style="Quiet.TButton",
                                      command=self._refresh_models)
        self.refresh_btn.grid(row=1, column=1, padx=(8, 0), pady=(4, 0))
        model_card.columnconfigure(0, weight=1)

        # ----- import a model (for empty registries / new models) -----
        imp = ttk.Frame(model_card, style="Card.TFrame")
        imp.grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))
        ttk.Label(imp, text="Import:", style="Dim.TLabel").pack(side="left")
        self.import_btns = []
        for text, cmd in (("from file…", self._import_from_file),
                          ("from folder…", self._import_from_folder),
                          ("from URL…", self._import_from_url)):
            b = ttk.Button(imp, text=text, style="Quiet.TButton", command=cmd)
            b.pack(side="left", padx=(8, 0))
            self.import_btns.append(b)
        # NOTE: the initial _refresh_models() runs at the END of _build -
        # its "no models" message needs the footer status label to exist.

        # ----- options -----
        opt_card = self._card(root)
        self.opt_card = opt_card
        ttk.Checkbutton(opt_card, text="Debug mode  (log file, native stderr "
                        "capture, raw model output)",
                        variable=self.debug).grid(
            row=0, column=0, columnspan=4, sticky="w")

        ttk.Label(opt_card, text="Port", style="Card.TLabel").grid(
            row=1, column=0, sticky="w", pady=(10, 0))
        self.port_entry = ttk.Entry(opt_card, textvariable=self.port, width=8)
        self.port_entry.grid(row=2, column=0, sticky="w")
        ttk.Label(opt_card, text="Context", style="Card.TLabel").grid(
            row=1, column=1, sticky="w", pady=(10, 0), padx=(14, 0))
        ttk.Entry(opt_card, textvariable=self.ctx, width=8).grid(
            row=2, column=1, sticky="w", padx=(14, 0))
        ttk.Label(opt_card, text="GPU layers", style="Card.TLabel").grid(
            row=1, column=2, sticky="w", pady=(10, 0), padx=(14, 0))
        ttk.Entry(opt_card, textvariable=self.gpu_layers, width=8).grid(
            row=2, column=2, sticky="w", padx=(14, 0))
        ttk.Label(opt_card, text="(blank = automatic / config default)",
                  style="Dim.TLabel").grid(
            row=2, column=3, sticky="w", padx=(14, 0))

        self.gui_opts = ttk.Frame(opt_card, style="Card.TFrame")
        ttk.Checkbutton(self.gui_opts, text="Don't open the browser",
                        variable=self.no_browser).pack(side="left")
        # The Web GUI is the phone/LAN surface, so it gets the same expose toggle
        # as the API server. A network bind serves HTTPS automatically (built-in
        # local-CA TLS), so no extra option is needed for encryption.
        ttk.Checkbutton(self.gui_opts,
                        text="Expose on the network (0.0.0.0, HTTPS)",
                        variable=self.host_lan).pack(side="left", padx=(16, 0))
        self.gui_opts.grid(row=3, column=0, columnspan=4, sticky="w", pady=(10, 0))

        self.serve_opts = ttk.Frame(opt_card, style="Card.TFrame")
        ttk.Checkbutton(self.serve_opts,
                        text="Expose on the network (0.0.0.0, HTTPS)",
                        variable=self.host_lan).pack(side="left")
        self.serve_opts.grid(row=4, column=0, columnspan=4, sticky="w", pady=(10, 0))

        self.coder_opts = ttk.Frame(opt_card, style="Card.TFrame")
        ttk.Label(self.coder_opts, text="Project folder",
                  style="Card.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Entry(self.coder_opts, textvariable=self.coder_dir,
                  width=42).grid(row=1, column=0, sticky="we")
        ttk.Button(self.coder_opts, text="browse…", style="Quiet.TButton",
                   command=self._pick_dir).grid(row=1, column=1, padx=(8, 0))
        ttk.Checkbutton(self.coder_opts,
                        text="Auto-approve destructive tools (--yes)",
                        variable=self.coder_yes).grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        self.coder_opts.columnconfigure(0, weight=1)
        self.coder_opts.grid(row=5, column=0, columnspan=4, sticky="we", pady=(10, 0))

        # ----- privacy / what is kept -----
        priv_card = self._card(root)
        ttk.Label(priv_card, text="Privacy (what is kept)",
                  style="Card.TLabel").grid(row=0, column=0, columnspan=3,
                                            sticky="w")
        ttk.Label(priv_card,
                  text="privacy = no traces saved  ·  log = JSONL audit trail "
                       "(sessions in the data folder)  ·  full = log + transcript",
                  style="Dim.TLabel").grid(row=1, column=0, columnspan=3,
                                           sticky="w", pady=(0, 6))

        ttk.Label(priv_card, text="Global", style="Card.TLabel").grid(
            row=2, column=0, sticky="w")
        global_box = ttk.Combobox(priv_card, textvariable=self.privacy_global,
                                  values=PRIVACY_MODES, state="readonly", width=12)
        global_box.grid(row=3, column=0, sticky="w")
        global_box.bind("<<ComboboxSelected>>", lambda _e: self._pick_privacy("mode"))
        ttk.Label(priv_card, text="Chat", style="Card.TLabel").grid(
            row=2, column=1, sticky="w", padx=(14, 0))
        chat_box = ttk.Combobox(priv_card, textvariable=self.privacy_chat,
                                values=[USE_GLOBAL] + PRIVACY_MODES, state="readonly",
                                width=12)
        chat_box.grid(row=3, column=1, sticky="w", padx=(14, 0))
        chat_box.bind("<<ComboboxSelected>>", lambda _e: self._pick_privacy("chat_mode"))
        ttk.Label(priv_card, text="Coder", style="Card.TLabel").grid(
            row=2, column=2, sticky="w", padx=(14, 0))
        coder_box = ttk.Combobox(priv_card, textvariable=self.privacy_coder,
                                 values=[USE_GLOBAL] + PRIVACY_MODES, state="readonly",
                                 width=12)
        coder_box.grid(row=3, column=2, sticky="w", padx=(14, 0))
        coder_box.bind("<<ComboboxSelected>>",
                       lambda _e: self._pick_privacy("coder_mode"))
        # Privacy mode saves nothing - including the diagnostics a bug report
        # needs. This keeps hang/crash diagnostics + a debug log even in privacy
        # mode (never chat content). Passed as --keep-diagnostics at launch.
        ttk.Checkbutton(priv_card, text="Keep diagnostics for bug reports "
                        "(no chat content)",
                        variable=self.keep_diagnostics).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(6, 0))

        # ----- authentication -----
        auth_card = self._card(root)
        ttk.Label(auth_card, text="Authentication", style="Card.TLabel").grid(
            row=0, column=0, columnspan=4, sticky="w")
        self.key_text = ttk.Label(
            auth_card, style="Dim.TLabel", text=ENV_KEY_TEXT if self._env_key else
            "API key clients must send (Bearer token). Blank = open (local only); "
            "a key is required to expose on the network.")
        self.key_text.grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
        self.key_entry = ttk.Entry(auth_card, textvariable=self.api_key,
                                   width=40, show="•")
        self.key_entry.grid(row=2, column=0, sticky="we", pady=(2, 0))
        self.gen_btn = ttk.Button(auth_card, text="Generate", style="Quiet.TButton",
                                  command=self._gen_key)
        self.gen_btn.grid(row=2, column=1, padx=(8, 0), pady=(2, 0))
        self.clear_btn = ttk.Button(auth_card, text="Clear", style="Quiet.TButton",
                                    command=lambda: self.api_key.set(""))
        self.clear_btn.grid(row=2, column=2, padx=(8, 0), pady=(2, 0))
        if self._env_key:
            for widget in (self.key_entry, self.gen_btn, self.clear_btn):
                widget.configure(state="disabled")
        ttk.Checkbutton(auth_card, text="Show", variable=self.show_key,
                        command=self._toggle_key).grid(
            row=2, column=3, padx=(8, 0), pady=(2, 0))
        self.require_box = ttk.Checkbutton(
            auth_card, variable=self.require_auth,
            text="Require a key (LOCALM_REQUIRE_AUTH demands it)"
            if self._env_demands else "Require a key (server refuses to run without one)",
            state="disabled" if self._env_demands else "normal")
        self.require_box.grid(row=3, column=0, columnspan=4, sticky="w", pady=(8, 0))
        auth_card.columnconfigure(0, weight=1)

        # ----- footer -----
        footer = ttk.Frame(root)
        footer.pack(fill="x", pady=(4, 0))
        ttk.Checkbutton(footer, text="Keep launcher open",
                        variable=self.keep_open,
                        style="TCheckbutton").pack(side="left")
        # Fixed-character-width + left anchor so the status label keeps a stable
        # footprint: short messages do not stretch it and long ones are clipped
        # (status_msg ellipsizes), never widening the window.
        self.status = tk.Label(footer, text="", bg=BG, fg=GREEN,
                               font=("Segoe UI", 9), width=_STATUS_MAX_CHARS,
                               anchor="w")
        self.status.pack(side="left", padx=12)
        self.status.bind("<Button-1>", lambda _e: self._show_full_status())
        self.launch_btn = ttk.Button(footer, text="Launch", style="Launch.TButton",
                                     command=self._launch)
        self.launch_btn.pack(side="right")
        # Always-available escape hatch: file a bug report even when a mode fails to
        # launch (or localm will not start at all). Opens the standalone reporter,
        # which needs no running server.
        ttk.Button(footer, text="Report a problem", style="Quiet.TButton",
                   command=self._report_problem).pack(side="right", padx=(0, 8))

        # Populate the model list last - on a fresh install with an empty
        # registry this shows a hint in the status label built just above.
        self._refresh_models()

    # ------------------------------------------------------------- #

    def _refresh_models(self, sync: bool = True) -> None:
        """Update the model dropdown. *sync* (the default - startup and the
        rescan button) reconciles the models folder first, off the UI thread,
        so a large registry never freezes the window; pass sync=False for a
        plain reload of what's already registered (e.g. right after an import
        that just wrote the registry itself - no folder scan needed to see it)."""
        if not sync:
            self._run_in_background(
                lambda: (load_models(), load_model_scan(), start_model_problem(self._start_model)),
                lambda out: self._apply_models(*out))
            return
        self._set_busy(True)
        self._start_ticker("Checking models folder")

        def work():
            result, error = sync_models_dir_safe()
            return (result, error, load_models(), load_model_scan(),
                    start_model_problem(self._start_model))

        self._run_in_background(work, lambda out: self._refresh_done(*out))

    def _run_in_background(self, work, done) -> None:
        """Run *work* on a worker thread and call *done* with its return value
        on the Tk thread.

        The worker never touches Tk. The Tk thread polls for the result with
        after(), so the result arrives whether the worker finishes before or
        after mainloop() starts, and a window closed mid-run stops polling. If
        *work* raises, the busy state is cleared and the error is shown in the
        status line instead of calling *done*.
        See test_a_scan_that_finishes_before_the_main_loop_still_completes."""
        box: queue.Queue = queue.Queue(maxsize=1)

        def runner():
            try:
                box.put((True, work()))
            except BaseException as e:               # noqa: BLE001
                box.put((False, e))

        threading.Thread(target=runner, daemon=True).start()
        self._poll_background(box, done)

    def _poll_background(self, box: queue.Queue, done) -> None:
        try:
            ok, value = box.get_nowait()
        except queue.Empty:
            self.after(_POLL_MS, self._poll_background, box, done)
            return
        if not ok:
            self._stop_ticker()
            self._set_busy(False)
            self.status_msg(f"Failed: {type(value).__name__}: {value}", error=True)
            return
        done(value)

    def _apply_models(self, models: list, scan: dict, start: tuple) -> None:
        # The "no model" sentinel always leads the list so the Web GUI can be
        # launched with nothing loaded even when usable models are registered.
        # Deduplicates [NO_MODEL_LABEL] + models before it reaches the widget.
        # *scan* is load_model_scan(): name -> (scan state word, warning).
        # *start* is start_model_problem() of the model set in Settings, which counts
        # until the user picks another: shown when it can load, else no model.
        usable, note = start if self._start_model else (False, "")
        seen = set()
        names = []
        for v in [NO_MODEL_LABEL] + models + ([self._start_model] if usable else []):
            if v not in seen:
                seen.add(v)
                names.append(v)
        self._model_scan = scan
        self._display_to_name = {}
        values = []
        for n in names:
            shown = model_display_name(n, self._model_scan.get(n, ("", ""))[0])
            self._display_to_name[shown] = n
            values.append(shown)
        self.model_box["values"] = values
        self._start_note = f"{note} You can choose another one here or in Settings." if note else ""
        if usable or note:
            self.model.set(self._start_model if usable else NO_MODEL_LABEL)
        elif self.model.get() not in names:
            self.model.set(NO_MODEL_LABEL)
        self._model_changed()

    def _model_to_show(self) -> str:
        """The model the window shows until the user picks one: the one set in Settings, or
        none. Chat and the coder need a model and show the remembered one when none is set
        and it is still in the list."""
        if not self._start_model.startswith(":"):
            return self._start_model
        kept = self._remembered_model
        gone = self._display_to_name and kept not in self._display_to_name.values()
        if not kept or gone or self.mode.get() in ("gui", "serve"):
            return NO_MODEL_LABEL
        return kept

    def _model_picked(self, _event=None) -> None:
        """The user chose a dropdown entry: store the registered name. Any but the model
        set in Settings ends following that setting."""
        shown = self.model_display.get()
        name = self._display_to_name.get(shown, shown)
        self._start_note = ""
        if name != self._start_model:
            self._start_model = ""
        self.model.set(name)

    def _model_changed(self) -> None:
        """Show the selected model's dropdown entry and its scan warning."""
        name = self.model.get()
        label, text = self._model_scan.get(name, ("", ""))
        text = "\n".join(t for t in (self._start_note, text) if t)
        self.model_display.set(model_display_name(name, label))
        if text:
            self.model_warn.configure(text=text)
            self.model_warn.grid()
        else:
            self.model_warn.grid_remove()

    def _refresh_done(self, result, error: str | None, models: list, scan: dict,
                      start: tuple) -> None:
        self._stop_ticker()
        self._set_busy(False)
        self._apply_models(models, scan, start)
        if error:
            self.status_msg(f"Could not check the models folder: {error}",
                            error=True)
            return
        if result is not None and result.changed:
            bits = []
            if result.added:
                bits.append(f"{result.added} new")
            if result.flagged:
                bits.append(f"{result.flagged} missing")
            if result.restored:
                bits.append(f"{result.restored} restored")
            if result.pruned:
                bits.append(f"{result.pruned} pruned")
            if bits:
                self.status_msg(f"Models folder synced: {', '.join(bits)}.")
                return
        if not models:
            self.status_msg("No models yet - Import one, or just launch the Web "
                            "GUI and add one on the Models page", error=False)
        else:
            plural = "" if len(models) == 1 else "s"
            self.status_msg(f"Up to date ({len(models)} model{plural}).")

    # ------------------------- progress ticker ---------------------- #

    def _start_ticker(self, label: str) -> None:
        """Begin a live, changing status line ('label... (Ns)') that keeps
        updating until _stop_ticker() - so a background scan or import never
        leaves the window showing a static, unchanging message."""
        self._ticker_label = label
        self._ticker_start = time.monotonic()
        self._ticker_frame = 0
        self._ticker_active = True
        self._tick()

    def _tick(self) -> None:
        if not self._ticker_active:
            return
        elapsed = int(time.monotonic() - self._ticker_start)
        # Dot count keys off the frame counter, not the whole elapsed second.
        dots = "." * ((self._ticker_frame % 3) + 1)
        self._ticker_frame += 1
        self.status_msg(f"{self._ticker_label}{dots} ({elapsed}s)")
        self.after(400, self._tick)

    def _stop_ticker(self) -> None:
        self._ticker_active = False

    # ------------------------- model import ----------------------- #

    def _set_busy(self, busy: bool) -> None:
        """Disable the controls that must not run mid-import or mid-scan: a
        multi-GB hash or a folder sync can take a while, and Launching (R48),
        generating a key (R49), or starting a second scan/import during it
        would race the registry write or stomp the live status line.
        Re-enabled when the work finishes."""
        state = "disabled" if busy else "normal"
        for b in (*self.import_btns, self.launch_btn, self.gen_btn, self.refresh_btn):
            if b is self.gen_btn and self._env_key:
                continue
            try:
                b.configure(state=state)
            except tk.TclError:
                # The only realistic failure is configuring a widget that is being
                # destroyed during teardown (e.g. the window closed mid-import) -
                # harmless. We deliberately do NOT swallow other exceptions.
                pass

    def _import_from_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a GGUF model file",
            filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")])
        if path:
            self._register_path(path)

    def _import_from_folder(self) -> None:
        path = filedialog.askdirectory(
            title="Select a HuggingFace model directory")
        if not path:
            return
        if is_models_root(path):
            # The data dir / models folder is not a model - sync it instead
            # of calling `localm add`, which only ever refuses this path.
            self._refresh_models(sync=True)
            return
        self._register_path(path)

    def _register_path(self, path: str) -> None:
        """Register a local file/dir via `localm add` off the UI thread.
        SHA256 hashing of a multi-GB file can take a few seconds."""
        before = set(load_models())
        self._set_busy(True)
        self._start_ticker("Importing")

        def work():
            ok, msg = False, ""
            try:
                from localm import selfcmd
                proc = subprocess.run(
                    selfcmd.argv("add", path, "--on-duplicate", "alias", "--fast",
                                 python=python_exe()),
                    cwd=str(REPO_DIR), capture_output=True, text=True,
                    timeout=900,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                ok = proc.returncode == 0
                out = (proc.stdout + proc.stderr).strip().splitlines()
                msg = out[-1] if out else ""
            except Exception as e:
                msg = str(e)
            return (ok, msg, load_models(), load_model_scan(),
                    start_model_problem(self._start_model))

        self._run_in_background(
            work, lambda out: self._register_done(out[0], out[1], before, *out[2:]))

    def _register_done(self, ok: bool, msg: str, before: set, current: list, scan: dict,
                       start: tuple) -> None:
        self._stop_ticker()
        self._set_busy(False)
        self._apply_models(current, scan, start)
        new = sorted(set(current) - before)
        if ok and new:
            self._start_model = self._start_note = ""
            self.model.set(new[0])
            self.status_msg(f"Imported {new[0]} ✓")
        elif ok:
            self.status_msg("Imported ✓ (already registered)")
        else:
            self.status_msg(f"Import failed: {msg[:70]}", error=True)

    def _import_from_url(self) -> None:
        """Download from a URL/HuggingFace spec inside the Web GUI, where the
        Models page shows a live progress bar. Opens a model-less GUI that
        starts the pull immediately."""
        spec = simpledialog.askstring(
            "Import from URL",
            "HuggingFace repo, repo:file.gguf, or https URL:",
            parent=self)
        if not spec or not spec.strip():
            return
        spec = spec.strip()
        from localm import selfcmd
        cmd = selfcmd.argv("gui", "--pull", spec, python=launch_exe())
        port = self.port.get().strip()
        if port:
            cmd += ["-p", port]
        problem = self._save_privacy_config()
        cmd, note = self._mode_fallback(cmd, problem)
        if note:
            self.status_msg(f"Downloading, but {note}.", error=True)
        try:
            _spawn_detached(cmd, cwd=str(REPO_DIR))
        except Exception as e:
            self.status_msg(f"Launch failed: {e}", error=True)
            return
        if not note:
            self.status_msg("Downloading in the Web GUI - watch the Models page ✓")
        if not self.keep_open.get():
            self.after(900, self.destroy)

    def _pick_dir(self) -> None:
        chosen = filedialog.askdirectory(initialdir=self.coder_dir.get() or str(Path.home()))
        if chosen:
            self.coder_dir.set(chosen)

    def _on_mode_change(self) -> None:
        mode = self.mode.get()
        if self._start_model.startswith(":"):
            self.model.set(self._model_to_show())
        self.gui_opts.grid_remove()
        self.serve_opts.grid_remove()
        self.coder_opts.grid_remove()
        if mode == "gui":
            self.gui_opts.grid()
        elif mode == "serve":
            self.serve_opts.grid()
        elif mode == "coder":
            self.coder_opts.grid()
        self.port_entry.configure(
            state="normal" if mode in ("gui", "serve") else "disabled")

    _status_full = ""

    def _diagnostics_allowed(self) -> bool:
        """Whether the launcher may write an automatic log line: the global
        privacy mode is not "privacy", or "Keep diagnostics" is ticked. False
        when either setting cannot be read."""
        try:
            mode = self.privacy_global.get() or "privacy"
            return mode != "privacy" or bool(self.keep_diagnostics.get())
        except (AttributeError, tk.TclError):
            return False

    def status_msg(self, text: str, error: bool = False) -> None:
        """Show *text* on the status line, ellipsized so a long line cannot
        widen the window. A clipped line is clickable and shows the full text;
        an error is also appended to logs/launcher.log when
        ``_diagnostics_allowed()``."""
        self._status_full = text
        shown = _ellipsize(text)
        self.status.configure(text=shown, fg="#e25d5d" if error else GREEN,
                              cursor="hand2" if shown != text else "")
        if error and self._diagnostics_allowed():
            _log_launcher_error(text)

    def _show_full_status(self) -> None:
        """Click on a clipped status line: show its full text and put it on the
        clipboard."""
        full = self._status_full
        if not full or _ellipsize(full) == full:
            return
        try:
            self.clipboard_clear()
            self.clipboard_append(full)
        except tk.TclError:
            pass
        messagebox.showinfo("LocaLM", "\n\n".join((full, "(Copied to the clipboard.)")),
                            parent=self)

    def _gen_key(self) -> None:
        a = _auth()
        if not a:
            self.status_msg("auth module unavailable", error=True)
            return
        self.api_key.set(a.generate_key())
        self.show_key.set(True)
        self._toggle_key()
        self.status_msg("New key generated - click Launch to save & apply it")

    def _toggle_key(self) -> None:
        self.key_entry.configure(show="" if self.show_key.get() else "•")

    def _report_problem(self) -> None:
        """Open the standalone bug reporter in its own console. Works even when a
        mode just failed to launch or localm will not start - it needs no running
        server (it files an account-less GitHub issue via the localm proxy after
        showing you what will be sent)."""
        script = REPO_DIR / "scripts" / "report_issue.py"
        if not script.is_file():
            self.status_msg("Reporter not found (scripts/report_issue.py)", error=True)
            return
        try:
            _spawn_detached([python_exe(), str(script)], cwd=str(REPO_DIR), terminal=True)
            self.status_msg("Opened the problem reporter in a new window")
        except Exception as e:
            self.status_msg(f"Could not open the reporter: {e}", error=True)

    # ------------------------------------------------------------- #

    def _build_command(self) -> list | None:
        mode = self.mode.get()
        model = self.model.get().strip()
        # The Web GUI and the API server can start with no model; chat and
        # coder need a real model to run.
        no_model = (not model) or (model == NO_MODEL_LABEL)
        if no_model and mode not in ("gui", "serve"):
            self.status_msg("Pick or import a model first", error=True)
            return None

        from localm import selfcmd
        cmd = selfcmd.argv(python=launch_exe())
        ctx = self.ctx.get().strip()
        gpu = self.gpu_layers.get().strip()
        port = self.port.get().strip()

        # Validate the numeric fields before spawning - a letter or an
        # out-of-range port used to crash the child in pick_port (socket
        # connect_ex: "port must be 0-65535") before the bug reporter could
        # catch it. Fail here with a clear message instead.
        bad = _invalid_numeric_fields(port, ctx, gpu)
        if bad:
            self.status_msg(bad, error=True)
            return None

        # While the window shows what the setting says, and that is still the same, the server
        # is told nothing: it reads the setting itself, at every restart too, and says on its
        # page what is wrong with a set model.
        silent = start_model_setting() == self._start_model
        named = [] if silent else ["--no-model"] if no_model else [model]
        if mode == "gui":
            cmd += ["gui", *named]
            # Expose the GUI on the LAN (phone access). A network bind turns on
            # built-in HTTPS automatically in the CLI - no TLS flag needed here.
            if self.host_lan.get():
                cmd += ["-H", "0.0.0.0"]
            if port:
                cmd += ["-p", port]
            if ctx:
                cmd += ["-c", ctx]
            if gpu:
                cmd += ["-g", gpu]
            if self.no_browser.get():
                cmd += ["--no-browser"]
            if self.debug.get():
                cmd += ["--debug"]
            if self.keep_diagnostics.get():
                cmd += ["--keep-diagnostics"]
        elif mode == "chat":
            cmd += ["run", model]
            if ctx:
                cmd += ["-c", ctx]
            if gpu:
                cmd += ["-g", gpu]
            if self.debug.get():
                cmd += ["--debug"]
        elif mode == "serve":
            cmd += ["gui", "--api-mode", "--no-browser", *named]
            if self.host_lan.get():
                cmd += ["-H", "0.0.0.0"]
            if port:
                cmd += ["-p", port]
            if ctx:
                cmd += ["-c", ctx]
            if gpu:
                cmd += ["-g", gpu]
            if self.debug.get():
                cmd += ["--debug"]
            if self.keep_diagnostics.get():
                cmd += ["--keep-diagnostics"]
        elif mode == "coder":
            cmd += ["coder", "--model", model]
            folder = self.coder_dir.get().strip()
            if folder:
                cmd += ["--cwd", folder]
            if self.coder_yes.get():
                cmd += ["--yes"]
            # coder has no --debug flag; the env var below covers it
        return cmd

    def _pick_privacy(self, key: str) -> None:
        """Record that the user picked the privacy box of config key *key*. A
        global pick moves a Coder box that still shows the coder's own default,
        untouched, to USE_GLOBAL; a USE_GLOBAL pick in the Coder box while no
        global mode is stored counts as picking the global mode shown."""
        self._privacy_picked.add(key)
        if key == "coder_mode":
            self._coder_is_default = False
            if self.privacy_coder.get() == USE_GLOBAL and not self._global_chosen:
                self._privacy_picked.add("mode")
        elif key == "mode" and self._coder_is_default:
            self._coder_is_default = False
            self.privacy_coder.set(USE_GLOBAL)

    def _picked_privacy(self, surface: str) -> bool:
        """True when a box the user picked in this window makes a surface that
        launch mode *surface* (gui, serve, chat or coder) starts private: the
        chat or coder box set to privacy, or one that follows the global box
        while a picked global box says privacy. A Web GUI or API server launch
        starts both."""
        picked = self._privacy_picked
        glob_private = ("mode" in picked
                        and (self.privacy_global.get() or "privacy") == "privacy")
        own = {"chat": ("chat_mode", self.privacy_chat.get()),
               "coder": ("coder_mode", self.privacy_coder.get())}
        boxes = [own[surface]] if surface in own else list(own.values())
        if surface not in own and glob_private:
            return True
        return any((key in picked and value == "privacy")
                   or (value == USE_GLOBAL and glob_private)
                   for key, value in boxes)

    def _save_privacy_config(self) -> str | None:
        """Persist the privacy boxes the user picked in this window in localm's
        config.json, the one place every surface reads them from. Returns None
        on success, else why it failed."""
        picked = set(self._privacy_picked)
        if not picked:
            return None
        try:
            sys.path.insert(0, str(REPO_DIR))
            from localm.config import update_config
            values = {"mode": self.privacy_global.get() or "privacy",
                      "chat_mode": self.privacy_chat.get(),
                      "coder_mode": self.privacy_coder.get()}

            def _mutate(cfg: dict) -> None:
                for key in picked:
                    value = values[key]
                    cfg[key] = None if value == USE_GLOBAL else value
            update_config(_mutate)
        except Exception as e:
            return str(e) or type(e).__name__
        return None

    def _mode_fallback(self, cmd: list, config_problem: str | None,
                       surface: str = "gui") -> tuple:
        """``(cmd, note)`` for launch mode *surface* after the privacy save.
        Saved (*config_problem* None): *cmd* unchanged and no note; the launch
        resolves its mode from config.json like any other start in that folder.
        Not saved: ``--mode privacy`` is added when a picked box makes a surface
        of this launch private (_picked_privacy), and *cmd* is otherwise
        unchanged; *note* says which of the two applies. The fallback only ever
        makes a launch more private."""
        if not config_problem:
            return cmd, None
        if self._picked_privacy(surface):
            return cmd + ["--mode", "privacy"], (
                f"your privacy choices could not be saved ({config_problem}); "
                "this launch runs in privacy mode")
        return cmd, (f"your privacy choices could not be saved ({config_problem}) "
                     "and are not applied; the settings saved before apply")

    @staticmethod
    def _read_access() -> tuple:
        """``(key, require a key)`` as localm holds them now; ("", False) when
        localm cannot be imported."""
        a = _auth()
        if a is None:
            return "", False
        return a.get_api_key() or "", bool(a.require_auth_enabled())

    def _on_focus(self, event) -> None:
        if event.widget is self:
            self._sync_access()

    def _sync_access(self) -> None:
        """Read the stored key and requirement again. What was not changed in this
        window shows the new state; what was changed stays."""
        key, required = self._read_access()
        if self.api_key.get().strip() == self._key_seen:
            self.api_key.set(key)
        if bool(self.require_auth.get()) == self._require_seen:
            self.require_auth.set(required)
        self._key_seen, self._require_seen = key, required

    def _show_access(self) -> None:
        """Show the stored key and requirement, dropping changes made here."""
        self._key_seen, self._require_seen = self._read_access()
        self.api_key.set(self._key_seen)
        self.require_auth.set(self._require_seen)

    def _save_access(self) -> bool | None:
        """Store what was changed here: the key, and "Require a key". Emptying the
        field removes every key after a question, except for a launch that opens
        localm to the network, which gets a new key. Such a launch without any key
        makes one. A made key is shown. Returns True when a key was made, False when
        not, and None when nothing may be launched; the status line says why."""
        a = _auth()
        exposing = self.mode.get() in ("gui", "serve") and bool(self.host_lan.get())
        self._sync_access()
        key = self.api_key.get().strip()
        changed = key != self._key_seen
        require = bool(self.require_auth.get())
        if not (changed or self._removal_open or require != self._require_seen
                or (exposing and not key)):
            return False
        if a is None:
            self.status_msg("Not launched: the key cannot be saved, because localm "
                            "could not be imported.", error=True)
            return None
        made = False
        try:
            if not (key or exposing) and (changed or self._removal_open):
                return False if self._remove_keys(a) else None
            if changed:
                made = not key
                a.set_api_key(key or a.generate_key())
            elif not key and exposing:
                made = a.ensure_owner_key()[1]
        except Exception as e:
            self.status_msg(f"Not launched: the key could not be saved: {e}", error=True)
            return None
        self._removal_open = False
        self._key_seen = a.get_api_key() or ""
        self.api_key.set(self._key_seen)
        if made:
            self.show_key.set(True)
            self._toggle_key()
        if require != self._require_seen:
            problem = a.require_auth_refusal() if require else None
            try:
                if problem is None:
                    self._store_require(require)
            except Exception as e:
                problem = str(e) or type(e).__name__
            if problem:
                self.status_msg(f"Not launched: \"Require a key\" was not saved: {problem}",
                                error=True)
                return None
            self._require_seen = require
        return made

    @staticmethod
    def _store_require(on: bool) -> None:
        from localm.config import update_config
        update_config(lambda cfg: cfg.update(require_auth=on))

    def _remove_keys(self, a) -> bool:
        """Remove every key and sign every browser out, after asking. When a key is
        required, by what is stored or by the box here, that is asked about too and
        switched off first. False when nothing may be launched: the answer was no
        (nothing is changed), a key is demanded by the environment, or something
        could not be removed."""
        demanded = a.require_auth_source()
        if demanded == "environment":
            self.api_key.set(self._key_seen)
            self.status_msg(KEY_DEMANDED_TEXT, error=True)
            return False
        ask = [REMOVE_KEYS_QUESTION]
        if demanded or self.require_auth.get():
            ask.append(REQUIRE_OFF_QUESTION)
        for title, text in ask:
            if not messagebox.askyesno(title, text, default="no", icon="warning",
                                       parent=self):
                self.api_key.set(self._key_seen)
                self._removal_open = False
                self.status_msg("Nothing was removed and nothing launched.")
                return False
        if demanded:
            self._store_require(False)
        left = [f"{item['what']}: {item['path']}" for item in a.clear_api_key()]
        self._removal_open = a.any_key_configured()
        if self._removal_open and demanded:
            self._store_require(True)
        from localm import sessions
        if sessions.revoke_all() is None:
            left.append(f"{sessions.REVOKE_FAILURE_LABEL}: {sessions.sessions_file()}")
            self._removal_open = True
        self._show_access()
        if left:
            self.status_msg("Not launched: could not be removed: " + "; ".join(left),
                            error=True)
        return not left

    def _launch(self) -> None:
        cmd = self._build_command()
        if cmd is None:
            return

        env = os.environ.copy()
        if self.debug.get() and "--debug" not in cmd:
            env["LOCALM_DEBUG"] = "1"
        # Web GUI mode shows a tray + status window, so the console we open for it
        # is ours to hide once the server is up (it then runs like a background
        # app). Debug mode keeps the console visible so its live log stays readable.
        if self.mode.get() == "gui" and not self.debug.get():
            env["LOCALM_OWN_CONSOLE"] = "1"

        auto_keyed = self._save_access()
        if auto_keyed is None:
            return

        if self.model.get() != NO_MODEL_LABEL:
            self._remembered_model = self.model.get()
        settings_problem = save_settings({
            "mode": self.mode.get(),
            "model": self._remembered_model,
            "debug": self.debug.get(),
            "keep_diagnostics": self.keep_diagnostics.get(),
            "port": self.port.get(),
            "ctx": self.ctx.get(),
            "gpu_layers": self.gpu_layers.get(),
            "no_browser": self.no_browser.get(),
            "coder_dir": _anchor_home(self.coder_dir.get()),
            "coder_yes": self.coder_yes.get(),
            "keep_open": self.keep_open.get(),
            "privacy_global": self.privacy_global.get(),
            "privacy_chat": self.privacy_chat.get(),
            "privacy_coder": self.privacy_coder.get(),
        })
        config_problem = self._save_privacy_config()
        cmd, mode_note = self._mode_fallback(cmd, config_problem, self.mode.get())

        try:
            if self.mode.get() in ("gui", "serve"):
                env = {**(env or os.environ), "LOCALM_NOT_TYPED": "1"}
            _spawn_detached(cmd, cwd=str(REPO_DIR), env=env,
                            terminal=self.mode.get() in ("chat", "coder"))
        except Exception as e:
            self.status_msg(f"Launch failed: {e}", error=True)
            return
        if mode_note or settings_problem:
            what = (mode_note if mode_note
                    else f"your launcher choices were not saved: {settings_problem}")
            self.status_msg(f"Launched, but {what}.", error=True)
            return

        if auto_keyed:
            self.status_msg("Launched ✓ - minted a network API key (shown above); "
                            "clients need it (pair a phone via the Companion QR).")
        else:
            self.status_msg("Launched ✓")
        # A just-minted key must stay visible: keep the window open even if "keep
        # open" is off, so the user can copy the key / pair a phone.
        if not self.keep_open.get() and not auto_keyed:
            self.after(700, self.destroy)


if __name__ == "__main__":
    Launcher().mainloop()
