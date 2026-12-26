# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Privacy-mode helpers for localcoder.

When ``--mode privacy`` is active this module is responsible for suppressing
every data-persistence point that the process can control:

  1. Python readline history (``~/.python_history``) - suppressed at startup.
  2. Subprocess shell history (bash/sh ``HISTFILE``) - suppressed per call.
  3. Shell history files cleaned at exit - the entries that start the coder are
     removed from the PSReadLine, bash and zsh history files.
  4. External-provider warning - printed when prompts would leave the machine.

Shell history coverage by shell:
  cmd.exe      No persistent history at all.  Nothing to do.
  PowerShell   PSReadLine writes incrementally to a plain-text file.  We
               remove the coder's entries on exit on Windows. On Linux and
               macOS the file is only searched for the task.
  bash/zsh     $HISTFILE (defaults to ~/.bash_history / ~/.zsh_history), Git
               Bash included. Cleaned on exit; also suppressed in child shells
               via env vars. The open shell writes its own list of commands when
               it closes, after localm, so the command line of this session is
               removed by the next privacy session.
  fish         The file is only searched for the task.

Online providers (--online / --anthropic) and an off-machine --url are the
ways prompts reach a model server that is not on this machine.  In privacy
mode each prints a warning naming where the prompts go (e.g. --mode privacy
set in config.toml but --online passed on the command line, or LOCALCODER_URL
set in the environment to a remote server).

What privacy mode CANNOT suppress:
  - OS-level process-creation logs (Windows Event Log, Linux auditd/syslog).
    Requires elevated privileges to suppress and is outside our scope.
  - DNS queries and network-layer logs from ``fetch_url``.
  - Files the *agent* is explicitly asked to write (write_file, patch_file).
    Those are intentional outputs, not traces.
"""

from __future__ import annotations

import bisect
import os
import re
import shlex
import sys
from pathlib import Path

from .display import err_console


# ---------------------------------------------------------------------------
#  1. Python readline history suppression (startup)
# ---------------------------------------------------------------------------
# The implementation lives in the kernel (localm.readline_privacy) so the plain
# ``localm`` chat REPL can suppress history without importing this coder plugin.
# Re-exported here for the coder's own use and for back-compat (callers and
# tests import suppress_readline_history from localm.plugins.coder.privacy).
from localm.readline_privacy import suppress_readline_history  # noqa: F401,E402


# ---------------------------------------------------------------------------
#  2. Subprocess environment
# ---------------------------------------------------------------------------

# Persistence modes, least to most recording. Used to compare a live session's
# mode against a directory's own declared one.
_MODE_RANK = {"privacy": 0, "log": 1, "full": 2}


def refuse_move_into_stricter_project(session_mode: str, dest_cwd) -> str | None:
    """Reason to refuse moving a session into *dest_cwd*, or None to allow it.

    A session's persistence mode is resolved ONCE, from the directory it started
    in, and cannot be changed afterwards - the audit log is already open, which
    is what the REPL's /mode reports. Changing the DIRECTORY is therefore the one
    way a session's mode and its location can come to disagree, and the
    disagreement is not harmless: the Markdown transcript is written to the
    session's CURRENT cwd at close, so a ``full`` session moved into a project
    marked private would leave a complete record in <dest>/.localcoder/sessions/
    and the episodic store would take the work too.

    The mode cannot be lowered to match, so such a move is REFUSED and the reason
    named: nothing is written into a project that declared itself private, and
    nothing pretends the setting was honoured.

    KEYED ON THE PROJECT'S OWN DECLARATION, NOT ON effective_mode(). With a
    privacy ``mode`` or ``coder_mode`` setting, effective_mode() answers "privacy"
    for every ordinary directory that has said nothing at all, and keying on it
    would refuse moving a recording session anywhere. Only
    ``.localcoder/config.toml`` is a project SAYING something, so only that is
    treated as a claim to respect; a project that has said nothing is not
    asserting privacy, and the session's own mode still governs.

    An UNREADABLE project config refuses too, for the reason
    audit.effective_mode gives at the same fork: the file is the one place a user
    can mark a project private, and this cannot tell whether this one did.

    Shared by the web cwd route and the REPL's /cd, so the two surfaces cannot
    drift.
    """
    from pathlib import Path as _Path

    from localm.plugins.coder.project_config import (
        ProjectConfigUnreadable,
        load_project_config,
    )
    try:
        declared = load_project_config(_Path(dest_cwd)).get("mode")
    except ProjectConfigUnreadable:
        return (
            "That project's .localcoder/config.toml could not be read, so there "
            "is no way to tell whether it is marked private. This session "
            f"records at '{session_mode}', and its persistence cannot be lowered "
            "once it has started, so it is not moved there. Fix the file, or "
            "start a new session in that directory."
        )
    except Exception:                                          # noqa: BLE001
        # Any other failure to read the project's own config is not a claim of
        # privacy - fall through and let the session's own mode govern, matching
        # effective_mode's bare `except Exception: pass` at the same fork.
        return None

    if not isinstance(declared, str):
        return None
    declared = declared.strip().lower()
    if declared not in _MODE_RANK:
        return None
    if _MODE_RANK[declared] >= _MODE_RANK.get(session_mode, 0):
        return None
    return (
        f"This session records at '{session_mode}', but that project sets "
        f"'{declared}' in its .localcoder/config.toml. A session's persistence "
        "cannot be lowered once it has started, so moving it there would write a "
        "record the project asked not to keep. Start a new session in that "
        "directory instead."
    )


def subprocess_privacy_env() -> dict[str, str]:
    """Return a copy of the current environment with shell history vars zeroed.

    Used by ``tool_run_shell`` in privacy mode so that any bash/sh/zsh child
    process cannot write command history to disk. For non-interactive shells
    (the normal case) these are no-ops, and they also guard the edge case where a
    script opens an interactive sub-shell.

    Variables overridden:
      HISTFILE       - path where bash/zsh writes history on exit.
      HISTSIZE       - in-memory history depth (0 = disabled in bash).
      HISTFILESIZE   - max lines written to HISTFILE (0 = truncate to empty).
      HISTIGNORE     - ``*`` ignores every command in bash history.
      HISTCONTROL    - ``ignorespace:ignoredups``.
      LESSHISTFILE   - less pager history.
      MYSQL_HISTFILE - mysql CLI history.
      SQLITE_HISTORY - sqlite3 CLI history.

    No env vars are set for fish or PowerShell:
      * fish: non-interactive fish sessions never save history regardless.
      * PowerShell: PSReadLine only runs in interactive sessions, and these
        subprocesses use ``cmd.exe /S /C`` (Windows) or ``/bin/sh -c`` (Unix),
        neither of which loads PSReadLine.
    """
    env = dict(os.environ)

    null = "NUL" if sys.platform == "win32" else os.devnull

    env.update({
        "HISTFILE":       null,
        "HISTSIZE":       "0",
        "HISTFILESIZE":   "0",
        "HISTIGNORE":     "*",
        "HISTCONTROL":    "ignorespace:ignoredups",
        "LESSHISTFILE":   null,
        "MYSQL_HISTFILE": null,
        "SQLITE_HISTORY": null,
    })

    return env


# ---------------------------------------------------------------------------
#  3. Shell history file scrubbing (exit)
# ---------------------------------------------------------------------------

def _psreadline_history_paths() -> list[Path]:
    """
    Return candidate PSReadLine history file paths (Windows only).

    PSReadLine saves to the same location for both Windows PowerShell 5 and
    PowerShell 7 on Windows:
      %APPDATA%\\Microsoft\\Windows\\PowerShell\\PSReadLine\\ConsoleHost_history.txt

    cmd.exe has no persistent history at all - nothing to clean.
    """
    if sys.platform != "win32":
        return []
    appdata = os.environ.get("APPDATA", "")
    if not appdata:
        return []
    return [
        Path(appdata) / "Microsoft" / "Windows" / "PowerShell"
        / "PSReadLine" / "ConsoleHost_history.txt"
    ]


def _unix_history_paths() -> list[Path]:
    """
    Return candidate bash/zsh/sh history file paths, on Windows those of Git Bash.

    Priority:
      1. $HISTFILE (set by the parent shell - covers bash, zsh, and others).
      2. Well-known defaults as fallbacks for shells that don't export HISTFILE,
         in the home directory and in $HOME when it names another one.
    """
    seen: set[Path] = set()
    paths: list[Path] = []

    def _add(p: Path) -> None:
        p = p.resolve()
        if p not in seen:
            seen.add(p)
            paths.append(p)

    # Parent shell's explicit HISTFILE (bash, zsh both export this by default)
    env_histfile = os.environ.get("HISTFILE", "")
    if env_histfile and env_histfile not in (os.devnull, "/dev/null", "NUL"):
        _add(Path(env_histfile))

    # Common defaults in case HISTFILE isn't exported
    homes = [Path.home()]
    if os.environ.get("HOME"):
        homes.append(Path(os.environ["HOME"]))
    for home in homes:
        for name in (".bash_history", ".zsh_history", ".history", ".sh_history"):
            _add(home / name)

    return paths


def _unparsed_history_paths() -> list[Path]:
    """History files whose entries are only searched for the task, never changed: fish's
    and PowerShell's on Linux and macOS."""
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return [data / "fish" / "fish_history",
            data / "powershell" / "PSReadLine" / "ConsoleHost_history.txt"]


_ZSH_PREFIX = re.compile(rb"^: \d+:\d+;")
_BASH_TIME = re.compile(rb"^#\d+\r?\n?$")
_BETWEEN_COMMANDS = "|&;()\n"
_HEREDOC = re.compile(rb"(?<![<\d])<<-?[ \t]*[\\'\"]?([A-Za-z_]\w*)")
# The start of a here-document or here-string.
_HERE_STARTS = re.compile(r"(?<![<\d])<<-?[ \t]*[\\'\"]?([A-Za-z_]\w*+)['\"]?|@(['\"])[ \t]*(?=\n)")
_QUOTE = {b"": re.compile(rb"(?s)\\.|(?:^|(?<=\s))#[^\n]*|['\"]"),
          b"'": re.compile(rb"'"), b'"': re.compile(rb'(?s)\\.|"')}


def _without_here_texts(command: str) -> str:
    """*command* without its here-documents and here-strings; what stands behind the start of one in the same line stays."""
    ends: dict[str, list[int]] = {}
    lines = list(re.finditer(r"^[^\n]*$", command, re.M))
    for line in lines:
        if line[0].startswith(("'@", '"@')):
            ends.setdefault(line[0][:2], []).append(line.start() + 2)
        elif (name := line[0].strip(" \t")).isidentifier():
            ends.setdefault(name, []).append(line.end())
    kept, at, breaks = [], 0, [line.end() for line in lines]
    for start in _HERE_STARTS.finditer(command):
        first_line = breaks[bisect.bisect_left(breaks, start.end())]
        places = ends.get(start[1] or f"{start[2]}@", [])
        found = bisect.bisect_right(places, first_line)
        if start.start() >= at and found < len(places):
            kept += [command[at:start.start()], command[start.end():first_line]]
            at = places[found]
    return "".join(kept) + command[at:]


def _history_kind(path: Path, data: bytes) -> str:
    """``powershell``, ``zsh`` or ``bash``: how the history file *path* stores a command of
    several lines."""
    if path.name == "ConsoleHost_history.txt":
        return "powershell"
    return "zsh" if "zsh" in path.name or _ZSH_PREFIX.match(data) else "bash"


def _quote_after(line: bytes, quote: bytes = b"") -> bytes:
    """The quote that is open behind *line*, b"" for none, when *quote* was open before it."""
    at = 0
    while found := _QUOTE[quote].search(line, at):
        at, mark = found.end(), found[0]
        if mark == quote:
            quote = b""
        elif not quote and mark in _QUOTE:
            quote = mark
    return quote


def _history_entries(kind: str, data: bytes, task: list[bytes]) -> list[bytes]:
    """*data* cut into its commands, each with all its lines. bash marks a further line only
    by the time line before the next command. Without times it counts only in a
    here-document whose end stands below, and where it is the next line of *task*, the
    lines of the task this run was started with. Linear in the length of *data*."""
    lines = re.findall(rb"[^\n]*\n|[^\n]+", data)
    if kind != "bash":
        mark = b"`" if kind == "powershell" else b"\\"
        ends = [n + 1 for n, line in enumerate(lines) if not line.rstrip(b"\r\n").endswith(mark)]
        if not ends or ends[-1] < len(lines):
            ends.append(len(lines))
        return [b"".join(lines[a:b]) for a, b in zip([0, *ends], ends, strict=False)]
    times = [n for n, line in enumerate(lines) if _BASH_TIME.match(line)] + [len(lines)]
    where: dict[bytes, list[int]] = {}
    for n, line in enumerate(lines):
        where.setdefault(line.strip(), []).append(n)
    entries, start = [], 0
    while start < len(lines):
        timed = _BASH_TIME.match(lines[start])
        first = start + 1 if timed else start
        limit = times[bisect.bisect_left(times, first)]
        end = min(first + 1, limit)
        body = _HEREDOC.search(lines[first]) if first < limit else None
        below = where.get(body[1], []) if body else []
        n = bisect.bisect_right(below, first)
        if n < len(below) and below[n] < limit and not _is_coder_entry(kind, lines[first], "localcoder"):
            end = below[n] + 1
        elif first < limit:
            quote = _quote_after(lines[first])
            while quote and end < limit and (timed or _is_line_of(task, end - first, lines[end])):
                quote = _quote_after(lines[end], quote)
                end += 1
        entries.append(b"".join(lines[start:end]))
        start = end
    return entries


def _is_line_of(task: list[bytes], at: int, line: bytes) -> bool:
    if at >= len(task) - 1:
        return at == len(task) - 1 and line.startswith(task[at])
    return line.rstrip(b"\r\n") == task[at]


def _starts_coder(command: str, binary_name: str) -> bool:
    """Whether one of the commands in the line *command* is ``localcoder``, ``localm ...
    coder`` or ``python -m localm ... coder``, behind any ``sudo`` and ``NAME=value``. The
    text of a here-document or here-string is no command."""
    def ours(words: list[str]) -> bool:
        while words and (words[0] == "sudo" or re.match(r"\w+=|-", words[0])):
            words = words[1:]
        if not words:
            return False
        program = re.sub(r"\.(exe|bat|cmd|sh|ps1)$", "",
                         re.split(r"[\\/]", re.split("[<>]", words[0])[0])[-1].lower())
        rest = words[1:]
        python = re.fullmatch(r"python[\d.]*|py", program)
        while python and rest and rest[0].startswith("-") and rest[0] != "-m":
            rest = rest[1:]
        if python and " ".join(rest[:2]) == "-m localm":
            program, rest = "localm", rest[2:]
        return program == binary_name.lower() or program == "localm" and next(
            (word.lower() for word in rest if not word.startswith("-")), "") == "coder"

    lexer = shlex.shlex(_without_here_texts(command), posix=True, punctuation_chars=_BETWEEN_COMMANDS)
    lexer.whitespace, lexer.whitespace_split = " \t\r", True
    words: list[str] = []
    try:
        for token in lexer:
            if not set(token) <= set(_BETWEEN_COMMANDS):
                words.append(token)
            elif ours(words):
                return True
            else:
                words = []
    except ValueError:
        pass   # an open quotation: the words before it are read
    return ours(words)


def _is_coder_entry(kind: str, entry: bytes, binary_name: str) -> bool:
    if not any(name in entry.lower() for name in (b"coder", binary_name.lower().encode())):
        return False
    text = _ZSH_PREFIX.sub(b"", entry)
    first, _, command = text.partition(b"\n")
    text = (command if _BASH_TIME.match(first) else text).decode("latin-1")
    if kind == "powershell":
        text = re.sub(r"`(.)", r"\\\1", re.sub(r"`\r?\n", "\n", text.replace("\\", "/")))
    elif kind == "zsh":
        text = text.replace("\\\n", "\n")
    return _starts_coder(text, binary_name)


def _warn_if_task_stays(path: Path, kind: str, entries: list[bytes], task: str) -> None:
    """Name *path* when a line of *task* stands in one of its *entries*, quotes and escapes
    left out. Lines of fewer than eight characters count only when *task* has no longer
    one, and then only at an entry's end."""
    def plain(data: bytes) -> bytes:
        if kind == "zsh":   # a byte zsh stores as 0x83 and itself xor 32
            data = re.sub(rb"(?s)\x83(.)", lambda m: bytes([m[1][0] ^ 32]), data)
        return re.sub(rb"[\s'\"`\\]+", b"", data)
    lines = [plain(x) for x in task.encode("utf-8", "surrogateescape").split(b"\n")]
    long = [x for x in lines if len(x) >= 8]
    if any(any(x in e for x in long) or not long and e.endswith(tuple(filter(None, lines)))
           for e in map(plain, entries)):
        _say_task_stays(path)


def _say_task_stays(path: Path) -> None:
    err_console.print(
        f"\n[bold yellow]Warning:[/bold yellow] a task you gave on the command line may still "
        f"stand in the history file [yellow]{path}[/yellow]. Remove it there yourself.")


def _scrub_history_file(path: Path, task: str = "", binary_name: str = "localcoder") -> bool:
    """Remove the entries that start the coder from the history file *path*; every other
    byte stays. *task* is the task this run was started with. When it still stands in the
    file afterwards, or the end of a removed command is not known, a warning names the
    file. Returns True if an entry was removed."""
    lines_of_task = task.encode("utf-8", "surrogateescape").split(b"\n")
    while True:
        try:
            data = path.read_bytes()
        except (OSError, PermissionError) as exc:
            # An unreadable history file may hold command lines with the task.
            err_console.print(
                f"\n[bold yellow]Warning:[/bold yellow] could not read history "
                f"file [yellow]{path}[/yellow] ({exc}); it was not scrubbed."
            )
            return False
        kind = _history_kind(path, data)
        kept: list[bytes] = []
        gone: list[bytes] = []
        for entry in _history_entries(kind, data, lines_of_task):
            (gone if _is_coder_entry(kind, entry, binary_name) else kept).append(entry)
        changed = bool(gone)
        if not changed:
            break
        try:
            with path.open("r+b") as file:
                if file.read() != data:
                    continue   # a shell wrote meanwhile
                file.seek(0)
                file.write(b"".join(kept))
                file.truncate()
        except (OSError, PermissionError) as exc:
            # The command lines are still on disk, so this is no success.
            err_console.print(
                f"\n[bold yellow]Warning:[/bold yellow] could not scrub history "
                f"file [yellow]{path}[/yellow] ({exc}); command lines remain on disk."
            )
            return False
        break
    if kind == "bash" and any(_quote_after(e) for e in gone if not e.startswith(b"#")):
        _say_task_stays(path)
    else:
        _warn_if_task_stays(path, kind, kept, task)
    return changed


def clear_shell_history_traces(binary_name: str = "localcoder", *, task: str = "") -> int:
    """Remove the entries that start the coder from the shell history on exit.

    Cleaned are PowerShell's file on Windows and the files of bash and zsh, Git Bash
    included; :func:`_starts_coder` says which commands count. Other ``localm`` commands
    stay. cmd.exe keeps no history. In those files and in the ones of
    :func:`_unparsed_history_paths` *task*, the task on this run's command line, is looked
    for afterwards, and a file that still holds it is named.

    Returns the number of files that were modified.
    """
    modified = 0
    for path in _psreadline_history_paths() + _unix_history_paths():
        if path.is_file() and _scrub_history_file(path, task, binary_name):
            modified += 1
    for path in _unparsed_history_paths() if task else []:
        try:
            _warn_if_task_stays(path, "", path.read_bytes().split(b"\n"), task)
        except FileNotFoundError:
            continue
        except OSError as exc:
            err_console.print(f"\n[bold yellow]Warning:[/bold yellow] could not read history "
                              f"file [yellow]{path}[/yellow] ({exc}).")
    if task and sys.stdin.isatty() and Path(os.environ.get("SHELL", "")).stem in ("bash", "zsh"):
        err_console.print("[dim]Your shell saves this command when you close the window. The "
                          "next private session removes it.[/dim]")
    return modified


# ---------------------------------------------------------------------------
#  4. External-provider privacy warning
# ---------------------------------------------------------------------------

_PROVIDER_NAMES = {
    "openai":    "OpenAI",
    "anthropic": "Anthropic",
}


def warn_external_provider(provider: str) -> None:
    """Print a prominent warning on stderr when privacy mode is active but
    prompts will be sent to an external API.

    Using an external provider is always an explicit opt-in (--online /
    --anthropic flags). This warning fires only when privacy mode is also active,
    to surface the contradiction (e.g. mode = "privacy" in config.toml but
    --online on the CLI).

    Privacy mode suppresses *local* persistence (no log files, no readline
    history, shell history cleaned on exit), but it cannot prevent the API
    provider from receiving, logging, or training on your prompts.
    """
    name = _PROVIDER_NAMES.get(provider, provider)
    err_console.print(
        f"\n[bold yellow]⚠  Privacy mode + {name} API[/bold yellow]\n"
        f"[yellow]   Your prompts will be sent to {name}'s servers.\n"
        f"   {name} may log or use them per their privacy policy.\n"
        f"   Use a local model (--model) for full privacy.[/yellow]\n"
    )


def warn_external_url(url: str, *, from_env: bool = False) -> None:
    """Print a prominent warning on stderr when privacy mode is active and the
    coder's model server (``--url`` or ``LOCALCODER_URL``) is not on this machine.

    Names the destination host and port only (never the userinfo, path or
    query of *url*), and says when the URL came from ``LOCALCODER_URL`` rather
    than the command line. The caller decides that *url* leaves the machine.
    """
    from urllib.parse import urlparse
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "an unknown host"
        if parsed.port is not None:
            host = f"{host}:{parsed.port}"
    except ValueError:
        host = "an unparseable address"
    source = " (from LOCALCODER_URL)" if from_env else ""
    err_console.print(
        f"\n[bold yellow]⚠  Privacy mode + off-machine model server[/bold yellow]\n"
        f"[yellow]   The model server{source} is at {host}, not on this machine.\n"
        f"   Your prompts and the files the agent reads will be sent there,\n"
        f"   and that server may log them. Privacy mode only stops what is\n"
        f"   written on this machine.\n"
        f"   Use a local model (--model without --url) for full privacy.[/yellow]\n"
    )
