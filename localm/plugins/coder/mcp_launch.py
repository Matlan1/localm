# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line an MCP server is started with.

Off Windows a server's command and args are passed to ``Popen`` as they are.
On Windows, ``CreateProcess`` starts only programs: a ``.cmd`` or ``.bat``
file (``npx`` is ``npx.cmd``) is started through ``cmd.exe`` with every
argument quoted so that it arrives as written, and a script file is refused
instead of being opened through its file association.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from localm import sysprog

_BATCH = (".cmd", ".bat")
_SCRIPTS = (".js", ".mjs", ".cjs", ".ts", ".py", ".pyw", ".ps1", ".vbs", ".vbe",
            ".jse", ".wsf", ".wsh", ".hta", ".sh", ".rb", ".pl")
# A batch line that starts a script file itself, as npm's cmd-shim writes it for
# a script with no "#!" line: "%dp0%\server.js"   %*
_SHIM_RUNS_SCRIPT = re.compile(
    r'^[ \t]*@?"%(?:~dp0|dp0%)\\?[^"\r\n]*\.(?:' + "|".join(s[1:] for s in _SCRIPTS) + r')"'
    r'(?:[ \t]+%\*)?[ \t]*\r?$', re.IGNORECASE | re.MULTILINE)
# A line cmd.exe joins to the next one.
_CONTINUED = re.compile(r"\^\r?\n")
_SHIM_READ_BYTES = 64 * 1024
# Characters an argument may hold and still be passed to cmd.exe unquoted.
_PLAIN = frozenset("#$*+-./:?@\\_")


class LaunchError(Exception):
    """A server command that is not started; the text says what to change."""


def _quoted(arg: str) -> str:
    """*arg* for the command line of a batch file, so cmd.exe hands the program
    exactly *arg*: quoted unless every character is plain, ``"`` doubled,
    backslashes before a quote doubled, and ``%`` kept from naming a variable.
    Raises LaunchError for a line break or NUL, which cmd.exe cannot pass."""
    if "\0" in arg or "\r" in arg or "\n" in arg:
        raise LaunchError(
            "an argument with a line break or a NUL character cannot be passed to "
            f"a batch file: {arg!r}")
    quote = not arg or arg.endswith("\\") or any(
        (c.isascii() and not (c.isalnum() or c in _PLAIN)) or ord(c) < 32
        or 127 <= ord(c) < 160 for c in arg)
    out, backslashes = ['"'] if quote else [], 0
    for c in arg:
        if c == "\\":
            backslashes += 1
        else:
            if c == '"':
                out.append("\\" * backslashes + '"')
            elif c == "%":
                out.append("%%cd:~,")
            backslashes = 0
        out.append(c)
    if quote:
        out.append("\\" * backslashes + '"')
    return "".join(out)


def batch_command_line(script: str, args: Sequence[str]) -> str:
    """The command line that runs the batch file *script* with *args*."""
    cmd = sysprog.require("cmd")
    escaped = script.replace("%", "%%cd:~,%")
    return (f'"{cmd}" /e:ON /v:OFF /d /c ""{escaped}"'
            + "".join(" " + _quoted(a) for a in args) + '"')


def _env_value(env: Mapping[str, str], name: str) -> str:
    """The value of *name* in *env* on Windows, where names have no case."""
    found = ""
    for key, value in env.items():
        if key.upper() == name:
            found = value
    return found


def _batch_on_path(name: str, env: Mapping[str, str]) -> Optional[str]:
    """The first ``name.bat`` or ``name.cmd`` in the absolute folders of the
    PATH in *env*; never the current folder."""
    for folder in _env_value(env, "PATH").split(os.pathsep):
        folder = folder.strip('"')
        if not folder or not os.path.isabs(folder):
            continue
        for suffix in (".bat", ".cmd"):
            candidate = os.path.join(folder, name + suffix)
            if os.path.isfile(candidate):
                return candidate
    return None


def _batch_file(command: str, env: Mapping[str, str], cwd: Optional[Path]) -> Optional[str]:
    """The full path of the batch file *command* names, or None when it names
    something ``CreateProcess`` starts itself. A relative path is taken from
    *cwd*, the folder the server starts in."""
    has_folder = "/" in command or "\\" in command
    base = Path(cwd) if cwd is not None else Path.cwd()
    if command.lower().endswith(_BATCH):
        if has_folder:
            found = base / command
            return os.path.abspath(found) if found.is_file() else None
        found_name = shutil.which(command, path=_env_value(env, "PATH") or None)
        return os.path.abspath(found_name) if found_name else None
    if os.path.splitext(command)[1].lower() in (".exe", ".com"):
        return None
    if has_folder:
        # npm puts a shell script without an extension beside its .cmd.
        if (base / (command + ".exe")).is_file():
            return None
        for suffix in (".bat", ".cmd"):
            if (base / (command + suffix)).is_file():
                return os.path.abspath(base / (command + suffix))
        return None
    # CreateProcess also looks in the folder of the running program, which in a
    # venv is the base interpreter's.
    running = os.path.dirname(getattr(sys, "_base_executable", None) or sys.executable)
    if shutil.which(command + ".exe") or os.path.isfile(
            os.path.join(running, command + ".exe")):
        return None
    return _batch_on_path(command, env)


def _refuse_script(command: str, what: str) -> LaunchError:
    return LaunchError(
        f"'{command}' {what}, not a program: set command to its interpreter "
        "(node, python, pwsh) and put the script first in args")


def launch(command: str, args: Sequence[str], env: Mapping[str, str],
           cwd: Optional[Path] = None) -> tuple[Union[str, list[str]], Optional[str]]:
    """``(what to pass to Popen, warning or None)`` for the server *command*
    with *args*, started with the environment *env* in *cwd*.

    Raises LaunchError when the command names a script file, a batch file that
    opens a script through its file association, or an argument a batch file
    cannot receive."""
    args = [str(a) for a in args]
    if sys.platform != "win32":
        return [command, *args], None
    if os.path.splitext(command)[1].lower() in _SCRIPTS:
        raise _refuse_script(command, "is a script")
    script = _batch_file(command, env, cwd)
    if script is None:
        return [command, *args], None
    try:
        with open(script, "rb") as fh:
            text = fh.read(_SHIM_READ_BYTES).decode("utf-8", errors="replace")
    except OSError as e:
        raise LaunchError(f"'{script}' cannot be read: {e}") from e
    if _SHIM_RUNS_SCRIPT.search(_CONTINUED.sub("", text)):
        raise _refuse_script(script, "starts a script file through its file association")
    warning = None
    if cwd is not None and str(cwd).startswith("\\\\"):
        warning = (f"cmd.exe cannot use the network folder {cwd}: '{script}' starts in "
                   "the Windows folder instead")
    return batch_command_line(script, args), warning
