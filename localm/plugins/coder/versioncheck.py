# SPDX-License-Identifier: AGPL-3.0-or-later
"""A version-aware syntax note for Java, C and C++ files.

tree-sitter reads the newest grammar, so it cannot see a ``record`` in a Java 8
project or C++20 syntax in a C++17 one. The project's compiler can: the file is
compiled without producing anything (``javac`` into a throwaway folder,
``g++`` or ``clang++`` with ``-fsyntax-only``) once for the project's release or
standard and, when that reports errors, once for the newest one the compiler
accepts. An error only the project's release or standard reports is a version
error. Errors both runs report (a missing header, an unknown class) are not
this check's business and are left out.

The result is a note, never a refusal. Nothing is built, linked or run, and the
project's own build files are not executed: only include paths and macro
definitions are read from ``compile_commands.json``."""

from __future__ import annotations

import contextlib
import contextvars
import difflib
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
from bisect import bisect_left
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm import cmdline
from localm.config import user_command_env
from localm.debuglog import logger

from .data_guard import _is_link, allowed_shares, follow_links, local_path, share_of
from .toolchains import LanguageContext

COMPILE_TIMEOUT_S = 10.0
_MAX_COMPILE_COMMANDS_BYTES = 20 * 1024 * 1024
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_NOTE_ERRORS = 3

# Compiler candidates per language, and the newest standards tried in turn
# (older compilers know only the earlier spelling).
_COMPILERS = {"cpp": ("g++", "clang++"), "c": ("gcc", "clang")}
_NEWEST_STD = {"cpp": ("c++2c", "c++2b", "c++2a"), "c": ("c23", "c2x")}
_C_STD_NAMES = {"89": "c89", "90": "c90", "99": "c99", "11": "c11", "17": "c17",
                "18": "c17", "23": "c23"}
_STD_REJECTED = re.compile(r"unrecognized command[- ]line option|invalid value|"
                           r"unknown (?:c|c\+\+) standard|argument unused", re.I)
_JAVA_ERROR = re.compile(r"^(?P<file>[^\r\n:]+):(?P<line>\d+): error: (?P<msg>.*)$", re.M)
_GCC_ERROR = re.compile(r"^<stdin>:(?P<line>\d+):(?:\d+:)?\s*(?:fatal )?error: (?P<msg>.*)$", re.M)
_JAVA_FILE = "Check.java"
_JAVA_VERSION = re.compile(r"javac\s+(\d+(?:\.\d+)*)")

_cache_lock = threading.Lock()
_javac_major: dict[str, Optional[int]] = {}
_compile_commands: dict[str, tuple[float, dict]] = {}
_warned: set[str] = set()


def _warn_once(exe: str, message: str) -> None:
    """Log *message* at WARNING the first time for compiler *exe* (the Java and
    C or C++ version check is off for that file when the compiler cannot run),
    at DEBUG after that."""
    with _cache_lock:
        first = exe not in _warned
        _warned.add(exe)
    (logger.warning if first else logger.debug)(
        "version check: %s; no version note for this file", message)


_MOST_STEPS = 400           # lines taken out and put in, up to which the shortest way is looked for


def _shortest(old: list[str], new: list[str]) -> Optional[dict[int, int]]:
    """:func:`line_map` for the fewest lines taken out and put in (Myers 1986), None when that takes more than
    :data:`_MOST_STEPS`. A diagonal is the row in *old* less that in *new*."""
    ends, trail = {1: 0}, []            # of each diagonal the row in *old* reached so far; the same before each step
    for step in range(min(_MOST_STEPS, len(old) + len(new)) + 1):
        trail.append(dict(ends))
        for diagonal in range(-step, step + 1, 2):
            down = diagonal == -step or diagonal != step and ends[diagonal - 1] < ends[diagonal + 1]
            row = ends[diagonal + 1] if down else ends[diagonal - 1] + 1
            while row < len(old) and row - diagonal < len(new) and old[row] == new[row - diagonal]:
                row += 1
            ends[diagonal] = row
            if row < len(old) or row - diagonal < len(new):
                continue
            same: dict[int, int] = {}
            for back in range(step, -1, -1):
                before = trail[back]
                down = diagonal == -back or diagonal != back and before[diagonal - 1] < before[diagonal + 1]
                came = 0 if not back else before[diagonal + 1] if down else before[diagonal - 1] + 1
                while row > came:
                    row -= 1
                    same[row - diagonal] = row
                row, diagonal = (came, diagonal + 1) if down else (came - 1, diagonal - 1)
            return same
    return None


def line_map(old: list[str], new: list[str]) -> dict[int, int]:
    """For each line of *new* that *old* has too, at a place that fits: its index in *new* and that in *old*. The shortest
    way from one to the other (:func:`_shortest`). For texts further apart, up to 3,000
    lines: the blocks difflib finds, or the equal start and end if those are more lines and no line between them is in both.
    For more: the equal start and end, the longest row of lines that both have once, and the equal lines beside each."""
    if (same := _shortest(old, new)) is not None:
        return same
    start, end, least = 0, 0, min(len(old), len(new))
    while start < least and old[start] == new[start]:
        start += 1
    while end < least - start and old[-1 - end] == new[-1 - end]:
        end += 1
    same = {row: row for row in range(-1, start)} | {len(new) - n: len(old) - n for n in range(end + 1)}
    gone, came = old[start:len(old) - end], new[start:len(new) - end]
    if len(old) + len(new) <= 3000:
        found = {b.b + n: b.a + n for b in difflib.SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks() for n in range(b.size)}
        if len(found) >= start + end or not set(gone).isdisjoint(came):
            return found
        return {row: at for row, at in same.items() if 0 <= row < len(new)}
    was, now, at = Counter(gone), Counter(came), {line: row for row, line in enumerate(gone, start)}
    tops: list[int] = []            # of each length the row of lines that ends first in *old*, and where it ends in *new*
    ends: list[int] = []
    links: dict[int, int] = {}
    for row, line in enumerate(came, start):
        if was[line] == now[line] == 1:
            n = bisect_left(tops, at[line])
            tops[n:n + 1], ends[n:n + 1], links[row] = [at[line]], [row], ends[n - 1] if n else -1
    row = ends[-1] if ends else -1
    while row >= 0:
        same[row], row = at[new[row]], links[row]
    taken = set(same.values())
    for step in (1, -1):
        for row in range(len(new))[::step]:
            beside = same.get(row - step, -2) + step
            if row not in same and 0 <= beside < len(old) and beside not in taken and old[beside] == new[row]:
                same[row] = beside
                taken.add(beside)
    return {row: at for row, at in same.items() if 0 <= row < len(new)}


def not_there(errors: list[tuple[int, str]], had: Iterable[tuple[int, str]], old: list[str], new: list[str],
              same: dict[int, int]) -> list[int]:
    """Which of *errors* (line and message) of the lines *new* the lines *old* did not have in *had*: an old one has the
    same message at the line it stands at by *same* (:func:`line_map`), at a line that was only moved, or at the end."""
    known = Counter((line - 1, message) for line, message in had)
    left, ends = [], [max((row for row, line in enumerate(lines) if line.strip()), default=0) for lines in (old, new)]
    for n, (line, message) in enumerate(errors):
        place = (same.get(line - 1, -1), message)
        if known[place] > 0:
            known[place] -= 1
        else:
            left.append(n)
    gone, pairs = set(), [(-1, -1), *sorted(same.items()), (len(new), len(old))]
    for (row, was), (after, then) in pairwise(pairs):
        gone.update(range(was + 1, then) if after == row + 1 else ())          # taken out, and nothing written in their place
    moved = Counter((old[row].strip(), message) for row, message in known.elements() if row in gone and row < len(old))
    ended, fresh = Counter(message for row, message in known.elements() if row >= ends[0]), []
    for n in left:
        row, message = errors[n][0] - 1, errors[n][1]
        place = (new[row].strip() if row < len(new) else "", message)
        if row not in same and moved[place] > 0:
            moved[place] -= 1
            ended[message] -= place[0] == old[ends[0]].strip()
        elif row >= ends[1] and ended[message] > 0:
            ended[message] -= 1
        else:
            fresh.append(n)
    return fresh


def new_errors(errors: Iterable[tuple[int, str]], text: str, before: Optional[str],
               look: Callable[[str], Iterable[tuple[int, str]]]) -> list[tuple[int, str]]:
    """The *errors* of *text*, ``(line, message)`` pairs, that *before* did not have (:func:`not_there`), as *look* gives
    those, wherever they stand. All for a new or empty file."""
    errors = list(errors)
    if not errors or not before or not before.strip():
        return errors
    old, new = before.split("\n"), text.split("\n")
    return [errors[n] for n in not_there(errors, look(before), old, new, line_map(old, new))]


def release_number(version: str) -> Optional[int]:
    """The Java release a version text names: ``8`` for ``8`` and ``1.8``, 17
    for ``17`` and ``17.0.2``; None when it names none."""
    m = re.match(r"(\d+)(?:\.(\d+))?", (version or "").strip())
    if not m:
        return None
    first = int(m.group(1))
    return int(m.group(2) or 0) if first == 1 and m.group(2) else first


def _run(argv: list[str], *, cwd: str, stdin: Optional[bytes] = None) -> tuple[int, str]:
    """``(exit code, stderr + stdout)`` of *argv* run without a console window;
    raises OSError or ``subprocess.TimeoutExpired``."""
    env = {**user_command_env(), "LC_ALL": "C", "LANG": "C", "LANGUAGE": "en"}
    done = subprocess.run(argv, input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
                          capture_output=True, timeout=COMPILE_TIMEOUT_S, env=env,
                          creationflags=_NO_WINDOW, cwd=cwd, check=False)
    text = (done.stderr or b"") + b"\n" + (done.stdout or b"")
    return done.returncode, text.decode("utf-8", "replace")


def _javac_major_of(exe: str) -> Optional[int]:
    with _cache_lock:
        if exe in _javac_major:
            return _javac_major[exe]
    major: Optional[int] = None
    try:
        _, out = _run([exe, "-version"], cwd=os.path.dirname(exe) or ".")
        m = _JAVA_VERSION.search(out)
        major = release_number(m.group(1)) if m else None
    except (OSError, subprocess.TimeoutExpired) as e:
        _warn_once(exe, f"{exe} -version could not run ({e})")
        return None
    with _cache_lock:
        _javac_major[exe] = major
    return major


def _java_errors(output: str) -> list[tuple[int, str]]:
    return [(int(m.group("line")), m.group("msg").strip())
            for m in _JAVA_ERROR.finditer(output)]


def _java_note(path: Path, text: str, ctx: LanguageContext, before: Optional[str] = None) -> Optional[str]:
    lang = ctx.language("java", path)
    release = release_number(lang.version) if lang is not None else None
    exe = ctx.tool("java", "javac", path)
    if release is None or exe is None:
        return None
    newest = _javac_major_of(exe)
    if newest is None or newest <= release or newest < 9 or release < 8:
        return None
    with tempfile.TemporaryDirectory(prefix="localm-javac-") as tmp:
        out_dir = Path(tmp) / "out"
        out_dir.mkdir()

        def compile_for(rel: int, source: str = text) -> list[tuple[int, str]]:
            (Path(tmp) / _JAVA_FILE).write_text(source, encoding="utf-8")
            _, out = _run([exe, "--release", str(rel), "-proc:none", "-encoding", "UTF-8",
                           "-nowarn", "-Xmaxerrs", "30", "-J-Duser.language=en", "-d",
                           str(out_dir), _JAVA_FILE],
                          cwd=tmp)
            return _java_errors(out)

        try:
            mine = compile_for(release)
            if not mine:
                return None
            theirs = set(compile_for(newest))
            only = new_errors([e for e in mine if e not in theirs], text, before, lambda old: compile_for(release, old))
        except (OSError, subprocess.TimeoutExpired) as e:
            _warn_once(exe, f"{exe} could not run ({e})")
            return None
    if not only:
        return None
    return _format(path, text, only, f"javac --release {release}", f"Java {release}",
                   f"--release {newest}")


def _std_flag(language: str, version: str) -> Optional[str]:
    digits = re.match(r"\d+", version or "")
    if not digits:
        return None
    if language == "cpp":
        return f"c++{digits.group(0)}" if digits.group(0) in (
            "98", "03", "11", "14", "17", "20", "23", "26") else None
    return _C_STD_NAMES.get(digits.group(0))


def _newer(language: str, version: str) -> bool:
    """Whether a standard newer than the two-digit *version* exists to compare
    with (C++ up to C++26, C up to C23)."""
    digits = re.match(r"\d+", version or "")
    if not digits:
        return False
    year = int(digits.group(0))
    year = year + 1900 if year >= 80 else year + 2000
    return year < (2026 if language == "cpp" else 2023)


def _load_compile_commands(root: Path) -> dict:
    """``{resolved file: entry}`` of the project's ``compile_commands.json``
    (the project folder or its ``build`` folder), cached by modification time;
    {} when there is none or it cannot be read."""
    for folder in (root, root / "build"):
        cc = folder / "compile_commands.json"
        try:
            st = cc.stat()
        except OSError:
            continue
        if st.st_size > _MAX_COMPILE_COMMANDS_BYTES:
            return {}
        with _cache_lock:
            cached = _compile_commands.get(str(cc))
        if cached is not None and cached[0] == st.st_mtime:
            return cached[1]
        entries: dict = {}
        near: dict[str, bool] = {}
        try:
            for entry in json.loads(cc.read_text(encoding="utf-8")):
                file = os.path.join(entry.get("directory", str(folder)), entry.get("file", ""))
                inside, name = os.path.split(file)
                if inside not in near:
                    near[inside] = local_path(inside, str(folder), str(root)) is not None
                if near[inside] and (not _is_link(file) or local_path(file, inside, str(root))):
                    entries[os.path.normcase(os.path.realpath(file))] = entry
        except (OSError, ValueError, TypeError, AttributeError, RecursionError) as e:
            logger.debug("version check: %s is not readable (%s)", cc, e)
            entries = {}
        with _cache_lock:
            _compile_commands[str(cc)] = (st.st_mtime, entries)
        return entries
    return {}


def _entry_flags(entry: dict, root: Path) -> list[str]:
    """The include paths, those that lead from the project at *root* to another
    computer left out, and the macro definitions of a compile command, the only flags
    of it that are used."""
    args = entry.get("arguments")
    if not isinstance(args, list):
        command = str(entry.get("command", "")).strip()
        try:
            if os.name == "nt":
                args = (cmdline.split_windows_rules(command) or []) if command else []
            else:
                args = shlex.split(command)
        except ValueError:
            return []
    base = Path(entry.get("directory", "."))
    flags: list[str] = []
    it = iter(str(a) for a in args)
    for arg in it:
        for prefix in ("-I", "-isystem", "-iquote"):
            if arg == prefix:
                arg = prefix + next(it, "")
            if arg.startswith(prefix) and len(arg) > len(prefix):
                folder = arg[len(prefix):].strip('"')
                full = folder if os.path.isabs(folder) else str(base / folder)
                if local_path(folder, str(base), str(root)) is not None:
                    flags.append(prefix + full)
                break
        else:
            if arg == "-D":
                arg = "-D" + next(it, "")
            if arg.startswith("-D") and len(arg) > 2:
                flags.append(arg)
    return flags


def _gcc_errors(output: str) -> list[tuple[int, str]]:
    return [(int(m.group("line")), m.group("msg").strip()) for m in _GCC_ERROR.finditer(output)]


# What a compiler reads before it looks for directives: trigraphs, joined lines, then
# comments, outside raw strings, character and string literals and numbers.
_TRIGRAPHS = {"??=": "#", "??/": "\\", "??'": "^", "??(": "[", "??)": "]", "??!": "|", "??<": "{", "??>": "}", "??-": "~"}
_LINE_SPLICE = re.compile(r"\\[ \t\f\v]*\r?\n")
_COMMENT = r"""(?P<comment>//[^\n]*|/\*(?:.*?\*/|.*))"""
# A raw string without its end takes the rest of the text (the group "open").
_RAW = r"""|(?P<raw>(?<!\w)(?:u8|[uUL])?R"(?P<mark>[^\s()\\"]{0,16})\((?:.*?\)(?P=mark)"|(?P<open>.*)))"""
# A number, by whether a quote may part its digits: it does from C++14 and C23 on, before
# them it begins a character literal.
_PARTED = r"""(?P<number>(?<![\w.$])\.?\d(?:[eEpP][+-]|'?[\w.$])*+)"""
_UNPARTED = r"""(?P<number>(?<![\w.$])\.?\d(?:[eEpP][+-]|[\w.$])*+)"""
_QUOTED = r"""|(?P<quoted>"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?)|"""
_ANGLE = r"""|(?P<angle><[^<>\n]*>)"""
# The pieces of a text, by whether it is C++ and whether a quote may part a number.
_PIECES = {
    (True, True): re.compile(_COMMENT + _RAW + _QUOTED + _PARTED + _ANGLE, re.DOTALL),
    (True, False): re.compile(_COMMENT + _RAW + _QUOTED + _UNPARTED + _ANGLE, re.DOTALL),
    (False, True): re.compile(_COMMENT + _QUOTED + _PARTED + _ANGLE, re.DOTALL),
    (False, False): re.compile(_COMMENT + _QUOTED + _UNPARTED + _ANGLE, re.DOTALL)}
# The end of a line after which "<...>" is a file name.
_BEFORE_A_NAME = re.compile(r"(?:^[ \t\f\v]*(?:#|%:)[ \t\f\v]*(?:include(?:_next)?|import|embed)|__has_(?:include(?:_next)?|embed)[ \t]*\()[ \t\f\v]*\Z")
_DIRECTIVE = re.compile(r"^[ \t\f\v\r]*+(?:#|%:)[ \t\f\v]*+(\w*+)(.*+)$")
_HAS_FILE = re.compile(r"__has_(?:include(?:_next)?|embed)\s*\(\s*(.*)")
_FILE_NAME = re.compile(r'"([^"]*+)"|<([^<>]*+)>')
# Two slashes, a host and a share, quoted or in angle brackets.
_NAMES_SHARE = re.compile(r'["<][ \t]*([\\/]{2}[^\\/\s"<>]+[\\/][^\\/\s"<>]*)')
# Two backslashes, a host and a share with no quote before them, as a macro's argument or
# value can hold them; looked for outside string and character literals (_without_literals).
_BARE_SHARE = re.compile(r'(?<![\\/:\w])(?:\\\\|\\/|/\\)[^\\/\s"<>(),#]+[\\/][^\\/\s"<>(),]*')
# A number, or a string or character literal; one that is not closed reaches to the end of the
# line. By whether a quote may part a number.
_STRING = r"""|"(?:\\.|[^"\\])*+"?|'(?:\\.|[^'\\])*+'?"""
_LITERAL = {True: re.compile(_PARTED + _STRING), False: re.compile(_UNPARTED + _STRING)}
# An argument or a bare value is taken for a file with an extension or a folder (_file_like).
_EXTENSION = re.compile(r"\.[A-Za-z][\w+]{0,7}$")
_NO_FILE_CHARACTER = re.compile(r"""[\s"'<>|?*]""")
_IDENTIFIER = re.compile(r"[A-Za-z_$][\w$]*")
_DEFINE = re.compile(r"([\w$]+)(?:\([^)]*\))?\s*(.*)")
_INCLUDE_WORDS = ("include", "include_next", "import", "embed")


def _code_lines(text: str, cpp: bool, parted: bool) -> Optional[list[str]]:
    """The logical lines of *text* as a compiler sees them: trigraphs replaced, continued
    lines joined, each comment a space. With *cpp* a raw string is one piece, and None
    when one has no end. *parted*: a quote may part a number."""
    text = re.sub(r"\?\?[=/'()!<>-]", lambda m: _TRIGRAPHS[m.group()], text.lstrip("\ufeff"))
    text = _LINE_SPLICE.sub("", text.replace("\r\n", "\n"))
    pieces = _PIECES[cpp, parted]
    done: list[str] = []
    line = ""
    at = 0
    while at < len(text):
        found = pieces.search(text, at)
        plain = text[at:found.start() if found else len(text)]
        *whole, line = (line + plain).split("\n")
        done += whole
        if found is None:
            break
        at = found.end()
        if found.groupdict().get("open") is not None:
            return None
        if found.lastgroup == "comment":
            line += " "
        elif found.lastgroup == "angle" and not _BEFORE_A_NAME.search(line):
            line += "<"
            at = found.start() + 1
        elif found.lastgroup == "raw":
            line += '""'
        else:
            line += found.group()
    return [*done, line]


def _file_like(text: str) -> bool:
    """Whether *text* can name a file: none of the characters a file name in a
    macro does not hold, and an extension or a folder."""
    if _NO_FILE_CHARACTER.search(text):
        return False
    return any(mark in text[:-1] for mark in "/\\") or bool(_EXTENSION.search(text))


def _without_literals(text: str, parted: bool) -> str:
    """*text*, one line, with a blank in place of each string and character literal. *parted*
    as for _code_lines."""
    return _LITERAL[parted].sub(lambda found: found.group("number") or " ", text)


def _handed_on(text: str, parted: bool) -> set[str]:
    """The file names that *text*, an include line or the value of a macro, can hand
    to an include: each name quoted or in angle brackets and each argument of a call. *parted*
    as for _code_lines."""
    found = {quoted or angled for quoted, angled in _FILE_NAME.findall(text)}
    for group in re.findall(r"\(([^()]*)\)", _without_literals(text, parted)):
        found.update(one for one in (part.strip() for part in group.split(",")) if one and not _NO_FILE_CHARACTER.search(one))
    return found


def _compile_macros(flags: list[str]) -> str:
    """The ``#define`` lines of the macros that the compiler *flags* define."""
    named = [flag[2:] for flag in flags if flag.startswith("-D") and len(flag) > 2]
    named += [flags[at + 1] for at, flag in enumerate(flags[:-1]) if flag == "-D"]
    return "".join(f"#define {one.replace('=', ' ', 1) if '=' in one else one + ' 1'}\n" for one in named)


def _included(text: str, cpp: bool, parted: bool = True) -> Optional[tuple[list[str], set[str], dict[str, tuple[set[str], set[str]]],
                                                    Optional[tuple[set[str], set[str]]]]]:
    """``(files, shares, defines, by_macro)``: the files *text* has a compiler open or look for, the
    network shares its directives name, as ``\\\\server\\share``, for each macro it defines the file
    names and the identifiers in its value, and, when an include in *text* is named by a macro, the
    identifiers on such lines and the file-like arguments there (else None). None when the files
    cannot be told from the text. *parted* as for _code_lines."""
    lines = _code_lines(text, cpp, parted)
    if lines is None:
        return None
    if any("_Pragma" in line for line in lines) and any("dependency" in line for line in lines):
        return None
    names: list[str] = []
    shares: set[str] = set()
    defines: dict[str, tuple[set[str], set[str]]] = {}
    by_macro: Optional[tuple[set[str], set[str]]] = None
    for line in lines:
        directive = _DIRECTIVE.match(line)
        if directive is None:
            continue
        word, rest = directive.group(1), directive.group(2).strip()
        here = {share_of(named) for named in _NAMES_SHARE.findall(rest)}
        if word == "define" or word in _INCLUDE_WORDS:
            here |= {share_of(named) for named in _BARE_SHARE.findall(_without_literals(rest, parted))}
        shares |= here
        if word == "define" and (defined := _DEFINE.match(rest)):
            name, value = defined.group(1), defined.group(2).strip()
            files, idents = defines.setdefault(name, (set(), set()))
            files.update(_handed_on(value, parted))
            if _file_like(value):
                files.add(value)
            idents.update(_IDENTIFIER.findall(_without_literals(value, parted)))
        if word in _INCLUDE_WORDS and rest and not _FILE_NAME.match(rest):
            by_macro = by_macro or (set(), set())
            by_macro[0].update(_IDENTIFIER.findall(rest))
            by_macro[1].update(_handed_on(rest, parted))
        asked = [rest] if word in _INCLUDE_WORDS else _HAS_FILE.findall(rest)
        if word == "pragma" and "dependency" in rest:
            asked = [rest.split("dependency", 1)[1].strip()]
        for one in asked:
            name = _FILE_NAME.match(one)
            if name is None:
                continue
            named = name.group(1) if name.group(1) is not None else name.group(2)
            if re.match(r"[ \t]*[\\/]{2}", named) and not here:
                return None
            names.append(named)
    return names, shares, defines, by_macro


def _shares_reached(texts: list[str], folder: Path, includes: list[Path], root: Path, cpp: bool,
                    allowed: frozenset = frozenset(), numbers: tuple[bool, ...] = (True, False)) -> Optional[set[str]]:
    """The network shares a compiler given one of *texts* in *folder* with the include folders
    *includes* would open a path on, as ``\\\\server\\share``: those named in a text or in a file
    it includes from these folders, and those such a file leads to as a link. A share in
    *allowed* (lower case) is followed and not returned. None when what is opened cannot be told.
    *numbers* are the values of *parted* (_code_lines) the standards of the compile stand for:
    what is opened by any of them counts."""
    pending = [(text, folder, parted) for text in texts for parted in numbers]
    seen: set[str] = set()
    found: set[str] = set()
    defines: dict[str, tuple[set[str], set[str]]] = {}
    named: set[str] = set()             # identifiers on the include lines a macro names
    arguments: set[str] = set()
    by_macro: set[Path] = set()         # folders of the files with such a line
    while pending:
        source, here, parted = pending.pop()
        said = _included(source, cpp, parted)
        if said is None:
            return None
        names, shares, more, macro = said
        found |= shares
        for name, (files, idents) in more.items():
            known = defines.setdefault(name, (set(), set()))
            known[0].update(files)
            known[1].update(idents)
        if macro:
            by_macro.add(here)
            named |= macro[0]
            arguments |= macro[1]
        targets = [(os.path.join(base, name), True) for name in names for base in (here, *includes)]
        if not pending and by_macro:
            # What a macro include names, through the macros it goes by, is looked for from every
            # file that includes by one.
            followed: set[str] = set()
            queue = list(named)
            while queue:
                if (name := queue.pop()) not in followed:
                    followed.add(name)
                    queue += defines.get(name, ((), ()))[1]
            files = arguments.union(*(defines[name][0] for name in followed if name in defines))
            targets += [(os.path.join(base, name), False) for name in files
                        if name and not re.match(r"[ \t]*[\\/]{2}", name) for base in (*by_macro, *includes)]
        for target, included in targets:
            if target in seen:
                continue
            seen.add(target)
            real, away = follow_links(target, str(root), allowed)
            if real is None:
                far = share_of(away or "")
                if far:
                    found.add(far)
                elif included:
                    return None
                continue
            try:
                if os.path.isfile(real):
                    text = Path(real).read_text(encoding="utf-8-sig", errors="replace")
                    pending += [(text, Path(real).parent, parted) for parted in numbers]
            except (OSError, ValueError) as e:
                # The compiler cannot read it either.
                logger.debug("version check: %s is not readable (%s)", real, e)
    return {share for share in found if share.lower() not in allowed}


# Asks about the shares that only an include names, during a tool call of a session: called
# with the file's name and the shares, it gives back those the check may open, in lower case.
_INCLUDES: contextvars.ContextVar[Optional[Callable[[str, list[str]], frozenset]]] = contextvars.ContextVar(
    "coder_include_asker", default=None)


@contextlib.contextmanager
def asking_includes(ask: Callable[[str, list[str]], frozenset]):
    """Let the version checks within the block ask with *ask* (_INCLUDES)."""
    token = _INCLUDES.set(ask)
    try:
        yield
    finally:
        _INCLUDES.reset(token)


def _c_family_note(language: str, path: Path, text: str,
                   ctx: LanguageContext, before: Optional[str] = None) -> Optional[str]:
    lang = ctx.language(language, path)
    version = lang.version if lang is not None else ""
    std = _std_flag(language, version)
    if std is None or not _newer(language, version):
        return None
    exe = next((e for e in (ctx.tool(language, name, path) for name in _COMPILERS[language])
                if e), None)
    if exe is None:
        return None
    folder = str(path.parent)
    extra = ["-I" + folder]
    entry = _load_compile_commands(ctx.cwd).get(os.path.normcase(os.path.realpath(path)))
    if entry is not None:
        extra += _entry_flags(entry, ctx.cwd)
    if os.name == "nt":
        # A macro the compile command defines can name a share for an include.
        defined = _compile_macros(extra)
        numbers = (True,) if language == "cpp" and version[:2] not in ("98", "03", "11") else (True, False)
        def reached(allowed: frozenset) -> Optional[set[str]]:
            return _shares_reached(
                [text, defined, *([before] if before else [])], path.parent,
                [Path(flag[len(prefix):]) for flag in extra
                 for prefix in ("-isystem", "-iquote", "-I") if flag.startswith(prefix)],
                ctx.cwd, language == "cpp", allowed, numbers)

        allowed = allowed_shares(str(path))
        shares, ask = reached(allowed), _INCLUDES.get()
        # What a file on a share that was just allowed includes is looked at too.
        while shares and ask and (more := ask(path.name, sorted(shares)) - allowed):
            allowed |= more
            shares = reached(allowed)
        if shares is None or shares:
            why = (f"an include in it, or in a file it includes, leads to another computer "
                   f"({', '.join(sorted(shares))}), and the compiler would open it" if shares else
                   "what it includes cannot be told from the text, and the compiler might open a "
                   "path on another computer")
            return f"[syntax check] {Path(exe).stem} was not run on {path.name}: {why}."
    lang_flag = "c++" if language == "cpp" else "c"

    def compile_for(standard: str, source: str = text) -> tuple[list[tuple[int, str]], bool]:
        code, out = _run([exe, "-x", lang_flag, f"-std={standard}", "-fsyntax-only",
                          "-fdiagnostics-color=never",
                          *extra, "-"], cwd=folder, stdin=source.encode("utf-8"))
        return _gcc_errors(out), code != 0 and bool(_STD_REJECTED.search(out)) and not _gcc_errors(out)

    try:
        mine, rejected = compile_for(std)
        if rejected or not mine:
            return None
        newest = None
        theirs: list[tuple[int, str]] = []
        for candidate in _NEWEST_STD[language]:
            theirs, rejected = compile_for(candidate)
            if not rejected:
                newest = candidate
                break
        only = new_errors([e for e in mine if e not in set(theirs)], text, before, lambda old: compile_for(std, old)[0])
    except (OSError, subprocess.TimeoutExpired) as e:
        _warn_once(exe, f"{exe} could not run ({e})")
        return None
    if newest is None or not only:
        return None
    name = Path(exe).stem
    shown = {"cpp": "C++", "c": "C"}[language] + (version if version else "")
    return _format(path, text, only, f"{name} -std={std}", shown, f"-std={newest}")


def _format(path: Path, text: str, errors: list[tuple[int, str]], command: str,
            project: str, newer: str) -> str:
    lines = text.split("\n")
    parts = []
    for line, msg in errors[:_NOTE_ERRORS]:
        shown = lines[line - 1].strip() if 1 <= line <= len(lines) else ""
        shown = shown if len(shown) <= 100 else shown[:97] + "..."
        parts.append(f"line {line}: {msg} (`{shown}`)")
    return (f"[syntax check] {command} reports in {path.name}: " + "; ".join(parts)
            + f". {newer} accepts this, so it is syntax newer than the project's "
            f"{project}: use what {project} allows, or leave it as it is if "
            "the project builds with a newer one.")


def version_note(language: str, path: Path, text: str,
                 ctx: Optional[LanguageContext], before: Optional[str] = None) -> Optional[str]:
    """The note for a Java (*language* ``java``), C or C++ file whose text only
    the project's own release or standard rejects; None when it passes or *before* had the same errors, when
    the version, the compiler or a newer release to compare with is not
    available, or in a restricted session. Never raises."""
    if ctx is None or ctx.restricted or language not in ("java", "c", "cpp"):
        return None
    try:
        if language == "java":
            return _java_note(path, text, ctx, before)
        return _c_family_note(language, path, text, ctx, before)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("version check of %s failed: %s", path.name, e)
        return None
