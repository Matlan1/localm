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

import difflib
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm.config import user_command_env
from localm.debuglog import logger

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


_MAPPED_MAX = 4000        # lines in the middle of an edit that are compared one by one


def line_map(old: list[str], new: list[str]) -> dict[int, int]:
    """For each line of *new* that *old* has too, at a place that fits: its index in *new* and that in *old*."""
    start, end = 0, 0
    least = min(len(old), len(new))
    while start < least and old[start] == new[start]:
        start += 1
    while end < least - start and old[-1 - end] == new[-1 - end]:
        end += 1
    same = {row: row for row in range(start)} | {len(new) - n: len(old) - n for n in range(1, end + 1)}
    was, now = old[start:len(old) - end], new[start:len(new) - end]
    if was and now and len(was) + len(now) <= _MAPPED_MAX:
        for block in difflib.SequenceMatcher(None, was, now).get_matching_blocks():
            same.update({start + block.b + n: start + block.a + n for n in range(block.size)})
    return same


def new_errors(errors: Iterable[tuple[int, str]], text: str, before: Optional[str],
               look: Callable[[str], Iterable[tuple[int, str]]]) -> list[tuple[int, str]]:
    """The *errors* of *text*, ``(line, message)`` pairs, without those that *before* had too, as *look* gives them: the
    same message at the same text of a line or, for what is left, at the end. All for a new or empty file."""
    errors = list(errors)
    if not errors or not before or not before.strip():
        return errors

    def read(found: Iterable[tuple[int, str]], source: str) -> list[tuple[str, str, bool]]:
        lines = source.rstrip().split("\n")
        return [(message, lines[min(line, len(lines)) - 1].strip(), line >= len(lines)) for line, message in found]
    had, new = read(look(before), before), []
    for error, (message, shown, last) in zip(errors, read(errors, text), strict=True):
        same = next((one for one in had if one[:2] == (message, shown)), None)
        if same:
            had.remove(same)
        else:
            new.append((error, message, last))
    return [error for error, message, last in new if not (last and any(one[::2] == (message, True) for one in had))]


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
        try:
            for entry in json.loads(cc.read_text(encoding="utf-8")):
                file = Path(entry.get("directory", str(folder))) / entry.get("file", "")
                entries[os.path.normcase(os.path.realpath(file))] = entry
        except (OSError, ValueError, TypeError, AttributeError, RecursionError) as e:
            logger.debug("version check: %s is not readable (%s)", cc, e)
            entries = {}
        with _cache_lock:
            _compile_commands[str(cc)] = (st.st_mtime, entries)
        return entries
    return {}


def _entry_flags(entry: dict) -> list[str]:
    """The include paths and macro definitions of a compile command, the only
    flags of it that are used."""
    args = entry.get("arguments")
    if not isinstance(args, list):
        try:
            args = shlex.split(str(entry.get("command", "")), posix=os.name != "nt")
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
                if folder.startswith(("\\\\", "//")):
                    break
                full = folder if os.path.isabs(folder) else str(base / folder)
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
        extra += _entry_flags(entry)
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
