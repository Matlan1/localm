# SPDX-License-Identifier: AGPL-3.0-or-later
"""The programming languages the coder knows, one entry each.

The coder reads a language's endings, project files, version program, grammar,
declaration patterns and folders from its entry, and what it knows about the
programs that test and check code from ``testtools.py`` and ``linters.py``. The
package imports nothing else from localm.
"""

from __future__ import annotations

import os
import re
from fnmatch import fnmatchcase
from typing import Optional, Union

from . import c_family, dotnet, go, javascript, jvm, partly, php, powershell, python, ruby, rust, shell
from .linters import LINTERS, WRITTEN_BY_CLANG
from .spec import DENO_FILES, USES, Language, Lexer, Linter, TestTool
from .testtools import STARTED

__all__ = ["ALL", "DENO_FILES", "KNOWN", "LINTERS", "STARTED", "TEST_TOOLS", "USES", "WRITTEN_BY_CLANG", "Language", "Lexer",
           "Linter", "TestTool", "aliases", "build_files", "by_ending",
           "ending_of", "endings", "folders", "grammar_names", "grammars", "helping_files", "holds_packages", "lexers", "module_roots",
           "of_ending", "of_file", "part_with", "program_of", "test_family", "tools_of"]

# Every entry.
ALL: tuple[Language, ...] = (
    *python.LANGUAGES, *jvm.LANGUAGES, *c_family.LANGUAGES, *dotnet.LANGUAGES,
    *javascript.LANGUAGES, *go.LANGUAGES, *rust.LANGUAGES,
    *php.LANGUAGES, *ruby.LANGUAGES, *shell.LANGUAGES, *powershell.LANGUAGES, *partly.LANGUAGES)
_BY_ENDING = {ending: lang for lang in ALL for ending in lang.endings}
_BY_NAME = {name.lower(): ending for lang in ALL for name, ending in lang.names.items()}
_BY_PROGRAM = {program: ending for lang in ALL for program, ending in lang.started_by.items()}
# The languages a project can have.
KNOWN: tuple[Language, ...] = tuple(lang for lang in ALL if not lang.partly)
# Every program that runs tests.
TEST_TOOLS: tuple[TestTool, ...] = STARTED

# Folders of version control, editors and build output, on top of each language's own.
_COMMON_FOLDERS = (".git", ".hg", ".svn", "dist", "build", ".dist", ".idea", ".vscode")
_FOLDERS_LEFT_OUT = {
    "map": (),
    # Searched for test files and for files a run may have changed.
    "session_tests": (".hg", ".svn", ".ruff_cache", ".next", ".nuxt", ".dist", ".env", ".eggs",
                      "*.egg-info", ".idea", ".vscode"),
    # Hidden folders are skipped by that search itself.
    "python_files": (*(f for f in _COMMON_FOLDERS if f.startswith(".")), ".mypy_cache",
                     ".ruff_cache", ".pytest_cache", ".venv", ".env", ".tox", ".eggs",
                     "*.egg-info", ".next", ".nuxt"),
}


def by_ending(use: str) -> dict[str, str]:
    """Ending -> language name for every ending *use* (``spec.USES``) knows."""
    if use not in USES:
        raise ValueError(f"unknown use {use!r}")
    return {ending: lang.name for lang in ALL for ending in lang.used_in(use)}


def of_ending() -> dict[str, str]:
    """Ending -> language name for every ending of every entry."""
    return {ending: lang.name for lang in ALL for ending in lang.endings}


def program_of(text: str) -> str:
    """The program that the first line of the script *text* names (``bash`` for ``#!/usr/bin/env bash``), "" without such a line."""
    line = text[:500].removeprefix("\ufeff").partition("\n")[0]
    words = line[2:].split() if line.startswith("#!") else []
    if words and words[0].rpartition("/")[2] == "env":
        words = [word for word in words[1:] if not word.startswith("-") and "=" not in word]
    return words[0].rpartition("/")[2] if words else ""


def ending_of(path: str, text: str = "") -> str:
    """The lowercase ending by which the file *path* is treated: its own; for a file without one, or with one no language has,
    that of its name (``Rakefile``); for one without an ending that of the program in the first line of its *text*. "" when none is known."""
    name = path.replace("\\", "/").rpartition("/")[2].lower()
    ending = os.path.splitext(name)[1].removesuffix(".")
    if ending in _BY_ENDING:
        return ending
    named = next((_BY_NAME[pattern] for pattern in _BY_NAME if fnmatchcase(name, pattern)), "")
    return named or ending or _BY_PROGRAM.get(re.sub(r"(?<![-.\d])[-.\d]+$", "", program_of(text)), "")


def of_file(path: str) -> Optional[Language]:
    """The language of the file *path* by its ending."""
    return _BY_ENDING.get("." + path.rpartition(".")[2].lower())


def test_family(path: str) -> str:
    """The test family of *path* (relative to the project) when it is named like a test file, else ""."""
    lang = of_file(path)
    return lang.test_family if lang and lang.test_files and re.search(lang.test_files, path.replace("\\", "/")) else ""


def endings(use: str, family: str = "") -> tuple[str, ...]:
    """The endings *use* knows, only those of one test family with *family*."""
    return tuple(e for lang in ALL if not family or lang.test_family == family
                 for e in lang.used_in(use))


def aliases() -> dict[str, str]:
    """Other name -> canonical name of every language a project can have."""
    return {alias: lang.name for lang in KNOWN for alias in lang.aliases}


def build_files() -> tuple[frozenset[str], tuple[str, ...]]:
    """The names and the endings of the files that show a project's languages."""
    return (frozenset(f for lang in ALL for f in (*lang.project_files, *lang.helping_files)),
            tuple(dict.fromkeys(e for lang in ALL for e in lang.project_endings)))


def helping_files() -> frozenset[str]:
    """Build files that refine a project's languages and make no project."""
    return frozenset(f for lang in ALL for f in lang.helping_files)


def part_with() -> dict[str, tuple[str, ...]]:
    """The name or the ending of a build file -> the folders of which one has to be beside it for its folder, below another, to
    be a part of the project of its own."""
    return {name: beside for lang in ALL for name, beside in lang.part_with.items()}


def holds_packages(folder: Union[str, os.PathLike]) -> bool:
    """Whether Composer or Bundler installed packages into *folder*: ``vendor`` with an ``autoload.php``, or ``vendor/bundle``."""
    above, name = os.path.split(os.fspath(folder))
    return name == "vendor" and os.path.isfile(os.path.join(folder, "autoload.php")) or name == "bundle" and os.path.basename(above) == "vendor"


def module_roots() -> dict[str, tuple[str, ...]]:
    """Build file of a module -> the files that mark its build's root."""
    return {name: roots for lang in ALL for name, roots in lang.module_of.items()}


def grammars(use: str = "") -> dict[str, tuple[str, str]]:
    """Ending -> (tree-sitter grammar, language name), only the endings *use* knows with it."""
    return {e: (grammar, lang.name) for lang in ALL if lang.grammar for e in (lang.used_in(use) if use else lang.endings)
            if (grammar := lang.grammars.get(e, lang.grammar))}


def grammar_names() -> dict[str, str]:
    """Tree-sitter grammar -> how a note calls it."""
    return {g: lang.grammar_shown.get(g, lang.shown)
            for lang in ALL for g in (lang.grammar, *lang.grammars.values()) if g}


def lexers() -> dict[str, Lexer]:
    """Ending -> how the cut-off check reads it."""
    return {e: lexer for lang in ALL for e in lang.used_in("cut_off")
            if (lexer := lang.lexers.get(e, lang.lexer)) is not None}


def folders(use: str = "map", *more: str) -> frozenset[str]:
    """The folders the search *use* skips: those of version control, editors,
    installed packages and build output, less what that search leaves out,
    plus *more*."""
    left_out = _FOLDERS_LEFT_OUT[use]
    return frozenset(f for f in (*_COMMON_FOLDERS, *(f for lang in ALL for f in lang.folders))
                     if f not in left_out) | frozenset(more)


def tools_of(language: str) -> tuple[str, ...]:
    """The names of the test tools of a language a project can have, the one
    asked first in front; empty for any other."""
    return next((lang.test_tools for lang in KNOWN if lang.name == language), ())
