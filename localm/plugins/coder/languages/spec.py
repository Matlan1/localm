# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shape of a language's entry, and the pattern pieces entries share."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional

# What the coder does with a file by its ending:
#   counted   counted to order the languages of a mixed project
#   file      known as a file of its language
#   text      read by grep without a look for binary data first
#   syntax    checked with the language's grammar after an edit
#   cut_off   scanned for a text that stops in the middle
#   reminded  the model is asked to test it after a change; where test files are known, those that cover it run before "done"
#   lint      given to the project's linters
USES = ("counted", "file", "text", "syntax", "cut_off", "reminded", "lint")
NO_TESTS = ("lint",)


def left_out(endings: tuple[str, ...], *uses: str) -> dict[str, tuple[str, ...]]:
    """A ``Language.not_in`` in which each of *uses* leaves out *endings*."""
    return dict.fromkeys(uses, endings)


@dataclass(frozen=True)
class Lexer:
    """How the cut-off check reads comments, strings and brackets.

    ``squote`` is ``char``, ``string`` or ``none``; ``backtick`` is ``raw``,
    ``template`` or "" (no such string). A text ``bail`` matches is not read."""
    line_comments: tuple = ("//",)
    comment_needs_space: bool = False
    nested_comments: bool = False
    squote: str = "char"
    backtick: str = ""
    triple: bool = False
    preproc: bool = False
    regex: bool = False
    jsx: bool = False
    bail: Optional[re.Pattern] = None


@dataclass(frozen=True)
class TestTool:
    """One program that runs tests.

    ``name`` is the kind it is asked for by, ``runner`` how its plan and its
    output are called where that differs. ``programs`` maps the file name of a
    program that starts it to the one shown. ``asks`` says how a command shows
    that it runs tests: ``name`` by the program alone, ``word`` by a first word
    ``test``, ``own`` by a rule of its own in ``testresults.py``. ``labels``
    matches the start of the names its runs carry, ``covers`` holds the endings
    of the code such a run tests. ``project_files`` show that a folder uses it,
    ``module_files`` that a folder below is a part of the same build. ``hint``
    tells the model how to pick one test. ``by_class`` holds the option that picks test classes: the text before them,
    for each one and between two. With the options ``offline`` and the variables ``offline_env`` it downloads nothing;
    with ``names_tests`` its output names each test, or holds the lines of the tests alone;
    with ``hides_passed`` it does not say which tests passed. ``picks`` matches an option that
    limits a run, ``value_options`` are those whose next word is a value, None
    when the tool takes no test's name as a bare word. ``without`` gives the
    reason for each point the entry leaves empty."""
    __test__ = False
    name: str
    labels: str
    covers: tuple[str, ...]
    runner: str = ""
    programs: Mapping[str, str] = field(default_factory=dict)
    asks: str = ""
    project_files: tuple[str, ...] = ()
    module_files: tuple[str, ...] = ()
    hint: str = ""
    by_class: tuple[str, ...] = ()
    offline: tuple[str, ...] = ()
    offline_env: tuple[tuple[str, str], ...] = ()
    names_tests: str = ""
    hides_passed: bool = False
    picks: str = ""
    value_options: Optional[frozenset[str]] = None
    without: Mapping[str, str] = field(default_factory=dict)

    @property
    def called(self) -> str:
        """How its plan and its output are called."""
        return self.runner or self.name


@dataclass(frozen=True)
class Linter:
    """One linter. A project uses it when one of its *files* is there, a file
    has the section named in *sections*, or a JSON file the key named in *keys*.
    ``family`` is the test family (``Language.test_family``) whose files it
    reads."""
    name: str
    family: str
    files: tuple[str, ...]
    sections: Mapping[str, str] = field(default_factory=dict)
    keys: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Language:
    """One programming language.

    ``endings`` are lowercase. ``not_in`` maps a use (:data:`USES`) to the
    endings that use leaves out. ``grammars`` maps an ending to its tree-sitter
    grammar where that is not ``grammar``; ``grammar_shown`` names each grammar
    in a note, ``shown`` when absent. ``project_files`` make a folder a project
    of the language, ``helping_files`` only refine one, ``project_endings`` do
    the first by ending. ``module_of`` maps a build file of a module to the
    files that mark its build's root. ``version_program`` is the arguments and
    the pattern that read an installed program's version. ``outline`` holds
    ``(kind, pattern)`` pairs: group 1 is the indentation, group 2 the name.
    ``folders`` hold
    installed packages or build output. ``test_family`` groups the languages
    one test runner takes. ``test_files`` matches the path of a test file, ``test_inside`` the text of any other file
    that holds tests and ``test_part`` where they begin in it, ``test_mark`` what stands before each test, ``no_code`` what is or starts a comment,
    or a text that is not in double quotes,
    ``asserts`` a line that asserts something, ``switches_off`` one that switches a test off. ``test_tools`` names those that run its tests
    (:class:`TestTool`), the one asked first in front. ``partly`` marks a language only some parts of the
    coder know: it is no language of a project and cannot be set.
    ``only_changes`` is True when the grammar does not know all of the language: a file without a text before its edit gets no
    note. ``without`` gives the reason for each point the entry leaves empty."""
    name: str
    shown: str
    endings: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    not_in: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    grammar: str = ""
    grammars: Mapping[str, str] = field(default_factory=dict)
    grammar_shown: Mapping[str, str] = field(default_factory=dict)
    lexer: Optional[Lexer] = None
    lexers: Mapping[str, Lexer] = field(default_factory=dict)
    project_files: tuple[str, ...] = ()
    project_endings: tuple[str, ...] = ()
    helping_files: tuple[str, ...] = ()
    module_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    version_program: Optional[tuple[tuple[str, ...], str]] = None
    outline: tuple[tuple[str, str], ...] = ()
    folders: tuple[str, ...] = ()
    test_family: str = ""
    test_files: str = ""
    test_inside: str = ""
    test_part: str = ""
    test_mark: str = ""
    no_code: str = r"//[^\n]*|/\*"
    asserts: str = ""
    switches_off: str = ""
    test_tools: tuple[str, ...] = ()
    partly: bool = False
    only_changes: bool = False
    without: Mapping[str, str] = field(default_factory=dict)

    def used_in(self, use: str) -> tuple[str, ...]:
        """The endings *use* knows, in the entry's order."""
        left_out = self.not_in.get(use, ())
        return tuple(e for e in self.endings if e not in left_out)


# --- pattern pieces ---------------------------------------------------------

DENO_FILES = ("deno.json", "deno.jsonc")
# A block that never runs, in the languages with braces.
NEVER = r"|^\s*if\b[\s(]*(?:false|0)\s*[){]"

IDENT = r"[A-Za-z_$][\w$]*"

# Keywords that open a statement; a line starting with one is never a declaration.
STATEMENT_START = (r"\s*(?:return|throw|new|else|if|for|foreach|while|switch|case|catch|"
                   r"do|try|yield|await|assert|break|continue|goto|delete|using)\b")

MODIFIERS = (r"(?:(?:public|private|protected|internal|static|final|abstract|sealed|"
             r"partial|open|data|override|virtual|synchronized|native|suspend|async|"
             r"extern|readonly|unsafe)\s+)*")
CLASS_LIKE = rf"^(\s*){MODIFIERS}(?:class|interface|enum|record|struct|object|protocol|extension)\s+({IDENT})"
# A return type, optionally generic (bounded) and/or an array or nullable.
RETURN_TYPE = r"[\w.]+(?:<[^()]{0,80}>)?(?:\[\])*\??"
TYPED_METHOD = (rf"^(\s*)(?!{STATEMENT_START}){MODIFIERS}{RETURN_TYPE}\s+({IDENT})\s*\([^;]*$")
FUN_KEYWORD = rf"^(\s*){MODIFIERS}(?:fun|func)\s+(?:<[^>]*>\s*)?({IDENT})"
