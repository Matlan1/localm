# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shape of a language's entry, and the pattern pieces entries share."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

# What the coder does with a file by its ending:
#   counted   counted to order the languages of a mixed project
#   file      known as a file of its language
#   text      read by grep without a look for binary data first
#   syntax    checked with the language's grammar after an edit
#   cut_off   scanned for a text that stops in the middle
#   reminded  the model is asked to test it after a change; where test files are known, those that cover it run before "done"
USES = ("counted", "file", "text", "syntax", "cut_off", "reminded", "covered")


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
    ``module_files`` that a folder below is a part of the same build. ``by_name``
    maps each runner it starts to the function (``testpicks.py``) that turns the names of tests, as this runner prints them,
    into its arguments. With the options ``offline`` and the variables ``offline_env`` it downloads nothing;
    with ``names_tests`` its output names each test, or holds the lines of the tests alone;
    with ``hides_passed`` it does not say which tests passed; one that ``counts`` ends every run in which a test ran with its numbers. One started ``by_path`` is given
    the test file or folder to run. ``runs`` matches the test files it runs where another tool runs the other ones of the language. The files ``puts_back`` in the folder of a run hold afterwards what they held before. With ``only_runs`` no tool tests the other files of its endings, so a run of any tool takes these in. ``picks`` matches an option that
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
    by_name: Mapping[str, Callable[[list[str]], list[str]]] = field(default_factory=dict)
    offline: tuple[str, ...] = ()
    offline_env: tuple[tuple[str, str], ...] = ()
    names_tests: str = ""
    hides_passed: bool = False
    counts: bool = False
    by_path: bool = False
    runs: str = ""
    only_runs: bool = False
    puts_back: tuple[str, ...] = ()
    picks: str = ""
    value_options: Optional[frozenset[str]] = None
    without: Mapping[str, str] = field(default_factory=dict)

    @property
    def called(self) -> str:
        """How its plan and its output are called."""
        return self.runner or self.name


# How linters report a problem: with the file on the same line, or on lines below the name of the file.
PLACED = (r"^[ \t]*(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+):(?P<line>\d+):\d+[: -]++(?!\W*note: )(?P<rest>\S.*)$",
          r"^[ \t]+(?P<line>\d+):\d+[ \t]+(?P<rest>(?:error|warning)[ \t].+)$")


@dataclass(frozen=True)
class Linter:
    """One linter or formatter. ``name`` is its fixed id. ``languages`` are those whose files it reads. A project uses it
    when one of its *files* is there, a file has the section named in *sections*, a JSON file the key named in *keys*,
    or the text of a file matches its pattern in *says*. These files and *reads*, in the folder of a changed file or
    above, are its settings.

    ``start`` is what starts it, with *args* behind: ``python`` (a module of the project's Python), ``ruff``, ``node``
    (from node_modules), ``vendor`` (by php, from what Composer installed), ``gem`` (by ruby, from the Gemfile when it names it),
    ``gradle``, ``maven``, else a program on PATH. The ``{words}`` in *args* are filled in. ``over``
    is what it is given: the ``files``, ``each`` in a run of its own, their ``folders``, or nothing (``project``). With
    ``formats`` it prints the file from its input as it should be. *args* and ``env`` keep it from changing a file and
    from downloading. It is not started when its settings make it do so all the same: when they match one of ``unless``,
    each with the reason, or set one of ``reports``, the keys and elements that name a file it writes, to a place outside
    of the build folders.

    ``finding`` holds the patterns of a problem; one with a group ``mild`` counts only where the settings match
    ``strict``. Exit code 0 means that there is none, unless it ``warns``. After a line ``idle`` matches nothing counts as
    checked, unless its group ``own`` stands in the settings; after one ``stops`` matches only the problems do.
    ``skips`` matches a line about a file it leaves out. ``instead`` gives a reason to say in place of a line of the program
    that it matches, with which nothing was checked.

    A file without a problem is clean when the program shows that it looked at it: the lines ``count`` matches add up to
    the number of files, or ``names`` matches the file in the output, in a ``record`` the program writes into its build
    folder, or, for each unit of Rust in a line that ``units`` matches, as its first file or in the list beside it. An
    entry with neither does not say which files it looks at.

    ``compiles`` marks a compile check: ``types`` looks at types, ``build`` builds the code. An exit code 0 says that all of
    it was looked at. A problem counts in a changed file and, with ``types``, in a file that imports one, with ``build`` in
    a file that uses a name whose declaration changed.

    A program with ``gets`` sees only the environment variables named there, and ``env``.

    ``puts_back`` names the files the program writes by itself, each with ``*`` for any run of characters: they are put
    back the way they were.

    ``code`` says whether it runs code of the project: ``always``, ``never``, or ``inside`` when the program lies in the
    project. ``builds`` is set when it runs through the build of the project."""
    name: str
    languages: tuple[str, ...]
    start: str
    args: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    sections: Mapping[str, str] = field(default_factory=dict)
    keys: Mapping[str, str] = field(default_factory=dict)
    says: Mapping[str, str] = field(default_factory=dict)
    reads: tuple[str, ...] = ()
    over: str = "files"
    formats: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    gets: tuple[str, ...] = ()
    unless: tuple[tuple[str, str], ...] = ()
    reports: tuple[str, ...] = ()
    finding: tuple[str, ...] = PLACED
    strict: str = ""
    warns: bool = False
    idle: str = ""
    stops: str = ""
    skips: str = ""
    instead: tuple[tuple[str, str], ...] = ()
    count: str = ""
    names: str = ""
    record: tuple[str, ...] = ()
    units: str = ""
    code: str = "always"
    builds: bool = False
    compiles: str = ""
    puts_back: tuple[str, ...] = ()


@dataclass(frozen=True)
class Language:
    """One programming language.

    ``endings`` are lowercase. ``not_in`` maps a use (:data:`USES`) to the
    endings that use leaves out. ``grammars`` maps an ending to its tree-sitter
    grammar where that is not ``grammar``, "" for an ending no grammar reads; ``grammar_shown`` names each grammar
    in a note, ``shown`` when absent. ``project_files`` make a folder a project
    of the language, ``helping_files`` only refine one, ``project_endings`` do
    the first by ending. ``part_with`` maps one of these to the folders of which one has to lie beside it before a folder below
    another project is a part of its own. ``module_of`` maps a build file of a module to the
    files that mark its build's root. ``version_program`` is the arguments and
    the pattern that read an installed program's version, ``program_is`` what that program is called. ``outline`` holds
    ``(kind, pattern)`` pairs: group 1 is the indentation, group 2 the name.
    ``names`` maps the name of a file, or a pattern of it, whatever its capitals, to the ending it is treated by, ``started_by``
    the program in the first line of a script without an ending. ``folders`` hold
    installed packages or build output. ``test_family`` groups the languages
    one test runner takes. ``test_files`` matches the path of a test file, ``test_inside`` the text of any other file
    that holds tests, ``asserts`` a line that asserts something, ``switches_off`` one that switches a test off. ``test_tools`` names those that run its tests
    (:class:`TestTool`), the one asked first in front. ``partly`` marks a language only some parts of the
    coder know: it is no language of a project and cannot be set.
    ``tests_in`` says where its tests are, for the model.
    ``beside`` is set for a language no project file names: beside another language it counts from that many of its files on.
    ``only_changes`` is True when the grammar does not know all of the language: a file without a text before its edit gets no
    note. ``without`` gives the reason for each point the entry leaves empty."""
    name: str
    shown: str
    endings: tuple[str, ...]
    names: Mapping[str, str] = field(default_factory=dict)
    started_by: Mapping[str, str] = field(default_factory=dict)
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
    part_with: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    module_of: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    version_program: Optional[tuple[tuple[str, ...], str]] = None
    program_is: str = "compiler"
    outline: tuple[tuple[str, str], ...] = ()
    folders: tuple[str, ...] = ()
    test_family: str = ""
    test_files: str = ""
    test_inside: str = ""
    asserts: str = ""
    switches_off: str = ""
    test_tools: tuple[str, ...] = ()
    partly: bool = False
    beside: int = 0
    only_changes: bool = False
    without: Mapping[str, str] = field(default_factory=dict)
    tests_in: str = ""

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
TYPED_METHOD = (rf"^(\s*+)(?!{STATEMENT_START}){MODIFIERS}{RETURN_TYPE}\s+({IDENT})\s*\([^;]*$")
FUN_KEYWORD = rf"^(\s*){MODIFIERS}(?:fun|func)\s+(?:<[^>]*>\s*)?({IDENT})"
