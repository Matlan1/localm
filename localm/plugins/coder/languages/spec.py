# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shape of a language's entry, and the pattern pieces entries share."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Optional

# What the coder does with a file by its ending:
#   counted   counted to order the languages of a mixed project
#   file      known as a file of its language
#   map       listed with its symbols in the project map
#   outline   shown by outline_file
#   syntax    read by the language's grammar after an edit
#   cut_off   scanned for a text that stops in the middle
#   reminded  the model is asked to test it after a change
#   tests     its covering tests are looked up and run before "done"
#   lint      given to the project's linters
#   named     a changed test file with it is named to the person
USES = ("counted", "file", "map", "outline", "syntax", "cut_off", "reminded", "tests", "lint",
        "named")
NO_TESTS = ("tests", "lint", "named")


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
    ``definition_line`` matches a line that defines something. ``folders`` hold
    installed packages or build output. ``test_family`` groups the languages
    one test runner takes. ``partly`` marks a language only some parts of the
    coder know: it is no language of a project and cannot be set.
    ``without`` gives the reason for each point the entry leaves empty."""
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
    definition_line: str = ""
    folders: tuple[str, ...] = ()
    test_family: str = ""
    partly: bool = False
    without: Mapping[str, str] = field(default_factory=dict)

    def used_in(self, use: str) -> tuple[str, ...]:
        """The endings *use* knows, in the entry's order."""
        left_out = self.not_in.get(use, ())
        return tuple(e for e in self.endings if e not in left_out)


# --- pattern pieces ---------------------------------------------------------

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
