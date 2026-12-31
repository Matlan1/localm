# SPDX-License-Identifier: AGPL-3.0-or-later
"""Languages only some parts of the coder know. None is a language of a
project yet, and none can be set."""

import re

from .spec import CLASS_LIKE, FUN_KEYWORD, IDENT, Language, Lexer, left_out

_NOT_YET = "not known yet"
_EMPTY = {"project_files": _NOT_YET, "version_program": _NOT_YET}
_NO_TOOLS = {**_EMPTY, "test_tools": _NOT_YET}


def _none_in(endings: tuple, *uses: str) -> dict:
    return left_out(endings, "counted", "file", *uses)


SWIFT = Language(
    name="swift", shown="Swift", endings=(".swift",), partly=True,
    not_in=_none_in((".swift",), "reminded"),
    grammar="swift",
    lexer=Lexer(nested_comments=True, triple=True, bail=re.compile(r"(?<!#)#+\"")),
    outline=(("class", CLASS_LIKE), ("function", FUN_KEYWORD)),
    without=_NO_TOOLS,
)

SCALA = Language(
    name="scala", shown="Scala", endings=(".scala",), partly=True,
    not_in=_none_in((".scala",), "text", "cut_off", "reminded"),
    grammar="scala",
    outline=(("class", rf"^(\s*)(?:(?:abstract|final|sealed|implicit|case|open|private|protected)\s+)*(?:class|trait|object|enum)\s+({IDENT})"),
             ("function", rf"^(\s*)(?:(?:override|final|private|protected|implicit|inline)\s+)*def\s+({IDENT})")),
    without={**_NO_TOOLS, "lexer": _NOT_YET},
)

LUA = Language(
    name="lua", shown="Lua", endings=(".lua",), partly=True,
    not_in=_none_in((".lua",), "syntax", "cut_off", "reminded"),
    outline=(("function", rf"^(\s*)(?:local\s+)?function\s+({IDENT}(?:[.:]{IDENT})*)"),),
    without={**_NO_TOOLS, "grammar": _NOT_YET, "lexer": _NOT_YET},
)

_SHELL_FILES = (".sh", ".bash")
SHELL = Language(
    name="shell", shown="Shell", endings=_SHELL_FILES, partly=True,
    started_by={"sh": ".sh", "dash": ".sh", "ksh": ".sh", "bash": ".bash"},
    not_in=_none_in(_SHELL_FILES, "syntax", "cut_off", "reminded"),
    outline=(("function", rf"^(\s*)function\s+({IDENT})"),
             ("function", rf"^(\s*)({IDENT})\s*\(\)\s*\{{?")),
    without={**_NO_TOOLS, "grammar": _NOT_YET,
             "lexer": "the cut-off check has a scanner of its own for shell"},
)

LANGUAGES = (SWIFT, SCALA, LUA, SHELL)
