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


PHP = Language(
    name="php", shown="PHP", endings=(".php",), started_by={"php": ".php"}, not_in=_none_in((".php",)), partly=True,
    grammar="php",
    lexer=Lexer(line_comments=("//", "#"), squote="string", bail=re.compile(r"\?>|<<<")),
    outline=(("class", rf"^(\s*)(?:(?:abstract|final)\s+)?(?:class|interface|trait|enum)\s+({IDENT})"),
             ("function", rf"^(\s*)(?:(?:public|private|protected|static|final|abstract)\s+)*function\s+&?({IDENT})")),
    test_tools=("pest", "phpunit", "composer"), without=_EMPTY,
)

_RUBY_FILES = (".rb", ".rake", ".gemspec")
# Files of Ruby that set something up, by their names.
_RUBY_NAMES = ("Rakefile", "Gemfile", "Guardfile", "Capfile", "Vagrantfile", "Podfile", "Fastfile", "Brewfile", "Berksfile",
               "Thorfile", "Dangerfile", "Puppetfile")
RUBY = Language(
    name="ruby", shown="Ruby", endings=_RUBY_FILES, partly=True,
    names=dict.fromkeys(_RUBY_NAMES, ".rake"), started_by={"ruby": ".rb", "jruby": ".rb"},
    not_in={**_none_in(_RUBY_FILES, "cut_off"),
            **dict.fromkeys(("text", "reminded"), (".rake", ".gemspec"))},
    grammar="ruby",
    outline=(("class", rf"^(\s*)(?:class|module)\s+({IDENT}(?:::{IDENT})*)"),
             ("function", rf"^(\s*)def\s+(?:self\.)?({IDENT}[?!=]?)")),
    test_tools=("rspec", "minitest"), without={**_EMPTY, "lexer": _NOT_YET},
)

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

LANGUAGES = (PHP, RUBY, SWIFT, SCALA, LUA, SHELL)
