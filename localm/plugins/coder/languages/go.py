# SPDX-License-Identifier: AGPL-3.0-or-later
"""Go."""

from .spec import IDENT, NEVER, NO_TESTS, Language, Lexer, left_out

GO = Language(
    name="go", shown="Go", endings=(".go",), aliases=("golang",),
    not_in=left_out((".go",), *NO_TESTS),
    grammar="go", lexer=Lexer(backtick="raw"),
    project_files=("go.mod",),
    version_program=(("version",), r"go version go(\d+\.\d+(?:\.\d+)?)"),
    outline=(("type", rf"^(\s*)type\s+({IDENT})\s+(?:struct|interface)\b"),
             ("function", rf"^(\s*)func\s+(?:\([^)]*\)\s*)?({IDENT})")),
    test_tools=("go",),
    test_family="go", test_files=r"_test\.go$",
    asserts=(r"\.(?:Error|Fatal)f?\((?!\))|\.Fail(?:Now)?\(|\b(?:assert|require)\.\w+\(|\bExpect\("
             r"|^\s*(?:\} else )?if\b.*(?:[=!<>]=|[<>!])"),
    switches_off=r"(?:\b(?:t|tb|b|f)|\.T\(\))\.Skip(?:f|Now)?\(|^//go:build ignore" + NEVER,
)

LANGUAGES = (GO,)
