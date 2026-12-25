# SPDX-License-Identifier: AGPL-3.0-or-later
"""C and C++. ``.h`` is C here; ``langdetect`` decides by the project."""

import re

from .spec import IDENT, NO_TESTS, STATEMENT_START, Language, Lexer, left_out

_LEXER = Lexer(preproc=True, bail=re.compile(
    r"(?m)^[ \t]*#[ \t]*(?:else|elif|elifdef|elifndef)\b|(?<![\w])(?:u8|u|U|L)?R\""))
_OUTLINE = (
    ("class", rf"^(\s*)(?:typedef\s+)?(?:class|struct|union|enum(?:\s+class)?|namespace)\s+({IDENT})\b[^;]*$"),
    ("function", rf"^()(?!{STATEMENT_START})(?:[A-Za-z_][\w\s\*&:<>,~]*?[\s\*&])?"
                 rf"({IDENT}(?:::~?{IDENT})*)\s*\([^;]*$"),
)
_TOOLS = ("cmake", "meson", "make")
_WITHOUT = {"definition_line": "the general one is used"}

C = Language(
    name="c", shown="C", endings=(".c", ".h"),
    not_in={**left_out((".h",), "counted", "text"), **left_out((".c", ".h"), *NO_TESTS)},
    grammar="c", lexer=_LEXER,
    project_files=("CMakeLists.txt", "meson.build"),
    helping_files=("Makefile", "makefile", "GNUmakefile", "compile_commands.json"),
    module_of={"CMakeLists.txt": ("CMakeLists.txt",)},
    version_program=(("--version",), r"(?:gcc|clang|cc|GCC)[^\n]*?(\d+\.\d+(?:\.\d+)?)"),
    outline=_OUTLINE, folders=("build",), test_tools=_TOOLS, without=_WITHOUT,
)

_CPP_FILES = (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx")
CPP = Language(
    name="cpp", shown="C++", endings=_CPP_FILES, aliases=("c++", "cxx", "cc"),
    not_in={"text": (".cc", ".cxx", ".hpp", ".hh", ".hxx"), "outline": (".hxx",),
            "reminded": (".cc", ".cxx", ".hh", ".hxx"), **left_out(_CPP_FILES, *NO_TESTS)},
    grammar="cpp", lexer=_LEXER,
    version_program=(("--version",), r"(?:g\+\+|clang|c\+\+|GCC)[^\n]*?(\d+\.\d+(?:\.\d+)?)"),
    outline=_OUTLINE, test_tools=_TOOLS,
    without={**_WITHOUT, "project_files": "shares C's build files"},
)

LANGUAGES = (C, CPP)
