# SPDX-License-Identifier: AGPL-3.0-or-later
"""C and C++. ``.h`` is C here; ``langdetect`` decides by the project."""

import re

from .spec import IDENT, NEVER, STATEMENT_START, Language, Lexer, left_out

_LEXER = Lexer(preproc=True, bail=re.compile(
    r"(?m)^[ \t]*#[ \t]*(?:else|elif|elifdef|elifndef)\b|(?<![\w])(?:u8|u|U|L)?R\""))
_OUTLINE = (
    ("class", rf"^(\s*)(?:typedef\s+)?(?:class|struct|union|enum(?:\s+class)?|namespace)\s+({IDENT})\b[^;]*$"),
    ("function", rf"^()(?!{STATEMENT_START})(?:[A-Za-z_][\w\s\*&:<>,~]*?[\s\*&])?"
                 rf"({IDENT}(?:::~?{IDENT})*)\s*\([^;]*$"),
)
_TOOLS = ("cmake", "meson", "make")
_TESTS = r"(?:^|/)(?:(?:unit)?tests?[\w-]*|[\w-]+[_-](?:unit)?tests?|\w+Tests?)\.(?:c|cc|cpp|cxx)$"
_ASSERTS = r"\b(?:EXPECT|ASSERT|CHECK|REQUIRE|TEST_ASSERT|BOOST_(?:TEST|CHECK|REQUIRE|WARN))\w*\s*\(|\b(?=\w*assert)\w++\s*\("
_OFF = r"\bGTEST_SKIP\b|\bDISABLED_\w+|^\s*#\s*if\s+0\b|\bSKIP\s*\(|\bTEST_IGNORE\w*\s*\(" + NEVER

C = Language(
    name="c", tests_in="test_*.c and tests/", shown="C", endings=(".c", ".h"),
    not_in=left_out((".h",), "counted", "text"),
    grammar="c", lexer=_LEXER,
    project_files=("CMakeLists.txt", "meson.build"),
    helping_files=("Makefile", "makefile", "GNUmakefile", "compile_commands.json"),
    module_of={"CMakeLists.txt": ("CMakeLists.txt",)},
    version_program=(("--version",), r"(?:gcc|clang|cc|GCC)(?:(?!gcc|clang|cc)[^\n])*?(?<!\d)(\d+\.\d+(?:\.\d+)?)"),
    outline=_OUTLINE, folders=("build",), test_tools=_TOOLS,
    test_family="c", test_files=_TESTS, asserts=_ASSERTS, switches_off=_OFF,
)

_CPP_FILES = (".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx")
CPP = Language(
    name="cpp", tests_in="test_*.cpp, *_test.cc and tests/", shown="C++", endings=_CPP_FILES, aliases=("c++", "cxx", "cc"),
    not_in={"text": (".cc", ".cxx", ".hpp", ".hh", ".hxx")},
    grammar="cpp", lexer=_LEXER,
    version_program=(("--version",), r"(?:g\+\+|clang|c\+\+|GCC)(?:(?!g\+\+|clang|c\+\+|gcc)[^\n])*?(?<!\d)(\d+\.\d+(?:\.\d+)?)"),
    outline=_OUTLINE, test_tools=_TOOLS,
    test_family="c", test_files=_TESTS, asserts=_ASSERTS, switches_off=_OFF,
    without={"project_files": "shares C's build files"},
)

LANGUAGES = (C, CPP)
