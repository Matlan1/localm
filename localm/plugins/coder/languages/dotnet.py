# SPDX-License-Identifier: AGPL-3.0-or-later
"""C# and F#."""

import re

from .spec import CLASS_LIKE, IDENT, NO_TESTS, TYPED_METHOD, Language, Lexer, left_out

_VERSION = (("--version",), r"^(\d+\.\d+\.\d+)")
_TESTS = r"(?:Tests?|Specs?|Facts)\d*\.(?:cs|fs)$"
_ASSERTS = r"Assert\.(?!Skip|Ignore)|\.Should\w*\(|\|>\s*should\b|\btest\s*<@|=!|\bExpect\.|\.Verify\("
_MARK = r"\[<?(?:Fact|Theory|Test(?:Method|Case)?|Property)\b"
_OFF = (r"\[[^\]]*\bSkip\s*=|[\[<,]\s*(?:Ignore|Explicit)\b|\bptest\w*\b|\bAssert\.(?:Skip|Ignore)\w*|^\s*#\s*if\s+false\b"
        r"|^\s*if\b[\s(]*false\s*(?:\)|then\b)")

CSHARP = Language(
    name="csharp", shown="C#", endings=(".cs",),
    aliases=("c#", "cs", "dotnet", ".net"),
    not_in=left_out((".cs",), *NO_TESTS),
    grammar="csharp",
    lexer=Lexer(preproc=True, triple=True, bail=re.compile(
        r"(?m)^[ \t]*#[ \t]*(?:else|elif)\b|@\"|\$@\"|@\$\"")),
    project_files=("global.json",), project_endings=(".csproj", ".sln"),
    version_program=_VERSION,
    outline=(("class", CLASS_LIKE), ("method", TYPED_METHOD)),
    test_tools=("dotnet",),
    test_family="dotnet", test_files=_TESTS, test_mark=_MARK, asserts=_ASSERTS, switches_off=_OFF,
)

_NOT_YET = "not known yet"
_FSHARP_FILES = (".fs", ".fsi", ".fsx")
_LET = r"(?:(?:inline|mutable|rec|private|internal|public|static|member|abstract|override|default|val)\s+)*"
FSHARP = Language(
    name="fsharp", shown="F#", endings=_FSHARP_FILES, aliases=("f#", "fs"),
    not_in=left_out(_FSHARP_FILES, "text", "cut_off", *NO_TESTS),
    grammar="fsharp", grammars={".fsi": "fsharp_signature"},
    grammar_shown={"fsharp_signature": "F# (signature files)"}, only_changes=True,
    project_endings=(".fsproj",), version_program=_VERSION, test_tools=("dotnet",),
    outline=(("class", rf"^(\s*)(?:type|module|namespace|exception)\s+{_LET}(?:{IDENT}\.)*({IDENT})"),
             ("function", rf"^(\s{{0,4}})(?:let|val|member|abstract|override|default|static)\s+{_LET}(?:{IDENT}\.)?({IDENT})")),
    test_family="dotnet", test_files=_TESTS, test_mark=_MARK, asserts=_ASSERTS, switches_off=_OFF,
    no_code=r"\(\*(?!\))[\s\S]*?(?:\*\)|\Z)|\"\"\"[\s\S]*?(?:\"\"\"|\Z)",
    without={"lexer": _NOT_YET},
)

LANGUAGES = (CSHARP, FSHARP)
