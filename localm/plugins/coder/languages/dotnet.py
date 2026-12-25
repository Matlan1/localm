# SPDX-License-Identifier: AGPL-3.0-or-later
"""C# and F#."""

import re

from .spec import CLASS_LIKE, NO_TESTS, TYPED_METHOD, Language, Lexer, left_out

_VERSION = (("--version",), r"^(\d+\.\d+\.\d+)")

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
    definition_line=r"^\s*(?:public|private|protected|internal|static|virtual|override|sealed)\s",
    test_tools=("dotnet",),
)

_NOT_YET = "not known yet"
FSHARP = Language(
    name="fsharp", shown="F#", endings=(".fs",), aliases=("f#", "fs"),
    not_in=left_out((".fs",), "text", "outline", "syntax", "cut_off", "reminded", *NO_TESTS),
    project_endings=(".fsproj",), version_program=_VERSION, test_tools=("dotnet",),
    without={"grammar": _NOT_YET, "lexer": _NOT_YET, "outline": _NOT_YET,
             "definition_line": _NOT_YET},
)

LANGUAGES = (CSHARP, FSHARP)
