# SPDX-License-Identifier: AGPL-3.0-or-later
"""Java and Kotlin."""

from .spec import CLASS_LIKE, FUN_KEYWORD, NO_TESTS, TYPED_METHOD, Language, Lexer, left_out

_GRADLE_ROOTS = ("settings.gradle", "settings.gradle.kts")

JAVA = Language(
    name="java", shown="Java", endings=(".java",),
    not_in=left_out((".java",), *NO_TESTS),
    grammar="java", lexer=Lexer(triple=True),
    project_files=("pom.xml", "build.gradle", "build.gradle.kts", *_GRADLE_ROOTS),
    module_of={"build.gradle": _GRADLE_ROOTS, "build.gradle.kts": _GRADLE_ROOTS,
               "pom.xml": ("pom.xml",)},
    version_program=(("-version",), r"(?:javac|version)\s+\"?(\d+(?:\.\d+)*)"),
    outline=(("class", CLASS_LIKE), ("method", TYPED_METHOD)),
    definition_line=r"^\s*(?:public|private|protected|static|final|abstract|synchronized)\s",
    folders=("target",), test_tools=("maven", "gradle"),
)

_KOTLIN_FILES = (".kt", ".kts")
KOTLIN = Language(
    name="kotlin", shown="Kotlin", endings=_KOTLIN_FILES, aliases=("kt",),
    not_in={**left_out((".kts",), "text", "outline"),
            **left_out(_KOTLIN_FILES, "reminded", *NO_TESTS)},
    grammar="kotlin", lexer=Lexer(nested_comments=True, triple=True),
    version_program=(("-version",), r"(?:kotlinc-jvm|Kotlin)\D*(\d+\.\d+(?:\.\d+)?)"),
    outline=(("class", CLASS_LIKE), ("function", FUN_KEYWORD)),
    test_tools=("gradle", "maven"),
    without={"definition_line": "the general one is used",
             "project_files": "shares Java's build files"},
)

LANGUAGES = (JAVA, KOTLIN)
