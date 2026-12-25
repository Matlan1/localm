# SPDX-License-Identifier: AGPL-3.0-or-later
"""Java and Kotlin."""

from .spec import CLASS_LIKE, FUN_KEYWORD, NEVER, NO_TESTS, TYPED_METHOD, Language, Lexer, left_out

_GRADLE_ROOTS = ("settings.gradle", "settings.gradle.kts")
_TESTS = r"(?:^|/)(?:Test\w+|\w+(?:Tests?|(?<=[a-z\d])IT|Spec|TestCase))\.(?:java|kt)$"
_ASSERTS = (r"\bassert\w*\b|\bfail\(|\bverify\w*\(|\bexpect\w*\("
            r"|(?<!void )(?<!fun )\bshould(?:Be|Not|Throw|Contain|Have|Match|Start|End)\w*")
_MARK = r"@(?:\w+\.)*\w*Test\b"
_OFF = r"@(?:Disabled|Ignore|Enabled)\w*|\bassum\w+\(|(?:@\w+|\.config)\([^)]*\benabled\s*=\s*false|\bx(?:test|it|describe|context|should)\s*\(" + NEVER

JAVA = Language(
    name="java", shown="Java", endings=(".java",),
    not_in=left_out((".java",), *NO_TESTS),
    grammar="java", lexer=Lexer(triple=True),
    project_files=("pom.xml", "build.gradle", "build.gradle.kts", *_GRADLE_ROOTS),
    module_of={"build.gradle": _GRADLE_ROOTS, "build.gradle.kts": _GRADLE_ROOTS,
               "pom.xml": ("pom.xml",)},
    version_program=(("-version",), r"(?:javac|version)\s+\"?(\d+(?:\.\d+)*)"),
    outline=(("class", CLASS_LIKE), ("method", TYPED_METHOD)),
    folders=("target",), test_tools=("maven", "gradle"),
    test_family="jvm", test_files=_TESTS, test_mark=_MARK, asserts=_ASSERTS, switches_off=_OFF,
)

_KOTLIN_FILES = (".kt", ".kts")
KOTLIN = Language(
    name="kotlin", shown="Kotlin", endings=_KOTLIN_FILES, aliases=("kt",),
    not_in={**left_out((".kts",), "text"), **left_out(_KOTLIN_FILES, *NO_TESTS)},
    grammar="kotlin", lexer=Lexer(nested_comments=True, triple=True),
    version_program=(("-version",), r"(?:kotlinc-jvm|Kotlin)\D*(\d+\.\d+(?:\.\d+)?)"),
    outline=(("class", CLASS_LIKE), ("function", FUN_KEYWORD)),
    test_tools=("gradle", "maven"),
    test_family="jvm", test_files=_TESTS, test_mark=_MARK, asserts=_ASSERTS, switches_off=_OFF,
    without={"project_files": "shares Java's build files"},
)

LANGUAGES = (JAVA, KOTLIN)
