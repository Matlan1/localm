# SPDX-License-Identifier: AGPL-3.0-or-later
"""Java and Kotlin."""

from .spec import CLASS_LIKE, FUN_KEYWORD, NEVER, TYPED_METHOD, Language, Lexer, left_out

_GRADLE_ROOTS = ("settings.gradle", "settings.gradle.kts")
_TESTS = r"(?:^|/)(?:Test\w+|\w+(?:Tests?|(?<=[a-z\d])IT|Spec|TestCase))\.(?:java|kt)$"
_ASSERTS = (r"\bassert\w*\b|\bfail\(|\bverify\w*\(|\bexpect\w*\("
            r"|(?<!void )(?<!fun )\bshould(?:Be|Not|Throw|Contain|Have|Match|Start|End)\w*")
_OFF = r"@(?:Disabled|Ignore|Enabled)\w*|\bassum\w+\(|(?:@\w+|\.config)\((?:(?!@\w+\(|\.config\()[^)])*\benabled\s*=\s*false|\bx(?:test|it|describe|context|should)\s*\(" + NEVER

JAVA = Language(
    name="java", tests_in="src/test/java", shown="Java", endings=(".java",),
    grammar="java", lexer=Lexer(triple=True),
    project_files=("pom.xml", "build.gradle", "build.gradle.kts", *_GRADLE_ROOTS),
    module_of={"build.gradle": _GRADLE_ROOTS, "build.gradle.kts": _GRADLE_ROOTS,
               "pom.xml": ("pom.xml",)},
    version_program=(("-version",), r"(?:javac|version)\s+\"?(\d+(?:\.\d+)*)"),
    outline=(("class", CLASS_LIKE), ("method", TYPED_METHOD)),
    folders=("target",), test_tools=("maven", "gradle"),
    test_family="jvm", test_files=_TESTS, asserts=_ASSERTS, switches_off=_OFF,
)

KOTLIN = Language(
    name="kotlin", tests_in="src/test/kotlin", shown="Kotlin", endings=(".kt", ".kts"), aliases=("kt",),
    not_in=left_out((".kts",), "text"),
    grammar="kotlin", lexer=Lexer(nested_comments=True, triple=True),
    version_program=(("-version",), r"(?:kotlinc-jvm|Kotlin)(?:(?!kotlin)\D)*(\d+\.\d+(?:\.\d+)?)"),
    outline=(("class", CLASS_LIKE), ("function", FUN_KEYWORD)),
    folders=(".kotlin",), test_tools=("gradle", "maven"),
    test_family="jvm", test_files=_TESTS, asserts=_ASSERTS, switches_off=_OFF,
    without={"project_files": "shares Java's build files"},
)

LANGUAGES = (JAVA, KOTLIN)
