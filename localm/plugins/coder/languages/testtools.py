# SPDX-License-Identifier: AGPL-3.0-or-later
"""The programs that run tests, one entry each."""

from .spec import DENO_FILES, TestTool

_JS_FILES = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts", ".vue", ".svelte")
_JVM_FILES = (".java", ".kt", ".kts", ".scala", ".groovy")
_C_FILES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")

_FOUND_BY_SHELL = "tools/shell.py looks for its project file"
_TAKES_A_PATH = "its tests are picked by path"
_OWN_CHECK = "testrunners.py reads the files"
_NOT_READ = "its output is not read yet"
_NO_MODULES = "it has no modules"
_NOT_STARTED: dict[str, str] = dict.fromkeys(("project_files", "module_files", "hint", "picks"),
                                             "run_tests does not start it yet")

_CARGO = TestTool(
    name="cargo", labels="cargo", covers=(".rs",), programs={"cargo": "cargo"}, asks="word",
    picks=r"--test",
    value_options=frozenset({
        "-p", "--package", "--features", "-F", "--target", "--target-dir", "--profile", "-j",
        "--jobs", "--color", "--manifest-path", "--config", "-Z", "--bin", "--example", "--bench",
        "--exclude", "--message-format", "--test-threads", "--format", "--skip", "--logfile",
        "--shuffle-seed"}),
    without={"project_files": _FOUND_BY_SHELL, "hint": _TAKES_A_PATH, "module_files": _NO_MODULES},
)

_GO = TestTool(
    name="go", labels=r"go\b", covers=(".go",), programs={"go": "go"}, asks="word", picks=r"--?run",
    without={"project_files": _FOUND_BY_SHELL, "hint": _TAKES_A_PATH, "module_files": _NO_MODULES},
)

_JS = TestTool(
    name="js", labels=r"(?:npm|pnpm|yarn|bun) test$|jest|vitest|mocha|ava$|jasmine|node --test",
    covers=_JS_FILES, programs={name: name for name in ("npm", "yarn", "pnpm", "bun")}, asks="own",
    picks=r"-t|-g|--(?:testNamePattern|grep|test-name-pattern)",
    without={"project_files": _FOUND_BY_SHELL, "hint": _TAKES_A_PATH, "module_files": _NO_MODULES},
)

_DENO = TestTool(
    name="deno", labels="deno test$", covers=_JS_FILES, programs={"deno": "deno"}, asks="own",
    project_files=DENO_FILES, picks=r"--filter",
    without={"hint": _TAKES_A_PATH, "module_files": _NO_MODULES},
)

_MAVEN = TestTool(
    name="maven", labels="maven|mvn", covers=_JVM_FILES, programs={"mvn": "mvn", "mvnw": "mvn"},
    asks="own", project_files=("pom.xml",), module_files=("pom.xml",),
    hint="extra_args=\"-Dtest=ClassName#method\"", picks=r"-D(?:it\.)?test",
    by_class=("-Dsurefire.failIfNoSpecifiedTests=false -Dtest=", "{}", ","),
)

_GRADLE = TestTool(
    name="gradle", labels="gradle", covers=_JVM_FILES,
    programs={"gradle": "gradle", "gradlew": "gradle"}, asks="own",
    project_files=("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts"),
    module_files=("build.gradle", "build.gradle.kts"),
    hint="extra_args=\"--tests ClassName\"", by_class=("", "--tests {}", " "), picks=r"--tests",
)

_DOTNET = TestTool(
    name="dotnet", labels="dotnet", covers=(".cs", ".fs", ".vb"), programs={"dotnet": "dotnet"},
    asks="word", hint="extra_args=\"--filter FullyQualifiedName~Name\"", picks=r"--filter[\w-]*",
    by_class=("--filter ", "FullyQualifiedName~{}", "|"),
    without={"project_files": _OWN_CHECK, "module_files": _NO_MODULES},
)

_PYTHON = TestTool(
    name="python", covers=(".py",),
    labels=r"pytest|py\.test|unittest|tox|nox|nose|manage\.py|script (?:run_|all_)?tests?\.py",
    without={"programs": "the project's Python starts it", "asks": _NOT_READ, "picks": _NOT_READ,
             "project_files": _FOUND_BY_SHELL, "hint": _TAKES_A_PATH, "module_files": _NO_MODULES},
)

_CMAKE = TestTool(
    name="cmake", runner="ctest", labels="ctest", covers=_C_FILES, programs={"ctest": "ctest"},
    asks="name", project_files=("CMakeLists.txt",), module_files=("CMakeLists.txt",),
    hint="extra_args=\"-R <regex>\"", picks=r"-R|-L|--tests-regex|--label-regex",
)

_MESON = TestTool(
    name="meson", labels="meson", covers=_C_FILES, programs={"meson": "meson"}, asks="word",
    project_files=("meson.build",), hint="extra_args=\"<test name>\"", picks=r"--suite",
    value_options=frozenset({
        "-C", "-t", "--timeout-multiplier", "-j", "--num-processes", "--repeat", "--logbase",
        "--wrapper", "--wrap", "--setup", "--test-args", "--maxfail", "--gdb-path", "--max-lines",
        "-k"}),
    without={"module_files": _NO_MODULES},
)

_RSPEC = TestTool(
    name="rspec", labels="rspec", covers=(".rb",), programs={"rspec": "rspec"}, asks="name",
    without=_NOT_STARTED,
)

_PHPUNIT = TestTool(
    name="phpunit", labels="phpunit", covers=(".php",), programs={"phpunit": "phpunit"}, asks="name",
    without=_NOT_STARTED,
)

_ONE_LANGUAGE = (_CARGO, _GO, _JS, _DENO, _MAVEN, _GRADLE, _DOTNET, _PYTHON, _CMAKE, _MESON, _RSPEC, _PHPUNIT)
# Its tests can be of any language.
_MAKE = TestTool(
    name="make", labels=r"(?:g?make|mingw32-make|just) ",
    programs={name: name for name in ("make", "gmake", "mingw32-make")}, asks="own",
    covers=tuple(dict.fromkeys(e for tool in _ONE_LANGUAGE for e in tool.covers)),
    hint="a target of the Makefile",
    without={"project_files": _OWN_CHECK, "module_files": _NO_MODULES,
             "picks": "a target names its tests"},
)

# The tools run_tests starts, in the order a project is asked for them.
STARTED = (_CARGO, _GO, _JS, _DENO, _MAVEN, _GRADLE, _DOTNET, _PYTHON, _CMAKE, _MESON, _MAKE)
# Those only a typed command starts.
TYPED = (_RSPEC, _PHPUNIT)
