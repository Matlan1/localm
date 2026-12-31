# SPDX-License-Identifier: AGPL-3.0-or-later
"""The programs that run tests, one entry each."""

from . import testpicks
from .spec import DENO_FILES, TestTool

_JS_FILES = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts", ".vue", ".svelte")
_JVM_FILES = (".java", ".kt", ".kts", ".scala", ".groovy")
_C_FILES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")

_FOUND_BY_SHELL = "tools/shell.py looks for its project file"
_OWN_CHECK = "testrunners.py reads the files"
_NOT_READ = "its output is not read yet"
_NO_MODULES = "it has no modules"

# The variables with which a tool downloads nothing. GONOPROXY names no module, so that none goes past GOPROXY.
_GO_ENV = (("GOPROXY", "off"), ("GONOPROXY", "none"), ("GOTOOLCHAIN", "local"))
_CARGO_ENV = (("CARGO_NET_OFFLINE", "true"), ("RUSTUP_AUTO_INSTALL", "0"))
_JS_ENV = (("COREPACK_ENABLE_NETWORK", "0"), ("npm_config_offline", "true"), ("npm_config_yes", "false"), ("pnpm_config_offline", "true"))
# For a build that may start any of them.
_ANY_ENV = (*_GO_ENV, *_CARGO_ENV, *_JS_ENV, ("PIP_NO_INDEX", "1"), ("UV_OFFLINE", "1"))

_CARGO = TestTool(
    name="cargo", labels="cargo", covers=(".rs",), programs={"cargo": "cargo"}, asks="word",
    picks=r"--test", by_name={"cargo": testpicks.cargo}, offline_env=_CARGO_ENV,
    value_options=frozenset({
        "-p", "--package", "--features", "-F", "--target", "--target-dir", "--profile", "-j",
        "--jobs", "--color", "--manifest-path", "--config", "-Z", "--bin", "--example", "--bench",
        "--exclude", "--message-format", "--test-threads", "--format", "--skip", "--logfile",
        "--shuffle-seed"}),
    without={"project_files": _FOUND_BY_SHELL, "module_files": _NO_MODULES},
)

_GO = TestTool(
    name="go", labels=r"go\b", covers=(".go",), programs={"go": "go"}, asks="word", picks=r"--?run",
    by_name={"go": testpicks.go}, offline_env=_GO_ENV, names_tests="-v",
    without={"project_files": _FOUND_BY_SHELL, "module_files": _NO_MODULES},
)

_JS = TestTool(
    name="js", labels=r"(?:npm|pnpm|yarn|bun) test$|jest|vitest|mocha|ava$|jasmine|node --test",
    covers=_JS_FILES, programs={name: name for name in ("npm", "yarn", "pnpm", "bun")}, asks="own",
    picks=r"-t|-g|--(?:testNamePattern|grep|test-name-pattern)", offline_env=_JS_ENV,
    by_name={"jest": testpicks.jest, "vitest": testpicks.vitest, "mocha": testpicks.mocha, "node": testpicks.node,
             "bun": testpicks.bun, "deno": testpicks.deno},
    without={"project_files": _FOUND_BY_SHELL, "module_files": _NO_MODULES},
)

_DENO = TestTool(
    name="deno", labels="deno test$", covers=_JS_FILES, programs={"deno": "deno"}, asks="own",
    project_files=DENO_FILES, picks=r"--filter", by_name={"deno": testpicks.deno}, offline=("--cached-only",),
    without={"module_files": _NO_MODULES},
)

_MAVEN = TestTool(
    name="maven", labels="maven|mvn", covers=_JVM_FILES, programs={"mvn": "mvn", "mvnw": "mvn"},
    asks="own", project_files=("pom.xml",), module_files=("pom.xml",),
    picks=r"-D(?:it\.)?test", by_name={"maven": testpicks.maven}, offline=("-o",),
)

_GRADLE = TestTool(
    name="gradle", labels="gradle", covers=_JVM_FILES,
    programs={"gradle": "gradle", "gradlew": "gradle"}, asks="own",
    project_files=("build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts"),
    module_files=("build.gradle", "build.gradle.kts"),
    picks=r"--tests", by_name={"gradle": testpicks.gradle},
    hides_passed=True, offline=("--offline", "-Porg.gradle.java.installations.auto-download=false"),
)

_DOTNET = TestTool(
    name="dotnet", labels="dotnet", covers=(".cs", ".fs", ".fsi", ".vb"), programs={"dotnet": "dotnet"},
    asks="word", picks=r"--filter[\w-]*", by_name={"dotnet": testpicks.dotnet}, offline=("--no-restore",), hides_passed=True,
    without={"project_files": _OWN_CHECK, "module_files": _NO_MODULES},
)

_PYTHON = TestTool(
    name="python", covers=(".py",),
    labels=r"pytest|py\.test|unittest|tox|nox|nose|manage\.py|script (?:run_|all_)?tests?\.py",
    by_name={"pytest": testpicks.pytest, "unittest": testpicks.unittest},
    without={"programs": "the project's Python starts it", "asks": _NOT_READ, "picks": _NOT_READ,
             "project_files": _FOUND_BY_SHELL, "module_files": _NO_MODULES},
)

_CMAKE = TestTool(
    name="cmake", runner="ctest", labels="ctest", covers=_C_FILES, programs={"ctest": "ctest"},
    asks="name", project_files=("CMakeLists.txt",), module_files=("CMakeLists.txt",),
    by_name={"ctest": testpicks.ctest}, picks=r"-R|-L|--tests-regex|--label-regex", offline_env=_ANY_ENV,
)

_MESON = TestTool(
    name="meson", labels="meson", covers=_C_FILES, programs={"meson": "meson"}, asks="word",
    project_files=("meson.build",), by_name={"meson": testpicks.meson}, picks=r"--suite", offline_env=_ANY_ENV,
    value_options=frozenset({
        "-C", "-t", "--timeout-multiplier", "-j", "--num-processes", "--repeat", "--logbase",
        "--wrapper", "--wrap", "--setup", "--test-args", "--maxfail", "--gdb-path", "--max-lines",
        "-k"}),
    without={"module_files": _NO_MODULES},
)

_OWN_LOOK = "php_ruby.py looks for its tests"
_WITHOUT = {"project_files": _OWN_LOOK, "module_files": _NO_MODULES}
_RUBY_ENV = (("BUNDLE_AUTO_INSTALL", "false"),)
_PHP_ENV = (("COMPOSER_DISABLE_NETWORK", "1"),)
_LOCKS = ("Gemfile.lock", "gems.locked")

_RSPEC = TestTool(
    name="rspec", labels="rspec", covers=(".rb",), programs={"rspec": "rspec"}, asks="name", counts=True, hides_passed=True,
    by_path=True, runs=r"_spec\.rb$", by_name={"rspec": testpicks.rspec}, offline_env=_RUBY_ENV, puts_back=_LOCKS,
    picks=r"-[eEt]|--(?:example(?:-matches)?|tag|only-failures|next-failure)", without=_WITHOUT,
)

# minitest and test-unit, started by themselves, by rake and by Rails. ``ruby_test_file`` stands for ruby with a test file.
_MINITEST = TestTool(
    name="minitest", labels="minitest|rake |rails ", covers=(".rb",), asks="own", counts=True, by_path=True, names_tests="--verbose",
    programs={**{name: name for name in ("minitest", "rake", "rails")}, "ruby_test_file": "minitest"},
    runs=r"(?:_test|(?:^|/)test_(?!helper\b)[^/]*)\.rb$", by_name={"minitest": testpicks.minitest}, offline_env=_RUBY_ENV,
    puts_back=_LOCKS, picks=r"-[nitex]|--(?:name|include|exclude|testcase|ignore-(?:name|testcase))", without=_WITHOUT,
)

_PEST = TestTool(
    name="pest", labels="pest|artisan |sail ", covers=(".php",), programs={"pest": "pest", "artisan": "artisan", "sail": "sail"}, asks="own", counts=True,
    by_path=True, by_name={"pest": testpicks.pest}, offline_env=_PHP_ENV,
    picks=r"--(?:(?:exclude-)?(?:filter|group|testsuite)|dirty|bail|retry|todos?)", without=_WITHOUT,
)

_PHPUNIT = TestTool(
    name="phpunit", labels="phpunit", covers=(".php",), programs={"phpunit": "phpunit"}, asks="name", counts=True, hides_passed=True,
    by_path=True, by_name={"phpunit": testpicks.phpunit}, offline_env=_PHP_ENV,
    picks=r"--(?:exclude-)?(?:filter|group|testsuite)", without=_WITHOUT,
)

# The test script of composer.json, which can start any tool.
_COMPOSER = TestTool(
    name="composer", labels="composer", covers=(".php",), programs={"composer": "composer"}, asks="own", counts=True, by_path=True, offline_env=_PHP_ENV,
    without={**_WITHOUT, **dict.fromkeys(("by_name", "picks"), "the script names its tests")},
)

_SCRIPTS = {"project_files": "scripts have none", "module_files": _NO_MODULES}

_BATS = TestTool(
    name="bats", labels="bats", covers=(".bats",), programs={"bats": "bats"}, asks="name", counts=True, by_path=True,
    by_name={"bats": testpicks.bats}, picks=r"-f|--filter(?:-status|-tags)?", without=_SCRIPTS,
)

# Pester's test files are named by their ending; no tool tests the other PowerShell files.
_PESTER = TestTool(
    name="pester", labels="pester", covers=(".ps1",), programs={"invoke-pester": "Invoke-Pester"}, asks="name", counts=True, by_path=True,
    runs=r"(?i)\.tests\.ps1$", only_runs=True, by_name={"pester": testpicks.pester},
    picks=r"-(?:FullNameFilter|TagFilter|Tag|TestName|ExcludeTagFilter|ExcludeTag)", without=_SCRIPTS,
)

_ONE_LANGUAGE = (_CARGO, _GO, _JS, _DENO, _MAVEN, _GRADLE, _DOTNET, _PYTHON, _CMAKE, _MESON, _RSPEC, _MINITEST, _PEST, _PHPUNIT, _COMPOSER, _BATS, _PESTER)
# Its tests can be of any language.
_MAKE = TestTool(
    name="make", labels=r"(?:g?make|mingw32-make|just) ",
    programs={name: name for name in ("make", "gmake", "mingw32-make")}, asks="own",
    covers=tuple(dict.fromkeys(e for tool in _ONE_LANGUAGE if not tool.only_runs for e in tool.covers)),
    offline_env=_ANY_ENV, names_tests="-s",
    without={"project_files": _OWN_CHECK, "module_files": _NO_MODULES,
             **dict.fromkeys(("by_name", "picks"), "a target names its tests")},
)

# The tools run_tests starts, in the order a project is asked for them.
STARTED = (_CARGO, _GO, _JS, _DENO, _MAVEN, _GRADLE, _DOTNET, _PEST, _PHPUNIT, _COMPOSER, _RSPEC, _MINITEST, _PYTHON, _CMAKE, _MESON, _MAKE,
           _BATS, _PESTER)
