# SPDX-License-Identifier: AGPL-3.0-or-later
"""The linters and formatters of a project over the files a task changed: which of
them run, how they are started, what they find, and when they did not check. Each
program is replaced by one that prints what the real one printed."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.plugins.coder import languages, php_ruby, predone_checks, project_checks
from localm.plugins.coder.agent.persistence import with_both
from localm.plugins.coder.failure_report import FixRounds
from localm.plugins.coder.hook_trust import config_key
from localm.plugins.coder.predone_checks import lint_feedback
from localm.plugins.coder.pyenv import PythonLookup
from localm.plugins.coder.run_end import FINISHED, Facts, RunEnd, changed_by_check
from localm.plugins.coder.tools.base import SubprocessResult
from tests._exe_stub import write_exe_stub
from tests.plugins.coder.test_session_test_gate import _call, _env, _make_agent, _run  # noqa: F401

_BAD_PY, _BAD_JS = "def add( a,b ):\n  return a+b\n", 'export function   add( a,b ){ return a+b }\n'
_GRADLE_FAULT = "FAILURE: Build failed with an exception.\n\n* What went wrong:\n{}\n\n* Try:\n> Run with --stacktrace option to get the stack trace.\n"
_VENDOR = {f"vendor/bin/{name}": "" for name in ("phpstan", "psalm", "php-cs-fixer", "phpcs", "pint")}
_CLIPPY = ("    Checking demo v0.1.0 (ROOT)\nwarning: unneeded `return` statement\n --> src/lib.rs:6:5\n  |\n6 |     return v[0];\n"
           "  |     ^^^^^^^^^^^\n  |\n\nwarning: `demo` (lib) generated 1 warning\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.00s\n")
_CLANG = ("2 warnings generated.\nROOT/bad.c:3:26: warning: Call to function 'strcpy' is insecure [clang-analyzer-security.insecureAPI.strcpy]\n"
          "    3 | int  f(char*s){char b[4];strcpy(b,s);int x;if(s) return atoi(s)+x;\n      |                          ^~~~~~\n"
          "ROOT/bad.c:3:38: note: 'x' declared without an initial value\n")
_CHECKSTYLE = "> Task :classes\n\n> Task :checkstyleMain{}\n[ant:checkstyle] [{}] ROOT/src/A.java:5:31: 'if' construct must use '{{}}'s. [NeedBraces]\n"
_MVN_CHECKSTYLE = ("[INFO] --- checkstyle:3.6.0:check (default-cli) @ demo ---\n[INFO] Starting audit...\n[ERROR] ROOT/src/A.java:2:17: Using the '.*' form of import should be avoided - java.util.*. [AvoidStarImport]\n"
                   "Audit done.\n[INFO] There are 1 errors reported by Checkstyle 9.3 with {}.xml ruleset.\n"
                   "[ERROR] src/A.java:[2,17] (imports) AvoidStarImport: Using the '.*' form of import should be avoided - java.util.*.\n[ERROR] BUILD FAILURE\n")
_POM = "<project><artifactId>demo</artifactId><build><plugins><plugin><artifactId>{}</artifactId>{}</plugin></plugins></build></project>"
_GOAL = "[INFO] --- {}:3.6.0:check (default-cli) @ {} ---\n"
_CONFIG = "<configuration><configLocation>checkstyle.xml</configLocation></configuration>"

# Linter: its settings, a file it reads, then exit code and output (as the real program printed them) of a run that found
# something, of a clean one and of one with broken settings; what is said about the first and about the last.
_CASES = {
    "ruff": ({"ruff.toml": ""}, "bad.py", (1, "bad.py:1:8: F401 [*] `os` imported but unused\nFound 1 error.\n"), (0, "All checks passed!\n"),
             (2, "ruff failed\n  Cause: Failed to load configuration `ROOT/ruff.toml`\n  Cause: TOML parse error at line 1, column 6\n"),
             "bad.py: F401 [*] `os` imported but unused", "Failed to load configuration"),
    "flake8": ({".flake8": ""}, "bad.py", (1, "bad.py:1:1: F401 'os' imported but unused\n0.05       seconds elapsed\n1          total files processed\n"),
               (0, "0.05       seconds elapsed\n1          total files processed\n"), None, "bad.py: F401 'os' imported but unused", ""),
    "basedpyright": ({"basedpyrightconfig.json": "{}"}, "bad.py", (1, "ROOT/bad.py\n  ROOT/bad.py:2:12 - error: Type \"int\" is not assignable to return type \"str\"\n"
                     "    \"int\" is not assignable to \"str\" (reportReturnType)\n1 error, 0 warnings, 0 notes\n"), (0, "Found 1 source file\n0 errors, 0 warnings, 0 notes\n\nAnalysis stats\nTotal files parsed and bound: 33\nTotal files checked: 1\n"), None,
                     "bad.py: error: Type \"int\" is not assignable", ""),
    "pyright": ({"pyrightconfig.json": "{}"}, "bad.py", (1, "ROOT/bad.py\n  ROOT/bad.py:2:12 - error: Type \"int\" is not assignable to return type \"str\"\n"
                "    \"int\" is not assignable to \"str\" (reportReturnType)\n1 error, 0 warnings, 0 informations\n"), (0, "0 errors, 0 warnings, 0 informations\n\nAnalysis stats\nTotal files parsed and bound: 33\nTotal files checked: 1\n"),
                (3, "Config file \"ROOT/pyrightconfig.json\" could not be parsed. Verify that format is correct.\nROOT/bad.py\n  ROOT/bad.py:2:12 - error: Type\n"),
                "bad.py: error: Type \"int\" is not assignable", "could not be parsed"),
    "mypy": ({"mypy.ini": "[mypy]\n"}, "bad.py", (1, 'bad.py:2:12: error: Incompatible return value type (got "int", expected "str")  [return-value]\nFound 1 error in 1 file (checked 1 source file)\n'),
             (0, "Success: no issues found in 1 source file\n"), (1, "mypy.ini: File contains no section headers.\nfile: 'mypy.ini', line: 1\n'[mypy\\n'\nbad.py:2:12: error: Incompatible return value type  [return-value]\n"),
             "bad.py: error: Incompatible return value type", "File contains no section headers"),
    "eslint": ({"eslint.config.mjs": ""}, "bad.js", (1, "ROOT/bad.js\n  1:5  error  'unused' is assigned a value but never used  no-unused-vars\n"), (0, "ROOT/bad.js\n"),
               (2, "\nOops! Something went wrong! :(\n\nESLint: 10.17.0\n\nTypeError: Key \"rules\": Could not find \"no-such-rule\" in plugin \"@\".\n    at x (a.js:120:16)\n"),
               "bad.js: error  'unused' is assigned", 'Could not find "no-such-rule"'),
    "biome": ({"biome.json": "{}"}, "bad.js",
              (1, "bad.js:2:27 lint/suspicious/noDebugger  FIXABLE  \u2501\u2501\u2501\n\n  \u00d7 This is an unexpected use of the debugger statement.\n  \n    1 \u2502 var a = 1\n\n"
                  "Checked 1 file in 2ms. No fixes applied.\nFound 1 error.\n"),
              (0, "Checked 1 file in 1842\u00b5s. No fixes applied.\n"), (1, "ROOT/biome.json:1:3 deserialize \u2501\u2501\n\n  \u00d7 Found an unknown key `noSuchKey`.\n"),
              "bad.js: lint/suspicious/noDebugger This is an unexpected", "Found an unknown key"),
    "golangci-lint": ({".golangci.yml": 'version: "2"\n'}, "pkg/fresh.go",
                      (1, 'pkg/fresh.go:7:11: Error return value of `os.Remove` is not checked (errcheck)\n\tos.Remove("y")\n\t         ^\n1 issues:\n* errcheck: 1\n'), (0, "0 issues.\n"),
                      (3, "Error: unknown linters: 'nosuchlinter', run 'golangci-lint help linters' to see the list of supported linters\n"),
                      "pkg/fresh.go: Error return value of `os.Remove`", "unknown linters: 'nosuchlinter'"),
    "clippy": ({"Cargo.toml": '[package]\nedition = "2021"\n\n[lints.clippy]\nall = "warn"\n', "clippy.toml": ""}, "src/lib.rs", (0, _CLIPPY),
               (0, "    Finished `dev` profile [unoptimized + debuginfo] target(s) in 0.00s\n"),
               (101, "    Checking demo v0.1.0 (ROOT)\nerror: unknown field name\n --> ROOT/clippy.toml:1:1\n  |\n1 | no-such-key = 1\n"),
               "src/lib.rs: warning: unneeded `return` statement", "its settings in clippy.toml cannot be used: error: unknown field name"),
    "checkstyle": ({"build.gradle": "plugins {\n    id 'java'\n    id 'checkstyle'\n}\n"}, "src/A.java", (1, _CHECKSTYLE.format(" FAILED", "ERROR")),
                   (0, "> Task :checkstyleMain UP-TO-DATE\n> Task :checkstyleTest NO-SOURCE\n"),
                   (1, "> Task :checkstyleMain FAILED\n\n" + _GRADLE_FAULT.format("Execution failed for task ':checkstyleMain'.\n> Unable to create Root Module: config {ROOT/checkstyle.xml}.")),
                   "src/A.java: 'if' construct must use", "Unable to create Root Module"),
    "checkstyle (Maven)": ({"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG)}, "src/A.java", (1, _MVN_CHECKSTYLE.format("checkstyle")),
                           (0, _GOAL.format("checkstyle", "demo") + "[INFO] Starting audit...\nAudit done.\n[INFO] You have 0 Checkstyle violations.\n"),
                           (1, "[ERROR] BUILD FAILURE\n[ERROR] Failed to execute goal maven-checkstyle-plugin:3.6.0:check: Failed during checkstyle configuration: unable to parse\n"),
                           "src/A.java: (imports) AvoidStarImport", "Failed during checkstyle configuration"),
    "spotless": ({"build.gradle.kts": 'plugins {\n    id("com.diffplug.spotless") version "8.12.0"\n}\n'}, "src/A.java",
                 (1, "> Task :spotlessJavaCheck FAILED\n\n" + _GRADLE_FAULT.format("Execution failed for task ':spotlessJavaCheck'.\n> The following files had format violations:\n"
                  "      src/A.java\n          @@ -1,6 +1,11 @@\n           package\u00b7demo;")), (0, "> Task :spotlessJava\n> Task :spotlessJavaCheck\n> Task :spotlessCheck\n"),
                 (1, _GRADLE_FAULT.format("Could not create task ':spotlessJava'.\n   > No signature of method: JavaExtension.noSuchStep()")), "src/A.java: has format problems", "No signature of method"),
    "spotless (Maven)": ({"pom.xml": _POM.format("spotless-maven-plugin", "")}, "src/A.java",
                         (1, "[ERROR] BUILD FAILURE\n[ERROR] Failed to execute goal: The following files had format violations:\n[ERROR]     src/A.java\n[ERROR]         @@ -1,6 +1,11 @@\n"),
                         (0, _GOAL.format("spotless", "demo") + "[INFO] Spotless.Java is keeping 1 files clean - 0 needs changes to be clean\n"),
                         (1, "[ERROR] BUILD FAILURE\n[ERROR] Failed to execute goal: Cannot find 'noSuchStep' in class Java\n"), "src/A.java: has format problems", "Cannot find 'noSuchStep'"),
    "ktlint": ({"build.gradle": "plugins {\n    id 'org.jlleitschuh.gradle.ktlint' version '12.1.2'\n}\n"}, "src/B.kt",
               (1, "> Task :ktlintMainSourceSetCheck FAILED\nROOT/src/B.kt:3:1 Wildcard import (cannot be auto-corrected)\n"), (0, "> Task :runKtlintCheckOverMainSourceSet\n> Task :ktlintCheck\n"), None,
               "src/B.kt: Wildcard import", ""),
    "detekt": ({"build.gradle": "detekt {\n}\n"}, "src/B.kt", (1, "> Task :detekt FAILED\nROOT/src/B.kt:6:16: This expression contains a magic number. [MagicNumber]\n"), (0, "> Task :detekt\n"), None,
               "src/B.kt: This expression contains a magic number", ""),
    "dotnet format": ({".editorconfig": "[*.cs]\ncsharp_new_line_before_open_brace = all\n"}, "my dir/b\u00e4d [x] (1).cs",
                      (2, "ROOT/my dir/b\u00e4d [x] (1).cs(4,1): error WHITESPACE: Fix whitespace formatting. Insert '\\n'. [ROOT/Demo.csproj]\n"), (0, ""),
                      (1, "Unhandled exception: System.IO.FileNotFoundException: Multiple MSBuild project files found in 'ROOT'.\n   at x.y(String z)\n"),
                      "my dir/b\u00e4d [x] (1).cs: error WHITESPACE: Fix whitespace", "Multiple MSBuild project files"),
    "fantomas": ({".config/dotnet-tools.json": '{"tools": {"fantomas": {"version": "8.1.4"}}}'}, "Bad.fs", (99, "! Bad.fs needs formatting.\n\nRun fantomas Bad.fs to format it.\n"), (0, ""),
                 None, "Bad.fs: needs formatting", ""),
    "clang-tidy": ({".clang-tidy": "Checks: '*'\n", "build/compile_commands.json": "[]"}, "bad.c", (0, _CLANG), (0, "709 warnings generated.\n"),
                   (0, "ROOT/.clang-tidy:2:13: error: Could not find closing ]!\nNoSuchKey: 1\n            ^\nError parsing ROOT/.clang-tidy: Invalid argument\n"),
                   "bad.c: warning: Call to function 'strcpy' is insecure", "Error parsing ROOT/.clang-tidy"),
    "phpstan": ({"phpstan.neon": "", **_VENDOR}, "src/A.php", (1, "Note: Using configuration file ROOT/phpstan.neon.\nROOT/src/A.php:8:Method App\\A::add() should return string but returns int.\n"),
                (0, "Note: Using configuration file ROOT/phpstan.neon.\n\n"), (1, "Note: Using configuration file ROOT/phpstan.neon.\nInvalid configuration:\nUnexpected item 'parameters \u203a nothing'.\n"),
                "src/A.php: Method App\\A::add() should return", "Unexpected item 'parameters \u203a nothing'"),
    "psalm": ({"psalm.xml": "", **_VENDOR}, "src/A.php", (2, "\nERROR: UndefinedVariable - src/A.php:8:24 - Cannot find referenced variable $missing (see https://psalm.dev/024)\n      return $a + $missing;\n\n\n1 errors found\n"),
              (0, "\n       No errors found!\n\nChecks took 0.77 seconds\n"), (1, "Psalm has detected issues in your platform:\n\nPsalm does not run on PHP 8.3.6, which has known bugs that affect it. Update to PHP 8.3.16 or later.\n"),
              "src/A.php: UndefinedVariable Cannot find referenced variable $missing", "Psalm does not run on PHP 8.3.6"),
    "php-cs-fixer": ({".php-cs-fixer.dist.php": "", **_VENDOR}, "src/A.php", (8, "PHP CS Fixer 3.95.33\n   1) src/A.php\n\nFound 1 of 1 files that can be fixed in 0.006 seconds, 16.00 MB memory used\n"),
                     (0, "PHP CS Fixer 3.95.33\n\nFound 0 of 1 files that can be fixed in 0.000 seconds, 16.00 MB memory used\n"),
                     (4, "Found 0 of 1 files that can be fixed in 0.000 seconds\n\nFiles that were not fixed due to errors reported during linting before fixing:\n   1) ROOT/src/A.php\n"),
                     "src/A.php: has format problems", "Files that were not fixed due to errors"),
    "phpcs": ({"phpcs.xml.dist": "", **_VENDOR}, "src/A.php", (2, "ROOT/src/A.php:4:13: error - Opening brace of a class must be on the line after the definition\n"), (0, ""),
              (3, "ERROR: Ruleset ROOT/phpcs.xml.dist is not valid\n- On line 1, column 10: Premature end\n"), "src/A.php: error - Opening brace of a class", "ERROR: Ruleset ROOT/phpcs.xml.dist is not valid"),
    "pint": ({"pint.json": "{}", **_VENDOR}, "src/A.php", (1, "\n  \u2a2f\n\n  \u2500\u2500 PSR 12\n    FAIL   ....... 1 file, 1 style issue\n  \u2a2f src/A.php       class_definition, spaces_inside_parentheses  \n"),
             (0, "\n  .\n\n  \u2500\u2500 PSR 12\n    PASS   ....... 1 file\n"), (1, "\n  !\n\n    FAIL   ....... 1 file, 1 error\n  ! src/A.php" + " " * 300 + "Parse error: syntax error, unexpected token\n"),
             "src/A.php: class_definition, spaces_inside_parentheses", "Parse error: syntax error"),
    "rubocop": ({".rubocop.yml": ""}, "lib/a.rb", (1, "ROOT/lib/a.rb:3:5: W: [Correctable] Lint/UselessAssignment: Useless assignment to variable - `x`.\n== lib/a.rb ==\nW:  3:  5: [Correctable] Lint/UselessAssignment: Useless\n\n1 file inspected, 1 offense detected\n"),
                (0, "\n1 file inspected, no offenses detected\n"), (2, "Error: unrecognized cop or department Style/NoSuchCop found in .rubocop.yml\n"),
                "lib/a.rb: W: [Correctable] Lint/UselessAssignment", "unrecognized cop or department"),
    "standardrb": ({".standard.yml": ""}, "lib/a.rb", (1, "ROOT/lib/a.rb:2:11: C: [Correctable] Layout/SpaceInsideParens: Space inside parentheses detected.\n\n1 file inspected, 1 offense detected\n"),
                   (0, "\n1 file inspected, no offenses detected\n"), (1, "psych/parser.rb:62: (ROOT/.standard.yml): did not find expected node content (Psych::SyntaxError)\n"),
                   "lib/a.rb: C: [Correctable] Layout/SpaceInsideParens", "did not find expected node content"),
}
_CASES |= {
    "shellcheck": ({".shellcheckrc": ""}, "run.sh", (1, "run.sh:2:6: note: Double quote to prevent globbing and word splitting. [SC2086]\n"),
                   (0, ""), (2, "shellcheck: .shellcheckrc: openBinaryFile: permission denied\n"), "run.sh: note: Double quote",
                   "permission denied"),
    "PSScriptAnalyzer": ({"PSScriptAnalyzerSettings.psd1": "@{}"}, "a.ps1",
                         (1, "./a.ps1:1:1: Warning: 'gci' is an alias. [PSAvoidUsingCmdletAliases]\nanalyzed 1 files\n"),
                         (0, "analyzed 1 files\n"), (3, "PSScriptAnalyzer was not found\n"), "a.ps1: Warning: 'gci' is an alias",
                         "the module PSScriptAnalyzer is not installed"),
}
# Formatter: its settings, a file, its text, the text it wants, the error output of a run with broken settings.
_FORMATTERS = {
    "black": ({"pyproject.toml": "[tool.black]\n"}, "src/a.py", _BAD_PY, "def add(a, b):\n    return a + b\n", "Error: Could not open file 'pyproject.toml': Expected ']' at the end of a table declaration"),
    "prettier": ({".prettierrc": "{}"}, "src/a.js", _BAD_JS, "export function add(a, b) {\n  return a + b;\n}\n", '[error] Invalid configuration for file "ROOT/src/a.js":'),
    "biome format": ({"biome.json": "{}"}, "src/a.js", _BAD_JS, "export function add(a, b) {\n\treturn a + b;\n}\n", "  \u00d7 Found an unknown key `noSuchKey`."),
    "rustfmt": ({"rustfmt.toml": ""}, "src/a.rs", "pub fn   add(a:i32)->i32{a}\n", "pub fn add(a: i32) -> i32 {\n    a\n}\n", "Could not parse TOML: TOML parse error at line 1, column 14"),
    "clang-format": ({".clang-format": ""}, "src/a.c", "int   add(int a){return a;}\n", "int add(int a) { return a; }\n", "ROOT/.clang-format:2:16: error: Could not find closing ]!"),
}
_FORMATTERS["shfmt"] = ({".editorconfig": "[*.sh]\nindent_style = space\n"}, "run.sh", "if true;  then\n\techo a\nfi\n",
                        "if true; then\n    echo a\nfi\n", "run.sh:1:1: not a valid statement")
# Those that do not say which files they look at, or say it in a file of the build that is not there in these cases.
_SILENT = {"shellcheck", "phpstan", "psalm", "phpcs", "golangci-lint", "clippy", "checkstyle", "checkstyle (Maven)", "spotless", "ktlint", "detekt", "dotnet format", "fantomas", "clang-tidy"}


class _Bench:
    """A project in which each linter is there and gives the answer the test sets."""

    def __init__(self, folder: Path):
        self.folder, self.started, self.probed, self.missing = folder, [], [], set()
        self.answer = lambda argv, given: (0, "")
        self.rustup, self.options = "rustup 1.28.1 (f9edccde0 2025-03-05)\n", {}

    def write(self, files: dict) -> None:
        for name, text in files.items():
            (self.folder / name).parent.mkdir(parents=True, exist_ok=True)
            (self.folder / name).write_bytes(text.encode("utf-8"))

    def says(self, code: int, text: str) -> None:
        """Lets every linter end with *code* and print *text*; a formatter takes only the empty lines at the end away."""
        self.answer = lambda argv, given: (0, given.rstrip("\n") + "\n") if given else (code, text.replace("ROOT", self.folder.as_posix()))

    def tool(self, name, project=None):
        return None if name in self.missing else f"{self.folder.as_posix()}-bin/{name}"

    def probe(self, argv, **kwargs):
        self.probed.append(argv)
        return SimpleNamespace(returncode=int(argv[-2] in self.missing or "pyright" in self.missing and "from pyright" in argv[-1]), stdout=self.rustup)

    def run(self, argv, cwd, *, stdin=None, env=None, **kwargs):
        given, self.options = stdin.read().decode("utf-8") if stdin else "", kwargs
        self.started.append((argv, Path(cwd), env, given))
        code, text = self.answer(argv, given)
        return SubprocessResult(ok=code == 0, returncode=code, stdout=text.replace("\r\n", "\n") if code == 0 or not given else "",
                                stderr="" if code == 0 or not given else text)

    def lint(self, *files, **kwargs):
        return predone_checks.run_lint(self.folder, list(files), **kwargs)


COMPILE_CHECKS = True
_LINTERS = tuple(linter for linter in languages.LINTERS if not linter.compiles)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A project in which only the linters are looked for, not the compile checks."""
    bench = _Bench(tmp_path)
    monkeypatch.setattr(languages, "LINTERS", _LINTERS)
    monkeypatch.setattr("localm.plugins.coder.tools.shell.resolve_tool", bench.tool)
    monkeypatch.setattr("localm.plugins.coder.tools.diagnostics.find_ruff", lambda: bench.tool("ruff"))
    monkeypatch.setattr("localm.plugins.coder.pyenv.find_any_python", lambda cwd: PythonLookup(bench.tool("python3")))
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", bench.run)
    monkeypatch.setattr(predone_checks, "subprocess", SimpleNamespace(run=bench.probe, SubprocessError=subprocess.SubprocessError))
    monkeypatch.setenv("GRADLE_USER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAVEN_USER_HOME", str(tmp_path / "home"))
    bench.write({f"node_modules/.bin/{name}": "" for name in ("eslint", "biome", "prettier")})
    return bench


def _case(bench, name: str, which: int = 0):
    """Sets up *name* with its settings and its file; the program gives answer *which* of its case."""
    settings, file, *answers, found, broken = _CASES[name]
    bench.write({file: "x\n", **settings})
    bench.says(*answers[which])
    return file, [found, "", broken][which]


@pytest.mark.parametrize("name", _CASES)
def test_a_problem_in_a_changed_file_goes_to_the_agent(bench, name):
    file, said = _case(bench, name)
    run = bench.lint(file)
    assert (run.state, run.tools, run.notes) == ("failed", [name], []), run
    (found,) = run.findings
    assert found.startswith(said) and run.output.startswith(f"{name}:\n")
    # Only the empty lines between are left out of what the model gets.
    assert "\n".join(line for line in run.output.splitlines() if line.strip()) + "\n\nFix them" in lint_feedback(run)


@pytest.mark.parametrize("name", _CASES)
def test_a_clean_run_is_clean_and_starts_the_program_once(bench, name):
    run = bench.lint(_case(bench, name, 1)[0])
    file = _CASES[name][1]
    assert (run.state, run.notes) == (("silent", [f"{name} reported nothing for {file}; it does not say which files it looks at"]) if name in _SILENT else ("clean", []))
    assert not run.findings and len([given for *_, given in bench.started if not given]) == 1


@pytest.mark.parametrize("name", [name for name, case in _CASES.items() if case[4]])
def test_settings_that_cannot_be_used_are_not_clean(bench, name):
    file, said = _case(bench, name, 2)
    run = bench.lint(file)
    assert run.state == ("clean" if name == "biome" else "unavailable") and not run.findings and len(run.notes) == 1, run
    assert run.notes[0].startswith(f"{name} did not check {file}: ") and said.replace("ROOT", bench.folder.as_posix()) in run.notes[0]


@pytest.mark.parametrize("name", [*_CASES, *_FORMATTERS])
def test_a_linter_that_is_not_installed_is_named(bench, name):
    settings, file, *_ = {**_CASES, **_FORMATTERS}[name]
    bench.write({file: "x\n", **settings})
    bench.missing = {"golangci-lint", "cargo", "rustfmt", "gradle", "mvn", "dotnet", "clang-tidy", "clang-format", "mypy", "black", "ruff", "flake8", "pyright", "basedpyright", "ruby", "shellcheck", "shfmt", "pwsh", "powershell"}
    for folder in ("node_modules", "vendor"):
        shutil.rmtree(bench.folder / folder, ignore_errors=True)
    run = bench.lint(file)
    assert run.state == "unavailable" and not bench.started
    source = {"golangci-lint": "golangci-lint.run", "cargo": "rustup.rs", "rustfmt": "rustup.rs", "clang-format": "llvm.org", "clang-tidy": "llvm.org",
              "gradle": "gradle.org", "maven": "maven.apache.org", "dotnet": "dotnet.microsoft.com",
              "shellcheck": "shellcheck.net", "shfmt": "github.com/mvdan/sh", "pwsh": "github.com/PowerShell/PowerShell"}.get(predone_checks._BY_NAME[name].start)
    assert f"{name} did not check {file}: it is configured but not installed for this project" + (
        f". It comes from {source}" if source else "") in run.notes


@pytest.mark.parametrize("name", [*_CASES, *_FORMATTERS])
def test_a_project_without_its_settings_does_not_start_it(bench, name):
    settings, file, *_ = {**_CASES, **_FORMATTERS}[name]
    bench.write({file: "x\n", "package.json": "{}", "build.gradle": "// id 'checkstyle'\nplugins { id 'java' /* id 'com.diffplug.spotless' */ }\n", "Cargo.toml": '[package]\nedition = "2021"\n',
                 "pyproject.toml": "[project]\n", "setup.cfg": "[metadata]\n", ".editorconfig": "[*]\nindent_size = 4\n", "pom.xml": _POM.format("maven-compiler-plugin", ""),
                 ".config/dotnet-tools.json": '{"tools": {}}'})
    assert predone_checks.configured_linters(bench.folder) == [] == project_checks.folder_checks(bench.folder, None, linters_only=True)
    assert bench.lint(file).state == "unavailable" and not bench.started and not bench.probed


_LINE_ENDS = "--except Layout/EndOfLine " if sys.platform == "win32" else ""
# What is started, behind the program: it only checks, and it downloads nothing.
_STARTED = {
    "ruff": "ruff check --no-cache --no-fix --no-fix-only --output-format=concise bad.py", "flake8": "python3 -m flake8 --output-file= --format=default --benchmark bad.py",
    "basedpyright": "python3 -m basedpyright --baselinemode=discard --stats bad.py", "pyright": "python3 -m pyright --stats bad.py",
    "mypy": f"python3 -m mypy --show-column-numbers --no-color-output --no-install-types --interactive --cache-dir={os.devnull} bad.py",
    "eslint": "eslint --format NAMES bad.js", "biome": "biome lint --diagnostic-level=error bad.js",
    "golangci-lint": "golangci-lint run --fix=false --modules-download-mode=readonly --output.text.path=stdout --output.json.path= --output.tab.path= --output.html.path= --output.checkstyle.path= "
                     "--output.code-climate.path= --output.junit-xml.path= --output.teamcity.path= --output.sarif.path= --path-prefix= --issues-exit-code=1 --max-same-issues=0 --max-issues-per-linter=0 ./pkg",
    "clippy": "cargo clippy --locked --workspace --all-targets --message-format=json-render-diagnostics",
    "checkstyle": "gradle --offline -Porg.gradle.java.installations.auto-download=false --no-daemon --continue --console=plain --init-script GUARD -Pkotlin.project.persistent.dir=KOTLIN checkstyleMain checkstyleTest",
    "spotless": "gradle --offline -Porg.gradle.java.installations.auto-download=false --no-daemon --continue --console=plain --init-script GUARD -Pkotlin.project.persistent.dir=KOTLIN spotlessCheck",
    "ktlint": "gradle --offline -Porg.gradle.java.installations.auto-download=false --no-daemon --continue --console=plain --init-script GUARD -Pkotlin.project.persistent.dir=KOTLIN ktlintCheck",
    "detekt": "gradle --offline -Porg.gradle.java.installations.auto-download=false --no-daemon --continue --console=plain --init-script GUARD -Pkotlin.project.persistent.dir=KOTLIN detekt",
    "checkstyle (Maven)": "mvn -o -B -ntp -fae checkstyle:check -Dcheckstyle.output.file=${project.build.directory}/checkstyle-result.xml "
                          "-Dcheckstyle.output.rules.file=${project.build.directory}/checkstyle-rules.xml", "spotless (Maven)": "mvn -o -B -ntp -fae spotless:check -DspotlessFiles=.*src[/\\\\]A\\.java",
    "dotnet format": "dotnet format --verify-no-changes --no-restore --include my dir/b\u00e4d [x] (1).cs", "fantomas": "dotnet fantomas --check Bad.fs",
    "phpstan": "php vendor/bin/phpstan analyse --configuration=PHPSTAN --no-progress --error-format=raw --memory-limit=-1 src/A.php", "psalm": "php vendor/bin/psalm --no-progress --no-cache src/A.php",
    "php-cs-fixer": "php vendor/bin/php-cs-fixer fix --dry-run --path-mode=intersection --using-cache=no src/A.php",
    "phpcs": "php vendor/bin/phpcs -q --no-cache --report=emacs src/A.php", "pint": "php vendor/bin/pint --test src/A.php",
    "rubocop": f"ruby -S rubocop {_LINE_ENDS}--force-exclusion --cache false --format emacs --format simple lib/a.rb", "standardrb": f"ruby -S standardrb {_LINE_ENDS}--no-fix --force-exclusion --format emacs --format simple lib/a.rb",
    "clang-tidy": "clang-tidy --quiet -p BUILD bad.c", "black": "python3 -m black -q - --stdin-filename src/a.py", "prettier": "prettier --stdin-filepath src/a.js",
    "shellcheck": "shellcheck --format=gcc run.sh", "shfmt": "shfmt --filename=run.sh",
    "PSScriptAnalyzer": f"pwsh -NoProfile -NonInteractive -Command {predone_checks._analysis(['a.ps1'])}",
    "biome format": "biome format --stdin-file-path=src/a.js", "rustfmt": "rustfmt --edition 2015 --emit stdout", "clang-format": "clang-format --assume-filename=src/a.c",
}
_RUST, _NPM = {"RUSTUP_AUTO_INSTALL": "0", "CARGO_NET_OFFLINE": "true"}, {"npm_config_offline": "true"}
_ENV = {"golangci-lint": {"GOPROXY": "off", "GONOPROXY": "none", "GOTOOLCHAIN": "local"}, "clippy": _RUST, "rustfmt": _RUST, "spotless": _NPM, "spotless (Maven)": _NPM,
        "pyright": _NPM, "flake8": {"PYTHONDONTWRITEBYTECODE": "1"}, "mypy": {"PYTHONDONTWRITEBYTECODE": "1"}, "eslint": {"JITI_FS_CACHE": "false"},
        "pint": {"COLUMNS": "500"}, "rubocop": {"RUBOCOP_OPTS": "", "https_proxy": "http://127.0.0.1:9", "no_proxy": "", "BUNDLE_AUTO_INSTALL": "false"},
        "standardrb": {"https_proxy": "http://127.0.0.1:9", "no_proxy": "", "BUNDLE_AUTO_INSTALL": "false"}}
_GUARD = Path(languages.__file__).with_name("only_checks.gradle")


@pytest.mark.parametrize("name", _STARTED)
def test_it_only_checks_and_downloads_nothing(bench, name):
    settings, file, *_ = {**_CASES, **_FORMATTERS}[name]
    bench.write({file: "x\n", **settings})
    bench.lint(file)
    argv, folder, env = next(start for *start, given in bench.started if bool(given) == (name in _FORMATTERS))
    said = " ".join([argv[0].replace("\\", "/").rpartition("/")[2], *argv[1:]]).replace(str(bench.folder / "build"), "BUILD").replace(str(_GUARD), "GUARD").replace(
        str(_GUARD.with_name("names_files.cjs")), "NAMES").replace(str(bench.folder / "build" / "kotlin"), "KOTLIN").replace("BUILD" + os.sep + "kotlin", "KOTLIN")
    said = re.sub(r"(--configuration=)\S+phpstan\.neon", r"\1PHPSTAN", said)
    assert said == _STARTED[name] and folder == (bench.folder / "src" if name == "rustfmt" else bench.folder)
    assert _ENV.get(name, {}).items() <= env.items()
    assert (bench.folder / file).read_text(encoding="utf-8") == "x\n"


@pytest.mark.parametrize("name, code, text", [
    ("clippy", 101, "error: no matching package named `itoa` found\nlocation searched: crates.io index\nnote: offline mode (via `--offline`) can sometimes cause surprising resolution failures\n"),
    ("golangci-lint", 1, "pkg/fresh.go:3:8: could not import example.org/x (pkg/fresh.go:3:8: module lookup disabled by GOPROXY=off) (typecheck)\n1 issues:\n* typecheck: 1\n"),
    ("spotless", 1, _GRADLE_FAULT.format("Plugin [id: 'com.diffplug.spotless', version: '8.12.0'] was not found in any of the following sources:")),
    ("checkstyle (Maven)", 1, "[WARNING] The POM for x is missing\n\tCannot access central (https://repo.maven.apache.org/maven2) in offline mode and the artifact x has not been downloaded from it before.\n"),
])
def test_what_would_be_downloaded_first_is_not_checked(bench, name, code, text):
    file, _ = _case(bench, name)
    bench.says(code, text)
    run = bench.lint(file)
    assert (run.state, run.findings) == ("unavailable", frozenset())
    assert run.notes[0].startswith(f"{name} did not check {file}: it would have to download something first ("), run.notes


@pytest.mark.parametrize("name, wrapper, settings, kept", [
    ("detekt", "gradlew", "gradle/wrapper/gradle-wrapper.properties", "gradle-8.10-bin/7kmphdenxq63j0yv3x9tmwqgp/gradle-8.10/bin/gradle"),
    ("spotless (Maven)", "mvnw", ".mvn/wrapper/maven-wrapper.properties", "apache-maven-3.9.9/1a2b/bin/mvn"),
    ("spotless (Maven)", "mvnw", ".mvn/wrapper/maven-wrapper.properties", "apache-maven-3.9.9-bin/1a2b/apache-maven-3.9.9/bin/mvn")])
@pytest.mark.parametrize("place, said", [("home/wrapper/dists", "distributionBase=GRADLE_USER_HOME\n"), ("kept/here", "distributionBase=PROJECT\ndistributionPath=kept/here\n")])
def test_a_wrapper_script_that_would_download_is_not_started(bench, name, wrapper, settings, kept, place, said):
    file, _ = _case(bench, name, 1)
    version, end = kept.partition("/")[0].removesuffix("-bin"), ".cmd" if sys.platform == "win32" else ""
    bench.write({wrapper + end: "", settings: f"{said}distributionUrl=https\\://example.org/x/{version}-bin.zip\n",
                 f"{place}/{version}1-bin/1a2b/bin/{kept.rpartition('/')[2]}{end}": ""})
    run = bench.lint(file)
    assert not bench.started and f"{wrapper} would have to download" in run.notes[0]
    assert name not in project_checks.folder_checks(bench.folder, None, linters_only=True)
    bench.write({f"{place}/{kept}{end}": "", f"{place}/{version}-bin/{kept.split('/')[1]}/{version}-bin.zip.ok": ""})
    assert bench.lint(file).state in ("clean", "silent")
    argv = bench.started[0][0]
    assert str(bench.folder / place / kept) + end in (argv if isinstance(argv, str) else argv[0])


def test_ruff_gets_no_variable_that_settings_could_name_or_that_steers_it(bench, monkeypatch):
    for name in ("RUFF_OUTPUT_FILE", "RUFF_CACHE_DIR", "MY_TOKEN", "HOME", "Path", "PYTHONPATH", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(name, os.environ.get(name) or "x")
    file, _ = _case(bench, "ruff", 1)
    bench.lint(file)
    env = {name.upper() for name in bench.started[0][2]}
    assert {"PATH", "HOME", "PYTHONPATH", "LD_LIBRARY_PATH"} <= env and not env & {"RUFF_OUTPUT_FILE", "RUFF_CACHE_DIR", "MY_TOKEN"}
    file, _ = _case(bench, "flake8", 1)
    bench.lint(file)
    assert "MY_TOKEN" in bench.started[-1][2]


@pytest.mark.parametrize("code, said", [(4, "it would have to download Node first"), (1, "it is configured but not installed for this project"), (0, "")])
def test_pyright_is_not_started_where_it_would_fetch_node(bench, monkeypatch, code, said):
    bench.write({"pyrightconfig.json": "{}", "a.py": "x = 1\n"})
    monkeypatch.setattr(predone_checks.subprocess, "run", lambda argv, **kwargs: bench.probed.append(argv) or SimpleNamespace(returncode=code))
    run = bench.lint("a.py")
    assert all("--version" not in argv for argv in bench.probed) and "from pyright import node" in bench.probed[0][2]
    assert (run.state == "silent" and bench.started[0][2]["npm_config_offline"] == "true") if not said else (said in run.notes[0] and not bench.started)


@pytest.mark.parametrize("fetched, code", [(False, 4), (True, 0)])
def test_the_question_for_node_starts_no_download(tmp_path, fetched, code):
    kept = tmp_path / "nodeenv"
    (tmp_path / "pyright").mkdir()
    (tmp_path / "pyright" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pyright" / "node.py").write_text(f"import pathlib\nBINARIES_DIR = pathlib.Path({str(kept)!r})\n", encoding="utf-8")
    if fetched:
        write_exe_stub(kept / "node.exe")
    env = {**{k: v for k, v in os.environ.items() if k.upper() != "PATH"}, "PATH": str(tmp_path)}
    done = subprocess.run([sys.executable, "-S", "-c", predone_checks._NODE_FOR_PYRIGHT], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == code, done.stderr


# Findings in files the task did not touch, and what stands beside them.
@pytest.mark.parametrize("name, code, text, state", [
    ("golangci-lint", 1, "old.go:6:9: Error return value of `os.Open` is not checked (errcheck)\n1 issues:\n", "silent"),
    ("golangci-lint", 1, "./old.go:3:14: syntax error: unexpected {, expected ) (typecheck)\n1 issues:\n", "unavailable"),
    ("golangci-lint", 1, "services/api/pkg/fresh.go:6:9: Error return value of `os.Open` is not checked (errcheck)\n1 issues:\n", "unavailable"),
    ("clippy", 0, _CLIPPY.replace("src/lib.rs", "src/old.rs"), "silent"),
    ("clippy", 101, "error[E0308]: mismatched types\n --> src/old.rs:2:5\n\nerror: could not compile `demo` (lib) due to 1 previous error\n", "unavailable"),
    ("mypy", 2, "old.py:1:13: error: Expected `)`, found newline  [syntax]\nFound 1 error in 1 file (errors prevented further checking)\n", "unavailable"),
    ("mypy", 1, "old.py:1:13: error: Name 'x' is not defined  [name-defined]\nFound 1 error in 1 file (checked 1 source file)\n", "clean"),
    ("pyright", 0, "No source files found.\n0 errors, 0 warnings, 0 informations\n\nTotal files parsed and bound: 0\nTotal files checked: 0\n", "unavailable"),
    ("clang-tidy", 1, "ROOT/old.h:1:10: error: 'x.h' file not found [clang-diagnostic-error]\nFound compiler error(s).\n", "unavailable"),
    ("detekt", 1, "> Task :detekt FAILED\nROOT/src/Old.kt:6:16: This expression contains a magic number. [MagicNumber]\n", "silent"),
    ("checkstyle", 0, _CHECKSTYLE.format("", "WARN"), "silent"),
    ("checkstyle", 0, "> Task :compileJava NO-SOURCE\n> Task :checkstyleMain NO-SOURCE\n> Task :checkstyleTest NO-SOURCE\n", "silent"),
    ("spotless (Maven)", 0, "[INFO] BUILD SUCCESS\n", "silent"),
    ("fantomas", 0, "- Bad.fs was ignored by .fantomasignore.\n", "unavailable"),
    ("checkstyle (Maven)", 1, _MVN_CHECKSTYLE.format("sun_checks"), "unavailable"),
    ("dotnet format", 0, "Could not format 'ROOT/Demo.fsproj'. Format currently supports only C# and Visual Basic projects.\n", "unavailable"),
])
def test_a_run_without_a_problem_in_the_changed_files(bench, name, code, text, state):
    file, _ = _case(bench, name)
    bench.write({old: "x\n" for old in ("old.go", "src/old.rs", "old.py", "old.h", "src/Old.kt")})
    bench.says(code, text)
    run = bench.lint(file)
    assert (run.state, run.findings, len(run.notes)) == (state, frozenset(), int(state != "clean")), run


@pytest.mark.parametrize("name, text", [
    ("detekt", "> Task :detekt\nROOT/src/B.kt:6:16: This expression contains a magic number. [MagicNumber]\n"), ("checkstyle", _CHECKSTYLE.format("", "ERROR"))])
def test_a_problem_that_the_settings_let_pass_is_said(bench, name, text):
    file, _ = _case(bench, name)
    bench.says(0, text)
    run = bench.lint(file)
    assert (run.state, run.findings, run.notes) == ("clean", frozenset(), [f"{name} names problems in {file} that the settings of the project let pass"])


def _modules(bench, name: str) -> None:
    """A build with the modules core and web, each with src/A.java, that is set up for *name*."""
    settings, *_ = _CASES[name]
    bench.write({**settings, "settings.gradle": "include 'core', 'web'\n",
                 **{f"{folder}/{file}": text for folder in ("core", "web") for file, text in (
                     ("src/A.java", "x\n"), ("src/A.kt", "x\n"), ("build.gradle", ""), ("pom.xml", f"<parent><artifactId>demo</artifactId></parent><artifactId>{folder}</artifactId>"))}})


def _goal(plugin: str, module: str, text: str) -> str:
    return _GOAL.format(plugin, module) + "".join(f"[INFO] {line}\n" if line[0] not in "[A" else f"{line}\n" for line in text.splitlines())


@pytest.mark.parametrize("wrong", ["core", "web"])
def test_a_file_named_from_the_folder_of_its_module_is_found(bench, wrong):
    _modules(bench, "checkstyle (Maven)")
    bench.says(1, "".join(_goal("checkstyle", module, "Starting audit...\n" + "[ERROR] src/A.java:[2,17] (imports) AvoidStarImport: No star.\n" * (module == wrong) + "Audit done.")
                          for module in ("core", "web")))
    assert {found.partition(":")[0] for found in bench.lint("core/src/A.java", "web/src/A.java").findings} == {f"{wrong}/src/A.java"}


def _formatter(bench, name: str):
    """Sets up the formatter *name*, which writes the wanted text for its file and leaves any other text alone."""
    settings, file, text, wanted, _ = _FORMATTERS[name]
    bench.write({file: text, **settings})
    bench.answer = lambda argv, given: (0, wanted if given in (text, text + "\n") else given.rstrip("\n") + "\n")
    return file, text, wanted


def _of(name: str, run) -> list[str]:
    return [found for found in run.findings if f"the way {name} wants it" in found]


@pytest.mark.parametrize("name", _FORMATTERS)
def test_a_changed_file_is_written_the_way_the_formatter_wants_it(bench, name):
    file, text, wanted = _formatter(bench, name)
    run = bench.lint(file, before=lambda rel: "")
    assert [found.partition(" (lines")[0] for found in _of(name, run)] == [f"{file}: not formatted the way {name} wants it"] and run.state == "failed"
    assert f"\n-{text.splitlines()[0]}\n" in lint_feedback(run) and f"+{wanted.splitlines()[0]}\n" in lint_feedback(run)
    bench.write({file: wanted.replace("\n", "\r\n")})
    assert not _of(name, bench.lint(file, before=lambda rel: ""))


@pytest.mark.parametrize("name", _FORMATTERS)
def test_a_file_that_was_not_formatted_before_the_task_is_let_be(bench, name):
    file, text, wanted = _formatter(bench, name)
    assert not _of(name, bench.lint(file, before=lambda rel: text + "\n"))
    assert _of(name, bench.lint(file, before=lambda rel: wanted.replace("add", "sum")))
    assert not _of(name, unknown := bench.lint(file, before=lambda rel: None))
    assert f"{name} did not check {file}: its text before the task is not known" in unknown.notes


@pytest.mark.parametrize("name", _FORMATTERS)
def test_a_formatter_that_gives_no_text_did_not_check(bench, name):
    settings, file, text, _, broken = _FORMATTERS[name]
    bench.write({file: text, "src/b" + Path(file).suffix: text, **settings})
    bench.answer = lambda argv, given: (1, broken.replace("ROOT", bench.folder.as_posix()))
    run = bench.lint(file, "src/b" + Path(file).suffix)
    assert run.state == "unavailable" and not run.findings
    said = [note for note in run.notes if note.startswith(f"{name} did not check ")]
    assert len(said) == 1 and said[0].startswith(f"{name} did not check {file}, src/b{Path(file).suffix}: ")
    assert broken.replace("ROOT", bench.folder.as_posix()).strip() in run.notes[0]


def test_a_missing_line_break_at_the_end_is_a_problem(bench):
    file, _, wanted = _formatter(bench, "clang-format")
    bench.write({file: wanted.rstrip("\n")})
    bench.answer = lambda argv, given: (0, wanted)
    assert bench.lint(file).state == "failed"


@pytest.mark.parametrize("files, edition", [
    ({"Cargo.toml": '[package]\nedition = "2024"\n'}, "2024"), ({"Cargo.toml": "[package]\n"}, "2015"),
    ({"Cargo.toml": '[workspace.package]\nedition = "2024"\n', "src/Cargo.toml": "[package]\nedition.workspace = true\n"}, "2024"),
    ({"Cargo.toml": '[package]\nedition = "2018"\n', "src/Cargo.toml": '[package]\nedition = "2021"\n'}, "2021")])
def test_rustfmt_gets_the_edition_of_the_crate(bench, files, edition):
    file, *_ = _formatter(bench, "rustfmt")
    bench.write(files)
    bench.lint(file)
    assert bench.started[0][0][1:3] == ["--edition", edition]


@pytest.mark.parametrize("plugin, goal", [
    (_CONFIG, "checkstyle:check"),
    (f"<executions><execution><id>house-rules</id>{_CONFIG}<goals><goal>check</goal></goals></execution></executions>", "checkstyle:check@house-rules"),
    (f"<executions><execution><goals><goal>check</goal></goals>{_CONFIG}</execution></executions>", "checkstyle:check@default"),
    (f"{_CONFIG}<executions><execution><id>r</id><goals><goal>checkstyle</goal></goals></execution></executions>", "checkstyle:check"),
    ("", None), ("</plugin></plugins></build><reporting><plugins><plugin><artifactId>maven-checkstyle-plugin</artifactId>" + _CONFIG + "</plugin></plugins></reporting>", None)])
def test_maven_checks_with_the_rules_of_the_project(bench, plugin, goal):
    bench.write({"pom.xml": _POM.format("maven-checkstyle-plugin", plugin), "A.java": "x\n"})
    bench.lint("A.java")
    assert [argv[-3] for argv, *_ in bench.started] == ([goal] if goal else [])


def test_clang_tidy_needs_what_the_build_wrote(bench):
    file, _ = _case(bench, "clang-tidy")
    shutil.rmtree(bench.folder / "build")
    assert "it needs compile_commands.json" in bench.lint(file).notes[0] and not bench.started


@pytest.mark.parametrize("arguments, starts", [
    ('"command": "/usr/bin/cc -DX -Iinclude -MD -MT bad.c.o -MF bad.c.o.d -o bad.c.o -c bad.c"', True),
    ('"arguments": ["cc", "-MMD", "-MF", "x.d", "-save-temps", "-ftime-trace", "-c", "bad.c"]', True),
    ('"arguments": ["cc", "--serialize-diagnostics", "x.dia", "-c", "bad.c"]', False),
    ('"command": "gcc -Wp,-MMD,.bad.o.d -c bad.c"', False),
    ('"command": "clang -Xclang -dependency-file -Xclang x.d -c bad.c"', False),
    ('"command": "clang -gen-cdb-fragment-path out -c bad.c"', False),
])
def test_clang_tidy_starts_with_the_usual_database_and_not_with_one_that_writes(bench, arguments, starts):
    file, _ = _case(bench, "clang-tidy", 1)
    bench.write({"build/compile_commands.json": f'[{{"file": "bad.c", {arguments}}}]'})
    run = bench.lint(file)
    assert bool(bench.started) is starts and ("has it write a file" in run.notes[0]) is not starts


def test_a_plugin_in_a_module_of_gradle_counts(bench):
    bench.write({"settings.gradle": "include 'core'\n", "build.gradle": "", "core/build.gradle.kts": "plugins {\n    alias(libs.plugins.detekt)\n}\n"})
    assert predone_checks.configured_linters(bench.folder) == ["detekt"]


def test_a_silent_linter_is_stopped_and_the_others_go_on(bench, monkeypatch):
    bench.write({"a.py": "x = 1\n", "mypy.ini": "", ".flake8": ""})
    bench.says(0, "1          total files processed\n")
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", lambda argv, cwd, **kwargs: (
        SubprocessResult(ok=False, timed_out=True) if "mypy" in argv else bench.run(argv, cwd, **kwargs)))
    run = bench.lint("a.py")
    assert run.state == "unfinished" and run.notes == ["mypy did not check a.py: it printed nothing for 120s and was stopped"]


# --- a file counts as clean only when the program shows that it looked at it -------- #

@pytest.mark.parametrize("name, files, text, left", [
    ("eslint", {"bad.js": "", "skipped.js": ""}, "ROOT/bad.js\n\nROOT/skipped.js\n  0:0  warning  File ignored because of a matching ignore pattern. Use \"--no-ignore\" to disable file ignore settings\n",
     "skipped.js: it leaves this file out (File ignored because of a matching ignore pattern)"),
    ("eslint", {"bad.js": "", "other.js": ""}, "ROOT/bad.js\n", "other.js: it is not among the files it looked at"),
    ("flake8", {"a.py": "", "b.py": ""}, "1          total files processed\n", "a.py, b.py: it looked at 1 of 2 files"),
    ("mypy", {"a.py": "", "b.py": ""}, "Success: no issues found in 1 source file\n", "a.py, b.py: it looked at 1 of 2 files"),
    ("pyright", {"a.py": "", "b.py": ""}, "Total files checked: 1\n", "a.py, b.py: it looked at 1 of 2 files"),
    ("spotless (Maven)", {"src/A.java": "", "src/A.kt": ""}, _GOAL.format("spotless", "demo") + "[INFO] Spotless.Java is keeping 1 files clean\n[INFO] Spotless.Format is keeping 1 files clean\n",
     "src/A.java, src/A.kt: it looked at 1 of 2 files"),
])
def test_what_it_did_not_look_at_is_said(bench, name, files, text, left):
    bench.write({**_CASES[name][0], **files})
    bench.says(0, text)
    run = bench.lint(*files)
    assert not run.findings and run.notes == [f"{name} did not check {left}"], run
    assert run.state == ("clean" if name == "eslint" else "unavailable")


@pytest.mark.parametrize("name, ending, text", [("ruff", ".py", "warning: No Python files found under the given path(s)\nAll checks passed!\n"),
                                                ("biome", ".js", "lint \u2501\u2501\n\n  \u00d7 No files were processed in the specified paths.\n")])
def test_a_linter_that_does_not_name_what_it_leaves_out_gets_each_file_alone(bench, name, ending, text):
    bench.write({**_CASES[name][0], f"a{ending}": "x\n", f"b{ending}": "x\n"})
    good = "All checks passed!\nChecked 1 file in 2ms. No fixes applied.\n"
    bench.answer = lambda argv, given: (0, given.rstrip("\n") + "\n") if given else (int(name == "biome"), text) if argv[-1].startswith("b.") else (0, good)
    run = bench.lint(f"a{ending}", f"b{ending}")
    assert run.state == "clean" and len(run.notes) == 1 and run.notes[0].startswith(f"{name} did not check b{ending}: "), run
    assert [argv[-1] for argv, *_, given in bench.started if not given] == [f"a{ending}", f"b{ending}"]


_BENCHMARK = ("0.0145     seconds elapsed\n4          total logical lines processed\n275        logical lines processed per second\n6          total physical lines processed\n"
           "413        physical lines processed per second\n24         total tokens processed\n1654       tokens processed per second\n{0}          total files processed\n68         files processed per second\n")
_STATS = ("Loading configuration file at ROOT/pyrightconfig.json\nAuto-excluding **/node_modules\nAssuming Python version 3.12.3.final.0\nFound {0} source file\npyright 1.1.414\n"
          "0 errors, 0 warnings, 0 informations\nCompleted in 0.493sec\n\nAnalysis stats\nTotal files parsed and bound: 23\nTotal files checked: {0}\n\nTiming stats\n"
          "Find Source Files:    0sec\nRead Source Files:    0.01sec\nTokenize:             0.05sec\nCheck:                0.05sec\nDetect Cycles:        0sec\n")


@pytest.mark.parametrize("name, code, text", [
    ("flake8", 0, _BENCHMARK), ("pyright", 0, _STATS), ("basedpyright", 0, _STATS.replace("informations", "notes")),
    ("mypy", 1, "old.py:2:12: error: Incompatible return value type (got \"int\", expected \"str\")  [return-value]\nFound 1 error in 1 file (checked {0} source files)\n"),
    ("spotless (Maven)", 0, _GOAL.format("spotless", "demo") + "[INFO] Spotless.Java is keeping {0} files clean - 0 needs changes to be clean, {0} were already clean, 0 were skipped because caching determined they were already clean\n"),
])
def test_only_the_line_with_the_files_is_counted(bench, name, code, text):
    settings, file, *_ = _CASES[name]
    other = Path(file).with_name("skip" + Path(file).suffix).as_posix()
    bench.write({**settings, file: "x\n", other: "x\n", "old.py": "x\n"})
    bench.says(code, text.replace("{0}", "1"))
    assert bench.lint(file, other).notes == [f"{name} did not check {file}, {other}: it looked at 1 of 2 files"]
    bench.says(code, text.replace("{0}", "2"))
    run = bench.lint(file, other)
    assert (run.state, run.notes) == ("clean", [])


def test_clang_tidy_gets_each_file_with_its_own_settings(bench):
    """With both files at once it names no problem of bad.c when the folder of skip/skip.c has settings of its own."""
    bench.write({**_CASES["clang-tidy"][0], "bad.c": "x\n", "ok.c": "x\n", "skip/skip.c": "x\n", "skip/.clang-tidy": "Checks: '-*,readability-misleading-indentation'\n"})
    alone = ("1 warning generated.\nROOT/bad.c:2:16: warning: result of integer division used in a floating point context; possible loss of precision [bugprone-integer-division]\n"
             "    2 |     double r = a / b;\n      |                ^\n")
    together = "[1/2] Processing file ROOT/bad.c.\n1 warning generated.\n[2/2] Processing file ROOT/skip/skip.c.\n1 warning generated.\n"
    bench.answer = lambda argv, given: (0, (alone if argv[-2:-1] != ["bad.c"] and argv[-1] == "bad.c" else together if "bad.c" in argv else "").replace("ROOT", bench.folder.as_posix()))
    run = bench.lint("bad.c", "ok.c", "skip/skip.c")
    assert [argv[4:] for argv, *_ in bench.started] == [["bad.c"], ["ok.c"], ["skip/skip.c"]]
    assert run.state == "failed" and [found.partition(":")[0] for found in run.findings] == ["bad.c"]
    assert run.notes == ["clang-tidy reported nothing for ok.c, skip/skip.c; it does not say which files it looks at"]


@pytest.mark.parametrize("settings, flag, said", [
    ("run: {}\n", "--out-format", "its settings are written for version 1, and the program is version 2"),
    ('version: "2"\n', "--output.text.path", "its settings are written for version 2, and the program is version 1")])
def test_golangci_of_the_other_version_is_said_in_plain_words(bench, settings, flag, said):
    file, _ = _case(bench, "golangci-lint")
    bench.write({".golangci.yml": settings})
    bench.says(3, f"Error: unknown flag: {flag}\nThe command is terminated due to an error: unknown flag: {flag}\n")
    run = bench.lint(file)
    assert (run.state, run.notes) == ("unavailable", [f"golangci-lint did not check {file}: {said}"])


@pytest.mark.parametrize("name, ending, line", [
    ("mypy", ".py", '{}:1: error: Unused "type: ignore" comment  [unused-ignore]\n'),
    ("golangci-lint", ".go", "{}:9: the line is 140 characters long, which exceeds the maximum of 120 characters. (lll)\n"),
    ("golangci-lint", ".go", "{}:12: File is not `gofmt`-ed with `-s` (gofmt)\n")])
def test_a_problem_without_a_column_is_one(bench, name, ending, line):
    files = [f"{stem}{ending}" for stem in ("a", "b", "old")]
    bench.write({**_CASES[name][0], **dict.fromkeys(files, "x\n")})
    found = f"a{ending}: {line.partition(': ')[2].strip()}"
    end = "Found 1 error in 1 file (checked {} source files)\n"
    # Alone, beside a problem in a file the task did not change, and in one it did.
    bench.says(1, line.format(files[0]) + end.format(1))
    run = bench.lint(files[0])
    assert (run.state, run.findings, run.notes) == ("failed", {found}, [])
    bench.says(1, line.format(files[0]) + f"{files[2]}:3:1: error: No.  [misc]\n" + end.format(1))
    run = bench.lint(files[0])
    assert (run.state, run.findings, run.notes) == ("failed", {found}, [])
    bench.says(1, line.format(files[0]) + f"{files[1]}:3:1: error: No.  [misc]\n" + end.format(2))
    run = bench.lint(*files[:2])
    assert (run.state, run.findings, run.notes) == ("failed", {found, f"{files[1]}: error: No.  [misc]"}, [])


@pytest.mark.parametrize("beside", ["", "old.py:3:1: error: No.  [misc]\n"])
def test_a_file_named_in_a_line_that_cannot_be_read_is_not_clean(bench, beside):
    file, _ = _case(bench, "mypy")
    bench.write({"old.py": "x\n"})
    bench.says(1, f"{file}:9: something new\n{beside}Found 1 error in 1 file (checked 1 source file)\n")
    run = bench.lint(file)
    assert (run.state, run.notes) == ("unavailable", [f"mypy names {file} in a line that cannot be read: {file}:9: something new"])
    bench.says(1, f"{file}:9: note: Revealed type\nold.py:3:1: error: No.  [misc]\nFound 1 error in 1 file (checked 1 source file)\n")
    assert bench.lint(file).state == "clean"


def test_a_unit_that_is_nested_too_deep_is_no_answer_of_clippy(bench):
    file, _ = _case(bench, "clippy")
    bench.answer = lambda argv, given: (0, '{"reason":' + "[" * 200_000 + "\n")
    run = bench.lint(file)
    assert run.state != "clean" and not run.findings and "nested too deeply" in run.notes[0]


def test_clippy_has_looked_only_at_the_files_of_its_own_units(bench):
    """Another run of cargo, with a feature that clippy does not use, has read src/fast.rs."""
    file, _ = _case(bench, "clippy", 1)
    bench.write({"src/fast.rs": "x\n", "target/debug/deps/demo-1a.d": f"target/x.rmeta: {file}\n\n{file}:\n", "target/debug/deps/demo-2b.d": "target/y.rmeta: src/fast.rs\n\nsrc/fast.rs:\n"})
    for name in (file, "src/fast.rs"):
        _age(bench, name, 10)
    bench.says(0, _unit(bench, "demo-1a") + "    Finished\n")
    run = bench.lint(file, "src/fast.rs")
    assert (run.state, run.notes) == ("clean", ["clippy did not check src/fast.rs: it is not among the files it looked at"])
    # A newer cargo keeps both files of a unit in a folder of its own.
    bench.write({"target/debug/build/demo/3c/out/demo-3c.d": f"target/x.rmeta: {file}\n\n{file}:\n"})
    bench.says(0, _unit(bench, "demo-3c", place="build/demo/3c/out/lib{}.rmeta") + "    Finished\n")
    assert bench.lint(file).state == "clean"
    # Without a unit it says nothing about the files.
    bench.says(0, "    Finished\n")
    assert bench.lint(file).state == "silent"
    # Its lines about units are no reason.
    bench.says(101, _unit(bench, "serde-error-1a") + "error: no matching thing\n")
    assert bench.lint(file).notes == [f"clippy did not check {file}: error: no matching thing"]


@pytest.mark.parametrize("program, listed", [("build-script-build", "build_script_build-5e.d"), ("out/build_script_build.exe", "out/build_script_build.d")])
def test_clippy_has_looked_at_a_build_script_and_its_modules(bench, program, listed):
    _case(bench, "clippy", 1)
    bench.write({"build.rs": "x\n", "build/gen.rs": "x\n", f"target/debug/build/demo-5e/{listed}": "target/x: build.rs build/gen.rs\n\nbuild/gen.rs:\n"})
    bench.says(0, _unit(bench, "demo-1a") + _unit(bench, "", "build.rs", f"build/demo-5e/{program}", "custom-build", test=False) + "    Finished\n")
    run = bench.lint("build.rs", "build/gen.rs")
    assert (run.state, run.notes) == ("clean", [])


@pytest.mark.parametrize("tested, note", [(True, "clippy did not check util/build.rs, util/src/deep.rs, util/src/lib.rs: its crate is no part of the workspace"),
                                          (False, "clippy reported nothing for util/build.rs, util/src/deep.rs, util/src/lib.rs; it does not say which files it looks at")])
def test_clippy_does_not_look_at_a_crate_outside_the_workspace(bench, tested, note):
    """Cargo builds the library of such a crate, and never its tests."""
    file, _ = _case(bench, "clippy", 1)
    others = ["util/build.rs", "util/src/deep.rs", "util/src/lib.rs"]
    bench.write({**dict.fromkeys(others, "x\n"), "target/debug/deps/util-2b.d": "target/y.rmeta: util/src/lib.rs\n\nutil/src/lib.rs:\nutil/src/deep.rs:\n"})
    util = (_unit(bench, "util-2b", "util/src/lib.rs", package="util", test=False, tested=tested)
            + _unit(bench, "", "util/build.rs", "build/util-5e/build-script-build", "custom-build", "util", False, False))
    bench.says(0, util + _unit(bench, "demo-1a", file) + "    Finished\n")
    assert bench.lint(*others).notes == [note]
    run = bench.lint(file, *others)
    assert (run.state, run.notes) == ("clean" if tested else "silent", [note])
    # A library of the workspace without tests of its own beside its program, which is only checked.
    bench.says(0, util + _unit(bench, "util-7c", "util/src/main.rs", kind="bin", package="util", test=False) + "    Finished\n")
    assert bench.lint("util/src/deep.rs").state == "clean"


def test_a_program_that_cargo_builds_for_another_crate_shows_no_part_of_the_workspace(bench):
    file, _ = _case(bench, "clippy", 1)
    bench.write({"tool/src/main.rs": "x\n"})
    bench.says(0, _unit(bench, "demo-1a", file) + _unit(bench, "tool-2b", "tool/src/main.rs", "deps/artifact/{}/bin/tool", "bin", "tool", False) + "    Finished\n")
    assert bench.lint("tool/src/main.rs").notes == ["clippy did not check tool/src/main.rs: its crate is no part of the workspace"]


def test_a_library_without_tests_in_the_folder_of_the_project_is_part_of_the_workspace(bench):
    file, _ = _case(bench, "clippy", 1)
    bench.says(0, _unit(bench, "demo-1a", file, test=False, tested=False) + "    Finished\n")
    run = bench.lint(file)
    assert (run.state, run.notes) == ("clean", [])


@pytest.mark.parametrize("error, note", [
    ("error: failed to run custom build command for `other v0.1.0`", "clippy did not check util/src/lib.rs: error: failed to run custom build command for `other v0.1.0`"),
    ("error: something new", "clippy reported nothing for util/src/lib.rs; it does not say which files it looks at")])
def test_a_build_that_broke_off_does_not_show_a_crate_outside_the_workspace(bench, error, note):
    """The tests of util were not begun when the build broke off."""
    file, _ = _case(bench, "clippy", 1)
    bench.write({"util/src/lib.rs": "x\n"})
    bench.says(101, _unit(bench, "util-2b", "util/src/lib.rs", package="util", test=False, done=False) + f"warning: unused variable: `x`\n --> {file}:1:1\n  |\n\n{error}\n")
    run = bench.lint(file, "util/src/lib.rs")
    assert (run.state, run.notes) == ("failed", [note])


@pytest.mark.parametrize("name, stem", [("eslint", "src/components/checkout/PaymentMethodSelector{}.js"), ("spotless (Maven)", "src/main/java/checkout/PaymentMethodSelector{}.java")])
def test_more_files_than_a_command_line_takes_are_handed_over_in_parts(bench, name, stem):
    files = [stem.format(number) for number in range(170)]
    bench.write({**_CASES[name][0], **dict.fromkeys(files, "x\n")})
    bench.answer = lambda argv, given: (0, "\n".join((bench.folder / file).as_posix() for file in argv[3:]) if name == "eslint" else f"[INFO] Spotless.Java is keeping {argv[-1].count(',') + 1} files clean\n")
    run = bench.lint(*files)
    assert (run.state, run.notes) == ("clean", []) and len(bench.started) > 1
    assert all(len(" ".join(argv)) < 8000 for argv, *_ in bench.started)
    assert sum(len(argv[3:]) if name == "eslint" else argv[-1].count(",") + 1 for argv, *_ in bench.started) == 170


@pytest.mark.parametrize("name", _FORMATTERS)
@pytest.mark.parametrize("existed", [False, True])
def test_a_formatter_that_gives_no_text_back_did_not_check(bench, name, existed):
    file, text, _ = _formatter(bench, name)
    bench.answer = lambda argv, given: (0, "")
    run = bench.lint(file, before=lambda rel: text if existed else "")
    assert not run.findings and f"{name} did not check {file}: it gives no text back for this file, so it does not format it" in run.notes


@pytest.mark.parametrize("key, ends", [("cache-dir", ["a.py", "--no-cache"]), ("\"cache_dir\"", ["a.py", "--no-cache"]), ("extend-exclude", ["--stdin-filename", "a.py"])])
def test_black_uses_no_cache_that_its_settings_put_into_the_project(bench, key, ends):
    bench.write({"a.py": "x = 1\n", "pyproject.toml": f"[tool.black]\n{key} = '.bc'\n"})
    bench.lint("a.py")
    assert bench.started[0][0][-2:] == ends


@pytest.mark.parametrize("section, key", [("tool.pytest.ini_options", "cache_dir"), ("tool.mypy", "cache_dir"), ("tool.ruff", "cache-dir")])
def test_the_cache_of_another_program_is_nothing_to_black(bench, section, key):
    """An older Black does not know the option that keeps it from a cache."""
    bench.write({"a.py": "x = 1\n", "pyproject.toml": f"[tool.black]\nline-length = 100\n\n[{section}]\n{key} = '.bc'\n"})
    bench.lint("a.py")
    (argv,) = {tuple(argv) for argv, *_ in bench.started if "black" in argv and "-q" in argv}
    assert argv[-2:] == ("--stdin-filename", "a.py")


def _unit(bench, name: str, source: str = "src/main.rs", place: str = "deps/lib{}.rmeta", kind: str = "lib", package: str = "demo", test: bool = True, tested: bool = True, done: bool = True) -> str:
    """What cargo says about the unit *name* of *package* that was up to date, and at the end. *test* is a build of its tests,
    *tested* whether its settings let it have some, *done* whether the whole build went through."""
    kept, first = (str(bench.folder / path) for path in (f"target/debug/{place.format(name)}", source))
    said = {"reason": "compiler-artifact", "package_id": f"path+file:///x/{package}#0.1.0", "manifest_path": str(bench.folder / ("" if package == "demo" else package) / "Cargo.toml"), "target": {"kind": [kind], "src_path": first, "test": tested and kind != "custom-build"},
            "profile": {"test": test}, "filenames": [kept], "fresh": True}
    return "".join(json.dumps(line, separators=(",", ":")) + "\n" for line in (said, {"reason": "build-finished", "success": done}))


def _age(bench, name: str, seconds: int) -> None:
    """Sets the time of the last change of the file *name* to *seconds* after a fixed moment."""
    os.utime(bench.folder / name, (1_700_000_000 + seconds, 1_700_000_000 + seconds))


@pytest.mark.parametrize("name, record, form, code", [
    ("clippy", "target/debug/deps/demo-1a2b.d", "target/debug/deps/libdemo-1a2b.rmeta: src/lib.rs {0}\n\nsrc/lib.rs:\n{0}:\n", 0),
    ("checkstyle", "build/reports/checkstyle/main.xml", '<checkstyle version="14.5.0">\n<file name="ROOT/src/lib.rs">\n</file>\n<file name="ROOT/{0}">\n</file>\n</checkstyle>\n', 0),
    ("checkstyle (Maven)", "target/checkstyle-result.xml", '<checkstyle version="9.3">\n<file name="ROOT/{0}">\n</file>\n</checkstyle>\n', 0),
])
def test_what_it_writes_into_the_build_folder_shows_what_it_looked_at(bench, name, record, form, code):
    first, _ = _case(bench, name, 1)
    file, other = (Path(first).parent / f"{stem}{Path(first).suffix}" for stem in ("my file", "fresh"))
    shown = file.as_posix().replace(" ", "\\ ") if name == "clippy" else file.as_posix()
    bench.write({file.as_posix(): "x\n", other.as_posix(): "x\n", record: form.format(shown).replace("ROOT", bench.folder.as_posix())})
    for changed in (first, file, other):
        _age(bench, changed, 10)
    _age(bench, record, 20)
    if name == "clippy":
        bench.says(0, _unit(bench, "demo-1a2b"))
    assert bench.lint(file.as_posix()).state == "clean"
    run = bench.lint(file.as_posix(), other.as_posix())
    assert run.state == "clean" and run.notes == [f"{name} did not check {other.as_posix()}: it is not among the files it looked at"], run
    _age(bench, file.as_posix(), 30)
    # Cargo itself says that a unit is up to date.
    assert bench.lint(file.as_posix()).state == ("clean" if name == "clippy" else "silent")


@pytest.mark.parametrize("name", _FORMATTERS)
def test_a_formatter_that_changes_no_text_did_not_check_the_file(bench, name):
    file, *_ = _formatter(bench, name)
    bench.answer = lambda argv, given: (0, given)
    run = bench.lint(file)
    assert f"{name} did not check {file}: it gives every text of this file back as it is, so it does not format it" in run.notes and not _of(name, run), run


@pytest.mark.parametrize("text, findings", [
    ("sub\\deep.js:2:3 lint/suspicious/noDebugger  FIXABLE  \u2501\u2501\u2501\n\n  \u00d7 This is an unexpected use of the debugger statement.\n  \n",
     [("sub\\deep.js", "lint/suspicious/noDebugger This is an unexpected use of the debugger statement.")]),
    ("my dir/b\u00e4d, (1).ts:1:17 lint/suspicious/noExplicitAny \u2501\u2501\n\n  ! Unexpected any. Specify a different type.\n",
     [("my dir/b\u00e4d, (1).ts", "lint/suspicious/noExplicitAny Unexpected any. Specify a different type.")]),
    ("lint \u2501\u2501\u2501\n\n  \u00d7 Some errors were emitted while running checks.\n", [])])
def test_the_file_that_biome_names_is_read(text, findings):
    assert [found[:2] for found in predone_checks._reported(predone_checks._BY_NAME["biome"], text)] == findings


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_formatter_for_eslint_names_every_file(tmp_path):
    (tmp_path / "ask.cjs").write_text("const names = require(process.argv[2]);\nconsole.log(names([{filePath: '/w/a.js', messages: []}, {filePath: '/w/b.js', messages: ["
                                      "{ruleId: 'no-undef', severity: 2, message: \"'x' is\\n not defined.\", line: 3, column: 1}, {ruleId: 'x', severity: 1, message: 'a warning', line: 1, column: 1}]},"
                                      "{filePath: '/w/c.js', messages: [{ruleId: null, severity: 1, message: 'File ignored because of x. Use y'}]}]));\n", encoding="utf-8")
    done = subprocess.run([shutil.which("node"), str(tmp_path / "ask.cjs"), str(_GUARD.with_name("names_files.cjs"))], capture_output=True, text=True, timeout=60)
    assert done.stdout.splitlines() == ["/w/a.js", "", "/w/b.js", "  3:1  error  'x' is not defined.  no-undef", "", "/w/c.js", "  0:0  warning  File ignored because of x. Use y"], done.stderr


# --- the files of the project before and after ------------------------------------- #

@pytest.mark.parametrize("change", ["added", "changed", "removed"])
def test_a_linter_during_which_files_change_starts_once_more_in_the_session(bench, change):
    file, _ = _case(bench, "mypy")
    bench.write({"notes1.txt": "x\n", "notes2.txt": "x\n", "ruff.toml": "", "build/out.txt": "x\n"})
    answer, rounds = bench.answer, []

    def writes(argv, given):
        if "mypy" in argv:
            rounds.append(1)
            name = f"notes{len(rounds)}.txt"
            bench.write({"build/report.txt": "x" * len(rounds), **({f"new/{name}": "x\n"} if change == "added" else {name: "another text\n"} if change == "changed" else {})})
            if change == "removed":
                (bench.folder / name).unlink()
            return answer(argv, given)
        return 0, "All checks passed!\n"
    bench.answer, watch, told = writes, predone_checks.Watch(), []
    where = "new/" if change == "added" else ""
    for number, more in ((1, ""), (2, " It is not started again in this session.")):
        run = bench.lint(file, watch=watch, wrote=lambda name, files: told.append((name, files)))
        # What it found counts: it was not asked about the file that changed.
        assert (run.state, len(run.findings), run.notes) == ("failed", 1, [f"files changed while mypy ran: {where}notes{number}.txt.{more}"])
        assert told[-1] == ("mypy", [f"{where}notes{number}.txt"])
    bench.started.clear()
    assert bench.lint(file, watch=watch).notes == [f"mypy did not check {file}: files changed while it ran earlier in this session, so it is not started again"]
    assert bench.started and all("mypy" not in argv for argv, *_ in bench.started)


def test_a_linter_that_changed_a_file_it_was_asked_about_is_not_started_again(bench):
    file, _ = _case(bench, "mypy")
    answer, watch = bench.answer, predone_checks.Watch()
    bench.answer = lambda argv, given: bench.write({file: "another text\n"}) or answer(argv, given)
    run = bench.lint(file, watch=watch)
    assert (run.state, run.findings) == ("unavailable", frozenset())
    assert run.notes == [f"files changed while mypy ran: {file}. It was asked about one of them, so what it found does not count. It is not started again in this session."]
    bench.started.clear()
    assert "so it is not started again" in bench.lint(file, watch=watch).notes[0] and not bench.started


@pytest.mark.parametrize("git", [False, True], ids=["no git", "git"])
def test_the_folders_of_editors_are_compared_only_where_git_keeps_the_file(bench, git):
    file, _ = _case(bench, "mypy", 1)
    places = [".idea/workspace.xml", ".next/server.js", ".nuxt/a.js", ".vscode/settings.json"]
    bench.write(dict.fromkeys(places, "one\n"))
    if git:
        _git(bench.folder, "init", "-q")
        _git(bench.folder, "add", places[0])
    answer, told = bench.answer, []
    bench.answer = lambda argv, given: bench.write(dict.fromkeys(places, "another text\n")) or answer(argv, given)
    bench.lint(file, wrote=lambda name, files: told.append(files))
    assert told == ([places[:1]] if git else [])


def test_a_stop_ends_the_first_look_at_the_project(bench):
    bench.write({"a.py": "x = 1\n", ".flake8": ""})
    run = bench.lint("a.py", cancel=lambda: True)
    assert (run.state, run.notes) == ("unfinished", ["stopped before flake8 ran"]) and not bench.started


def test_one_look_reads_only_so_much(bench, monkeypatch):
    bench.write({"a.txt": "one\n", "b.txt": "one\n"})
    monkeypatch.setattr(predone_checks.Watch, "_MOST_BYTES", 5)
    seen = [content for file, content in predone_checks.Watch().look(bench.folder).items() if file.endswith(".txt")]
    assert sorted(isinstance(content, bytes) for content in seen) == [False, True]


@pytest.mark.parametrize("late", ["the first look", "the last look", "what git keeps", "a repository inside"])
def test_two_looks_that_git_answered_differently_are_not_compared(bench, monkeypatch, late):
    file, _ = _case(bench, "mypy")
    bench.write({".env": "x\n", "inner/.git/HEAD": "x\n", "inner/notes.txt": "x\n"})
    asked = []

    def git(args, cwd, **kwargs):
        if "-i" in args and Path(cwd).name == "inner":
            return SimpleNamespace(returncode=0, timed_out=late == "a repository inside", stdout="")
        if "-i" in args:
            asked.append(1)
            slow = late == ("the first look" if len(asked) == 1 else "the last look")
            return SimpleNamespace(returncode=0, timed_out=slow, stdout="" if slow else ".env\0")
        return SimpleNamespace(returncode=0, timed_out=late == "what git keeps", stdout="")
    monkeypatch.setattr("localm.plugins.coder.tools.git.run_git", git)
    watch, told = predone_checks.Watch(), []
    run = bench.lint(file, watch=watch, wrote=lambda name, files: told.append(files))
    assert run.state == "failed" and not told and not watch.barred | watch.changed
    assert run.notes == ["whether files changed while mypy ran is not known: the project has too many, or git did not answer"]


def test_a_stopped_linter_is_compared_too(bench):
    file, _ = _case(bench, "mypy")
    bench.answer = lambda argv, given: bench.write({"new.txt": "x\n"}) or (0, "")
    bench.write({"b.py": "x\n", ".ruff.toml": ""})
    shutil.rmtree(bench.folder / "node_modules")
    run = bench.lint(file, "b.py", cancel=lambda: bool(bench.started))
    assert run.state == "unfinished" and run.notes[-2:] == ["stopped while ruff ran", "files changed while ruff ran: new.txt."]


def test_a_run_that_breaks_off_is_compared_too(bench):
    file, _ = _case(bench, "checkstyle")

    def broken(argv, given):
        bench.write({"src/main/java/demo/half-written.txt": "x"})
        raise KeyboardInterrupt
    bench.answer, told = broken, []
    with pytest.raises(KeyboardInterrupt):
        bench.lint(file, wrote=lambda name, files: told.append((name, files)))
    assert told == [("checkstyle", ["src/main/java/demo/half-written.txt"])]


def _git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=folder, check=True, capture_output=True)


# Where code of a project wrote without saying so: a script of the settings, an included build, a source folder called build, a task
# that names no output, an extension of Maven, a target of MSBuild.
@pytest.mark.parametrize("git", [False, True], ids=["no git", "git"])
@pytest.mark.parametrize("name, place, there", [
    ("checkstyle", "src/main/java/demo/Bad.java", True),
    ("checkstyle", "lib/src/main/java/lib/Lib.java", True),
    ("checkstyle", "buildSrc/src/main/java/build/Helper.java", True),
    ("checkstyle", "buildSrc/src/main/java/build/Fresh.java", False),
    ("checkstyle", "src/main/java/demo/half-written.txt", False),
    ("checkstyle (Maven)", ".profiler/profiler-report.html", False),
    ("dotnet format", "from_directory.txt", False),
    ("dotnet format", "src/bin/tool.txt", True),
])
def test_what_code_of_the_project_writes_is_named(bench, name, place, there, git):
    file, _ = _case(bench, name)
    bench.write({"buildSrc/build.gradle": "", **({place: "one\n"} if there else {})})
    if git:
        _git(bench.folder, "init", "-q")
        _git(bench.folder, "add", "-A")
    bench.answer, told = lambda argv, given: bench.write({place: "another text\n"}) or (0, ""), []
    run = bench.lint(file, wrote=lambda name, files: told.append((name, files)))
    assert told == [(name, [place])] and run.notes[-1] == f"files changed while {name} ran: {place}."


@pytest.mark.parametrize("git, place, there, named", [
    (True, "app/build/kept.txt", True, True), (True, "app/build/made.txt", False, False), (True, "app/target/kept.txt", True, True),
    (True, "ignored/made.txt", False, False), (False, "app/build/made.txt", False, False), (False, "build/made.txt", False, False),
    (False, "buildSrc/build/made.txt", False, False), (False, "App/bin/Debug/App.dll", False, False), (False, "App/obj/project.assets.json", False, False),
    (False, "notes/build/kept.txt", True, True)])
def test_what_a_build_writes_into_its_own_folders_is_no_change(bench, git, place, there, named):
    file, _ = _case(bench, "checkstyle")
    bench.write({"app/build.gradle": "", "App/App.csproj": "", ".gitignore": "ignored/\n", **({place: "one\n"} if there else {})})
    if git:
        _git(bench.folder, "init", "-q")
        _git(bench.folder, "add", "-A", "-f")
    bench.answer, told = lambda argv, given: bench.write({place: "another text\n"}) or (0, ""), []
    bench.lint(file, wrote=lambda name, files: told.append(files))
    assert told == ([[place]] if named else [])


def test_the_content_decides_and_is_read_only_where_size_or_time_differ(bench, monkeypatch):
    bench.write({"a.txt": "one\n", "b.txt": "one\n"})
    watch, read, real = predone_checks.Watch(), [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda path: read.append(path.name) or real(path))
    first = watch.look(bench.folder)
    assert {"a.txt", "b.txt"} <= set(read)
    read.clear()
    assert watch.look(bench.folder) == first and not read
    os.utime(bench.folder / "a.txt", (1_700_000_000, 1_700_000_000))
    assert watch.look(bench.folder) == first and read == ["a.txt"]
    bench.write({"a.txt": "two\n"})
    os.utime(bench.folder / "a.txt", (1_700_000_100, 1_700_000_100))
    assert watch.look(bench.folder) != first


# --- what the person is told, and what stays the agent's own --------------------------- #

_OLD, _OWN = "one\ntwo\nthree\nfour\nfive\n", "one\ntwo\nTHREE\nfour\nfive\n"


def _task_with_a_check_that_writes(bench, files: dict, name: str = "checkstyle", **kwargs):
    """An agent that changed the third line of src/A.java, after which the check wrote *files*, and its answer."""
    _case(bench, name)
    bench.write({"src/A.java": _OLD.replace("\n", os.linesep)})
    bench.answer = lambda argv, given: bench.write({file: text.replace("\n", os.linesep) for file, text in files.items()}) or (0, "")
    events: list = []
    agent = _make_agent(bench.folder, on_event=lambda event: events.append(event), **kwargs)
    result, _ = _run(agent, "change the third line", [_call("read_file", path="src/A.java"), _call("write_file", path="src/A.java", content=_OWN), "Done."])
    return agent, result, events


def test_a_file_that_another_program_holds_shut_after_the_check_does_not_cost_the_answer(bench, monkeypatch):
    real = Path.read_bytes

    def read(path):
        if path.name == "A.java" and (bench.folder / "src/X.java").exists():
            raise PermissionError(13, "in use")
        return real(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    agent, result, _ = _task_with_a_check_that_writes(bench, {"src/A.java": _OWN + "// more\n", "src/X.java": "x\n"})
    assert result.startswith("Done.") and "src/X.java" in result
    assert agent._bytes_of_own_files() == {}


def test_the_person_is_told_what_a_check_changed_and_it_is_no_change_of_the_agent(bench):
    agent, result, events = _task_with_a_check_that_writes(bench, {"src/X.java": "x\n"})
    said = "While checkstyle ran, files changed: src/X.java. This can come from the project's own build, or from somebody who saved them meanwhile."
    assert f"\n\n[{said}" in result
    assert [(event.get("code"), event.get("name"), event.get("file")) for event in events if said in str(event.get("text")) and event.get("code")] == [("changed_by_build", "checkstyle", "src/X.java")]
    assert agent._run_end.tests()["by_check"] == ["src/X.java"]
    assert [file["path"] for file in agent.changed_files()] == ["src/A.java"] and "X.java" not in agent.session_diff()
    agent.undo()
    assert (bench.folder / "src/A.java").read_text("utf-8") == _OLD and (bench.folder / "src/X.java").is_file()


def test_the_next_task_does_not_name_it_again(bench):
    agent, _, _ = _task_with_a_check_that_writes(bench, {"src/X.java": "x\n"})
    result, _ = _run(agent, "what is in the file?", ["Five lines."])
    assert "files changed" not in result and agent._run_end.tests()["by_check"] == []


@pytest.mark.parametrize("after, undone, own", [
    # In another line, in the line of the agent, and both.
    ("one;\ntwo\nTHREE\nfour\nfive\n", "one;\ntwo\nthree\nfour\nfive\n", ["-three", "+THREE"]),
    ("one\ntwo\nThree;\nfour\nfive\n", _OLD, ["-three", "+Three;"]),
    ("one\ntwo\nThree;\nfour\nFIVE\n", "one\ntwo\nthree\nfour\nFIVE\n", ["-three", "+Three;"]),
])
def test_undo_takes_back_only_the_change_of_the_agent(bench, after, undone, own):
    agent, result, _ = _task_with_a_check_that_writes(bench, {"src/A.java": after})
    assert "While checkstyle ran, files changed: src/A.java." in result
    assert [line for line in agent.session_diff().splitlines() if line[:1] in "+-" and line[:3] not in ("+++", "---")] == own
    agent.undo()
    assert (bench.folder / "src/A.java").read_text("utf-8") == undone


@pytest.mark.parametrize("base, first, second, both", [
    (b"a\r\nB\r\nc\r\nd", b"a\nb\nc\nd", b"a\nB\nc\nD\n", b"a\nb\nc\nD\n"),       # other line endings
    (b"a\nB\n", b"a\r\nb\n", b"A\nB\n", b"a\r\nb\n"),                           # two kinds of them
    (b"a\nb\n", b"a\nb\n", b"", b""), (b"", b"", b"new\n", b"new\n"), (b"\xff\x00\nx\ny\n", b"\xff\x00\nz\ny\n", b"\xff\x01\nx\ny\nk\n", b"\xff\x00\nz\ny\nk\n"),
])
def test_two_changes_of_one_text(base, first, second, both):
    assert with_both(base, first, second) == both


def test_undo_brings_back_the_lines_of_a_file_that_was_half_written(bench):
    agent, _, _ = _task_with_a_check_that_writes(bench, {"src/A.java": "one\ntwo\nTHREE\nfour\nfi"})
    assert [line for line in agent.session_diff().splitlines() if line in ("-three", "+THREE", "-five", "+fi")] == ["-three", "+THREE"]
    agent.undo()
    assert (bench.folder / "src/A.java").read_text("utf-8") == "one\ntwo\nthree\nfour\nfive\n"


def test_undo_brings_back_a_file_that_a_check_deleted(bench):
    _case(bench, "checkstyle")
    bench.write({"src/A.java": _OLD})
    bench.answer = lambda argv, given: (bench.folder / "src/A.java").unlink(missing_ok=True) or (0, "")
    agent = _make_agent(bench.folder)
    result, _ = _run(agent, "change the third line", [_call("read_file", path="src/A.java"), _call("write_file", path="src/A.java", content=_OWN), "Done."])
    assert "While checkstyle ran, files changed: src/A.java." in result
    agent.undo()
    assert (bench.folder / "src/A.java").read_text("utf-8") == _OLD


def test_a_program_that_is_no_build_is_told_with_the_settings(bench):
    file, _ = _case(bench, "eslint", 1)
    answer, events = bench.answer, []
    bench.answer = lambda argv, given: bench.write({"x.txt": "x\n"}) or answer(argv, given)
    agent = _make_agent(bench.folder, on_event=events.append)
    result, _ = _run(agent, "change the file", [_call("read_file", path=file), _call("write_file", path=file, content="y\n"), "Done."])
    said = "While eslint ran, files changed: x.txt. This can come from the project's own settings, or from somebody who saved them meanwhile."
    assert f"\n\n[{said}]" in result
    assert [(event["code"], event["name"]) for event in events if event.get("text") == said] == [("changed_by_check", "eslint")]


def test_each_check_during_which_files_changed_has_its_own_sentence():
    facts = Facts(by_check=(("checkstyle", True, ("a.txt",)), ("eslint", False, ("b.txt", "a.txt"))))
    end = RunEnd(FINISHED, facts)
    assert [line[1:-1] for line in end.notes().split("\n\n") if line] == [changed_by_check("checkstyle", True, ["a.txt"]), changed_by_check("eslint", False, ["b.txt", "a.txt"])]
    assert "a.txt. This can come from the project's own build" in end.notes() and "b.txt, a.txt. This can come from the project's own settings" in end.notes()
    assert end.tests()["by_check"] == ["a.txt", "b.txt"]


@pytest.mark.parametrize("tests", [True, False])
def test_a_goal_that_is_missed_still_names_what_changed_during_a_check(bench, tests):
    agent, result, _ = _task_with_a_check_that_writes(bench, {"src/X.java": "x\n"})
    result = agent.goal_missed(result, "make (exit 2)", tests)
    assert result.count("While checkstyle ran, files changed: src/X.java.") == 1 and "make (exit 2)" in result
    assert agent._run_end.tests()["by_check"] == ["src/X.java"]


def test_a_further_round_of_a_goal_names_what_changed_in_the_first(bench):
    agent, _, _ = _task_with_a_check_that_writes(bench, {"src/X.java": "x\n"})
    bench.answer = lambda argv, given: (0, "")
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: "Done."):
        result = agent.goal_met(agent.continue_task("the goal command failed"), "make")
    assert "While checkstyle ran, files changed: src/X.java." in result


def test_the_reason_a_task_did_not_finish_does_not_repeat_what_changed_during_a_check(bench, monkeypatch):
    events: list = []
    agent = _make_agent(bench.folder, on_event=events.append)
    agent._start_run_record()
    monkeypatch.setattr(agent, "_run_facts", lambda st: Facts(broke_off="the turn limit was reached", left=("a.py:1",), by_check=(("eslint", False, ("b.txt",)),)))
    result = agent._settle_end("", SimpleNamespace())
    (told,) = [event["text"] for event in events if event.get("type") == "info" and event["text"].startswith("[")]
    assert "a.py:1" in told and "files changed" not in told and told in result and "While eslint ran, files changed: b.txt." in result


@pytest.mark.parametrize("linter", _LINTERS, ids=lambda linter: linter.name)
@pytest.mark.parametrize("answer", ["no", "run nothing", "restricted", "yes"])
def test_every_linter_needs_the_yes_for_the_checks_of_the_project(bench, linter, answer):
    settings, file, *_ = _CASES.get(linter.name) or _FORMATTERS[linter.name]
    bench.write({file: "x\n", **settings})
    asked = []
    agent = _make_agent(bench.folder, auto_approve=False, confirm_handler=lambda call, agent=None: True, restricted=answer == "restricted")
    agent.checks_asker = lambda names: asked.append(names) or (True, False)
    if answer == "no":
        agent.checks_session[config_key(agent.checks_folder)] = False
    order = "change the file" + (", but do not run anything" if answer == "run nothing" else "")
    _run(agent, order, [_call("read_file", path=file), _call("write_file", path=file, content="y\n"), "Done."])
    assert (bench.folder / file).read_text(encoding="utf-8") == "y\n"
    own = any(linter.name.split(" ")[0] in " ".join(argv) for argv, *_ in bench.started)
    assert own is (answer == "yes")
    assert bool(asked) is (answer == "yes" and linter.name not in {"ruff", *_NOT_ASKED})


# --- which file is named, and with which weight ----------------------------------- #

def test_cargo_names_files_from_the_folder_of_the_workspace(bench, monkeypatch):
    settings, file, *_ = _CASES["clippy"]
    bench.write({"Cargo.toml": '[workspace]\nmembers = ["one"]\n', "src/lib.rs": "x\n", **{f"one/{name}": text for name, text in {**settings, file: "x\n"}.items()}})
    bench.says(0, _CLIPPY.replace("src/lib.rs", "one/src/lib.rs"))
    assert {found.partition(":")[0] for found in predone_checks.run_lint(bench.folder / "one", [file]).findings} == {file}
    bench.says(0, _CLIPPY)
    assert not predone_checks.run_lint(bench.folder / "one", [file]).findings


@pytest.mark.parametrize("copies, state", [((), "failed"), (("web/src/other/A.java",), "unavailable")])
def test_a_bare_name_counts_only_when_one_file_has_it(bench, copies, state):
    _modules(bench, "spotless (Maven)")
    bench.write({name: "x\n" for name in (*copies, "web/target/spotless/A.java")})
    bench.says(1, "[ERROR] Failed to execute goal com.diffplug.spotless:spotless-maven-plugin:3.6.0:check (default-cli) on project web: Problem:\n[ERROR] A.java:L4 error: illegal start of type\n")
    run = bench.lint("web/src/A.java")
    assert run.state == state and (state == "failed" or "it names A.java, and 2 files are called so" in run.notes[0]), run


def test_a_path_without_a_module_that_fits_only_below_is_not_clear(bench):
    file, _ = _case(bench, "mypy")
    bench.write({"core/pkg/a.py": "x\n"})
    bench.says(1, "pkg/a.py:2:12: error: No.  [misc]\n")
    assert "it names pkg/a.py, and it is not clear in which folder" in bench.lint("core/pkg/a.py").notes[0]


def test_rules_the_project_names_itself_are_its_own(bench):
    file, _ = _case(bench, "checkstyle (Maven)")
    bench.write({"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("checkstyle.xml", "sun_checks.xml"))})
    bench.says(1, _MVN_CHECKSTYLE.format("sun_checks"))
    assert bench.lint(file).state == "failed"


def test_a_warning_about_the_settings_does_not_hide_the_problems(bench):
    file, _ = _case(bench, "clippy")
    bench.says(0, "warning: error reading Clippy's configuration file: deprecated field\n --> ROOT/clippy.toml:1:1\n  |\n" + _CLIPPY)
    run = bench.lint(file)
    assert run.state == "failed" and [found.partition(":")[0] for found in run.findings] == [file]


@pytest.mark.parametrize("severity, state", [("", "silent"), ("<violationSeverity>warning</violationSeverity>", "failed")])
def test_a_tolerated_warning_stays_one_beside_an_error_elsewhere(bench, severity, state):
    file, _ = _case(bench, "checkstyle (Maven)")
    bench.write({"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("</conf", severity + "</conf")), "src/B.java": "x\n"})
    bench.says(1, _GOAL.format("checkstyle", "demo") + "[WARN] src/A.java:[5,1] (blocks) NeedBraces: No.\n[ERROR] src/B.java:[5,1] (blocks) NeedBraces: No.\nAudit done.\n")
    assert bench.lint(file).state == state


def test_a_mistake_elsewhere_leaves_the_files_without_a_problem_unchecked(bench):
    file, _ = _case(bench, "golangci-lint")
    bench.write({"broken/a.go": "x\n"})
    bench.says(1, 'broken/a.go:3:23: cannot use "x" (untyped string constant) as int value in return statement (typecheck)\n1 issues:\n* typecheck: 1\n')
    run = bench.lint(file, "broken/a.go")
    assert run.state == "failed" and run.notes[0].startswith(f"golangci-lint did not check {file}: broken/a.go:3:23: cannot use"), run


@pytest.mark.parametrize("name, code, text, said", [
    ("golangci-lint", 3, "level=error msg=\"open /work/offline/pkg: access is denied\"\n", "access is denied"),
    ("eslint", 2, "\nOops! Something went wrong! :(\n\nESLint: 10.17.0\n\nSyntaxError: Unexpected end of input\n    at x (node:internal:1:1)\n", "SyntaxError: Unexpected end of input"),
    ("clippy", 101, "error: cannot update the lock file ROOT/Cargo.lock because --locked was passed to prevent this\n", "cannot update the lock file")])
def test_the_reason_is_what_the_program_says(bench, name, code, text, said):
    file, _ = _case(bench, name)
    bench.says(code, text)
    (note,) = bench.lint(file).notes
    assert said in note and "download" not in note


# --- no file of the project is changed, and nothing is fetched ---------------------- #

@pytest.mark.parametrize("name, settings, said", [
    ("mypy", {"mypy.ini": "[mypy]\nhtml_report = out\n"}, "write a file into the project"),
    ("mypy", {"mypy.ini": "[mypy]\njunit_xml = out.xml\n"}, "write a file into the project"),
    ("mypy", {"mypy.ini": "[mypy]\nhtml_report: out\n"}, "write a file into the project"),
    ("mypy", {"mypy.ini": "[mypy]\n", "pyproject.toml": "[tool.mypy]\n\"txt_report\" = 'out'\n"}, "write a file into the project"),
    ("clang-tidy", {".clang-tidy": "ExtraArgs: ['-MF', 'deps.d']\n"}, "write a file"),
    ("clang-tidy", {".clang-tidy": "ExtraArgsBefore:\n  - -MD\n"}, "write a file"),
    ("clang-tidy", {".clang-tidy": "ExtraArgs: ['--serialize-diagnostics', 'diag.dia']\n"}, "write a file"),
    ("checkstyle (Maven)", {".mvn/maven.config": "-T4\n-l build.log\n"}, "into a file"),
    ("checkstyle (Maven)", {".mvn/maven.config": "-T 4 -lbuild.log\n"}, "into a file"),
    ("spotless (Maven)", {".mvn/maven.config": "--log-file\nbuild.log\n"}, "into a file"),
    ("black", {"pyproject.toml": "[tool.black]\nline-length = 100\n\ndiff = true\n"}, "print a difference"),
    ("golangci-lint", {".golangci.yml": "output:\n  format: json:report.json\n"}, "write a file"),
    ("golangci-lint", {".golangci.yml": "output:\n  format: \"colored-line-number,json:stdout,tab:out/report.tab\"\n"}, "write a file"),
    ("golangci-lint", {".golangci.yml": "", ".golangci.json": '{"output": {"format": "json:report.json"}}'}, "write a file"),
    ("golangci-lint", {".golangci.yml": "", ".golangci.toml": "[output]\nformat = 'json:report.json'\n"}, "write a file"),
    ("golangci-lint", {"go.work": "go 1.24\n\nuse ./pkg\n"}, "add lines to go.work.sum"),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("</conf", "<outputFile>report.xml</outputFile></conf"))}, "write a file into the project"),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("</conf", "<outputFile>${project.build.directory}/../r.xml</outputFile></conf"))}, "write a file into the project"),
    ("checkstyle (Maven)", {"checkstyle.xml": '<module name="Checker"><property name="cacheFile" value="cs.cache"/></module>'}, "write a file into the project"),
    ("checkstyle", {"config/checkstyle/checkstyle.xml": '<module name="Checker"><property name="cacheFile" value="cs.cache"/></module>'}, "write a file into the project"),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("checkstyle.xml", "https://example.org/rules.xml"))}, "come from the network"),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG) + "<parent><relativePath>up/pom.xml</relativePath></parent>",
                            "up/pom.xml": "<project>" + _POM.format("maven-checkstyle-plugin", "<configuration><outputFile>r.xml</outputFile></configuration>") + "</project>"}, "write a file into the project"),
    ("spotless (Maven)", {"pom.xml": _POM.format("spotless-maven-plugin", "<configuration><java><eclipse><version>4.26</version></eclipse></java></configuration>")}, "downloads what it needs"),
    ("spotless (Maven)", {"pom.xml": _POM.format("spotless-maven-plugin", "<configuration><javascript><biome><version>2.0.0</version></biome></javascript></configuration>")}, "downloads what it needs"),
    ("spotless", {"build.gradle": "plugins { id 'com.diffplug.spotless' }\nspotless { groovy { greclipse() } }\n"}, "downloads what it needs"),
    ("spotless", {"build.gradle": "plugins { id 'com.diffplug.spotless' }\nspotless { json { biome('2.0.0') } }\n"}, "downloads what it needs"),
    ("dotnet format", {"Demo.csproj": '<Project Sdk="Microsoft.Build.NoTargets/3.7.0" />'}, "comes from NuGet"),
    ("dotnet format", {"global.json": '{"msbuild-sdks": {"My.Sdk": "1.0.0"}}'}, "comes from NuGet"),
    # In a part of the build that the task did not touch.
    ("dotnet format", {"src/Other/Other.csproj": '<Project Sdk="Microsoft.Build.NoTargets/3.7.0" />'}, "comes from NuGet"),
    ("spotless", {"settings.gradle": "include 'other'\n", "other/build.gradle": "spotless { java { eclipse() } }\n"}, "downloads what it needs"),
    ("spotless", {"gradle/format.gradle": "spotless { java { eclipse('4.26') } }\n"}, "downloads what it needs"),
    ("spotless (Maven)", {"pom.xml": _POM.format("spotless-maven-plugin", "") + "<modules><module>other</module></modules>", "other/pom.xml": "<java><eclipse/></java>"}, "downloads what it needs"),
])
def test_settings_with_which_it_would_change_or_fetch_something(bench, name, settings, said):
    file, *_ = _case(bench, name, 1) if name in _CASES else _formatter(bench, name)
    bench.write(settings)
    run = bench.lint(file)
    assert not bench.started and said in run.notes[0] and run.state == "unavailable", run


@pytest.mark.parametrize("name, settings", [
    ("mypy", {"mypy.ini": "[mypy]\n", "pyproject.toml": "[tool.mypy]\nstrict = true\n[tool.other]\nhtml_report = 'x'\n"}),
    ("mypy", {"mypy.ini": "[mypy]\nhtml_report = build/types\n"}),
    ("golangci-lint", {".golangci.yml": "output:\n  # format: json:report.json\n  format: colored-line-number,json:stdout\n  formats:\n    - format: json\n      path: report.json\n"}),
    ("clang-tidy", {".clang-tidy": "ExtraArgs: ['-std=c++20', '-Wno-unknown', '-MT', 'x']\n"}),
    ("checkstyle (Maven)", {".mvn/maven.config": "-llr\n-Dlog=x -Dcheckstyle.output.file=report.xml\n"}),
    ("spotless (Maven)", {"pom.xml": "<properties><eclipseVersion>4.3</eclipseVersion></properties>" + _POM.format("spotless-maven-plugin", "")}),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("</conf", "<outputFile>\n  ${project.basedir}/target/r.xml\n</outputFile></conf"))
                            .replace("</plugins>", "<plugin><artifactId>maven-dependency-plugin</artifactId><configuration><outputFile>deps.txt</outputFile></configuration></plugin></plugins>")}),
    ("spotless", {"build.gradle": "plugins {\n    id 'eclipse'\n    id 'com.diffplug.spotless'\n}\neclipse { }\n// greclipse()\nspotless { json { biome('2.0.0').pathToExe('b') } }\n"}),
    ("checkstyle (Maven)", {"pom.xml": _POM.format("maven-checkstyle-plugin", _CONFIG.replace("</conf", "<outputFile>${project.build.directory}/r.xml</outputFile></conf"))}),
    ("dotnet format", {"Demo.csproj": '<Project Sdk="Microsoft.NET.Sdk" />'}),
])
def test_settings_that_do_neither(bench, name, settings):
    file, _ = _case(bench, name, 1)
    bench.write(settings)
    assert bench.lint(file).state in ("clean", "silent") and bench.started


def test_poms_that_name_each_other_in_a_circle_are_read_once(bench):
    file, _ = _case(bench, "checkstyle (Maven)", 1)
    settings = _POM.format("maven-checkstyle-plugin", _CONFIG)
    bench.write({"pom.xml": f"<project>{settings}<modules><module>.</module><module>core</module></modules></project>",
                 "core/pom.xml": "<project><parent><artifactId>demo</artifactId></parent><artifactId>core</artifactId><modules><module>..</module></modules></project>"})
    assert sorted(path.relative_to(bench.folder.resolve()).as_posix() for path in predone_checks._poms(bench.folder)) == ["core/pom.xml", "pom.xml"]
    assert bench.lint(file).state == "silent"


@pytest.mark.parametrize("settings, first", [
    ({".golangci.yml": "output: {formats: {html: {path: r.html}}}\n"}, "--out-format=colored-line-number"), ({".golangci.yml": "", ".golangci.toml": 'version = "2"\n'}, "--output.text.path=stdout"),
    ({".golangci.yml": "", ".golangci.json": '{"version": "2", "run": {"issues-exit-code": 0}}'}, "--output.text.path=stdout")])
def test_golangci_writes_no_report_in_either_version(bench, settings, first):
    file, _ = _case(bench, "golangci-lint", 1)
    bench.write(settings)
    bench.lint(file)
    argv = bench.started[0][0]
    assert argv[4] == first and ("--output.html.path=" in argv) is first.startswith("--output.text") and {"--path-prefix=", "--issues-exit-code=1"} <= set(argv)


def test_go_keeps_to_the_modules_in_the_project(bench):
    file, _ = _case(bench, "golangci-lint", 1)
    bench.write({"vendor/modules.txt": ""})
    bench.lint(file)
    assert "--modules-download-mode=vendor" in bench.started[0][0]


def test_a_build_that_changes_files_ends_before_its_first_task():
    text = _GUARD.read_text(encoding="utf-8")
    known, named, begins = (re.search(rf"def {word} = /(.+)/\n", text).group(1) for word in ("known", "named", "begins"))
    assert "gradle.taskGraph.whenReady" in text and "task.autoCorrect = false" in text and "outside(task.outputs.files)" in text and "task.inputs.files" in text
    assert all(re.fullmatch(known, name) for name in ("spotlessApply", "spotlessJavaApply", "ktlintFormat", "runKtlintFormatOverMainSourceSet", "formatKotlin", "googleJavaFormat",
                                                      "licenseFormatMain", "lintFix", "updateLicenses", "rewriteRun", "fixGradleLint", "ktfmtFormat"))
    assert not any(re.fullmatch(known, name) for name in ("tidy", "versionCatalogFormat", "processDateFormat", "generatePrefix", "spotlessCheck", "spotlessJava", "checkstyleMain", "compileJava",
                                                          "runKtlintCheckOverMainSourceSet", "detekt", "verifyGoogleJavaFormat"))
    assert all(re.fullmatch(named, name) for name in ("openApiFormat", "applyPatches")) and not any(re.fullmatch(named, name) for name in ("checkFormat", "verifyFormat", "compileJava"))
    # One that declares nothing: by the verb it begins with.
    assert "task.name ==~ begins && !task.actions.empty && !task.inputs.hasInputs && !task.outputs.hasOutput" in text
    assert all(re.fullmatch(begins, name) for name in ("formatSources", "applyPatches", "fixImports", "format"))
    assert not any(re.fullmatch(begins, name) for name in ("versionCatalogFormat", "processDateFormat", "formatted", "applyingRules", "fixture", "checkFormat"))


@pytest.mark.parametrize("version, started", [("rustup 1.27.1 (54dd3d00f 2024-04-24)\n", False), ("rustup 1.28.1 (f9edccde0 2025-03-05)\n", True), ("", False)])
@pytest.mark.parametrize("name", ["clippy", "rustfmt"])
def test_an_old_rustup_that_fetches_by_itself_is_not_started(bench, name, version, started):
    settings, file, *_ = {**_CASES, **_FORMATTERS}[name]
    bench.write({file: "x\n", **settings})
    rustup = Path(bench.tool("rustup"))
    rustup.parent.mkdir()
    rustup.write_text("", encoding="utf-8")
    bench.rustup = version
    notes = [note for note in bench.lint(file).notes if "rustup is older than 1.28.1" in note]
    assert bool(notes) is not started and bool(bench.started) is started
    assert [Path(part).name for part in bench.probed[0]] == ["rustup", "--help"]


# --- the person's yes, a stop, and what the program is started with ------------------ #

def test_a_linter_reached_through_a_link_in_the_project_needs_the_yes(bench, tmp_path_factory):
    bench.write({"biome.json": "{}"})
    shutil.rmtree(bench.folder / "node_modules")
    outside = tmp_path_factory.mktemp("store")
    (outside / ".bin").mkdir()
    (outside / ".bin" / "biome").write_text("", encoding="utf-8")
    try:
        (bench.folder / "node_modules").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")
    assert project_checks.folder_checks(bench.folder, None, linters_only=True) == ["biome", "biome format"]


def test_a_stop_ends_the_whole_run(bench, monkeypatch):
    bench.write({"a.py": "x = 1\n", "mypy.ini": "", ".flake8": "", "ruff.toml": ""})
    seen = []
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", lambda argv, cwd, **kwargs: seen.append((argv, kwargs)) or SubprocessResult(ok=False, cancelled=True))
    run = bench.lint("a.py", cancel=(stop := lambda: False))
    assert (run.state, run.notes, len(seen)) == ("unfinished", ["stopped while ruff ran"], 1)
    assert seen[0][1]["cancel"] is stop and seen[0][1]["idle_timeout"] == predone_checks.LINT_IDLE_TIMEOUT_S


def test_nothing_starts_once_running_is_switched_off(bench):
    bench.write({"a.py": "x = 1\n", "b.py": "x = 1\n", ".flake8": "", "ruff.toml": ""})
    run = bench.lint("a.py", may_start=lambda: False)
    assert run.notes == [f"{name} was not started: running was switched off" for name in ("ruff", "flake8")]
    assert run.state == "unavailable" and not bench.started and not bench.probed
    bench.says(0, "All checks passed!\n")
    run = bench.lint("a.py", "b.py", may_start=lambda: not bench.started)
    assert run.notes == ["ruff did not check b.py: running was switched off", "flake8 was not started: running was switched off"]
    assert [argv[-1] for argv, *_ in bench.started] == ["a.py"]


def test_the_switch_turned_on_while_a_linter_runs_keeps_the_next_one_from_starting(bench):
    bench.write({"a.py": "x = 1\n", ".flake8": "", "ruff.toml": ""})
    agent = _make_agent(bench.folder)
    bench.answer = lambda argv, given: agent.set_run_nothing(True) or (0, "All checks passed!\n")
    _run(agent, "change a.py", [_call("read_file", path="a.py"), _call("write_file", path="a.py", content="x = 2\n"), "Done."])
    assert len(bench.started) == 1 and "ruff" in bench.started[0][0][0]


def test_a_formatter_that_was_switched_off_halfway_names_no_problem(bench):
    file, text, _ = _formatter(bench, "clang-format")
    run = bench.lint(file, before=lambda rel: text + "\n", may_start=lambda: not bench.started)
    assert len(bench.started) == 1 and not run.findings and run.notes == [f"clang-format did not check {file}: running was switched off"]


@pytest.mark.parametrize("name", ["checkstyle", "checkstyle (Maven)"])
def test_the_java_the_person_set_is_used(bench, monkeypatch, name):
    file, _ = _case(bench, name, 1)
    java = SimpleNamespace(toolchain_for=lambda folder, language: SimpleNamespace(path=bench.folder / "jdk/bin/java"), tool=lambda *a: None)
    monkeypatch.setattr(predone_checks, "active_context", lambda: java)
    bench.lint(file)
    assert bench.started[0][2]["JAVA_HOME"] == str((bench.folder / "jdk").resolve())


def test_the_program_beside_the_toolchain_the_person_set_is_used(bench, monkeypatch):
    file, _ = _case(bench, "clippy", 1)
    monkeypatch.setattr(predone_checks, "active_context", lambda: SimpleNamespace(tool=lambda language, name, folder: f"/own/{language}/{name}"))
    bench.lint(file)
    assert bench.started[0][0][0] == "/own/rust/cargo"


@pytest.mark.parametrize("ending", [".cmd", ".exe"])
def test_the_form_of_a_node_program_that_windows_starts_is_taken(bench, ending):
    file, _ = _case(bench, "eslint", 1)
    if ending == ".exe":
        write_exe_stub(bench.folder / "node_modules/.bin/eslint.exe")
    else:
        bench.write({f"node_modules/.bin/eslint{ending}": ""})
    bench.lint(file)
    argv = bench.started[0][0]
    assert f"eslint{ending}" in (argv if isinstance(argv, str) else argv[0])
    assert isinstance(argv, str) == (sys.platform == "win32" and ending == ".cmd")


# --- the difference a formatter would make ------------------------------------------- #

def test_the_difference_has_both_sides_and_says_what_it_leaves_out(bench):
    file, *_ = _formatter(bench, "clang-format")
    now, want = [f"int  a{n};" for n in range(30)], [f"int a{n};" for n in range(30)]
    spaced = [line for n in range(6) for line in (f"int  b{n};", f"int c{n};")]
    bench.write({file: "\n".join([*now, "int x;", *spaced, ""])})
    bench.answer = lambda argv, given: (0, "\n".join([*want, "int x;", *(line.replace("  ", " ") for line in spaced), ""]))
    run = bench.lint(file)
    assert "\n-int  a0;" in run.output and "\n+int a0;" in run.output and "\n+int b0;" in run.output
    assert "(24 more lines with - here)" in run.output and "(24 more lines with + here)" in run.output and "(3 more places are not shown)" in run.output
    assert run.findings == {f"{file}: not formatted the way clang-format wants it (lines that differ: 36)"}


def test_fewer_lines_that_differ_are_progress(bench):
    file, *_ = _formatter(bench, "clang-format")
    bench.answer = lambda argv, given: (0, given.replace("  ", " "))
    rounds = FixRounds()
    for left in (3, 2, 1):
        bench.write({file: "int  a;\n" * left + "int a;\n" * (3 - left)})
        assert rounds.ask_again(bench.lint(file).findings)
    assert rounds.stalled == 0 and rounds.ask_again(bench.lint(file).findings) and not rounds.ask_again(bench.lint(file).findings)


# --- whether a project is set up for it ----------------------------------------------- #

@pytest.mark.parametrize("name, settings", [
    ("checkstyle", {"build.gradle": "plugins { id 'java'; id 'checkstyle' }\n"}), ("checkstyle", {"build.gradle.kts": "plugins { java; checkstyle }\n"}),
    ("checkstyle", {"build.gradle": "apply plugin: 'checkstyle'\n"}), ("checkstyle", {"build.gradle": "", "buildSrc/src/main/groovy/house.java.gradle": "plugins {\n    id 'checkstyle'\n}\n"}),
    ("checkstyle", {"build.gradle": "apply from: 'gradle/style.gradle'\n", "gradle/style.gradle": "apply plugin: 'checkstyle'\n"}),
    ("ktlint", {"build.gradle.kts": "plugins {\n    alias(libs.plugins.ktlintGradle)\n}\n"}),
    ("checkstyle (Maven)", {"pom.xml": "<artifactId>demo</artifactId><properties><checkstyle.config.location>c.xml</checkstyle.config.location></properties>"}),
    ("biome", {".biome.json": "{}"}), ("biome", {".biome.jsonc": "{}"}),
    ("clippy", {"Cargo.toml": '[package]\nname = "x"\n\n[lints]\nrust.unused = "warn"\nclippy.pedantic = "warn"\n'}),
    ("clippy", {"Cargo.toml": '[workspace.lints.clippy]\nall = "warn"\n'}),
])
def test_the_common_ways_to_set_it_up_are_seen(bench, name, settings):
    bench.write(settings)
    assert name in predone_checks.configured_linters(bench.folder)


@pytest.mark.parametrize("settings", [
    {"build.gradle": "/*\n    id 'checkstyle'\n*/\nplugins { id 'java' } // id 'com.diffplug.spotless'\n"},
    {"build.gradle": "def a = 'src/**/*.java'\n// checkstyle {\ndef b = 'https://example.org/*'\n"},
    {"build.gradle": "dependencies {\n    implementation group: 'com.puppycrawl.tools', name: 'checkstyle', version: '10'\n    testImplementation(\"checkstyle\")\n}\n"},
    {"pom.xml": "<!-- " + _POM.format("spotless-maven-plugin", "") + " -->" + _POM.format("maven-compiler-plugin", "")},
    {"Cargo.toml": '[lints]\nrust.unused = "warn"\n\n[dependencies]\nclippy.version = "1"\n'},
])
def test_a_comment_or_a_dependency_does_not_set_it_up(bench, settings):
    bench.write(settings)
    assert predone_checks.configured_linters(bench.folder) == []


# --- PHP and Ruby ------------------------------------------------------------- #

@pytest.mark.parametrize("files, start", [
    ({"Gemfile": 'gem "rubocop", require: false\n'}, ["START", "rubocop", "rubocop"]), ({"Gemfile": 'gem "rubocop-rails"\n'}, ["-S", "rubocop"]),
    ({"Gemfile": 'gem "rubocop-rails"\n', "Gemfile.lock": "    rubocop (1.93.0)\n"}, ["START", "rubocop", "rubocop"]), ({}, ["-S", "rubocop"])])
def test_a_linter_of_the_gemfile_starts_with_its_gems(bench, files, start):
    file, _ = _case(bench, "rubocop", 1)
    bench.write(files)
    bench.lint(file)
    argv = bench.started[0][0]
    assert [word.replace(str(_GUARD.with_name("bundled.rb")), "START") for word in argv[1:len(start) + 1]] == start


@pytest.mark.parametrize("platform, settings, left_out", [("win32", "", True), ("win32", "Layout/EndOfLine:\n  EnforcedStyle: lf\n", False), ("linux", "", False)])
def test_the_line_ends_of_this_computer_are_no_rule_of_the_project(tmp_path, monkeypatch, platform, settings, left_out):
    monkeypatch.setattr(php_ruby, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(php_ruby, "_which", lambda name, cwd: f"/bin/{name}")
    (tmp_path / ".rubocop.yml").write_text(settings)
    assert php_ruby.linter_start(tmp_path, None, "rubocop") == ["/bin/ruby", "-S", "rubocop", *(["--except", "Layout/EndOfLine"] if left_out else [])]


@pytest.mark.parametrize("options", ["--autocorrect", "-A\n", "--format progress --out x.txt", "--auto-correct-all", "--server", "-aD", "-DA", "--start-server", "'-a'", "--fix-l"])
def test_rubocop_with_options_that_write_is_not_started(bench, options):
    file, _ = _case(bench, "rubocop", 1)
    bench.write({".rubocop": options})
    assert "its settings have it write files or start a server" in bench.lint(file).notes[0] and not bench.started
    bench.write({".rubocop": "--display-cop-names --safe -fsimple\n--parallel --no-server", ".rubocop.yml": "# Run with -a to correct.\nMy/Cop:\n  Reference:\n    - https://example.org/x\n"})
    assert bench.lint(file).state == "clean"


@pytest.mark.parametrize("name", ["rubocop", "standardrb"])
def test_a_linter_of_ruby_gets_no_settings_from_the_network(bench, name):
    file, _ = _case(bench, name, 1)
    bench.says(2, 'Failed to open TCP connection to 127.0.0.1:9 (Connection refused - connect(2) for "127.0.0.1" port 9)\n/gems/rubocop/remote_config.rb:21\n')
    run = bench.lint(file)
    assert run.state == "unavailable" and run.notes == [f"{name} did not check {file}: its settings name others at an address, and it would have to download them"]


def test_the_cache_of_phpstan_stays_out_of_the_project(bench):
    file, _ = _case(bench, "phpstan", 1)
    for _ in range(2):
        bench.lint(file)
        given = Path(bench.started[-1][0][3].removeprefix("--configuration="))
        text = given.read_text(encoding="utf-8")
        assert (bench.folder / "phpstan.neon").resolve().as_posix() in text and f'tmpDir: "{given.parent.as_posix()}"' in text and not given.is_relative_to(bench.folder)
        shutil.rmtree(given.parent)


@pytest.mark.parametrize("name, arg, started", [("report-width", "120", True), ("report-file", "r.txt", False), ("report-full", "r.txt", False)])
@pytest.mark.parametrize("comment", [False, True])
def test_which_reports_of_phpcs_go_into_a_file(bench, name, arg, started, comment):
    file, _ = _case(bench, "phpcs", 1)
    line = f'<arg name="{name}" value="{arg}"/>'
    bench.write({"phpcs.xml.dist": f"<ruleset>{f'<!-- {line} -->' if comment else line}</ruleset>"})
    bench.lint(file)
    assert bool(bench.started) is (started or comment)


@pytest.mark.parametrize("name, why", [("storage/x.php", "the settings of the project leave it out"), ("_ide_helper_models.php", "the settings of the project leave it out"),
                                       ("resources/a.blade.php", "it is a template"), ("packages/a/node_modules/b.php", "the settings of the project leave it out")])
def test_what_pint_leaves_out_by_itself(bench, name, why):
    _case(bench, "pint", 1)
    bench.write({name: "x\n"})
    assert bench.lint(name).notes == [f"pint did not check {name}: {why}"] and not bench.started


def test_pint_is_asked_about_templates_that_its_settings_take_in(bench):
    _case(bench, "pint", 1)
    bench.write({"a.blade.php": "x\n", "pint.json": '{"rules": {"Pint/laravel_blade": false}}'})
    assert bench.lint("a.blade.php").notes == ["pint did not check a.blade.php: it is a template"] and not bench.started
    bench.write({"pint.json": '{"rules": {"Pint/laravel_blade": true}}'})
    bench.lint("a.blade.php")
    assert bench.started


@pytest.mark.parametrize("place", ["C:/elsewhere/shared.neon", "D:/elsewhere/shared.neon"])
def test_settings_of_phpstan_on_another_drive_leave_no_file_out(bench, place):
    file, _ = _case(bench, "phpstan", 1)
    bench.write({"phpstan.neon": f"includes:\n    - {place}\nparameters:\n    paths: [other]\n"})
    bench.lint(file)
    assert bench.started


def test_a_problem_that_quotes_the_closed_port_is_told(bench):
    file, _ = _case(bench, "rubocop", 1)
    bench.says(1, f"{bench.folder.as_posix()}/{file}:1:1: C: Style/X: Prefer single quotes in \"http://127.0.0.1:9\".\n\n1 file inspected, 1 offense detected\n")
    assert bench.lint(file).state == "failed"


@pytest.mark.parametrize("name", ["phpstan", "psalm", "php-cs-fixer", "phpcs"])
def test_a_program_of_php_that_broke_off_is_told_by_the_error_of_php(bench, name):
    file, _ = _case(bench, name, 1)
    bench.says(255, f"PHP Fatal error:  Class not found in /p/Own.php on line 2\nPHP Stack trace:\nPHP   1. {{main}}() /p/{name}:0\n/{'x' * 300}.php:12:1: error - x\n")
    assert bench.lint(file).notes == [f"{name} did not check {file}: PHP Fatal error: Class not found in /p/Own.php on line 2"]


def test_phpcs_with_a_report_in_a_file_is_not_started(bench):
    file, _ = _case(bench, "phpcs", 1)
    bench.write({"phpcs.xml.dist": '<ruleset><arg name="report-full" value="report.txt"/></ruleset>'})
    assert "its settings have it write a report into a file" in bench.lint(file).notes[0] and not bench.started


@pytest.mark.parametrize("name, text", [("php-cs-fixer", "Found 0 of 0 files that can be fixed in 0.000 seconds\n"), ("rubocop", "\n0 files inspected, no offenses detected\n")])
def test_a_file_the_settings_leave_out_is_not_clean(bench, name, text):
    file, _ = _case(bench, name, 1)
    bench.says(0, text)
    run = bench.lint(file)
    assert run.state == "unavailable" and "it looked at 0 of 1 files" in run.notes[0]


@pytest.mark.parametrize("name, settings, inside", [
    ("phpstan", "parameters:\n    level: 5\n    paths:\n        - src/\n        - other/One.php\n    tmpDir: x\n", False), ("phpstan", "parameters:\n  paths: [src, 'other']\n", True),
    ("phpstan", "parameters:\n  paths:\n    - %currentWorkingDirectory%/other\n", True), ("phpstan", "parameters:\n    paths:\n        - src # code\n        # more\n\n        - other # x\n", True),
    ("phpstan", "parameters:\n\tpaths:\n\t\t- src # code\n\tlevel: 5\n", False), ("phpstan", "parameters:\n    ignoreErrors:\n        -\n            paths:\n                - src/B.php\n", True),
    ("phpstan", "includes:\n    - conf/base.neon\nparameters:\n    paths: [src]\n", True), ("phpstan", "includes: [conf/level.neon]\nparameters:\n    paths: [src]\n", False),
    ("phpstan", "includes: [conf/none.neon]\nparameters:\n    paths: [src]\n", True), ("phpstan", "includes: [conf/more.neon]\nparameters:\n    paths: [src]\n", True),
    ("phpstan", "includes: [conf/here.neon]\nparameters:\n    paths!: [src]\n", True), ("phpstan", "includes: [conf/src.neon]\nparameters:\n    paths!: [other]\n", True),
    ("phpstan", "includes: [conf/src.neon]\nparameters: {paths: [other]}\n", True), ("phpstan", "includes: [conf/src.neon]\n", False), ("phpstan", "parameters:\n    paths: [%env.CODE%]\n", True),
    ("phpstan", "\ufeffparameters:\n    \"paths\": [other]\n", True),
    ("phpstan", "parameters:\n    paths:\n        - %rootDir%/../../../src\n", True), ("phpstan", "parameters:\n    paths: [%currentWorkingDirectory%]\n", True),
    ("phpcs", "<ruleset><!-- <file>src</file> --></ruleset>", True), ("phpstan", "parameters:\n  level: 5\n", True), ("phpstan", "parameters:\n  paths:\n    - .\n", True),
    ("phpcs", "<ruleset><file>src</file><file>./app/</file></ruleset>", False), ("phpcs", "<ruleset><file>.</file></ruleset>", True), ("phpcs", "<ruleset/>", True),
    ("psalm", '<psalm><projectFiles><directory name="src"/><ignoreFiles><directory name="other"/></ignoreFiles></projectFiles></psalm>', False),
    ("psalm", '<psalm><projectFiles><directory name="src"/><file name="other/A.php"/></projectFiles></psalm>', True),
    ("pint", '{"exclude": ["other"]}', False), ("pint", '{"notName": ["A.*"]}', False), ("pint", '{"notPath": ["other/A.php"]}', False), ("pint", '{"exclude": ["build"], "preset": "psr12"}', True), ("pint", "{", True),
    ("pint", '{"notPath": ["/.*Stub\\\\.php$/", "%x", "/[/"], "exclude": ["/other", "../other", "oth"]}', True), ("pint", '{"notPath": ["#^other/#"]}', False), ("pint", '{"notPath": ["ther/A"]}', False)])
def test_a_file_outside_of_what_the_settings_name_is_left_out(bench, name, settings, inside):
    _case(bench, name, 1)
    bench.write({next(iter(_CASES[name][0])): settings, "other/A.php": "x\n", "conf/base.neon": "parameters:\n    paths: [../other]\n", "conf/more.neon": "\ufeffincludes:\n    - base.neon\n",
                 "conf/src.neon": "parameters:\n    paths: [%currentWorkingDirectory%/src]\n",
                 "conf/here.neon": "parameters:\n    paths: [%currentWorkingDirectory%/other]\n", "conf/level.neon": "includes: [level.neon]\nparameters:\n    level: 5\n"})
    run = bench.lint("other/A.php")
    assert bool(bench.started) is inside and (inside or run.notes == [f"{name} did not check other/A.php: the settings of the project leave it out"])


def test_the_files_the_settings_name_are_still_checked(bench):
    _case(bench, "phpcs", 1)
    bench.write({"phpcs.xml.dist": "<ruleset><file>src</file></ruleset>", "other/A.php": "x\n"})
    bench.lint("other/A.php", "src/A.php")
    assert [argv[-1] for argv, *_ in bench.started] == ["src/A.php"]


def test_php_cs_fixer_gets_one_file_at_a_time(bench):
    _case(bench, "php-cs-fixer", 1)
    bench.write({"src/B.php": "x\n"})
    assert bench.lint("src/A.php", "src/B.php").state == "clean" and [argv[-1] for argv, *_ in bench.started] == ["src/A.php", "src/B.php"]


def test_the_lock_file_is_put_back_after_a_linter(bench):
    file, _ = _case(bench, "rubocop", 1)
    bench.write({"Gemfile": 'gem "rubocop"\n', "Gemfile.lock": "old"})
    bench.answer = lambda argv, given: bench.write({"Gemfile.lock": "new"}) or (0, "\n1 file inspected, no offenses detected\n")
    run = bench.lint(file)
    assert (run.state, run.notes, (bench.folder / "Gemfile.lock").read_text()) == ("clean", [], "old")


# --- the table ---------------------------------------------------------------- #

_NOT_ASKED = {"clang-format"}


def test_the_person_is_asked_about_every_linter_that_runs_code_of_the_project(bench):
    for settings, *_ in (*_CASES.values(), *_FORMATTERS.values()):
        bench.write(settings)
    bench.write({"build.gradle": "plugins {\n    id 'checkstyle'\n    id 'org.jlleitschuh.gradle.ktlint'\n}\ndetekt {\n}\n",
                 "pom.xml": "".join(_CASES[name][0]["pom.xml"] for name in ("checkstyle (Maven)", "spotless (Maven)")),
                 ".editorconfig": _CASES["dotnet format"][0][".editorconfig"] + _FORMATTERS["shfmt"][0][".editorconfig"]})
    listed = project_checks.folder_checks(bench.folder, None, linters_only=True)
    assert set(listed) == {linter.name for linter in languages.LINTERS} - _NOT_ASKED - {"ruff"}
    assert not bench.started and not bench.probed
    bench.missing = {"ruff"}
    assert "ruff" in project_checks.folder_checks(bench.folder, None, linters_only=True)


@pytest.mark.parametrize("linter", languages.LINTERS, ids=lambda linter: linter.name)
def test_an_entry_is_complete(linter):
    assert linter.code in ("always", "never", "inside") and linter.over in ("files", "each", "folders", "project")
    assert set(linter.languages) <= {lang.name for lang in languages.KNOWN}
    assert linter.files or linter.sections or linter.keys or linter.says or linter.name == "dotnet build"
    assert linter.compiles in ("", "types", "build")
    assert not linter.formats or {"{file}", "{edition}"} & set(re.findall(r"\{\w+\}", " ".join(linter.args)))
    for pattern in (*linter.finding, *linter.says.values(), linter.idle, linter.stops, linter.skips, linter.count,
                    linter.names, linter.strict, *(pattern for pattern, _ in (*linter.unless, *linter.instead))):
        re.compile(pattern, re.MULTILINE)
    assert all({"file", "line"} & set(re.compile(pattern).groupindex) for pattern in linter.finding)


def test_the_files_beside_the_table_are_in_the_installed_program():
    """hatchling takes every file of a listed package that git does not ignore; the update takes every tracked one."""
    root = _GUARD.parents[4]
    build = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["hatch"]["build"]
    wheel, sdist = build["targets"]["wheel"], build["targets"]["sdist"]
    assert set(build) == {"targets"} and set(wheel) == {"packages"} and "localm" in wheel["packages"]
    assert set(sdist) == {"only-include"} and "localm" in sdist["only-include"]
    files = [path.relative_to(root).as_posix() for path in (_GUARD, *(_GUARD.with_name(name) for name in ("names_files.cjs", "bundled.rb", "test_files.rb")))]
    assert all((root / file).is_file() for file in files)
    assert subprocess.run(["git", "check-ignore", "--no-index", *files], cwd=root, capture_output=True, text=True).stdout == ""


def test_the_linters_that_run_the_build_of_the_project():
    assert {linter.name for linter in languages.LINTERS if linter.builds} == {
        "clippy", "checkstyle", "checkstyle (Maven)", "spotless", "spotless (Maven)", "ktlint", "detekt", "dotnet format",
        "cargo check", "dotnet build", "Maven compile", "Gradle compile", "CMake build"}


def test_the_ids_stay_what_they_are():
    assert [linter.name for linter in languages.LINTERS] == [
        "ruff", "flake8", "mypy", "basedpyright", "pyright", "black", "eslint", "biome", "biome format", "prettier", "golangci-lint", "clippy", "rustfmt",
        "checkstyle", "checkstyle (Maven)", "spotless", "spotless (Maven)", "ktlint", "detekt", "dotnet format", "fantomas", "clang-format", "clang-tidy",
        "phpstan", "psalm", "php-cs-fixer", "phpcs", "pint", "rubocop", "standardrb", "tsc", "go vet", "cargo check", "dotnet build", "Maven compile", "Gradle compile", "CMake build", "shellcheck", "shfmt",
        "PSScriptAnalyzer"]


@pytest.mark.parametrize("existed, asked", [(True, 0), (False, 1)])
def test_the_check_before_the_end_knows_the_text_at_the_start_of_the_task(bench, existed, asked):
    file, text, wanted = _formatter(bench, "clang-format")
    bench.answer = lambda argv, given: (0, wanted if given else "")
    if not existed:
        (bench.folder / file).unlink()
    agent = _make_agent(bench.folder)
    _run(agent, "add a line", [*([_call("read_file", path=file)] if existed else []), _call("write_file", path=file, content=text + "int b;\n"),
                               "Done.", _call("write_file", path=file, content=wanted)])
    assert len([m for m in agent._messages if m.get("role") == "user" and "[lint]" in str(m.get("content", ""))]) == asked


# --- a problem in a line the task did not change ------------------------------------- #

_BAD_LINE, _USES = "BAD = 1\nb = 2\n", "def helper():\n    return 1\n\n\nc = helper()\n"


def _marks(bench, form: str = "{0}:{1}:1: error: {2}", end: str = "Found 1 error in 1 file (checked 1 source file)\n"):
    """Lets every linter name each line with BAD, and each call of helper in a file that does not define it."""
    def answer(argv, given):
        lines = (bench.folder / argv[-1]).read_text(encoding="utf-8").split("\n")
        said = [form.format(argv[-1], n, "the word BAD  [bad]" if "BAD" in line else 'Name "helper" is not defined  [name-defined]')
                for n, line in enumerate(lines, 1) if "BAD" in line or "helper()" in line and "def helper():" not in lines]
        return (1, "\n".join(said) + "\n" + end) if said else (0, "Success: no issues found in 1 source file\n")
    return answer


def _checked_task(bench, start, *texts, file: str = "a.py", answer=None, **kwargs):
    """A task that writes each of *texts* into *file*, which had the text *start*, with an answer behind each, for None the
    answer alone: the agent, its last answer, the messages about linters it got, and what was told meanwhile."""
    bench.write({"mypy.ini": "[mypy]\n", **({file: start} if start is not None else {})})
    bench.answer = answer or _marks(bench)
    told: list = []
    agent = _make_agent(bench.folder, on_event=told.append, **kwargs)
    answers = iter(("Done.", "The file is changed.", "That was all of it.", "I leave the rest.", "Nothing else to do here.", "It stays like this."))
    replies = [reply for text in texts for reply in (*([_call("write_file", path=file, content=text)] if text is not None else []), next(answers))]
    result, _ = _run(agent, "change the file", [*([_call("read_file", path=file)] if start is not None else []), *replies, *answers])
    return agent, result, _about_linters(agent), [str(event.get("text")) for event in told if event.get("type") == "info"]


def _about_linters(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m.get("role") == "user" and "[lint]" in str(m.get("content", ""))]


_ONCE = ("For those in lines this task did not change: fix one only if your change caused it, for example because you removed or renamed something the "
         "line uses, and leave the others as they are. You are told this once.")
_LEFT = "\n\n[lint] mypy names 1 problem in lines this task did not change: a.py: error: "


def test_a_problem_in_a_line_the_task_did_not_change_is_told_once(bench):
    _, result, asked, told = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n")
    assert len(asked) == 1 and asked[0].endswith("[lint] The project's linter (mypy) reports problems in files you changed:\n"
                                                 "mypy, in lines this task did not change: 1 problem\na.py:1:1: error: the word BAD  [bad]\n\n" + _ONCE)
    assert _LEFT + "the word BAD  [bad]" in result and "still reports" not in result
    assert "the project's linter names problems in lines this task did not change; telling the agent once" in told and (_LEFT + "the word BAD  [bad]").strip() in told


def test_a_file_held_shut_after_the_linter_ran_does_not_cost_what_it_found(bench, monkeypatch):
    bench.write({"mypy.ini": "[mypy]\n", "a.py": _BAD_LINE, "b.py": _BAD_LINE})
    real, ran = Path.read_bytes, []

    def answer(argv, given):
        ran.extend(word for word in argv if word == "b.py")
        return 1, "a.py:1:1: error: the word BAD  [bad]\nb.py:1:1: error: the word BAD  [bad]\nFound 2 errors in 2 files (checked 2 source files)\n"

    def read(path):
        if ran and path.name == "a.py":
            raise PermissionError(13, "in use")
        return real(path)
    bench.answer = answer
    monkeypatch.setattr(Path, "read_bytes", read)
    run = bench.lint("a.py", "b.py", task=(lambda rel: _BAD_LINE, {}))
    assert ran and [*run.findings] == ["a.py: error: the word BAD  [bad]"] and [*run.once] == ["mypy"]


def test_a_call_of_a_function_the_task_removed_is_told_and_repaired(bench):
    """The first answer is followed by the question about the name that is gone, the second by the linter."""
    _, result, asked, _ = _checked_task(bench, _USES, "\n\nc = helper()\n", None, "\n\nc = 1\n")
    assert len(asked) == 1 and 'a.py:3:1: error: Name "helper" is not defined' in asked[0] and asked[0].endswith(_ONCE)
    assert "[lint]" not in result


def test_a_call_of_a_function_the_task_removed_is_named_in_the_answer_when_it_stays(bench):
    _, result, asked, _ = _checked_task(bench, _USES, "\n\nc = helper()\n")
    assert len(asked) == 1 and _LEFT + 'Name "helper" is not defined  [name-defined]' in result


def test_a_problem_a_repair_causes_in_an_old_line_counts(bench):
    _, result, asked, _ = _checked_task(bench, _USES, _USES + "BAD = 1\n", "\n\nc = helper()\nd = 1\n")
    assert len(asked) == 3 and all(text.endswith("\n\nFix them in the code.") for text in asked)
    assert '[lint] mypy still reports 1 problem(s) after 3 fix attempt(s): a.py: error: Name "helper" is not defined' in result
    assert "in lines this task did not change" not in result


def test_the_same_problem_in_a_new_and_in_an_old_line(bench):
    _, result, asked, told = _checked_task(bench, _BAD_LINE, _BAD_LINE + "BAD = 3\n")
    assert asked[0].endswith("mypy:\na.py:3:1: error: the word BAD  [bad]\nmypy, in lines this task did not change: 1 problem\n"
                             "a.py:1:1: error: the word BAD  [bad]\n\nFix them in the code. " + _ONCE)
    assert len(asked) == 2 and "this task did not change" not in asked[1]
    assert result.index(_LEFT + "the word BAD") < result.index("[lint] mypy still reports 1 problem(s) after 2 fix attempt(s): a.py: error: the word BAD")


def test_an_old_problem_that_has_another_number_is_not_told_again(bench):
    _, result, asked, _ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n", "a = 0\n" + _BAD_LINE + "c = 3\n")
    assert len(asked) == 1 and _LEFT + "the word BAD  [bad]" in result and "still reports" not in result


def test_problems_behind_a_compile_error_are_told_once(bench):
    """While the code does not compile, golangci-lint names only that."""
    old = "package a\nvar BAD = 1\n"
    bench.write({".golangci.yml": 'version: "2"\n'})
    whole = _marks(bench, "{0}:{1}:1: {2} (x)", "1 issues:\n")
    broken = 1, "a.go:3:1: expected declaration (typecheck)\n1 issues:\n"
    _, result, asked, _ = _checked_task(bench, old, old + "oops\n", old + "var c = 1\n", file="a.go", answer=lambda argv, given: (
        broken if "oops" in (bench.folder / "a.go").read_text(encoding="utf-8") else whole(["a.go"], given)))
    assert len(asked) == 2 and asked[0].endswith("Fix them in the code.") and asked[1].endswith(_ONCE) and "Fix them" not in asked[1]
    assert "[lint] golangci-lint names 1 problem in lines this task did not change: a.go: the word BAD" in result and "still reports" not in result


def test_every_problem_of_a_new_file_counts(bench):
    empty = 1, "a.py:2:1: error: an empty line  [empty]\nFound 1 error in 1 file (checked 1 source file)\n"
    _, result, asked, _ = _checked_task(bench, None, "a = 1\n\nb = 2\n", answer=lambda argv, given: empty)
    assert len(asked) == 2 and all(text.endswith("\n\nFix them in the code.") for text in asked)
    assert "still reports 1 problem(s)" in result and "this task did not change" not in result


def test_nothing_is_told_of_a_linter_that_changed_the_file_it_was_asked_about(bench):
    marks = _marks(bench)
    _, result, asked, _ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n", answer=lambda argv, given: (
        bench.write({"a.py": _BAD_LINE + "x = 1\n"}) or marks(argv, given)))
    assert bench.started and not asked and "[lint]" not in result


def test_the_further_rounds_of_a_task_know_what_was_told(bench):
    agent, result, asked, _ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n")
    replies = [_call("write_file", path="a.py", content=_BAD_LINE + "c = 4\n"), "Done."]
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: replies.pop(0) if replies else "Done."):
        further = agent.continue_task("the goal command failed")
        again = agent.keep_fixing()
    assert not replies and len(_about_linters(agent)) == len(asked) == 1
    assert all(answer.count(_LEFT + "the word BAD  [bad]") == 1 for answer in (result, further, again))


def test_a_line_that_an_earlier_round_of_the_goal_wrote_is_one_the_task_changed(bench):
    """In the first round the linter could not run."""
    marks, ready = _marks(bench), []
    agent, _, asked, _ = _checked_task(bench, "a = 1\n", "a = 1\nBAD = 1\n", answer=lambda argv, given: marks(argv, given) if ready else (2, "mypy: cannot start\n"))
    ready.append(True)
    replies = [_call("write_file", path="a.py", content="a = 1\nBAD = 1\nc = 3\n"), "Done."]
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: replies.pop(0) if replies else "Done."):
        result = agent.continue_task("the goal command failed")
    assert not asked and _about_linters(agent) and all(text.endswith("Fix them in the code.") for text in _about_linters(agent))
    assert "mypy still reports 1 problem(s)" in result and "this task did not change" not in result


def test_two_linters_tell_their_own_problems_in_old_lines(bench):
    bench.write({".flake8": ""})
    flake8, mypy = _marks(bench, "{0}:{1}:1: E1 {2}", "1     total files processed\n"), _marks(bench)
    _, result, asked, _ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n", answer=lambda argv, given: (flake8 if "flake8" in argv else mypy)(argv, given))
    assert len(asked) == 1 and "(flake8, mypy) reports" in asked[0]
    assert ("flake8, in lines this task did not change: 1 problem\na.py:1:1: E1 the word BAD  [bad]\n"
            "mypy, in lines this task did not change: 1 problem\na.py:1:1: error: the word BAD  [bad]\n\n") in asked[0]
    assert all(f"[lint] {name} names 1 problem in lines this task did not change: a.py: " in result for name in ("flake8", "mypy"))


def test_a_problem_that_does_not_count_starts_no_fix_rounds(bench):
    agent, *_ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n")
    assert not hasattr(agent._run_state, "fix_started") and not hasattr(agent._run_state, "lint_rounds")


def test_without_fix_attempts_an_old_problem_stands_only_in_the_answer(bench):
    _, result, asked, _ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n", verify_max_retries=0)
    assert not asked and _LEFT + "the word BAD  [bad]" in result


@pytest.mark.parametrize("since", ["nothing", "another text", "gone"])
def test_an_old_problem_is_named_only_when_the_file_is_as_the_last_look_saw_it(bench, since):
    """The problems stand in an empty line and behind the first 400,000 characters."""
    text = "\n" + "x = 1\n" * 80_000 + "BAD = 1\n"
    kept: dict = {}
    bench.write({"mypy.ini": "[mypy]\n", "a.py": text})
    bench.says(1, "a.py:1:1: error: empty  [x]\na.py:80002:1: error: far down  [x]\nFound 2 errors in 1 file (checked 1 source file)\n")
    bench.lint("a.py", task=(lambda rel: text, kept))
    if since == "another text":
        bench.write({"a.py": text + "y = 1\n"})
    elif since == "gone":
        (bench.folder / "a.py").unlink()
    assert "".join(predone_checks.untouched_left(bench.folder, kept)) == (
        "\n\n[lint] mypy names 2 problems in lines this task did not change: a.py: error: empty  [x]; a.py: error: far down  [x]" if since == "nothing" else "")


@pytest.mark.parametrize("start, now, line, counts", [
    ("a = 1\nb = 2\n", "a = 0\nb = 2", 2, True), ("a = 1\nb = 2\n", "a = 0\nb = 2\n\n", 3, True),
    ("a = 1\nb = 2", "a = 0\nb = 2", 2, False), ("a = 1\n\n", "a = 0\n\n", 2, False), ("a = 1\r\nb = 2\r\n", "a = 0\nb = 2\n", 2, False)],
    ids=["line break taken away", "empty line added", "never had a line break", "old empty line", "other line breaks"])
def test_the_end_of_a_file_is_a_part_of_its_last_line(bench, start, now, line, counts):
    bench.write({".flake8": "", "a.py": now})
    bench.says(1, f"a.py:{line}:1: W1 the end of the file\n1     total files processed\n")
    run = bench.lint("a.py", task=(lambda rel: start, {}))
    assert (len(run.findings), [*run.once]) == ((1, []) if counts else (0, ["flake8"]))


def test_a_stop_during_a_later_linter_tells_nothing(bench, monkeypatch):
    stopped: list = []
    monkeypatch.setattr("localm.plugins.coder.agent.Agent._cancel_check", lambda self: bool(stopped))
    bench.write({".flake8": ""})
    marks = _marks(bench, "{0}:{1}:1: E1 {2}", "1     total files processed\n")
    _, result, asked, told = _checked_task(bench, "a = 1\n", "BAD = 1\n", answer=lambda argv, given: stopped.append(1) or marks(argv, given))
    assert stopped and "lint: stopped while mypy ran" in told and not asked and "[lint]" not in result


def test_what_was_told_is_kept_over_looks_that_compile_errors_cut_short(bench):
    old, kept = "var BAD = 1\nvar b = 2\n", {}
    bench.write({".golangci.yml": 'version: "2"\n'})
    bad, broken = "a.go:{}:1: the word BAD (x)\n", "a.go:3:1: expected declaration (typecheck)\n"
    runs = []
    for text, said in ((old + "oops\n", bad.format(1) + broken), (old + "ooops\n", broken), ("var a = 0\n" + old, bad.format(2)), ("var a = 1\n" + old, bad.format(2))):
        bench.write({"a.go": text})
        bench.says(1, said + "1 issues:\n")
        runs.append(bench.lint("a.go", task=(lambda rel: old, kept)))
    assert [[*run.once] for run in runs] == [["golangci-lint"], [], [], []] and [len(run.findings) for run in runs] == [1, 1, 0, 0]
    assert "names 1 problem in lines this task did not change: a.go: the word BAD" in "".join(predone_checks.untouched_left(bench.folder, kept))


@pytest.mark.parametrize("start, now", [("x = '1\r2'\nb = 2\n", "x = '1\r2'\nNEW\nb = 2\n"), ("b = 2\nc = 3\n", "x = '1\r2'\nNEW\nb = 2\nc = 3\n")])
def test_every_problem_of_a_file_with_a_lone_carriage_return_counts(bench, start, now):
    """Such a character ends a line for some programs and not for others."""
    bench.write({".flake8": "", "a.py": now})
    bench.says(1, "a.py:3:1: E1 in NEW\n1     total files processed\n")
    run = bench.lint("a.py", task=(lambda rel: start, {}))
    assert len(run.findings) == 1 and not run.once


def _coded(agent) -> list[dict]:
    """What was told with a code while *agent* worked, each once and in order."""
    said = [{key: value for key, value in event.items() if key != "type"} for event in agent.on_event.__self__ if str(event.get("code")).startswith("lint_")]
    return [one for n, one in enumerate(said) if one not in said[:n]]


def test_the_lines_about_linters_carry_what_a_page_needs(bench):
    agent, result, *_ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "BAD = 3\n")
    bad = "a.py: error: the word BAD  [bad]"
    left = f"[lint] mypy names 1 problem in lines this task did not change: {bad}"
    still = f"[lint] mypy still reports 1 problem(s) after 2 fix attempt(s): {bad}"
    asks = [{"text": f"the project's linter (mypy) reports 1 problem(s); asking for a fix (round {n})", "code": "lint_fix", "name": "mypy", "count": 1, "round": n} for n in (1, 2)]
    assert _coded(agent) == [
        {"text": "running the project's linters over: a.py", "code": "lint_run", "files": "a.py"}, *asks,
        {"text": still, "code": "lint_still", "name": "mypy", "count": 1, "attempts": 2, "problems": bad},
        {"text": left, "code": "lint_left", "name": "mypy", "count": 1, "problems": bad}]
    assert f"\n\n{left}\n\n{still}" in result


def test_the_line_about_old_problems_carries_the_linters_that_name_them(bench):
    agent, *_ = _checked_task(bench, _BAD_LINE, _BAD_LINE + "c = 3\n")
    assert _coded(agent)[1] == {"text": "the project's linter names problems in lines this task did not change; telling the agent once", "code": "lint_once", "name": "mypy", "count": 0, "round": 0}


@pytest.mark.parametrize("why", ["mypy: cannot start", "it is configured but not installed for this project", "files changed while it ran earlier in this session, so it is not started again"])
def test_the_line_about_a_linter_that_did_not_check_carries_the_reason(bench, why):
    bench.write({"mypy.ini": "[mypy]\n", "a.py": "a = 1\n"})
    bench.says(2, "mypy: cannot start\n")
    watch = predone_checks.Watch()
    if "installed" in why:
        bench.missing.add("mypy")
    elif "session" in why:
        watch.barred.add("mypy")
    (note,) = bench.lint("a.py", watch=watch).notes
    assert note == f"mypy did not check a.py: {why}" and vars(note) == {"code": "lint_skipped", "name": "mypy", "files": "a.py", "why": why}


def test_the_line_about_a_linter_that_says_nothing_or_was_not_started_carries_its_name(bench):
    file, _ = _case(bench, "clang-tidy", 1)
    (silent,), (off,) = bench.lint(file).notes, bench.lint(file, may_start=lambda: False).notes
    assert silent == f"clang-tidy reported nothing for {file}; it does not say which files it looks at" and vars(silent) == {"code": "lint_silent", "name": "clang-tidy", "files": file}
    assert off == "clang-tidy was not started: running was switched off" and vars(off) == {"code": "lint_off", "name": "clang-tidy"}


def test_the_code_of_a_linter_that_did_not_check_reaches_the_page(bench):
    agent, *_ = _checked_task(bench, "a = 1\n", "a = 2\n", answer=lambda argv, given: (2, "mypy: cannot start\n"))
    assert _coded(agent)[1:] == [{"text": "lint: mypy did not check a.py: mypy: cannot start", "code": "lint_skipped", "name": "mypy", "files": "a.py", "why": "mypy: cannot start"}]
