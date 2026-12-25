# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which versions the coder reads from the files of a project (Kotlin, the toolchains of
Go, Rust and .NET, Deno), which package manager runs its tests, and what a test
run of Deno says."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from localm.plugins.coder import langdetect, verify
from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.failure_report import failing_ids, failure_report
from localm.plugins.coder.session_tests import run_session_tests
from localm.plugins.coder.testcalls import runner_call
from localm.plugins.coder.testrunners import TestPlan, plan_as_command
from localm.plugins.coder.testresults import FAILED, NONE, RAN, UNREAD, read_failed, read_tests, test_env as environment_for
from localm.plugins.coder.tools import base, shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_empty_test_runs import _session
from tests.plugins.coder.test_loose_call_format import _xml


def _put(folder: Path, files: dict) -> Path:
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


_CATALOG = '[versions]\nkotlin = "2.1.0"\n'
_CARGO = '[package]\nname = "a"\nedition = "2021"\n'


@pytest.mark.parametrize("files, said", [
    ({"build.gradle.kts": 'plugins { kotlin("jvm") version "2.0.21" }\nkotlin { jvmToolchain(17) }\n'}, ["Kotlin 2.0.21"]),
    ({"build.gradle.kts": 'plugins { id("org.jetbrains.kotlin.jvm") version "1.8.0" }\n'}, ["Kotlin 1.8.0"]),
    ({"build.gradle": "ext.kotlin_version = '1.9.24'\napply plugin: 'org.jetbrains.kotlin.jvm'\n"}, ["Kotlin 1.9.24"]),
    ({"build.gradle.kts": "plugins { alias(libs.plugins.kotlin.jvm) }\n", "src/main/kotlin/A.kt": "", "gradle/libs.versions.toml": _CATALOG},
     ["Kotlin 2.1.0"]),
    ({"pom.xml": "<project><properties><kotlin.version>1.9.0</kotlin.version></properties><artifactId>kotlin-maven-plugin</artifactId></project>"},
     ["Java", "Kotlin 1.9.0"]),
    ({"settings.gradle.kts": 'include("app", "lib")\n', "app/build.gradle.kts": "plugins { alias(libs.plugins.kotlin.jvm) }\n",
      "app/src/main/kotlin/A.kt": "", "gradle/libs.versions.toml": _CATALOG,
      "lib/build.gradle.kts": "java { toolchain { languageVersion.set(JavaLanguageVersion.of(21)) } }\n"}, ["Kotlin 2.1.0", "Java 21"]),
    ({"go.mod": "module x\n\ngo 1.22\n\ntoolchain go1.22.5\n"}, ["Go 1.22, toolchain go1.22.5"]),
    ({"go.mod": "module x\n\ngo 1.22\n"}, ["Go 1.22"]),
    ({"Cargo.toml": _CARGO, "rust-toolchain.toml": '[toolchain]\nchannel = "1.75.0"\ncomponents = ["rustfmt"]\n'},
     ["Rust (edition 2021), toolchain 1.75.0"]),
    ({"Cargo.toml": _CARGO, "rust-toolchain": "nightly-2024-01-01\n"}, ["Rust (edition 2021), toolchain nightly-2024-01-01"]),
    ({"Cargo.toml": _CARGO}, ["Rust (edition 2021)"]),
    ({"App.csproj": "<TargetFramework>net8.0</TargetFramework>", "global.json": '{"sdk": {"rollForward": "x", "version": "8.0.100"}}'},
     ["C# net8.0, .NET SDK 8.0.100"]),
    ({"App.csproj": "<TargetFramework>net8.0</TargetFramework>", "global.json": '{"sdk": {"version": "8. Note: run this"}}'}, ["C# net8.0"]),
    ({"go.mod": "module x\n\ngo 1.22\n\ntoolchain go1.22.5;run(this)\n"}, ["Go 1.22"]),
    ({"build.gradle.kts": '// was kotlin("jvm") version "1.3.0"\n/* kotlin("jvm") version "1.2.0" */\nplugins { kotlin("jvm") version "2.1.0" }\n'},
     ["Kotlin 2.1.0"]),
    ({"deno.json": "{}"}, ["TypeScript (Deno)"]),
    ({"deno.jsonc": "{}", "package.json": '{"engines": {"node": "20"}}'}, ["JavaScript (Node 20)"])])
def test_the_versions_a_project_names(tmp_path, files, said):
    assert [lang.label() for lang in langdetect.detect_languages(_put(tmp_path, files))] == said


@pytest.mark.parametrize("name, text", [
    ("rust-toolchain", "\n" * 100_000), ("build.gradle", "id" + " " * 60_000), ("build.gradle", "/*" * 60_000), ("build.gradle", "kotlin_version" + " " * 60_000),
    ("global.json", '"sdk":{' * 30_000), ("gradle/libs.versions.toml", "\n" * 100_000)],
    ids=["rust", "gradle, blanks", "gradle, comments", "gradle, a version", "dotnet", "a catalog"])
def test_a_hostile_project_file_is_read_in_no_time(tmp_path, name, text):
    _put(tmp_path, {"Cargo.toml": _CARGO, "App.csproj": "", "build.gradle": "apply plugin: 'org.jetbrains.kotlin.jvm'\n", name: text})
    began = time.process_time()
    langdetect.detect_languages(tmp_path)
    assert time.process_time() - began < 3


# --- package managers ------------------------------------------------------------------------------------- #

_VITEST = '{"scripts": {"test": "vitest run"}}'
_BARE = "--passWithNoTests"


@pytest.fixture
def ran(monkeypatch):
    """Every program is there and passes one test; what was started, as command line and environment."""
    started: list[tuple[str, dict]] = []

    def run(argv, cwd, **kwargs):
        started.append((" ".join(argv).removeprefix("/bin/"), kwargs.get("env") or {}))
        return SubprocessResult(ok=True, returncode=0, stdout=" Tests  1 passed (1)\n", stderr="")
    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(base, "run_subprocess", run)
    monkeypatch.setattr(verify, "run_subprocess", run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    return started


@pytest.mark.parametrize("files, manager, command", [
    ({"package.json": _VITEST}, "npm", f"npm test -- {_BARE}"), ({"package.json": _VITEST, "yarn.lock": ""}, "yarn", f"yarn test {_BARE}"),
    ({"package.json": _VITEST, "pnpm-lock.yaml": ""}, "pnpm", f"pnpm test {_BARE}"),
    ({"package.json": _VITEST, "bun.lock": ""}, "bun", f"bun run test {_BARE}"), ({"package.json": "{}", "bun.lockb": ""}, "bun", "bun test"),
    ({"package.json": '{"packageManager": "pnpm@10.1.0", "scripts": {"test": "jest"}}', "yarn.lock": ""}, "pnpm", f"pnpm test {_BARE}")])
def test_the_package_manager_of_a_project_runs_its_tests(tmp_path, ran, files, manager, command):
    _put(tmp_path, files)
    assert langdetect.package_manager(tmp_path) == manager
    assert shell.tool_run_tests(tmp_path).ok and [line for line, _env in ran] == [command]


def test_the_lock_file_of_a_workspace_stands_above_the_package(tmp_path):
    _put(tmp_path, {"pnpm-lock.yaml": "", "repo/web/package.json": _VITEST, "repo/web/src/a.js": ""})
    (tmp_path / "repo" / ".git").mkdir()
    assert langdetect.package_manager(tmp_path / "repo" / "web") == "npm"
    _put(tmp_path, {"repo/bun.lock": ""})
    assert langdetect.package_manager(tmp_path / "repo" / "web") == "bun"
    _put(tmp_path, {"repo/package.json": '{"packageManager": "pnpm@9.1.0"}'})
    assert langdetect.package_manager(tmp_path / "repo" / "web") == "pnpm"


@pytest.mark.parametrize("runner, command", [("pnpm", f"pnpm test {_BARE}"), ("bun", f"bun run test {_BARE}"), ("deno", "deno test")])
def test_the_model_can_name_the_package_manager(tmp_path, ran, runner, command):
    assert shell.tool_run_tests(_put(tmp_path, {"package.json": _VITEST}), runner=runner).ok
    assert [line for line, _env in ran] == [command]


def test_pnpm_installs_nothing_when_localm_starts_it(tmp_path, ran):
    _put(tmp_path, {"package.json": _VITEST, "pnpm-lock.yaml": "", "a.test.js": ""})
    shell.tool_run_tests(tmp_path)
    run_session_tests(tmp_path, ["a.test.js"])
    verify.run_verify(verify.detect_verify_command(tmp_path) or [], tmp_path)
    assert len(ran) == 3 and all(
        env["pnpm_config_verify_deps_before_run"] == env["npm_config_verify_deps_before_run"] == "false"
        and env["pnpm_config_pm_on_fail"] == "ignore" and env["COREPACK_ENABLE_NETWORK"] == "0" for _line, env in ran)
    typed, other = environment_for("pnpm test") or {}, environment_for(["npm", "test"]) or {}
    assert "pnpm_config_pm_on_fail" not in {**typed, **other}
    assert set(os.environ) <= set(environment_for(["pnpm", "test"]) or {})


# --- Deno ------------------------------------------------------------------------------------------------- #

@pytest.mark.parametrize("files, command", [
    ({"deno.json": "{}"}, "deno test"), ({"deno.jsonc": '{"tasks": {"dev": {"command": "x"}, "test": "deno test -A"}}'}, "deno task test"),
    ({"deno.json": '{"tasks": {"dev": "test"}}'}, "deno test"), ({"deno.json": "{}", "package.json": "{}"}, "deno test"),
    ({"deno.json": "{}", "package.json": _VITEST}, f"npm test -- {_BARE}")])
def test_a_deno_project_is_tested_with_deno(tmp_path, ran, files, command):
    result = shell.tool_run_tests(_put(tmp_path, files))
    assert [line for line, _env in ran] == [command]
    assert f"<runner>{'npm' if command.startswith('npm') else 'deno'} test</runner>" in result.output


@pytest.mark.parametrize("files, checked", [
    ({"package.json": _VITEST, "pnpm-lock.yaml": ""}, ["/bin/pnpm", "test", "--passWithNoTests"]), ({"package.json": "{}", "bun.lock": ""}, None),
    ({"package.json": "{}", "bun.lock": "", "a.test.js": ""}, ["/bin/bun", "test"])])
def test_the_check_of_a_project_is_run_by_its_package_manager(tmp_path, ran, files, checked):
    assert verify.detect_verify_command(_put(tmp_path, files)) == checked


def test_bun_without_a_script_runs_the_tests_of_a_change(tmp_path, ran):
    outcome = run_session_tests(_put(tmp_path, {"package.json": "{}", "bun.lock": "", "a.test.js": ""}), ["a.test.js"])
    assert [line for line, _env in ran] == ["bun test a.test.js"] and outcome.why == {"a.test.js": "nothing shows that it ran"}


@pytest.mark.parametrize("command, output, code, started", [
    (["/bin/go", "test", "./..."], "a.go:3:8: module lookup disabled by GOPROXY=off\nFAIL\tx [setup failed]\n", 1, False),
    (["/bin/go", "test", "./..."], "go: go.mod requires go >= 1.99 (running go 1.22; GOTOOLCHAIN=local)\n", 1, False),
    (["/bin/dotnet", "test"], "/sdk/x.targets(266,5): error NETSDK1005: Assets file has no target for 'net9.0'. [/x/x.csproj]\n", 1, False),
    (["/bin/cargo", "test"], "error: failed to download `serde v1.0.200`\n\nCaused by:\n  attempting to make an HTTP request, but --offline was specified\n", 101, False),
    (["/bin/go", "test", "./..."], "--- FAIL: TestA (0.00s)\nFAIL\tx\t0.1s\n", 1, True), (["/bin/mvn", "test"], "BUILD SUCCESS\n", 0, True)])
def test_the_check_localm_found_downloads_nothing(tmp_path, monkeypatch, command, output, code, started):
    seen = []
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    monkeypatch.setattr(verify, "run_subprocess", lambda argv, cwd, **k: seen.append((argv, k["env"] or {})) or SubprocessResult(
        ok=code == 0, returncode=code, stdout=output, stderr=""))
    outcome = verify.run_verify(command, tmp_path)
    assert verify.launch_failed(outcome) is not started and outcome[0] == (code if started else 125)
    name, options, variable = {"/bin/go": ("GOPROXY", [], "off"), "/bin/cargo": ("CARGO_NET_OFFLINE", [], "true"), "/bin/mvn": ("", ["-o"], None),
                               "/bin/dotnet": ("", ["--no-restore"], None)}[command[0]]
    assert seen[0][0] == [*command, *options] and seen[0][1].get(name) == variable
    verify.run_verify("go test ./...", tmp_path)
    assert "GOPROXY" not in seen[-1][1] or seen[-1][1]["GOPROXY"] != "off"


_DENO_TASK = {"deno.json": '{"tasks": {"test": "MODE=a deno test -A --allow-read=\\"a b\\""}, "imports": {"chalk": "npm:chalk@5"}}', "a_test.ts": ""}


def test_the_test_task_of_deno_is_started_as_the_test_it_holds(tmp_path, ran):
    _put(tmp_path, _DENO_TASK)
    verify.run_verify(verify.detect_verify_command(tmp_path), tmp_path)
    run_session_tests(tmp_path, ["a_test.ts"])
    inner = "deno test -A --allow-read=a b --cached-only"
    assert [line for line, _env in ran] == [inner, f"{inner} a_test.ts"] and all(env["MODE"] == "a" for _line, env in ran)


@pytest.mark.parametrize("folder", ["proj", "my proj", "a(b)"])
def test_a_wrapper_in_a_quoted_path_is_known(tmp_path, monkeypatch, ran, folder):
    plan = TestPlan("gradle", (("test", (str(tmp_path / folder / "gradlew.bat"), "test")),), env={"JAVA_HOME": "/jdk"})
    monkeypatch.setenv("GRADLE_USER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    _put(tmp_path / folder, {"build.gradle": "", "gradlew": "", "gradlew.bat": "", "gradle/wrapper/gradle-wrapper.properties":
                             "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.5-bin.zip\n"})
    outcome = verify.run_verify(verify.FoundCommand(plan_as_command(plan)), tmp_path / folder)
    assert not ran and outcome.why == "gradlew would download its Gradle first"


def test_the_check_of_a_cmake_project_downloads_nothing(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    monkeypatch.setattr(verify, "run_subprocess", lambda argv, cwd, **k: seen.append(k["env"] or {}) or SubprocessResult(
        ok=False, returncode=1, stdout="ERROR: No matching distribution found for x\n", stderr=""))
    command = verify.detect_verify_command(_put(tmp_path, {
        "CMakeLists.txt": "project(x C)\n", "test_a.c": "", "build/CMakeCache.txt": f"CMAKE_HOME_DIRECTORY:INTERNAL={tmp_path.as_posix()}\n"}))
    assert isinstance(command, str) and verify.launch_failed(verify.run_verify(command, tmp_path))
    assert not verify.launch_failed(verify.run_verify("".join(["cmake --build build && ", "ctest"]), tmp_path))
    assert seen[0]["PIP_NO_INDEX"] == "1" and "PIP_NO_INDEX" not in seen[1]


def test_a_check_that_would_need_a_download_says_what_is_missing(tmp_path, monkeypatch):
    _put(tmp_path, {"go.mod": "module x\n"})
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    agent, answer, backend, _events = _session(
        tmp_path, monkeypatch, [_xml("write_file", path="a.go", content="package x\n"), "Done."],
        [(1, "a.go:3:8: module lookup disabled by GOPROXY=off\nFAIL\tx [setup failed]\nFAIL\n")], verify_cmd=["/bin/go", "test", "./..."])
    assert agent.last_verify_state == "inconclusive" and len(backend.calls) == 2
    assert "a.go:3:8: module lookup disabled by GOPROXY=off" in answer and "[tests fail" not in answer


def test_the_check_of_a_deno_project_needs_a_task_or_a_test_file(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    assert verify.detect_verify_command(_put(tmp_path / "none", {"deno.json": "{}"})) is None
    assert verify.detect_verify_command(_put(tmp_path / "file", {"deno.json": "{}", "a_test.ts": ""})) == ["/bin/deno", "test"]
    assert verify.detect_verify_command(_put(tmp_path / "task", {"deno.json": '{"tasks": {"test": "deno test"}}'})) == [
        "/bin/deno", "task", "test"]


@pytest.mark.parametrize("output, code, state", [
    ("running 1 test from ./a.test.ts\nadds ... ok (1ms)\n\nok | 1 passed | 0 failed (1ms)\n", 0, "passed"),
    ("running 0 tests from ./a.test.ts\n\nok | 0 passed | 0 failed (1ms)\n", 0, "inconclusive"),
    ("ok | 1 passed | 0 failed (1ms)\n", 0, "inconclusive"),
    ("running 1 test from ./a.test.ts\nadds ... FAILED (1ms)\n\nFAILED | 0 passed | 1 failed (1ms)\n", 1, "failed")])
def test_the_covering_test_of_a_deno_project_is_run_by_name(tmp_path, ran, monkeypatch, output, code, state):
    monkeypatch.setattr(base, "run_subprocess", lambda argv, cwd, **_: ran.append((" ".join(argv), {})) or SubprocessResult(
        ok=code == 0, returncode=code, stdout=output, stderr=""))
    outcome = run_session_tests(_put(tmp_path, {"deno.json": "{}", "a.test.ts": "", "b_test.ts": ""}), ["a.test.ts"])
    assert [line for line, _env in ran] == ["/bin/deno test a.test.ts --cached-only"] and outcome.state == state


_DENO_RED = ("running 2 tests from ./a_test.ts\nadds ... ok (1ms)\nbad ... FAILED (2ms)\n\n ERRORS \n\nbad => ./a_test.ts:5:6\n"
             "error: AssertionError: Values are not equal.\n\n    [Diff] Actual / Expected\n\n-   1\n+   2\n\n"
             "    at file:///x/a_test.ts:6:3\n\n FAILURES \n\nbad => ./a_test.ts:5:6\n\nFAILED | 1 passed | 1 failed (10ms)\n\nerror: Test failed\n")


@pytest.mark.parametrize("output, state", [
    ("ok | 2 passed (1 step) | 0 failed (5ms)\n", RAN), ("ok | 0 passed | 0 failed | 3 filtered out (2ms)\n", NONE),
    ("ok | 0 passed | 0 failed | 2 ignored (2ms)\n", NONE), (_DENO_RED, FAILED), ("Task dev\n", UNREAD)])
def test_what_a_run_of_deno_says(output, state):
    assert read_tests("deno", output)[0] == state


# --- what the tools print ---------------------------------------------------------------------------------- #

_BUN = "bun test v1.5.0 (9749a871a)\n\na.test.js:\n"
_BUN_RED = (_BUN + "2 | test('bad', () => { throw new Error('x'); });\n                                           ^\nerror: x\n"
            "      at <anonymous> (/x/a.test.js:2:40)\n(fail) bad [0.15ms]\n(pass) fine [0.02ms]\n\n 1 pass\n 1 fail\nRan 2 tests across 1 file. [2.00ms]\n")
_VITEST_SKIPPED = " \u2193 a.test.js (1 test | 1 skipped)\n\n Test Files  1 skipped (1)\n      Tests  1 skipped (1)\n   Start at  11:52:30\n"


@pytest.mark.parametrize("command, output, code, state", [
    ("bun test", _BUN + "(pass) good [0.03ms]\n\n 1 pass\n 0 fail\nRan 1 test across 1 file. [3.00ms]\n", 0, "passed"),
    ("bun run test", "$ bun test\n" + _BUN + "(skip) later\n\n 0 pass\n 1 skip\n 0 fail\nRan 1 test across 1 file. [2.00ms]\n", 0, None),
    ("bun test", _BUN_RED, 1, "failed"),
    ("bun test", "bun test v1.5.0 (9749a871a)\nNo tests found!\n\nTests need \".test\"\n", 1, None),
    ("bun test -t x", _BUN + "\nerror: regex \"x\" matched 0 tests. Searched 1 file (skipping 1 test) [2.00ms]\n", 1, None),
    ("pnpm --config.verify-deps-before-run=false test", "$ vitest run\n\n" + _VITEST_SKIPPED, 0, None),
    ("npx vitest run", _VITEST_SKIPPED, 0, None), ("npx vitest run", "\nNo test files found, exiting with code 1\n", 1, None),
    ("npx jest", "Test Suites: 1 skipped, 0 of 1 total\nTests:       1 skipped, 1 total\nSnapshots:   0 total\n", 0, None),
    ("npx jest", "No tests found, exiting with code 1\n", 1, None), ("npx mocha", "\n\n  0 passing (1ms)\n\n", 0, None),
    ("npx mocha", "Error: No test files found: \"test\"\n", 1, None), ("npx mocha", "\n\n  1 passing (1ms)\n\n", 0, "passed"),
    ("node --test", "\u2139 tests 0\n\u2139 suites 0\n\u2139 pass 0\n\u2139 fail 0\n", 0, None),
    ("node --test nothing.test.js", "Could not find 'nothing.test.js'\n", 1, None),
    ("go test -v ./...", "=== RUN   TestA\n--- SKIP: TestA (0.00s)\nPASS\nok  \tx\t0.002s\n", 0, None),
    ("go test -v ./...", "=== RUN   TestA\n--- SKIP: TestA (0.00s)\n=== RUN   TestB\n--- PASS: TestB (0.00s)\nPASS\nok  \tx\t0.002s\n", 0, "passed"),
    ("cargo test", "running 2 tests\ntest adds ... ok\n", 0, "unknown"),
    ("cargo test", "running 1 test\ntest adds ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n\nrunning 2 tests\ntest runs ... ok\n", 0, "unknown"),
    ("dotnet test", "Test run summary: Failed!\n  total: 2\n  failed: 1\n  succeeded: 1\n", 0, "failed"),
    ("mvn test -Dtest=Typo", "[INFO] --- surefire:3.5.2:test (default-test) @ x ---\n[INFO] BUILD SUCCESS\n", 0, None),
    ("gradle test", "> Task :test FAILED\n\n* What went wrong:\n> There are test sources present and no filters are applied, "
     "but the test task did not discover any tests to execute.\n", 1, None),
    ("timeout 60 go test ./... -run X", "ok  \tx\t0.1s [no tests to run]\n", 0, None), ("env A=1 nice -n 5 go test -run X", "ok  \tx\t0.1s [no tests to run]\n", 0, None),
    ("sudo go test ./...", "ok  \tx\t0.1s\n", 0, "passed"), ("CI=1 npx vitest run", _VITEST_SKIPPED, 0, None),
    ("php vendor/bin/phpunit --filter X", "PHPUnit 11.0\n\nNo tests executed!\n", 0, None),
    ("php -d memory_limit=1G vendor/bin/phpunit", "OK (3 tests, 4 assertions)\n", 0, "passed"),
    ("bundle exec rspec -e X", "0 examples, 0 failures\n", 0, None), ("bundle exec rspec", "3 examples, 0 failures\n", 0, "passed"),
    ("dotnet test --no-restore", "", 0, "unknown"), ("dotnet test", "Test run summary: Zero tests ran\n  total: 1\n  failed: 0\n  succeeded: 0\n  skipped: 1\n", 0, None),
    ("dotnet test --filter X", "Test run summary: Zero tests ran\n  error: 1\n  total: 0\n  failed: 0\n  succeeded: 0\n  skipped: 0\n", 8, None),
    ("go test -json -run X", '{"Action":"output","Package":"x","Output":"ok  \\tx\\t0.1s [no tests to run]\\n"}\n', 0, None),
    ("go test -json ./...", '{"Action":"output","Package":"x","Output":"--- PASS: TestA \\q (0.00s)\\n"}\n'
     '{"Action":"output","Package":"x","Output":"ok  \\tx\\t0.1s\\n"}\n', 0, "passed"),
    ("pytest test_a.py::test_x", "ERROR: not found: /x/test_a.py::test_x\n(no match in any of [<Module test_a.py>])\n\n"
     "===== no tests ran in 0.00s =====\n", 4, None)])
def test_passed_is_only_said_of_a_run_that_tested_something(tmp_path, monkeypatch, command, output, code, state):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=code == 0, returncode=code, stdout=output, stderr=""))
    run = read_test_run("run_shell", command, shell.tool_run_shell(tmp_path, command))
    assert (run and run["state"]) == state


def test_a_failed_test_of_bun_is_named():
    assert failing_ids(_BUN_RED) == {"bad"} and "error: x" in failure_report(_BUN_RED)


@pytest.mark.parametrize("files, test, output, code", [
    ({"package.json": _VITEST, "pnpm-lock.yaml": "", "a.test.js": ""}, "a.test.js",
     "$ vitest run\n/bin/sh: 1: vitest: not found\n[ELIFECYCLE] Test failed. See above for more details.\n", 127),
    ({"package.json": _VITEST, "a.test.js": ""}, "a.test.js", "'vitest' is not recognized as an internal or external command,\n", 1),
    ({"deno.json": "{}", "a_test.ts": ""}, "a_test.ts", "\x1b[31merror\x1b[0m: Failed loading https://registry.npmjs.org/is-number for "
     "package \"is-number\"\n    0: error sending request for url\n", 1),
    ({"go.mod": "module x\n", "a_test.go": "func TestA(t *testing.T) {}\n"}, "a_test.go",
     "# x\nx.go:3:8: module lookup disabled by GOPROXY=off\nFAIL\tx [setup failed]\nFAIL\n", 1),
    ({"build.gradle": "", "ATest.java": ""}, "ATest.java", "> Task :compileTestJava FAILED\n\n* What went wrong:\n"
     "> Could not resolve all files for configuration ':testCompileClasspath'.\n", 1)])
def test_a_run_that_could_not_begin_is_no_failure_of_the_change(tmp_path, monkeypatch, ran, files, test, output, code):
    for place in (shell, base):
        monkeypatch.setattr(place, "run_subprocess", lambda *a, **k: SubprocessResult(
            ok=False, returncode=code, stdout=output, stderr=""))
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert (outcome.state, outcome.unrun, outcome.failed_runs) == ("inconclusive", [test], [])


def test_a_failed_test_of_deno_is_named_with_its_error():
    assert failing_ids(_DENO_RED) == {"bad"}
    report = failure_report(_DENO_RED)
    assert "a_test.ts:5:6" in report and "Values are not equal" in report and "adds" not in report


def test_deno_without_a_test_file_ran_none():
    assert read_failed(["deno", "test"], "error: No test modules found\n") == (NONE, "deno found no test files")
    call = runner_call("deno task test")
    assert call and call.runner == "deno test" and runner_call("deno task dev") is None
