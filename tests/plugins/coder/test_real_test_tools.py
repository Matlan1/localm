# SPDX-License-Identifier: AGPL-3.0-or-later
"""The real make, rspec, phpunit, node, jest and vitest on small projects: one
with a test, one without and one whose tests are all skipped. The real cargo, go
and ctest on projects without packages: green, with a failed test, and broken. A
program that is not installed is skipped by name; make, node, cargo, go and cmake
are there on every Linux machine of GitHub."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from localm.plugins.coder import testresults
from localm.plugins.coder.failure_report import failing_ids
from localm.plugins.coder.tools import shell


def _npm(script: str) -> dict:
    return {"package.json": json.dumps({"name": "a", "version": "1.0.0", "scripts": {"test": script}})}


_PHP = """<?php
class ATest extends PHPUnit\\Framework\\TestCase {
    public function testA(): void { %s }
}
"""
_JS = "const {test} = require('node:test');\ntest('a', {skip: %s}, () => {});\n"
_JEST = "test%s('a', () => { expect(1).toBe(1); });\n"
_VITEST = "import {test, expect} from 'vitest';\ntest%s('a', () => { expect(1).toBe(1); });\n"
# Program: command, files of every project, and the test file with its text
# when the test runs and when it is skipped.
_TOOLS = {
    "make": ("make test", {}, "Makefile", "test:\n\t@echo ran\n", "test:\n"),
    "rspec": ("rspec", {"spec/.keep": ""}, "spec/a_spec.rb",
              "RSpec.describe('a') { it('b') { expect(1).to eq(1) } }\n",
              "RSpec.describe('a') { xit('b') { expect(1).to eq(1) } }\n"),
    "phpunit": ("phpunit tests", {"tests/.keep": ""}, "tests/ATest.php",
                _PHP % "$this->assertTrue(true);", _PHP % "$this->markTestSkipped('later');"),
    "node": ("npm test", _npm("node --test"), "a.test.js", _JS % "false", _JS % "true"),
    "jest": ("npm test", _npm("jest --passWithNoTests"), "a.test.js", _JEST % "", _JEST % ".skip"),
    "vitest": ("npm test", _npm("vitest run --passWithNoTests"), "a.test.mjs", _VITEST % "",
               _VITEST % ".skip"),
}


@pytest.mark.parametrize("program", _TOOLS)
def test_the_real_program_is_read_right(tmp_path, program):
    if shutil.which(program) is None:
        there = os.environ.get("GITHUB_ACTIONS") and sys.platform == "linux"
        assert not (there and program in ("make", "node")), f"{program} is not installed"
        pytest.skip(f"{program} is not installed")
    command, files, name, runs, skipped = _TOOLS[program]
    cases = {"runs": runs, "skipped": skipped}
    if program != "make":
        cases["without"] = None
    for case, text in cases.items():
        folder = tmp_path / case
        for file, content in {**files, **({name: text} if text is not None else {})}.items():
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_text(content, encoding="utf-8", newline="\n")
        result = shell.tool_run_shell(folder, command, timeout=120)
        assert result.ok, (case, result.output)
        state, _why = testresults.read_tests(testresults.test_program(command), result.test_output)
        if case == "runs":
            assert result.tests_state == "", result.output
            assert state == (testresults.UNREAD if program == "make" else testresults.RAN), result.output
        else:
            assert state == result.tests_state == testresults.NONE, (case, result.output)


# Program: files of the project, the file with the code, and its text when the test
# passes, fails and does not compile; the name of the failed test.
_COMPILED = {
    "cargo": ({"Cargo.toml": "[package]\nname = 'x'\nversion = '0.1.0'\nedition = '2021'\n"}, "src/lib.rs",
              "#[test] fn adds() { assert_eq!(1, 1); }\n", "#[test] fn adds() { assert_eq!(1, 2); }\n",
              "#[test] fn adds() { nope(); }\n", "adds"),
    "go": ({"go.mod": "module example.com/x\n\ngo 1.20\n"}, "x_test.go",
           "package x\nimport \"testing\"\nfunc TestAdds(t *testing.T) {}\n",
           "package x\nimport \"testing\"\nfunc TestAdds(t *testing.T) { t.Fatal(\"no\") }\n",
           "package x\nimport \"testing\"\nfunc TestAdds(t *testing.T) { nope() }\n", "TestAdds"),
    "cmake": ({"CMakeLists.txt": "cmake_minimum_required(VERSION 3.16)\nproject(x C)\nenable_testing()\n"
                                 "add_executable(app app.c)\nadd_test(NAME adds COMMAND app)\n"}, "app.c",
              "int main(void) { return 0; }\n", "int main(void) { return 1; }\n", "int main(void) { return nope; }\n", "adds"),
}


@pytest.mark.parametrize("program", _COMPILED)
def test_the_real_program_names_the_failed_test(tmp_path, monkeypatch, program):
    if shutil.which(program) is None:
        assert not (os.environ.get("GITHUB_ACTIONS") and sys.platform == "linux"), f"{program} is not installed"
        pytest.skip(f"{program} is not installed")
    for name, value in {"CARGO_NET_OFFLINE": "true", "GOPROXY": "off", "GOTOOLCHAIN": "local", "GOFLAGS": "-mod=mod"}.items():
        monkeypatch.setenv(name, value)
    files, file, green, red, broken, failed = _COMPILED[program]
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / file).parent.mkdir(exist_ok=True)

    def run(text):
        (tmp_path / file).write_text(text, encoding="utf-8", newline="\n")
        return shell.tool_run_tests(tmp_path)
    result = run(green)
    assert result.ok and result.tests_ran, result.output
    result = run(red)
    assert not result.ok and failed in failing_ids(result.test_output), result.output
    assert result.why["code"] == "tests_failed", result.output
    result = run(broken)
    assert not result.ok and result.why == {"code": "build_failed"}, result.output
    assert failed not in failing_ids(result.test_output)
