# SPDX-License-Identifier: AGPL-3.0-or-later
"""The real make, rspec, phpunit, node, jest and vitest on small projects: one
with a test, one without and one whose tests are all skipped. A program that is
not installed is skipped by name; make and node are there on every Linux machine
of GitHub."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from localm.plugins.coder import testresults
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
    if program != "make":       # without a test target make ends with an error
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
