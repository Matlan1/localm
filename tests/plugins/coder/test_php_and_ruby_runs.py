# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder says about runs of the PHP and Ruby test programs.

``tests/fixtures/coder_php_ruby_runs.json`` holds what PHPUnit 9 to 12, Pest 3 and 4, RSpec 3, minitest 5 and 6, test-unit, Rails 8,
rake, Laravel's test command and Bundler 4 printed on Linux and Windows, with their command and exit code and what is to be said."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from localm.plugins.coder import own_run, verify
from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.failure_report import failing_ids, failure_report
from localm.plugins.coder.session_tests import SessionTests
from localm.plugins.coder.shown_tests import shown_tests
from localm.plugins.coder.testcalls import run_words, runner_call
from localm.plugins.coder.testresults import _ANSI, FAILED, NONE, RAN, STOPPED, UNSURE, read_failed, read_run, test_program as program_of
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult

RUNS = json.loads((Path(__file__).parents[2] / "fixtures" / "coder_php_ruby_runs.json").read_text(encoding="utf-8"))
_ALL = pytest.mark.parametrize("name", RUNS)


def _said(command, run, **where) -> tuple:
    return (read_failed if run["exit"] else read_run)(command, run["output"], **where)


@_ALL
def test_every_recorded_run_is_read_right(name):
    run = RUNS[name]
    for command in (run["argv"], shlex.join(run["argv"])):
        assert _said(command, run) == (run["state"], run["why"]), command
    assert sorted(failing_ids(run["output"])) == run["failing"] or not run["exit"]
    shown = shown_tests(run["output"])
    assert sorted(shown.passed) == run["passed"]
    assert [shown.all, shown.red, shown.left] == run["counts"]


@pytest.mark.parametrize("name", [name for name, run in RUNS.items() if run["state"] == RAN])
def test_without_its_total_no_run_counts_as_passed(name):
    run, total = RUNS[name], (r'(?m)^(?:\d+ (?:examples?|runs|tests), .*|OK \(\d+ tests?.*|Tests: \d+, .*|.*Tests:.*assertions\).*)$|"summary":\{[^}]*\}'
                              r'|\d+ examples, \d+ failures')
    text, taken = re.subn(total, "", _ANSI.sub("", run["output"]))
    assert taken
    assert read_run(run["argv"], text)[0] in (UNSURE, NONE)


@pytest.mark.parametrize("name", [name for name, run in RUNS.items() if run["failing"]])
def test_each_failing_test_has_its_section(name):
    report = failure_report(RUNS[name]["output"])
    assert all(failing in report.replace("\n", " ") for failing in RUNS[name]["failing"])
    assert re.search(r"[Ee]xpected|asserting|Error|Exception|boom|failed", report)


@pytest.mark.parametrize("command, program", [
    ("php vendor/bin/pest --filter a", "pest"), ("php -d memory_limit=1G vendor/bin/phpunit", "phpunit"), ("vendor\\bin\\pest.bat", "pest"),
    ("php artisan test", "pest"), ("php artisan migrate", None), ("composer test", "composer"), ("composer run-script test:unit", "composer"),
    ("composer install", None), ("composer run lint", None), ("bin/rails test test/a_test.rb", "minitest"), ("ruby bin/rails test:models", "minitest"),
    ("bin/rails server", None), ("rails db:test:prepare", None), ("rake test", "minitest"), ("bundle exec rake spec", "minitest"),
    ("rake test:prepare", None), ("rake -T test", None), ("rake", None), ("ruby -Itest -Ilib test/a_test.rb", "minitest"),
    ("ruby -I test spec/a_spec.rb", "minitest"), ("ruby app.rb", None), ("ruby -e 'puts 1'", None),
    ("ruby -Itest -e \"Dir['test/*_test.rb'].each { |f| require f }\"", "minitest"), ("ruby -rbundler/setup -S rspec", "rspec"),
    ("ruby -c test/a_test.rb", None), ("ruby -wc test/a_test.rb", None), ("ruby -cw test/a_test.rb", None), ("rake -D test", None), ("rake -W test", None),
    ("php phpunit.phar", "phpunit"), ("php composer.phar test", "composer"), ("composer -d api test", "composer"),
    ("composer exec phpunit", "phpunit"), ("composer exec -- pest", "pest"), ("./vendor/bin/sail test", "pest"),
    ("vendor/bin/sail artisan test", "pest"), ("ruby x/bundled.rb rspec-core rspec --color", "rspec"), ("bundle exec rspec", "rspec"), ("bundle install", None), ("bin/rspec spec", "rspec"),
])
def test_which_program_a_command_runs_the_tests_of(command, program):
    assert program_of(command) == program_of(shlex.split(command, posix="\\" not in command)) == program
    assert (runner_call(command) is not None) == (program is not None)


_UNIT, _RAILS, _RSPEC = "OK (3 tests, 3 assertions)\n", "3 runs, 3 assertions, 0 failures, 0 errors, 0 skips\n", "3 examples, 0 failures\n"


@pytest.mark.parametrize("file, text, command, green, state", [
    (".rspec", "--color\n--dry-run\n", "rspec", _RSPEC, NONE), (".rspec-local", "--dry-run", "bundle exec rspec", _RSPEC, NONE),
    (".rspec", "# --dry-run\n", "rspec", _RSPEC, RAN),
    ("composer.json", '{"scripts": {"test": "phpunit --list-tests"}}', "composer test", _UNIT, NONE),
    ("composer.json", '{"scripts": {"test": ["@lint", "@all"], "all": "phpunit --list-tests", "lint": "@test"}}', "composer test", _UNIT, NONE),
    ("composer.json", '{"scripts": {"test": "phpunit", "cs:check": "php-cs-fixer fix --dry-run --diff"}}', "composer test", _UNIT, RAN),
    ("composer.json", '{"scripts": {"test": ["@refactor", "phpunit"], "refactor": "rector --dry-run"}}', "composer test", _UNIT, RAN),
    ("composer.json", '{"scripts": {"test": ["pest --list-tests", "phpunit"]}}', "composer test", _UNIT, RAN),
    ("composer.json", '{"scripts": ["--dry-run"]}', "composer test", _UNIT, RAN), ("composer.json", "{", "composer test", _UNIT, RAN),
    ("Rakefile", 'RSpec::Core::RakeTask.new { |t| t.rspec_opts = "--dry-run" }\n', "rake spec", _RSPEC, NONE),
    ("Rakefile", 'task(:release) { sh "gem release --dry-run" }\n', "rake test", _RAILS, RAN),
])
def test_a_run_that_only_lists_the_tests_is_no_pass(tmp_path, file, text, command, green, state):
    assert read_run(command, green, tmp_path)[0] == RAN
    (tmp_path / file).write_text(text, encoding="utf-8")
    assert read_run(command, green, tmp_path)[0] == state


def test_the_variable_of_rspec_counts_too(monkeypatch):
    monkeypatch.setenv("SPEC_OPTS", "--dry-run")
    assert read_run("rspec", "3 examples, 0 failures\n") == (NONE, "with these options no test runs")
    assert read_run("vendor/bin/phpunit", "OK (1 test, 1 assertion)\n")[0] == RAN


def test_a_file_that_ruby_does_not_find_is_a_package_only_outside_of_the_project(tmp_path):
    text = "x_test.rb:1:in `require': cannot load such file -- calc/adder (LoadError)\n"
    assert _said("ruby test/x_test.rb", {"exit": 1, "output": text}, project=tmp_path) == (NONE, "calc/adder is not installed")
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "calc.rb").write_text("")
    assert _said("ruby test/x_test.rb", {"exit": 1, "output": text}, project=tmp_path)[0] == STOPPED
    assert own_run.failed("minitest", text, tmp_path, tmp_path, ())


_FILES = ("lib/calc.rb", "test/calc_test.rb", "test/load_test.rb", "spec/calc_spec.rb", "spec/load_spec.rb", "src/Calc.php", "tests/CalcTest.php")


@pytest.mark.parametrize("name", [name for name, run in RUNS.items() if run["state"] in (STOPPED, NONE) and run["exit"]])
def test_only_code_of_the_project_that_does_not_load_is_a_failure(tmp_path, name):
    for file in _FILES:
        (tmp_path / file).parent.mkdir(exist_ok=True)
        (tmp_path / file).write_text("")
    text = re.sub(r"/work/(?!gems)[\w.]+(?=/)", tmp_path.as_posix(), RUNS[name]["output"])
    broken = re.search(r"broken_(?:source|test)|error_(?:at_file_level|in_before_all)|missing_file", name) is not None
    assert own_run.failed(program_of(RUNS[name]["argv"]), text, tmp_path, tmp_path, ()) == (broken and "rails" not in name)


def _typed(monkeypatch, tmp_path, name):
    run = RUNS[name]
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(ok=not run["exit"], returncode=run["exit"], stdout=run["output"], stderr=""))
    command = shlex.join(run["argv"])
    done = shell.tool_run_shell(tmp_path, command)
    return done, read_test_run("run_shell", command, done, tmp_path)


@pytest.mark.parametrize("name, state, shown", [
    ("phpunit10_all", {"state": "passed", "detail": ""}, "PHPUnit"),
    ("minitest5_fail", {"state": "failed", "detail": "exit 1"}, "Run options"),
    ("minitest5_broken_source", {"state": "failed", "detail": "an error stopped it before a test ran"}, "An error stopped it before a test ran."),
    ("bundle_setup_lacking_onefile", None, "No test ran: no_such_gem_here is not installed."),
    ("rspec_dry_run", None, "No test ran: with these options no test runs."),
])
def test_what_a_typed_command_leads_to(monkeypatch, tmp_path, name, state, shown):
    done, read = _typed(monkeypatch, tmp_path, name)
    assert read == state
    assert done.shown.startswith(shown)


@pytest.mark.parametrize("name, started", [("bundle_setup_lacking_rspec", False), ("minitest5_missing_library", False), ("minitest5_fail", True)])
def test_the_check_of_the_project_did_not_run_without_its_packages(monkeypatch, tmp_path, name, started):
    run = RUNS[name]
    monkeypatch.setattr(verify, "run_subprocess", lambda *a, **k: SubprocessResult(ok=not run["exit"], returncode=run["exit"], stdout=run["output"], stderr=""))
    monkeypatch.setattr(verify, "_missing_program", lambda *a: None)
    assert verify.run_verify(run["argv"], tmp_path).launch_failed == (not started)


@pytest.mark.parametrize("tool, first, second", [
    ("composer test", "OK (3 tests, 3 assertions)\n", "FAILURES!\nTests: 2, Assertions: 2, Failures: 1.\n"),
    ("composer test", "  Tests:    3 passed (3 assertions)\n", "  Tests:    1 failed, 2 passed (3 assertions)\n"),
    ("rake test", "3 runs, 3 assertions, 0 failures, 0 errors, 0 skips\n", "2 runs, 2 assertions, 1 failures, 0 errors, 0 skips\n"),
    ("rake spec", "3 examples, 0 failures\n", "2 examples, 1 failure\n"),
])
def test_each_of_several_totals_counts(tool, first, second):
    for text in (first + second, second + first):
        assert read_run(tool, text)[0] == FAILED
    nothing = re.sub(r"[1-9]\d*", "0", first)
    assert [read_run(tool, text)[0] for text in (first + nothing, nothing + first)] == [RAN, RAN]


@pytest.mark.parametrize("command, output, state", [
    ("composer test:types", " [OK] No errors\n", UNSURE), ("composer test", "all good\n", UNSURE),
    ("composer test:lint", "\n  PASS   ............ 12 files\n", UNSURE),
    ("composer test", "No tests executed!\n", NONE), ("composer test", "No tests executed!\n12 passed in 0.10s\n", RAN),
    ("composer test", "No tests executed!\n3 scenarios (3 passed)\n", RAN),
    ("vendor/bin/pest", "  Tests:  2 passed\n  Time:   0.14s\n", RAN), ("vendor/bin/pest", "  Tests:  2 skipped\n  Time:   0.14s\n", NONE),
    ("rake spec", "2 examples, 0 failures, 1 error occurred outside of examples\n", FAILED),
])
def test_a_green_exit_code_alone_says_little(command, output, state):
    assert read_run(command, output)[0] == state


@pytest.mark.parametrize("command, output, state", [
    ("phpunit", "/bin/sh: 1: phpunit: not found\n", (NONE, "phpunit was not found")),
    ("rspec", "bash: rspec: command not found\n", (NONE, "rspec was not found")),
    ("vendor/bin/phpunit", "'vendor' is not recognized as an internal or external command,\r\noperable program or batch file.\r\n", (NONE, "vendor was not found")),
    ("bundle exec rspec", "bundler: command not found: rspec\nInstall missing gem executables with `bundle install`\n", (NONE, "rspec was not found")),
    ("php artisan test", "\n   FAIL  Tests\\Unit\\ATest\n  \u2a2f basic\n\n  \u2022 Tests\\Unit\\ATest > basic\n  wrong\n\n  Tests:  1 failed, 1 passed\n  Time:   0.14s\n", ("", "")),
    ("vendor/bin/phpunit", "PHPUnit 11.5\n\n..PHP Fatal error:  Allowed memory size of 9 bytes exhausted in a.php on line 3\n", ("", "")),
    ("vendor/bin/phpunit --testdox", "Calc\n \u2714 Adds\nPHP Fatal error:  Allowed memory size of 9 bytes exhausted in a.php on line 3\n", ("", "")),
    ("php artisan test", "  \u2713 adds    0.01s\nPHP Fatal error:  Allowed memory size of 9 bytes exhausted in a.php on line 3\n", ("", "")),
    ("rspec", "..*F\nx.rb:1:in 'x': failed to allocate memory (NoMemoryError)\n", ("", "")),
    ("vendor/bin/pest", "bash: vendor/bin/pest: No such file or directory\n", (NONE, "vendor/bin/pest was not found")),
    ("vendor/bin/pest", "/usr/bin/env: 'php': No such file or directory\n", (NONE, "php was not found")),
    ("composer test", "> phpunit\nsh: 1: phpunit: not found\nScript phpunit handling the test event returned with error code 127\n", (NONE, "phpunit was not found")),
    ("vendor/bin/phpunit", "PHPUnit 11.5\n\nsh: 1: convert: not found\n", ("", "")),
    ("composer test", "> codecept run\nsh: 1: codecept: not found\nScript codecept run handling the test event returned with error code 127\n", (NONE, "codecept was not found")),
    ("bundle exec rspec", "sh: 1: npm: not found\n/a/lib/x.rb:3:in `build': npm failed (RuntimeError)\n", (STOPPED, "an error stopped it before a test ran")),
    ("vendor/bin/phpunit", "sh: 1: php: not found\n", ("", "")),
    ("rspec --format failures", "./spec/a_spec.rb:3:expected 4\n", ("", "")),
    ("php a.php; phpunit", "PHP Fatal error:  Uncaught Error in a.php:3\n", ("", "")),
    ("phpunit src/Calc.php", "PHPUnit 11.5\n\nClass Calc cannot be found in /work/src/Calc.php\n", (NONE, "phpunit found no test class Calc")),
    ("phpunit src/Calc.php", "PHPUnit 9.6\n\nClass 'Calc' could not be found in '/work/src/Calc.php'.\n", (NONE, "phpunit found no test class Calc")),
    ("phpunit", "PHP Fatal error:  Uncaught Error in a.php:3\n", (STOPPED, "an error stopped it before a test ran")),
])
def test_what_a_red_exit_code_means(command, output, state):
    assert read_failed(command, output) == state


def test_the_older_form_of_pest_names_its_failing_tests():
    text = "\n   FAIL  Tests\\Unit\\ATest\n\n  \u2022 Tests\\Unit\\ATest > basic\n  Failed asserting that false is true.\n\n  Tests:  1 failed, 1 passed\n  Time:   0.14s\n"
    assert failing_ids(text) == {"Tests\\Unit\\ATest > basic"}
    assert "Failed asserting" in failure_report(text)


def test_the_first_class_of_pest_counts_without_the_blanks_before_it():
    text = "PASS  Tests\\ATest\n  \u2713 it adds\n\n   PASS  Tests\\BTest\n  \u2713 it works\n\n  Tests:    2 passed (2 assertions)\n"
    assert set(shown_tests(text).passed) == {"Tests\\ATest > it adds", "Tests\\BTest > it works"}


def _recorded(tmp_path, *runs) -> SessionTests:
    (tmp_path / "a.php").write_text("1")
    tests = SessionTests(tmp_path)
    tests.begin()
    (tmp_path / "a.php").write_text("22")
    tests.look()
    for command, output in runs:
        tests.record("run_shell", {"command": command}, {"state": "failed" if " failed" in output or "Failures" in output else "passed", "detail": ""}, output)
    return tests


@pytest.mark.parametrize("red, green", [
    ("composer test", "composer test:lint"), ("bin/rails test", "bin/rails test:models"), ("rake test", "rake spec"), ("php artisan test", "composer test:unit"),
])
def test_another_task_takes_no_failure_back(tmp_path, red, green):
    tests = _recorded(tmp_path, (red, "Tests: 2, Assertions: 2, Failures: 1.\n"), (green, _UNIT))
    assert [run.runner for run in tests.open_reds()] == [red.removeprefix("php ").removeprefix("bin/")] and not tests.passes()
    assert not _recorded(tmp_path, (red, "Tests: 2, Assertions: 2, Failures: 1.\n"), (red, _UNIT)).open_reds()


@pytest.mark.parametrize("command, part", [
    ("vendor/bin/pest", False), ("php vendor/bin/pest", False), ("php artisan test", False), ("php vendor/bin/phpunit", False), ("composer test", False),
    ("bundle exec rake test", False), ("bin/rails test", False), ("vendor/bin/pest --group math", True), ("vendor/bin/pest --testsuite Unit", True),
    ("composer -d api test", True), ("composer -dapi test", True), ("php -dmemory_limit=1G vendor/bin/phpunit", False), ("composer --working-dir=api test", True), ("php -d memory_limit=1G vendor/bin/phpunit", False),
    ("bin/rails test:all", False), ("php artisan test --parallel --processes=4", False), ("vendor/bin/pest --dirty", True), ("php artisan test --filter a", True), ("composer test:unit", True), ("bin/rails test:models", True),
])
def test_what_a_run_is_a_part_of(tmp_path, command, part):
    tests = _recorded(tmp_path, (command, _UNIT))
    assert [run.part for run in tests.runs.values()] == [part]


@pytest.mark.parametrize("output, state", [("  Tests: 0 passed, 0 failed\n", "unread"), ("Tests:       2 passed, 2 total\nTime:        1 s\n", RAN)])
def test_a_line_of_another_tool_is_not_taken_for_the_total_of_pest(output, state):
    assert read_run("npm test", output)[0] == state


def test_a_folder_called_spec_stays_a_folder_for_other_tools():
    assert run_words("npm --prefix spec test") == (["--prefix", "spec"], ["--prefix"])
    assert run_words("bundle exec rake spec") == ([], [])
