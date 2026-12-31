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
from localm.plugins.coder.shown_tests import shown_tests
from localm.plugins.coder.testcalls import runner_call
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
    ("ruby x/bundled.rb rspec-core rspec --color", "rspec"), ("bundle exec rspec", "rspec"), ("bundle install", None), ("bin/rspec spec", "rspec"),
])
def test_which_program_a_command_runs_the_tests_of(command, program):
    assert program_of(command) == program_of(shlex.split(command, posix="\\" not in command)) == program
    assert (runner_call(command) is not None) == (program is not None)


@pytest.mark.parametrize("file, text, command", [
    (".rspec", "--color\n--dry-run\n", "rspec"), (".rspec-local", "--dry-run", "bundle exec rspec"),
    ("composer.json", '{"scripts": {"test": "phpunit --list-tests"}}', "composer test"),
    ("Rakefile", 'RSpec::Core::RakeTask.new { |t| t.rspec_opts = "--dry-run" }\n', "rake spec"),
])
def test_a_run_that_only_lists_the_tests_is_no_pass(tmp_path, monkeypatch, file, text, command):
    green = "3 examples, 0 failures\n" if "composer" not in command else "OK (3 tests, 3 assertions)\n"
    assert read_run(command, green, tmp_path)[0] == RAN
    (tmp_path / file).write_text(text, encoding="utf-8")
    assert read_run(command, green, tmp_path)[0] == NONE
    (tmp_path / file).write_text(f"# {text}" if file != "composer.json" else "{}", encoding="utf-8")
    assert read_run(command, green, tmp_path)[0] == (RAN if "\n" not in text[:-1] else NONE)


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
