# SPDX-License-Identifier: AGPL-3.0-or-later
"""PHP and Ruby projects: how they are known, how their tests are started, and what a run leaves behind."""

from __future__ import annotations

import json
import os

import pytest

from localm.plugins.coder import doctor, langdetect, languages, own_run, php_ruby, project_checks, testrunners, verify
from localm.plugins.coder.indexer import _find_files
from localm.plugins.coder.session_tests import SessionTests, _test_files, covering_tests, files_state, run_session_tests, runners_of
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult

_START = php_ruby._START
_SPEC = 'RSpec.describe Calc do\n  it("adds") { expect(1).to eq(1) }\nend\n'
_MINI = "class CalcTest < Minitest::Test\n  def test_adds\n    assert true\n  end\nend\n"
_RAKE = 'require "rake/testtask"\nRake::TestTask.new do |t|\n  t.pattern = "test/**/*_test.rb"\nend\n'
_UNIT = {"composer.json": '{"require": {"php": "^8.1"}, "require-dev": {"phpunit/phpunit": "^11"}}', "phpunit.xml": "", "src/Calc.php": "<?php\n",
         "tests/CalcTest.php": "<?php\nclass CalcTest extends TestCase {}\n", "vendor/bin/phpunit": "", "vendor/autoload.php": "<?php\n"}
_PEST = {**_UNIT, "composer.json": '{"require-dev": {"pestphp/pest": "^3", "phpunit/phpunit": "^11"}}', "vendor/bin/pest": ""}
_GEM = {"Gemfile": 'source "https://rubygems.org"\nruby "~> 3.2"\ngem "rspec"\n', "lib/calc.rb": "class Calc\nend\n", "spec/calc_spec.rb": _SPEC}
_PLAIN = {"lib/calc.rb": "class Calc\nend\n", "test/calc_test.rb": _MINI}
_RAILS = {"Gemfile": "", "bin/rails": "#!/usr/bin/env ruby\n", "app/models/calc.rb": "class Calc\nend\n", "test/models/calc_test.rb": _MINI}
_BOTH = {**_GEM, "test/calc_test.rb": _MINI}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Puts files into a project in which every program is installed, and keeps what is started there."""
    monkeypatch.setattr(php_ruby, "_which", lambda name, cwd: f"/bin/{name}")
    langdetect._parts_cache.clear()

    class Project:
        root, started, env, output, code, during = tmp_path / "work", [], [], "", 0, staticmethod(lambda root: None)

        def put(self, files):
            for name, text in files.items():
                (self.root / name).parent.mkdir(parents=True, exist_ok=True)
                (self.root / name).write_text(text, encoding="utf-8", newline="\n")
            return self.root

        def run(self, argv, cwd, env=None, **limits):
            self.started.append([str(word) for word in argv] if isinstance(argv, list) else argv)
            self.env.append((env or {}, limits))
            self.during(self.root)
            return SubprocessResult(ok=not self.code, returncode=self.code, stdout=self.output, stderr="")

    made = Project()
    made.root.mkdir()
    monkeypatch.setattr(shell, "run_subprocess", made.run)
    monkeypatch.setattr(verify, "run_subprocess", made.run)
    return made




# --- the project ------------------------------------------------------------

@pytest.mark.parametrize("files, label", [
    (_UNIT, "PHP 8.1 or newer"), ({"composer.json": '{"config": {"platform": {"php": "8.2.5"}}, "require": {"php": ">=7"}}'}, "PHP 8.2"),
    ({"composer.json": "{}", ".php-version": "8.3\n"}, "PHP 8.3"), ({"composer.json": "{"}, "PHP"), ({"composer.json": "[]"}, "PHP"),
    (_GEM, "Ruby 3.2 or newer"), ({**_GEM, ".ruby-version": "ruby-3.3.1\n"}, "Ruby 3.3"), ({**_GEM, ".tool-versions": "nodejs 20.1\nruby 3.4.0\n"}, "Ruby 3.4"),
    ({"a.gemspec": "Gem::Specification.new do |s|\n  s.required_ruby_version = '>= 3.0'\nend\n"}, "Ruby 3.0 or newer"),
    ({"Rakefile": _RAKE}, "Ruby"), ({"a.php": "<?php\n"}, "PHP"), ({"a.rb": ""}, "Ruby")])
def test_a_project_and_its_version(project, files, label):
    assert [lang.label() for lang in langdetect.detect_languages(project.put(files))] == [label]


@pytest.mark.parametrize("spec, found", [
    ("^7.4 || ^8.0", ("7.4", True, "9")), ("~8.2.0", ("8.2", False, "")), ("~8.1", ("8.1", True, "9")), (">=8.1 <8.4", ("8.1", True, "8.4")),
    ("~> 3.2", ("3.2", True, "4")), ("~> 3.2.0", ("3.2", True, "3.3")), ("3.3.0", ("3.3", False, "")), ("*", ("", False, ""))])
def test_the_bounds_of_a_requirement(spec, found):
    assert langdetect._bounds(spec) == found


def test_a_gemfile_for_a_tool_makes_no_project_of_ruby(project):
    root = project.put({"package.json": '{"scripts": {"test": "jest"}}', "a.test.js": "", "Gemfile": 'gem "cocoapods"\n', "docs/Gemfile": "", "ios/Gemfile": "",
                        "packages/x/composer.json": "{}", "api/composer.json": "{}", "api/vendor/autoload.php": "", "gem/Gemfile": "", "gem/spec/a_spec.rb": _SPEC})
    assert [lang.name for lang in langdetect.detect_languages(root)] == ["javascript"]
    assert langdetect.find_subprojects(root) == ["api", "gem"]
    assert langdetect.manifest_root(root / "packages/x", root) == root and langdetect.manifest_root(root / "gem/spec", root) == root / "gem"


def test_installed_packages_are_no_files_of_the_project(project):
    root = project.put({**_PEST, "vendor/a/b/tests/XTest.php": "<?php\n", "vendor/bundle/x/a_spec.rb": "", "go/vendor/y/y.go": ""})
    assert _test_files(root) == ["tests/CalcTest.php"]
    assert not [file for file in files_state(root) if file.startswith("vendor/")] and "go/vendor/y/y.go" in files_state(root)
    assert not [file for file in _find_files(root, 1000, None).files if file.startswith("vendor/")]
    assert languages.holds_packages(root / "vendor/bundle") and not languages.holds_packages(root / "go/vendor")


def test_an_error_in_an_installed_package_is_no_broken_code_of_the_project(project):
    root = project.put(_UNIT)
    line = "PHP Fatal error:  Uncaught Error in {} on line 3\n"
    assert own_run.places(line.format("src/Calc.php"), root, root, []) == {"src/Calc.php"}
    assert own_run.places(line.format("vendor/autoload.php"), root, root, []) == set()


# --- starting ---------------------------------------------------------------

_FILES = php_ruby._FILES
_STARTS = {
    "phpunit": (_UNIT, {}, ["/bin/php", "vendor/bin/phpunit"]),
    "phpunit without settings": ({k: v for k, v in _UNIT.items() if k != "phpunit.xml"}, {}, ["/bin/php", "vendor/bin/phpunit", "tests"]),
    "phpunit file": (_UNIT, {"path": "tests/CalcTest.php"}, ["/bin/php", "vendor/bin/phpunit", "tests/CalcTest.php"]),
    "phpunit elsewhere": ({**{k: v for k, v in _UNIT.items() if "vendor" not in k}, "tools/phpunit": "",
                           "composer.json": '{"config": {"bin-dir": "tools"}, "require-dev": {"phpunit/phpunit": "^11"}}'}, {}, ["/bin/php", "tools/phpunit"]),
    "pest": (_PEST, {}, ["/bin/php", "vendor/bin/pest"]),
    "pest option": (_PEST, {"extra_args": "--group slow"}, ["/bin/php", "vendor/bin/pest", "--group", "slow"]),
    "composer": ({"composer.json": '{"scripts": {"test": "codecept run"}}'}, {}, ["/bin/composer", "test"]),
    "composer option": ({"composer.json": '{"scripts": {"test": "codecept run"}}'}, {"extra_args": "-v"}, ["/bin/composer", "test", "--", "-v"]),
    "composer.phar": ({"composer.json": '{"scripts": {"test": "codecept run"}}', "composer.phar": ""}, {}, ["/bin/php", "composer.phar", "test"]),
    "rspec": (_GEM, {}, ["/bin/ruby", _START, "rspec-core", "rspec"]),
    "rspec without a Gemfile": ({k: v for k, v in _GEM.items() if k != "Gemfile"}, {}, ["/bin/ruby", "-S", "rspec"]),
    "rspec file": (_GEM, {"path": "spec/calc_spec.rb"}, ["/bin/ruby", _START, "rspec-core", "rspec", "spec/calc_spec.rb"]),
    "minitest": (_PLAIN, {}, ["/bin/ruby", _FILES, "test"]),
    "minitest file": ({**_PLAIN, "Gemfile": ""}, {"path": "test/calc_test.rb"}, ["/bin/ruby", "-rbundler/setup", _FILES, "test/calc_test.rb"]),
    "minitest folder": (_PLAIN, {"path": "test"}, ["/bin/ruby", _FILES, "test"]),
    "rake": ({**_PLAIN, "Rakefile": _RAKE}, {}, ["/bin/ruby", "-S", "rake", "test"]),
    "rake with a Gemfile": ({**_PLAIN, "Rakefile": _RAKE, "Gemfile": ""}, {}, ["/bin/ruby", _START, "rake", "rake", "test"]),
    "rake word": ({**_PLAIN, "Rakefile": _RAKE}, {"extra_args": "TEST=test/calc_test.rb"}, ["/bin/ruby", "-S", "rake", "test", "TEST=test/calc_test.rb"]),
    "no option for rake": ({**_PLAIN, "Rakefile": _RAKE}, {"extra_args": "-n test_adds"}, ["/bin/ruby", _FILES, "test", "-n", "test_adds"]),
    "rakefile without tests": ({**_PLAIN, "Rakefile": "task :build do\nend\n"}, {}, ["/bin/ruby", _FILES, "test"]),
    "rails": (_RAILS, {}, ["/bin/ruby", "bin/rails", "test"]),
    "rails folder": (_RAILS, {"path": "test/models"}, ["/bin/ruby", "bin/rails", "test", "test/models"]),
    "both, the folder decides": (_BOTH, {"path": "test"}, ["/bin/ruby", "-rbundler/setup", _FILES, "test"]),
    "both, the file decides": (_BOTH, {"path": "test/calc_test.rb"}, ["/bin/ruby", "-rbundler/setup", _FILES, "test/calc_test.rb"]),
    "both by name": (_BOTH, {"runner": "minitest"}, ["/bin/ruby", "-rbundler/setup", _FILES, "test"]),
}


@pytest.mark.parametrize("files, asked, argv", _STARTS.values(), ids=_STARTS)
def test_how_the_tests_are_started(project, files, asked, argv):
    shell.tool_run_tests(project.put(files), **asked)
    assert project.started == [argv] and project.env[0][1]["timeout"] is None and project.env[0][1]["idle_timeout"]


@pytest.mark.parametrize("text, found", [
    (_RAKE, True), ("Rake::TestTask.new(:test) do |t|\nend\n", True), ("Rake::TestTask.new(:unit) do |t|\nend\n", False), ("Rake::TestTask.new { |t| t.libs }\n", True),
    ("Minitest::TestTask.create\n", True), ("task test: :spec\n", True), ("task :test => :spec\n", True), ("  task 'test' do\n", True),
    ("task :latest\ntask default: :test\n", False), ("RSpec::Core::RakeTask.new(:spec)\n", False)])
def test_a_rakefile_with_a_test_task(text, found):
    assert bool(php_ruby._RAKE_TEST.search(text)) is found


_NAMED = {
    "phpunit": (_UNIT, 'Tests\\CalcTest::testRow with data set "a [b] (c)" (2)\nTests\\CalcTest::testAdds', ["--filter", '/^(?:Tests\\\\CalcTest::testRow with data set "a \\[b\\] \\(c\\)"|Tests\\\\CalcTest::testAdds)(?: with data set .*)?$/']),
    "phpunit quotes": (_UNIT, """ATest::testX with data set "a" ('x"y', 1)""", ["--filter", '/^(?:ATest::testX with data set "a")(?: with data set .*)?$/']),
    "test-unit sentence": (_PLAIN, "test: does a thing(OldTest)", ["test", "--verbose", "-n", "/^(?:test: does a thing)$/"]),
    "phpunit class": (_UNIT, "CalcTest", ["--filter", "/^(?:CalcTest::.*)(?: with data set .*)?$/"]),
    "pest": (_PEST, "Tests\\CalcTest > `group` \u2192 it adds (two)\nTests\\Unit\\ExampleTest > that true is true",
             ["--filter", "(?:it[ _]?adds[ _]?\\(two\\)|that[ _]?true[ _]?is[ _]?true)(?: with (?:dataset|data set) .*)?$"]),
    "rspec": (_GEM, "Calc adds\nCalc adds zero", ["-e", "Calc adds", "-e", "Calc adds zero"]),
    "minitest": (_PLAIN, "CalcTest#test_adds\ntest_wrong(OldTest)", ["test", "--verbose", "-n", "/^(?:CalcTest#test_adds|test_wrong)$/"]),
    "rails": (_RAILS, "CalcTest#test_adds", ["test", "--verbose", "-n", "/^(?:CalcTest#test_adds)$/"]),
}


@pytest.mark.parametrize("files, tests, words", _NAMED.values(), ids=_NAMED)
def test_single_tests_are_picked_by_their_names(project, files, tests, words):
    project.output, project.code = "nothing", 1
    shell.tool_run_tests(project.put(files), tests=tests)
    assert project.started[0][-len(words):] == words


def test_a_file_that_failed_as_a_whole_cannot_be_picked_by_name(project):
    done = shell.tool_run_tests(project.put(_PEST), tests="Tests\\CalcTest >")
    assert not done.ok and "cannot be told to run" in done.output and not project.started


@pytest.mark.parametrize("files, why", [
    ({k: v for k, v in _UNIT.items() if "vendor" not in k}, "PHPUnit is not installed in this project (composer install does it)."),
    ({k: v for k, v in _PEST.items() if k != "phpunit.xml"}, "Pest needs a phpunit.xml, and the project has none."),
    ({**_UNIT, "composer.json": "{"}, "composer.json cannot be read (")])
def test_why_the_tests_cannot_run(project, files, why):
    root = project.put(files)
    done = shell.tool_run_tests(root)
    assert not done.ok and done.output.startswith(why) and not done.tests_ran and not project.started
    assert verify.detect_verify_command(root) is None and verify.no_check_reason(root).startswith(why)
    assert run_session_tests(root, ["tests/CalcTest.php"]).why["tests/CalcTest.php"].startswith(why)


@pytest.mark.parametrize("files, program", [(_UNIT, "php"), (_GEM, "ruby"), ({"composer.json": '{"scripts": {"test": "x"}}'}, "composer")])
def test_a_program_that_is_not_installed_is_named_with_its_site(project, monkeypatch, files, program):
    monkeypatch.setattr(php_ruby, "_which", lambda name, cwd: None)
    done = shell.tool_run_tests(project.put(files))
    assert f"({program} is not on PATH). It comes from " in done.output and not project.started


@pytest.mark.parametrize("path", ["lib/calc.rb", "test/gone_test.rb"])
def test_code_is_not_run_as_a_test_of_minitest(project, path):
    done = shell.tool_run_tests(project.put(_PLAIN), path=path, runner="minitest")
    assert not done.ok and "is no test file" in done.output and not project.started


def test_a_run_of_one_of_two_tools_says_so(project):
    project.output = "2 examples, 0 failures\n"
    done = shell.tool_run_tests(project.put(_BOTH))
    assert done.tests_ran and "The project has tests of minitest too. They did not run (runner=minitest runs them)." in done.output
    assert "minitest" not in shell.tool_run_tests(project.root, path="spec").output


def test_the_changed_file_decides_in_a_mixed_project(project):
    root = project.put({**_UNIT, "package.json": '{"scripts": {"test": "jest"}}', "a.js": ""})
    assert shell._detect_test(root)[0] in ("js", "blocked")
    shell.tool_run_tests(root, _changed=["src/Calc.php"])
    assert project.started == [["/bin/php", "vendor/bin/phpunit"]]


_PY = {"pyproject.toml": "[tool.pytest.ini_options]\n", "a.py": "", "tests/test_a.py": ""}
_CC = {"CMakeLists.txt": "", "build/CMakeCache.txt": "CMAKE_HOME_DIRECTORY:INTERNAL=ROOT\n", "a.c": "", "b.c": ""}


_DJANGO = {"manage.py": "", "requirements.txt": "", "app/tests.py": "", "spec/x_spec.rb": _SPEC}


@pytest.mark.parametrize("files, kind", [
    ({**_PEST, "package.json": "{}", **dict.fromkeys(("a.jsx", "b.jsx", "c.jsx", "d.jsx", "scripts/gen.py", "requirements.txt"), "")}, "pest"),
    ({**_RAILS, "app/a.rb": "", "package.json": "{}", **dict.fromkeys(("a.js", "b.js", "c.js", "d.js", "scripts/gen.py"), "")}, "minitest"),
    ({"gems.rb": "", "lib/a.rb": "", "a.js": "", "b.js": "", "c.js": "", "package.json": "{}", "spec/a_spec.rb": _SPEC}, "rspec"),
    (_DJANGO, "python"), ({**_DJANGO, "Gemfile": ""}, "python"), ({"Makefile": "all:\n", "a.c": "", "b.c": "", "test/test_x.rb": _MINI}, "none"),
    ({"Makefile": "all:\n", "lib/a.rb": "", "test/test_x.rb": _MINI}, "minitest"), ({"a.go": "", "b.go": "", "Gemfile": "", "spec/x_spec.rb": _SPEC}, "rspec"),
    ({**_PY, "spec/x_spec.rb": _SPEC}, "python"), ({**_PY, "composer.json": '{"scripts": {"test": "x"}}'}, "python"), ({**_PY, **_UNIT}, "phpunit"),
    ({**_CC, "test/test_gen.rb": _MINI}, "ctest"), ({"Makefile": "test:\n", "a.c": "", "spec/a_spec.rb": _SPEC}, "make"),
    ({**_GEM, "Makefile": "test:\n"}, "rspec"), ({**_PEST, "package.json": "{}", "a.tsx": "", "b.tsx": "", "c.tsx": "", "d.ts": "", "e.ts": "", "f.ts": "", "g.ts": ""}, "pest")])
def test_a_stray_folder_of_ruby_takes_no_tests_away(project, monkeypatch, files, kind):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    root = project.put({name: text.replace("ROOT", project.root.as_posix()) for name, text in files.items()})
    found, value = shell._detect_test(root)
    assert (value.runner if found == "plan" else found) == kind


def test_pest_that_is_missing_beside_much_javascript_is_told(project):
    root = project.put({**{k: v for k, v in _PEST.items() if "vendor" not in k}, "package.json": "{}", **{f"{name}.tsx": "" for name in "abcdefg"}})
    assert shell._detect_test(root) == ("blocked", "Pest is not installed in this project (composer install does it).")


def test_the_reason_of_the_projects_own_tool_is_told(project, monkeypatch):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: None)
    root = project.put({"CMakeLists.txt": "", "a.c": "", "b.c": "", "test/test_x.rb": _MINI, "Gemfile": ""})
    assert shell._detect_test(root)[0] == "blocked" and "CMake is not installed" in shell._detect_test(root)[1]


# --- what a run leaves behind -----------------------------------------------

@pytest.mark.parametrize("held", [b"GEM\r\n  old\n", None])
@pytest.mark.parametrize("way", ["run_tests", "check"])
def test_the_lock_file_is_put_back(project, held, way):
    root = project.put(_GEM)
    lock = root / "Gemfile.lock"
    if held is not None:
        lock.write_bytes(held)
        os.utime(lock, ns=(1_700_000_000_000_000_000,) * 2)
    seen = []
    project.during = lambda root: (lock.write_bytes(b"new"), seen.append(lock.read_bytes()))
    before = files_state(root)
    if way == "check":
        verify.run_verify(verify.detect_verify_command(root), root)
    else:
        shell.tool_run_tests(root)
    assert seen == [b"new"] and (lock.read_bytes() if lock.is_file() else None) == held and files_state(root) == before


def test_the_lock_file_is_put_back_after_a_run_that_breaks_off(project):
    root = project.put({**_GEM, "Gemfile.lock": "old"})
    with pytest.raises(KeyboardInterrupt), own_run.put_back("rspec", root):
        (root / "Gemfile.lock").write_text("new")
        raise KeyboardInterrupt
    assert (root / "Gemfile.lock").read_text() == "old"


@pytest.mark.skipif(os.name == "nt", reason="a link needs a right on Windows")
def test_a_lock_file_that_is_a_link_to_nothing_stays(project):
    root = project.put(_GEM)
    (root / "Gemfile.lock").symlink_to(root / "gone")
    with own_run.put_back("rspec", root):
        pass
    assert (root / "Gemfile.lock").is_symlink()


def test_a_lock_file_that_cannot_be_put_back_is_named(project, monkeypatch):
    root = project.put({**_GEM, "Gemfile.lock": "old"})
    project.output = "1 example, 0 failures\n"

    def during(root):
        (root / "Gemfile.lock").unlink()
        (root / "Gemfile.lock").mkdir()
    project.during = during
    assert "Gemfile.lock could not be put back as it was." in shell.tool_run_tests(root).output


@pytest.mark.parametrize("cached", [True, False])
def test_cached_settings_of_laravel_are_not_used(project, cached):
    root = project.put({**_PEST, "artisan": "", **({"bootstrap/cache/config.php": "<?php\n"} if cached else {})})
    shell.tool_run_tests(root)
    verify.run_verify(verify.detect_verify_command(root), root)
    assert project.env[0][0].get("APP_CONFIG_CACHE") == ("bootstrap/cache/localm-no-config.php" if cached else None)
    assert ("APP_CONFIG_CACHE=" in str(project.started[1])) is cached


@pytest.mark.parametrize("files, test, name, value", [(_GEM, "spec/calc_spec.rb", "BUNDLE_AUTO_INSTALL", "false"), (_UNIT, "tests/CalcTest.php", "COMPOSER_DISABLE_NETWORK", "1")])
def test_a_run_of_localm_downloads_nothing(project, files, test, name, value):
    root = project.put(files)
    run_session_tests(root, [test])
    verify.run_verify(verify.detect_verify_command(root), root)
    assert [env[name] for env, _ in project.env] == [value, value]


def test_nothing_starts_once_running_is_switched_off(project):
    outcome = run_session_tests(project.put(_BOTH), ["spec/calc_spec.rb", "test/calc_test.rb"], may_start=lambda: False)
    assert not project.started and outcome.state == "inconclusive"


# --- the tests of a change --------------------------------------------------

@pytest.mark.parametrize("files, changed, tests", [
    (_UNIT, "src/Calc.php", ["tests/CalcTest.php"]), (_GEM, "lib/calc.rb", ["spec/calc_spec.rb"]), (_PLAIN, "lib/calc.rb", ["test/calc_test.rb"]),
    ({"lib/user_name.rb": "", "test/other_test.rb": "UserName.new\n", "test/more_test.rb": "user_name = 1\n", "test/third_test.rb": 'require_relative "../lib/user_name"\n'},
     "lib/user_name.rb", ["test/other_test.rb", "test/third_test.rb"])])
def test_the_tests_that_cover_a_changed_file(project, files, changed, tests):
    assert covering_tests(project.put(files), [changed]) == (tests, [])


def test_each_file_runs_with_its_own_tool(project):
    root = project.put(_BOTH)
    project.output = "1 example, 0 failures\n"
    run_session_tests(root, ["spec/calc_spec.rb", "test/calc_test.rb"])
    assert [argv[1:3] for argv in project.started] == [[_START, "rspec-core"], ["-rbundler/setup", _FILES]] and project.started[1][-1] == "--verbose"
    assert [(project_checks.check_name(command), own) for command, own in runners_of(root)] == [("rspec", ""), ("minitest", "")]


@pytest.mark.parametrize("files, test, output, code, state", [
    (_GEM, "spec/calc_spec.rb", "1 example, 0 failures\n", 0, "passed"), (_GEM, "spec/calc_spec.rb", "0 examples, 0 failures\n", 0, "inconclusive"),
    (_UNIT, "tests/CalcTest.php", "OK (3 tests, 3 assertions)\n", 0, "passed"), (_UNIT, "tests/CalcTest.php", "No tests executed!\n", 0, "inconclusive"),
    (_PLAIN, "test/calc_test.rb", "Group#test_0001_x = 0.00 s = .\n\n1 runs, 1 assertions, 0 failures, 0 errors, 0 skips\n", 0, "passed"),
    ({"composer.json": '{"scripts": {"test": "phpunit --testsuite Unit"}}', "tests/ATest.php": ""}, "tests/ATest.php", "OK (2 tests, 2 assertions)\n", 0, "inconclusive"),
    (_GEM, "spec/calc_spec.rb", "Could not find gem 'x' in locally installed gems. (Bundler::GemNotFound)\n", 1, "inconclusive"),
    (_GEM, "spec/calc_spec.rb", "Failures:\n\n  1) Calc adds\n     Failure/Error: x\n\n1 example, 1 failure\n\nrspec ./spec/calc_spec.rb:2 # Calc adds\n", 1, "failed")])
def test_what_the_run_of_one_file_shows(project, files, test, output, code, state):
    project.output, project.code = output, code
    assert run_session_tests(project.put(files), [test]).state == state


@pytest.mark.parametrize("name", ["Gemfile.lock", "gems.locked", "composer.lock", "composer.json", ".rspec", "phpunit.xml", "phpunit.xml.dist", "phpunit.dist.xml", ".env.testing", "Gemfile", "Rakefile"])
def test_a_change_of_these_files_outdates_a_run(project, name):
    root = project.put(_GEM)
    before = files_state(root)
    project.put({name: "changed"})
    assert files_state(root) != before


def test_a_project_inside_a_vendor_folder_keeps_its_files(tmp_path):
    root = tmp_path / "vendor"
    (root / "src").mkdir(parents=True)
    for name in ("autoload.php", "src/A.php"):
        (root / name).write_text("<?php\n")
    assert own_run.places("PHP Fatal error:  Uncaught Error in src/A.php on line 3\n", root, root, []) == {"src/A.php"}


def test_the_name_of_a_header_is_kept_as_it_is(tmp_path):
    for name, text in {"src/DEVICE_CLASS.h": "", "tests/test_x.c": '#include "DEVICE_CLASS.h"\n', "src/DEVICE_CLASS.c": ""}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    assert covering_tests(tmp_path, ["src/DEVICE_CLASS.c"]) == (["tests/test_x.c"], [])


def test_a_run_of_rspec_does_not_cover_a_file_of_minitest(project):
    root = project.put(_BOTH)
    tests = SessionTests(root)
    tests.record("run_tests", {}, {"state": "passed", "detail": ""}, "<runner>rspec</runner>\n1 example, 0 failures\n")
    [run] = tests.runs.values()
    assert run.reaches(root / "spec/calc_spec.rb") and not run.reaches(root / "test/calc_test.rb")


# --- what the person sees ---------------------------------------------------

@pytest.mark.parametrize("files, name", [(_PEST, "pest"), ({**_PEST, "artisan": "", "bootstrap/cache/config.php": "<?php\n"}, "pest"), (_UNIT, "phpunit"), (_GEM, "rspec"), (_PLAIN, "minitest"), (_RAILS, "rails test"),
                                         ({**_PLAIN, "Rakefile": _RAKE}, "rake test"), ({"composer.json": '{"scripts": {"test": "x"}}'}, "composer test")])
def test_the_question_names_the_test_tool(project, files, name):
    assert project_checks.check_name(verify.detect_verify_command(project.put(files))) == name


def test_no_check_without_a_test_file(project):
    assert verify.detect_verify_command(project.put({k: v for k, v in _UNIT.items() if "Test" not in k})) is None


def test_the_doctor_names_what_runs_the_tests(project):
    said = {check.name: check.detail for check in doctor.check_languages(project.put(_GEM))}
    assert "tests: rspec" in said["language:ruby"]


def test_a_program_of_these_languages_is_a_runtime():
    assert {lang.name: lang.program_is for lang in languages.KNOWN if lang.program_is != "compiler"} == dict.fromkeys(("javascript", "typescript", "php", "ruby"), "runtime")
    from localm.plugins.coder.toolchains import Toolchain, _with_toolchain
    assert _with_toolchain(langdetect.ProjectLanguage("php", "8.3"), Toolchain("php", "/bin/php", "8.3.6", "PATH")).toolchain == "runtime php 8.3.6"


def test_the_start_file_is_known_as_the_program_it_starts():
    from localm.plugins.coder.testresults import test_program
    assert test_program(["ruby", "-rbundler/setup", _FILES, "test"]) == "minitest" == test_program(["ruby", _FILES, "test/a_test.rb", "--verbose"])
    assert test_program(["ruby", _START, "rspec-core", "rspec"]) == "rspec" and test_program(["ruby", _START, "rake", "rake", "test"]) == "minitest"
    assert json.dumps(testrunners.preferred_order(php_ruby.Path("."))).count("rspec") == 1
