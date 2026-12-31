# SPDX-License-Identifier: AGPL-3.0-or-later
"""A file without an ending is treated by its name (``Rakefile``) or by the program in its first line."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import indexer, languages, syntaxcheck
from localm.plugins.coder.run_end import FINISHED
from localm.plugins.coder.session_tests import SessionTests, is_code
from localm.plugins.coder.tools import cutoff, files
from localm.plugins.coder.tools.files import _syntax_notes
from localm.plugins.coder.tools.outline import tool_outline_file
from localm.plugins.coder.tools.references import tool_find_references
from tests.plugins.coder.test_loose_call_format import _agent, _Backend

RUBY = "#!/usr/bin/env ruby\nclass Greeter\n  def hello\n    1\n  end\nend\n"
PHP = "#!/usr/bin/php\n<?php\nfunction hello() { return 1; }\n"
SHELL = "#!/bin/bash\nhello() {\n  echo 1\n}\nhello\n"


@pytest.mark.parametrize("line, program, ending", [
    ("#!/usr/bin/env ruby", "ruby", ".rb"),
    ("#!/usr/bin/env -S ruby -w", "ruby", ".rb"),
    ("#! /usr/bin/env RUBYOPT=-w ruby\r", "ruby", ".rb"),
    ("\ufeff#!/opt/ruby/bin/ruby3.4", "ruby3.4", ".rb"),
    ("#!/usr/bin/php8.3 -q", "php8.3", ".php"),
    ("#!/bin/sh -e", "sh", ".sh"),
    ("#!/usr/bin/env bash", "bash", ".bash"),
    ("#!/usr/bin/env python3", "python3", ""),
    ("#!/usr/bin/env node", "node", ""),
    ("#!", "", ""),
    ("#!/usr/bin/env", "", ""),
    ("# ruby", "", ""),
    ("", "", ""),
])
def test_the_first_line_names_the_program(line, program, ending):
    text = f"{line}\n#!/usr/bin/env php\n"
    assert languages.program_of(text) == program
    assert languages.ending_of("bin/tool", text) == ending


@pytest.mark.parametrize("path, ending", [
    ("Rakefile", ".rake"), ("sub/dir/Gemfile", ".rake"), ("sub\\GEMFILE", ".rake"), ("Vagrantfile", ".rake"),
    ("a.rb", ".rb"), ("A.PY", ".py"), ("Gemfile.lock", ".lock"), ("notes.txt", ".txt"),
    ("Makefile", ""), ("rb", ""), (".bashrc", ""), ("foo.", ""), ("a.rb/tool", ""), ("MyRakefile", ""),
])
def test_an_own_ending_goes_before_the_name(path, ending):
    assert languages.ending_of(path) == ending


def test_an_own_ending_goes_before_the_first_line():
    assert languages.ending_of("notes.txt", RUBY) == ".txt"
    assert languages.ending_of("a.php", RUBY) == ".php"


def test_every_name_and_program_leads_to_an_ending_of_its_language():
    for lang in languages.ALL:
        assert {*lang.names.values(), *lang.started_by.values()} <= set(lang.endings), lang.name


def test_a_name_with_a_pattern_and_an_ending_no_language_has(monkeypatch):
    monkeypatch.setitem(languages._BY_NAME, "dockerfile.*", ".x")
    assert languages.ending_of("Dockerfile.dev") == ".x"
    assert languages.ending_of("Dockerfile.rb") == ".rb"


def _written(root: Path, files: dict) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    return root


@pytest.mark.parametrize("name, good, bad, language", [
    ("tool", RUBY, RUBY.removesuffix("end\n"), "Ruby"),
    ("Rakefile", "task :test do\nend\n", "task :test do\n", "Ruby"),
    ("tool", PHP, PHP.replace("hello()", "hello("), "PHP"),
])
def test_a_syntax_error_is_noted(name, good, bad, language):
    assert syntaxcheck.other_syntax_note(Path(name), good) is None
    assert f"tree-sitter {language} parser" in (syntaxcheck.other_syntax_note(Path(name), bad, before=good) or "")


def test_no_note_for_a_file_of_no_known_kind():
    assert syntaxcheck.other_syntax_note(Path("notes"), "class (\n") is None


@pytest.mark.parametrize("text", [SHELL, "#!/bin/sh\nif true; then\n  echo 1\nfi\n"])
def test_a_shell_script_that_stops_in_the_middle_is_seen(text):
    whole, cut = Path("tool"), text[:text.rindex("\n", 0, text.rindex("}" if "}" in text else "fi"))]
    assert cutoff.unclosed_end(whole, text) is None
    assert cutoff.unclosed_end(whole, cut) == cutoff.unclosed_end(Path("tool.sh"), cut)
    assert "}" not in text or cutoff.unclosed_end(whole, cut)
    assert cutoff.unclosed_end(whole, cut.partition("\n")[2]) is None


@pytest.mark.parametrize("text, name", [(RUBY, "Greeter"), (PHP, "hello"), (SHELL, "hello")])
def test_the_outline_and_the_map_name_what_a_script_declares(tmp_path, text, name):
    _written(tmp_path, {"bin/tool": text, "notes": "class Greeter\n"})
    assert name in tool_outline_file(tmp_path, "bin/tool").output
    assert not tool_outline_file(tmp_path, "notes").ok
    mapped = {f.path.as_posix(): f for f in indexer.ProjectMap.build(tmp_path).files}
    assert name in mapped["bin/tool"].symbols and mapped["bin/tool"].lang in ("ruby", "php", "shell")
    assert mapped["notes"].lang == "unknown" and not mapped["notes"].symbols


def test_a_map_kept_without_these_names_is_not_used(tmp_path):
    kept, root = tmp_path / "map.json", _written(tmp_path / "p", {"tool": RUBY})
    indexer.ProjectMap.build(root).save_cache(kept)
    assert indexer.ProjectMap.load_cached_and_reconcile(root, kept) is not None
    kept.write_text(kept.read_text(encoding="utf-8").replace(f'"version": {indexer._CACHE_VERSION}', '"version": 5'), encoding="utf-8")
    assert indexer.ProjectMap.load_cached_and_reconcile(root, kept) is None


def test_the_uses_of_a_name_in_a_script_are_told_apart(tmp_path):
    _written(tmp_path, {"bin/tool": RUBY + "Greeter.new.hello\n", "Rakefile": "task(:x) { hello }\n", "notes": "hello\n",
                        "bin/other": PHP.replace("hello()", "HELLO()")})
    said = tool_find_references(tmp_path, "hello").output
    declared = said[said.lower().index("declared"):]
    assert "bin/tool:3" in declared and "bin/other:3" in said
    assert "Rakefile:1" in said


def _session(root: Path) -> SessionTests:
    tests = SessionTests(root)
    tests.begin()
    return tests


def test_a_changed_script_is_changed_code(tmp_path):
    root = _written(tmp_path, {"bin/tool": RUBY, "bin/run": SHELL, "Rakefile": "task :test\n", "notes": "x\n", "a.rb": "1\n"})
    tests = _session(root)
    began = tests.look()
    assert [tests.is_code(name) for name in ("bin/tool", "a.rb", "bin/run", "Rakefile", "notes")] == [True, True, False, False, False]
    assert not is_code("bin/tool") and is_code("bin/tool", RUBY)
    _written(root, {"bin/tool": RUBY + "# more\n", "bin/run": SHELL + "# more\n", "Rakefile": "task :other_one\n", "notes": "more\n"})
    tests.look()
    assert tests.moved(began) == ["Rakefile", "bin/run", "bin/tool"], "notes is neither code nor written by a tool"


def test_only_code_and_scripts_outdate_a_run(tmp_path):
    names = ["bin/tool", "bin/run", "Rakefile", "notes"]
    tests = SessionTests(_written(tmp_path, {"bin/tool": RUBY, "bin/run": SHELL, "Rakefile": "1\n", "notes": "1\n"}), lambda: names)
    began = dict.fromkeys(tests.look())
    assert tests.moved(began) == sorted(names)
    assert tests.moved(began, code=True) == sorted(names[:3])


def test_only_the_changed_files_of_a_large_folder_are_opened(tmp_path, monkeypatch):
    root = _written(tmp_path, {**{f"data/{n}": "x\n" for n in range(300)}, "data/run": SHELL})
    tests, opened, read = _session(root), [], SessionTests._script
    monkeypatch.setattr(SessionTests, "_script", lambda self, rel: (opened.append(rel), read(self, rel))[1])
    _written(root, {"data/run": SHELL + "# more\n", "data/7": "more\n"})
    tests.look()
    assert tests.changed() == ["data/run"] and set(opened) == {"data/run", "data/7"}
    (root / "data/9").unlink()
    tests.look()
    assert tests.changed() == ["data/9", "data/run"]


def test_a_script_is_judged_by_what_it_holds_now(tmp_path):
    tests = _session(_written(tmp_path, {"tool": "x\n"}))
    for text, code in (("puts 1\n", False), (RUBY, True), ("puts 2\n", False)):
        _written(tmp_path, {"tool": text})
        assert tests.is_code("tool") == code


def test_a_script_that_is_gone_was_code(tmp_path):
    tests = _session(_written(tmp_path, {"bin/tool": RUBY, "notes": "x\n"}))
    for name in ("bin/tool", "notes"):
        tests.keep(name)
        (tmp_path / name).unlink()
    tests.look()
    assert tests.is_code("bin/tool") and not tests.is_code("notes")


def _notes(root: Path, name: str, held: bytes) -> list[str]:
    (root / name).write_bytes(held)
    return _syntax_notes({root / name: None})


def test_the_write_tools_note_a_syntax_error_in_a_script(tmp_path, monkeypatch):
    broken = RUBY.removesuffix("end\n").encode()
    assert "tree-sitter Ruby parser" in "".join(_notes(tmp_path, "tool", broken))
    assert "tree-sitter Ruby parser" in "".join(_notes(tmp_path, "Rakefile", b"task :test do\n"))
    assert _notes(tmp_path, "tool", RUBY.encode()) == []
    assert _notes(tmp_path, "notes", b"class (\n") == []
    assert _notes(tmp_path, "tool", broken + b"\0\1\2") == []
    monkeypatch.setattr(files, "MAX_TREE_SITTER_BYTES", len(broken) - 1)
    monkeypatch.setattr(files.textfile, "read_text", lambda *_a, **_k: pytest.fail("a file that is too large was read"))
    assert _notes(tmp_path, "tool", broken) == []


@pytest.mark.parametrize("name, code", [("bin/tool", True), ("notes", False)])
def test_the_end_of_a_run_counts_a_changed_script_as_changed_code(tmp_path, monkeypatch, name, code):
    _written(tmp_path, {"bin/tool": RUBY, "notes": "x\n"})
    agent = _agent(tmp_path, _Backend([]))
    tests = agent._session_tests
    tests.written = lambda: [name]
    tests.begin()
    _written(tmp_path, {name: (RUBY if code else "x\n") + "# more\n"})
    tests.look()
    assert tests.changed() == [name]
    assert bool(agent._why_not_tested([name])) == code

    red = SimpleNamespace(label=lambda: "a test", names={"a test"}, failing=set(), ended=tests.now, why="")
    monkeypatch.setattr(tests, "open_reds", lambda: [red])
    tests.failed_before = {"a test"}
    assert [said.old for said in agent._run_facts(SimpleNamespace(possible_write=False)).red] == [code]

    asked = []
    monkeypatch.setattr(tests, "to_rerun", lambda: (asked.append(1), ([], []))[1])
    monkeypatch.setattr(tests, "open_reds", lambda: [])
    assert agent._run_session_tests_gate("", False, SimpleNamespace()) is None and bool(asked) == code

    agent._run_end = SimpleNamespace(end=FINISHED, facts=SimpleNamespace(not_tested=SimpleNamespace(group="order")))
    assert agent.may_run_tests() == code

    agent.set_run_nothing(True)
    said = agent.barred("Run `bin/tool`.", [name], [])
    assert ('the task starts a program, but "run nothing" is on' in said) == (not code)

    monkeypatch.setattr(agent, "_refused_rights", lambda: [("run_tests", "{}")])
    monkeypatch.setattr("localm.plugins.coder.agent.execution.denied_test", lambda *_a: True)
    assert any("the tests" in one for one in agent.barred("Correct the greeting.", [name], [])) == (not code)


def test_a_script_that_a_command_deletes_outdates_a_green_run(tmp_path):
    tests = _session(_written(tmp_path, {"bin/tool": RUBY, "test_a.py": "def test_a(): pass\n"}))
    tests.record("run_shell", {"command": "pytest"}, {"state": "passed", "detail": ""}, "1 passed in 0.1s")
    assert tests.passes()
    (tmp_path / "bin/tool").unlink()
    tests.look()
    assert tests.moved(tests.last_began, code=True) == ["bin/tool"] and not tests.passes()


@pytest.mark.parametrize("name, code", [("bin/tool", True), ("notes", False)])
def test_the_record_of_the_runs_knows_a_changed_script(tmp_path, name, code):
    root = _written(tmp_path, {"bin/tool": RUBY, "notes": "x\n", "test_a.py": "def test_a():\n    assert 1 == 2\n", "a.o": ""})
    tests = SessionTests(root, lambda: [name])
    tests.begin()
    _written(root, {name: (RUBY if code else "x\n") + "# more\n"})
    tests.look()
    assert tests._changed_since_built() == code

    tests.record("run_shell", {"command": "pytest"}, {"state": "failed", "detail": "exit 1"}, "FAILED test_a.py::test_a - assert 1 == 2\n1 failed in 0.1s")
    assert bool(tests.failed_before) != code
    _written(root, {"test_a.py": "def test_a():\n    assert 1 == 1\n"})
    tests.look()
    assert bool(tests._lost("test_a.py")) != code


@pytest.mark.parametrize("name, whole", [("bin/tool", False), ("notes", True)])
def test_a_run_of_one_file_leaves_a_changed_script_open(tmp_path, name, whole):
    root = _written(tmp_path, {"bin/tool": RUBY, "notes": "x\n", "test_a.py": "def test_a(): pass\n"})
    tests = SessionTests(root, lambda: [name])
    tests.begin()
    _written(root, {name: (RUBY if name != "notes" else "x\n") + "# more\n"})
    tests.look()
    tests.record("run_shell", {"command": "pytest test_a.py"}, {"state": "passed", "detail": ""}, "1 passed in 0.1s")
    assert tests.passes() == whole and tests.unproven == ([] if whole else [name])


def test_what_is_no_regular_file_is_not_opened(tmp_path, monkeypatch):
    tests = _session(_written(tmp_path, {"bin/tool": RUBY}))
    monkeypatch.setattr(type(tests.cwd / "bin/tool"), "is_file", lambda *_a, **_k: False)
    monkeypatch.setattr(type(tests.cwd / "bin/tool"), "open", lambda *_a, **_k: pytest.fail("it was opened"))
    assert not tests.is_code("bin/tool")


def test_a_map_that_is_full_still_counts_a_file_by_its_name(tmp_path):
    built = indexer.ProjectMap.build(_written(tmp_path, {"a.py": "x = 1\n"}))
    built.unindexed_paths = {"Rakefile", "notes"}
    assert built._dir_rollup()[1][""] == {"python": 1, "ruby": 1, "unknown": 1}


def test_what_the_search_says_of_a_script_is_what_it_says_of_the_file_with_an_ending(tmp_path):
    texts = {"user": "class UserCard; end\n", "uses": "has_many :user_cards\n", "sends": "def total; end\nx.send(name)\n",
             "account": "class Account; end\n", "owner": "belongs_to :account\n"}
    _written(tmp_path / "with", {f"{name}.rb": text for name, text in texts.items()})
    _written(tmp_path / "without", {name: "#!/usr/bin/env ruby\n" + text for name, text in texts.items()})
    for symbol in ("UserCard", "total", "Account"):
        said = [tool_find_references(tmp_path / folder, symbol).output for folder in ("with", "without")]
        plain = [re.sub(r"\.rb\b", "", one).replace(":2", ":1") for one in said]
        assert [line for line in plain[0].splitlines() if "it is also" in line or "it may be called" in line] == [
            line for line in plain[1].splitlines() if "it is also" in line or "it may be called" in line] != [], symbol
