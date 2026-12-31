# SPDX-License-Identifier: AGPL-3.0-or-later
"""The syntax check of PHP and Ruby with the installed php and ruby: what it reads out of their answers, and when the grammar is asked instead."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import syntaxcheck, toolchains
from localm.plugins.coder.syntaxcheck import other_syntax_note

_PHP = "\nParse error: syntax error, unexpected token \"{\", expecting variable in Standard input code on line 2\nErrors parsing Standard input code\n"
_REDECLARED = "\nFatal error: Cannot redeclare A::f() in Standard input code on line 2\nStack trace:\n#0 {main}\nErrors parsing Standard input code\n"
_RUBY_OLD = "-:3: syntax error, unexpected `end', expecting ')' (SyntaxError)\n-:6: syntax error, unexpected ']'\n"
_RUBY_NEW = ("ruby: -:3: syntax errors found (SyntaxError)\n  1 | class Calc\n  2 |   def add(\n> 3 | end\n    | ^~~ unexpected 'end'; expected a `)` to close the parameters\n"
             "> 4 | \n    | ^ expected an `end` to close the `class` statement\n")
_TWO = "ruby: -:2: syntax errors found (SyntaxError)\n  1 | def a\n> 2 |   )\n    |   ^ unexpected ')', ignoring it\n> 6 |   ]\n    |   ^ unexpected ']', ignoring it\n"


@pytest.fixture
def program(monkeypatch):
    """php and ruby that answer with the texts in ``said``, one for each start, "" for a good text."""
    made = SimpleNamespace(said=[], started=[], version="9.9.9", wanted="", there=True)

    def run(argv, input=b"", env=None, **more):
        made.started.append((argv, input.decode("utf-8"), env))
        text = made.said.pop(0)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(returncode=1 if text else 0, stdout=text.encode("utf-8"), stderr=b"")

    made.context = SimpleNamespace(tool=lambda language, name, path=None: f"/bin/{name}" if made.there else None,
                                   language=lambda name, path=None: SimpleNamespace(version=made.wanted))
    monkeypatch.setattr(syntaxcheck.subprocess, "run", run)
    monkeypatch.setattr(syntaxcheck, "probe_version", lambda language, exe: made.version)
    monkeypatch.setattr(syntaxcheck, "_new_tree_errors", lambda key, text, before: ([syntaxcheck._Error(1, 0, "")], ""))
    return made


def _note(program, name, *said, text="new\n", before=None):
    program.said = list(said)
    return other_syntax_note(Path(name), text, program.context, before)


@pytest.mark.parametrize("name, said, note", [
    ("a.php", _PHP, "php reports an error in a.php: line 2: syntax error, unexpected token \"{\", expecting variable"),
    ("a.php", "PHP Parse error:  syntax error, unexpected end of file in - on line 7\n", "php reports an error in a.php: line 7: syntax error, unexpected end of file"),
    ("a.php", _REDECLARED, "php reports an error in a.php: line 2: Cannot redeclare A::f()"),
    ("a.rb", _RUBY_OLD, "ruby reports an error in a.rb: line 3: syntax error, unexpected `end', expecting ')'; line 6: syntax error, unexpected ']'"),
    ("Rakefile", _RUBY_NEW, "ruby reports an error in Rakefile: line 3: unexpected 'end'; expected a `)` to close the parameters; line 4: expected an `end` to close the `class` statement"),
    ("a.rb", "-:1: warning: mismatched indentations\n-:2: warning: unused literal ignored\n-:3: warning: x\n-:4: syntax error, unexpected end-of-input\n",
     "ruby reports an error in a.rb: line 4: syntax error, unexpected end-of-input"),
    ("a.rb", "ruby: -:1: syntax error found (SyntaxError)\n", "ruby reports an error in a.rb: line 1: syntax error found"),
])
def test_what_the_program_says_is_told(program, name, said, note):
    assert _note(program, name, said) == f"[syntax check] {note}"


def test_the_text_goes_to_the_program_and_nothing_of_it_runs(program, monkeypatch):
    monkeypatch.setenv("RUBYOPT", "-rwrong")
    monkeypatch.setenv("RUBYLIB", "/x")
    assert _note(program, "a.php", "") is None and _note(program, "a.rb", "", text="puts '\u00e4'\n") is None
    assert [argv for argv, _, _ in program.started] == [["/bin/php", "-n", "-l"], ["/bin/ruby", "-c"]] and program.started[1][1] == "puts '\u00e4'\n"
    assert not {"RUBYOPT", "RUBYLIB"} & set(program.started[1][2])


def test_only_new_errors_of_ruby_are_told(program):
    old, new = "def a\n  )\nend\n", "def a\n  )\nend\n\ndef b\n  ]\nend\n"
    assert _note(program, "a.rb", _TWO, _TWO[:_TWO.index("> 6")], text=new, before=old) == "[syntax check] ruby reports an error in a.rb: line 6: unexpected ']', ignoring it"
    assert _note(program, "a.rb", _TWO, _TWO, text=new, before=new) is None


@pytest.mark.parametrize("name, said, change", [
    ("a.php", [_PHP, _PHP], {}),                                         # php looks no further than its first error
    ("a.php", [], {"wanted": "10.0"}), ("a.rb", [], {"wanted": "10.0"}),      # an older program is not started
    ("a.php", [], {"there": False}), ("a.rb", [], {"there": False}),
    ("a.php", ["Could not open input file\n"], {}), ("a.rb", ["something else\n"], {}),
    ("a.rb", [subprocess.TimeoutExpired("ruby", 10)], {}), ("a.php", [OSError("gone")], {})])
def test_when_the_grammar_is_asked(program, name, said, change):
    vars(program).update(change)
    assert "parser reports" in _note(program, name, *said, before="old\n")


def test_a_program_whose_version_cannot_be_read_gives_no_answer(program, monkeypatch):
    def broken(language, exe):
        raise toolchains.ToolchainError("no version")
    monkeypatch.setattr(syntaxcheck, "probe_version", broken)
    program.wanted = "8.1"
    assert "parser reports" in _note(program, "a.php", _PHP)


def test_a_newer_program_than_the_project_asks_for_is_asked(program):
    program.wanted = "8.1"
    assert _note(program, "a.php", _PHP).startswith("[syntax check] php reports")
