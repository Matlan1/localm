# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shared grammar loader: every grammar loads, a parse has a time limit, and a
long parse keeps nobody waiting."""

from __future__ import annotations

import logging
import sys
import threading
import tomllib
from pathlib import Path

import pytest

from localm.plugins.coder import grammars, languages
from localm.plugins.coder.doctor import check_syntax
from localm.plugins.coder.languages.queries import Queries
from localm.plugins.coder.syntaxcheck import other_syntax_note, python_fallback_error

_BROKEN_JAVA = "class A { void f() { int x = 1 } }\n"
_LONG_JAVA = "class A { void f() { g(1, h(2)); } }\n" * 20_000


@pytest.mark.parametrize("key", sorted(languages.grammar_names()))
def test_every_grammar_loads_and_reads_a_text(key):
    assert grammars.language(key) is not None, grammars.load_error(key)
    assert grammars.parse(key, b"x\n").root_node.end_byte >= 1


def test_the_packages_are_those_localm_installs():
    root = Path(__file__).resolve().parents[3]
    wanted = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    installed = {d.split("~")[0].replace("-", "_") for d in wanted if d.startswith("tree-sitter-")}
    assert {package for package, *_function in grammars._PACKAGES.values()} == installed
    assert set(grammars._PACKAGES) == set(languages.grammar_names())


def test_an_unexpected_error_while_loading_is_tried_again(monkeypatch):
    monkeypatch.setattr(grammars, "_loaded", {})
    with monkeypatch.context() as once:
        once.setattr(grammars, "_grammar", lambda key: (_ for _ in ()).throw(RuntimeError("busy")))
        with pytest.raises(RuntimeError):
            grammars.language("go")
    assert grammars.language("go") is not None


def test_a_text_longer_than_one_piece_is_read_whole(monkeypatch):
    monkeypatch.setattr(grammars, "_PIECE", 7)
    text = "class \u00c4 { String s = \"\u6f22\u5b57 and more\"; }\n" * 50
    root = grammars.parse("java", text.encode()).root_node
    assert root.end_byte == len(text.encode()) and not root.has_error and root.child_count == 50


class _Held(bytes):
    """A text whose reading waits until it is let go."""
    reached, go_on = threading.Event(), threading.Event()

    def __getitem__(self, at):
        self.reached.set()
        assert self.go_on.wait(30)
        return super().__getitem__(at)


def test_a_small_check_answers_while_another_session_parses_a_long_text():
    _Held.reached.clear()
    _Held.go_on.clear()
    trees, notes = [], []
    long = threading.Thread(target=lambda: trees.append(grammars.parse("java", _Held(b"class A {}\n"), 60)))
    small = threading.Thread(target=lambda: notes.append(other_syntax_note(Path("A.java"), _BROKEN_JAVA)), daemon=True)
    long.start()
    try:
        assert _Held.reached.wait(30)
        small.start()
        small.join(10)
        assert notes and "missing `;`" in notes[0] and long.is_alive()
    finally:
        _Held.go_on.set()
        long.join(30)
    assert trees and not trees[0].root_node.has_error


def test_a_parse_that_takes_too_long_gives_no_note_and_the_next_one_is_right(monkeypatch, caplog):
    with monkeypatch.context() as short:
        short.setattr(grammars, "PARSE_S", 0.0)
        with caplog.at_level(logging.INFO):
            assert other_syntax_note(Path("A.java"), _LONG_JAVA + _BROKEN_JAVA) is None
        assert python_fallback_error("x = (1, 2)\n" * 20_000 + "def f(:\n") is None
        with pytest.raises(TimeoutError):
            grammars.parse("java", _LONG_JAVA.encode())
    assert any("no answer from the tree-sitter java parser" in r.getMessage() for r in caplog.records)
    assert other_syntax_note(Path("A.java"), "class A {}\n") is None
    assert "missing `;` at line 1" in (other_syntax_note(Path("A.java"), _BROKEN_JAVA) or "")


def test_doctor_names_the_grammar_that_does_not_load(monkeypatch):
    real = grammars._grammar

    def one_broken(key):
        if key == "kotlin":
            raise ImportError("no such package")
        return real(key)
    monkeypatch.setattr(grammars, "_loaded", {})
    monkeypatch.setattr(grammars, "_load_errors", {})
    monkeypatch.setattr(grammars, "_grammar", one_broken)
    check = check_syntax()
    assert check.status == "warn" and "Kotlin (ImportError: no such package)" in check.detail
    assert "Java" not in check.detail and "Python" not in check.detail


@pytest.fixture
def untraced():
    """No trace function, such as the one that measures coverage: Python 3.12 stands still
    in one after an exception was raised inside a call from the parser."""
    tracer = sys.gettrace()
    sys.settrace(None)
    yield
    sys.settrace(tracer)


@pytest.mark.parametrize("piece", [1, 2, 5])
def test_ctrl_c_inside_the_parser_comes_out_as_ctrl_c(piece, untraced):
    class Pressed(bytes):
        asked = 0

        def __getitem__(self, at):
            Pressed.asked += 1
            if Pressed.asked == piece:
                raise KeyboardInterrupt
            return super().__getitem__(at)
    with pytest.raises(KeyboardInterrupt):
        grammars.parse("java", Pressed(_LONG_JAVA.encode()))
    assert not grammars.parse("java", b"class A {}\n").root_node.has_error


def test_a_parse_ends_when_it_is_told_to():
    asked = []
    with pytest.raises(TimeoutError):
        grammars.parse("java", _LONG_JAVA.encode(), 60, lambda: asked.append(1) or len(asked) > 3)
    assert len(asked) < 20


@pytest.mark.parametrize("which, tools", [
    ("definitions", ["find_references", "outline_file"]), ("calls", ["find_references"]), ("listed", ["outline_file"])])
def test_doctor_names_the_tools_that_miss_names_of_a_language(monkeypatch, caplog, which, tools):
    broken = Queries(**{"definitions": "", "values": "", "calls": "", which: "(no_such_node) @name"})
    monkeypatch.setattr(grammars, "QUERIES", {**grammars.QUERIES, "go": broken})
    monkeypatch.setattr(grammars, "_queries", {})
    with caplog.at_level(logging.WARNING):
        check = check_syntax()
    assert check.status == "warn" and check.detail == "; ".join(f"{tool} misses names in go files" for tool in tools)
    assert any(f"{which} in go files does not work" in r.getMessage() for r in caplog.records)
