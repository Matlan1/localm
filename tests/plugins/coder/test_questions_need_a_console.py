"""The coder CLI asks a question only where somebody can answer it: the Windows NUL
device reports a terminal, but nobody types there."""

from __future__ import annotations

import pathlib
import re
import sys

import click
import pytest

from localm.plugins.coder.cli import _main, job_prompt, kept_cli, repl


@pytest.fixture
def looks_like_a_terminal(monkeypatch):
    """stdin and stdout report a terminal; nobody can type at stdin."""
    for stream in (sys.stdin, sys.stdout):
        monkeypatch.setattr(stream, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: False)

    def asked(*_a, **_kw):
        raise AssertionError("a question was asked")

    monkeypatch.setattr(click, "confirm", asked)
    monkeypatch.setattr("builtins.input", asked)


def test_a_run_counts_as_one_nobody_can_answer(looks_like_a_terminal):
    assert job_prompt.terminal_answers() is False
    assert job_prompt.can_ask(ci=False, output_format=None) is False


def test_the_running_server_is_used_without_a_question(looks_like_a_terminal):
    peer = {"root_dir": "folder", "port": 1, "active": "m"}
    assert _main._attach_to_peer_decision(peer, "m", unattended=False) is True


def test_kept_tools_are_said_and_not_asked_about(looks_like_a_terminal):
    agent = type("Agent", (), {"kept_asks": ["write_file"], "restricted": False})()
    kept_cli.say_kept_asks(agent)


def test_the_terminal_does_not_offer_to_keep_fixing(looks_like_a_terminal):
    agent = type("Agent", (), {"goal_cmd": None, "may_keep_fixing": lambda self: True})()
    assert repl._asks_keep_fixing(agent) is False


def test_no_question_of_the_cli_rests_on_isatty_alone():
    folder = pathlib.Path(_main.__file__).parent
    gate = re.compile(r"stdin\.isatty\(\)\s+and\s+sys\.stdout\.isatty\(\)")
    found = [f"{path.name}:{number}" for path in folder.glob("*.py")
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if gate.search(line)]
    assert not found, found
