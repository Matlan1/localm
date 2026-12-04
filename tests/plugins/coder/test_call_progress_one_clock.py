# SPDX-License-Identifier: AGPL-3.0-or-later
"""The progress of a tool call the model is still writing: timed for the
terminal and progress sinks (the seconds since the call began at the end of
each line), untimed for the app, which counts the time of each phase itself and
gets one phase per call."""

from __future__ import annotations

from localm.plugins.coder.agent import context
from localm.plugins.coder.agent.context import _CALL_PROGRESS_INTERVAL_S, _CallProgress


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_the_app_gets_each_report_without_seconds_and_one_phase_per_call(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(context.time, "monotonic", clock)
    said: list[tuple[str, str]] = []
    progress = _CallProgress(lambda text, phase: said.append((text, phase)), timed=False)
    progress("Preparing write_file", "game.py · 3 lines")
    clock.now += _CALL_PROGRESS_INTERVAL_S / 2
    progress("Preparing write_file", "game.py · 40 lines")
    clock.now += _CALL_PROGRESS_INTERVAL_S
    progress("Preparing write_file", "game.py · 250 lines")
    assert said == [
        ("Preparing write_file - game.py - 3 lines", "Preparing write_file - game.py"),
        ("Preparing write_file - game.py - 250 lines", "Preparing write_file - game.py"),
    ]


def test_a_call_without_a_target_yet_has_its_name_as_the_phase(monkeypatch):
    monkeypatch.setattr(context.time, "monotonic", _Clock())
    said: list[tuple[str, str]] = []
    _CallProgress(lambda text, phase: said.append((text, phase)), timed=False)(
        "Preparing write_file", "12 lines")
    assert said == [("Preparing write_file - 12 lines", "Preparing write_file")]


def test_the_terminal_and_sinks_keep_the_seconds_since_the_call_began(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(context.time, "monotonic", clock)
    said: list[str] = []
    progress = _CallProgress(said.append)
    progress("Preparing write_file", "game.py · 3 lines")
    assert said == []
    clock.now += _CALL_PROGRESS_INTERVAL_S + 1
    progress("Preparing write_file", "game.py · 250 lines")
    assert said == [f"Preparing write_file - game.py · 250 lines "
                    f"({_CALL_PROGRESS_INTERVAL_S + 1:.0f}s)"]
