# SPDX-License-Identifier: AGPL-3.0-or-later
"""A call the runaway guard stopped gets its own note and keeps the reply
limit; a reply that merely ran out of room still gets the raised limit."""

from __future__ import annotations

from tests.plugins.coder.test_loose_call_format import (
    HALF_XML, _agent, _Backend, _texts, _xml)

_LOOP = HALF_XML + "\\n" * 500


def test_a_stopped_runaway_call_keeps_the_limit_and_says_it_repeated(tmp_path):
    backend = _Backend([_LOOP, _xml("write_file", path="big.py", content="x = 1"), "Done."])
    agent = _agent(tmp_path, backend, max_tokens=100, max_tokens_explicit=False,
                   on_event=lambda e: None)
    agent.run_task("write big.py")
    notes = [t for t in _texts(agent, "user") if "kept repeating" in t]
    assert len(notes) == 1
    note = notes[0]
    assert "write_file call" in note and "was NOT run" in note
    assert "from here on" not in note and "ended in the middle" not in note
    assert "unchanged" in note
    assert [kw["max_tokens"] for _m, kw in backend.calls] == [100, 100, 100]
    assert agent._reply_limit is None
    assert (tmp_path / "big.py").exists()


def test_a_plain_length_cut_off_still_raises_the_limit(tmp_path):
    backend = _Backend([HALF_XML, _xml("write_file", path="big.py", content="x = 1"), "Done."])
    agent = _agent(tmp_path, backend, max_tokens=100, max_tokens_explicit=False,
                   on_event=lambda e: None)
    agent.run_task("write big.py")
    notes = [t for t in _texts(agent, "user") if "ended in the middle" in t]
    assert len(notes) == 1 and "200 tokens from here on" in notes[0]
    assert "kept repeating" not in notes[0]
    assert [kw["max_tokens"] for _m, kw in backend.calls] == [100, 200, 200]


def test_a_run_that_only_ever_loops_ends_saying_it_repeated(tmp_path):
    agent = _agent(tmp_path, _Backend([_LOOP] * 10), max_turns=20,
                   max_tokens=100, max_tokens_explicit=False,
                   on_event=lambda e: None)
    result = agent.run_task("write big.py")
    assert "kept repeating itself" in result
    assert "kept ending before" not in result
    assert agent.last_run_ok is False


def test_a_recorded_runaway_does_not_leak_into_the_next_cut_off(tmp_path):
    backend = _Backend([_LOOP, HALF_XML, _xml("write_file", path="big.py", content="x = 1"),
                        "Done."])
    agent = _agent(tmp_path, backend, max_tokens=100, max_tokens_explicit=False,
                   on_event=lambda e: None)
    agent.run_task("write big.py")
    assert [kw["max_tokens"] for _m, kw in backend.calls] == [100, 100, 200, 200]
    users = _texts(agent, "user")
    assert sum("kept repeating" in t for t in users) == 1
    assert sum("200 tokens from here on" in t for t in users) == 1
    assert agent._runaway_reason == ""
