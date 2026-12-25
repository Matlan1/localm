# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done check keeps asking for fixes while the failing tests fall in
number or change, and stops when a result repeats."""

from __future__ import annotations

from localm.plugins.coder.failure_report import FixRounds, failing_ids

from tests.plugins.coder.test_session_test_gate import _call, _env, _make_agent, _run  # noqa: F401

_TESTS = (
    "import mod\n"
    "def test_a():\n    assert mod.a() == 1\n"
    "def test_b():\n    assert mod.b() == 1\n"
    "def test_c():\n    assert mod.c() == 1\n")


def _mod(wrong: str) -> str:
    return "".join(
        f"def {name}():\n    return {2 if name in wrong else 1}\n" for name in "abc")


def _write_mod(wrong: str) -> str:
    return _call("write_file", path="mod.py", content=_mod(wrong))


def _start(wrong: str) -> list[str]:
    return [_write_mod(wrong), _call("write_file", path="test_mod.py", content=_TESTS), "Done."]


def test_a_falling_failure_count_gets_a_round_per_fix(tmp_path):
    agent = _make_agent(tmp_path)
    replies = _start("abc") + [_write_mod("bc"), "Done.", _write_mod("c"), "Done.",
                               _write_mod(""), ]
    result, _ = _run(agent, "add a, b and c", replies)
    assert "[tests fail" not in result and "[tests pass]" in result
    assert agent._last_run_ok is not False


def test_a_changing_failing_set_gets_more_rounds_than_the_old_fixed_two(tmp_path):
    agent = _make_agent(tmp_path)
    replies = (_start("a") + [_write_mod("b"), "Done.", _write_mod("c"), "Done.",
                              _write_mod("a"), "Done.", _write_mod("")])
    result, _ = _run(agent, "add a, b and c", replies)
    assert "[tests fail" not in result and "[tests pass]" in result
    assert agent._last_run_ok is not False


def test_a_round_that_changes_nothing_is_the_last_one(tmp_path):
    agent = _make_agent(tmp_path)
    result, _ = _run(agent, "add a, b and c", _start("abc"))
    assert "[tests fail: " in result
    assert "after 1 attempt to fix it" in result
    assert agent._last_run_ok is False


def test_fix_rounds_stop_on_a_stall_and_at_the_cap():
    rounds = FixRounds(stall_limit=2)
    same = frozenset({"t::a", "t::b"})
    assert [rounds.ask_again(same) for _ in range(3)] == [True, True, False]
    rounds = FixRounds(stall_limit=2)
    results = [frozenset({"a", "b", "c"}), frozenset({"a", "b"}), frozenset({"b", "c"}),
               frozenset({"c"}), frozenset({"c"}), frozenset({"c"})]
    assert [rounds.ask_again(r) for r in results] == [True, True, True, True, True, False]
    capped = FixRounds(stall_limit=2, cap=3)
    changing = [frozenset({str(i)}) for i in range(6)]
    assert [capped.ask_again(r) for r in changing] == [True, True, True, False, False, False]
    assert FixRounds(stall_limit=0).ask_again(same) is False


def test_failing_ids_come_from_the_short_summary_or_the_sections():
    summary = (
        "_____ test_one _____\nE assert 1 == 2\n\n"
        "=========== short test summary info ===========\n"
        "FAILED tests/test_x.py::test_one - assert 1 == 2\n"
        "FAILED tests/test_x.py::test_two - boom\n"
        "======== 2 failed in 0.1s ========\n")
    assert failing_ids(summary) == {"tests/test_x.py::test_one", "tests/test_x.py::test_two"}
    assert failing_ids("all good") == frozenset()


def test_asking_stops_when_the_time_bound_passes():
    from localm.plugins.coder.failure_report import FixRounds
    now = [100.0]
    rounds = FixRounds(stall_limit=2, cap=8, max_seconds=60.0, clock=lambda: now[0])
    assert rounds.ask_again(frozenset({"a", "b"}))
    now[0] = 150.0
    assert rounds.ask_again(frozenset({"a"}))
    now[0] = 161.0
    assert not rounds.ask_again(frozenset({"c"}))


def test_rounds_of_one_task_share_one_clock():
    from localm.plugins.coder.failure_report import FixRounds
    now = [500.0]
    first = FixRounds(max_seconds=60.0, started=400.0, clock=lambda: now[0])
    assert not first.ask_again(frozenset({"a"}))
    second = FixRounds(max_seconds=60.0, started=470.0, clock=lambda: now[0])
    assert second.ask_again(frozenset({"a"}))
