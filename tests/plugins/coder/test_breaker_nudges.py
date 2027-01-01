# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every circuit breaker nudges the model first and stops the run only when the
loop goes on after the nudge; a file read again while unchanged gets its text
again when it is short and a short note instead of its whole text when it is
long. The replies are from two real runs of "write a 2
player tic tac toe game with gui, players can either be cpu or user controlled":
a Llama 3.3 8B model re-reading a file with a syntax error until the repeat
breaker stopped it, and a Gemma 4 E4B model retrying one failing change."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.agent.constants import _UNCHANGED_READ_RESEND_TOKENS
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import _agent, _run

LLAMA = (tf.TOOL_FORMAT_LLAMA3_JSON, "Llama3.3-8B-Instruct-Thinking-Heretic.i1-Q6_K")
JSON = (tf.TOOL_FORMAT_JSON, "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P")
TASK = "write a 2 player tic tac toe game with gui, players can either be cpu or user controlled"
READ = '{"name": "read_file", "parameters": {"path": "tic_tac_toe.py"}}'
BROKEN_LINE = "    def check_winner(self)"


def _game() -> str:
    lines = ["import tkinter as tk", "MARKER_ONLY_IN_THE_FULL_TEXT = 1", ""]
    lines += [f"x{i} = {i}  # one of the lines that make this file long" for i in range(3, 73)]
    lines += ["class Board:", BROKEN_LINE, "        return None", ""]
    return "\n".join(lines)


def _users(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"]


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _measure(text: str) -> int:
    from localm.inference.compact import token_meter
    return token_meter()(text)


def test_an_unchanged_reread_gets_a_note_with_the_open_syntax_error(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text(_game(), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=10)
    _run(agent, TASK, [READ, READ, "I will stop here."])
    results = [u for u in _users(agent) if "<tool_result" in u]
    assert "MARKER_ONLY_IN_THE_FULL_TEXT" in results[0]
    assert _measure(results[0]) > _UNCHANGED_READ_RESEND_TOKENS
    note = results[1]
    assert "MARKER_ONLY_IN_THE_FULL_TEXT" not in note
    assert "tic_tac_toe.py is unchanged since you read it 1 turn(s) ago" in note
    assert "line 75" in note and BROKEN_LINE.strip() in note
    assert "edit_file" in note


def test_the_note_for_an_indentation_error_names_the_line_and_not_an_edit(tmp_path):
    lines = ["import tkinter as tk", "MARKER_ONLY_IN_THE_FULL_TEXT = 1", "x = 1",
             "        y = 2", "z = 3"] + [f"w{i} = {i}  # a line that makes the file long"
                                         for i in range(60)] + [""]
    (tmp_path / "tic_tac_toe.py").write_text("\n".join(lines), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=10)
    _run(agent, TASK, [READ, READ, "I will stop here."])
    note = [u for u in _users(agent) if "<tool_result" in u][1]
    assert "MARKER_ONLY_IN_THE_FULL_TEXT" not in note
    assert "unexpected indent" in note and "Line 4 reads: `y = 2`" in note
    assert "indentation against the lines around it" in note
    assert "`new`" not in note


CONVERT = "def to_int(text):\n    return int(text)\n"
READ_CONVERT = _tc("read_file", path="convert.py")


def test_a_short_unchanged_reread_gets_its_text_again_with_one_line(tmp_path):
    (tmp_path / "convert.py").write_text(CONVERT, encoding="utf-8")
    agent = _agent(tmp_path, tf.TOOL_FORMAT_JSON, "Qwen2.5-Coder-7B-Instruct-Q6_K", max_turns=10)
    _run(agent, "make to_int return None on ValueError", [READ_CONVERT, READ_CONVERT, "Done."])
    results = [u for u in _users(agent) if "<tool_result" in u]
    assert "return int(text)" in results[0] and "unchanged" not in results[0]
    again = results[1]
    assert "return int(text)" in again
    assert "convert.py is unchanged since you read it 1 turn(s) ago." in again
    assert "Next step" not in again and "earlier result" not in again


def test_a_short_unchanged_reread_with_a_syntax_error_names_it(tmp_path):
    (tmp_path / "convert.py").write_text("def to_int(text)\n    return int(text)\n",
                                         encoding="utf-8")
    agent = _agent(tmp_path, tf.TOOL_FORMAT_JSON, "Qwen2.5-Coder-7B-Instruct-Q6_K", max_turns=10)
    _run(agent, "make to_int return None on ValueError", [READ_CONVERT, READ_CONVERT, "Done."])
    again = [u for u in _users(agent) if "<tool_result" in u][1]
    assert "return int(text)" in again
    assert "convert.py is unchanged since you read it 1 turn(s) ago. It does not parse" in again
    assert "Line 1 reads: `def to_int(text)`" in again


def test_the_resend_limit_lies_between_the_note_and_the_window():
    from localm.plugins.coder.agent.constants import _DEFAULT_CTX_TOKENS
    longest_note = ("lines 100000-100099 of some/deeper/folder/module_name.py is unchanged "
                    "since you read it 99 turn(s) ago: its whole text is in that earlier "
                    "result above. Next step: make the change you need with edit_file or "
                    "write_file, or give your final answer if nothing is left to do. "
                    "Reading it again shows nothing new.")
    assert _measure(longest_note) < _UNCHANGED_READ_RESEND_TOKENS
    assert _UNCHANGED_READ_RESEND_TOKENS <= _DEFAULT_CTX_TOKENS // 8


def test_a_reread_after_a_change_or_of_another_range_gets_the_text(tmp_path):
    path = tmp_path / "tic_tac_toe.py"
    path.write_text(_game(), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=10)
    other = '{"name": "read_file", "parameters": {"path": "tic_tac_toe.py", "offset": 1, "limit": 5}}'
    fix = json.dumps({"name": "edit_file", "parameters": {
        "path": "tic_tac_toe.py", "old": BROKEN_LINE, "new": BROKEN_LINE + ":"}})
    _run(agent, TASK, [READ, other, fix, READ, "Fixed."])
    results = [u for u in _users(agent) if "<tool_result" in u]
    assert "MARKER_ONLY_IN_THE_FULL_TEXT" in results[1]          # another range
    assert "MARKER_ONLY_IN_THE_FULL_TEXT" in results[3]          # after the edit
    assert not [r for r in results if "is unchanged since" in r]


def test_a_reread_whose_earlier_text_left_the_conversation_gets_the_text(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text(_game(), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=10)
    real = agent._add_user

    def _forgetful(content, *said):
        real(content, *said)
        for m in agent._messages:
            if "MARKER_ONLY_IN_THE_FULL_TEXT" in str(m.get("content", "")):
                m["content"] = "[older tool output dropped]"

    agent._add_user = _forgetful
    _run(agent, TASK, [READ, READ, "Done."])
    assert not [u for u in _users(agent) if "is unchanged since" in u]


def test_a_repeat_nudge_names_no_error_in_a_file_that_parses(tmp_path):
    (tmp_path / "convert.py").write_text(CONVERT, encoding="utf-8")
    agent = _agent(tmp_path, tf.TOOL_FORMAT_JSON, "Qwen2.5-Coder-7B-Instruct-Q6_K", max_turns=20)
    _run(agent, "make to_int return None on ValueError", [READ_CONVERT] * 12)
    nudge = [u for u in _users(agent) if "[loop] Your last 5 replies" in u]
    assert nudge
    assert "The file has not changed since you read it" in nudge[0]
    assert "error" not in nudge[0].lower()
    assert "make the change you need with edit_file" in nudge[0]


def test_a_repeat_nudge_names_the_error_a_read_file_has(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text(_game(), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    _run(agent, TASK, [READ] * 12)
    nudge = [u for u in _users(agent) if "[loop] Your last 5 replies" in u]
    assert nudge
    assert "tic_tac_toe.py: It does not parse" in nudge[0]
    assert "Line 75 reads: `def check_winner(self)`" in nudge[0]
    assert "Fix that with edit_file." in nudge[0]


def test_a_repeat_nudge_for_a_path_with_a_nul_names_no_error(tmp_path):
    from localm.plugins.coder.parser import ToolCall
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    agent._repeat_response_count = 4
    call = ToolCall(name="read_file", args={"path": "a\x00b.py"}, raw="", start=0, end=0)
    from unittest.mock import patch
    with patch("localm.debuglog.logger.debug") as debug:
        stops, nudge = agent._repeat_breaker("Reading it.", [call])
    assert stops is False
    assert "The file has not changed since you read it: act on what it shows" in nudge
    assert any("a\x00b.py" in str(a) for c in debug.call_args_list for a in c.args)


def test_a_file_that_cannot_be_read_is_logged_with_its_path(tmp_path):
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    from unittest.mock import patch
    with patch("localm.debuglog.logger.debug") as debug:
        assert agent._file_problem(tmp_path / "missing.py") == ""
    assert any("missing.py" in str(a) for c in debug.call_args_list for a in c.args)


def test_the_repeat_breaker_nudges_before_it_stops(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text(_game(), encoding="utf-8")
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    result = _run(agent, TASK, [READ] * 12)
    users = _users(agent)
    nudges = [i for i, u in enumerate(users) if "[loop] Your last 5 replies were essentially"
              " the same (the same read_file call)" in u]
    assert nudges, users[-3:]
    assert "The file has not changed since you read it" in users[nudges[0]]
    assert ("circuit breaker: the model repeated essentially the same response 6 times"
            in result)
    assert "also after a note" in result
    assert agent.turns == 6


def _read_once(tmp_path, names):
    """An agent that has read each of the files *names* in one task."""
    for name in names:
        (tmp_path / name).write_text(f"TEXT_OF_{name[0]} = 1\n" + "x = 1  # a line\n" * 60, encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=30)
    _run(agent, "Read every file and say what it does.", [*[_tc("read_file", path=name) for name in names], "All read."])
    return agent


def _forget(agent, how):
    if how == "dropped":
        assert agent._drop_old_tool_output(0)
    elif how == "summarised":
        agent.backend.chat.return_value = '{"summary": "Files were read.", "open_tasks": []}'
        assert agent.compact()


@pytest.mark.parametrize("how", ["dropped", "summarised"])
def test_files_whose_text_left_the_conversation_can_be_read_again(tmp_path, how):
    names = [f"{letter}.py" for letter in "abcdefgh"]
    agent = _read_once(tmp_path, names)
    _forget(agent, how)
    result = _run(agent, "Read them again.", [*[_tc("read_file", path=name) for name in names], "Read again."])
    assert "Read again." in result and "circuit breaker" not in result
    assert not [text for text in _users(agent) if "[loop]" in text]
    assert all(any(f"TEXT_OF_{name[0]}" in text for text in _users(agent)) for name in names)


@pytest.mark.parametrize("how", ["in view", "dropped", "summarised"])
@pytest.mark.parametrize("ring", [["a.py"], ["a.py", "b.py", "c.py"]], ids=["one file", "three files"])
def test_a_model_that_goes_round_in_circles_is_stopped_all_the_same(tmp_path, ring, how):
    agent = _read_once(tmp_path, ["a.py", "b.py", "c.py"])
    _forget(agent, how)
    result = _run(agent, "Read them again.", [_tc("read_file", path=name) for name in ring * 12])
    assert "circuit breaker: the model repeated essentially the same response" in result
    assert [text for text in _users(agent) if "[loop] Your last 5 replies" in text] and agent.turns < 20


def test_a_circle_in_view_is_noticed_at_the_fifth_reply(tmp_path):
    agent = _read_once(tmp_path, ["a.py", "b.py", "c.py"])
    _run(agent, "Read them again.", [*[_tc("read_file", path=name) for name in ["a.py", "b.py", "c.py", "a.py"]], "Enough."])
    assert len([text for text in _users(agent) if "[loop] Your last 5 replies" in text]) == 1


def test_a_circle_whose_answers_are_lost_each_time_is_stopped_on_its_third_round(tmp_path):
    agent = _read_once(tmp_path, ["a.py", "b.py", "c.py"])
    add = agent._add_user

    def _add_and_lose(content, *said):
        for m in agent._messages:
            if "TEXT_OF_" in str(m.get("content", "")):
                m["content"] = "[older tool output dropped]"
        add(content, *said)

    agent._add_user = _add_and_lose
    result = _run(agent, "Read them again.", [_tc("read_file", path=name) for name in ["a.py", "b.py", "c.py"] * 10])
    assert "circuit breaker: the model repeated essentially the same response" in result and agent.turns < 20


def test_a_note_behind_an_answer_is_not_taken_for_the_answer(tmp_path):
    names = [f"{letter}.py" for letter in "abcdefgh"]
    agent = _read_once(tmp_path, names)
    calls = iter(names)

    def _call(*_args, **_kwargs):
        agent.queue_message("Go on, please.")
        return _tc("read_file", path=name) if (name := next(calls, "")) else "Read again."

    with patch.object(agent, "_call_llm", side_effect=_call):
        agent.run_task("Read them once more.")
        assert agent._drop_old_tool_output(0)
        calls = iter(names)
        assert "circuit breaker" not in agent.run_task("Read them again.")


def test_each_task_may_read_again_what_was_lost(tmp_path):
    names = [f"{letter}.py" for letter in "abcdefgh"]
    agent = _read_once(tmp_path, names)
    for _ in range(3):
        _forget(agent, "dropped")
        assert "circuit breaker" not in _run(agent, "Read them again.", [*[_tc("read_file", path=name) for name in names], "Read again."])


def test_the_same_answer_without_a_call_counts_whatever_is_in_view(tmp_path):
    agent = _agent(tmp_path, *JSON, max_turns=30)
    agent.backend.chat.return_value = '{"summary": "A question.", "open_tasks": []}'
    for _ in range(3):
        _run(agent, "What is this?", ["It is a folder with nothing in it, as far as I can tell."])
        agent.compact()
    assert agent._repeat_response_count == 2


def test_the_tool_streak_breaker_nudges_and_a_changed_method_finishes_the_run(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=20)
    fails = [_tc("edit_file", path="tic_tac_toe.py", old=f"def check_winner{i}(self)",
                 new="def check_winner(self):") for i in range(4)]
    read = _tc("read_file", path="tic_tac_toe.py")
    fixed = _tc("write_file", path="tic_tac_toe.py", content="def f():\n    return 2\n")
    result = _run(agent, TASK, fails + [read, fixed, "Done: the file is written."])
    nudge = [u for u in _users(agent) if "[loop] edit_file has now failed 4 times in a row" in u]
    assert nudge and "read_file" in nudge[0] and "write_file" in nudge[0]
    assert "circuit breaker" not in result
    assert agent.last_run_ok is True


def test_the_tool_streak_breaker_stops_when_the_loop_goes_on(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=20)
    fails = [_tc("edit_file", path="tic_tac_toe.py", old=f"def check_winner{i}(self)",
                 new="def check_winner(self):") for i in range(8)]
    result = _run(agent, TASK, fails)
    assert [u for u in _users(agent) if "[loop] edit_file has now failed 4 times" in u]
    assert "circuit breaker: edit_file failed 5 times in a row, also after a note" in result
    assert agent.turns == 5


def _write_loop_replies(cycles: int) -> list[str]:
    old = "    def check_winner(self, board):"
    diff = f"--- a/tic_tac_toe.py\n+++ b/tic_tac_toe.py\n@@ -1,1 +1,1 @@\n-{old}\n+{old} # x\n"
    replies = []
    for i in range(cycles):
        replies += [
            _tc("edit_file", path="tic_tac_toe.py", old=old + f"  # try {i}", new=old),
            _tc("edit_file", path="notes.txt", old=f"a{2 * i}", new=f"b{2 * i}"),
            _tc("patch_file", path="tic_tac_toe.py", diff=diff),
            _tc("edit_file", path="notes.txt", old=f"a{2 * i + 1}", new=f"b{2 * i + 1}"),
        ]
    return replies


def test_the_write_loop_breaker_sees_failures_with_successes_between(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("\n".join(f"a{i}" for i in range(20)), encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=40)
    result = _run(agent, TASK, _write_loop_replies(5))
    users = _users(agent)
    nudge = [i for i, u in enumerate(users)
             if "[loop] 6 of your last 11 write calls on tic_tac_toe.py" in u]
    assert nudge, users[-2:]
    assert "read tic_tac_toe.py" in users[nudge[0]] and "write_file" in users[nudge[0]]
    # One more failing write after the nudge: the window now holds 12 calls.
    assert "circuit breaker: 6 of the last 12 write calls on tic_tac_toe.py" in result
    # After it: one successful edit of notes.txt, then the failing write that stops.
    assert len(users) - nudge[0] == 3
    assert "also after a note" in result
    assert (tmp_path / "tic_tac_toe.py").read_text() == "def f():\n    return 1\n"


def test_the_write_loop_breaker_stays_quiet_while_the_file_changes(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("\n".join(f"a{i}" for i in range(20)), encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=40)
    replies = [_tc("read_file", path="tic_tac_toe.py")]
    for cycle in _write_loop_replies(4)[::4]:
        replies += [cycle, _tc("write_file", path="tic_tac_toe.py",
                               content=f"def f():\n    return {len(replies)}\n")]
    result = _run(agent, TASK, replies + ["Done."])
    assert not [u for u in _users(agent) if "write calls on tic_tac_toe.py" in u]
    assert "circuit breaker" not in result


def test_in_patch_mode_the_write_loop_reads_the_file_as_the_tools_see_it(tmp_path):
    (tmp_path / "tic_tac_toe.py").write_text("v0\n", encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=40, patch_mode=True)
    replies = []
    for i in range(6):
        replies += [_tc("edit_file", path="tic_tac_toe.py", old=f"nope{i}", new="x"),
                    _tc("edit_file", path="tic_tac_toe.py", old=f"v{i}", new=f"v{i + 1}")]
    _run(agent, TASK, replies + ["Done."])
    assert agent._patch_overlay.current(tmp_path / "tic_tac_toe.py") == "v6\n"
    assert not [u for u in _users(agent) if "write calls on tic_tac_toe.py" in u]


def test_a_repeat_nudge_goes_out_on_the_example_paths_too(tmp_path):
    agent = _agent(tmp_path, *LLAMA, max_turns=10)
    agent._messages = [{"role": "user", "content": TASK}]
    agent._send_example_back(False, "[loop] the nudge")
    assert agent._messages[-1]["content"].endswith("[loop] the nudge")
    st = SimpleNamespace(verify_answer="", faults={}, spoke=False)
    assert agent._handle_no_tool_calls("Same again.", False, st, examples=True,
                                       nudge="[loop] again") == (False, "")
    assert [m["content"] for m in agent._messages[-2:]] == ["Same again.", "[loop] again"]


def test_a_path_loop_nudge_points_at_the_project_root(tmp_path):
    # Run 3 of the Llama model: list_dir on a folder that is not there, again and again.
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    lists = [json.dumps({"name": "list_dir", "parameters": {"path": p}})
             for p in ("proj3/", "proj3", "proj3/.", "proj3/x")]
    _run(agent, TASK, lists + ["I cannot find the folder."])
    nudge = [u for u in _users(agent) if "[loop] list_dir has now failed 4 times" in u]
    assert nudge and 'list the root with list_dir and path "."' in nudge[0]
    assert "check the path with list_dir" not in nudge[0]


def test_rejections_still_stop_at_once(tmp_path):
    agent = _agent(tmp_path, *JSON, max_turns=20)
    agent._reject_run = 4
    agent._global_error_streak = 4
    agent._abort_no_progress = True
    message = agent._check_post_batch_breakers()
    assert message is not None and "you rejected the last 4 actions" in message


def _noticed(agent) -> dict:
    return {c.args[0]: c.args[1] for c in agent._audit.notice.call_args_list}


def test_a_breaker_stop_is_written_to_the_session_log(tmp_path):
    from unittest.mock import MagicMock
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    agent._audit = MagicMock()
    assert agent._breaker_trip("repeat", "[loop] try another way", "[stopped]")[0] is False
    assert "breaker_stop" not in _noticed(agent)
    assert agent._breaker_trip("repeat", "[loop] try another way", "[stopped]") == (True, "[stopped]")
    assert _noticed(agent)["breaker_stop"] == "[stopped]"


def test_a_stop_after_rejections_is_written_to_the_session_log(tmp_path):
    from unittest.mock import MagicMock
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    agent._audit = MagicMock()
    agent._abort_no_progress = True
    agent._reject_run = agent._global_error_streak = 4
    message = agent._check_post_batch_breakers()
    assert "you rejected the last 4" in message
    assert _noticed(agent)["breaker_stop"] == message[:300]


def test_a_plan_mode_refusal_stop_is_written_to_the_session_log(tmp_path):
    from unittest.mock import MagicMock
    agent = _agent(tmp_path, *LLAMA, max_turns=20)
    agent._audit = MagicMock()
    agent._abort_plan_refused = "write_file"
    message = agent._check_post_batch_breakers()
    assert "write_file" in message
    assert _noticed(agent)["breaker_stop"] == message[:300]


def _numbers(name: str, folder) -> None:
    (folder / name).write_text("".join(f"def g{i}():\n    return {i}\n" for i in range(60)), encoding="utf-8")


def _stops(agent) -> str:
    return next((n for n in ("edit_file failed 5 times in a row", "write calls on f0.py", "many tool calls failed in a row")
                 if n in str(agent._messages[-1]["content"])), "")


@pytest.mark.parametrize("edits,asked,stop", [
    # the same change again and again: as before
    ([("f0.py", "    return 900")] * 9, 5, "edit_file failed 5 times in a row"),
    ([("f0.py", f"    return 90{i}") for i in range(9)], 5, "edit_file failed 5 times in a row"),
    # another file, or another text: the limit over all tools, and the one for a file
    ([(f"f{i}.py", "    return 900") for i in range(9)], 7, "many tool calls failed in a row"),
    ([("f0.py", text) for text in (
        "class Alpha(Base):", "import numpy as np", "@property", "raise ValueError('x')", "while True:", "assert False",
        "print(total, end='')", "x = {}", "yield from rows")], 7, "write calls on f0.py"),
])
def test_only_tries_of_the_same_edit_count_as_the_same_failure(tmp_path, edits, asked, stop):
    for i in range(9):
        _numbers(f"f{i}.py", tmp_path)
    agent = _agent(tmp_path, *JSON, max_turns=20)
    _run(agent, TASK, [_tc("edit_file", path=path, old=old, new="x = 1") for path, old in edits])
    assert (agent.turns, _stops(agent)) == (asked, stop)


def test_the_note_before_the_end_holds_the_exact_lines_of_the_file(tmp_path):
    _numbers("f.py", tmp_path)
    agent = _agent(tmp_path, *JSON, max_turns=20)
    _run(agent, TASK, [_tc("edit_file", path="f.py", old="def g30(a):\n  return 30", new="x = 1")] * 4 + ["I stop here."])
    note = next(u for u in _users(agent) if "[loop] edit_file has now failed 4 times" in u).partition("[loop]")[2]
    lines = (tmp_path / "f.py").read_text(encoding="utf-8").split("\n")
    assert "Lines 51 to 90 of f.py exactly as they are now:\n" + "\n".join(lines[50:90]) in note


def test_the_note_has_no_lines_when_nothing_is_like_the_text_and_few_when_they_are_long(tmp_path):
    _numbers("f.py", tmp_path)
    (tmp_path / "long.py").write_text("\n".join(f"v{i} = '{'x' * 900}'" for i in range(40)), encoding="utf-8")
    agent = _agent(tmp_path, *JSON, max_turns=20)
    assert agent._exact_lines("f.py", "#### nothing like it ####") == ""
    assert agent._exact_lines("gone.py", "def g1():") == "" and agent._exact_lines("f.py", "") == ""
    text = str(agent._exact_lines("long.py", f"v20 = '{'x' * 900}'"))
    assert "v20 = " in text and len(text) < 3200 and text.count("\nv") >= 2


def _classes(folder) -> list[str]:
    lines = [f"class C{i}:\n    def __init__(self):\n        self.v = {i}\n" for i in range(40)]
    (folder / "c.py").write_text("FIRST = 1\n" + "\n".join(lines), encoding="utf-8")
    return (folder / "c.py").read_text(encoding="utf-8").split("\n")


def _note(agent) -> str:
    return next(u for u in _users(agent) if "has now failed 4 times" in u).partition("[loop]")[2]


@pytest.mark.parametrize("call", [
    _tc("edit_file", path="c.py", old="    def __init__(self):\n        self.v = 30\n        self.w = 1", new="x"),
    _tc("edit_files", edits=[{"path": "c.py", "old": "FIRST = 1", "new": "FIRST = 2"},
                             {"path": "c.py", "old": "    def __init__(self):\n        self.v = 30\n        self.w = 1", "new": "x"}]),
    _tc("patch_file", path="c.py", diff="--- a/c.py\n+++ b/c.py\n@@ -122,3 +122,3 @@\n     def __init__(self):\n"
                                        "-        self.v = 30\n         self.w = 1\n+        self.v = 3\n"),
], ids=["edit_file", "edit_files", "patch_file"])
def test_the_lines_are_those_of_the_place_with_most_of_the_text(tmp_path, call):
    lines = _classes(tmp_path)
    agent = _agent(tmp_path, *JSON, max_turns=20)
    _run(agent, TASK, [call] * 4 + ["I stop here."])
    shown = _note(agent).partition("exactly as they are now:\n")[2]
    assert "self.v = 30" in shown and "FIRST" not in shown
    assert shown.split("\n")[0] in lines


def test_no_lines_when_the_text_fits_several_places_as_well(tmp_path):
    _classes(tmp_path)
    agent = _agent(tmp_path, *JSON, max_turns=20)
    assert agent._exact_lines("c.py", "    def __init__(self):\n        pass") == ""


def test_failed_writes_in_many_files_with_reads_between_end_too(tmp_path):
    for i in range(20):
        _numbers(f"f{i}.py", tmp_path)
    agent = _agent(tmp_path, *JSON, max_turns=60)
    replies = [_tc(name, path=f"f{i}.py", **rest) for i in range(20)
               for name, rest in (("read_file", {}), ("edit_file", {"old": f"    return {900 + i}", "new": "x = 1"}))]
    result = _run(agent, TASK, replies)
    assert "circuit breaker: edit_file failed 9 times in a row" in result
    assert agent.turns == 18
