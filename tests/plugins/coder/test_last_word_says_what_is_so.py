# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a coder run says at its end holds: an explanation given in words is finished
work and an order answered in words is not, a check that gave no answer is no failure,
and a file whose write_file was cut off is described by what is on disk. The real
Agent runs every case; only the model's replies are written here."""

from __future__ import annotations

import json
import sys
import threading
import time
from unittest.mock import patch

import pytest

from localm.audit import SessionMode
from localm.plugins.coder import verify
from localm.plugins.coder.agent.loop import demands_action, orders_a_tool

PY = f'"{sys.executable}"'
HANGS = f'{PY} -c "import time; time.sleep(60)"'
RUNS_CALC = f"{PY} calc.py"


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def make(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")

    def _make(mode=SessionMode.PRIVACY, **kwargs):
        from localm.plugins.coder.agent import Agent
        project = tmp_path / "project"
        project.mkdir()
        (project / "calc.py").write_text("x = 1\n", encoding="utf-8")
        agent = Agent(_StubBackend(), cwd=project, mode=mode, auto_approve=True,
                      self_verify=False, **kwargs)
        agent.can_force_tool_calls = lambda: False
        agent.on_event = lambda *_a, **_k: None
        return agent
    return _make


def _call(name: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "args": args}) + "\n</tool_call>\n"


READ = _call("read_file", path="calc.py")


def _edit(old: str, new: str) -> str:
    return _call("edit_file", path="calc.py", old=old, new=new)


class _Replies:
    """The model: each reply in turn, as text or ``(text, finish reason)``, then *last*."""

    def __init__(self, agent, replies, last="Done."):
        self.agent, self.replies, self.last, self.made = agent, iter(replies), last, 0

    def __call__(self, *_args, **_kwargs):
        self.made += 1
        reply = next(self.replies, self.last)
        text, self.agent._reply_finish = reply if isinstance(reply, tuple) else (reply, "stop")
        return text


def _run(agent, task: str, replies, last="Done.") -> tuple[str, int]:
    """The answer of *agent* to *task* and how many replies it took."""
    model = _Replies(agent, replies, last)
    with patch.object(agent, "_call_llm", side_effect=model):
        return agent.run_task(task), model.made


def _told(agent, words: str) -> list[str]:
    return [m["content"] for m in agent._messages
            if m["role"] == "user" and words in str(m["content"])]


# ---------------------------------------------------------------------------
#  A tool is owed only where the request orders one
# ---------------------------------------------------------------------------

EXPLAIN = [
    "Summarise what grep does.",
    "Show me an example of a run configuration.",
    "Describe how to run the tests.",
    "Summarize how I run this project.",
    "Show me how read_file handles long files.",
    "Show me how to execute a script in bash",
    "List the ways to run a Flask app",
    "Describe the difference between grep and search_files.",
    'Translate "run" into German.',
    "Translate 'run' into German.",
    "Describe the difference between 'run' and 'execute'.",
    "Show me how to do it: how to run it",
    "Show the syntax to execute a query in SQL.",
    "Show me, for example, how to run it.",
    "Can you summarise what grep does?",
]

ORDERS = [
    "run python tests.py", "Run the tests.", "Please run the tests", "Can you execute main.py?",
    "Fix calc.py and run the tests.", "grep for TODO", "Use grep to find TODO.",
    "List the files, then execute main.py", "Rerun it", "Open a.py and re-run it",
    "Go ahead and run it", "Use the list_dir tool.", "I want you to run the suite",
    "Read a.py. After that run it.", "Show me the output of git_status",
    "Show me what git_status says", "Show me what happens when you run main.py",
    "Describe what you see when you run the server",
    "Show me the version python prints when you run python -V",
    "Show me how many tests pass when you run pytest", "Summarise git_status",
    "Summarise the README and grep for TODO", "Check it by running the tests",
    "Try running it", "Start by running the tests",
    "Summarise the errors from running the linter",
    "Please show me how the tests look when you run them",
    "Show me the output of the tests, run them first",
    "List the ways to run it and run the fastest",
    "Show the command to run the tests and run it",
    "Show me an example run of the program", "Print how long main.py takes to run",
    "Summarise the difference between the two runs you execute now",
    "Show how the page looks: run the server",
    "Give me the syntax error you get, run python a.py",
    "List the commands run in the last build",
    "Give me an example of the output; run it",
    "Show the way run.py works by executing it",
    "Print the example and try running it",
    "Show me how grep does on this folder",
    "Use 'grep' to find the TODO markers", "Please use 'run_tests' now",
    "Fix the bug and 'run' the tests", "Use grep's -r flag to find TODO",
    "Describe how to run the tests, then git_status",
    "Summarise what grep does and then list_dir",
    "Show me how to run the tests - go ahead", "Show me how to run the tests; do it",
    "Show me how to run it with the output you get", "Show me how often I run the tests",
    "Show me how to run the tests by running them",
]


@pytest.mark.parametrize("request_text", EXPLAIN)
@pytest.mark.parametrize("second", ["It works like this.", "[no tool needed] It works like this."])
def test_an_explanation_given_in_words_is_finished(make, request_text, second):
    assert demands_action(request_text)
    agent = make()
    answer, made = _run(agent, request_text, ["It works like this.", second], last=second)
    assert agent.last_run_ok is True, answer
    assert "It works like this." in answer and "[not finished" not in answer
    assert "[no tool needed]" not in answer
    assert made == 2


@pytest.mark.parametrize("request_text", ORDERS)
def test_an_order_answered_in_words_is_not_finished(make, request_text):
    assert demands_action(request_text)
    agent = make()
    answer, _made = _run(agent, request_text, ["Here you are."],
                         last="[no tool needed] Here you are.")
    assert agent.last_run_ok is False, answer
    assert "tool use not achieved" in answer


@pytest.mark.parametrize("text", ["." * 200_000, "and " * 50_000, "how to run " * 20_000,
                                  "how to run the " * 20_000, "re-" * 70_000 + "run", '"' * 200_000])
def test_reading_a_long_request_stays_fast(text):
    start = time.perf_counter()
    orders_a_tool(text, {"grep"})
    assert time.perf_counter() - start < 1


# ---------------------------------------------------------------------------
#  A check that gave no answer
# ---------------------------------------------------------------------------

@pytest.fixture
def checks(monkeypatch):
    """The checks that were run, with two seconds of silence instead of ten minutes."""
    monkeypatch.setattr(verify, "CHECK_IDLE_TIMEOUT_S", 2)
    ran, real = [], verify.run_verify

    def _counted(command, *args, **kwargs):
        ran.append(command)
        return real(command, *args, **kwargs)
    monkeypatch.setattr(verify, "run_verify", _counted)
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify", _counted)
    return ran


def test_a_check_gets_ten_minutes_of_silence():
    assert verify.CHECK_IDLE_TIMEOUT_S == 600
    assert verify.STOPPED == "stopped after 600 s without output"


def test_a_check_that_hangs_is_no_failure_and_the_model_is_told_so_once(make, checks):
    agent = make(verify_cmd=HANGS)
    answer, _made = _run(agent, "Set x to 2 in calc.py",
                         [READ, _edit("x = 1", "x = 2"), "x is 2.", "x is 2."])
    assert (agent.cwd / "calc.py").read_text(encoding="utf-8") == "x = 2\n"
    assert len(checks) == 1
    told = _told(agent, "[check]")
    assert len(told) == 1 and "is no failure" in told[0]
    assert not _told(agent, "Diagnose the real cause")
    assert f'[not finished: your check "{HANGS}" did not finish: {verify.STOPPED}]' in answer
    assert agent.last_run_ok is False and agent.last_verify_state == "inconclusive"


def test_a_check_that_hangs_again_after_a_change_ends_the_run(make, checks):
    agent = make(verify_cmd=HANGS)
    _run(agent, "Set x to 2 in calc.py",
         [READ, _edit("x = 1", "x = 2"), "Done.", _edit("x = 2", "x = 3"), "Done.",
          _edit("x = 3", "x = 4"), "Done."])
    assert len(checks) == 2 and len(_told(agent, "[check]")) == 1
    assert (agent.cwd / "calc.py").read_text(encoding="utf-8") == "x = 3\n"


def test_a_hang_the_change_made_is_corrected_and_checked_again(make, checks):
    hang = "import time; time.sleep(60)"
    agent = make(verify_cmd=RUNS_CALC)
    answer, _made = _run(agent, "Set x to 2 in calc.py",
                         [READ, _edit("x = 1", hang), "Done.", _edit(hang, "x = 2"), "Corrected."])
    assert len(checks) == 2
    assert agent.last_run_ok is True and agent.last_verify_state == "passed"
    assert "did not finish" not in answer


def test_a_test_command_that_hangs_says_that_the_tests_did_not_finish(make, checks):
    agent = make(verify_cmd=f"{PY} -m unittest test_slow")
    (agent.cwd / "test_slow.py").write_text(
        "import time, unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n"
        "        time.sleep(60)\n", encoding="utf-8")
    answer, _made = _run(agent, "Set x to 2 in calc.py", [READ, _edit("x = 1", "x = 2"), "Done."])
    assert "[the tests did not finish: stopped after 2 s without output]" in answer
    assert "[tests fail" not in answer and agent.last_run_ok is False
    assert not _told(agent, "Diagnose the real cause")


def test_a_check_that_goes_on_printing_is_not_ended(make, checks):
    outcome = verify.run_verify([sys.executable, "-c", (
        "import time\nfor _ in range(8): print(1, flush=True); time.sleep(0.5)")], make().cwd)
    assert outcome[0] == 0 and not verify.stopped(outcome)


@pytest.mark.parametrize("command", [
    f'{PY} -c "raise SystemExit(124)"', f"{PY} -m unittest test_quits"])
def test_a_program_that_ends_with_124_itself_is_a_failure(make, checks, command):
    agent = make(verify_cmd=command, verify_max_retries=1)
    (agent.cwd / "test_quits.py").write_text(
        "import os\nprint('gone', flush=True)\nos._exit(124)\n", encoding="utf-8")
    answer, _made = _run(agent, "Set x to 2 in calc.py", [READ, _edit("x = 1", "x = 2"), "Done."])
    assert _told(agent, "failed with exit code 124") and not _told(agent, "[check]")
    assert agent.last_verify_state == "failed" and "did not finish" not in answer


def test_stop_ends_a_running_check_and_the_run_is_stopped(make, monkeypatch):
    agent = make(verify_cmd=HANGS)
    real, stopped_at = verify.run_verify, []

    def _stop():
        stopped_at.append(time.monotonic())
        agent.request_stop()

    def _then_stop(*args, **kwargs):
        threading.Timer(1.0, _stop).start()
        return real(*args, **kwargs)
    monkeypatch.setattr(verify, "run_verify", _then_stop)
    _run(agent, "Set x to 2 in calc.py", [READ, _edit("x = 1", "x = 2"), "Done."])
    assert time.monotonic() - stopped_at[0] < 20
    assert agent._run_end.end == "stopped" and agent.last_run_ok is False


def _goal(agent, command: str, replies, rounds: int = 5):
    from localm.plugins.coder.cli.goal import _run_goal_loop
    with patch.object(agent, "_call_llm", side_effect=_Replies(agent, replies)):
        return _run_goal_loop(agent, "Set x to 2", command, rounds, agent.cwd)


def test_until_with_a_command_that_hangs_ends_after_the_second_time(make, checks):
    agent = make()
    met, answer = _goal(agent, HANGS, [
        READ, _edit("x = 1", "x = 2"), "Done.", _edit("x = 2", "x = 3"), "Done.",
        _edit("x = 3", "x = 4"), "Done."])
    assert met is False and len(checks) == 2
    assert (agent.cwd / "calc.py").read_text(encoding="utf-8") == "x = 3\n"
    assert f"did not finish: {verify.STOPPED}]" in answer and agent.last_run_ok is False
    assert len(_told(agent, "[check]")) == 1 and not _told(agent, "Diagnose the real cause")


def test_until_does_not_repeat_a_check_that_hung_when_nothing_changed(make, checks):
    agent = make()
    met, answer = _goal(agent, HANGS, [READ, _edit("x = 1", "x = 2"), "Done.", "I change nothing."])
    assert met is False and len(checks) == 1
    assert "I change nothing." in answer and "did not finish" in answer


def test_until_with_one_round_ends_at_the_first_hang(make, checks):
    met, answer = _goal(make(), HANGS, [READ, _edit("x = 1", "x = 2"), "Done."], rounds=1)
    assert met is False and len(checks) == 1 and "did not finish" in answer


def test_until_goes_on_when_the_hang_was_corrected(make, checks):
    hang = "import time; time.sleep(60)"
    met, _answer = _goal(make(), RUNS_CALC, [
        READ, _edit("x = 1", hang), "Done.", _edit(hang, "x = 2"), "Corrected."])
    assert met is True and len(checks) == 2


# ---------------------------------------------------------------------------
#  A file whose write_file was cut off
# ---------------------------------------------------------------------------

CUT = ('<tool_call>\n{"name": "write_file", "args": {"path": "big.py", '
       '"content": "x = 1\\ny = 2\\nz', "length")
KEPT = "x = 1\ny = 2\n"


def _by_command(tmp_path, text: str, newline: str = "\n") -> str:
    """A shell command that writes *text* to big.py."""
    script = tmp_path / "write_big.py"
    script.write_text(f"open('big.py', 'wb').write({text.replace(chr(10), newline).encode()!r})\n",
                      encoding="utf-8")
    return _call("run_shell", command=f'{PY} "{script}"')


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_file_written_whole_another_way_is_not_called_not_written(make, tmp_path, newline):
    agent = make()
    answer, _made = _run(agent, "write big.py", [CUT, _by_command(tmp_path, KEPT + "z = 3\n", newline)])
    assert (agent.cwd / "big.py").exists()
    assert "write_file was cut off" not in answer
    assert not agent.__dict__.get("_kept_writes")


@pytest.mark.parametrize("text, said", [
    (KEPT, "big.py holds only the lines from before the cut"),
    ("x = 1\n", "big.py was written another way after its write_file was cut off"),
    ("print(9)\n", "big.py was written another way after its write_file was cut off"),
])
def test_what_else_is_in_the_file_is_said(make, tmp_path, text, said):
    answer, _made = _run(make(), "write big.py", [CUT, _by_command(tmp_path, text)])
    assert said in answer and "is NOT written" not in answer


def test_a_file_that_is_not_there_is_said_to_be_missing(make):
    answer, _made = _run(make(), "write big.py", [
        CUT, _call("write_file", path="a.py", content=KEPT),
        _call("write_file", path="b.py", content="z = 3\n")])
    assert "big.py does not exist: its write_file was cut off" in answer


def test_an_old_file_nobody_touched_is_not_written(make):
    agent = make()
    (agent.cwd / "big.py").write_text("old = 1\n", encoding="utf-8")
    answer, _made = _run(agent, "rewrite big.py", [CUT, _call("write_file", path="a.py", content="a = 1\n")])
    assert "big.py is NOT written: its write_file was cut off" in answer


def test_an_old_file_that_begins_the_same_is_not_taken_for_the_new_one(make, tmp_path):
    agent = make()
    (agent.cwd / "big.py").write_text(KEPT + "old = 1\n", encoding="utf-8")
    answer, _made = _run(agent, "rewrite big.py", [CUT, _by_command(tmp_path, KEPT + "old = 2\n")])
    assert "was not compared with what the cut call held" in answer
    assert agent._kept_writes


def test_a_file_outside_the_project_is_not_judged(make, tmp_path):
    outside = (tmp_path / "big.py").as_posix()
    cut = (CUT[0].replace("big.py", outside), "length")
    answer, _made = _run(make(), "write it", [cut, _call("write_file", path="a.py", content="a = 1\n")])
    assert "is outside the project folder and was not looked at" in answer


@pytest.mark.parametrize("mode, on_disk", [(SessionMode.PRIVACY, False), (SessionMode.LOG, True)])
def test_a_private_session_leaves_no_kept_lines_on_disk(make, tmp_path, mode, on_disk):
    """The setting records everything; the session's own mode decides."""
    (tmp_path / "home" / "config.json").write_text('{"mode": "full"}', encoding="utf-8")
    answer, _made = _run(make(mode=mode), "write big.py", [CUT])
    kept = [p for p in (tmp_path / "home").rglob("*") if p.is_file() and p.name.endswith("big.py")]
    assert bool(kept) is on_disk
    assert ("kept in this session's memory only" in answer) is not on_disk
