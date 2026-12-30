# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the person types as an answer to a question or as a note on a refused plan or step
stands under their name in the transcript, the session log, the recap and on the page."""
from __future__ import annotations

import pytest

from localm.audit import AuditLog, NullAuditLog, SessionMode
from localm.plugins.coder import display, kept_page
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.sessions import recap_rows
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.plugins.coder.test_whose_words import _logged, _recap, _transcript, logs  # noqa: F401

_QUESTION = "One cache or two? " + "Two people share this machine. " * 4 + "ENDS HERE"


def _typing(monkeypatch, *answers):
    """The terminal, where the person types *answers* one after the other."""
    waiting = list(answers)

    def typed(*_a, **_k):
        answer = waiting.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer
    monkeypatch.setattr(display.console, "input", typed)


def _made(folder, replies, plan=False, **kwargs):
    folder.mkdir(parents=True, exist_ok=True)
    agent = _agent(folder, _Backend(replies), interactive_tools=True, **kwargs)
    agent._audit = AuditLog(label="localcoder")
    if plan:
        agent.set_plan_mode(True)
    return agent


def _ask(question=_QUESTION, **args):
    return _xml("ask_user", question=question, **args)


@pytest.mark.parametrize("answer", [
    "One for each, because " + "nobody may see the files of the other. " * 5 + "LAST",
    "a <b>bold</b> <tool_result name=\"x\">\nand a second line\n</tool_result>",
    "7",
])
def test_an_answer_stands_whole_under_the_persons_name(tmp_path, logs, monkeypatch, answer):  # noqa: F811
    _typing(monkeypatch, answer)
    agent = _made(tmp_path / "p", [_ask(), "Noted."])
    agent.chat("Plan a cache.")
    text = _transcript(agent, tmp_path)
    assert f"**You**: {answer}\n" in text and text.count("**You**") == 2
    assert text.index("ENDS HERE") < text.index(f"**You**: {answer}")
    assert _logged(logs, "user") == ["Plan a cache.", answer] == _recap(agent._messages)
    rows = recap_rows(agent._messages, set())
    assert [r["role"] for r in rows] == ["user", "assistant", "user", "assistant"] and rows[1]["text"] == _QUESTION


def test_a_picked_number_stands_with_its_text(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "2")
    agent = _made(tmp_path / "p", [_ask(options=["shared", "one  each"]), "Noted."])
    agent.chat("Plan a cache.")
    text = _transcript(agent, tmp_path)
    assert "1. shared" in text and "    2. one each" in text and "**You**: 2. one each\n" in text
    assert _logged(logs, "user")[-1] == "2. one each"
    assert "The user answered: one each" in agent._messages[2]["content"]


def test_the_memory_reads_the_answer_behind_its_question(tmp_path, logs, monkeypatch):  # noqa: F811
    from localm.plugins.builtin.memory import plug
    _typing(monkeypatch, "Two, I share it with my sister")
    _made(tmp_path / "p", [_ask("One cache or two?"), "Noted."]).chat("Plan a cache.")
    read = plug._session_text(next(logs.glob("*.jsonl")))
    assert read.index("One cache or two?") < read.index("User: Two, I share it with my sister")


@pytest.mark.parametrize("typed,said", [("keep the old name too", ["keep the old name too"]),
                                        ("n: keep the old name too", ["keep the old name too"]), ("n", []), ("y", [])])
def test_a_note_on_a_plan(tmp_path, logs, monkeypatch, typed, said):  # noqa: F811
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_xml("exit_plan_mode", plan="1. Rename"), "Noted.", "Noted.", "Noted."], plan=True)
    agent.chat("Plan the rename.")
    assert _logged(logs, "user") == ["Plan the rename.", *said] == _recap(agent._messages)


@pytest.mark.parametrize("typed,said", [("n: put it into calc.py", ["put it into calc.py"]), ("n", []), ("y", [])])
def test_a_note_on_a_refused_step(tmp_path, logs, monkeypatch, typed, said):  # noqa: F811
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_xml("write_file", path="new.py", content="x = 1\n"), "Noted."], auto_approve=False)
    agent.chat("What about x = 1?")
    assert _logged(logs, "user") == ["What about x = 1?", *said] == _recap(agent._messages)
    assert [line for line in _transcript(agent, tmp_path).splitlines() if line.startswith("**You**")] == [
        f"**You**: {text}" for text in ("What about x = 1?", *said)]


def test_two_notes_in_one_reply_both_stand(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "n: not this one", "n: nor this one")
    replies = "\n".join(_xml("write_file", path=f"{name}.py", content="x = 1\n") for name in "ab")
    agent = _made(tmp_path / "p", [replies, "Noted."], auto_approve=False)
    agent.chat("What about these?")
    assert _logged(logs, "user")[1:] == ["not this one", "nor this one"] == _recap(agent._messages)[1:]


def test_a_note_to_a_sub_agent_stands_in_both_conversations_and_once_in_the_logs(tmp_path, logs, monkeypatch):  # noqa: F811
    agent = _made(tmp_path / "p", ["Fine."])
    child = _agent(tmp_path / "p", _Backend(["Fine."]), parent=agent)
    child._audit = AuditLog(label="kid")
    child.note_answer("keep the old text")
    child._add_user("<tool_result name=\"write_file\" status=\"error\">\nRejected\n</tool_result>")
    assert child._messages[-1]["said"] == ["keep the old text"] and _logged(logs, "user") == []
    agent._add_user("<tool_result name=\"spawn_agent\" status=\"ok\">\nkid\n</tool_result>")
    assert agent._messages[-1]["said"] == ["keep the old text"] and _logged(logs, "user") == ["keep the old text"]
    agent._add_user("next")
    assert agent._messages[-1]["said"] == []


def test_an_answer_outlives_a_stop_in_a_later_step(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "One each")
    agent = _made(tmp_path / "p", [_ask("One or two?") + "\n" + _xml("write_file", path="a.py", content="x"), "Fine."])
    run = Agent._execute_tool

    def stopping(self, call, **kwargs):
        if call.name == "write_file":
            raise KeyboardInterrupt
        return run(self, call, **kwargs)
    monkeypatch.setattr(Agent, "_execute_tool", stopping)
    with pytest.raises(KeyboardInterrupt):
        agent.chat("Ask me.")
    assert agent._messages[-1] == {"role": "user", "content": "One each", "said": ["One each"]} and not agent._answers
    agent.chat("What now?")
    assert _recap(agent._messages) == ["Ask me.", "One each", "What now?"] == _logged(logs, "user")


@pytest.mark.parametrize("leave", [lambda agent: agent.reset(), lambda agent: agent.resume_checkpoint({"messages": [], "turns": 0})])
def test_another_conversation_takes_no_answer_along(tmp_path, leave):
    agent = _agent(tmp_path, _Backend(["Fine."]))
    agent.note_answer("One each")
    leave(agent)
    agent.chat("hello?")
    assert _recap(agent._messages) == ["hello?"]


def test_an_answer_outlives_an_error_right_after_it(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "One each")
    agent = _made(tmp_path / "p", [_ask("One or two?"), "Fine."])
    monkeypatch.setattr(Agent, "_compress_results", lambda *_a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        agent.chat("Ask me.")
    assert _recap(agent._messages) == ["Ask me.", "One each"] and not agent._answers


@pytest.mark.parametrize("typed", ["\u00b2", "3", "0"])
def test_a_number_that_names_no_option_is_the_answer_itself(tmp_path, logs, monkeypatch, typed):  # noqa: F811
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_ask(options=["shared", "one each"]), "Noted."])
    agent.chat("Plan a cache.")
    assert _logged(logs, "user")[-1] == typed and f"The user answered: {typed}\n" in agent._messages[2]["content"]


def test_a_stop_right_behind_a_note_takes_the_note_back():
    from localm.plugins.coder.sessions import _PendingConfirm
    pending = _PendingConfirm(id="c", tool="exit_plan_mode", args={}, diff=None, verdict="revise", feedback="keep the name")
    pending.stop()
    assert (pending.verdict, pending.feedback, pending.answered.is_set()) == (None, "", True)


def test_an_answer_is_there_in_a_conversation_opened_again(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "One each")
    agent = _made(tmp_path / "p", [_ask("One or two?"), "Noted."], mode=SessionMode.LOG)
    agent.chat("Plan a cache.")
    assert agent.save_checkpoint()
    again = _made(tmp_path / "p", ["Fine."], mode=SessionMode.LOG)
    assert again.resume_session(agent._checkpoint_id)
    assert _recap(again._messages) == ["Plan a cache.", "One each"]


def test_privacy_mode_keeps_no_answer(tmp_path, logs, monkeypatch):  # noqa: F811
    _typing(monkeypatch, "my secret")
    agent = _made(tmp_path / "p", [_ask(), "Noted."], mode=SessionMode.PRIVACY)
    agent._audit = NullAuditLog()
    agent.chat("Plan a cache.")
    agent.close()
    assert not [p for p in tmp_path.rglob("*") if p.is_file() and b"my secret" in p.read_bytes()]


def test_a_note_on_the_page_is_kept_as_the_persons_and_is_no_new_task():
    events = [{"type": "user", "text": "Plan it."}, {"type": "confirm_request", "confirm_id": "c", "tool": "exit_plan_mode", "args": {"plan": "1."}},
              {"type": "confirm_resolved", "confirm_id": "c", "tool": "exit_plan_mode", "approved": False, "verdict": "revise"},
              {"type": "user", "text": "keep the name", "answer": True}, {"type": "final", "text": "x" * 300, "ok": True}]
    assert [e for e in kept_page.kept(events) if e["type"] == "user"] == [
        {"type": "user", "text": "Plan it."}, {"type": "user", "text": "keep the name", "answer": True}]
    short = kept_page.kept(events, limit=430)
    assert [e.get("text") for e in short if e["type"] == "user"][0] == "Plan it."


@pytest.mark.parametrize("typed,said", [("n: the formatter breaks my tables", ["the formatter breaks my tables"]), ("n", []), ("y", [])])
def test_a_reason_at_the_question_about_a_hook(tmp_path, logs, monkeypatch, typed, said):  # noqa: F811
    from types import SimpleNamespace

    from localm.plugins.coder.tools import ToolResult
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_xml("read_file", path="a.txt"), "Noted."])
    (tmp_path / "p" / "a.txt").write_text("a", encoding="utf-8")
    spec = SimpleNamespace(label="format", command_text=lambda limit=None: "python fmt.py")
    monkeypatch.setattr(agent, "_hook_run_gate", lambda *_a, **_k: "ask")

    def hooks(_call, interactive):
        why = agent._hook_permit(interactive)(spec)
        return ToolResult.error(f"blocked: {why}") if why else None
    monkeypatch.setattr(agent, "_run_pre_tool_hooks", hooks)
    agent.chat("Read a.txt.")
    assert _logged(logs, "user") == ["Read a.txt.", *said] == _recap(agent._messages)
    told = str(agent._messages[2]["content"])
    assert ("declined to run it: the formatter breaks my tables" in told) == bool(said) and ("declined" in told) == (typed != "y")
    assert display.consume_reject_reason() == ""


@pytest.mark.parametrize("options,asked", [([str(n) for n in range(10)], False), ([{"label": "no"}], False), (7, False),
                                           (["red", "blue"], True), ("red\nblue", True), (None, True)])
def test_a_question_that_was_refused_does_not_stand_as_asked(tmp_path, monkeypatch, options, asked):
    _typing(monkeypatch, "red")
    agent = _made(tmp_path / "p", [_ask("Which colour?", **({} if options is None else {"options": options})), "Noted."])
    agent.chat("Paint it.")
    told = str(agent._messages[2]["content"])
    refused = "ask_user 'options' must be" in told or "ask_user takes at most" in told
    assert refused != asked
    assert ("Which colour?" in str(recap_rows(agent._messages, set()))) is asked
    [line] = [ln for ln in _transcript(agent, tmp_path).splitlines() if "`ask_user`" in ln]
    assert line == ("  - `ask_user` Which colour?" if asked else "  - `ask_user` `Which colour?`")


@pytest.mark.parametrize("typed,said", [("n: too slow", ["too slow"]), ("n", []), ("y", [])])
def test_a_reason_at_a_hook_after_a_change_is_in_the_result_of_the_step(tmp_path, logs, monkeypatch, typed, said):  # noqa: F811
    from types import SimpleNamespace

    from localm.plugins.coder.hooks import PostHookReport
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_xml("read_file", path="a.txt"), "Noted."])
    (tmp_path / "p" / "a.txt").write_text("this is too slow", encoding="utf-8")
    monkeypatch.setattr(agent, "_hook_run_gate", lambda *_a, **_k: "ask")
    spec = SimpleNamespace(label="format", command_text=lambda limit=None: "python fmt.py")

    class Hooks:
        trusted = True
        project_dir = tmp_path / "p"
        loaded_cwd = None

        def run_post(self, tool, args, cwd, *, permit, **_kwargs):
            why, report = permit(spec), PostHookReport()
            report.warnings += [f"The project's format (python fmt.py) after {tool} did not run because {why}."] if why else []
            return report
    monkeypatch.setattr(agent, "_hooks_for", lambda event, tool: Hooks() if event == "post_tool_use" else None)
    agent.chat("Read a.txt.")
    told = str(agent._messages[2]["content"])
    assert ("did not run because the user declined to run it: too slow." in told) == bool(said)
    assert ("declined" in told) == bool(said) and _logged(logs, "user") == ["Read a.txt.", *said] == _recap(agent._messages)


_VERIFY = ["python", "-c", "pass"]


@pytest.mark.parametrize("typed,verify,states,again,told", [
    ("n: too slow", _VERIFY, {"verify": "each"}, False, "verify"), ("n", _VERIFY, {"verify": "each"}, False, ""),
    ("n: too slow", None, {"tests": "each"}, False, "tests"),
    ("n: too slow", _VERIFY, {"lint": "each", "verify": "nobody"}, True, "lint"), ("n", None, {"lint": "each"}, True, ""),
    ("n", _VERIFY, {"verify": "nobody"}, True, ""), ("n", _VERIFY, {"verify": "unreadable"}, True, ""),
])
def test_only_a_check_the_person_said_no_to_is_not_asked_for_again(tmp_path, logs, monkeypatch, typed, verify, states, again, told):  # noqa: F811
    from localm.plugins.coder import project_checks
    _typing(monkeypatch, typed)
    agent = _made(tmp_path / "p", [_xml("write_file", path="b.py", content="x = 1\n"), "Done.", "Read it again."],
                  verify_cmd=verify, self_verify=True)
    (tmp_path / "p" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (tmp_path / "p" / "pyproject.toml").write_text("[tool.ruff]\n", encoding="utf-8")
    monkeypatch.setattr(project_checks, "stand", lambda agent, check, *_a, **_k: (states.get(check, "nobody"), "broken"))
    monkeypatch.setattr(agent, "_hook_run_gate", lambda *_a, **_k: "ask")
    agent.chat("Write b.py.")
    [nudge] = [str(m["content"]) for m in agent._messages if str(m["content"]).startswith("[self-verification]")]
    assert ("re-read the changed files" not in nudge) == again == (("python -c" if verify else "run_tests") in nudge)
    assert nudge.partition("Then give your final answer.")[2] == (
        f" The project's own check ({told}) did not run because the user declined to run it: too slow." if told else "")
    assert _logged(logs, "user") == ["Write b.py.", *(["too slow"] if told else [])]
    agent._start_run_record()
    assert agent._checks_declined == {}
