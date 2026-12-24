# SPDX-License-Identifier: AGPL-3.0-or-later
"""A question names the step it is about, so the page can put its answer into that
step's line; a question asked inside another call names none."""

import threading
import time

import pytest

from localm.plugins.coder.agent.constants import HOOK_RUN_TOOL
from localm.plugins.coder.agent.execution import step_of
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


@pytest.fixture
def session(tmp_path):
    one = CoderSession(tmp_path, _Stub(), auto_verify=False)
    yield one
    one.close()


def _call(name, **args):
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


def _answered(session, work):
    """Run *work* in a thread, say yes to the question it asks and return that
    question's event."""
    thread = threading.Thread(target=work)
    thread.start()
    deadline = time.monotonic() + 30
    asked = []
    while not asked and time.monotonic() < deadline:
        asked = [e for e in session.history if e["type"] == "confirm_request"]
        time.sleep(0.01)
    assert asked and session.answer_confirm(asked[0]["confirm_id"], True)
    thread.join(30)
    assert not thread.is_alive()
    return asked[0]


def test_the_question_about_a_call_names_its_step(session, tmp_path):
    asked = _answered(session, lambda: session.agent._execute_tools(
        [_call("write_file", path="n.txt", content="x\n")], interactive=False))
    [told] = [e for e in session.history if e["type"] == "tool_call"]
    assert asked["call_id"] == told["call_id"] and asked["call_id"]
    assert (tmp_path / "n.txt").exists()


@pytest.mark.parametrize("name, agent", [(HOOK_RUN_TOOL, None), ("run_shell", "kid")])
def test_a_question_asked_inside_another_call_names_no_step(session, name, agent):
    def work():
        with step_of(_call("write_file", path="a")):
            session._confirm(_call(name, command="x"), agent=agent)

    assert _answered(session, work)["call_id"] is None


def test_the_command_of_a_hook_is_asked_about_whole(session, monkeypatch):
    from types import SimpleNamespace
    command = "echo " + "x" * 5000
    spec = SimpleNamespace(label="pre_tool_use",
                           command_text=lambda limit=120: command if limit is None else command[:limit])
    monkeypatch.setattr(session.agent, "_hook_run_gate", lambda: "ask")
    permit = session.agent._hook_permit(False)
    asked = _answered(session, lambda: permit(spec))
    assert asked["args"]["command"] == command
