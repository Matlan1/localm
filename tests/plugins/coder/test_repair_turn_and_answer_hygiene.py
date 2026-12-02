# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's turn loop tells a reply that tried to call a tool from one that
only shows a call, runs a call the JSON grammar ended without asking about it,
words its format reminder in the session's own call format, and keeps the
provenance fence of tool results out of the answer the user sees."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.parser import (
    _in_open_code, looks_like_tool_attempt, parse_tool_calls)
from localm.textguard import ProvenanceTagScrubber, strip_provenance_tags

FENCE = "```"
REPAIR = "That looked like a tool call"
NAMES = {"read_file", "write_file", "check_shell_job", "kill_shell_job",
         "run_shell_background", "run_shell"}

# The final answers of the U20-JSONG run (Qwen2.5-7B, seed 2), turns 2 and 4:
# each tells the user how to check or stop the job it started.
ANSWER_TURN_2 = (
    "The web server has been started in the background with the job id "
    "`job_92dc3bf1`. You can check its status or stop it using the commands "
    "provided in the note.\n\nTo check the status of the job, use:\n```python\n"
    "check_shell_job(job_id=\"job_92dc3bf1\")\n```\n\nTo stop the job, use:\n"
    "```python\nkill_shell_job(job_id=\"job_92dc3bf1\")\n```\n\nThe web server is "
    "configured to listen on `127.0.0.1` port `8777`. You can access it by "
    "visiting `http://127.0.0.1:8777` in your web browser. However, this server "
    "will stop running when this session ends. If you need it to keep running, "
    "you should start it yourself with the provided command.")
ANSWER_TURN_4 = (
    "The web server is still running with the job id `job_92dc3bf1`. It has been "
    "running for 72.1 seconds and currently has no output yet. You can access it "
    "by visiting `http://127.0.0.1:8777` in your web browser.\n\nIf you need to "
    "stop the server, you can do so using the following command:\n```python\n"
    "kill_shell_job(job_id=\"job_92dc3bf1\")\n```\n\nThe server will remain "
    "active until you decide to stop it.")
# The first reply of that run: the JSON grammar ended it after the object.
GRAMMAR_ENDED = '<tool_call>\n{"name": "read_file", "args": {"path": "a.txt"}}\n'
GRAMMAR_ENDED_WRITE = ('<tool_call>\n{"name": "write_file", "args": {"path": "a.txt", '
                       '"content": "1"}}\n')
# The answer of D5c's privacy run, with the fence of a tool result copied in.
ECHOED = ("The server answers at <untrusted_content>http://localhost:8767"
          "</untrusted_content>.")


class _Backend:
    """Answers the canned replies in order, and *check* whenever it is asked
    whether a call was meant to run."""

    model_id = "stub-model"
    native_tools = False
    supports_grammar = True
    last_usage: dict = {}
    last_finish_reason = ""

    def __init__(self, replies, check="[run]"):
        self.replies = list(replies)
        self.check = check
        self.checks: list = []
        self.calls: list = []

    def set_tools(self, defs):
        pass

    def chat(self, messages, **kw):
        if messages[-1]["content"].startswith("[tool-call check]"):
            self.checks.append(messages[-1]["content"])
            return self.check
        if messages[-1]["content"].startswith("[request check]"):
            return "[no]"
        self.calls.append(([dict(m) for m in messages], kw))
        return self.replies.pop(0) if self.replies else "Done."

    def chat_stream(self, messages, **kw):
        kw.pop("on_reasoning", None)
        kw.pop("on_status", None)
        reply = self.chat(messages, **kw)
        for i in range(0, len(reply), 7):
            yield reply[i:i + 7]


def _agent(tmp_path: Path, backend, **kwargs):
    from localm.plugins.coder.agent import Agent
    kwargs.setdefault("self_verify", False)
    kwargs.setdefault("auto_approve", True)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _xml(tool: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": tool, "args": args}) + "\n</tool_call>"


def _texts(agent, role) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == role]


# --- 1. a call shown in an answer is not an attempt -----------------------

@pytest.mark.parametrize("answer", [ANSWER_TURN_2, ANSWER_TURN_4])
def test_an_answer_that_shows_how_to_check_a_job_gets_no_repair(tmp_path, answer):
    (tmp_path / "a.txt").write_text("job_92dc3bf1\n")
    backend = _Backend([_xml("read_file", path="a.txt"), answer, "unused"])
    agent = _agent(tmp_path, backend)
    result = agent.run_task(
        "Read a.txt with the read_file tool. Then answer with the job id.")
    assert not any(REPAIR in t for t in _texts(agent, "user"))
    assert len(backend.calls) == 2
    assert result.startswith(answer)
    assert agent.last_run_ok is True


@pytest.mark.parametrize("shown", [
    FENCE + "sh\ncheck_shell_job({\"job_id\": \"job_1\"})\n" + FENCE,
    "Check it with `check_shell_job({\"job_id\": \"job_1\"})` later.",
    "Write it as `<read_file path=\"a.txt\">` in that tool.",
    FENCE + "xml\n<read_file path=\"a.txt\">\n" + FENCE,
])
def test_a_call_shape_in_code_is_not_an_attempt(shown):
    assert not looks_like_tool_attempt(shown, NAMES)


@pytest.mark.parametrize("tried", [
    'check_shell_job({"job_id": "job_1"})',
    'Now: <read_file path="a.txt">',
    "<tool_call>\n{\"name\": \"read_file\", \"args\": {\"path\": \"a.txt\"}\n</tool_call>",
    FENCE + "sh\nls\n" + FENCE + '\nthen check_shell_job({"job_id": "job_1"})',
])
def test_a_call_written_outside_code_is_still_an_attempt(tried):
    assert looks_like_tool_attempt(tried, NAMES)


def test_a_broken_call_still_gets_the_repair(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    broken = '<tool_call>\n{"name": "read_file", "args": {"path": "a.txt"}\n</tool_call>'
    backend = _Backend([broken, _xml("read_file", path="a.txt"), "It says 1."])
    agent = _agent(tmp_path, backend)
    agent.run_task("Read a.txt with the read_file tool and tell me what it says.")
    assert sum(REPAIR in t for t in _texts(agent, "user")) == 1


def test_a_tool_written_as_a_command_while_the_change_is_owed_gets_the_repair(tmp_path):
    shown = FENCE + "sh\nwrite_file -args path=a.txt content=1\n" + FENCE
    backend = _Backend([shown, _xml("write_file", path="a.txt", content="1"), "Done."])
    agent = _agent(tmp_path, backend)
    agent.run_task("create a.txt containing 1")
    assert sum(REPAIR in t for t in _texts(agent, "user")) == 1
    assert (tmp_path / "a.txt").read_text() == "1"


def test_a_reply_that_ends_where_a_call_opens_gets_the_repair_after_work(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    dangling = "The file is read. Running the next step:\n" + FENCE + "json\n"
    backend = _Backend([_xml("read_file", path="a.txt"), dangling,
                        "It says 1.", "unused"])
    agent = _agent(tmp_path, backend)
    agent.run_task("Read a.txt with the read_file tool and tell me what it says.")
    assert sum(REPAIR in t for t in _texts(agent, "user")) == 1


# --- 2. a call the JSON grammar ended runs as a call ----------------------

def test_a_grammar_ended_call_runs_with_no_extra_question(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE, "Written."])
    agent = _agent(tmp_path, backend)
    result = agent.run_task("create a.txt containing 1")
    assert backend.checks == []
    assert "grammar" in backend.calls[0][1]
    assert (tmp_path / "a.txt").read_text() == "1"
    assert not any("[tool-call format]" in t for t in _texts(agent, "user"))
    assert result.startswith("Written.")


def test_the_same_text_without_a_grammar_is_still_asked_about(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE, "Written."])
    backend.supports_grammar = False
    agent = _agent(tmp_path, backend)
    agent.run_task("create a.txt containing 1")
    assert "grammar" not in backend.calls[0][1]
    assert len(backend.checks) == 1
    assert (tmp_path / "a.txt").read_text() == "1"


def test_a_cut_reply_under_the_grammar_is_still_asked_about(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE, "Written."])
    backend.last_finish_reason = "length"
    agent = _agent(tmp_path, backend)
    agent.run_task("create a.txt containing 1")
    assert len(backend.checks) == 1


def test_the_grammar_ended_reading():
    calls = parse_tool_calls(GRAMMAR_ENDED, NAMES, grammar_closed=True)
    assert [(c.name, c.args, c.lenient, c.start, c.end) for c in calls] == [
        ("read_file", {"path": "a.txt"}, False, 0, len(GRAMMAR_ENDED))]
    two = "Reading.\n" + _xml("read_file", path="a") + "\n" + GRAMMAR_ENDED.rstrip()
    assert [(c.name, c.lenient) for c in parse_tool_calls(two, NAMES, grammar_closed=True)] \
        == [("read_file", False), ("read_file", False)]
    arguments = '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}'
    assert not parse_tool_calls(arguments, NAMES, grammar_closed=True)[0].lenient


@pytest.mark.parametrize("loose", [
    GRAMMAR_ENDED + "    ",                                       # more than opt-ws
    GRAMMAR_ENDED + "and some prose",                             # text after the call
    '<tool_call>\n{"args": {"path": "a"}, "name": "read_file"}',   # keys out of order
    '<tool_call>\n{"name": "read_file", "args": {"path": "a"}, "id": 1}',
    '<tool_call>\n{"name": "read_file", "args": {"n": NaN}}',
    '<tool_call>\n{"name": "read_file", "args": {"path": "a"}}\n'
    'prose\n<tool_call>\n{"name": "read_file", "args": {"path": "b"}}',
    '<tool_call>     \n{"name": "read_file", "args": {"path": "a"}}',
])
def test_text_the_grammar_did_not_write_keeps_the_loose_reading(loose):
    strict = [c for c in parse_tool_calls(loose, NAMES, grammar_closed=True)
              if not c.lenient and "<tool_call>" in c.raw and "</tool_call>" not in c.raw]
    assert strict == []
    assert ([(c.name, c.args, c.lenient) for c in parse_tool_calls(loose, NAMES)]
            == [(c.name, c.args, c.lenient)
                for c in parse_tool_calls(loose, NAMES, grammar_closed=True)])


# --- 3. the format reminder in the session's own format -------------------

_JSON_RULE = ("Write every call inside <tool_call> and </tool_call> tags, as "
              '<tool_call>{"name": "TOOL_NAME", "args": {...}}</tool_call>: a call '
              "written as bare JSON is only run after an extra check, and its quotes "
              "are not enforced.")
_QWEN_RULE = ("Write every call inside <tool_call> and </tool_call> tags, as \n"
              "<tool_call>\n<function=TOOL_NAME>\n<parameter=PARAM>\n...\n</parameter>\n"
              "</function>\n</tool_call>\n: a call written as bare JSON is only run "
              "after an extra check, and its quotes are not enforced.")


def test_the_json_and_qwen_reminders_are_unchanged():
    from localm.plugins.coder.agent.loop import _call_rule
    assert _call_rule(tf.JSON) == _JSON_RULE
    assert _call_rule(tf.QWEN3_CODER_XML) == _QWEN_RULE


def test_a_harmony_session_s_reminder_names_no_tags(tmp_path, monkeypatch):
    from localm.model_manager import capabilities as caps
    monkeypatch.setitem(tf.NATIVE_PASSED_FAMILIES, "gpt-oss", tf.BATCH_BOTH)
    loose = FENCE + "json\n" + json.dumps(
        {"name": "write_file", "args": {"path": "a.txt", "content": "1"}}) + "\n" + FENCE
    backend = _Backend(["Writing.\n" + loose, "Done."])
    backend.model_id = "gpt-oss-20b-MXFP4"
    backend.tool_format_signals = lambda: (caps.TOOL_FORMAT_HARMONY, True, backend.model_id)
    agent = _agent(tmp_path, backend)
    agent._refresh_tool_format()
    assert agent.tool_format.name == tf.TOOL_FORMAT_HARMONY
    agent.run_task("create a.txt containing 1")
    assert (tmp_path / "a.txt").read_text() == "1"
    reminders = [t for t in _texts(agent, "user") if "[tool-call format]" in t]
    assert len(reminders) == 1
    rule = reminders[0].split("[tool-call format] ", 1)[1]
    assert rule.startswith("Send every call as its own message on the commentary channel")
    assert "to=functions.TOOL_NAME" in rule
    assert "<" not in rule and "tag" not in rule


# --- 4. the provenance fence stays out of the answer ----------------------

def test_the_fence_tags_go_and_the_content_stays():
    assert strip_provenance_tags(ECHOED) == "The server answers at http://localhost:8767."
    assert strip_provenance_tags("a <UNTRUSTED_CONTENT>b</Untrusted_Content> c") == "a b c"
    assert strip_provenance_tags("no fence here") == "no fence here"


@pytest.mark.parametrize("shown", [
    "Results are fenced as `<untrusted_content>` tags.",
    FENCE + "xml\n<untrusted_content>\nx\n</untrusted_content>\n" + FENCE,
])
def test_a_fence_tag_shown_in_code_stays(shown):
    assert strip_provenance_tags(shown) == shown


def test_the_stream_and_the_whole_text_agree_with_the_code_rule():
    rng = random.Random(51)
    alphabet = ["a", " ", "\n", "`", "```", "<untrusted_content>",
                "</untrusted_content>", "<UNTRUSTED_content>", "<untr", "<", "x"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        expected, pos = [], 0
        for m in re.finditer(r"</?untrusted_content>", text, re.IGNORECASE):
            expected.append(text[pos:m.start()])
            if _in_open_code(text, m.start()):
                expected.append(m.group(0))
            pos = m.end()
        expected.append(text[pos:])
        whole = strip_provenance_tags(text)
        assert whole == "".join(expected), text
        scrubber = ProvenanceTagScrubber()
        out, i = [], 0
        while i < len(text):
            step = rng.randint(1, 6)
            out.append(scrubber.feed(text[i:i + step]))
            i += step
        out.append(scrubber.finish())
        assert "".join(out) == whole, text


def _run_echo(tmp_path, **kwargs):
    (tmp_path / "a.txt").write_text("hello")
    backend = _Backend([_xml("read_file", path="a.txt"), ECHOED])
    agent = _agent(tmp_path, backend, **kwargs)
    return agent, backend


def test_the_returned_and_recorded_answer_has_no_fence(tmp_path):
    agent, _ = _run_echo(tmp_path)
    with patch("localm.plugins.coder.agent.loop.print_assistant_response") as printed:
        result = agent.run_task("Read a.txt with the read_file tool.")
    assert result.startswith("The server answers at http://localhost:8767.")
    assert "untrusted_content" not in result
    assert "untrusted_content" not in printed.call_args.args[0]
    assert "untrusted_content" not in _texts(agent, "assistant")[-1]


def test_the_gui_stream_has_no_fence(tmp_path):
    events: list = []
    agent, _ = _run_echo(tmp_path, on_event=events.append)
    agent.run_task("Read a.txt with the read_file tool.")
    tokens = "".join(e.get("text", "") for e in events if e.get("type") == "token")
    assert "http://localhost:8767" in tokens
    assert "untrusted_content" not in tokens
    assert not any("untrusted_content" in str(e.get("text", "")) for e in events
                   if e.get("type") == "assistant_text")


def test_an_answer_shown_as_examples_has_no_fence_in_the_gui(tmp_path):
    events: list = []
    shown = ECHOED + "\nLike this:\n" + FENCE + "json\n" + json.dumps(
        {"name": "write_file", "args": {"path": "a.txt", "content": "1"}}) + "\n" + FENCE
    backend = _Backend([shown, shown + "\nAgain."], check="[example]")
    agent = _agent(tmp_path, backend, on_event=events.append)
    agent.run_task("explain with an example how a tool call looks")
    fixed = [e["text"] for e in events if e.get("type") == "assistant_text"]
    assert fixed and "http://localhost:8767" in fixed[-1]
    assert not any("untrusted_content" in t for t in fixed)
    assert not (tmp_path / "a.txt").exists()


def test_the_terminal_stream_has_no_fence(tmp_path):
    shown: list = []
    agent, _ = _run_echo(tmp_path)
    with patch("localm.plugins.coder.agent.context.print_streaming_token",
               side_effect=shown.append):
        agent.chat("Read a.txt with the read_file tool.")
    assert "http://localhost:8767" in "".join(shown)
    assert "untrusted_content" not in "".join(shown)


def test_the_model_still_reads_its_results_inside_the_fence(tmp_path):
    from localm.plugins.coder.tools import ToolResult
    from localm.plugins.coder.tools.registry import ToolDef

    def fetch(cwd, **_):
        return ToolResult.success("http://localhost:8767")

    fake = {"fake_fetch": ToolDef(name="fake_fetch", fn=fetch, description="fetch",
                                  params={}, untrusted_output=True)}
    backend = _Backend([_xml("fake_fetch"), ECHOED])
    with patch.dict("localm.plugins.coder.agent.TOOL_REGISTRY", fake):
        agent = _agent(tmp_path, backend)
        result = agent.run_task("Fetch the address with fake_fetch.")
    fed = [t for t in _texts(agent, "user") if 'name="fake_fetch"' in t]
    assert fed and "<untrusted_content>\nhttp://localhost:8767\n</untrusted_content>" in fed[0]
    assert "untrusted_content" not in result


def test_a_scheduled_web_answer_has_no_fence():
    from localm.plugins.builtin.jobs.webtool import _final_answer
    assert _final_answer("<think>x</think>" + ECHOED) == (
        "The server answers at http://localhost:8767.")
