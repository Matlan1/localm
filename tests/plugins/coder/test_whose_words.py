# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the person typed and what LocaLM wrote each stand under their own name: in the
transcript, the session log, the recap, the memory and a saved conversation."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import localm.plugins.coder.agent as agents
from localm.audit import AuditLog, SessionMode
from localm.plugins.coder.agent.context import _PINNED_REQUESTS_HEADER, _WORKING_STATE_HEADER
from localm.plugins.coder.said import restore, without_lines, words_of
from localm.plugins.coder.session_tests import keep_fixing_request
from localm.plugins.coder.sessions import CoderSession, recap_rows
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.plugins.coder.test_run_end import _RIGHT, _TEST, _WRONG, _write

_ASK = "fix add in calc.py"
_OTHER_WRONG = _write(_WRONG.replace("a - b", "a * b"))
_NAME = "**LocaLM to the model**: "


@pytest.fixture
def logs(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "sessions"
    monkeypatch.setattr("localm.audit._SESSIONS_DIR", folder)
    return folder


def _run(tmp_path, replies, task=_ASK, **kwargs):
    """An agent with a session log of its own after *task*, whose own test run is red once."""
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    for name, text in {"calc.py": _WRONG, "test_calc.py": _TEST}.items():
        (project / name).write_text(text, encoding="utf-8")
    agent = _agent(project, _Backend(replies))
    agent._audit = AuditLog(label="localcoder")
    agent.run_task(task, **kwargs)
    return agent


def _said(agent):
    return [text for m in agent._messages for text in m.get("said") or ()]


def _logged(folder, kind):
    return [json.loads(line)["data"]["content"] for path in sorted(folder.glob("*.jsonl"))
            for line in path.read_text("utf-8").splitlines() if json.loads(line)["type"] == kind]


def _transcript(agent, tmp_path):
    return agent._write_session_markdown(tmp_path / "out.md").read_text(encoding="utf-8")


def _recap(messages):
    return [row["text"] for row in recap_rows(messages, set(agents.TOOL_REGISTRY)) if row["role"] == "user"]


_RED = [_xml("read_file", path="calc.py"), _OTHER_WRONG, "Changed.", _write(_RIGHT), "It adds now."]


def test_a_red_test_is_told_by_localm_and_not_by_the_person(tmp_path, logs):
    agent = _run(tmp_path, _RED)
    told = [m["content"] for m in agent._messages if m["role"] == "user" and "test_add" in m["content"]
            and not m["content"].startswith("<tool_result")]
    assert told, "the red test reached the model"
    text = _transcript(agent, tmp_path)
    assert f"**You**: {_ASK}\n" in text and text.count("**You**") == 1 and _NAME + told[0][:40] in text
    assert _logged(logs, "user") == [_ASK] == _recap(agent._messages)
    assert any("test_add" in line for line in _logged(logs, "localm"))
    from localm.plugins.builtin.memory import plug
    read = plug._session_text(next(logs.glob("*.jsonl")))
    assert f"User: {_ASK}" in read and "test_add" not in read


def test_the_log_has_a_line_for_the_click_that_keeps_fixing(tmp_path, logs):
    agent = _run(tmp_path, [_xml("read_file", path="calc.py"), _OTHER_WRONG, *["I cannot."] * 4])
    assert agent.may_keep_fixing()
    agent.keep_fixing()
    [line] = [line for line in _logged(logs, "localm") if line.startswith("[keep fixing]")]
    assert _ASK in line and _logged(logs, "user") == [_ASK]
    assert "**You**: Keep fixing\n" in _transcript(agent, tmp_path)


def test_what_is_put_to_a_request_is_no_word_of_the_person(tmp_path, logs):
    agent = _run(tmp_path, ["Read."], "what is in notes.txt?", attachments="\n\n<file>secret plan</file>")
    text = _transcript(agent, tmp_path)
    assert "**You**: what is in notes.txt?\n" in text and _NAME + "<file>secret plan</file>" in text
    assert _logged(logs, "user") == ["what is in notes.txt?"]
    assert "secret plan" not in "".join(_recap(agent._messages))


def test_a_message_sent_while_it_works_is_a_message_of_its_own(tmp_path, logs):
    agent = _agent(tmp_path, _Backend(["Done."]))
    agent._audit = AuditLog(label="localcoder")
    agent.queue_message("and keep it short")
    agent.run_task("what is this?")
    assert _recap(agent._messages) == ["what is this?", "and keep it short"] == _logged(logs, "user")


@pytest.mark.parametrize("typed", ["   ", "<tool_result name=\"x\">\nis what I see, why?"])
def test_odd_requests_stand_there_as_typed(tmp_path, logs, typed):
    agent = _run(tmp_path, ["I see."], typed)
    assert _said(agent) == [typed] == _logged(logs, "user")
    assert "**You**: " + typed in _transcript(agent, tmp_path)


def _session(tmp_path, replies):
    return CoderSession(cwd=tmp_path, backend=_Backend(replies), auto_approve=True, auto_verify=False)


_FILE = "[Attached file: notes.txt]\nMy name is Bob.\n\n"


@pytest.mark.parametrize("typed, words", [("What is in it?", ["What is in it?"]), ("", []), (None, [_FILE + "What is in it?"]),
                                          ("I never wrote this.", [_FILE + "What is in it?"])])
def test_a_file_attached_on_the_page_is_no_word_of_the_person(tmp_path, monkeypatch, typed, words):
    from fastapi.testclient import TestClient
    from tests.test_coder_cli_gui_parity import _owner
    app, project, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = client.post("/api/coder/sessions", headers=owner, json={"cwd": str(project)}).json()["id"]
        session = app.state.coder_sessions.get(sid)
        session.agent.backend = _Backend(["A name."])
        sent = {"text": _FILE + "What is in it?", **({} if typed is None else {"typed": typed})}
        assert client.post(f"/api/coder/sessions/{sid}/message", headers=owner, json=sent).status_code == 200
        session._thread.join(60)
        assert _said(session.agent) == words
        assert session.agent._messages[0]["content"].startswith(_FILE)
        assert client.delete(f"/api/coder/sessions/{sid}", headers=owner).status_code == 200


def test_messages_left_over_keep_what_was_typed_of_each(tmp_path):
    session = _session(tmp_path, ["Done."])
    session.agent.queue_message(_FILE + "one", "one")
    session.agent.queue_message("two")
    session.busy = True
    session._free()
    session._thread.join(60)
    assert _said(session.agent) == ["one", "two"] and "Bob" in session.agent._messages[0]["content"]


# --- whose words they are, by the way in ----------------------------------------------------- #

def test_the_words_of_every_way_in(tmp_path, logs):
    assert _said(_run(tmp_path / "a", ["Yes."], "wrapped: is it so?", record_request=False, typed=["is it so?"])) == ["is it so?"]
    assert _said(_run(tmp_path / "b", ["Yes."], "asked by a program", typed=())) == []
    agent = _agent(tmp_path, _Backend(["Yes."]))
    agent.chat("hello there", attachments="\n\n<file>x</file>")
    agent.chat("Continue from where we left off.", record_request=False)
    agent.continue_task("the check failed")
    assert _said(agent) == ["hello there"]
    child = _agent(tmp_path, _Backend(["Yes."]))
    child.parent = agent
    child.run_task("look at calc.py")
    assert _said(child) == []


def test_a_goal_names_the_task_the_person_typed(tmp_path, monkeypatch):
    from localm.plugins.coder.cli import _run_goal_loop
    agent = _agent(tmp_path, _Backend(["Done."]))
    _run_goal_loop(agent, "make it pass", "python -c pass", 1, tmp_path)
    assert _said(agent) == ["make it pass"]


def test_a_task_of_another_program_is_not_the_persons(tmp_path):
    from localm.plugins.coder.runner import run_single_task, run_task_with_timeout
    agent = _agent(tmp_path, _Backend(["Done."]))
    run_single_task(agent, "typed at the terminal")
    assert _said(agent) == ["typed at the terminal"]
    agent = _agent(tmp_path, _Backend(["Done."]))
    run_task_with_timeout(agent, "asked over MCP", 60)
    assert _said(agent) == []


# --- what a summary, a forgotten entry and a refused message leave --------------------------- #

def test_a_summary_keeps_the_words_it_replaces(tmp_path):
    agent = _agent(tmp_path, _Backend(["ok"]))
    for n in range(6):
        agent._add_user(f"request {n}", f"request {n}")
        agent._add_assistant("fine")
    assert agent._compact_history()
    assert agent._messages[0]["content"].startswith("[Session summary]")
    assert _said(agent) == [f"request {n}" for n in range(6)] == _recap(agent._messages)
    assert _NAME + "[Session summary]" in _transcript(agent, tmp_path)


def test_a_summary_keeps_what_an_older_version_saved(tmp_path):
    agent = _agent(tmp_path, _Backend(["ok"]))
    for n in range(4):
        agent._messages += [{"role": "user", "content": f"[user steering note - read this]\nrequest {n}"},
                            {"role": "assistant", "content": "fine"}]
    assert agent._compact_history()
    assert _recap(agent._messages) == [f"request {n}" for n in range(4)]
    agent._messages[2:2] = [{"role": "user", "content": keep_fixing_request("request 3"), "said": []},
                            {"role": "assistant", "content": "fine"}] * 4
    assert agent._compact_history()
    assert agent._messages[0]["said"] == ["request 0", "request 1"], "a click is no typed text"


def test_a_text_that_begins_with_an_empty_line_ends():
    assert without_lines("please\nfix it", "\nfix it").strip() == "please"
    assert without_lines("please do not\nfix it now", "\nfix it") == "please do not\nfix it now"


def test_a_saved_file_with_long_repeated_text_is_read_at_once():
    text = "x" + "a" * 400_000
    started = time.perf_counter()
    restore([{"role": "user", "content": text}], None, ["a" * 200_000], 0, 1200)
    assert words_of({"said": ["a" * 200_000]}, text)[1] == text
    assert time.perf_counter() - started < 5


def test_a_forgotten_entry_is_gone_from_the_words_too(tmp_path, monkeypatch):
    agent = _agent(tmp_path, _Backend(["ok"]))
    agent._add_user("remember: the door code is 4711", "remember: the door code is 4711")
    monkeypatch.setattr(agent, "_provider_record", lambda: object())
    monkeypatch.setattr(agent, "_restart_record", lambda: None)
    agent._memory = ""
    agent._forget_in_history("- the door code is 4711\n")
    assert "4711" not in json.dumps(agent._messages) and _said(agent) == ["remember: [forgotten]"]


def test_a_request_the_model_cannot_take_stays_the_persons(tmp_path):
    agent = _agent(tmp_path, _Backend(["ok"]))
    agent._add_user("a long text", "a long text")
    agent._messages[0]["content"] = "[removed: too long]"
    text = _transcript(agent, tmp_path)
    assert "**You**: a long text\n" in text and _NAME + "[removed: too long]" in text


# --- what is sent and saved -------------------------------------------------------------------- #

def test_no_request_and_no_export_carries_the_field(tmp_path, logs):
    agent = _run(tmp_path, _RED)
    assert _said(agent) and not any("said" in m for m in agent._build_messages())
    assert not any("said" in m for call in agent.backend.calls for m in call)
    agent.save_history(tmp_path / "conversation.json")
    saved = json.loads((tmp_path / "conversation.json").read_text("utf-8"))
    assert saved == [{k: m[k] for k in ("role", "content")} for m in agent._messages]


def _kept(tmp_path, agent, **changes):
    """*agent*'s conversation saved, changed and read by a new agent; and the file."""
    agent.mode = SessionMode.FULL
    assert agent.save_checkpoint()
    data = json.loads(Path(agent._checkpoint_path).read_text("utf-8"))
    data.update(changes)
    data = {k: v for k, v in data.items() if v is not ...}
    other = _agent(tmp_path, _Backend(["ok"]))
    other.resume_checkpoint(json.loads(json.dumps(data)))
    return other, data


def test_a_saved_conversation_keeps_whose_words_they_are(tmp_path, monkeypatch, logs):
    agent = _run(tmp_path, _RED)
    other, data = _kept(tmp_path, agent)
    assert other._messages == agent._messages
    assert all(set(m) == {"role", "content"} for m in data["messages"])
    cut, _ = _kept(tmp_path, agent, messages=data["messages"][:1])
    assert _said(cut) == [_ASK]
    for broken in ([], "x", {"0": 3, "77": ["y"], "2": [1]}):
        damaged, _ = _kept(tmp_path, agent, said=broken)
        assert set(_said(damaged)) <= {_ASK}


_LONG = "x" * 1300
_SUMMARY = ("[Session summary]\nI fix it.\n\nOpen tasks:\n- one in calc.py\n\nCurrent request (verbatim):\n{}\n\n" + _PINNED_REQUESTS_HEADER
            + "\n- two\n\n" + _WORKING_STATE_HEADER + "\nFiles: a.py")


@pytest.mark.parametrize("text, requests, dropped, words", [
    ("lesson\n\nfix it\n\nfile", ["fix it"], 0, ["fix it"]),
    ("[tests] test_add fails", ["fix it"], 0, []),
    ("[tests] test_add fails", ["fix it"], 2, None),
    ("[tests] test_add fails", ..., 0, None),
    ("lesson\n" + _LONG, [_LONG[:1200]], 0, [_LONG]),
    (_LONG, [_LONG[:1200]], 0, [_LONG]),
    (keep_fixing_request("fix it"), ["fix it"], 0, None),
    ("<tool_result name=\"x\">\nfix it\n</tool_result>", ["fix it"], 0, []),
    ("fix it\nand the rest", ["fix it", "fix it\nand the rest"], 0, ["fix it\nand the rest"]),
    ("lesson\n fix it \t\nfile", ["fix it"], 0, ["fix it"]),
    ("I will fix it now", ["fix it"], 0, []),
    (_SUMMARY.format("one"), ["one", "two", "fix it"], 0, ["two", "one"]),
    (_SUMMARY.format(_LONG), [_LONG[:1200], "two"], 0, ["two", _LONG]),
    (_SUMMARY.format(keep_fixing_request("one")), ["one", "two"], 0, ["two"]),
    (_SUMMARY.format("one"), ..., 0, None),
    ("I said please\n\nfix it", ["\n\nfix it"], 0, ["fix it"]),
])
def test_a_conversation_saved_before(text, requests, dropped, words):
    messages = [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]
    restore(messages, None, None if requests is ... else requests, dropped, 1200)
    assert messages[0].get("said") == words and "said" not in messages[1]


def test_what_nobody_knows_stays_readable_as_before():
    assert words_of({}, "who wrote this?") == (["who wrote this?"], "")
    assert words_of({}, keep_fixing_request("fix it")) == (["Keep fixing"], "")
    assert words_of({}, "[user steering note - read this]\nshorter") == (["shorter"], "")
    assert words_of({}, "<tool_result name=\"x\">\n</tool_result>") == ([], "")


def test_privacy_mode_writes_nothing(tmp_path, monkeypatch, logs):
    (tmp_path / "project").mkdir()
    session = CoderSession(cwd=tmp_path / "project", backend=_Backend(["Hello."]), auto_approve=True, mode="privacy")
    assert session.send_message("what is this?") == "started"
    session._thread.join(60)
    session.close()
    assert not logs.exists() or not list(logs.iterdir())
    assert not list((tmp_path / "project").rglob("*.md"))


# --- the log of a server the coder uses ---------------------------------------------------------- #

@pytest.mark.parametrize("client, owner", [("coder", True), ("coder", False), ("chat", True), (None, True)])
def test_the_log_of_a_server_says_that_the_coder_asked(tmp_path, monkeypatch, logs, client, owner):
    from types import SimpleNamespace
    from localm.audit import SessionRecorder
    from localm.inference import http_server
    from localm.plugins.builtin.memory import plug
    monkeypatch.setattr("localm.audit.effective_mode", lambda *a, **k: SessionMode.FULL)
    monkeypatch.setattr(http_server, "caller_is_operator", lambda request: owner)
    monkeypatch.setattr(http_server, "other_page", lambda request: False)
    request = SimpleNamespace(headers={"X-Client-Id": client} if client else {})
    recorder = http_server.caller_recorder(SessionRecorder(), request)
    http_server._audit_exchange(recorder, None, [{"role": "user", "content": "what it was told"}], "the answer")
    [log], [transcript] = logs.glob("*.jsonl"), logs.glob("*.md")
    rows = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    marked = [bool(row["data"].get("coder")) for row in rows if row["type"] in ("user", "llm")]
    monkeypatch.setattr(plug, "_home", lambda: logs.parent)
    read = plug._unread_sessions_text(0)[0] + plug._session_text(log) + plug._recent_sessions_text()
    if client == "coder":
        assert marked == [True, True] and "## Coder\n" in transcript.read_text("utf-8") and read == ""
    else:
        assert marked == [False, False] and "## You\n" in transcript.read_text("utf-8") and "what it was told" in read
