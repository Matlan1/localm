# SPDX-License-Identifier: AGPL-3.0-or-later
"""A resumed conversation shows again what the page showed of it: saved beside the
conversation, only the kinds that are drawn, and never taken from a file that
lies in the project."""

import json

import pytest

from localm.plugins.coder import kept_page
from localm.plugins.coder.backends import anthropic_api
from localm.plugins.coder.backends.record import ProviderRecord
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.session_tests import keep_fixing_request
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


def _call(name, **args):
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


@pytest.fixture
def open_session(tmp_path):
    made = []
    (tmp_path / "a.txt").write_text("one\ntwo\n", encoding="utf-8")

    def make(**kw):
        made.append(CoderSession(tmp_path, _Stub(), auto_verify=False,
                                 **{"auto_approve": True, "mode": "log", **kw}))
        return made[-1]

    yield make
    for one in made:
        one.close()


def _work(session):
    """One task: a text, a change, a read that fails, a refused one, the end."""
    session._push({"type": "user", "text": "Change it."})
    session.agent._messages += [{"role": "user", "content": "Change it."},
                                {"role": "assistant", "content": "Done."}]
    session._push({"type": "token", "text": "I "})
    session._push({"type": "token", "text": "look."})
    session.agent._execute_tools([
        _call("edit_file", path="a.txt", old="two", new="2"),
        _call("read_file", path="gone.txt"),
        _call("write_file", path="../out.txt", content="x")], interactive=False)
    session._push({"type": "final", "ok": True, "text": "Done.", "turns": 1, "total_tokens": 5})


def _saved(session):
    session.persist_checkpoint()
    return json.loads(session.agent._checkpoint_path.read_text(encoding="utf-8"))


def _shown(session):
    return [e for e in session.history if e.get("kept")]


def test_a_resumed_conversation_shows_the_same_events(open_session):
    live = open_session()
    _work(live)
    _saved(live)
    again = open_session()
    assert again.resume_from_checkpoint(live.checkpoint_id)
    shown = _shown(again)
    assert [e["type"] for e in shown] == [
        "user", "assistant_text", *["tool_call", "tool_result"] * 3, "final"]
    assert shown[1]["text"] == "I look."
    was = [e for e in live.history if e["type"] in ("tool_call", "tool_result")]
    now = [e for e in shown if e["type"] in ("tool_call", "tool_result")]
    for before, after in zip(was, now, strict=True):
        for field in set(after) - {"kept", "call_id", "args"}:
            assert after[field] == before[field], field
        if "diff" not in after:
            assert after.get("args") == before.get("args")
        assert after["call_id"] != before["call_id"]
    assert [e["outcome"] for e in now[1::2]] == ["done", "failed", "not_run"]
    assert "+2" in now[0]["diff"]
    assert [now[i]["call_id"] == now[i + 1]["call_id"] for i in (0, 2, 4)] == [True] * 3
    assert again.history[-1]["type"] == "kept_end"


def test_a_second_resume_shows_the_same_again_and_what_came_since(open_session):
    first = open_session()
    _work(first)
    _saved(first)
    second = open_session()
    second.resume_from_checkpoint(first.checkpoint_id)
    _work(second)
    saved = _saved(second)
    third = open_session()
    third.resume_from_checkpoint(second.checkpoint_id)
    kinds = [e["type"] for e in _shown(third)]
    assert kinds == [e["type"] for e in _shown(second)] * 2
    assert len({e["call_id"] for e in _shown(third) if e["type"] == "tool_call"}) == 6
    assert "earlier" not in json.dumps(saved["page"])


def test_a_conversation_saved_without_it_shows_its_texts_and_where_the_steps_begin(open_session):
    live = open_session()
    _work(live)
    data = _saved(live)
    del data["page"]
    live.agent._checkpoint_path.write_text(json.dumps(data), encoding="utf-8")
    again = open_session()
    again.resume_from_checkpoint(live.checkpoint_id)
    assert [e["type"] for e in _shown(again)] == ["history", "history", "earlier"]


def test_a_file_in_the_project_folder_cannot_show_steps(open_session, tmp_path, monkeypatch):
    live = open_session()
    _work(live)
    data = _saved(live)
    live.agent._checkpoint_path.unlink()
    old = tmp_path / ".localcoder" / "checkpoint.json"
    old.parent.mkdir(exist_ok=True)
    data["page"] = [{"type": "asked", "tool": "run_shell", "args": {"command": "x"}, "approved": True}]
    old.write_text(json.dumps(data), encoding="utf-8")
    again = open_session()
    assert again.resume_from_checkpoint()
    assert {e["type"] for e in _shown(again)} == {"history", "earlier"}
    assert "asked" not in json.dumps(_saved(again)["page"])


@pytest.mark.parametrize("kw", [{"mode": "privacy"}, {"restricted": True}], ids=["privacy", "shared key"])
def test_nothing_is_written_where_no_conversation_is_saved(open_session, kw):
    session = open_session(**kw)
    _work(session)
    session.persist_checkpoint()
    assert session.undo()
    session.agent.finish_checkpoint()
    assert not session.agent._checkpoint_path.exists()


def test_two_texts_in_a_row_stay_two_also_when_they_are_saved_again():
    told = [{"type": "token", "text": "I changed it."}, {"type": "info", "text": "checks"}, {"type": "turn"},
            {"type": "token", "text": "Done."}, {"type": "final", "ok": True}]
    once = kept_page.kept(told)
    assert [e.get("text") for e in once] == ["I changed it.", "Done.", None]
    assert kept_page.kept([*kept_page.played(once), {"type": "kept_end"}]) == once


def test_what_the_user_has_forgotten_is_in_no_kept_step(open_session, monkeypatch):
    session = open_session()
    _work(session)
    session._push({"type": "tool_call", "tool": "remember", "args": {"note": "my dog is Rex", "all": ["my dog is Rex"]},
                   "call_id": "c9"})
    session._push({"type": "history", "role": "user", "text": "user"})
    session.agent._session_title = "my dog is Rex"
    session.agent._last_user_request = "my dog is Rex"
    session.agent._pinned_requests = ["my dog is Rex"]
    session.agent._durable_notes = ["my dog is Rex"]
    session.agent.set_todos([{"text": "my dog is Rex", "status": "pending"}])
    session.agent.__dict__["_pending_undo_notes"] = ["my dog is Rex"]
    record = session.agent.__dict__["_provider_rec"] = ProviderRecord(anthropic_api.API)
    record.items = [{"role": "user", "content": "my dog is Rex"}]
    assert "Rex" in json.dumps(_saved(session)["provider_record"])
    monkeypatch.setattr(session.agent, "_provider_record", lambda: object())
    monkeypatch.setattr(session.agent, "_memory", "")
    requests = session.agent._user_request_seq
    session.agent._forget_in_history("- my dog is Rex\n- user\n")
    assert session.agent._user_request_seq == requests, "a skill's limits last until the user's next request"
    whole = session.agent._checkpoint_path.read_text(encoding="utf-8")
    saved = json.loads(whole)["page"]
    assert "Rex" not in whole and "Rex" not in json.dumps(session.history)
    assert "Rex" not in keep_fixing_request(session.agent._last_user_request)
    assert saved[-2]["args"] == {"note": "[forgotten]", "all": ["[forgotten]"]}
    assert [e["type"] for e in [saved[0], *saved[-2:]]] == ["user", "tool_call", "history"]
    assert saved[-1]["role"] == "user"


def test_a_change_is_kept_once_and_equal_calls_stay_equal():
    def write(cid, content, **more):
        return {"type": "tool_call", "tool": "write_file", "args": {"path": "a", "content": content}, "call_id": cid, **more}
    ask = {"type": "confirm_request", "confirm_id": "q", "tool": "write_file", "args": {"path": "a", "content": "ONE"},
           "diff": "+1", "call_id": "1"}
    once = kept_page.kept([write("1", "ONE", diff="+1"), ask, {"type": "confirm_resolved", "confirm_id": "q", "approved": True},
                           write("2", "ONE", diff="+1"), write("3", "TWO", diff="+2"), write("4", "whole")])
    first, asked, second, third, plain = once
    assert "ONE" not in json.dumps(once) and first["args"]["path"] == "a"
    assert first["args"] == second["args"] == asked["args"] != third["args"]
    assert plain["args"]["content"] == "whole"
    assert kept_page.kept([{**e, "kept": True} for e in once]) == once


def test_forgetting_finds_an_entry_the_stream_split(open_session):
    session = open_session()
    for piece in ({"type": "token", "text": "x" * 1995 + " Rex "}, {"type": "status", "text": "s"},
                  {"type": "token", "text": "the dog" + "y" * 1995}, {"type": "reasoning", "text": "Rex "},
                  {"type": "plan_mode", "on": True}, {"type": "reasoning", "text": "the dog"}):
        session._push(piece)
    session.rewrite_shown(lambda text: text.replace("Rex the dog", "-"))
    assert "dog" not in json.dumps(session.history)
    assert [e["text"] for e in session.kept_events()] == ["x" * 1995 + " -" + "y" * 1995]


def test_a_waiting_question_says_what_will_run_until_it_is_answered(open_session):
    session = open_session()
    ask = {"type": "confirm_request", "tool": "run_shell", "args": {"command": "echo Rex"}, "diff": None}
    session._push({**ask, "confirm_id": "1"})
    session._push({"type": "confirm_resolved", "confirm_id": "1", "approved": True, "timed_out": False})
    session._push({**ask, "confirm_id": "2"})
    session.rewrite_shown(lambda text: text.replace("Rex", "-"))
    assert [e["args"]["command"] for e in session.history if "args" in e] == ["echo -", "echo Rex"]
    session._push({"type": "confirm_resolved", "confirm_id": "2", "approved": True, "timed_out": False})
    assert "Rex" not in json.dumps(session.history)


def test_an_answer_does_not_split_the_text_that_streams_meanwhile():
    ask = {"tool": "grep", "args": {}, "confirm_id": "1"}
    told = kept_page.kept([
        {"type": "confirm_request", **ask}, {"type": "token", "text": "I will "},
        {"type": "confirm_resolved", **ask, "approved": True, "timed_out": False},
        {"type": "token", "text": "fix it."}, {"type": "assistant_text", "text": "I will fix it."}])
    assert [e["type"] for e in told] == ["asked", "assistant_text"]
    assert told[1]["text"] == "I will fix it."


def test_a_click_on_keep_fixing_is_kept_as_the_message_it_shows(open_session):
    live = open_session()
    _work(live)
    live._push({"type": "keep_fixing", "id": "abc"})
    live._push({"type": "keep_fixing", "id": None, "started": True})
    live._push({"type": "final", "ok": True, "text": "Done.", "turns": 2, "total_tokens": 9})
    live._push({"type": "keep_fixing", "id": None})
    _saved(live)
    again = open_session()
    again.resume_from_checkpoint(live.checkpoint_id)
    click = {"type": "user", "text": "Keep fixing", "keep_fixing": True, "kept": True}
    assert [e["type"] for e in _shown(again)[-3:]] == ["final", "user", "final"] and _shown(again)[-2] == click
    assert kept_page.kept([{"type": "history", "role": "user", "text": "Keep fixing", "keep_fixing": True}])[0]["keep_fixing"]


def test_steps_that_cannot_be_kept_never_cost_the_conversation(open_session, monkeypatch):
    session = open_session()
    _work(session)
    monkeypatch.setattr(session, "kept_events", lambda: 1 / 0)
    saved = _saved(session)
    assert "page" not in saved and saved["messages"]
    assert not session.checkpoint_degraded


def test_a_session_that_dropped_its_oldest_events_begins_at_a_whole_task(open_session, monkeypatch):
    import localm.plugins.coder.sessions as sessions
    session = open_session()
    for name in ("a", "b", "c"):
        session._push({"type": "user", "text": name})
        session._push({"type": "tool_call", "tool": "grep", "args": {}, "call_id": name})
        session._push({"type": "tool_result", "tool": "grep", "call_id": name, "output": "x"})
    monkeypatch.setattr(sessions, "_QUEUE_MAX", len(session.history))
    session._push({"type": "error", "text": "off"})
    page = session.kept_events()
    assert page[0] == {"type": "earlier"} and page[1]["type"] == "user"
    assert page[-1] == {"type": "error", "text": "off"}


def test_an_undone_change_says_so_at_its_step(open_session):
    live = open_session()
    _work(live)
    assert live.undo()
    [undone] = [e for e in live.history if e["type"] == "undone"]
    [step] = [e for e in live.history if e["type"] == "tool_call" and e["tool"] == "edit_file"]
    assert undone["call_id"] == step["call_id"] and undone["why"] == {"code": "undone"}
    again = open_session()
    again.resume_from_checkpoint(live.checkpoint_id)
    shown = _shown(again)
    assert shown[-1]["type"] == "undone"
    assert shown[-1]["call_id"] == next(e for e in shown if e["type"] == "tool_call")["call_id"]


def test_a_change_to_several_files_that_is_undone_names_its_step_too(open_session, tmp_path):
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")
    session = open_session()
    session.agent._execute_tools([_call("search_replace", pattern="two", replacement="2")], interactive=False)
    assert "2" in (tmp_path / "b.txt").read_text(encoding="utf-8")
    assert session.undo()
    [undone] = [e for e in session.history if e["type"] == "undone"]
    [step] = [e for e in session.history if e["type"] == "tool_call"]
    assert undone["call_id"] == step["call_id"]


def test_a_question_is_kept_with_its_answer_and_an_open_one_is_not():
    ask = {"type": "confirm_request", "tool": "run_shell", "args": {"command": "ls"}, "diff": None,
           "agent": "kid", "note": "WHY", "search_offer": {"services": []}}
    [only] = kept_page.kept([
        {**ask, "confirm_id": "1"}, {**ask, "confirm_id": "2"},
        {"type": "confirm_resolved", "confirm_id": "1", "approved": False, "timed_out": True}])
    assert only == {"type": "asked", "tool": "run_shell", "args": {"command": "ls"}, "agent": "kid",
                    "note": "WHY", "approved": False, "timed_out": True}


def test_a_question_stands_where_it_was_asked_with_the_change_its_step_does_not_hold():
    def asked(cid, step, more):
        return [{"type": "tool_call", "tool": "edit_files", "args": {}, "call_id": step, **more},
                {"type": "confirm_request", "confirm_id": cid, "tool": "edit_files", "args": {},
                 "call_id": step, "diff": "+x"},
                {"type": "user", "text": "wait", "queued": True},
                {"type": "confirm_resolved", "confirm_id": cid, "approved": True, "timed_out": False}]
    told = kept_page.kept(asked("1", "c1", {}) + asked("2", "c2", {"diff": "+x"}))
    assert [e["type"] for e in told] == ["tool_call", "asked", "user"] * 2
    assert told[1]["diff"] == "+x" and "diff" not in told[4]
    assert told[2] == {"type": "user", "text": "wait", "queued": True}


def test_only_what_is_drawn_passes_from_a_file():
    good = {"type": "tool_result", "tool": "web_search", "call_id": "c1", "ok": False, "notice": {"asked": []},
            "kept": False, "extra": 1}
    odd = [{"type": k} for k in ("confirm_request", "job_port", "browser", "closed", "status", "kept_end", 3, None)]
    [passed] = kept_page.played([good, *odd, "text", None, {"type": ["user"]}])
    assert passed == {"type": "tool_result", "tool": "web_search", "call_id": "kept0", "ok": False, "kept": True}
    [damaged] = kept_page.played([{"type": "tool_call", "tool": "grep", "args": "x", "diff": 5, "call_id": ["c"]}])
    assert damaged == {"type": "tool_call", "tool": "grep", "kept": True}
    for broken in (None, "x", 3, {"type": "user"}):
        assert kept_page.played(broken) == []


def test_streamed_text_and_its_correction_are_one_text():
    told = kept_page.kept([
        {"type": "token", "text": "raw <tool"}, {"type": "reasoning", "text": "hm"}, {"type": "token", "text": "_call>"},
        {"type": "assistant_text", "text": "clean"}, {"type": "turn", "turn": 2},
        {"type": "token", "text": "gone"}, {"type": "assistant_text", "text": ""}, {"type": "turn", "turn": 3},
        {"type": "token", "text": "last"}])
    assert [e["text"] for e in told] == ["clean", "last"]


def test_the_limit_keeps_whole_tasks_the_newest_first():
    def task(name, steps):
        events = [{"type": "user", "text": name}]
        for i in range(steps):
            events += [{"type": "tool_call", "tool": "grep", "args": {}, "call_id": f"{name}{i}"},
                       {"type": "tool_result", "tool": "grep", "call_id": f"{name}{i}", "output": "x" * 80}]
        return events
    three = task("a", 2) + task("b", 2) + task("c", 2)
    size = len(json.dumps(kept_page.kept(task("c", 2))))
    assert kept_page.kept(three) == kept_page.kept(three, 10 * size)
    cut = kept_page.kept(three, int(size * 2.5))
    assert [e["text"] for e in cut if e["type"] == "user"] == ["b", "c"] and cut[0] == {"type": "earlier"}
    assert kept_page.kept(cut + task("d", 2), int(size * 2.5))[0] == {"type": "earlier"}
    long = kept_page.kept(task("e", 50), 5 * size)
    assert long[:2] == [{"type": "earlier"}, {"type": "user", "text": "e"}] and long[2]["type"] == "tool_call"
    assert kept_page.kept(long, 5 * size)[:2] == long[:2]
    assert long[-1]["call_id"] == "e49" and len(json.dumps(long)) < 6 * size
    note = {"type": "user", "text": "note", "queued": True}
    noted = kept_page.kept([*task("e", 50), note, *task("f", 1)[1:]], 5 * size)
    assert noted[1]["text"] == "e" and noted[2]["type"] == "tool_call" and note in noted[3:]
    click = {"type": "keep_fixing", "id": None, "started": True}
    fixed = kept_page.kept([*task("e", 5), click, *task("f", 3)[1:]], int(1.9 * size))
    shown = [e["text"] for e in fixed if e["type"] == "user"]
    assert fixed[0] == {"type": "earlier"} and shown == ["e", "Keep fixing"]
    huge = [{"type": "user", "text": "big"}, {"type": "tool_call", "tool": "write_file", "args": {"content": "x" * 999}, "call_id": "h"},
            {"type": "tool_result", "tool": "write_file", "call_id": "h", "ok": True}, {"type": "final", "ok": False}]
    assert kept_page.kept(huge, 500) == [{"type": "earlier"}, huge[0], {"type": "final", "ok": False}]
