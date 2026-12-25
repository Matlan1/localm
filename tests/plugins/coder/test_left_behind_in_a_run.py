# SPDX-License-Identifier: AGPL-3.0-or-later
"""A whole task of the coder that takes a name away: what the model is told after the edit
and before the end, and what the person reads under the answer."""

from __future__ import annotations

import json
import logging
from unittest.mock import patch

import pytest

from localm.audit import SessionMode
from localm.plugins.coder.run_end import FINISHED, Facts, decide

FILES = {"src/cart.py": "class Cart:\n    def total(self):\n        return 1\n",
         "src/bill.py": "from cart import Cart\n\nprint(Cart.total)\n",
         "src/shop.py": "from cart import Cart\n\n\ndef due(c):\n    return c.total()\n",
         "other/bill.py": "from cart import Cart\n\nprint(Cart.total)\n"}
NOTE, ASKED, MAY_ASKED = "[left behind]", "You took `total` away, and these places still use the old name. Change them, but none that the task tells you to leave alone:", "These may mean `total`, which you took away"
FACT = "a name that was taken away still stands at: "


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

    def _make(**kwargs):
        from localm.plugins.coder.agent import Agent
        project = tmp_path / "project"
        for name, text in FILES.items():
            (project / name).parent.mkdir(parents=True, exist_ok=True)
            (project / name).write_text(text, encoding="utf-8", newline="\n")
        agent = Agent(_StubBackend(), cwd=project, auto_approve=True, self_verify=False,
                      **{"mode": SessionMode.PRIVACY, **kwargs})
        agent.can_force_tool_calls = lambda: False
        return agent
    return _make


def _call(name: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "args": args}) + "\n</tool_call>\n"


def _edit(path, old, new):
    return _call("edit_file", path=path, old=old, new=new)


RENAME = _edit("src/cart.py", "def total", "def subtotal")
BILL, SHOP, OTHER = (_edit(path, old, old.replace("total", "subtotal")) for path, old in (
    ("src/bill.py", "print(Cart.total)"), ("src/shop.py", "c.total()"), ("other/bill.py", "print(Cart.total)")))


def _run(agent, replies, last="Done.", task="Rename total of Cart to subtotal") -> str:
    left = iter(replies)

    def _reply(*_args, **_kwargs):
        agent._reply_finish = "stop"
        return next(left, last)
    with patch.object(agent, "_call_llm", side_effect=_reply):
        return agent.run_task(task)


def _told(agent, words) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user" and words in str(m["content"])]


def test_the_model_is_told_after_the_edit_and_asked_once_before_the_end(make):
    agent = make()
    answer = _run(agent, [RENAME, "All done.", BILL, OTHER, SHOP])
    assert "still named at: other/bill.py:3, src/bill.py:3; may be meant at: src/shop.py:5." in _told(agent, "is no longer declared")[0]
    asked = _told(agent, ASKED)
    assert len(asked) == 1 and "- src/bill.py line 3: print(Cart.total)" in asked[0]
    assert MAY_ASKED in asked[0] and "- src/shop.py line 5: return c.total()" in asked[0]
    assert "`total`: none left." in _told(agent, "none left")[-1]
    assert FACT not in answer and agent._run_end.tests()["named"] == [] and agent._run_end.end == FINISHED


@pytest.mark.parametrize("replies,last,fact", [
    ([RENAME, "All done."], "Done.", "other/bill.py:3; src/bill.py:3"), ([RENAME, "All done.", BILL], "Done.", "other/bill.py:3"),
    ([RENAME, "All done.", BILL, OTHER], "Done.", ""), ([RENAME, "All done."], "[not needed] They call the old one on purpose.", "")])
def test_what_is_left_stands_under_the_answer_and_fails_no_run(make, replies, last, fact):
    agent = make()
    answer = _run(agent, replies, last=last)
    assert len(_told(agent, ASKED)) == 1
    assert (f"[{FACT}{fact}]" in answer) if fact else FACT not in answer
    assert agent._run_end.end == FINISHED and agent._run_end.tests()["left"] == []


def test_a_place_that_a_command_changed_is_not_asked_about(make):
    agent = make()
    left = iter([RENAME, "All done."])

    def _reply(*_args, **_kwargs):
        agent._reply_finish = "stop"
        reply = next(left, "Done.")
        if reply == "All done.":
            for name in ("src/bill.py", "other/bill.py", "src/shop.py"):
                (agent.cwd / name).write_text("x = 1\n", encoding="utf-8")
        return reply
    with patch.object(agent, "_call_llm", side_effect=_reply):
        answer = agent.run_task("Rename total of Cart to subtotal")
    assert not _told(agent, ASKED) and FACT not in answer


@pytest.mark.parametrize("call", [
    _call("edit_files", edits=[{"path": "src/cart.py", "old": "def total", "new": "def subtotal"}, {"path": "src/bill.py", "old": "print(Cart.total)", "new": "print(Cart.subtotal)"}]),
    _call("search_replace", pattern="total", replacement="subtotal", glob="src/cart.py"),
    _call("write_file", path="src/cart.py", content="class Cart:\n    def subtotal(self):\n        return 1\n")], ids=["edit_files", "search_replace", "write_file"])
def test_every_tool_that_writes_says_it(make, call):
    agent = make()
    _run(agent, [_call("read_file", path="src/cart.py"), call])
    said = _told(agent, NOTE)
    assert len(said) == 1 and "other/bill.py:3" in said[0] and ("src/bill.py:3" in said[0]) == ("edit_files" not in call)


def test_a_look_before_a_change_says_nothing(make):
    agent = make()
    _run(agent, [_call("search_replace", pattern="total", replacement="subtotal", glob="src/cart.py", dry_run=True)])
    assert not _told(agent, NOTE) and not _told(agent, ASKED)


def test_a_session_with_a_scope_hears_only_the_number_of_what_lies_outside(make):
    agent = make(scope="src/**")
    answer = _run(agent, [RENAME, "All done."])
    said = _told(agent, NOTE)[0] + _told(agent, ASKED)[0] + answer
    assert "1 more outside of this session's scope" in said and "src/bill.py" in said and "other/bill.py" not in said


@pytest.mark.parametrize("more", [{"restricted": True}, {"verify_off": True}])
def test_without_the_checks_before_the_end_only_the_note_is_left(make, more):
    agent = make()
    for name, value in more.items():
        setattr(agent, name, value)
    answer = _run(agent, [RENAME, "All done."])
    assert _told(agent, NOTE) and not _told(agent, ASKED) and FACT not in answer


def test_the_next_task_starts_without_the_names_of_the_last(make):
    agent = make()
    _run(agent, [RENAME, "All done."])
    answer = _run(agent, [], last="Four.", task="What is two and two?")
    assert FACT not in answer and len(_told(agent, ASKED)) == 1


def test_a_look_that_breaks_takes_nothing_from_the_edit(make, monkeypatch, caplog):
    from localm.plugins.coder.left_behind import LeftBehind
    monkeypatch.setattr(LeftBehind, "after", lambda *a, **k: 1 / 0)
    agent = make()
    with caplog.at_level(logging.WARNING):
        _run(agent, [RENAME])
    assert "subtotal" in (agent.cwd / "src/cart.py").read_text(encoding="utf-8")
    assert "Replaced 1 occurrence" in _told(agent, "edit_file")[0]
    assert any("names left behind" in record.getMessage() for record in caplog.records)


def test_many_places_are_named_in_short_at_the_end():
    end = decide(Facts(delivered=True, named=tuple(f"f{i}.py:1" for i in range(13))))
    assert end.end == FINISHED and "f9.py:1 and 3 more]" in end.notes() and "f10.py" not in end.notes()


def test_the_page_gets_the_places_and_only_open_ones_are_a_warning(make):
    agent, results = make(), []
    agent.on_event = lambda event: results.append(event) if "warnings" in event or event["type"] == "step_end" else None
    _run(agent, [RENAME, "All done."])
    assert agent._run_end.tests()["named"] == ["other/bill.py:3", "src/bill.py:3"]
    assert "unless the task tells you to leave them" in _told(agent, NOTE)[0]
    agent = make()
    agent.on_event = lambda event: results.append(event) if "warnings" in event or event["type"] == "step_end" else None
    results.clear()
    _run(agent, [RENAME, BILL, OTHER, SHOP])
    codes = [[warning["code"] for warning in event.get("warnings") or ()] for event in results]
    assert "definition_gone" in codes[0] and "definition_gone" not in codes[-1]


def test_a_task_that_goes_on_keeps_the_names(make):
    agent = make()
    _run(agent, [RENAME, "All done."])
    kept = agent._names_left
    with patch.object(agent, "_call_llm", return_value="Done."):
        agent.continue_task("Go on")
    assert agent._names_left is kept and agent._run_end.tests()["named"] == ["other/bill.py:3", "src/bill.py:3"]
