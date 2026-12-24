# SPDX-License-Identifier: AGPL-3.0-or-later
"""Going on with a task until its tests pass: what the agent does, the one offer of a
session on the page, its route, and the question of a terminal session."""
from __future__ import annotations

import threading
import time

import pytest

import localm.plugins.coder.cli.repl as repl
from localm.plugins.coder.project_checks import NoRunOrder
from localm.plugins.coder.run_end import named_order, no_run_order, order_after
from localm.plugins.coder.sessions import CoderSession, recap_rows
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.plugins.coder.test_run_end import _PY, _PYTEST, _RIGHT, _RUN, _TEST, _WRONG, _go, _sh, _write

# The test run of a project leaves a mark each time.
_COUNTED = _TEST + "\n\ndef test_ran():\n    open('ran.txt', 'a').write('x')\n"
_FILES = {"calc.py": _WRONG, "test_calc.py": _COUNTED}
_READ = _xml("read_file", path="calc.py")
_OTHER_WRONG = _write(_WRONG.replace("a - b", "b - a"))
_FIX = [_READ, _write(_RIGHT), "Fixed.", "Fixed."]
_CHECK = [_PY, "-m", "pytest", "-q"]
_ASK = "run the tests and tell me"


def _runs(folder):
    ran = folder / "ran.txt"
    return len(ran.read_text()) if ran.exists() else 0


def _click(agent, backend, replies, **kwargs):
    """Go on with *replies*; returns the answer and the messages the model got or gave."""
    backend.replies, before = list(replies), len(agent._messages)
    return agent.keep_fixing(**kwargs), [str(m["content"]) for m in agent._messages[before:]]


def _repair(folder):
    (folder / "calc.py").write_text(_RIGHT, encoding="utf-8")


# --------------------------------------------------------------------------- #
#  The agent                                                                   #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("check", [None, _CHECK])
@pytest.mark.parametrize("first, task", [([_OTHER_WRONG, _RUN, *["Done."] * 4], "fix add in calc.py"),
                                         ([_RUN, *["Red."] * 4], _ASK)])
def test_the_failing_tests_run_first_and_the_model_fixes(tmp_path, check, first, task):
    agent, _answer, backend = _go(tmp_path, first, task, _FILES, verify_cmd=check)
    assert agent.may_keep_fixing()
    before = _runs(tmp_path)
    answer, messages = _click(agent, backend, _FIX)
    assert messages[0].startswith("[keep fixing] ") and "test_add" in messages[0]
    assert "" not in messages
    assert _runs(tmp_path) == before + 2, "once before the model works and once after"
    assert agent.last_run_ok and "[tests pass]" in answer and not agent.may_keep_fixing()


@pytest.mark.parametrize("check", [None, _CHECK])
def test_tests_that_pass_by_now_need_no_model(tmp_path, check):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, _RUN, *["Done."] * 4], files=_FILES, verify_cmd=check)
    asked = len(backend.calls)
    _repair(tmp_path)
    answer, _messages = _click(agent, backend, [])
    assert len(backend.calls) == asked
    assert agent.last_run_ok and answer.startswith("Nothing fails any more.") and "[tests pass]" in answer


@pytest.mark.parametrize("check", [None, _CHECK])
def test_a_model_that_changes_nothing_ends_after_one_round(tmp_path, check):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, _RUN, *["Done."] * 4], files=_FILES, verify_cmd=check)
    asked = len(backend.calls)
    answer, _messages = _click(agent, backend, ["I cannot."] * 5)
    assert len(backend.calls) == asked + 1
    assert "[tests fail: test_add in test_calc.py" in answer and agent.may_keep_fixing()


def test_a_red_test_the_check_does_not_include_runs_too(tmp_path):
    files = {**_FILES, "test_b.py": "def test_b():\n    assert False\n"}
    agent, _answer, backend = _go(
        tmp_path, [_sh(f"{_PYTEST} test_b.py"), _OTHER_WRONG, *["Done."] * 4], files=files,
        verify_cmd=[*_CHECK, "test_calc.py"])
    answer, messages = _click(agent, backend, _FIX)
    assert "test_b" in messages[0] and "test_add" in messages[0]
    assert "[tests fail: test_b in test_b.py" in answer and not agent.last_run_ok


def test_a_check_that_cannot_run_any_more_leaves_the_old_output(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, *["Done."] * 4], files=_FILES, verify_cmd=_CHECK)
    agent.verify_cmd = ["npm-is-not-there", "test"]
    answer, messages = _click(agent, backend, ["I cannot."] * 4)
    assert "test_add" in messages[0]
    assert "[tests fail: test_add in test_calc.py" in answer


def test_a_run_that_was_cut_off_is_not_started_again(tmp_path):
    files = {**_FILES, "conftest.py": "import time\ntime.sleep(20)\n"}
    agent, answer, backend = _go(tmp_path, [_sh(_PYTEST, timeout=2), *["Done."] * 4], files=files)
    assert "[the tests did not finish" in answer and agent.may_keep_fixing()
    (tmp_path / "conftest.py").unlink()
    _answer, messages = _click(agent, backend, ["I see."] * 4)
    assert "stopped them before they finished" in messages[0] and _runs(tmp_path) == 0


@pytest.mark.parametrize("repaired", [True, False])
def test_a_red_run_of_localm_itself_runs_again(tmp_path, repaired):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, *["Done."] * 4], files=_FILES)
    (red,) = agent._session_tests.open_reds()
    assert red.tool == "" and _runs(tmp_path) == 1
    if repaired:
        _repair(tmp_path)
    asked = len(backend.calls)
    answer, messages = _click(agent, backend, ["I cannot."] * 4)
    assert _runs(tmp_path) == 2 and len(backend.calls) == asked + (not repaired)
    assert agent.last_run_ok == repaired
    if repaired:
        assert answer.startswith("Nothing fails any more.") and "[tests pass]" in answer
    else:
        assert "(test_calc.py) were run and they fail:\ntest_calc.py (exit 1):" in messages[0]
        assert "[tests fail: test_add in test_calc.py, after 1 attempt to fix it]" in answer


def test_a_no_to_the_checks_of_the_project_holds_for_localms_own_run(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, *["Done."] * 4], files=_FILES)
    agent._verify_refusal = lambda *_args: "the user declined to run it"
    answer, _messages = _click(agent, backend, ["I see."] * 4)
    assert _runs(tmp_path) == 1 and "not run again: it was not allowed" in answer


# It sleeps while slow.txt is there.
_SLOW = ("import os\nimport time\n\n\ndef test_fast():\n    pass\n\n\ndef test_slow():\n    print('waiting')\n"
         "    if os.path.exists('slow.txt'):\n        time.sleep(20)\n")


@pytest.mark.parametrize("check, settled", [(None, False), ([*_CHECK, "test_calc.py"], False), (_CHECK, True)])
def test_a_cut_run_beside_a_red_one_stays_open_until_its_tests_ran(tmp_path, check, settled):
    agent, _answer, backend = _go(
        tmp_path, [_sh(f"{_PYTEST} test_calc.py"), _sh(f"{_PYTEST} -s slow_test.py", timeout=3), *["Red."] * 4],
        _ASK, {**_FILES, "slow_test.py": _SLOW, "slow.txt": ""}, verify_cmd=check)
    _repair(tmp_path)
    (tmp_path / "slow.txt").unlink()
    asked = len(backend.calls)
    answer, messages = _click(agent, backend, ["I see."] * 4)
    assert ("stopped them before they finished" in messages[0]) != settled
    assert ("[the tests did not finish" in answer) != settled
    assert agent.last_run_ok == settled and len(backend.calls) == asked + (not settled)


_CUT_FILE = _sh(f"{_PYTEST} -s slow_test.py", timeout=3)
_CUT_ALL = _sh(f"{_PYTEST} -s", timeout=5)


@pytest.mark.parametrize("cut, own_run, finished", [
    (_CUT_FILE, None, False), (_CUT_FILE, "slow_test.py::test_fast", True),
    (_CUT_ALL, None, False), (_CUT_ALL, "test_calc.py slow_test.py::test_fast", True)])
def test_a_fixed_test_does_not_settle_the_cut_run(tmp_path, cut, own_run, finished):
    agent, _answer, backend = _go(tmp_path, [_sh(f"{_PYTEST} test_calc.py"), cut, *["Red."] * 4], _ASK,
                                  {**_FILES, "slow_test.py": _SLOW, "slow.txt": ""})
    runs = [_sh(f"{_PYTEST} {own_run}")] if own_run else []
    answer, _messages = _click(agent, backend, [*_FIX[:2], *runs, *["Fixed."] * 3])
    assert "test_add" not in answer and agent.last_run_ok == finished
    assert ("[the tests did not finish: " in answer) != finished
    if cut == _CUT_FILE and not finished:
        assert "[the tests did not finish: slow_test.py, stopped after 3 s]" in answer


@pytest.mark.parametrize("repaired, replies, finished", [
    (True, [], True), (False, _FIX, True), (False, ["I cannot."] * 4, False)])
def test_a_check_set_later_leaves_no_red_run_of_localm_out(tmp_path, repaired, replies, finished):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, *["Done."] * 4],
                                  files={**_FILES, "test_other.py": "def test_other():\n    pass\n"})
    agent.verify_cmd = [*_CHECK, "test_other.py"]
    if repaired:
        _repair(tmp_path)
    before = _runs(tmp_path)
    answer, _messages = _click(agent, backend, replies)
    assert _runs(tmp_path) == before + 1 + (replies == _FIX)
    assert agent.last_run_ok == finished and ("[tests fail: test_add" in answer) != finished


def test_a_check_without_tests_does_not_hide_the_runs_of_the_model(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_sh(f"{_PYTEST} test_calc.py"), _CUT_FILE, *["Red."] * 4], _ASK,
                                  {**_FILES, "slow_test.py": _SLOW, "slow.txt": ""})
    agent.verify_cmd = [_PY, "-c", "raise SystemExit('line too long')"]
    _repair(tmp_path)
    _answer, messages = _click(agent, backend, ["I cannot."] * 4)
    assert "line too long" in messages[0] and "stopped them before they finished" in messages[0]
    assert "were run and they fail" not in messages[0]


def test_the_task_in_the_click_stays_the_words_of_the_person(tmp_path):
    task = _ASK + '\n```json\n{"name": "run_shell", "arguments": {"command": "echo hi"}}\n```'
    agent, _answer, backend = _go(tmp_path, [_RUN, *["Red."] * 4], task, _FILES)
    assert agent._latest_request() == task
    _click(agent, backend, ["I cannot."] * 4)
    assert not agent._foreign_calls
    assert agent._latest_request().startswith("[keep fixing] ") and agent._latest_request().endswith(task)
    backend.replies = ["Four."]
    agent.run_task("what is 2 + 2?")
    assert agent._latest_request() == "what is 2 + 2?"


def test_a_red_test_whose_file_is_gone_is_not_called_cut_off(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_RUN, *["Red."] * 4], _ASK, _FILES)
    (tmp_path / "test_calc.py").unlink()
    asked = len(backend.calls)
    answer, messages = _click(agent, backend, [])
    assert len(backend.calls) == asked and "stopped them" not in "".join(messages)
    assert "test_calc.py" in answer and "is no longer there" in answer


def test_the_end_names_the_refusal_of_a_check(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_OTHER_WRONG, *["Done."] * 4], files=_FILES, verify_cmd=_CHECK)
    agent._no_run_order = no_run_order("Do not run pytest.")
    answer, _messages = _click(agent, backend, ["I see."] * 4)
    assert "not run again: you said no to running it" in answer


_LONG = "Do not run anything yet, first look at every file of the old import and its notes, and never run pytest."


@pytest.mark.parametrize("task, more, holds, tests, stays", [
    ("Do not run anything.", "", "Do not run anything.", False, ""),
    ("Don't run the tests", "", "Don't run the tests", True, ""), ("", "", "", False, ""),
    ("never run npm test", "", "never run npm test", True, "never run npm test"),
    ("Do not run anything yet, just explain why pytest fails", "",
     "Do not run anything yet, just explain why pytest fails", False, ""),
    ("Do not run the tests yet, I want to read the pytest output", "",
     "Do not run the tests yet, I want to read the pytest output", True, ""),
    ("Do not run pytest. Do not run anything yet.", "", "Do not run anything yet.", False, "Do not run pytest."),
    ("Do not run the tests yet, and never run pytest", "", "Do not run the tests yet, and never run pytest", True,
     "never run pytest"),
    (_LONG, "", _LONG[:77] + "...", False, "never run pytest."),
    ("Do not run pytest.", "stop, do not run anything", "do not run anything", False, "Do not run pytest."),
    ("Do not run anything.", "and never run pytest", "Do not run anything.", False, "never run pytest"),
    ("Do not run pytest.", "Now run the tests.", "", False, "")])
def test_a_general_and_a_named_order_hold_together(task, more, holds, tests, stays):
    order = order_after(more, no_run_order(task))
    assert (order.words, order.tests, bool(order)) == (holds, tests, bool(holds))
    assert named_order(order).words == stays
    assert named_order(order_after("do not run anything", named_order(order))).words == stays


@pytest.mark.parametrize("words, heard", [
    ("pytest", True), ("unittest", True), ("npm test", True), ("cargo nextest", True), ("vitest run", True),
    ("PHPUnit", True), ("rspec", True), ("ctest", True), ("make check", True), ("dotnet test", True),
    ("node --test", True), ("pytest -x", True), ("go", False), ("make", False), ("dotnet", False), ("node", False), ("cargo", False),
    ("npm run test", False), ("test_calc.py", False), ("pytest twice", False), ("prettier", False),
    ("go twice", False)])
def test_every_test_tool_of_the_table_can_be_forbidden_by_name(words, heard):
    order = no_run_order(f"Fix add, but do not run {words}.")
    assert (order.words, order.named) == ((f"do not run {words}.",) * 2 if heard else ("", ""))
    assert not order or order.tests


@pytest.mark.parametrize("more, allowed", [("", True), ("stop, do not run anything", False)])
def test_a_later_order_to_run_nothing_stops_the_linter_too(tmp_path, more, allowed):
    agent, _answer, _backend = _go(tmp_path, ["Done."] * 3, "fix add in calc.py but do not run pytest", _FILES)
    agent._no_run_order = order_after(more, agent._no_run_order)
    refusal = agent._verify_refusal("lint: calc.py", False, "lint")
    assert isinstance(refusal, NoRunOrder) != allowed


@pytest.mark.parametrize("words, runs", [("Do not touch calc.py yet, just run the tests.", 2),
                                         ("fix add in calc.py. Do not run pytest.", 0)])
def test_an_order_to_wait_is_over_and_a_named_one_holds(tmp_path, words, runs):
    agent, _answer, backend = _go(tmp_path, [_sh(_PYTEST), *["Red."] * 4], words, _FILES)
    before = _runs(tmp_path)
    _answer, messages = _click(agent, backend, _FIX)
    assert messages[0].count(words) == 1 and "still holds" in messages[0]
    assert "Leave these alone" not in messages[0]
    assert _runs(tmp_path) == before + runs


def test_a_command_the_person_refused_is_not_started(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_RUN, *["Red."] * 4], _ASK, _FILES)
    from localm.plugins.coder.agent.execution import _test_key
    (red,) = agent._session_tests.open_reds()
    call = type("Call", (), {"name": red.tool, "args": dict(red.args)})
    agent._refused_tests[_test_key(call)] = "you said no to running it"
    before = _runs(tmp_path)
    answer, _messages = _click(agent, backend, ["I see."] * 4)
    assert _runs(tmp_path) == before and "you said no to running it" in answer


def test_the_turn_limit_is_new(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_RUN, "Red."], _ASK, _FILES, max_turns=2)
    assert agent._run_end.end == "not finished" and agent.may_keep_fixing()
    _click(agent, backend, _FIX)
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == _RIGHT


@pytest.mark.parametrize("name, value", [("restricted", True), ("dry_run", True), ("patch_mode", True)])
def test_no_offer_where_nothing_can_be_fixed(tmp_path, name, value):
    agent, _answer, _backend = _go(tmp_path, [_RUN, *["Red."] * 4], _ASK, _FILES)
    assert agent.may_keep_fixing()
    setattr(agent, name, value)
    assert not agent.may_keep_fixing()


def test_a_run_that_raises_leaves_the_end_as_it_was(tmp_path):
    agent, _answer, backend = _go(tmp_path, [_RUN, *["Red."] * 4], _ASK, _FILES)

    def _gone(*_args, **_kwargs):
        raise RuntimeError("no model is loaded")
    backend.chat = _gone
    with pytest.raises(RuntimeError, match="no model is loaded"):
        agent.keep_fixing()
    assert agent.may_keep_fixing()


# --------------------------------------------------------------------------- #
#  The session of the page                                                     #
# --------------------------------------------------------------------------- #

def _session(tmp_path, replies, task=_ASK, **kwargs):
    for name, text in {"calc.py": _WRONG, "test_calc.py": _TEST}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    session = CoderSession(cwd=tmp_path, backend=_Backend(replies), auto_approve=True, auto_verify=False, **kwargs)
    assert session.send_message(task) == "started"
    return _settled(session)


def _settled(session):
    session._thread.join(60)
    assert not session.busy
    return session


def _offers(session):
    return [(e["id"], e.get("started", False)) for e in session.history if e["type"] == "keep_fixing"]


def test_one_offer_starts_one_run(tmp_path):
    session = _session(tmp_path, [_RUN, "Red.", *_FIX])
    ((offer, _started),) = _offers(session)
    barrier, taken = threading.Barrier(6), []

    def _press():
        barrier.wait()
        taken.append(session.keep_fixing(offer))
    presses = [threading.Thread(target=_press) for _ in range(6)]
    for press in presses:
        press.start()
    for press in presses:
        press.join()
    _settled(session)
    assert sorted(taken) == [False] * 5 + [True]
    assert _offers(session) == [(offer, False), (None, True)]
    finals = [e for e in session.history if e["type"] == "final"]
    assert [e["end"] for e in finals] == ["tests fail", "finished"]
    assert finals[-1]["changed_files"] == ["calc.py"]
    assert not session.keep_fixing(offer) and not session.keep_fixing("")


def test_an_old_offer_starts_nothing_after_a_newer_one(tmp_path):
    session = _session(tmp_path, [_RUN, "Red.", *["I cannot."] * 6])
    first = session._fix_id
    assert session.keep_fixing(first)
    _settled(session)
    assert session._fix_id not in (None, first)
    assert not session.keep_fixing(first) and not session.keep_fixing("")
    assert not session.busy


def test_a_new_message_takes_the_offer_back(tmp_path):
    session = _session(tmp_path, [_RUN, "Red.", "Four."])
    offer = _offers(session)[0][0]
    session.send_message("what is 2 + 2?")
    _settled(session)
    assert _offers(session) == [(offer, False), (None, False)]
    order = [e["type"] for e in session.history if e["type"] in ("final", "keep_fixing", "user")]
    assert order == ["user", "final", "keep_fixing", "keep_fixing", "user", "final"]
    assert not session.keep_fixing(offer)


def test_undo_and_another_folder_take_the_offer_back(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    session = _session(tmp_path / "a", [_READ, _OTHER_WRONG, _RUN, *["Red."] * 3], "fix add in calc.py")
    assert session._fix_id
    assert session.undo() and session._fix_id is None
    session = _session(tmp_path / "b", [_RUN, "Red."])
    assert session._fix_id
    assert session.set_cwd(tmp_path / "a") and session._fix_id is None


def test_plan_mode_hides_the_offer_while_it_is_on(tmp_path):
    session = _session(tmp_path, [_RUN, "Red."])
    session.agent.set_plan_mode(True)
    session.say_offer()
    assert session._fix_id is None
    session.agent.set_plan_mode(False)
    session.say_offer()
    assert session._fix_id and [bool(offer) for offer, _s in _offers(session)] == [True, False, True]


def test_a_start_that_fails_gives_the_offer_back(tmp_path):
    session = _session(tmp_path, [_RUN, "Red."])
    first = session._fix_id

    def _gone(*_args, **_kwargs):
        raise RuntimeError("no model is loaded")
    session.agent.backend.chat = _gone
    assert session.keep_fixing(first)
    _settled(session)
    assert [e["text"] for e in session.history if e["type"] == "error"] == ["RuntimeError: no model is loaded"]
    assert session._fix_id not in (None, first)


def test_stop_during_the_first_test_run_ends_it(tmp_path):
    session = _session(tmp_path, [_RUN, "Red.", "never asked"])
    (tmp_path / "conftest.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    asked = len(session.agent.backend.calls)
    assert session.keep_fixing(session._fix_id)
    deadline = time.monotonic() + 30
    while not any("tests again" in str(e.get("text")) for e in session.history) and time.monotonic() < deadline:
        time.sleep(0.05)
    session.stop()
    _settled(session)
    assert len(session.agent.backend.calls) == asked and session._fix_id is None
    assert [e["end"] for e in session.history if e["type"] == "final"][-1] == "stopped"


@pytest.mark.parametrize("work", ["set_cwd", "undo", "compact"])
def test_nothing_starts_while_the_session_itself_changes(tmp_path, monkeypatch, work):
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    session = _session(tmp_path / "old", [_RUN, "Red.", "Four."])
    offer, seen = session._fix_id, []

    def _slow(*_args):
        seen.append((session.keep_fixing(offer), session.send_message("what is 2 + 2?"), session.busy))
        seen.append(len(session.agent.backend.calls))
    monkeypatch.setattr(session.agent, work, _slow)
    getattr(session, work)(*[tmp_path / "new"] * (work == "set_cwd"))
    _settled(session)
    assert seen == [(False, "queued", True), 2]
    assert [e["end"] for e in session.history if e["type"] == "final"] == ["tests fail", "finished"]


def test_plan_mode_switched_off_during_other_work_gives_the_offer_back(tmp_path, monkeypatch):
    session = _session(tmp_path, [_RUN, "Red."])

    def _toggle():
        for on in (True, False):
            session.agent.set_plan_mode(on)
            session.say_offer()
        assert session._fix_id is None
        return False
    monkeypatch.setattr(session.agent, "compact", _toggle)
    session.compact()
    assert session._fix_id


def test_the_records_call_the_click_keep_fixing(tmp_path):
    session = _session(tmp_path, [_RUN, "Red.", "I cannot.", "I cannot."])
    assert session.keep_fixing(session._fix_id)
    _settled(session)
    rows = recap_rows(session.agent._messages, {"run_tests"})
    assert [row for row in rows if row["role"] == "user"] == [
        {"role": "user", "text": _ASK}, {"role": "user", "text": "Keep fixing", "keep_fixing": True}]
    text = session.agent._write_session_markdown(tmp_path / "out.md").read_text(encoding="utf-8")
    assert "**You**: Keep fixing\n" in text and "[keep fixing]" not in text


def test_the_route_starts_the_run_once(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from tests.test_coder_cli_gui_parity import _owner
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = client.post("/api/coder/sessions", headers=owner, json={"cwd": str(proj)}).json()["id"]
        url, session = f"/api/coder/sessions/{sid}/keep-fixing", app.state.coder_sessions.get(sid)
        assert client.post(url, headers=owner, json={"id": "x"}).status_code == 409
        started = []
        monkeypatch.setattr(session.agent, "may_keep_fixing", lambda: not started and not session.agent.plan_mode)
        monkeypatch.setattr(session.agent, "keep_fixing", lambda: started.append(1) or "Done.")
        session._fix_open = True
        session.say_offer()
        settings = f"/api/coder/sessions/{sid}/settings"
        assert client.post(settings, headers=owner, json={"plan_mode": True}).status_code == 200
        assert session._fix_id is None
        client.post(settings, headers=owner, json={"plan_mode": False})
        offer = session._fix_id
        assert client.post(url, json={"id": offer}).status_code == 401
        answers = [client.post(url, headers=owner, json={"id": offer}) for _ in range(2)]
        _settled(session)
        assert [a.status_code for a in answers] == [200, 409] and started == [1]
        assert client.post("/api/coder/sessions/gone/keep-fixing", headers=owner,
                           json={"id": offer}).status_code == 404
        assert client.delete(f"/api/coder/sessions/{sid}", headers=owner).status_code == 200


# --------------------------------------------------------------------------- #
#  The terminal session                                                        #
# --------------------------------------------------------------------------- #

_KEEP = "<keep fixing>"


@pytest.mark.parametrize("typed, terminal, ahead, asked, ran", [
    ("y", True, False, True, [_ASK, _KEEP]),
    ("YES", True, False, True, [_ASK, _KEEP]),
    ("n", True, False, True, [_ASK]),
    ("", True, False, True, [_ASK]),
    ("what is 2 + 2?", True, False, True, [_ASK, "what is 2 + 2?"]),
    ("y", False, False, False, [_ASK, "y"]),
    ("y", True, True, False, [_ASK, "y"])])
def test_the_question_of_a_terminal_session(tmp_path, monkeypatch, typed, terminal, ahead, asked, ran):
    for name, text in {"calc.py": _WRONG, "test_calc.py": _TEST}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_RUN, "Red.", "Four."]))
    lines, said, done = [_ASK, typed], [], []
    chat = agent.chat

    def _chat(text, **kwargs):
        done.append(text)
        return chat(text, **kwargs)

    def _read():
        if not lines:
            raise EOFError
        return lines.pop(0), []
    monkeypatch.setattr(agent, "chat", _chat)
    monkeypatch.setattr(agent, "keep_fixing", lambda **_k: done.append(_KEEP))
    monkeypatch.setattr(repl, "_read_input", _read)
    monkeypatch.setattr(repl, "_setup_readline", lambda _agent: None)
    monkeypatch.setattr(repl, "_stdin_has_buffered_data", lambda: ahead)
    monkeypatch.setattr(repl, "print_info", lambda text, **_k: said.append(text))
    monkeypatch.setattr(repl.sys, "stdin", type("Input", (), {"isatty": lambda self: terminal})())
    repl._repl(agent)
    assert done == ran
    assert [s for s in said if "Keep fixing" in s] == ["Tests fail: test_add. Keep fixing? [y/N]"] * asked


def test_the_terminal_asks_again_after_a_start_that_failed(tmp_path, monkeypatch):
    for name, text in {"calc.py": _WRONG, "test_calc.py": _TEST}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_RUN, "Red."]))
    lines, said = [_ASK, "y", "n"], []

    def _read():
        if not lines:
            raise EOFError
        if len(lines) == 2:
            agent.backend.chat = _gone
        return lines.pop(0), []

    def _gone(*_args, **_kwargs):
        raise RuntimeError("no model is loaded")
    monkeypatch.setattr(repl, "_read_input", _read)
    monkeypatch.setattr(repl, "_setup_readline", lambda _agent: None)
    monkeypatch.setattr(repl, "_stdin_has_buffered_data", lambda: False)
    monkeypatch.setattr(repl, "print_info", lambda text, **_k: said.append(text))
    monkeypatch.setattr(repl.sys, "stdin", type("Input", (), {"isatty": lambda self: True})())
    repl._repl(agent)
    assert len([s for s in said if "Keep fixing" in s]) == 2
