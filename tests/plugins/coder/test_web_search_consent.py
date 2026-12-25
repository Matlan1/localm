# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's question before the first web search: which search services to
use.

Real Agent instances, the real ``_execute_tool`` path, the real ``web_search``
tool and a real ``CoderSession``. ``localm.web_retrieval.retrieve`` and the
model backend are stand-ins, so nothing is sent anywhere.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import runner as coder_runner
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.display import search_question
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.coder.tools.agents import inherit_session_state, inherited_child_kwargs
from localm.web_retrieval.consent import ALL_NO_ACCOUNT, OFFER_LINES
from localm.web_retrieval.contracts import SEARCH_OK, EvidenceBundle
from localm.web_retrieval.notice import NO_CHOICE_TEXT, SearchNotice

EVERY = list(ALL_NO_ACCOUNT)


class _Stub:
    model_id = "stub-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def set_tools(self, defs):
        pass


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(h))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


@pytest.fixture
def project(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


@pytest.fixture
def mode(monkeypatch):
    """The network mode, "allow" until a test sets another."""
    current = {"mode": "allow"}
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda: current["mode"])
    return current


@pytest.fixture
def searched(monkeypatch):
    """A stand-in for retrieve; holds the queries it was given."""
    queries: list[str] = []

    def retrieve(query, **kw):
        queries.append(query)
        notice = SearchNotice(answered="wikipedia")
        return EvidenceBundle(query=query, provider="services",
                              search_status=SEARCH_OK, notice=notice)

    monkeypatch.setattr("localm.web_retrieval.retrieve", retrieve)
    return queries


def _config(home: Path, **values) -> None:
    (home / "config.json").write_text(json.dumps(values), encoding="utf-8")


def _chosen(home: Path):
    path = home / "config.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("web_search_services")


def _agent(project: Path, **kw) -> Agent:
    return Agent(_Stub(), cwd=project, **kw)


def _search(query: str = "q") -> ToolCall:
    return ToolCall(name="web_search", args={"query": query}, raw="", start=0, end=0)


class _Handler:
    """A confirm handler that answers the search question with *choice*, or
    refuses when *approve* is False."""

    def __init__(self, choice: str = "all", approve: bool = True):
        self.choice, self.approve = choice, approve
        self.asked: list[str] = []
        self.offers = 0

    def __call__(self, call):
        self.asked.append(call.name)
        question = search_question()
        if question is not None:
            self.offers += 1
            if self.approve:
                question.choice = self.choice
        return self.approve


@pytest.mark.parametrize("net,auto", [("allow", False), ("allow", True),
                                      ("ask", True), ("ask", False)])
def test_asked_once_and_the_choice_is_kept(home, project, mode, searched, net, auto):
    mode["mode"] = net
    handler = _Handler()
    agent = _agent(project, confirm_handler=handler, auto_approve=auto)

    first = agent._execute_tool(_search("one"), interactive=False)

    assert first.ok, first.output
    assert handler.offers == 1 and handler.asked == ["web_search"]
    assert _chosen(home) == EVERY
    agent._untrusted_in_context = False
    second = agent._execute_tool(_search("two"), interactive=False)
    assert second.ok, second.output
    assert handler.offers == 1
    assert searched == ["one", "two"]


def test_asked_after_a_session_allow(home, project, mode, searched):
    mode["mode"] = "ask"
    handler = _Handler()
    agent = _agent(project, confirm_handler=handler)
    agent._session_allowed.add("web_search")

    assert agent._execute_tool(_search(), interactive=False).ok
    assert handler.offers == 1


def test_an_approval_that_showed_no_offer_keeps_no_choice(home, project, mode, searched):
    agent = _agent(project, confirm_handler=lambda call: True)

    assert agent._execute_tool(_search(), interactive=False).ok
    assert _chosen(home) is None


@pytest.mark.parametrize("answer,kept", [("y", EVERY), ("w", ["wikipedia"])])
def test_terminal_yes_and_wikipedia(home, project, mode, searched, monkeypatch,
                                    capsys, answer, kept):
    from localm.plugins.coder import display
    prompts = []

    def read(prompt):
        prompts.append(str(prompt))
        return answer

    monkeypatch.setattr(display.console, "input", read)
    agent = _agent(project, auto_approve=True)

    res = agent._execute_tool(_search(), interactive=True)

    assert res.ok, res.output
    assert _chosen(home) == kept
    assert searched == ["q"]
    assert prompts == ["  [y] search the web  [w] only Wikipedia  "
                       "[n] answer without searching "]
    shown = " ".join(capsys.readouterr().out.split())
    for line in OFFER_LINES:
        assert " ".join(line.split()) in shown


def test_terminal_no_refuses_this_search_and_the_next_one_asks_again(
        home, project, mode, searched, monkeypatch):
    from localm.plugins.coder import display
    answers = iter(["maybe", "n", "w"])
    monkeypatch.setattr(display.console, "input", lambda prompt: next(answers))
    agent = _agent(project, auto_approve=True)

    first = agent._execute_tool(_search(), interactive=True)

    assert first.ok is False
    assert "Rejected by user" in first.output
    assert searched == [] and _chosen(home) is None

    again = agent._execute_tool(ToolCall(name="web_search", args={"query": "other"},
                                         raw="", start=0, end=0), interactive=True)

    assert again.ok, again.output
    assert _chosen(home) == ["wikipedia"]


def test_a_sub_agent_asks_through_its_parent(home, project, mode, searched):
    handler = _Handler(approve=False)
    agent = _agent(project, auto_approve=True, confirm_handler=handler)
    child = Agent(**inherited_child_kwargs(
        agent, backend=_Stub(), cwd=project, name="child", max_turns=1,
        confirm_handler=handler, role=None, verify_cmd=None))
    inherit_session_state(agent, child)

    assert child._execute_tool(_search(), interactive=False).ok is False
    assert len(handler.asked) == 1
    assert searched == []


def test_a_prompt_that_ended_searches_nothing(home, project, mode, searched, monkeypatch):
    from localm.plugins.coder import display

    def gone(prompt):
        raise EOFError

    monkeypatch.setattr(display.console, "input", gone)
    agent = _agent(project)

    res = agent._execute_tool(_search(), interactive=True)

    assert res.ok is False
    assert _chosen(home) is None
    assert searched == []


@pytest.mark.parametrize("config", [
    {"net_search_url": "http://127.0.0.1:9/searx"},
    {"web_search_services": ["wikipedia"]},
])
def test_own_server_or_a_choice_already_made_is_not_asked(
        home, project, mode, searched, config):
    _config(home, **config)
    handler = _Handler()
    agent = _agent(project, confirm_handler=handler)

    assert agent._execute_tool(_search(), interactive=False).ok
    assert handler.asked == []
    assert _chosen(home) == config.get("web_search_services")


def test_a_caller_who_is_not_the_owner_is_not_asked(home, project, mode, searched):
    handler = _Handler()
    agent = _agent(project, confirm_handler=handler)
    agent.may_choose_search = False

    res = agent._execute_tool(_search(), interactive=False)

    assert res.ok, res.output
    assert handler.asked == []
    assert _chosen(home) is None
    assert res.output.startswith(NO_CHOICE_TEXT + "\n"), res.output


def _unattended(project: Path, **kw) -> Agent:
    with patch("localm.plugins.coder.agent.ProjectMap") as project_map:
        project_map.build.return_value.file_count.return_value = 0
        project_map.build.return_value.truncated = False
        return coder_runner.build_agent(
            _Stub(), project, task="do x", max_turns=1, auto_approve=False,
            always_confirm=None, session_mode=_agent(project).mode, **kw)


def test_unattended_under_allow_searches_without_asking(home, project, mode, searched):
    agent = _unattended(project)

    assert agent._execute_tool(_search(), interactive=False).ok
    assert _chosen(home) is None


def test_unattended_under_ask_is_refused_and_names_the_setting(
        home, project, mode, searched):
    mode["mode"] = "ask"
    agent = _unattended(project)

    res = agent._execute_tool(_search(), interactive=False)

    assert res.ok is False
    assert "--allow-network" in res.output, res.output
    assert '"Network tools in unattended coder runs" in Settings' in res.output
    assert agent.denied_unconfirmed == [("web_search", "unconfirmable")]
    assert searched == []


def test_unattended_allowed_runs_without_a_choice(home, project, mode, searched):
    mode["mode"] = "ask"
    agent = _unattended(project, allow_network=True)

    assert agent._execute_tool(_search(), interactive=False).ok
    assert _chosen(home) is None


def test_a_failed_search_carries_the_notice(home, project, monkeypatch):
    from localm.plugins.coder.tools.web import tool_web_search

    def retrieve(query, **kw):
        notice = SearchNotice(chosen=True, services=["parallel"])
        notice.add("parallel", "busy", got_words=True)
        return EvidenceBundle(query=query, provider="services",
                              search_error="some other reason", notice=notice)

    monkeypatch.setattr("localm.web_retrieval.retrieve", retrieve)

    res = tool_web_search(project, "q")

    assert res.ok is False
    notice, failure = res.output.split("\n")[-2:]
    assert "Parallel got your search words." in notice
    assert failure.endswith("Web search failed: some other reason")


def _answered_session(project: Path, **answer):
    session = CoderSession(project, _Stub(), mode="privacy")
    result: list = []
    worker = threading.Thread(target=lambda: result.append(
        session.agent._execute_tool(_search(), interactive=False)))
    worker.start()
    deadline = time.monotonic() + 30
    while not session._pending and time.monotonic() < deadline:
        time.sleep(0.01)
    confirm_id = next(iter(session._pending))
    assert session.answer_confirm(confirm_id, **answer)
    worker.join(30)
    request = next(e for e in session.history if e["type"] == "confirm_request")
    return session, result[0], request


def test_the_result_event_says_who_got_the_words(home, project, mode, monkeypatch):
    _config(home, web_search_services=["parallel", "wikipedia"])
    for error in (None, "some reason"):
        def retrieve(query, error=error, **kw):
            notice = SearchNotice(chosen=True, services=["parallel"], answered="wikipedia")
            notice.add("parallel", "busy", got_words=True)
            return EvidenceBundle(
                query=query, provider="services", notice=notice,
                **({"search_error": error} if error else {"search_status": SEARCH_OK}))

        monkeypatch.setattr("localm.web_retrieval.retrieve", retrieve)
        events: list[dict] = []
        agent = _agent(project, confirm_handler=_Handler(), auto_approve=True)
        agent.on_event = events.append
        agent._execute_tool(_search(), interactive=False)
        (event,) = [e for e in events if e["type"] == "tool_result"]
        assert event["ok"] is (error is None)
        assert event["notice"]["only_wikipedia"] is True
        assert event["notice"]["asked"] == [
            {"service": "parallel", "label": "Parallel", "reason": "busy", "got_words": True}]
        json.dumps(event)


def test_a_list_saved_while_the_question_waits_is_kept_by_the_approval(
        home, project, mode, searched):
    class _SavesFirst(_Handler):
        def __call__(self, call):
            _config(home, web_search_services=["you", "exa"])
            return super().__call__(call)

    agent = _agent(project, confirm_handler=_SavesFirst("all"), auto_approve=True)
    assert agent._execute_tool(_search(), interactive=False).ok
    assert _chosen(home) == ["you", "exa"]


@pytest.mark.parametrize("answer,kept", [
    ({"approved": True, "search_choice": "all"}, EVERY),
    ({"approved": True, "search_choice": "wikipedia"}, ["wikipedia"]),
    ({"approved": True}, None),
    ({"approved": False}, None),
    ({"approved": False, "search_choice": "all"}, None),
])
def test_the_coder_window_asks_and_keeps_the_answer(
        home, project, mode, searched, answer, kept):
    session, res, request = _answered_session(project, **answer)
    try:
        assert res.ok is answer["approved"], res.output
        assert _chosen(home) == kept
        offer = request["search_offer"]
        assert offer["choice_needed"] is True and offer["wikipedia"] is True
        assert [s["label"] for s in offer["services"]] == [
            "Parallel", "Keenable", "Exa", "You.com"]
        assert request["exact"] is True
    finally:
        session.close()
