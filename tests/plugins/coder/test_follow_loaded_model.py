# SPDX-License-Identifier: AGPL-3.0-or-later
"""An agent whose backend follows the model of its server takes over a model that was
loaded meanwhile before its next request, in the middle of a task too."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests._thread_sleep import own_thread_only


class _Server:
    """A backend whose server has *model* in use; each reply may load another one."""
    native_tools = False
    supports_grammar = False
    last_usage: dict = {}
    last_reasoning = ""

    def __init__(self, windows: dict, replies: list, follows: bool = True):
        self.model_id = "a"
        self.in_use = "a"
        self.windows, self.replies = windows, list(replies)
        self.asked: list = []
        if follows:
            self.model_source = lambda: self.in_use

    def set_model(self, model: str) -> None:
        self.model_id = model

    def set_tools(self, tool_defs):
        pass

    def context_capacity(self):
        return self.windows[self.model_id]

    def chat_stream(self, messages, on_reasoning=None, **kwargs):
        yield self.chat(messages, **kwargs)

    def chat(self, messages, **kwargs):
        self.asked.append((self.model_id, self.context_capacity()))
        text, self.in_use = self.replies.pop(0) if self.replies else ("Fine.", self.in_use)
        return text


def _agent(tmp_path, backend):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as project_map, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        project_map.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path)


READ = '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>'


@pytest.mark.parametrize("follows,second", [(True, ("b", 9000)), (False, ("a", 32000))])
def test_the_next_step_of_a_task_asks_the_model_that_was_loaded_meanwhile(tmp_path, follows, second):
    (tmp_path / "a.txt").write_text("hello\n")
    backend = _Server({"a": 32000, "b": 9000}, [(READ, "b"), ("The file says hello.", "b")], follows)
    agent = _agent(tmp_path, backend)
    told: list = []
    agent.on_model_followed = told.append
    result = agent.run_task("What does a.txt say?")
    assert backend.asked[:2] == [("a", 32000), second]
    assert told == (["b"] if follows else [])
    assert "hello" in str(result)


def test_the_history_is_shortened_for_the_smaller_window_before_the_request(tmp_path):
    backend = _Server({"a": 32000, "b": 4000}, [("Fine.", "b"), ("Fine.", "b")])
    agent = _agent(tmp_path, backend)
    agent.run_task("Hello.")
    seen: list = []
    agent._maybe_compact = lambda interactive: seen.append(agent._known_ctx_window())
    agent.run_task("Go on.")
    assert seen and set(seen) == {4000}


def test_a_step_waits_while_the_model_is_being_changed(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import session
    (tmp_path / "a.txt").write_text("hello\n")
    backend = _Server({"a": 32000, "b": 9000}, [(READ, "a"), ("The file says hello.", "b")])
    looks = iter([None, "b", "b", "b", None])
    backend.model_changing = lambda: next(looks, None)
    waited: list = []

    def sleep(_seconds):
        waited.append(len(backend.asked))
        backend.in_use = "b"
    monkeypatch.setattr(session.time, "sleep", own_thread_only(sleep))
    agent = _agent(tmp_path, backend)
    said: list = []
    agent.on_event = lambda event: said.append(event)
    agent.run_task("What does a.txt say?")
    assert waited and set(waited) == {1}
    assert backend.asked[:2] == [("a", 32000), ("b", 9000)]
    [status] = [event for event in said if event["type"] == "status"]
    assert status["code"] == "waiting_for_model" and status["args"] == {"model": "b"}


def test_a_stop_ends_the_wait_for_the_model(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import session
    backend = _Server({"a": 32000}, [])
    backend.model_changing = lambda: "b"
    agent = _agent(tmp_path, backend)
    monkeypatch.setattr(session.time, "sleep",
                        own_thread_only(lambda _seconds: agent.request_stop()))
    agent.run_task("Hello.")
    assert backend.asked == []


def test_a_stop_during_the_wait_leaves_the_history_as_it_is(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import session
    backend = _Server({"a": 32000}, [])
    agent = _agent(tmp_path, backend)
    for text in ("One.", "Two.", "Three."):
        agent.run_task(text)
    asked, kept = len(backend.asked), len(agent._messages)
    backend.model_changing = lambda: "b"
    monkeypatch.setattr(session.time, "sleep",
                        own_thread_only(lambda _seconds: agent.request_stop()))
    assert agent.compact() is False
    assert (len(backend.asked), len(agent._messages)) == (asked, kept)


def test_only_a_following_backend_says_so_to_its_server():
    from localm.audit import FOLLOW_MODEL_HEADER
    from localm.plugins.coder.backends import http
    backend = http.HTTPBackend("http://127.0.0.1:9/v1", "a", localm_server=True)
    assert FOLLOW_MODEL_HEADER not in backend._headers()
    backend.model_source = lambda: "b"
    backend.model_changing = lambda: "b"
    assert backend._headers()[FOLLOW_MODEL_HEADER] == "1"
    assert backend._asked_model() == "b"


def test_shortening_by_hand_takes_the_loaded_model_first(tmp_path):
    backend = _Server({"a": 32000, "b": 4000}, [])
    agent = _agent(tmp_path, backend)
    backend.in_use = "b"
    agent.compact()
    assert agent._model_name == backend.model_id == "b"


def test_counting_the_prompt_names_the_loaded_model():
    from localm.plugins.coder.backends import http
    backend = http.HTTPBackend("http://127.0.0.1:9/v1", "a", localm_server=True)
    backend.model_source = lambda: "b"
    sent: list = []

    def post(url, **kw):
        sent.append(kw["json_body"]["model"])
        raise ConnectionError("no server")
    with patch.object(http, "_post_with_retry", post):
        backend.count_prompt_tokens([{"role": "user", "content": "x"}])
    assert sent == ["b"]
