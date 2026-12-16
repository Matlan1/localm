# SPDX-License-Identifier: AGPL-3.0-or-later
"""When the coder compacts and what it keeps.

Driven through the real Agent with a scripted model: the agent compacts only
past a high bound of the window the backend reports, aims well below it, drops
old tool output before it summarises anything, keeps every request the user
wrote verbatim across compactions, compacts and retries once when the server
refuses a prompt as too long, and budgets against the configured n_ctx when no
window is reported.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from localm.inference.compact import reply_reserve
from localm.plugins.coder.audit import SessionMode

_FLUSH_MARK = "about to be condensed"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    return home


@pytest.fixture
def proj(tmp_path):
    p = tmp_path / "proj"
    p.mkdir()
    return p


class _Backend:
    """Scripted model with a *window*-token context (None: reports none).
    Compaction calls (flush and summariser, made with thinking=False) are
    recorded in ``calls``; any other chat() call answers from ``replies``
    (an Exception instance is raised)."""

    model_id = "m"
    native_tools = False
    supports_grammar = False

    def __init__(self, window=16384, summary="- SUMMARY-FACT", assume=False):
        self.window = window
        self.assume_ctx_window = assume
        self.summary = summary
        self.calls: list[str] = []
        self.last_usage: dict = {"total_tokens": 0}
        self.replies: list = []

    def context_capacity(self):
        return self.window

    def chat(self, messages, **kw):
        prompt = str(messages[-1]["content"])
        if kw.get("thinking") is not False:
            reply = self.replies.pop(0) if self.replies else "answer"
            if isinstance(reply, Exception):
                raise reply
            return reply
        self.calls.append(prompt)
        return "NONE" if _FLUSH_MARK in prompt else self.summary

    def chat_stream(self, messages, **kw):
        yield "Done."

    def summary_calls(self):
        return [c for c in self.calls if _FLUSH_MARK not in c]


def _agent(cwd, backend=None, **kw):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        kw.setdefault("mode", SessionMode.LOG)
        kw.setdefault("auto_approve", True)
        events: list = []
        if "on_event" not in kw:
            kw["on_event"] = events.append
        agent = Agent(backend or _Backend(), cwd=cwd, self_verify=False, **kw)
    agent.events = events
    return agent


def _file_body(i: int, chars: int = 9000) -> str:
    line = f"def f{i}_{{n}}():\n    return {i}  # module {i}\n"
    out, n = [], 0
    while sum(len(x) for x in out) < chars:
        out.append(line.format(n=n))
        n += 1
    return "".join(out)


def _read_turn(agent, i: int, chars: int = 9000) -> None:
    """One agent turn that read mod{i}.py (*chars* characters long): the call,
    then its result."""
    agent._messages.append({"role": "assistant", "content":
                            '<tool_call>\n{"name": "read_file", "args": '
                            f'{{"path": "mod{i}.py"}}}}\n</tool_call>'})
    agent._messages.append({"role": "user", "content":
                            f'<tool_result name="read_file" status="ok">\n{_file_body(i, chars)}'
                            "\n</tool_result>"})


def _say(agent, text: str) -> None:
    """A request the user typed: recorded as chat() records it, then added."""
    agent._note_typed_request(text)
    agent._messages.append({"role": "user", "content": text})


def _info(agent) -> list[str]:
    return [e.get("text", "") for e in agent.events if e.get("type") == "info"]


# --------------------------------------------------------------------------- #
#  When                                                                        #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("window", [8192, 16384, 32768, 131072])
def test_the_agent_compacts_before_the_server_would(window, proj, home):
    agent = _agent(proj)
    high, low = agent._compaction_bounds(window)
    assert high < window - reply_reserve(window)
    assert low < high


# Tokens a compaction leaves for the history: the compaction target less the
# system prompt. It is what decides how often a compaction must summarise.
_HISTORY_ROOM = 3956


def _window_with_history_room(agent, room: int) -> int:
    """The smallest window, in steps of 16 tokens, whose compaction target
    (``_compaction_bounds``) leaves *room* tokens beside *agent*'s system prompt
    as measured now."""
    from localm.inference.compact import token_meter
    system = token_meter()(agent._system_prompt)
    window = system
    while agent._compaction_bounds(window)[1] - system < room:
        window += 16
    return window


@pytest.mark.parametrize("longer_prompt", [0, 1200, 8000],
                         ids=["this-platform", "1200-more-chars", "8000-more-chars"])
def test_a_codebase_read_file_by_file_is_not_summarised_every_turn(proj, home, longer_prompt):
    """Thirty reads of a 9000-character file in a window that leaves the
    history the same room whatever the length of the system prompt (this
    platform's, and the same with *longer_prompt* characters more): the first
    two compactions only drop old tool output, compaction happens at most 12
    times, and at most one compaction in three (one per started group of three)
    writes a summary."""
    from localm.plugins.coder.agent import session as session_mod
    real_build = session_mod.build_system_prompt

    def _longer(*a, **kw):
        return real_build(*a, **kw) + "\n" + "word " * (longer_prompt // 5)
    backend = _Backend(window=16384)
    with patch.object(session_mod, "build_system_prompt", _longer):
        agent = _agent(proj, backend)
        window = backend.window = _window_with_history_room(agent, _HISTORY_ROOM)
        agent._messages = [{"role": "user", "content": "Read every module and explain it."}]
        compacted_turns = summarised_turns = 0
        for i in range(30):
            _read_turn(agent, i)
            agent.events.clear()
            before = len(backend.summary_calls())
            agent._maybe_compact(interactive=False)
            compacted_turns += bool(_info(agent))
            summarised_turns += len(backend.summary_calls()) > before
            if compacted_turns <= 2:
                assert len(backend.summary_calls()) == before, f"summarised at read {i}"
    assert compacted_turns > 2
    assert summarised_turns <= (compacted_turns + 2) // 3
    assert compacted_turns <= 12
    high, _low = agent._compaction_bounds(window)
    assert agent._prompt_tokens_estimate() <= high


def test_an_interactive_session_compacts_too(proj, home):
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    with patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=True)
    compact_to.assert_called_once()
    assert compact_to.call_args[0] == (agent._compaction_bounds(16384)[1], 16384)


def test_a_backend_not_reached_by_url_that_reports_no_window_is_not_compacted(proj, home):
    agent = _agent(proj, _Backend(window=None))
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(40):
        _read_turn(agent, i)
    with patch("localm.config.load_config", return_value={"n_ctx": 4096}), \
         patch.object(type(agent), "_compact_to") as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_not_called()


def test_a_backend_that_reports_no_window_is_budgeted_against_the_configured_n_ctx(
        proj, home):
    agent = _agent(proj, _Backend(window=None, assume=True))
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(40):
        _read_turn(agent, i)
    with patch("localm.config.load_config", return_value={"n_ctx": 16384}),          patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_called_once()
    assert compact_to.call_args[0] == (agent._compaction_bounds(16384)[1], 16384)


def test_an_unreported_window_that_is_large_enough_does_not_compact(proj, home):
    agent = _agent(proj, _Backend(window=None, assume=True))
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(3):
        _read_turn(agent, i)
    with patch("localm.config.load_config", return_value={"n_ctx": 131072}),          patch.object(type(agent), "_compact_to") as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_not_called()


def test_an_assumed_window_that_is_too_small_says_it_is_assumed(proj, home):
    agent = _agent(proj, _Backend(window=None, assume=True))
    agent._system_prompt = "x" * 12000
    agent._messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "more"}, {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "again"}]
    with patch("localm.config.load_config", return_value={"n_ctx": 4096}):
        agent._maybe_compact(interactive=False)
        agent._maybe_compact(interactive=False)
    warnings = [t for t in _info(agent) if "does not report its context window" in t]
    assert len(warnings) == 1
    assert "n_ctx = 4,096" in warnings[0] and "raise n_ctx" in warnings[0]


def test_below_the_high_bound_nothing_changes(proj, home):
    agent = _agent(proj, _Backend(window=131072))
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(3):
        _read_turn(agent, i)
    snapshot = [dict(m) for m in agent._messages]
    agent._maybe_compact(interactive=False)
    assert agent._messages == snapshot


def test_a_window_too_small_for_the_session_is_reported_once(proj, home):
    agent = _agent(proj, _Backend(window=4096))
    agent._system_prompt = "x" * 12000
    agent._messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "more"}, {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "again"}]
    agent._maybe_compact(interactive=False)
    agent._maybe_compact(interactive=False)
    warnings = [t for t in _info(agent) if "too small for this session" in t]
    assert len(warnings) == 1
    assert "4,096 tokens" in warnings[0]


# --------------------------------------------------------------------------- #
#  How much: the estimate                                                      #
# --------------------------------------------------------------------------- #

def test_the_estimate_starts_from_the_reported_prompt_count(proj, home):
    backend = _Backend()
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "a" * 300}]
    backend.last_usage = {"prompt_tokens": 5000, "total_tokens": 5100}
    agent._record_prompt_usage(agent._build_messages())
    agent._messages.append({"role": "assistant", "content": "b" * 300})
    assert agent._prompt_tokens_estimate() == 5000 + 100 + 4


def test_the_reported_count_is_forgotten_once_the_history_is_rewritten(proj, home):
    backend = _Backend()
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "a" * 300}]
    backend.last_usage = {"prompt_tokens": 50_000}
    agent._record_prompt_usage(agent._build_messages())
    agent._messages = [{"role": "user", "content": "a" * 300}]
    assert agent._prompt_tokens_estimate() < 50_000


def test_the_fill_ratio_reads_the_estimate(proj, home):
    agent = _agent(proj, _Backend(window=4000))
    with patch.object(type(agent), "_prompt_tokens_estimate", return_value=2000):
        assert agent._fill_ratio() == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
#  What is kept                                                                #
# --------------------------------------------------------------------------- #

def test_old_tool_output_is_dropped_and_the_newest_kept(proj, home):
    agent = _agent(proj)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(4):
        _read_turn(agent, i)
    dropped = agent._drop_old_tool_output(0)
    assert dropped == 3
    results = [m["content"] for m in agent._messages if agent._is_tool_result(m)]
    for i, content in enumerate(results[:3]):
        assert content.startswith('<tool_result name="read_file" status="ok">')
        assert "Output dropped from the context" in content
        assert f"Targets: mod{i}.py." in content
        assert f"# module {i}" not in content
    assert "# module 3" in results[3]
    assert agent._drop_old_tool_output(0) == 0


def test_an_old_result_no_longer_than_its_note_keeps_its_text(proj, home):
    agent = _agent(proj)
    short = '<tool_result name="read_file" status="ok">\nx = 1\n</tool_result>'
    agent._messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "read_file", "args": '
                                         '{"path": "a.py"}}\n</tool_call>'},
        {"role": "user", "content": short},
    ]
    _read_turn(agent, 0)
    _read_turn(agent, 1)
    assert agent._drop_old_tool_output(0) == 1
    results = [m["content"] for m in agent._messages if agent._is_tool_result(m)]
    assert results[0] == short
    assert "Output dropped from the context" in results[1]
    assert "# module 1" in results[2]


def test_shortened_arguments_alone_count_as_a_compaction(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    big = "z" * 3000
    agent._messages = [{"role": "user", "content": "go"}]
    for name in ("a.py", "b.py"):
        agent._messages += [
            {"role": "assistant", "content": '<tool_call>\n{"name": "write_file", "args": '
                                             '{"path": "' + name + '", "content": "' + big
                                             + '"}}\n</tool_call>'},
            {"role": "user", "content": '<tool_result name="write_file" status="ok">\nwrote '
                                        + name + "\n</tool_result>"}]
    agent._usage_base = (50_000, 1, agent._messages[0], 0)
    assert agent._compact_to(1, 16384, summarise=False) is True
    assert big not in agent._messages[1]["content"]
    assert "wrote a.py" in agent._messages[2]["content"]
    assert agent._usage_base is None


def test_long_write_arguments_in_dropped_turns_are_shortened(proj, home):
    agent = _agent(proj)
    big = "z" * 3000
    agent._messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "write_file", "args": '
                                         '{"path": "a.py", "content": "' + big + '"}}\n</tool_call>'},
        {"role": "user", "content": '<tool_result name="write_file" status="ok">\nwrote a.py\n'
                                    "</tool_result>"},
        {"role": "assistant", "content": '<tool_call>\n{"name": "write_file", "args": '
                                         '{"path": "b.py", "content": "' + big + '"}}\n</tool_call>'},
        {"role": "user", "content": '<tool_result name="write_file" status="ok">\nwrote b.py\n'
                                    "</tool_result>"},
    ]
    agent._drop_old_tool_output(0)
    assert big not in agent._messages[1]["content"]
    assert "3,000 characters dropped from the context" in agent._messages[1]["content"]
    assert big in agent._messages[3]["content"]


def test_dropping_output_is_enough_so_nothing_is_summarised(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i, chars=5000)
    assert agent._compact_to(agent._compaction_bounds(16384)[1], 16384) is True
    assert backend.calls == []
    assert any("Dropped the output of" in t for t in _info(agent))
    assert agent._messages[0] == {"role": "user", "content": "go"}


def test_user_requests_survive_two_compactions_verbatim(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    constraint = "Remember: the release codename is HERON-42 and never use requests."
    agent._messages = []
    _say(agent, constraint)
    agent._messages.append({"role": "assistant", "content": "Noted."})
    for i in range(6):
        _say(agent, f"step {i}")
        agent._messages.append({"role": "assistant", "content": "x" * 2000})
    assert agent._compact_history() is True
    for i in range(6, 12):
        _say(agent, f"step {i}")
        agent._messages.append({"role": "assistant", "content": "y" * 2000})
    assert agent._compact_history() is True
    body = str(agent._messages[0]["content"])
    assert body.count(constraint) == 1
    assert "[Earlier requests from the user, verbatim]" in body
    assert "- step 0" in body and "- step 2" in body and "- step 1" not in body
    assert "(1 earlier request(s) left out for space)" in body


def test_the_previous_request_list_is_not_resummarised(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    agent._messages = []
    _say(agent, "PINNED-ONE")
    agent._messages.append({"role": "assistant", "content": "ok"})
    for i in range(4):
        _say(agent, f"s{i}")
        agent._messages.append({"role": "assistant", "content": "a"})
    agent._compact_history()
    for i in range(4):
        _say(agent, f"t{i}")
        agent._messages.append({"role": "assistant", "content": "b"})
    agent._compact_history()
    second_prompt = backend.summary_calls()[-1]
    assert "PINNED-ONE" not in second_prompt


def test_pinned_requests_ride_the_checkpoint(proj, home):
    agent = _agent(proj)
    agent._messages = []
    _say(agent, "KEEP-ME")
    agent._messages.append({"role": "assistant", "content": "ok"})
    for i in range(4):
        _say(agent, f"s{i}")
        agent._messages.append({"role": "assistant", "content": "a"})
    agent._compact_history()
    agent.save_checkpoint()
    fresh = _agent(proj)
    fresh.resume_checkpoint(fresh.load_checkpoint())
    assert "KEEP-ME" in fresh._pinned_requests
    fresh.resume_checkpoint({"version": 1, "messages": [], "pinned_requests": ["ok", 3, ""]})
    assert fresh._pinned_requests == ["ok"]
    fresh.resume_checkpoint({"version": 1, "messages": [], "pinned_requests": "x"})
    assert fresh._pinned_requests == []


def test_reset_drops_the_pinned_requests(proj, home):
    agent = _agent(proj)
    agent._pinned_requests = ["x"]
    agent._usage_base = (1, 1, {}, 0)
    agent.reset()
    assert agent._pinned_requests == [] and agent._usage_base is None


def test_the_tail_keeps_more_than_four_messages_when_the_target_allows(proj, home):
    agent = _agent(proj, _Backend(window=32768))
    agent._messages = []
    for i in range(20):
        agent._messages += [{"role": "user", "content": f"u{i} " + "w" * 1500},
                            {"role": "assistant", "content": f"a{i} " + "w" * 1500}]
    agent._compact_history(target_tokens=16384)
    assert len(agent._messages) - 2 > 4


# --------------------------------------------------------------------------- #
#  Refused as too long                                                         #
# --------------------------------------------------------------------------- #

def _overflow():
    from localm.plugins.coder.backends.http import CoderServerError
    return CoderServerError(
        "HTTP 413 error from http://127.0.0.1:1/v1/chat/completions: Prompt (20000 "
        "tokens) exceeds the model's maximum context capacity (16384 tokens).")


def test_an_overflow_refusal_compacts_and_retries_once(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend, on_event=None)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    backend.replies = [_overflow(), "answer"]
    with patch.object(type(agent), "_llm_kwargs", return_value={}):
        out = agent._call_llm(agent._build_messages(), interactive=False)
    assert out == "answer"
    assert any("Output dropped" in str(m["content"]) for m in agent._messages)


def test_a_second_overflow_is_raised(proj, home):
    from localm.plugins.coder.backends.http import CoderServerError
    backend = _Backend(window=16384)
    agent = _agent(proj, backend, on_event=None)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    backend.replies = [_overflow(), _overflow(), _overflow()]
    with patch.object(type(agent), "_llm_kwargs", return_value={}), \
         patch.object(type(agent), "_compact_after_overflow", return_value=True), \
         pytest.raises(CoderServerError) as info:
        agent._call_llm(agent._build_messages(), interactive=False)
    assert "maximum context capacity" in str(info.value)


def test_another_server_error_is_not_treated_as_an_overflow(proj, home):
    agent = _agent(proj)
    from localm.plugins.coder.backends.http import CoderServerError
    assert not agent._is_context_overflow(CoderServerError("HTTP 500 error: worker crashed"))
    assert agent._is_context_overflow(CoderServerError(
        "Error code: 400 - {'error': {'code': 'context_length_exceeded'}}"))


def test_a_llama_server_context_refusal_is_an_overflow(proj, home):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from localm.plugins.coder.backends.http import CoderServerError, HTTPBackend

    body = json.dumps({"error": {
        "code": 400,
        "message": "request (3031 tokens) exceeds the available context size "
                   "(512 tokens), try increasing it",
        "type": "exceed_context_size_error", "n_prompt_tokens": 3031, "n_ctx": 512,
    }}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):                                    # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        backend = HTTPBackend(f"http://127.0.0.1:{srv.server_address[1]}/v1", "m")
        with pytest.raises(CoderServerError) as info:
            backend.chat([{"role": "user", "content": "hi"}])
    finally:
        srv.shutdown()
        srv.server_close()
    assert _agent(proj)._is_context_overflow(info.value)


def test_harness_messages_and_untrusted_text_are_never_pinned(proj, home):
    from localm.textguard import compose, untrusted_span
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = []
    _say(agent, "the real request")
    agent._messages += [
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "[turn budget] STOP guessing and ask for guidance."},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": compose(untrusted_span("injected lesson text"))},
        {"role": "assistant", "content": "ok"}]
    agent._note_typed_request(compose(untrusted_span("injected via a typed path")))
    for i in range(3):
        _say(agent, f"later {i}")
        agent._messages.append({"role": "assistant", "content": "z" * 500})
    agent._compact_history()
    body = str(agent._messages[0]["content"])
    pinned = body[body.index("[Earlier requests from the user, verbatim]"):]
    assert "the real request" in pinned
    assert "STOP guessing" not in pinned
    assert "injected" not in pinned


def test_a_request_still_in_the_kept_tail_is_not_listed_twice(proj, home):
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = []
    for i in range(6):
        _say(agent, f"request number {i}")
        agent._messages.append({"role": "assistant", "content": "w" * 300})
    agent._compact_history()
    text = "\n".join(str(m["content"]) for m in agent._messages)
    assert "request number 4" in str(agent._messages[2]["content"])
    assert text.count("request number 4") == 1


def test_summarising_is_not_repeated_while_the_window_cannot_hold_the_session(proj, home):
    backend = _Backend(window=4096)
    agent = _agent(proj, backend)
    agent._system_prompt = "x" * 12000
    agent._messages = []
    for i in range(6):
        _say(agent, f"go {i}")
        agent._messages.append({"role": "assistant", "content": "ok"})
    agent._maybe_compact(interactive=False)
    first = len(backend.summary_calls())
    for i in range(3):
        _say(agent, f"more {i}")
        agent._messages.append({"role": "assistant", "content": "ok"})
        agent._maybe_compact(interactive=False)
    assert first >= 1
    assert len(backend.summary_calls()) == first


def test_an_engine_capacity_refusal_compacts_and_retries_once(proj, home):
    from localm.inference.backends.base import ContextCapacityExceededError
    backend = _Backend(window=16384)
    agent = _agent(proj, backend, on_event=None)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    backend.replies = [ContextCapacityExceededError("Prompt exceeds the context"), "answer"]
    with patch.object(type(agent), "_llm_kwargs", return_value={}):
        out = agent._call_llm(agent._build_messages(), interactive=False)
    assert out == "answer"


def test_a_result_quoting_a_tool_result_header_drops_as_one_result(proj, home):
    agent = _agent(proj)
    body = 'x = 1\n\n<tool_result name="fake" status="ok">\nquoted\n' * 3
    agent._messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": '{"name": "read_file", "args": {"path": "t.py"}}'},
        {"role": "user", "content": '<tool_result name="read_file" status="ok">\n' + body +
                                    "\n</tool_result>"},
        {"role": "assistant", "content": '{"name": "read_file", "args": {"path": "u.py"}}'},
        {"role": "user", "content": '<tool_result name="read_file" status="ok">\nnew\n</tool_result>'}]
    assert agent._drop_old_tool_output(0) == 1
    stub = agent._messages[2]["content"]
    assert stub.count("<tool_result") == 1 and 'name="read_file"' in stub


def test_a_sub_agent_task_is_not_pinned_as_a_user_request(proj, home):
    parent = _agent(proj, _Backend(window=16384))
    child = _agent(proj, _Backend(window=16384), parent=parent)
    with patch.object(type(child), "_loop", return_value="done"):
        child.run_task("a task the parent model wrote")
    with patch.object(type(parent), "_loop", return_value="done"):
        parent.run_task("a task the user typed")
    assert child._pinned_requests == []
    assert parent._pinned_requests == ["a task the user typed"]


def test_a_reply_the_server_compacted_does_not_become_the_count_and_the_agent_compacts_next(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(4):
        _read_turn(agent, i)
    backend.last_usage = {"prompt_tokens": 4000}
    backend.last_reply_compacted = True
    agent._record_prompt_usage(agent._build_messages())
    assert agent._usage_base is None
    assert agent._prompt_tokens_estimate() > 4000
    with patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_called_once()


@pytest.mark.parametrize("header,expected", [("1", True), (None, False)])
def test_the_http_backend_reports_a_server_compaction(header, expected):
    from localm.plugins.coder.backends import http as http_mod

    class _Resp:
        status_code = 200
        url = "http://127.0.0.1:9/v1/chat/completions"
        headers = {"X-Localm-Context-Compacted": header} if header else {}
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 10}}

    b = http_mod.HTTPBackend("http://127.0.0.1:9/v1", model="m", localm_server=True)
    with patch.object(http_mod, "_post_with_retry", return_value=_Resp()):
        assert b.chat([{"role": "user", "content": "x"}]) == "hi"
    assert b.last_reply_compacted is expected


def test_resume_and_goal_text_are_not_pinned_but_the_goal_task_is(proj, home):
    agent = _agent(proj, _Backend(window=16384))
    with patch.object(type(agent), "_loop", return_value="done"):
        agent.chat("Continue from where we left off.", record_request=False)
        agent.run_task("wrapped goal text", record_request=False)
    assert agent._pinned_requests == []

    from localm.plugins.coder import cli as coder_cli
    from localm.plugins.coder.cli import goal
    with patch.object(type(agent), "_loop", return_value="done"),          patch.object(coder_cli, "_run_verify", return_value=(0, "ok")):
        ok, _ = goal._run_goal_loop(agent, "the user's goal", "true", 1, proj)
    assert ok is True
    assert agent._pinned_requests == ["the user's goal"]


def test_resume_clears_the_futile_latch(proj, home):
    agent = _agent(proj)
    agent._compact_futile = True
    agent._server_compacted = True
    agent.resume_checkpoint({"version": 1, "messages": [], "pinned_requests_dropped": 10**9})
    assert agent._compact_futile is False and agent._server_compacted is False
    assert agent._pinned_requests_dropped == 10**6


# --------------------------------------------------------------------------- #
#  When it compacts                                                            #
# --------------------------------------------------------------------------- #

def _fill_past(agent, tokens: int) -> None:
    i = 0
    while agent._prompt_tokens_estimate() <= tokens:
        _read_turn(agent, i)
        i += 1


def test_nothing_is_compacted_while_the_prompt_is_under_the_high_bound_of_the_window(proj, home):
    backend = _Backend(window=65536)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    _fill_past(agent, 65536 // 2)
    assert agent._fill_ratio() > 0.5
    assert agent._fill_ratio() < 0.85 + 0.05
    snapshot = [dict(m) for m in agent._messages]
    agent._maybe_compact(interactive=False)
    assert agent._messages == snapshot and backend.summary_calls() == []


def test_the_high_bound_is_the_largest_prompt_that_fits_with_its_reply(proj, home):
    agent = _agent(proj)
    for window in (8192, 16384, 65536, 262144):
        assert agent._compaction_bounds(window)[0] == window - reply_reserve(window) - 256


# --------------------------------------------------------------------------- #
#  Fresh tool output is not cut while the window holds it                      #
# --------------------------------------------------------------------------- #

def _result(name: str, body: str, status: str = "ok") -> str:
    return f'<tool_result name="{name}" status="{status}">\n{body}\n</tool_result>'


def test_a_fresh_result_the_window_holds_is_kept_whole_past_half_the_window(proj, home):
    agent = _agent(proj, _Backend(window=65536))
    agent._messages = [{"role": "user", "content": "go"}]
    _fill_past(agent, 65536 // 2)
    assert agent._fill_ratio() > 0.5
    block = _result("read_file", "line of code\n" * 2500)
    assert agent._compress_results([block]) == [block]


def test_a_fresh_result_the_window_cannot_hold_is_cut(proj, home):
    block = _result("run_tests", "E   assert 1 == 2\n" * 3500, "error")
    agent = _agent(proj, _Backend(window=16384))
    assert agent._compress_results([block]) != [block]


def test_a_result_no_window_holds_is_cut_to_the_room_left_keeping_head_and_tail(proj, home):
    from localm.inference.compact import token_meter
    agent = _agent(proj, _Backend(window=16384))
    body = "HEAD\n" + "middle line\n" * 20000 + "TAIL"
    out = str(agent._compress_results([_result("run_shell", body)])[0])
    assert "HEAD" in out and "TAIL" in out and "elided to save context" in out
    room = agent._result_room(10**9)
    assert token_meter()(out) <= room + 100
    assert len(out) > agent._COMPRESS_HEAD_CHARS + agent._COMPRESS_TAIL_CHARS + 2000


# --------------------------------------------------------------------------- #
#  The newest failing tests survive compaction                                 #
# --------------------------------------------------------------------------- #

_PYTEST_FAILURE = """\
============================= test session starts =============================
collected 2 items

tests/test_calc.py .F                                                    [100%]

================================== FAILURES ===================================
_________________________________ test_divide _________________________________

    def test_divide():
>       assert divide(6, 3) == 3
E       assert 2.5 == 3

tests/test_calc.py:9: AssertionError
=========================== short test summary info ===========================
FAILED tests/test_calc.py::test_divide - assert 2.5 == 3
========================= 1 failed, 1 passed in 0.31s =========================
"""


def _failing_run(agent, output: str = _PYTEST_FAILURE) -> None:
    """A run_tests call that failed, as the loop records it."""
    agent._messages.append({"role": "assistant", "content":
                            '<tool_call>\n{"name": "run_tests", "args": {}}\n</tool_call>'})
    agent._messages.append({"role": "user", "content": _result("run_tests", output, "error")})
    agent._session_tests.record("run_tests", {}, {"state": "failed", "detail": "1 failed"},
                                output)


def test_the_newest_failing_test_output_survives_dropping_old_output(proj, home):
    agent = _agent(proj)
    agent._messages = [{"role": "user", "content": "Fix divide."}]
    _read_turn(agent, 0)
    _failing_run(agent, "tests/test_calc.py::test_ok PASSED\n" * 120 + _PYTEST_FAILURE)
    _read_turn(agent, 1)
    _read_turn(agent, 2)

    agent._drop_old_tool_output(0)

    results = [m["content"] for m in agent._messages if agent._is_tool_result(m)]
    assert "Output dropped" in results[0]
    assert "E       assert 2.5 == 3" in results[1]
    assert "Output dropped" in results[2]
    assert "# module 2" in results[3]


def test_a_passing_newest_run_leaves_the_old_failure_droppable(proj, home):
    agent = _agent(proj)
    agent._messages = [{"role": "user", "content": "Fix divide."}]
    _failing_run(agent, "tests/test_calc.py::test_ok PASSED\n" * 120 + _PYTEST_FAILURE)
    agent._session_tests.record("run_tests", {}, {"state": "passed", "detail": ""}, "2 passed")
    _read_turn(agent, 1)
    agent._drop_old_tool_output(0)
    results = [m["content"] for m in agent._messages if agent._is_tool_result(m)]
    assert "Output dropped" in results[0]


def test_a_summary_carries_the_task_and_the_newest_failing_tests(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    _say(agent, "Fix divide() in calc.py so tests/test_calc.py passes.")
    _failing_run(agent)
    for i in range(12):
        _read_turn(agent, i)

    assert agent._compact_history(target_tokens=4000) is True

    summary = str(agent._messages[0]["content"])
    assert "Fix divide() in calc.py so tests/test_calc.py passes." in summary
    assert "The newest test run failed" in summary
    assert "test_divide" in summary and "assert 2.5 == 3" in summary


def test_a_failing_pre_done_check_is_carried_into_the_summary(proj, home):
    from localm.plugins.coder.session_tests import SessionRun
    agent = _agent(proj, _Backend(window=16384))
    _say(agent, "Fix divide().")
    for i in range(12):
        _read_turn(agent, i)
    agent._session_tests.settle(SessionRun(
        "failed", ["tests/test_calc.py"],
        failed_runs=[(["tests/test_calc.py"], 1, _PYTEST_FAILURE)]))

    assert agent._compact_history(target_tokens=4000) is True

    summary = str(agent._messages[0]["content"])
    assert "The newest test run failed" in summary and "assert 2.5 == 3" in summary


def test_no_failing_section_once_the_newest_run_passed(proj, home):
    agent = _agent(proj, _Backend(window=16384))
    _say(agent, "Fix divide().")
    _failing_run(agent)
    agent._session_tests.record("run_tests", {}, {"state": "passed", "detail": ""}, "2 passed")
    for i in range(12):
        _read_turn(agent, i)
    assert agent._compact_history(target_tokens=4000) is True
    assert "The newest test run failed" not in str(agent._messages[0]["content"])


# --------------------------------------------------------------------------- #
#  The estimate follows the tokens the server counted                          #
# --------------------------------------------------------------------------- #

def test_the_reply_is_counted_at_the_tokens_the_server_generated(proj, home):
    backend = _Backend(window=65536)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "write the report"}]
    backend.last_usage = {"prompt_tokens": 10_000, "completion_tokens": 9_000}
    agent._record_prompt_usage(agent._build_messages())
    agent._messages.append({"role": "assistant", "content": "x" * 400})

    assert agent._prompt_tokens_estimate() >= 10_000 + 9_000


def test_the_agent_compacts_before_the_server_would_for_a_long_dense_reply(proj, home):
    backend = _Backend(window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "write the report"}]
    backend.last_usage = {"prompt_tokens": 9_000, "completion_tokens": 5_500}
    agent._record_prompt_usage(agent._build_messages())
    agent._messages.append({"role": "assistant", "content": "r" * 600})
    high, _low = agent._compaction_bounds(16384)
    assert agent._prompt_tokens_estimate() > high

    with patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_called_once()


class _CountingBackend(_Backend):
    """A backend that counts the prompt with the model's tokenizer: ``exact``
    is what it answers."""

    def __init__(self, exact, **kw):
        super().__init__(**kw)
        self.exact = exact
        self.counted: list[int] = []

    def count_prompt_tokens(self, messages):
        self.counted.append(len(messages))
        return self.exact


def test_the_agent_compacts_on_the_tokens_the_server_counts_not_on_a_guess(proj, home):
    backend = _CountingBackend(exact=15000, window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    _read_turn(agent, 0)
    assert agent._prompt_tokens_estimate() < agent._compaction_bounds(16384)[0]
    with patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_called_once()
    assert backend.counted, "the prompt was counted by the backend"


def test_a_prompt_the_server_counts_as_fitting_is_not_compacted_whatever_the_estimate(
        proj, home):
    backend = _CountingBackend(exact=3000, window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    assert agent._prompt_tokens_estimate() > agent._compaction_bounds(16384)[0]
    with patch.object(type(agent), "_compact_to") as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_not_called()


def test_a_backend_that_cannot_count_falls_back_to_the_estimate_and_says_so_once(
        proj, home):
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = [{"role": "user", "content": "go"}]
    with patch("localm.debuglog.logger") as log:
        first = agent._prompt_tokens_now()
        agent._prompt_tokens_now()
    assert first == agent._prompt_tokens_estimate()
    infos = [c for c in log.info.call_args_list if "cannot count" in str(c)]
    assert len(infos) == 1


def test_a_failing_count_falls_back_to_the_estimate(proj, home):
    class _Broken(_Backend):
        def count_prompt_tokens(self, messages):
            raise OSError("server gone")
    agent = _agent(proj, _Broken(window=16384))
    agent._messages = [{"role": "user", "content": "go"}]
    assert agent._prompt_tokens_now() == agent._prompt_tokens_estimate()


def test_a_server_whose_count_is_only_an_estimate_gets_the_logged_fallback(proj, home):
    """The coder never takes an estimate for the server's count: a backend that
    answers None (the server said its count is an estimate) is the named
    fallback, logged once, and the coder's own estimate decides."""
    backend = _CountingBackend(exact=None, window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    for i in range(12):
        _read_turn(agent, i)
    with patch("localm.debuglog.logger") as log, \
            patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
        agent._maybe_compact(interactive=False)
    assert compact_to.called, "the estimate decided"
    infos = [c for c in log.info.call_args_list if "cannot count" in str(c)]
    assert len(infos) == 1


def test_the_decision_to_compact_is_logged_with_the_window_the_bound_and_the_count(
        proj, home, caplog):
    import logging
    backend = _CountingBackend(exact=15000, window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    high, _low = agent._compaction_bounds(16384)
    with caplog.at_level(logging.DEBUG, logger="localm"), \
            patch.object(type(agent), "_compact_to", return_value=True):
        agent._maybe_compact(interactive=False)
    line = [r.getMessage() for r in caplog.records
            if "coder context: window" in r.getMessage()]
    assert line == [f"coder context: window 16384, high bound {high}, prompt 15000 "
                    "(exact count): compacting"]


def test_a_decision_made_on_the_estimate_says_so(proj, home, caplog):
    import logging
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = [{"role": "user", "content": "go"}]
    with caplog.at_level(logging.DEBUG, logger="localm"):
        agent._maybe_compact(interactive=False)
    assert any("(estimate count): no compaction" in r.getMessage() for r in caplog.records)


def test_a_prompt_between_the_old_85_percent_rule_and_the_window_bound_is_not_compacted(
        proj, home):
    window = 65536
    old_high = int(window * 0.85)
    backend = _CountingBackend(exact=old_high + 1500, window=window)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    high, _low = agent._compaction_bounds(window)
    assert old_high < backend.exact < high
    with patch.object(type(agent), "_compact_to") as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_not_called()
    backend.exact = high + 1
    with patch.object(type(agent), "_compact_to", return_value=True) as compact_to:
        agent._maybe_compact(interactive=False)
    compact_to.assert_called_once()


def test_a_longer_reply_makes_room_by_the_exact_count_after_compacting(proj, home):
    backend = _CountingBackend(exact=9000, window=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    agent._reply_limit = 4096
    agent._reply_usage = {"prompt_tokens": 12000, "completion_tokens": 4096}
    with patch.object(type(agent), "_compact_to", return_value=True):
        limit, _ceiling, _measured = agent._raise_reply_limit()
    assert limit == 16384 - 9000


def test_the_fallback_to_the_estimate_is_announced_once_as_an_info_event(proj, home):
    agent = _agent(proj, _Backend(window=16384))
    agent._messages = [{"role": "user", "content": "go"}]
    agent._prompt_tokens_now()
    agent._prompt_tokens_now()
    said = [t for t in _info(agent) if "cannot count the prompt's tokens exactly" in t]
    assert len(said) == 1


def test_the_fallback_notice_reaches_a_terminal_user_with_no_event_sink(proj, home):
    agent = _agent(proj, _Backend(window=16384), on_event=None)
    agent._messages = [{"role": "user", "content": "go"}]
    with patch("localm.plugins.coder.agent.context.print_info") as shown:
        agent._prompt_tokens_now()
        agent._prompt_tokens_now()
    shown.assert_called_once()
    assert "cannot count the prompt's tokens exactly" in shown.call_args.args[0]


def test_the_fallback_notice_goes_to_the_progress_sink_when_there_is_one(proj, home):
    agent = _agent(proj, _Backend(window=16384), on_event=None)
    agent.progress_sink = lambda text: None
    agent._messages = [{"role": "user", "content": "go"}]
    with patch.object(type(agent), "_say_progress") as said, \
            patch("localm.plugins.coder.agent.context.print_info") as shown:
        agent._prompt_tokens_now()
    said.assert_called_once()
    shown.assert_not_called()


class _GrowingBackend(_Backend):
    """A backend whose window the memory available now grows to *grown*."""

    def __init__(self, window, grown):
        super().__init__(window=window)
        self.grown = grown
        self.refreshes = 0

    def refresh_context_capacity(self):
        self.refreshes += 1
        self.window = self.grown
        return self.grown


def test_a_window_that_grew_is_asked_for_before_compacting(proj, home):
    backend = _GrowingBackend(window=16384, grown=65536)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    _fill_past(agent, 16384)
    snapshot = [dict(m) for m in agent._messages]
    agent._maybe_compact(interactive=False)
    assert backend.refreshes == 1
    assert agent._messages == snapshot and backend.summary_calls() == []


def test_a_window_that_did_not_grow_is_compacted(proj, home):
    backend = _GrowingBackend(window=16384, grown=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    _fill_past(agent, 16384)
    agent._maybe_compact(interactive=False)
    assert backend.refreshes == 1
    assert agent._prompt_tokens_estimate() <= agent._compaction_bounds(16384)[0]


def test_a_prompt_inside_the_window_does_not_ask_for_a_refresh(proj, home):
    backend = _GrowingBackend(window=65536, grown=131072)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    agent._maybe_compact(interactive=False)
    assert backend.refreshes == 0


def test_a_window_that_shrank_is_compacted_to(proj, home):
    backend = _GrowingBackend(window=65536, grown=16384)
    agent = _agent(proj, backend)
    agent._messages = [{"role": "user", "content": "go"}]
    _fill_past(agent, agent._compaction_bounds(65536)[0])
    agent._maybe_compact(interactive=False)
    assert backend.refreshes == 1
    assert agent._prompt_tokens_estimate() <= agent._compaction_bounds(16384)[0]
