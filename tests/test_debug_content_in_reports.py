# SPDX-License-Identifier: AGPL-3.0-or-later
"""Chat content written to the debug log never reaches a bug report.

Each test runs the real function that writes the content, with content logging
allowed, then reads what a report is built from: the log digest, the activity
buffer and the hang report's log window.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import _log_digest as ld
from localm import debuglog
from localm.bugreport.diagnostics import _ring_activity
from localm.inference import _stall_evidence

SECRET = "vandermeulen"
SENTINEL = "operational line before the write"


class _Capture:
    """The debug log file and activity buffer of one test."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.started = time.time()

    def log(self) -> str:
        return self.path.read_text(encoding="utf-8", errors="replace")

    def digest(self) -> str:
        return ld.build_digest(self.log())

    def activity(self) -> str:
        return "\n".join(_ring_activity())

    def window(self) -> str:
        return "\n".join(_stall_evidence.log_window(self.started, time.time()))

    def assert_withheld(self) -> None:
        assert SECRET in self.log(), "the content was never written to the log"
        digest = self.digest()
        assert SENTINEL in digest, digest
        assert SECRET not in digest, digest
        assert SECRET not in self.activity()
        assert SECRET not in self.window()


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    path = tmp_path / "localm_debug.log"
    monkeypatch.setenv("LOCALM_DEBUG", str(path))
    monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: True)
    to_file = logging.FileHandler(path, encoding="utf-8")
    to_file.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    ring = debuglog._RingBufferHandler()
    monkeypatch.setattr(debuglog, "_ring_handler", ring)
    root = debuglog.logger
    level = root.level
    root.setLevel(logging.DEBUG)
    root.addHandler(to_file)
    root.addHandler(ring)
    try:
        cap = _Capture(path)
        root.info(SENTINEL)
        yield cap
    finally:
        root.removeHandler(ring)
        root.removeHandler(to_file)
        root.setLevel(level)
        to_file.close()


# --------------------------------------------------------------- the writes

def test_a_scheduled_jobs_search_question(capture, monkeypatch):
    from localm.plugins.builtin.jobs import webtool
    from tests.test_jobs_web_search import ScriptedEngine, _paris
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    searched = _paris(monkeypatch)
    call = ('<tool_call>{"name": "web_search", "args": {"query": "'
            + SECRET + ' weather"}}</tool_call>')

    webtool.run_chat_with_web(ScriptedEngine([call, "done"]), "weather?")

    assert searched == [f"{SECRET} weather"]
    assert "jobs web tools" in capture.log()
    capture.assert_withheld()


def test_a_failed_jobs_cause(capture):
    from localm import jobmanager

    def fails(job):
        raise RuntimeError(f"boom on {SECRET}")

    job = jobmanager.JobManager().start_fn("music", fails)
    deadline = time.monotonic() + 5
    while SECRET not in capture.log() and time.monotonic() < deadline:
        time.sleep(0.01)

    capture.assert_withheld()
    for seen in (capture.digest(), capture.activity()):
        assert f"job {job.id} (music) failed: RuntimeError" in seen


def test_a_failed_jobs_place_is_reported_and_its_prompt_is_not(capture):
    from localm import jobmanager

    def fails(job):
        try:
            ld.parse_records(None)
        except AttributeError as cause:
            raise RuntimeError(f"no answer to {SECRET}") from cause

    jobmanager.JobManager().start_fn("music", fails)
    deadline = time.monotonic() + 5
    while SECRET not in capture.log() and time.monotonic() < deadline:
        time.sleep(0.01)

    capture.assert_withheld()
    for seen in (capture.digest(), capture.activity()):
        assert "failed: RuntimeError at localm/jobmanager.py:" in seen, seen
        assert "caused by AttributeError at localm/_log_digest.py:" in seen, seen
        assert " in parse_records" in seen, seen


def test_a_job_that_failed_without_an_exception_names_its_phase(capture):
    from localm import jobmanager

    def fails(job):
        job.progress(phase="verify")
        job.push({"type": "line", "outcome": True, "text": f"no model for {SECRET}"})
        return False

    job = jobmanager.JobManager().start_fn("pull", fails)
    deadline = time.monotonic() + 5
    while SECRET not in capture.log() and time.monotonic() < deadline:
        time.sleep(0.01)

    capture.assert_withheld()
    assert f"job {job.id} (pull) failed in phase verify" in capture.digest()


def _browser_session():
    from localm.browser.session import BrowserSession
    session = BrowserSession.__new__(BrowserSession)
    session.session_id = "b1"
    session.state = SimpleNamespace(blocked=[], console=[], requests=[])
    session.extra_deny = session.extra_allow = ()
    session._probe_url = None
    session._lookups = SimpleNamespace(learn=None)
    return session


URL = f"https://search.example.org/html?q={SECRET}"


def _assert_address_withheld(capture):
    capture.assert_withheld()
    assert "search.example.org" in capture.digest()
    assert "search.example.org" in capture.activity() or "fetch failed" in capture.digest()


def test_a_refused_browser_request(capture):
    _browser_session()._refuse(URL, f"blocked address {URL}")
    _assert_address_withheld(capture)


def test_a_browser_note(capture):
    _browser_session()._note(f"replaced the window showing {URL}", URL)
    _assert_address_withheld(capture)


def test_a_browser_gate_that_raises(capture, monkeypatch):
    session = _browser_session()

    async def broken(route, request):
        raise RuntimeError(f"no answer from {URL}")

    async def abort():
        return None

    monkeypatch.setattr(session, "_route", broken)
    asyncio.run(session._on_route(SimpleNamespace(abort=abort),
                                  SimpleNamespace(url=URL)))
    _assert_address_withheld(capture)


def test_a_failed_browser_fetch(capture, monkeypatch):
    from localm.browser import session as browser_session
    session = _browser_session()

    async def allowed(url, **_):
        return None

    async def fetch(**_):
        raise RuntimeError(f"connection reset reading {URL}")

    async def abort():
        return None

    monkeypatch.setattr(browser_session.netgate, "decide_async", allowed)
    asyncio.run(session._route(SimpleNamespace(fetch=fetch, abort=abort),
                               SimpleNamespace(url=URL)))
    _assert_address_withheld(capture)


def test_the_raw_model_output(capture):
    from tests._bare_llama import make_bare_llama
    from tests.test_stop_strings_prose import _Tok
    llm = make_bare_llama()
    llm._tokenizer = _Tok()
    llm._stop_token_ids = frozenset()
    llm._stop_strings = ()

    "".join(llm._decode_stream(iter([ord(c) for c in SECRET])))

    capture.assert_withheld()


def test_the_assembled_prompt_and_the_raw_completion_prompt(capture):
    from localm.inference.http_server import _log_assembled_prompt
    _log_assembled_prompt([{"role": "user", "content": SECRET}])
    _log_assembled_prompt([], raw_prompt=SECRET)
    capture.assert_withheld()


def test_the_chat_reply(capture):
    from localm.inference.http_server import _log_chat_reply
    _log_chat_reply(SECRET)
    capture.assert_withheld()


def test_a_memory_snippet_that_failed_to_embed(capture):
    from localm.memory.store import MemoryStore

    def fails(texts):
        raise RuntimeError("embedder broke")

    store = MemoryStore.__new__(MemoryStore)
    assert store._embed_one(f"{SECRET} fact", fails) is None
    capture.assert_withheld()


def test_memory_consolidation(capture, monkeypatch, tmp_path):
    import json

    from localm.plugins.builtin.memory import plug
    for name, value in (("_home", tmp_path), ("_memory_root", tmp_path / "memory"),
                        ("_embed_fn", None), ("_persist_enabled", True)):
        monkeypatch.setattr(plug, name, lambda value=value: value)
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(plug, "_stop", plug._threading.Event())
    monkeypatch.setattr(plug, "_auto_running", False)
    monkeypatch.setattr(plug, "_LOADED_MS", 0.0)
    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "s1.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"type": "user", "data": {"content": f"I prefer {SECRET} mode."}},
        {"type": "llm", "data": {"content": f"Understood, {SECRET} mode."}},
    )), encoding="utf-8")
    extracted = json.dumps({"facts": [
        {"fact": f"User prefers {SECRET} mode", "confidence": 0.9}]})

    class Engine:
        loaded = True

        def chat_stream(self, messages, **kw):
            yield extracted if "Extract ONLY durable" in messages[0]["content"] else "{}"

    monkeypatch.setattr(plug, "_live_engine", lambda: Engine())
    plug._auto_consolidate_bg()

    assert "memory consolidation: evaluating candidate" in capture.log()
    capture.assert_withheld()


def test_indexed_document_names(capture):
    from localm.plugins.builtin.rag.plug import _log_progress
    from localm.rag.extract import _archive_identity_debug
    _log_progress(f"indexing {SECRET}.pdf")
    _archive_identity_debug("skipped member %s", f"{SECRET}.zip")
    capture.assert_withheld()


def test_an_address_inside_a_browser_drivers_error_is_cut_to_its_host(capture):
    referer = f"https://other.example.net/results?q={SECRET}"
    _browser_session()._note(f"page failed: referer: {referer}")
    capture.assert_withheld()
    assert "referer: other.example.net" in capture.digest()


def test_a_grammar_parse_without_content_permission_writes_nothing(capture, monkeypatch):
    from localm.inference.backends.llamacpp import llama

    monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: False)
    with llama._grammar_parse_stderr(f"root ::= {SECRET}"):
        os.write(2, f"parse: error parsing grammar: Undefined rule identifier "
                    f"'{SECRET}'\n\nroot ::= {SECRET}\n".encode())

    assert SECRET not in capture.log()


def test_the_grammar_text_reaches_no_live_view(capture):
    from localm.inference.backends.llamacpp import _logtap

    with debuglog.dedup_native_stderr():
        _logtap._on_log(
            1, f"Grammar still awaiting trigger after token 7 (`{SECRET}`)\n".encode(), None)

    assert SECRET in capture.log()
    assert SECRET not in "\n".join(debuglog.recent_activity())


# --------------------------------------------------------- the shared filter

def test_only_the_content_is_gone(capture):
    log = debuglog.logger
    debuglog.log_content("reply:\n%s", f"{SECRET}\n2020-01-01 00:00:00,000 ERROR   "
                         f"localm: {SECRET}\r{SECRET}")
    native_line = "ggml_vulkan: device lost, failed to allocate 12 bytes"
    with capture.path.open("a", encoding="utf-8") as native:
        native.write(native_line + "\n")
    try:
        raise ValueError("a technical failure")
    except ValueError:
        log.exception("request failed")
    debuglog.log_content("cause: %s", SECRET, level=logging.WARNING)
    log.info("request took 12 ms")

    capture.assert_withheld()
    digest = capture.digest()
    for technical in (native_line, "request failed", "Traceback (most recent call last)",
                      "ValueError: a technical failure", "request took 12 ms"):
        assert technical in digest, digest
    assert "request failed" in capture.activity()
    assert "request failed" in capture.window()


@pytest.mark.parametrize("trace,kept", [
    ("Grammar still awaiting trigger after token 7 (`%s`)\n",
     "Grammar still awaiting trigger after token 7"),
    ("Grammar triggered on token 7 (`%s`)", "Grammar triggered on token 7"),
    ("Grammar triggered on regex: '%s<tool_call>'\n", "Grammar triggered on regex"),
    ("Grammar triggered on regex: 'thinking'\n%s<tool_call>'\n", "Grammar triggered on regex"),
])
def test_llama_cpps_grammar_trace_reaches_the_log_without_its_text(capture, trace, kept):
    from localm.inference.backends.llamacpp import _logtap

    with debuglog.dedup_native_stderr():
        _logtap._on_log(1, (trace % SECRET).encode(), None)
        os.write(2, b"KeyError: 'model'\n")

    capture.assert_withheld()
    for seen in (capture.log(), capture.digest()):
        assert "KeyError: 'model'" in seen
        assert kept in seen
    assert "Grammar " in capture.activity()


def test_the_grammar_trace_is_not_kept_while_a_privacy_reply_is_queued(
        capture, monkeypatch):
    from localm.inference.backends.llamacpp import _logtap

    with debuglog.dedup_native_stderr():
        monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: False)
        debuglog.refresh_native_content_gate()
        _logtap._on_log(
            1, f"Grammar still awaiting trigger after token 7 (`{SECRET}`)\n".encode(), None)

    assert SECRET not in capture.log()
    assert "Grammar still awaiting trigger after token 7" in capture.log()


def test_a_grammar_parse_error_keeps_its_reason_and_the_other_lines(capture):
    from localm.inference.backends.llamacpp import llama
    grammar = f'root ::= {SECRET}\nrest ::= "x"'

    with llama._grammar_parse_stderr(grammar):
        os.write(2, ("parse: error parsing grammar: expecting name at "
                     f"{SECRET}\nrest\n\n{grammar}\n"
                     "llama_grammar_init_impl: failed to parse grammar\n").encode())

    capture.assert_withheld()
    for technical in ("parse: error parsing grammar: expecting name",
                      "llama_grammar_init_impl: failed to parse grammar"):
        assert technical in capture.digest(), capture.digest()


@pytest.mark.parametrize("line", [
    "jobs web tool: web_search {'query': '%s'}",
    "jobs web tools: [('web_search', {'query': '%s'})]",
    "raw model output:\n%s",
])
def test_a_search_line_an_older_version_wrote_is_withheld(line):
    header = "2026-07-13 15:24:50,000 DEBUG   localm: "
    digest = ld.build_digest(header + SENTINEL + "\n" + header + line % SECRET)
    assert SENTINEL in digest and SECRET not in digest, digest


# ------------------------------------------------------------------ the guard

_LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
_GATE = "debug_content_enabled"


def _asks_the_gate(node, aliases) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and (child.id == _GATE or child.id in aliases):
            return True
        if isinstance(child, ast.Attribute) and child.attr == _GATE:
            return True
    return False


def _gated_statements(function):
    """The statements of *function* that run only when the content gate said yes."""
    aliases = {target.id
               for node in ast.walk(function) if isinstance(node, ast.Assign)
               if _asks_the_gate(node.value, ())
               for target in node.targets if isinstance(target, ast.Name)}
    for node in ast.walk(function):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for index, stmt in enumerate(block):
                if not isinstance(stmt, ast.If) or not _asks_the_gate(stmt.test, aliases):
                    continue
                if not (isinstance(stmt.test, ast.UnaryOp)
                        and isinstance(stmt.test.op, ast.Not)):
                    yield from stmt.body
                    continue
                yield from stmt.orelse
                if isinstance(stmt.body[-1], (ast.Return, ast.Raise, ast.Continue)):
                    yield from block[index + 1:]


def _plain_log_calls(source: str) -> list:
    """Line numbers of log calls behind the content gate that do not use the
    content logger."""
    found = set()
    for function in ast.walk(ast.parse(source)):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in _gated_statements(function):
            for call in ast.walk(stmt):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr in _LOG_METHODS
                        and not (isinstance(call.func.value, ast.Name)
                                 and call.func.value.id == "content_logger")):
                    found.add(call.lineno)
    return sorted(found)


def test_every_log_call_behind_the_content_gate_uses_the_content_logger():
    package = Path(debuglog.__file__).parent
    offenders, gated = [], 0
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if _GATE not in source:
            continue
        gated += 1
        offenders += [f"{path.relative_to(package.parent)}:{line}"
                      for line in _plain_log_calls(source)]
    assert gated > 3, "the scan found almost no gated module"
    assert offenders == [], (
        "chat content must be written with debuglog.log_content, or the bug "
        f"report keeps it: {offenders}")


@pytest.mark.parametrize("source", [
    "def f(x):\n    if debug_content_enabled():\n        logger.debug(x)\n",
    "def f(x):\n    if not debug_content_enabled():\n        return\n    log.info(x)\n",
    "def f(x):\n    if not debug_content_enabled():\n        pass\n    else:\n"
    "        debuglog.logger.warning(x)\n",
    "def f(x):\n    allowed = debuglog.debug_content_enabled()\n    if allowed:\n"
    "        try:\n            pass\n        finally:\n            logger.debug(x)\n",
])
def test_the_guard_sees_a_plain_log_call(source):
    assert _plain_log_calls(source)


def test_a_grammar_trace_an_older_version_wrote_is_withheld():
    header = "2026-07-13 15:24:50,000 DEBUG   localm: "
    for trace in ("Grammar still awaiting trigger after token 7 (`%s`)",
                  "Grammar triggered on regex: '%s<tool_call>'"):
        digest = ld.build_digest(
            header + SENTINEL + "\n" + trace % f"\n{SECRET}\n" + "\n"
            "CUDA error: out of memory\n" + header + "a later line")
        assert SECRET not in digest, digest
        for technical in (SENTINEL, "CUDA error: out of memory", "a later line"):
            assert technical in digest, digest


@pytest.mark.parametrize("separator", ["\u2028", "\u0085", "\x0b", "\x0c", "\x1c", "\r"])
def test_no_line_break_in_the_grammar_text_escapes_the_mark(capture, separator):
    from localm.inference.backends.llamacpp import _logtap

    with debuglog.dedup_native_stderr():
        _logtap._on_log(1, ("Grammar still awaiting trigger after token 7 "
                            f"(`a{separator}{SECRET}`)\n").encode(), None)

    capture.assert_withheld()


def test_an_older_logs_trigger_text_with_a_closing_quote_inside_it_is_all_withheld():
    header = "2026-07-13 15:24:50,000 DEBUG   localm: "
    log = (header + SENTINEL + "\n"
           "Grammar triggered on regex: 'name = 'bob'\n"
           + "more prose\n" * 70 + f"{SECRET}<tool_call>'\n" + header + "a later line")
    digest = ld.build_digest(log, max_chars=10**6)
    assert SECRET not in digest and "a later line" in digest, digest


def test_an_older_logs_output_glued_after_a_token_trigger_is_kept():
    header = "2026-07-13 15:24:50,000 DEBUG   localm: "
    log = (header + SENTINEL + "\n"
           f"Grammar triggered on token 7 (`{SECRET}`)CUDA error: out of memory\n"
           "set_abort_callback: call\n")
    digest = ld.build_digest(log)
    assert SECRET not in digest, digest
    for technical in ("CUDA error: out of memory", "set_abort_callback: call"):
        assert technical in digest, digest


def test_an_older_logs_lines_after_a_tool_call_trigger_are_kept():
    header = "2026-07-13 15:24:50,000 DEBUG   localm: "
    technical = ("D:/a/ggml.c:100: GGML_ASSERT(x) failed", "set_abort_callback: call",
                 "Windows fatal exception: access violation")
    log = "\n".join((header + SENTINEL, f"Grammar triggered on regex: '<tool_call>{SECRET}",
                     "'", *technical))
    digest = ld.build_digest(log)
    assert SECRET not in digest, digest
    for line in technical:
        assert line in digest, digest


def test_a_phase_that_names_a_model_is_left_out_of_the_failure_line(capture):
    from localm import jobmanager

    def fails(job):
        job.progress(phase=f"Model integrity scan: {SECRET} (1/1), 40%")
        return False

    job = jobmanager.JobManager().start_fn("scan", fails)
    deadline = time.monotonic() + 5
    while f"job {job.id} (scan) failed" not in capture.log() and time.monotonic() < deadline:
        time.sleep(0.01)

    assert f"job {job.id} (scan) failed" in capture.digest()
    assert SECRET not in capture.digest() and SECRET not in capture.activity()
