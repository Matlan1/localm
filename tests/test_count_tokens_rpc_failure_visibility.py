# SPDX-License-Identifier: AGPL-3.0-or-later
"""GgufBackend.count_messages_tokens must surface a permanently-failing worker
RPC where a user can see it. A `_dbg.warning(...)` (debuglog.logger) alone is
invisible without --debug, so a console.print runs alongside the debug-log line,
guarded by the same once-per-process latch.

These tests assert visibility WITHOUT --debug."""

from __future__ import annotations

import pytest

import localm.debuglog as debuglog
import localm.inference.backends.gguf as gguf_mod
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp._runner import RunnerBusy


class _FakeRunnerRaises:
    """count_messages_tokens fails, but plain count_tokens still succeeds -
    the realistic shape per gguf.py's own comment: "the super() return...
    calls self.count_tokens(text)... a real, untemplated tokenizer count
    when the worker can still answer plain count_tokens"."""

    def __init__(self, exc: Exception):
        self._exc = exc

    def count_messages_tokens(self, messages):
        raise self._exc

    def count_tokens(self, text):
        return max(1, len(text) // 4)


class _FakeRunnerBusy:
    def count_messages_tokens(self, messages):
        raise RunnerBusy("worker busy with a live stream")

    def count_tokens(self, text):
        raise RunnerBusy("worker busy with a live stream")


def _backend() -> GgufBackend:
    b = GgufBackend("does-not-exist.gguf", n_ctx=512)
    b._loaded = True
    return b


@pytest.fixture(autouse=True)
def _debug_is_off_and_latch_reset(monkeypatch):
    """The test's own premise: --debug must genuinely be off. Also reset the
    MODULE-level once-per-process latch (not per-instance, unlike
    _grammar_unsupported/_chatml_fallback - see the comment above
    _count_messages_tokens_rpc_warned in gguf.py) so test order/repetition
    cannot mask the warning behind an earlier test's trip of the same latch."""
    monkeypatch.delenv("LOCALM_DEBUG", raising=False)
    assert not debuglog.debug_enabled(), "test premise: --debug must be OFF"
    monkeypatch.setattr(gguf_mod, "_count_messages_tokens_rpc_warned", False)


def test_rpc_failure_reaches_the_console_without_debug(capsys):
    backend = _backend()
    backend._runner = _FakeRunnerRaises(RuntimeError("boom"))

    count = backend.count_messages_tokens([{"role": "user", "content": "hi"}])

    assert isinstance(count, int)   # falls back to super().count_messages_tokens
    out = capsys.readouterr().out
    assert "falling back to an estimate" in out, out


def test_rpc_failure_warns_once_per_process(capsys):
    backend = _backend()

    backend._runner = _FakeRunnerRaises(RuntimeError("boom"))
    backend.count_messages_tokens([{"role": "user", "content": "first"}])
    first_out = capsys.readouterr().out
    assert "falling back to an estimate" in first_out, first_out

    backend._runner = _FakeRunnerRaises(RuntimeError("boom again"))
    backend.count_messages_tokens([{"role": "user", "content": "second"}])
    second_out = capsys.readouterr().out
    assert "falling back to an estimate" not in second_out, second_out


def test_a_transient_busy_worker_stays_silent(capsys):
    """RunnerBusy (a live stream in progress) is expected and transient, and must
    never trip the permanent-failure console notice."""
    backend = _backend()
    backend._runner = _FakeRunnerBusy()

    backend.count_messages_tokens([{"role": "user", "content": "hi"}])

    out = capsys.readouterr().out
    assert "falling back to an estimate" not in out, out


def test_no_failure_stays_silent(capsys):
    backend = _backend()

    class _FakeRunnerOk:
        def count_messages_tokens(self, messages):
            return 42

    backend._runner = _FakeRunnerOk()

    count = backend.count_messages_tokens([{"role": "user", "content": "hi"}])

    assert count == 42
    out = capsys.readouterr().out
    assert "falling back to an estimate" not in out, out


class _FakeRunnerBusyUnlessWaited:
    """Declines a count while a stream is live, answers it when told to wait."""

    def __init__(self):
        self.waited = []

    def count_messages_tokens(self, messages, *, wait=False):
        self.waited.append(wait)
        if not wait:
            raise RunnerBusy("worker busy with a live stream")
        return 4242

    def count_tokens(self, text):
        raise RunnerBusy("worker busy with a live stream")


def test_an_exact_count_waits_for_a_busy_worker_where_the_estimate_does_not():
    backend = _backend()
    backend._runner = _FakeRunnerBusyUnlessWaited()
    messages = [{"role": "user", "content": "hi" * 100}]

    assert backend.count_messages_tokens_exact(messages) == 4242
    assert backend._runner.waited == [True]
    assert backend.count_messages_tokens(messages) != 4242


def test_no_exact_count_is_claimed_when_the_worker_fails_or_nothing_is_loaded():
    messages = [{"role": "user", "content": "hi"}]
    backend = _backend()
    backend._runner = _FakeRunnerRaises(RuntimeError("boom"))
    assert backend.count_messages_tokens_exact(messages) is None
    unloaded = GgufBackend("does-not-exist.gguf", n_ctx=512)
    assert unloaded.count_messages_tokens_exact(messages) is None


def test_a_refused_text_is_not_turned_into_no_count():
    from localm.inference.backends.base import PretokenizerUnsafeInputError

    class _Refusing:
        def count_messages_tokens(self, messages, *, wait=False):
            raise PretokenizerUnsafeInputError("refused")

    backend = _backend()
    backend._runner = _Refusing()
    with pytest.raises(PretokenizerUnsafeInputError):
        backend.count_messages_tokens_exact([{"role": "user", "content": "x"}])


def test_an_exact_count_gives_up_waiting_for_the_worker_queue(monkeypatch):
    import threading

    import localm.inference.backends.llamacpp._runner as runner_mod
    from localm.inference.backends.llamacpp._runner import ModelRunner
    monkeypatch.setattr(runner_mod, "COUNT_WAIT_S", 0.2)
    r = ModelRunner()
    held = threading.Event()
    release = threading.Event()

    def _hold():
        with r._q_lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=_hold)
    t.start()
    held.wait(5)
    try:
        import time
        started = time.monotonic()
        with pytest.raises(RunnerBusy):
            r.count_messages_tokens([{"role": "user", "content": "hi"}], wait=True)
        assert 0.15 <= time.monotonic() - started < 5
    finally:
        release.set()
        t.join()


def test_an_exact_count_that_timed_out_on_the_queue_claims_no_count():
    class _TimedOut:
        def count_messages_tokens(self, messages, *, wait=False):
            raise RunnerBusy("waited for the worker queue")

    backend = _backend()
    backend._runner = _TimedOut()
    assert backend.count_messages_tokens_exact([{"role": "user", "content": "hi"}]) is None


def test_the_hf_runner_exact_count_gives_up_waiting_for_its_queue(monkeypatch):
    import threading
    import time

    import localm.inference.backends._hf_runner as hf_runner
    monkeypatch.setattr(hf_runner, "COUNT_WAIT_S", 0.2)
    r = hf_runner.HFRunner.__new__(hf_runner.HFRunner)
    r._q_lock = threading.Lock()
    held, release = threading.Event(), threading.Event()

    def _hold():
        with r._q_lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=_hold)
    t.start()
    held.wait(5)
    try:
        started = time.monotonic()
        with pytest.raises(hf_runner.RunnerBusy):
            r.count_messages_tokens([{"role": "user", "content": "hi"}], wait=True)
        assert 0.15 <= time.monotonic() - started < 5
    finally:
        release.set()
        t.join()


def test_the_hf_worker_exact_count_raises_where_the_plain_count_estimates():
    from localm.inference.backends._hf_worker import HFWorker

    class _BrokenTemplate:
        def apply_chat_template(self, *a, **k):
            raise ValueError("template error")

        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    w = HFWorker.__new__(HFWorker)
    w._tokenizer = _BrokenTemplate()
    w._processor = None
    w._is_multimodal = False
    messages = [{"role": "user", "content": "x" * 400}]
    with pytest.raises(ValueError):
        w.count_messages_tokens_exact(messages)
    assert w.count_messages_tokens(messages) == 400, "the plain count falls back to the untemplated text"
    w._tokenizer = None
    with pytest.raises(RuntimeError):
        w.count_messages_tokens_exact(messages)
    assert w.count_messages_tokens(messages) == 100, "no tokenizer: the chars/4 estimate"


def test_an_hf_exact_count_that_failed_on_the_worker_claims_no_count():
    from localm.inference.backends.hf import HFBackend

    class _Failing:
        def count_messages_tokens(self, messages, *, wait=False):
            raise RuntimeError("template error")

    b = HFBackend.__new__(HFBackend)
    b._runner = _Failing()
    b._loaded = True
    assert b.count_messages_tokens_exact([{"role": "user", "content": "hi"}]) is None
