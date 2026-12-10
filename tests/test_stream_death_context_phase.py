# SPDX-License-Identifier: AGPL-3.0-or-later
"""A worker that dies inside ``llama_init_from_model`` while a reply is
streaming (the slot scheduler recreating the context at a larger size) is
reported as a crash while creating the context, in the error message and in
the log line, instead of as a crash during prefill."""

import logging
import os

import pytest

from localm.inference.backends.llamacpp import _runner as runner_mod
from localm.inference.backends.llamacpp._runner import (
    ModelRunner, _stream_death, crash_phase_from_trace)

# The fault trace of a slots-context growth that died in the ROCm runtime
# (Windows, RX 9070 XT), with the install path shortened.
_GROWTH_TRACE = """Fatal Python error: Aborted

Stack (most recent call first):
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_api.py", line 190 in llama_init_from_model
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\llama.py", line 4137 in _recreate_slots_context
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 1267 in recreate
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 808 in _grow
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 678 in _fit
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 578 in _admit
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 460 in _step
  File "~\\localm\\localm\\inference\\backends\\llamacpp\\_slots.py", line 419 in _run
  File "~\\localm\\.python\\Lib\\threading.py", line 1012 in run

Extension modules: regex._regex, psutil._psutil_windows (total: 2)
"""


class TestStreamDeathPhase:
    def test_the_growth_trace_reads_as_context_creation(self):
        assert crash_phase_from_trace(_GROWTH_TRACE) == "context"

    def test_context_phase_names_the_context_creation(self):
        phase, clause = _stream_death("context", True, 0)
        assert phase.startswith("context creation")
        assert "creating a new context" in clause

    def test_context_phase_wins_over_streamed_tokens(self):
        phase, clause = _stream_death("context", False, 7)
        assert phase.startswith("context creation")
        assert clause

    @pytest.mark.parametrize("crash_phase", [None, "weights", "draft"])
    def test_other_phases_keep_prefill_and_decode(self, crash_phase):
        assert _stream_death(crash_phase, True, 0) == (
            "prefill/dispatch (no response received yet)", "")
        assert _stream_death(crash_phase, False, 3) == (
            "decode (3 token(s) already streamed)", "")


class TestRealWorkerDeathMidStream:
    """A real worker process aborts from a frame named like the context entry
    point while serving a streamed reply; the parent reads the captured trace."""

    @pytest.fixture(autouse=True)
    def _clean_fault_env(self):
        os.environ.pop(runner_mod._FAULT_ENV, None)
        yield
        os.environ.pop(runner_mod._FAULT_ENV, None)

    def _stream_error(self, monkeypatch, fault, mux):
        monkeypatch.setenv(runner_mod._FAULT_ENV, fault)
        monkeypatch.setenv("LOCALM_MODE", "log")
        r = ModelRunner()
        r._spawn()
        if mux:
            r._start_mux()
        try:
            with pytest.raises(RuntimeError) as ei:
                list(r.chat_stream(messages=[{"role": "user", "content": "hi"}]))
            return ei.value
        finally:
            r.shutdown(grace=0)

    @pytest.mark.parametrize("mux", [False, True], ids=["single", "slots"])
    def test_abort_in_context_creation_is_reported_as_one(self, monkeypatch, caplog, mux):
        with caplog.at_level(logging.ERROR, logger="localm"):
            exc = self._stream_error(monkeypatch, "abort-in-context", mux)
        text = str(exc)
        assert "Native inference fault" in text
        assert "creating a new context for this request" in text
        assert getattr(exc, "before_reply", None) is True
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert "died mid-stream during context creation" in logged
        assert "prefill/dispatch" not in logged

    @pytest.mark.parametrize("fault, says", [("abort-in-context", True), ("abort", False)])
    def test_a_simple_command_names_context_creation_only_for_it(self, monkeypatch,
                                                                  fault, says):
        monkeypatch.setenv(runner_mod._FAULT_ENV, fault)
        monkeypatch.setenv("LOCALM_MODE", "log")
        r = ModelRunner()
        r._spawn()
        try:
            with pytest.raises(RuntimeError) as ei:
                r.count_tokens("hi")
        finally:
            r.shutdown(grace=0)
        text = str(ei.value)
        assert "while handling 'count_tokens'" in text
        assert ("while creating a new context" in text) is says
        assert "conversation outgrows" not in text

    @pytest.mark.parametrize("mux", [False, True], ids=["single", "slots"])
    def test_abort_elsewhere_stays_a_prefill_death(self, monkeypatch, caplog, mux):
        with caplog.at_level(logging.ERROR, logger="localm"):
            exc = self._stream_error(monkeypatch, "abort", mux)
        assert "creating a new context" not in str(exc)
        assert getattr(exc, "before_reply", None) is True, "no token was received yet"
        logged = "\n".join(r.getMessage() for r in caplog.records)
        assert "died mid-stream during prefill/dispatch" in logged
