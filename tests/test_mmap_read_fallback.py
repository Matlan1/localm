# SPDX-License-Identifier: AGPL-3.0-or-later
"""An ``auto`` load that reads the weights into memory and fails for lack of
memory is run once more with the model file memory-mapped, and says so."""

from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.base import ModelLoadCancelled
from localm.inference.backends.gguf import GgufBackend, _read_failed_for_memory
from localm.inference.backends.llamacpp._runner import (NativeLoadCrashError,
                                                        UnexpectedLoadError)
from localm.inference.backends.llamacpp._sizing import MmapDecision

GIB = 1024 ** 3
RUNNER = "localm.inference.backends.llamacpp._runner.ModelRunner"
META = {"n_layers": 8, "kv_bytes_per_token": 0, "supports_images": False, "mmap": True}


def _decision(reason="fits_commit", use_mmap=False):
    return MmapDecision(use_mmap, reason, 18 * GIB, 32 * GIB, 12 * GIB, None, 40 * GIB, 17 * GIB)


def _backend():
    b = GgufBackend("m.gguf", use_mmap="auto")
    b._load_cancel = None
    b._runner = MagicMock()
    return b


ALLOC = RuntimeError("unable to allocate CPU buffer of 18253611008 bytes")


class TestTheMappedRetry:
    def test_a_failed_allocation_is_retried_mapped_and_reported(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = ALLOC
        second = MagicMock()
        second.spawn_and_load.return_value = META
        params = {"use_mmap": False, "pin_check": True, "pin_host_bytes": 5, "n_ctx": 512}
        with patch(RUNNER, return_value=second), \
             patch("localm.inference.backends.gguf.console") as console:
            meta, decision = b._spawn_and_load(params, _decision(), 60.0)
        assert meta is META
        assert (decision.use_mmap, decision.reason) == (True, "read_failed")
        mapped = second.spawn_and_load.call_args.args[0]
        assert mapped == {"use_mmap": True, "n_ctx": 512}
        assert params["use_mmap"] is False and params["pin_check"] is True
        assert b.mmap_read_failed is True
        assert "reading 17.0 GB of weights into memory failed" in b.mmap_ram_short_note
        assert "memory-maps the model file" in b.mmap_ram_short_note
        assert b.last_mmap_decision is decision
        assert "failed, so" in str(console.print.call_args.args[0])

    def test_a_load_that_works_the_first_time_is_left_alone(self):
        b = _backend()
        b._runner.spawn_and_load.return_value = META
        decision = _decision()
        meta, same = b._spawn_and_load({"use_mmap": False}, decision, 60.0)
        assert meta is META and same is decision and b.mmap_read_failed is False

    def test_the_first_failure_is_raised_when_the_mapped_load_fails_too(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = ALLOC
        second = MagicMock()
        second.spawn_and_load.side_effect = RuntimeError("model file is damaged")
        with patch(RUNNER, return_value=second), \
             patch("localm.inference.backends.gguf.console"), \
             pytest.raises(RuntimeError) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value is ALLOC
        assert b.mmap_read_failed is False

    @pytest.mark.parametrize("decision", [
        _decision("user_off"), _decision("exceeds_ram", None), _decision("fits_ram", None),
        _decision("partial_offload", None)])
    def test_only_a_read_the_auto_decision_chose_is_retried(self, decision):
        b = _backend()
        b._runner.spawn_and_load.side_effect = ALLOC
        with patch(RUNNER) as runner_class, pytest.raises(RuntimeError):
            b._spawn_and_load({"use_mmap": False}, decision, 60.0)
        runner_class.assert_not_called()

    @pytest.mark.parametrize("reason", ["fits_ram", "fits_commit"])
    def test_both_auto_read_reasons_are_retried(self, reason):
        b = _backend()
        b._runner.spawn_and_load.side_effect = ALLOC
        second = MagicMock()
        second.spawn_and_load.return_value = META
        with patch(RUNNER, return_value=second), patch("localm.inference.backends.gguf.console"):
            _meta, decision = b._spawn_and_load({"use_mmap": False}, _decision(reason), 60.0)
        assert decision.reason == "read_failed"


class TestWhatCountsAsAMemoryFailure:
    @pytest.mark.parametrize("exc", [
        RuntimeError("unable to allocate CPU buffer"),
        RuntimeError("ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer"),
        RuntimeError("std::bad_alloc"), RuntimeError("Out of memory while loading"),
        NativeLoadCrashError("crashed", phase=None),
        NativeLoadCrashError("crashed", phase="weights")])
    def test_these_are_retried(self, exc):
        assert _read_failed_for_memory(exc) is True

    @pytest.mark.parametrize("exc", [
        RuntimeError("Model load timed out after 600s - out of memory?"),
        RuntimeError("the model file is damaged"), RuntimeError("unknown architecture"),
        NativeLoadCrashError("crashed", phase="context"),
        NativeLoadCrashError("crashed", phase="draft"),
        UnexpectedLoadError("unable to allocate in localm"),
        ModelLoadCancelled("superseded"), ValueError("alloc"), KeyboardInterrupt()])
    def test_these_are_not(self, exc):
        assert _read_failed_for_memory(exc) is False


def _engine(backend):
    from localm.inference.engine import Engine
    e = Engine.__new__(Engine)
    e._backend = backend
    return e


class TestTheUserIsTold:
    def _state(self, effective, read_failed=False, note="a note", setting="auto"):
        b = GgufBackend("m.gguf", use_mmap=setting)
        b.effective_use_mmap = effective
        b.mmap_forced_by_ram = read_failed
        b.mmap_read_failed = read_failed
        b.mmap_ram_short_note = note
        return _engine(b).mmap_state

    def test_a_read_beyond_available_ram_reports_the_warning(self):
        state = self._state(effective=False)
        assert state["mmap_ram_short"] is True and state["mmap_note"] == "a note"

    def test_a_failed_read_reports_the_warning(self):
        state = self._state(effective=True, read_failed=True)
        assert state["mmap_ram_short"] is True and state["mmap_note"] == "a note"

    def test_a_mapped_load_that_did_not_fail_reports_no_stale_warning(self):
        state = self._state(effective=True)
        assert "mmap_ram_short" not in state

    def test_the_warning_for_a_read_names_the_sizes_and_the_fallback(self):
        from localm.inference.mmap_setting import read_exceeds_available_note
        note = read_exceeds_available_note(17 * GIB, 12 * GIB, 40 * GIB)
        assert "17.0 GB of weights into memory with 12.0 GB of RAM available" in note
        assert "can still commit 40.0 GB" in note
        assert "memory-mapped instead" in note

    def test_the_backend_warns_before_a_read_that_exceeds_available_ram(self):
        decision = _decision()
        with patch("localm.inference.backends.gguf.console") as console:
            note = GgufBackend._warn_unmapped_weights_exceed_ram(decision)
        assert "17.0 GB of weights into memory with 12.0 GB of RAM available" in note
        console.print.assert_called_once()

    def test_the_backend_is_silent_when_the_read_fits_available_ram(self):
        decision = _decision("fits_ram")._replace(ram_available=40 * GIB)
        with patch("localm.inference.backends.gguf.console") as console:
            assert GgufBackend._warn_unmapped_weights_exceed_ram(decision) == ""
        console.print.assert_not_called()

    def test_the_off_warning_counts_the_bytes_read_not_the_mapped_table(self):
        decision = _decision("user_off")._replace(ram_available=19 * GIB)
        with patch("localm.inference.backends.gguf.console"):
            assert GgufBackend._warn_unmapped_weights_exceed_ram(decision) == ""
        decision = decision._replace(plain_bytes=None)
        with patch("localm.inference.backends.gguf.console"):
            assert "18.0 GB" in GgufBackend._warn_unmapped_weights_exceed_ram(decision)

    def test_the_stall_note_counts_the_bytes_read_not_the_mapped_table(self):
        decision = _decision("exceeds_ram", None)
        with patch("localm.debuglog.logger"):
            line = GgufBackend._note_mapped_load_may_stall(decision)
        assert "the 17.0 GB of weights kept in system RAM" in line
