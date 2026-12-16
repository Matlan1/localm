# SPDX-License-Identifier: AGPL-3.0-or-later
"""An ``auto`` load that reads the weights into memory and runs out of system RAM
while doing it is run once more with the model file memory-mapped, and says so.
Any other failure stays the error it is."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.base import ModelLoadCancelled
from localm.inference.backends.gguf import GgufBackend, _read_failed_for_memory
from localm.inference.backends.llamacpp._runner import (NativeLoadCrashError,
                                                        UnexpectedLoadError)
from localm.inference.backends.llamacpp._sizing import MmapDecision

GIB = 1024 ** 3
RUNNER = "localm.inference.backends.llamacpp._runner.ModelRunner"
OOM = "localm.sysstats.oom_kill_count"
META = {"n_layers": 8, "kv_bytes_per_token": 0, "supports_images": False, "mmap": True}
NO_RAM = RuntimeError("unable to allocate CPU buffer")


def _decision(reason="fits_commit", use_mmap=False):
    return MmapDecision(use_mmap, reason, 18 * GIB, 32 * GIB, 12 * GIB, None, 40 * GIB, 17 * GIB)


def _backend(cancel=None):
    b = GgufBackend("m.gguf", use_mmap="auto")
    b._load_cancel = cancel
    b._runner = MagicMock()
    return b


def _second(result=META):
    runner = MagicMock()
    if isinstance(result, BaseException):
        runner.spawn_and_load.side_effect = result
    else:
        runner.spawn_and_load.return_value = result
    return runner


class TestTheMappedRetry:
    def test_running_out_of_ram_is_retried_mapped_and_reported(self):
        b = _backend()
        first = b._runner
        first.spawn_and_load.side_effect = NO_RAM
        second = _second()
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
        first.shutdown.assert_called_once_with(grace=0)
        assert b._runner is second

    def test_a_load_that_works_the_first_time_is_left_alone(self):
        b = _backend()
        b._runner.spawn_and_load.return_value = META
        decision = _decision()
        meta, same = b._spawn_and_load({"use_mmap": False}, decision, 60.0)
        assert meta is META and same is decision and b.mmap_read_failed is False

    def test_the_retry_gets_what_is_left_of_the_timeout(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        second = _second()
        clock = iter([100.0, 130.0, 130.0, 130.0])
        with patch(RUNNER, return_value=second), \
             patch("time.monotonic", lambda: next(clock)), \
             patch("localm.inference.backends.gguf.console"):
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert second.spawn_and_load.call_args.kwargs["timeout"] == pytest.approx(30.0)

    def test_nothing_left_of_the_timeout_raises_the_first_error(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        clock = iter([100.0, 200.0, 200.0])
        with patch(RUNNER) as runner_class, patch("time.monotonic", lambda: next(clock)), \
             pytest.raises(RuntimeError) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value is NO_RAM
        runner_class.assert_not_called()

    @pytest.mark.parametrize("decision", [
        _decision("user_off"), _decision("exceeds_ram", None), _decision("partial_offload", None)])
    def test_only_a_read_the_auto_decision_chose_is_retried(self, decision):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        with patch(RUNNER) as runner_class, pytest.raises(RuntimeError):
            b._spawn_and_load({"use_mmap": False}, decision, 60.0)
        runner_class.assert_not_called()

    @pytest.mark.parametrize("reason", ["fits_ram", "fits_commit"])
    def test_both_auto_read_reasons_are_retried(self, reason):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        with patch(RUNNER, return_value=_second()), patch("localm.inference.backends.gguf.console"):
            _meta, decision = b._spawn_and_load({"use_mmap": False}, _decision(reason), 60.0)
        assert decision.reason == "read_failed"


class TestWhenTheRetryDoesNotRun:
    def test_a_superseded_load_is_reported_as_superseded_untouched(self):
        b = _backend()
        cancelled = ModelLoadCancelled("superseded")
        b._runner.spawn_and_load.side_effect = cancelled
        with patch(RUNNER) as runner_class, pytest.raises(ModelLoadCancelled) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value is cancelled
        runner_class.assert_not_called()

    def test_a_cancel_that_is_already_set_stops_the_retry(self):
        cancel = threading.Event()
        b = _backend(cancel)

        def _fail(*_args, **_kwargs):
            cancel.set()
            raise NO_RAM

        b._runner.spawn_and_load.side_effect = _fail
        with patch(RUNNER) as runner_class, pytest.raises(ModelLoadCancelled) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value.__cause__ is NO_RAM
        runner_class.assert_not_called()

    def test_a_cancel_during_the_retry_passes_untouched(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        cancelled = ModelLoadCancelled("superseded")
        with patch(RUNNER, return_value=_second(cancelled)), \
             patch("localm.inference.backends.gguf.console"), \
             pytest.raises(ModelLoadCancelled) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value is cancelled
        assert b.mmap_read_failed is False

    @pytest.mark.parametrize("retry_error", [
        RuntimeError("the model file is damaged"),
        RuntimeError("Model load timed out after 30s - the worker process may be hung")])
    def test_another_failure_of_the_mapped_load_is_raised_with_the_first_as_its_cause(
            self, retry_error):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NO_RAM
        with patch(RUNNER, return_value=_second(retry_error)), \
             patch("localm.inference.backends.gguf.console"), \
             pytest.raises(RuntimeError) as err:
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert err.value is retry_error and err.value.__cause__ is NO_RAM
        assert b.mmap_read_failed is False


class TestWhatCountsAsRunningOutOfRam:
    @pytest.mark.parametrize("exc", [
        RuntimeError("unable to allocate CPU buffer"),
        RuntimeError("load failed: unable to allocate CPU buffer\nggml_backend_cpu_buffer_type"
                     "_alloc_buffer: failed to allocate buffer of size 18253611008")])
    def test_the_runtimes_own_error_for_the_plain_cpu_buffer_is_retried(self, exc):
        assert _read_failed_for_memory(exc) is True

    @pytest.mark.parametrize("exc", [
        RuntimeError("unable to allocate CPU_Mapped buffer"),
        RuntimeError("unable to allocate ROCm0 buffer"),
        RuntimeError("unable to allocate ROCm_Host buffer"),
        RuntimeError("unable to allocate CPU KV buffer"),
        RuntimeError("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000 MiB on "
                     "device 0: cudaMalloc failed: out of memory"),
        RuntimeError("Failed to create llama context: unable to allocate CPU buffer"),
        RuntimeError("Model load timed out after 600s: unable to allocate CPU buffer"),
        RuntimeError("the model file is damaged"), RuntimeError("out of memory"),
        UnexpectedLoadError("unable to allocate CPU buffer"),
        ModelLoadCancelled("unable to allocate CPU buffer"), ValueError("unable to allocate")])
    def test_everything_else_stays_an_error(self, exc):
        assert _read_failed_for_memory(exc) is False

    @pytest.mark.parametrize("phase,killed,expected", [
        (None, True, True), ("weights", True, True), (None, False, False),
        ("weights", False, False), ("context", True, False), ("draft", True, False)])
    def test_a_crash_counts_only_when_the_kernel_killed_the_worker(self, phase, killed, expected):
        crash = NativeLoadCrashError("crashed", phase=phase)
        assert _read_failed_for_memory(crash, killed) is expected

    def test_a_worker_the_kernel_killed_is_retried_mapped(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NativeLoadCrashError("killed", phase=None)
        with patch(OOM, side_effect=[3, 4]), patch(RUNNER, return_value=_second()), \
             patch("localm.inference.backends.gguf.console"):
            _meta, decision = b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        assert decision.reason == "read_failed"

    def test_a_crash_with_no_kill_counted_is_not(self):
        b = _backend()
        crash = NativeLoadCrashError("crashed", phase=None)
        b._runner.spawn_and_load.side_effect = crash
        with patch(OOM, side_effect=[3, 3]), patch(RUNNER) as runner_class, \
             pytest.raises(NativeLoadCrashError):
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        runner_class.assert_not_called()

    def test_a_crash_where_the_kill_count_cannot_be_read_is_not(self):
        b = _backend()
        b._runner.spawn_and_load.side_effect = NativeLoadCrashError("crashed", phase=None)
        with patch(OOM, return_value=None), patch(RUNNER) as runner_class, \
             pytest.raises(NativeLoadCrashError):
            b._spawn_and_load({"use_mmap": False}, _decision(), 60.0)
        runner_class.assert_not_called()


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

    def test_a_read_beyond_available_ram_has_its_own_flag_and_note(self):
        state = self._state(effective=False)
        assert state["mmap_read_beyond_ram"] is True and state["mmap_note"] == "a note"
        assert "mmap_ram_short" not in state and "mmap_read_failed" not in state

    def test_a_failed_read_has_its_own_flag_and_note(self):
        state = self._state(effective=True, read_failed=True)
        assert state["mmap_read_failed"] is True and state["mmap_note"] == "a note"
        assert "mmap_ram_short" not in state and "mmap_read_beyond_ram" not in state

    def test_use_mmap_off_keeps_its_own_flag(self):
        state = self._state(effective=False, setting="off")
        assert state["mmap_ram_short"] is True and "mmap_read_beyond_ram" not in state

    def test_a_mapped_load_that_did_not_fail_reports_no_stale_warning(self):
        state = self._state(effective=True)
        assert not {"mmap_ram_short", "mmap_read_failed", "mmap_read_beyond_ram"} & set(state)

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


class TestTheKernelKillCount:
    def test_v2_counts_the_kills_in_the_own_cgroup(self, tmp_path, monkeypatch):
        from localm import sysstats
        d = tmp_path / "app"
        d.mkdir()
        (d / "memory.events").write_text("low 0\nhigh 0\nmax 4\noom 2\noom_kill 2\n")
        proc = tmp_path / "proc"
        proc.write_text("0::/app\n")
        monkeypatch.setattr(sysstats.sys, "platform", "linux")
        assert sysstats.oom_kill_count(tmp_path, proc) == 2

    def test_v1_reads_the_oom_control_file(self, tmp_path, monkeypatch):
        from localm import sysstats
        d = tmp_path / "memory" / "app"
        d.mkdir(parents=True)
        (d / "memory.oom_control").write_text("oom_kill_disable 0\nunder_oom 0\noom_kill 5\n")
        proc = tmp_path / "proc"
        proc.write_text("4:memory:/app\n")
        monkeypatch.setattr(sysstats.sys, "platform", "linux")
        assert sysstats.oom_kill_count(tmp_path, proc) == 5

    def test_no_counter_and_other_platforms_are_unknown(self, tmp_path, monkeypatch):
        from localm import sysstats
        (tmp_path / "app").mkdir()
        proc = tmp_path / "proc"
        proc.write_text("0::/app\n")
        monkeypatch.setattr(sysstats.sys, "platform", "linux")
        assert sysstats.oom_kill_count(tmp_path, proc) is None
        monkeypatch.setattr(sysstats.sys, "platform", "win32")
        assert sysstats.oom_kill_count(tmp_path, proc) is None
