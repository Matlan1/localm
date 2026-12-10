# SPDX-License-Identifier: AGPL-3.0-or-later
"""The llama.cpp log tap records the compute buffer a context creation logs, forwards
every line to stderr, and LlamaCpp turns the record into the figures the
context-growth gate charges."""

import logging

import pytest

from localm.inference.backends.llamacpp import _logtap
from tests._bare_llama import make_bare_llama

MIB = 1024 * 1024
DEVICE_LINE = b"sched_reserve:      ROCm0 compute buffer size =  1693.09 MiB\n"
HOST_LINE = b"sched_reserve:  ROCm_Host compute buffer size =   122.11 MiB\n"
DESTRUCTOR_LINE = (b"~llama_context:      ROCm0 compute buffer size is 1395.0234 MiB, "
                   b"matches expectation of 1395.0234 MiB\n")


class TestParse:
    def test_a_device_line_gives_its_bytes(self):
        assert _logtap.parse_compute_line(DEVICE_LINE.decode()) == [
            ("ROCm0", int(1693.09 * MIB))]

    def test_the_destructor_report_is_not_a_compute_buffer_line(self):
        assert _logtap.parse_compute_line(DESTRUCTOR_LINE.decode()) == []

    def test_other_text_gives_nothing(self):
        assert _logtap.parse_compute_line("llama_kv_cache: ROCm0 KV buffer size = 768.00 MiB") == []

    @pytest.mark.parametrize("name,host", [("CPU", True), ("CPU_Mapped", True),
                                           ("ROCm_Host", True), ("CUDA_Host", True),
                                           ("ROCm0", False), ("Vulkan0", False),
                                           ("Metal", False)])
    def test_host_devices_are_told_apart(self, name, host):
        assert _logtap.is_host_device(name) is host


class TestRecord:
    def test_the_device_lines_since_a_mark_are_summed_without_the_host_ones(self):
        position = _logtap.mark()
        _logtap.record(DEVICE_LINE)
        _logtap.record(HOST_LINE)
        assert _logtap.compute_since(position) == int(1693.09 * MIB)
        assert [n for n, _b in _logtap.lines_since(position)] == ["ROCm0", "ROCm_Host"]

    def test_nothing_logged_since_the_mark_is_none(self):
        _logtap.record(DEVICE_LINE)
        assert _logtap.compute_since(_logtap.mark()) is None

    def test_only_host_lines_is_none(self):
        position = _logtap.mark()
        _logtap.record(HOST_LINE)
        assert _logtap.compute_since(position) is None

    def test_the_callback_forwards_the_line_to_stderr_and_records_it(self, capfd):
        position = _logtap.mark()
        _logtap._on_log(2, DEVICE_LINE, None)
        assert capfd.readouterr().err == DEVICE_LINE.decode()
        assert _logtap.compute_since(position) == int(1693.09 * MIB)

    def test_the_callback_never_raises(self):
        _logtap._on_log(2, None, None)
        _logtap._on_log(2, b"\xff\xfe not utf-8 compute buffer size = x MiB\n", None)


class TestTheLoadsFigures:
    def _llm(self):
        return make_bare_llama()

    def test_a_logged_buffer_is_the_live_one_and_the_largest_is_kept(self):
        llm = self._llm()
        position = _logtap.mark()
        _logtap.record(DEVICE_LINE)
        llm._record_compute(position)
        small = llm.compute_buffer_bytes()
        assert small == (int(1693.09 * MIB), int(1693.09 * MIB))
        position = _logtap.mark()
        _logtap.record(b"sched_reserve:      ROCm0 compute buffer size =  1200.00 MiB\n")
        llm._record_compute(position)
        assert llm.compute_buffer_bytes() == (1200 * MIB, int(1693.09 * MIB))

    def test_an_unlogged_creation_warns_once_and_keeps_the_largest(self, caplog):
        llm = self._llm()
        position = _logtap.mark()
        _logtap.record(DEVICE_LINE)
        llm._record_compute(position)
        with caplog.at_level(logging.WARNING, logger="localm"):
            llm._record_compute(_logtap.mark())
            llm._record_compute(_logtap.mark())
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1 and "compute buffer" in warned[0]
        assert llm.compute_buffer_bytes() == (None, int(1693.09 * MIB))


class TestTheContractScript:
    def test_a_missing_model_is_refused(self, tmp_path, capsys):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location(
            "check_llama_log_contract",
            Path(__file__).resolve().parents[1] / "scripts" / "check_llama_log_contract.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.main(["--model", str(tmp_path / "none.gguf")]) == 2
