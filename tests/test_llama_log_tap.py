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
CPU_LINE = b"sched_reserve:        CPU compute buffer size =  1098.08 MiB\n"
MEMORY_DONE = b"llama_context: enumerating backends\n"
DESTRUCTOR_LINE = (b"~llama_context:      ROCm0 compute buffer size is 1395.0234 MiB, "
                   b"matches expectation of 1395.0234 MiB\n")


class TestInstallWithoutARuntime:
    def test_a_runtime_that_cannot_be_loaded_is_not_installed(self, monkeypatch):
        from localm.inference.backends.llamacpp import _api

        def refuse():
            raise RuntimeError("Cannot find libllama.so")

        monkeypatch.setattr(_api, "load_lib", refuse)
        assert _logtap.install() is False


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

    def test_a_logged_buffer_is_the_live_one_and_the_next_replaces_it(self):
        llm = self._llm()
        position = _logtap.mark()
        _logtap.record(DEVICE_LINE)
        llm._record_compute(position)
        assert llm.compute_buffer_bytes() == int(1693.09 * MIB)
        position = _logtap.mark()
        _logtap.record(b"sched_reserve:      ROCm0 compute buffer size =  1200.00 MiB\n")
        llm._record_compute(position)
        assert llm.compute_buffer_bytes() == 1200 * MIB

    def test_an_unlogged_creation_warns_once_naming_the_runtime(self, caplog):
        llm = self._llm()
        position = _logtap.mark()
        _logtap.record(DEVICE_LINE)
        llm._record_compute(position)
        with caplog.at_level(logging.WARNING, logger="localm"):
            llm._record_compute(_logtap.mark())
            llm._record_compute(_logtap.mark())
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1 and "no compute buffer size" in warned[0]
        assert "llama.cpp (" in warned[0]
        assert llm.compute_buffer_bytes() is None


    def test_a_host_only_creation_does_not_warn(self, caplog):
        # A CPU-only runtime logs only the CPU compute buffer: there is no
        # device buffer to predict, and nothing is missing.
        llm = self._llm()
        with caplog.at_level(logging.DEBUG, logger="localm"):
            for _ in range(3):
                position = _logtap.mark()
                _logtap.record(CPU_LINE)
                llm._record_compute(position)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("host memory" in r.getMessage() for r in caplog.records
                   if r.levelno == logging.DEBUG)
        assert llm.compute_buffer_bytes() is None

    def test_a_fresh_load_on_a_cpu_runtime_does_not_warn(self, caplog):
        # One load per model: each fresh instance on a CPU-only runtime.
        with caplog.at_level(logging.WARNING, logger="localm"):
            for _ in range(4):
                llm = self._llm()
                position = _logtap.mark()
                _logtap.record(CPU_LINE)
                llm._record_compute(position)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestTheMainContextPathsRecordTheBuffer:
    """Every path that creates the main context records the compute buffer
    llama.cpp logs for it."""

    def _llm(self):
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096, _n_ctx_max=65536,
                              _n_ctx_grow=4096, _ctx_capacity=4096, _offload_kqv=True,
                              _kv_supported=True)
        llm._cached_tokens = []
        llm._tokenizer.is_eog.return_value = False
        return llm

    def test_the_single_reply_grow_records_the_logged_buffer(self):
        from tests.test_context_rightsize import _capacity_api, _generate
        llm = self._llm()
        api, _cp, created = _capacity_api(llm)
        make = api.llama_init_from_model.side_effect

        def init(model, params):
            _logtap.record(b"sched_reserve:      ROCm0 compute buffer size =  1500.00 MiB\n")
            return make(model, params)
        api.llama_init_from_model.side_effect = init
        _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=4096)
        assert created
        assert llm.compute_buffer_bytes() == 1500 * MIB

    def test_the_slot_context_records_the_logged_buffer(self):
        from unittest.mock import patch
        llm = self._llm()
        llm._ctx_ptr = None

        def init(_model, _params):
            _logtap.record(b"sched_reserve:      ROCm0 compute buffer size =  1600.00 MiB\n")
            return 333
        with patch("localm.inference.backends.llamacpp.llama.api") as api, \
                patch.object(type(llm), "_apply_parallel_params"), \
                patch.object(type(llm), "_apply_moe_cache"), \
                patch.object(type(llm), "_apply_adapters"):
            api.llama_init_from_model.side_effect = init
            api.llama_context_default_params.return_value = type(
                "CP", (), {})()
            llm._new_slots_context(111, 8192, True)
        assert llm.compute_buffer_bytes() == 1600 * MIB


class _FakeApi:
    """llama.cpp's native calls the probe makes, logging a compute buffer line
    per created context sized by its cells."""

    def __init__(self, line_for=None, handle=555):
        self.line_for = line_for or (lambda n: b"sched_reserve:      ROCm0 compute "
                                     b"buffer size = %d.00 MiB\n" % (n // 4))
        self.handle = handle
        self.created = []
        self.freed = []
        self.loaded = []

    def llama_context_default_params(self):
        return type("CP", (), {})()

    def llama_model_load_from_file(self, path, params):
        self.loaded.append((path, params))
        return self.handle

    def llama_init_from_model(self, model, params):
        self.created.append((model, params.n_ctx, params.offload_kqv))
        _logtap.record(self.line_for(params.n_ctx))
        return 777

    def llama_free(self, ctx):
        self.freed.append(ctx)


class TestMeasureComputeBuffer:
    def _llm(self, params="params"):
        from unittest.mock import patch
        llm = make_bare_llama(_model_ptr=111)
        llm._probe_params = params
        llm._probe_path = "model.gguf"
        patch.object(type(llm), "_apply_parallel_params").start()
        patch.object(type(llm), "_apply_moe_cache").start()
        return llm

    def _run(self, llm, api, *windows):
        from unittest.mock import patch
        with patch("localm.inference.backends.llamacpp.llama.api", api):
            return [llm.measure_compute_buffer(n) for n in windows]

    def teardown_method(self, _method):
        from unittest.mock import patch
        patch.stopall()

    def test_the_target_is_measured_on_a_metadata_only_handle_and_freed(self):
        api = _FakeApi()
        llm = self._llm()
        assert self._run(llm, api, 8192) == [2048 * MIB]
        assert api.loaded == [("model.gguf", "params")]
        assert api.created == [(555, 8192, True)] and api.freed == [777]

    def test_a_size_is_measured_once_and_the_handle_made_once(self):
        api = _FakeApi()
        llm = self._llm()
        assert self._run(llm, api, 8192, 8192, 16384) == [2048 * MIB, 2048 * MIB, 4096 * MIB]
        assert len(api.loaded) == 1 and len(api.created) == 2

    def test_a_host_only_line_is_not_a_measurement(self):
        api = _FakeApi(line_for=lambda n: HOST_LINE)
        assert self._run(self._llm(), api, 8192) == [None]

    def test_a_load_with_no_recorded_parameters_measures_nothing(self):
        api = _FakeApi()
        assert self._run(self._llm(params=None), api, 8192) == [None]
        assert api.loaded == []

    def test_a_handle_that_cannot_be_made_warns_once(self, caplog):
        api = _FakeApi(handle=None)
        llm = self._llm()
        with caplog.at_level(logging.WARNING, logger="localm"):
            assert self._run(llm, api, 8192, 16384) == [None, None]
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1 and "metadata-only handle" in warned[0]

    def test_close_frees_the_handle(self):
        from unittest.mock import patch
        api = _FakeApi()
        llm = self._llm()
        self._run(llm, api, 8192)
        with patch("localm.inference.backends.llamacpp.llama.api") as native:
            llm.close()
        assert 555 in [c.args[0] for c in native.llama_model_free.call_args_list]


class TestTheProbeParameters:
    def test_the_copy_loads_no_weights_and_keeps_the_placement(self):
        import ctypes
        from localm.inference.backends.llamacpp._structs import LlamaModelParamsV3
        from localm.inference.backends.llamacpp.llama import _probe_model_params
        mp = LlamaModelParamsV3()
        mp.n_gpu_layers = 33
        mp.tensor_buft_overrides = 1234
        mp.progress_callback = 99
        probe = _probe_model_params(mp)
        assert probe.no_alloc is True and probe.progress_callback is None
        assert probe.n_gpu_layers == 33 and probe.tensor_buft_overrides == 1234
        assert ctypes.addressof(probe) != ctypes.addressof(mp)
        assert not mp.no_alloc and mp.progress_callback == 99

    def test_a_non_native_value_gives_none(self):
        from localm.inference.backends.llamacpp.llama import _probe_model_params
        assert _probe_model_params(object()) is None


class TestTheContractScript:
    def _script(self):
        import importlib.util
        from pathlib import Path
        spec = importlib.util.spec_from_file_location(
            "check_llama_log_contract",
            Path(__file__).resolve().parents[1] / "scripts" / "check_llama_log_contract.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _model(self, tmp_path, monkeypatch, *, lines, live, measured):
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x")

        class _Llm:
            def __init__(self, *a, **kw):
                for line in lines:
                    _logtap._on_log(0, line, None)

            def compute_buffer_bytes(self):
                return live

            def measure_compute_buffer(self, n):
                return measured

            def close(self):
                pass
        monkeypatch.setattr("localm.inference.backends.llamacpp.llama.LlamaCpp", _Llm)
        return model

    def test_a_missing_model_is_refused(self, tmp_path):
        assert self._script().main(["--model", str(tmp_path / "none.gguf")]) == 2

    def test_a_device_line_for_both_measurements_passes(self, tmp_path, monkeypatch, capsys):
        model = self._model(tmp_path, monkeypatch, lines=[MEMORY_DONE, DEVICE_LINE, HOST_LINE],
                            live=10 * MIB, measured=12 * MIB)
        assert self._script().main(["--model", str(model)]) == 0
        assert "PASS" in capsys.readouterr().out

    def test_a_context_creation_without_the_memory_done_line_fails(
            self, tmp_path, monkeypatch, capsys):
        model = self._model(tmp_path, monkeypatch, lines=[DEVICE_LINE, HOST_LINE],
                            live=10 * MIB, measured=12 * MIB)
        assert self._script().main(["--model", str(model)]) == 1
        assert "enumerating backends" in capsys.readouterr().out
        assert _logtap._listeners == []

    def test_host_lines_alone_fail_and_are_named(self, tmp_path, monkeypatch, capsys):
        model = self._model(tmp_path, monkeypatch, lines=[HOST_LINE], live=None, measured=None)
        assert self._script().main(["--model", str(model)]) == 1
        out = capsys.readouterr().out
        assert "FAIL" in out and "ROCm_Host" in out

    def test_a_missing_measurement_alone_fails(self, tmp_path, monkeypatch, capsys):
        model = self._model(tmp_path, monkeypatch, lines=[DEVICE_LINE],
                            live=10 * MIB, measured=None)
        assert self._script().main(["--model", str(model)]) == 1
        assert "metadata-only measurement" in capsys.readouterr().out
