# SPDX-License-Identifier: AGPL-3.0-or-later
"""The video memory a load needs is read from the runtime's memory breakdown:
the figures kept per load shape, the layer count found from them, the plan, the
explicit-layers check and the context growth sized from them, and the estimate
that answers when the runtime cannot."""

from __future__ import annotations

import io
import json
import logging
from types import SimpleNamespace

import pytest

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _breakdown as bd
from localm.inference.backends.llamacpp import _loader, _measured
from localm.inference.backends.llamacpp._measured import Measured
from localm.inference.backends.llamacpp._sizing import VramSizingMixin

MIB = 1024 ** 2
LAYERS = 64


def _figures(model, context, compute, host=0):
    return Measured(model * MIB, context * MIB, compute * MIB, host * MIB)


# ---- the kept figures ----------------------------------------------------


def test_device_figures_split_video_memory_from_host_buffers():
    got = _measured.device_figures({
        "ROCm0": [900, 80, 30], "ROCm_Host": [50, 0, 4], "CPU": [10, 5, 1]})
    assert got == Measured(900, 80, 30, 70)
    assert got.device == 1010


@pytest.fixture
def home(tmp_path, monkeypatch):
    from localm import config
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(config, "HOME_DIR", folder)
    monkeypatch.setattr(_measured, "_KEPT", {})
    monkeypatch.setattr(_measured, "_FAILED", {})
    monkeypatch.setattr(_measured, "_warned_reasons", set())
    monkeypatch.setattr(_measured, "_disk_read", False)
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-1")
    return folder


@pytest.fixture
def model_file(tmp_path, home):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    return f


def _params(f, layers=99, moe=0):
    return {"model_path": str(f), "n_gpu_layers": layers, "n_cpu_moe": moe,
            "n_ctx": 4096, "n_ctx_max": 4096, "n_ctx_grow": 4096}


class _Fetch:
    def __init__(self, answer=None):
        self.calls = []
        self.answer = answer

    def __call__(self, params, n_ctxs):
        self.calls.append((dict(params), list(n_ctxs)))
        if self.answer is not None:
            return self.answer
        n = n_ctxs[0]
        return {"read": {n: {"ROCm0": [1000, n // 64, 100]}}, "why": ""}


class _NoAnswer:
    def __init__(self):
        self.calls = []

    def __call__(self, params, n_ctxs):
        self.calls.append(n_ctxs)
        return None


def test_a_load_shape_is_read_once_and_then_kept(model_file):
    fetch = _Fetch()
    first, why = _measured.read(_params(model_file), 4096, fetch=fetch)
    again, _ = _measured.read(_params(model_file), 4096, fetch=fetch)
    assert why == "" and first == again == Measured(1000, 64, 100, 0)
    assert len(fetch.calls) == 1
    assert fetch.calls[0][1] == [4096]


def test_every_part_of_the_load_shape_is_part_of_the_key(model_file, monkeypatch):
    fetch = _Fetch()
    _measured.read(_params(model_file), 4096, fetch=fetch)
    _measured.read(_params(model_file), 8192, fetch=fetch)
    _measured.read(_params(model_file, layers=30), 4096, fetch=fetch)
    _measured.read(_params(model_file, moe=5), 4096, fetch=fetch)
    other = dict(_params(model_file), kv_cache_type="q8_0")
    _measured.read(other, 4096, fetch=fetch)
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-2")
    _measured.read(_params(model_file), 4096, fetch=fetch)
    assert len(fetch.calls) == 6


def test_a_changed_model_file_is_read_again(model_file):
    fetch = _Fetch()
    _measured.read(_params(model_file), 4096, fetch=fetch)
    model_file.write_bytes(b"\0" * 128)
    _measured.read(_params(model_file), 4096, fetch=fetch)
    assert len(fetch.calls) == 2


def test_cached_answers_from_what_is_kept_and_never_reads(model_file):
    fetch = _Fetch()
    assert _measured.cached(_params(model_file), 4096) is None
    _measured.read(_params(model_file), 4096, fetch=fetch)
    assert _measured.cached(_params(model_file), 4096) == Measured(1000, 64, 100, 0)
    assert len(fetch.calls) == 1


def test_a_read_that_fails_says_why_and_is_not_kept(model_file, monkeypatch):
    monkeypatch.setattr(_measured, "FAILURE_KEPT_SECONDS", -1.0)
    got, why = _measured.read(_params(model_file), 4096, fetch=lambda p, n: None)
    assert got is None and "no answer" in why
    refused = {"read": {}, "why": "the export has no known map layout"}
    got, why = _measured.read(_params(model_file), 4096, fetch=lambda p, n: refused)
    assert got is None and why == "the export has no known map layout"
    got, why = _measured.read(_params(model_file), 4096, fetch=lambda p, n: {"read": {}, "why": ""})
    assert got is None and why
    assert _measured.cached(_params(model_file), 4096) is None


def test_an_unreadable_model_file_is_not_read(tmp_path):
    got, why = _measured.read(_params(tmp_path / "missing.gguf"), 4096, fetch=_Fetch())
    assert got is None and "cannot be read" in why


def test_the_probe_daemons_reason_is_what_a_failed_read_reports(model_file, monkeypatch):
    monkeypatch.setattr(_loader, "breakdown_isolated", lambda p, n: None)
    monkeypatch.setattr(_loader, "last_probe_error", lambda: "breakdown failed: bad tensor")
    got, why = _measured.read(_params(model_file), 4096)
    assert got is None and why == "breakdown failed: bad tensor"


# ---- the layer count -----------------------------------------------------


def _linear(per_layer=250, fixed=500, kv_per_layer=20, probes=None):
    """Figures of a model with 250 MiB of weights and 20 MiB of KV cache per
    layer on the device and 500 MiB of compute buffer."""
    def probe(layers):
        if probes is not None:
            probes.append(layers)
        return _figures(per_layer * layers, kv_per_layer * layers, fixed)
    return probe


def test_the_most_layers_that_fit_are_found_within_four_reads():
    probes = []
    layers, figures = _measured.fit_layers(
        9000 * MIB, LAYERS, _linear(probes=probes), guess=40)
    assert layers == 31 and figures.device <= 9000 * MIB
    assert _figures(250 * 32, 20 * 32, 500).device > 9000 * MIB
    assert len(probes) <= _measured.MAX_PROBES


def test_every_layer_that_fits_is_one_read():
    probes = []
    layers, figures = _measured.fit_layers(
        99999 * MIB, LAYERS, _linear(probes=probes), guess=LAYERS)
    assert layers == LAYERS and probes == [LAYERS]


def test_bytes_no_read_shows_are_taken_off_the_free_figure():
    layers, _ = _measured.fit_layers(9000 * MIB, LAYERS, _linear(), guess=40,
                                     extra=1000 * MIB)
    assert layers == 27


def test_no_count_that_fits_is_zero_layers_and_not_a_failure():
    assert _measured.fit_layers(400 * MIB, LAYERS, _linear(), guess=10) == (0, None)


def test_a_read_that_fails_gives_no_answer():
    assert _measured.fit_layers(9000 * MIB, LAYERS, lambda n: None, guess=10) is None


def test_the_guess_does_not_decide_the_answer():
    answers = {_measured.fit_layers(9000 * MIB, LAYERS, _linear(), guess=g)[0]
               for g in (1, 20, 31, 45, 64)}
    assert answers == {31}


# ---- the plan --------------------------------------------------------------


@pytest.fixture
def sized(tmp_path, monkeypatch):
    """A load of a 64-layer model with the runtime answering for it: weights
    250 MiB, KV cache 20 MiB per layer on the device, 500 MiB compute buffer."""
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    b.reads = []

    def read(self, layers, moe, ctx, n_ubatch=0):
        n = LAYERS if layers >= 99 else layers
        b.reads.append((layers, moe, ctx))
        return _figures(250 * n, 20 * n, 500)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", read)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 0))
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: 16304 * MIB)
    monkeypatch.setattr(b, "_model_bytes", lambda: 250 * LAYERS * MIB)
    monkeypatch.setattr(b, "_vram_model_bytes", lambda n: 250 * LAYERS * MIB)
    monkeypatch.setattr(b, "_cached_layer_count", lambda: LAYERS)
    monkeypatch.setattr(b, "_kv_bytes_per_token", lambda: 20 * LAYERS * MIB // 4096)
    monkeypatch.setattr(b, "_measured_extra_bytes", lambda compute: 0)
    monkeypatch.setattr(b, "_free_vram_bytes", lambda: 9000 * MIB)
    monkeypatch.setattr(b, "_free_within_budget", lambda free, total=None: free)
    return b


def test_the_full_offload_is_charged_as_the_runtime_reports_it(sized):
    model, kv, overhead = sized._full_offload_parts(1)
    assert (model, kv, overhead) == (250 * LAYERS * MIB, 20 * LAYERS * MIB, 500 * MIB)
    assert sized.reads[0][0] == 99


def test_what_no_breakdown_shows_is_added_to_the_overhead(sized, monkeypatch):
    monkeypatch.setattr(sized, "_measured_extra_bytes", lambda compute: 700 * MIB)
    assert sized._full_offload_parts(1)[2] == 1200 * MIB


def test_the_gpu_runtimes_own_context_is_charged_beside_what_no_breakdown_shows(
        tmp_path, monkeypatch):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    monkeypatch.setattr(b, "_spec_extra_vram_bytes", lambda: 700 * MIB)
    monkeypatch.setattr(b, "_projector_vram_bytes", lambda: 50 * MIB)
    monkeypatch.setattr(b, "_adapter_bytes", lambda: 5 * MIB)
    monkeypatch.setattr(_measured, "runtime_context_bytes", lambda: 300 * MIB)
    assert b._measured_extra_bytes(500 * MIB) == (755 + 300) * MIB


@pytest.mark.parametrize("platform, libraries, expected", [
    ("win32", ["ggml-hip.dll"], 300), ("win32", ["ggml-vulkan.dll"], 0),
    ("win32", ["ggml-cuda.dll"], 0), ("linux", ["libggml-hip.so", "ggml-hip.dll"], 0),
    ("darwin", [], 0),
])
def test_the_runtime_context_is_charged_only_where_it_was_measured(
        tmp_path, monkeypatch, platform, libraries, expected):
    for name in libraries:
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(_measured.sys, "platform", platform)
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: tmp_path)
    assert _measured.runtime_context_bytes() == expected * MIB


def test_a_runtime_folder_that_cannot_be_resolved_charges_no_context(monkeypatch):
    def fail():
        raise RuntimeError("not provisioned")
    monkeypatch.setattr(_measured.sys, "platform", "win32")
    monkeypatch.setattr(_loader, "runtime_binary_dir", fail)
    assert _measured.runtime_context_bytes() == 0


def test_a_split_is_charged_as_estimated(sized, monkeypatch):
    monkeypatch.setattr(sized, "_gpu_fixed_bytes", lambda devices: 123 * MIB)
    model, kv, overhead = sized._full_offload_parts(2)
    assert overhead == 123 * MIB and sized.reads == []


def test_the_estimate_answers_when_the_runtime_does_not(sized, monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_measured_read", lambda self, *a: None)
    monkeypatch.setattr(sized, "_gpu_fixed_bytes", lambda devices: 123 * MIB)
    model, kv, overhead = sized._full_offload_parts(1)
    assert overhead == 123 * MIB and kv == 4096 * (20 * LAYERS * MIB // 4096)


def test_a_partial_offload_is_sized_by_reading_the_layers_that_fit(sized):
    budget = sized._auto_gpu_layers_budget()
    assert budget.layers == 31
    assert budget.model == 250 * 31 * MIB and budget.kv == 20 * 31 * MIB
    assert budget.overhead == 500 * MIB
    assert len({r[0] for r in sized.reads}) <= _measured.MAX_PROBES + 1


def test_the_full_offload_that_fits_needs_one_read(sized, monkeypatch):
    monkeypatch.setattr(sized, "_free_vram_bytes", lambda: 40000 * MIB)
    budget = sized._auto_gpu_layers_budget()
    assert budget.layers == sized._DEFAULT_GPU_LAYERS and len(sized.reads) == 1


def test_the_estimate_decides_the_layers_when_the_runtime_does_not_answer(sized, monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_measured_read", lambda self, *a: None)
    monkeypatch.setattr(sized, "_gpu_fixed_bytes", lambda devices: 500 * MIB)
    budget = sized._auto_gpu_layers_budget()
    assert 0 < budget.layers < 31


def test_the_layers_of_a_plan_follow_the_free_figure(sized, monkeypatch):
    got = {}
    for free in (6000, 9000, 12000):
        monkeypatch.setattr(sized, "_free_vram_bytes", lambda f=free: f * MIB)
        got[free] = sized._auto_gpu_layers_budget().layers
    assert got[6000] < got[9000] < got[12000]


def test_explicit_layers_are_checked_against_the_figures_for_that_count(sized):
    need, free, total, devices, kv, overhead = sized._planned_vram(20)
    assert need == (250 * 20 + 20 * 20 + 500) * MIB
    assert (kv, overhead) == (20 * 20 * MIB, 500 * MIB)
    assert sized.reads[-1][0] == 20


def test_a_cpu_only_load_is_not_read(sized):
    sized._planned_vram(0)
    assert sized.reads == []


# ---- the experts kept in system RAM -----------------------------------------


@pytest.fixture
def moe(sized, monkeypatch):
    by_layer = {i: 100 * MIB for i in range(LAYERS)}
    monkeypatch.setattr(sized, "_moe_expert_bytes_by_layer", lambda: by_layer)

    def read(self, layers, n_moe, ctx, n_ubatch=0):
        sized.reads.append((layers, n_moe, ctx))
        return _figures(250 * LAYERS - 100 * n_moe, 100, 500)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", read)
    return sized


def test_the_experts_kept_in_system_ram_are_the_ones_the_figures_need(moe):
    n, figures = moe._measured_moe_fit(12000 * MIB, 46, LAYERS)
    assert n == 46 and figures.device == 12000 * MIB
    assert figures.model == (250 * LAYERS - 100 * n) * MIB and len(moe.reads) == 1


def test_an_estimate_that_does_not_fit_is_raised_by_the_shortfall(moe):
    n, figures = moe._measured_moe_fit(12000 * MIB, 2, LAYERS)
    assert n == 46 and figures.device <= 12000 * MIB
    assert [r[1] for r in moe.reads][0] == 2 and len(moe.reads) <= _measured.MAX_PROBES


def test_experts_of_every_layer_in_system_ram_that_still_do_not_fit_say_so(moe):
    n, figures = moe._measured_moe_fit(100 * MIB, 5, LAYERS)
    assert n is None and figures is not None


def test_the_estimate_stands_when_the_runtime_cannot_be_read_for_the_experts(moe, monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_measured_read", lambda self, *a: None)
    assert moe._measured_moe_fit(12000 * MIB, 5, LAYERS) == (5, None)


# ---- where the figures come from ---------------------------------------------


def test_a_failed_read_is_logged_once_per_reason_and_sized_from_estimates(
        tmp_path, monkeypatch, caplog):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", _REAL_READ)
    monkeypatch.setattr(VramSizingMixin, "_measured_refusals", set())
    monkeypatch.setattr(_measured, "read", lambda params, n: (None, "the map layout is unknown"))
    with caplog.at_level(logging.INFO, logger="localm"):
        assert b._measured_read(99, 0, 4096) is None
        assert b._measured_read(99, 0, 8192) is None
    lines = [r for r in caplog.records if "sized from estimates" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.WARNING
    assert "the map layout is unknown" in lines[0].getMessage()


def test_a_model_file_that_needs_its_scales_repaired_first_is_not_a_warning(
        tmp_path, monkeypatch, caplog):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    why = ("breakdown failed: RuntimeError: error loading model: tensor 'blk.0.w' of type "
           "nvfp4 requires a weight scale, but 'blk.0.w.scale' is missing; re-convert")
    monkeypatch.setattr(VramSizingMixin, "_measured_read", _REAL_READ)
    monkeypatch.setattr(VramSizingMixin, "_measured_refusals", set())
    monkeypatch.setattr(_measured, "read", lambda params, n: (None, why))
    with caplog.at_level(logging.INFO, logger="localm"):
        b._measured_read(99, 0, 4096)
    lines = [r for r in caplog.records if "sized from estimates" in r.getMessage()]
    assert len(lines) == 1 and lines[0].levelno == logging.INFO


def test_the_worker_parameters_of_a_read_describe_the_load(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99, kv_cache_type="q8_0")
    params = b._measure_params(30, 12, 16384)
    assert (params["n_gpu_layers"], params["n_cpu_moe"], params["n_ctx"]) == (30, 12, 16384)
    assert params["model_path"] == str(f) and params["kv_cache_type"] == "q8_0"
    assert params["mmproj_path"] is None and params["use_mmap"] is False
    json.dumps(params)


def test_a_cpu_only_load_has_nothing_to_read(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    assert GgufBackend(str(f), n_ctx=4096)._measure_params(0, 0, 4096) is None


def test_a_placement_over_several_gpus_is_not_read_as_one(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096)
    b._gpu_placement = object()
    assert b._measure_params(99, 0, 4096) is None


# ---- the context growth -------------------------------------------------------


class _Breakdown:
    def __init__(self, context, ok=True):
        self.figures = {"ROCm0": [1000, context * MIB, 100]} if ok else None
        self.why = "" if ok else "no"


class _Llm:
    def __init__(self, kv_in_ram=False, fail=False):
        self._offload_kqv = not kv_in_ram
        self.asked = []
        self.fail = fail

    def measure_breakdown(self, n):
        self.asked.append(n)
        return _Breakdown(n // 64, ok=not self.fail)


def _grow_backend(tmp_path, llm):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    b._llm = llm
    return b


def test_a_growth_in_video_memory_is_charged_the_context_bytes_it_adds(tmp_path):
    llm = _Llm()
    b = _grow_backend(tmp_path, llm)
    charge, per_token, in_ram = b._ctx_grow_charge(8192, 4096, 99)
    assert charge == (8192 - 4096) // 64 * MIB and in_ram is False
    assert per_token == charge // 4096 and llm.asked == [8192, 4096]


def test_a_cache_in_system_ram_is_charged_whole(tmp_path):
    llm = _Llm(kv_in_ram=True)
    b = _grow_backend(tmp_path, llm)
    charge, per_token, in_ram = b._ctx_grow_charge(8192, 4096, 99)
    assert charge == 8192 // 64 * MIB and in_ram is True and llm.asked == [8192]


def test_the_estimate_charges_a_growth_the_runtime_cannot_read(tmp_path, monkeypatch):
    llm = _Llm(fail=True)
    b = _grow_backend(tmp_path, llm)
    monkeypatch.setattr(b, "_kv_bytes_per_token", lambda: 1000)
    monkeypatch.setattr(b, "_spec_kv_per_token", lambda: 0)
    assert b._ctx_grow_charge(8192, 4096, 99) == ((8192 - 4096) * 1000, 1000, False)


def test_a_layer_count_below_every_layer_changes_the_growth_charge_through_the_figures(
        tmp_path):
    class Few(_Llm):
        def measure_breakdown(self, n):
            self.asked.append(n)
            return _Breakdown(n // 128)
    full, few = _Llm(), Few()
    assert (_grow_backend(tmp_path, few)._ctx_grow_charge(8192, 4096, 20)[0]
            < _grow_backend(tmp_path, full)._ctx_grow_charge(8192, 4096, 99)[0])


# ---- the probe daemon -----------------------------------------------------------


def _daemon(monkeypatch, lines):
    """Run the probe daemon over the request *lines* with a fake worker;
    ``(replies, workers)``."""
    from localm.inference.backends.llamacpp import _vram_probe, _worker
    from localm import updater_runtime
    workers = []

    class FakeWorker:
        def __init__(self, **params):
            self.params, self.closed, self.asked = params, False, []
            workers.append(self)

        def measure_breakdowns(self, n_ctxs, keep=False):
            self.asked.append((list(n_ctxs), keep))
            return {"read": {n: {"ROCm0": [1, 2, 3]} for n in n_ctxs}, "why": ""}

        def close(self):
            self.closed = True
    monkeypatch.setattr(_worker, "GgufWorker", FakeWorker)
    monkeypatch.setattr(_vram_probe, "_held", None)
    monkeypatch.setattr(updater_runtime, "replacing_runtime_now", lambda: False)
    monkeypatch.setattr(_loader, "load_lib", lambda: None)
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "x")
    out = io.StringIO()
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(lines)))
    monkeypatch.setattr("sys.stdout", out)
    assert _vram_probe.main() == 0
    return out.getvalue().splitlines(), workers


def _request(path, n_ctxs, **params):
    body = {"params": dict({"model_path": str(path), "n_ctx": n_ctxs[0]}, **params),
            "n_ctxs": n_ctxs}
    return "breakdown " + json.dumps(body) + "\n"


def test_the_breakdown_request_is_answered_with_the_figures_it_read(monkeypatch, model_file):
    replies, workers = _daemon(monkeypatch, [_request(model_file, [8, 16]),
                                             "breakdown {not json\n"])
    assert json.loads(replies[0]) == {"read": {"8": {"ROCm0": [1, 2, 3]},
                                               "16": {"ROCm0": [1, 2, 3]}}, "why": ""}
    assert replies[1].startswith("ERR breakdown failed: ")
    assert workers[0].params == {"model_path": str(model_file), "n_ctx": 8}
    assert workers[0].asked == [([8, 16], True)]


def test_the_model_handle_is_kept_for_the_next_size_of_the_same_load(monkeypatch, model_file):
    replies, workers = _daemon(monkeypatch, [_request(model_file, [4096]),
                                             _request(model_file, [8192])])
    assert len(workers) == 1 and workers[0].asked == [([4096], True), ([8192], True)]
    assert not workers[0].closed


def test_a_different_load_frees_the_kept_handle_first(monkeypatch, model_file):
    replies, workers = _daemon(monkeypatch, [_request(model_file, [4096], n_gpu_layers=99),
                                             _request(model_file, [4096], n_gpu_layers=20)])
    assert len(workers) == 2 and workers[0].closed and not workers[1].closed


def test_a_changed_file_stamp_frees_the_kept_handle(monkeypatch, model_file):
    from localm.inference.backends.llamacpp import _vram_probe, _worker
    made = []

    class FakeWorker:
        def __init__(self, **params):
            self.closed = False
            made.append(self)

        def measure_breakdowns(self, n_ctxs, keep=False):
            return {"read": {}, "why": ""}

        def close(self):
            self.closed = True
    monkeypatch.setattr(_worker, "GgufWorker", FakeWorker)
    monkeypatch.setattr(_vram_probe, "_held", None)
    params = {"model_path": str(model_file), "n_ctx": 4096}
    _vram_probe._measure_breakdowns(params, [4096], ["m", 64, 1])
    _vram_probe._measure_breakdowns(params, [8192], ["m", 64, 1])
    assert len(made) == 1
    _vram_probe._measure_breakdowns(params, [8192], ["m", 200, 2])
    assert len(made) == 2 and made[0].closed and not made[1].closed


def test_a_breakdown_request_carries_the_model_files_stamp(monkeypatch, model_file):
    sent = []
    monkeypatch.setattr(_loader, "_probe_roundtrip",
                        lambda request, parse, timeout=None, **kw: sent.append(request))
    _loader.breakdown_isolated({"model_path": str(model_file)}, [4096])
    model_file.write_bytes(b"\0" * 200)
    _loader.breakdown_isolated({"model_path": str(model_file)}, [4096])
    stamps = [json.loads(line[len("breakdown "):])["stamp"] for line in sent]
    assert stamps[0][1] != stamps[1][1] == 200


def test_a_breakdown_reply_is_parsed_into_figures_by_buffer_type(monkeypatch):
    monkeypatch.setattr(_loader, "_probe_roundtrip",
                        lambda request, parse, timeout=None, **kw: parse(json.dumps(
                            {"read": {"4096": {"ROCm0": [1, 2, 3], "CPU": [4, 5, 6]}},
                             "why": "x"})))
    got = _loader.breakdown_isolated({"model_path": "m"}, [4096])
    assert got == {"read": {4096: {"ROCm0": [1, 2, 3], "CPU": [4, 5, 6]}}, "why": "x"}


def test_a_breakdown_request_that_is_not_json_is_not_sent(monkeypatch):
    sent = []
    monkeypatch.setattr(_loader, "_probe_roundtrip",
                        lambda request, parse, timeout=None, **kw: sent.append(request))
    assert _loader.breakdown_isolated({"model_path": object()}, [1]) is None and sent == []


def test_a_breakdown_reply_of_the_wrong_shape_is_refused(monkeypatch):
    def roundtrip(request, parse, timeout=None, **kw):
        with pytest.raises(ValueError):
            parse(json.dumps({"read": [], "why": ""}))
    monkeypatch.setattr(_loader, "_probe_roundtrip", roundtrip)
    _loader.breakdown_isolated({"model_path": "m"}, [1])


def test_the_worker_reads_each_size_and_frees_the_model(monkeypatch):
    from tests.test_gguf_worker import _worker
    w = _worker("m.gguf")
    events = []

    class Llm:
        def measure_breakdown(self, n):
            events.append(("read", n))
            from localm.inference.backends.llamacpp import _breakdown
            if n == 16:
                return _breakdown.BreakdownRead(None, "context refused")
            return _breakdown.BreakdownRead({"ROCm0": _breakdown.BufferFigures(1, 2, 3)}, "")

        def close(self):
            events.append("closed")
    monkeypatch.setattr(w, "load", lambda metadata_only=False: setattr(w, "_llm", Llm()) or {})
    assert w.measure_breakdowns([8, 16]) == {"read": {8: {"ROCm0": [1, 2, 3]}},
                                             "why": "context refused"}
    assert events == [("read", 8), ("read", 16), "closed"]


_REAL_READ = VramSizingMixin.__dict__["_measured_read"]


# ---- the estimate that answers where nothing can be measured -----------------

# (weights the listing would give, MiB) -> (video memory the runtime reported for a
# full offload at the default context, MiB), for chat models of several sizes.
_LISTED_AND_MEASURED = [
    (71, 906), (241, 1952), (325, 2856), (452, 2587), (609, 2587), (817, 4038),
    (2181, 4592), (4173, 6008), (4220, 7685), (4461, 7110), (5538, 7372), (5879, 7830),
    (5927, 8128), (5927, 8576), (6532, 8886), (7557, 9918), (8055, 10607),
    (8154, 10580), (9065, 11277), (9885, 11621), (10961, 13134), (16602, 18338),
    (23686, 25776), (27437, 29067), (35535, 37130),
]


@pytest.mark.parametrize("listed,measured", _LISTED_AND_MEASURED)
def test_the_estimate_is_never_below_what_the_runtime_reports(listed, measured):
    from localm.vram import VRAM_ESTIMATE_OVERHEAD_BYTES, VRAM_WEIGHT_FACTOR
    estimate = listed * MIB * VRAM_WEIGHT_FACTOR + VRAM_ESTIMATE_OVERHEAD_BYTES
    assert estimate >= measured * MIB


@pytest.mark.parametrize("listed,measured", _LISTED_AND_MEASURED)
def test_a_badge_never_says_fits_where_the_measured_load_does_not(listed, measured):
    from localm.discover import fit_label
    ceiling = 15419 * MIB
    label = fit_label(listed * MIB, ceiling, False)
    assert label not in ("fits", "tight") or measured * MIB <= ceiling


def test_the_badge_and_the_estimate_readout_share_one_overhead():
    from localm import discover, sysstats
    from localm.vram import VRAM_ESTIMATE_OVERHEAD_BYTES
    assert discover._OVERHEAD_BYTES == VRAM_ESTIMATE_OVERHEAD_BYTES
    assert sysstats._VRAM_OVERHEAD_BYTES == VRAM_ESTIMATE_OVERHEAD_BYTES
    assert sysstats.estimate_vram(10 * 1024 ** 3, 4096, 99)["overhead"] == VRAM_ESTIMATE_OVERHEAD_BYTES


# ---- the ceiling a badge is graded against ------------------------------------


def test_a_badge_is_graded_against_the_budget_windows_offers_the_card(monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap",
                        classmethod(lambda cls, total: (15419 * MIB, "this process")))
    assert VramSizingMixin.fit_ceiling(16304 * MIB) == 15419 * MIB


def test_the_ceiling_is_the_total_where_no_budget_is_read(monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap", classmethod(lambda cls, total: None))
    assert VramSizingMixin.fit_ceiling(16304 * MIB) == 16304 * MIB
    assert VramSizingMixin.fit_ceiling(None) is None


def test_a_budget_above_the_total_does_not_raise_the_ceiling(monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap",
                        classmethod(lambda cls, total: (20000 * MIB, "this process")))
    assert VramSizingMixin.fit_ceiling(16304 * MIB) == 16304 * MIB


def test_the_ceiling_is_the_one_the_load_plan_uses(monkeypatch):
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap",
                        classmethod(lambda cls, total: (15419 * MIB, "this process")))
    total = 16304 * MIB
    assert VramSizingMixin.fit_ceiling(total) == VramSizingMixin._within_idle_cap(total, total)
    assert VramSizingMixin.fit_ceiling(total) == 15419 * MIB


# ---- the figures a readout shows ------------------------------------------------


def test_a_readout_takes_the_figures_already_read_and_never_reads_for_them(
        tmp_path, monkeypatch, home):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    monkeypatch.setattr(_measured, "_KEPT", {})
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-1")
    monkeypatch.setattr(GgufBackend, "_measured_extra_bytes", lambda self, compute: 100 * MIB)
    monkeypatch.setattr(_loader, "breakdown_isolated",
                        lambda params, n: pytest.fail("a readout read the runtime"))
    assert _measured.estimate_for_file(str(f), 4096, 99, 0, measure=False) is None
    from localm.inference.engine import create_backend
    backend = create_backend(str(f), n_ctx=4096, n_gpu_layers=99)
    params = backend._measure_params(99, 0, 4096)
    _measured._KEPT[_measured._key(params, 4096)] = _figures(5000, 300, 400)
    got = _measured.estimate_for_file(str(f), 4096, 99, 0, measure=False)
    assert got == {"weights": 5000 * MIB, "kv_cache": 300 * MIB, "overhead": 500 * MIB,
                   "needed": 5800 * MIB}


def test_a_readout_that_asks_to_measure_reads_once_per_load_shape(tmp_path, monkeypatch, home):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    monkeypatch.setattr(_measured, "_KEPT", {})
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-1")
    monkeypatch.setattr(GgufBackend, "_measured_extra_bytes", lambda self, compute: 0)
    fetch = _Fetch()
    monkeypatch.setattr(_loader, "breakdown_isolated", fetch)
    first = _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True)
    again = _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True)
    _measured.estimate_for_file(str(f), 8192, 99, 0, measure=True)
    assert first == again and first["needed"] == 1000 + 64 + 100
    assert len(fetch.calls) == 2


def test_every_layer_is_the_same_load_shape_whatever_count_the_slider_holds(
        tmp_path, monkeypatch, home):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    monkeypatch.setattr(_measured, "_KEPT", {})
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-1")
    monkeypatch.setattr(GgufBackend, "_measured_extra_bytes", lambda self, compute: 0)
    fetch = _Fetch()
    monkeypatch.setattr(_loader, "breakdown_isolated", fetch)
    for count in (99, 999, -1, 120):
        _measured.estimate_for_file(str(f), 4096, count, 0, measure=True)
    assert len(fetch.calls) == 1 and fetch.calls[0][0]["n_gpu_layers"] == 99


def test_a_cpu_only_readout_has_no_figures_to_show(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    assert _measured.estimate_for_file(str(f), 4096, 0, 0, measure=True) is None


# ---- the figures kept across restarts ---------------------------------------------


def test_figures_read_once_are_there_after_a_restart(home, model_file):
    fetch = _Fetch()
    _measured.read(_params(model_file), 4096, fetch=fetch)
    assert (home / "runtime_breakdowns.json").is_file()
    _measured._KEPT.clear()
    _measured._disk_read = False
    got, why = _measured.read(_params(model_file), 4096, fetch=fetch)
    assert got == Measured(1000, 64, 100, 0) and len(fetch.calls) == 1
    assert _measured.cached(_params(model_file), 4096) == got


def test_a_new_runtime_build_does_not_use_the_figures_of_the_old_one(
        home, model_file, monkeypatch):
    fetch = _Fetch()
    _measured.read(_params(model_file), 4096, fetch=fetch)
    _measured._KEPT.clear()
    _measured._disk_read = False
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime-2")
    assert _measured.cached(_params(model_file), 4096) is None


def test_an_unreadable_file_of_figures_is_ignored_and_read_again(home, model_file):
    (home / "runtime_breakdowns.json").write_text("{not json", encoding="utf-8")
    fetch = _Fetch()
    got, _ = _measured.read(_params(model_file), 4096, fetch=fetch)
    assert got is not None and len(fetch.calls) == 1
    assert json.loads((home / "runtime_breakdowns.json").read_text(encoding="utf-8"))


def test_the_oldest_figures_are_dropped_when_the_file_is_full(home, model_file, monkeypatch):
    monkeypatch.setattr(_measured, "MAX_KEPT", 3)
    fetch = _Fetch()
    for n in (1024, 2048, 3072, 4096, 5120):
        _measured.read(_params(model_file), n, fetch=fetch)
    saved = json.loads((home / "runtime_breakdowns.json").read_text(encoding="utf-8"))
    assert len(saved) == 3
    assert set(saved) == set(list(_measured._KEPT)[-3:])


def test_a_figure_that_cannot_be_written_is_still_used(home, model_file, monkeypatch):
    monkeypatch.setattr(_measured, "_file", lambda: home / "missing" / "x.json")
    got, why = _measured.read(_params(model_file), 4096, fetch=_Fetch())
    assert got == Measured(1000, 64, 100, 0) and why == ""


def test_forgetting_drops_the_figures_on_disk_too(home, model_file):
    _measured.read(_params(model_file), 4096, fetch=_Fetch())
    _measured.forget()
    assert not (home / "runtime_breakdowns.json").exists()
    assert _measured.cached(_params(model_file), 4096) is None


def test_the_host_bytes_of_a_breakdown_never_reach_the_memory_map_decision():
    """The RAM side of a load (``_mmap_byte_counts``) counts the weights it keeps
    in system RAM from the GGUF header; the breakdown's host buffers are not a
    second count of them."""
    import re
    from pathlib import Path
    from localm.inference.backends.llamacpp import _sizing
    root = Path(_sizing.__file__).parent
    files = [p for p in root.glob("*.py") if p.name != "_measured.py"]
    files.append(root.parent / "gguf.py")
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\.host\b", text), path.name


# ---- the context a read describes keeps what the load's context keeps --------------


def _bare_llama(monkeypatch, source="mtp", draft=3):
    from types import SimpleNamespace
    from localm.inference.backends.llamacpp import _api
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    llm = LlamaCpp.__new__(LlamaCpp)
    llm._kv_cache_type = "f16"
    llm._n_threads = None
    llm._spec_source_name = source
    llm._mtp_enabled = source == "mtp"
    llm._mtp_draft_max = draft
    llm._spec_draft_max = draft
    llm._apply_moe_cache = lambda cp: None
    llm._apply_parallel_params = lambda cp: None
    monkeypatch.setattr(_api, "llama_context_default_params",
                        lambda: SimpleNamespace(n_rs_seq=0))
    monkeypatch.setattr("localm.inference.backends.llamacpp.llama.apply_kv_cache_type",
                        lambda cp, kind: None)
    return llm


def test_a_read_context_keeps_the_recurrent_snapshots_of_the_draft_source(monkeypatch):
    from localm.inference.backends.llamacpp.llama import mtp_rs_seq
    llm = _bare_llama(monkeypatch)
    assert llm._main_context_params(4096, True, rollback=True).n_rs_seq == mtp_rs_seq(0, 3)
    assert mtp_rs_seq(0, 3) > 0


def test_a_context_without_rollback_asked_keeps_none(monkeypatch):
    assert _bare_llama(monkeypatch)._main_context_params(4096, True).n_rs_seq == 0


def test_the_measuring_calls_ask_for_the_rollback_snapshots(monkeypatch):
    llm = _bare_llama(monkeypatch)
    seen = []

    def params(target, offload, rollback=False):
        seen.append(rollback)
        raise RuntimeError("stop")
    llm._main_context_params = params
    llm._probe_model = lambda: object()
    llm._verbose = True
    llm._compute_measured = None
    llm._breakdown_measured = None
    for call in (llm.measure_compute_buffer, llm.measure_breakdown):
        with pytest.raises(RuntimeError, match="stop"):
            call(4096)
    assert seen == [True, True]


def test_a_read_that_failed_is_not_asked_again_at_once(model_file):
    fetch = _NoAnswer()
    first = _measured.read(_params(model_file), 4096, fetch=fetch)
    again = _measured.read(_params(model_file), 4096, fetch=fetch)
    assert first[0] is None and again == first and len(fetch.calls) == 1


def test_a_failed_read_is_asked_again_after_its_time(model_file, monkeypatch):
    fetch = _NoAnswer()
    _measured.read(_params(model_file), 4096, fetch=fetch)
    monkeypatch.setattr(_measured, "FAILURE_KEPT_SECONDS", -1.0)
    _measured.read(_params(model_file), 4096, fetch=fetch)
    assert len(fetch.calls) == 2


def test_the_estimate_readout_names_why_the_runtime_gave_no_figures(
        tmp_path, monkeypatch, home, caplog):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    monkeypatch.setattr(_measured, "read", lambda params, n: (None, "load_lib failed"))
    with caplog.at_level(logging.WARNING):
        assert _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True) is None
        _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True)
    assert [r.getMessage() for r in caplog.records].count(
        "the video memory a load needs is not read from the runtime, so the estimate "
        "answers: load_lib failed") == 1


def test_the_estimate_readout_reads_the_load_with_the_settings_that_are_saved(
        tmp_path, monkeypatch, home):
    from localm.config import load_config
    from localm.inference import engine
    cfg = dict(load_config(), kv_cache_type="q8_0", mtp_enabled=True,
               mtp_draft_tokens=2, moe_cache_mib=512, parallel_slots=2)
    monkeypatch.setattr("localm.config.load_config", lambda: cfg)
    seen = []
    monkeypatch.setattr(_measured, "read",
                        lambda params, n: (seen.append(params) or (Measured(1, 1, 1, 0), "")))
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    assert _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True) is not None
    params = seen[0]
    assert params["kv_cache_type"] == "q8_0" and params["mtp_enabled"] is True
    assert params["mtp_draft_tokens"] == 2


def test_reads_that_end_before_any_count_fits_are_no_answer_not_zero_layers(monkeypatch):
    monkeypatch.setattr(_measured, "MAX_PROBES", 1)
    assert _measured.fit_layers(9000 * MIB, LAYERS, _linear(), guess=60) is None


def test_experts_raised_when_the_reads_end_are_the_count_last_reached_without_figures(
        moe, monkeypatch):
    monkeypatch.setattr(_measured, "MAX_PROBES", 1)
    n, figures = moe._measured_moe_fit(9000 * MIB, 5, LAYERS)
    assert figures is None and n is not None and n > 5


# ---- how few reads a layer search needs --------------------------------------------


@pytest.mark.parametrize("guess, reads", [(31, 1), (20, 2), (60, 2)])
def test_the_layers_weights_end_the_search_without_reading_the_next_count(guess, reads):
    probes = []
    layers, figures = _measured.fit_layers(
        9000 * MIB, LAYERS, _linear(probes=probes), guess=guess,
        adds=lambda n: 250 * MIB)
    assert layers == 31 and figures.device <= 9000 * MIB
    assert len(probes) == reads


def test_a_layer_of_unknown_weight_is_searched_by_reading():
    layers, figures = _measured.fit_layers(
        9000 * MIB, LAYERS, _linear(), guess=40, adds=lambda n: 0)
    assert layers == 31


def test_a_load_whose_weights_alone_exceed_the_free_memory_reads_no_full_offload(sized):
    budget = sized._auto_gpu_layers_budget()
    assert budget.layers < LAYERS
    assert sized.reads and all(layers < 99 for layers, _moe, _ctx in sized.reads)


# ---- room for a longer window when localm chooses the context ---------------------

_KIB = 1024
_COMPUTE = 1316 * MIB
_EXPERT = 472 * MIB + MIB // 2


@pytest.fixture
def coder30(tmp_path, monkeypatch):
    """A 48-layer MoE: 23680 MiB of weights, 472.5 MiB of routed experts per
    layer, 96 KiB of KV cache per token, placed with the experts of 28 layers
    in system RAM for a 16384-token window on a card with 13579 MiB free."""
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    b.extra = 0

    def read(self, layers, moe, tokens, n_ubatch=0):
        return Measured(23680 * MIB - moe * _EXPERT, tokens * 96 * _KIB, _COMPUTE, 0)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", read)
    monkeypatch.setattr(b, "_measured_extra_bytes", lambda compute: b.extra)
    monkeypatch.setattr(b, "_trades_experts_for_context", lambda: True)
    monkeypatch.setattr(b, "_moe_expert_bytes_by_layer", lambda: {i: _EXPERT for i in range(48)})
    monkeypatch.setattr(b, "_kv_bytes_per_token", lambda: 96 * _KIB)
    monkeypatch.setattr(b, "_plan_kv_tokens", lambda: 16384)
    monkeypatch.setattr(b, "ctx_reserve_limit", lambda: (262144, "trained"))
    monkeypatch.setattr(b, "_ram_holds_experts", lambda n: True)
    return b


def _planned30(free=13579 * MIB, moe=28, split=1, layers=99):
    from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
    return _AutoLayerBudget(layers, free, 16304 * MIB, 23680 * MIB - moe * _EXPERT,
                            16384 * 96 * _KIB, _COMPUTE, split, moe_cpu_layers=moe)


def test_a_window_of_32768_tokens_is_kept_by_more_experts_in_system_ram(coder30):
    got = coder30._apply_context_room(_planned30())
    assert got.moe_cpu_layers == 31 and coder30.context_room_tokens_kept == 32768
    assert got.kv == 32768 * 96 * _KIB
    assert got.model + got.kv + got.overhead <= got.free
    assert (got.free - got.model - got.overhead) // (96 * _KIB) == 34458


def test_the_runtimes_own_context_takes_one_more_layer(coder30):
    coder30.extra = 300 * MIB
    assert coder30._apply_context_room(_planned30()).moe_cpu_layers == 32


def test_a_window_the_user_set_is_planned_as_set(coder30):
    coder30.context_set_by_user = True
    assert coder30._apply_context_room(_planned30()) == _planned30()
    assert coder30.context_room_tokens_kept is None


def test_a_model_without_routed_experts_is_planned_as_before(coder30, monkeypatch):
    monkeypatch.setattr(coder30, "_trades_experts_for_context", lambda: False)
    assert coder30._apply_context_room(_planned30()) == _planned30()


@pytest.mark.parametrize("kwargs", [{"split": 2}, {"layers": 40}])
def test_a_split_or_a_partial_load_keeps_its_placement(coder30, kwargs):
    assert coder30._apply_context_room(_planned30(**kwargs)) == _planned30(**kwargs)


def test_the_room_is_no_more_than_the_models_own_window(coder30, monkeypatch):
    monkeypatch.setattr(coder30, "ctx_reserve_limit", lambda: (24576, "trained"))
    got = coder30._apply_context_room(_planned30())
    assert coder30.context_room_tokens_kept == 24576 and got.moe_cpu_layers == 30


def test_experts_beyond_what_ram_holds_are_not_moved_and_it_is_logged_once(
        coder30, monkeypatch, caplog):
    monkeypatch.setattr(coder30, "_ram_holds_experts", lambda n: n <= 29)
    with caplog.at_level(logging.INFO):
        got = coder30._apply_context_room(_planned30())
    assert got.moe_cpu_layers == 29 and coder30.context_room_tokens_kept == 23552
    assert got.model + got.kv + got.overhead <= got.free
    assert len([r for r in caplog.records if "RAM holds no more" in r.getMessage()]) == 1


def test_ram_that_holds_no_further_experts_leaves_the_placement(coder30, monkeypatch):
    monkeypatch.setattr(coder30, "_ram_holds_experts", lambda n: n <= 28)
    assert coder30._apply_context_room(_planned30()).moe_cpu_layers == 28


def test_a_window_that_fits_no_placement_keeps_the_largest_one_that_does(coder30):
    got = coder30._apply_context_room(_planned30(free=5000 * MIB, moe=48))
    assert got.moe_cpu_layers == 48 and coder30.context_room_tokens_kept == 27648
    assert got.model + got.kv + got.overhead <= got.free


def test_the_placement_of_an_auto_load_goes_through_the_room(coder30, monkeypatch):
    monkeypatch.setattr(coder30, "_layers_budget", lambda reading=None: _planned30())
    assert coder30._auto_gpu_layers_budget().moe_cpu_layers == 31


def test_the_notice_names_the_kept_window_not_the_loads_own(coder30):
    got = coder30._apply_context_room(_planned30())
    cause, blind = coder30._auto_gpu_layers_cause(got)
    assert "KV cache for that context takes 3.0 of the 13.3 GB" in cause
    assert "4,096" not in cause and blind is False


@pytest.mark.parametrize("n_ctx, stored, user", [
    (None, (), False), (8192, (), True), (None, ("n_ctx",), True),
    (None, ("ctx_reserve",), True), (None, ("n_ctx_max",), False),
])
def test_a_window_the_user_set_is_known_to_the_backend(
        tmp_path, monkeypatch, n_ctx, stored, user):
    from localm.inference import engine
    monkeypatch.setattr(engine, "config_key_stored", lambda key: key in stored)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    assert engine.create_backend(str(f), n_ctx=n_ctx).context_set_by_user is user


def test_the_readout_of_a_moe_load_reads_the_placement_the_loader_makes(
        tmp_path, monkeypatch, home):
    from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
    seen = {}

    def budget(self, reading=None):
        seen["reading"] = reading
        self.context_room_tokens_kept = 32768
        return _AutoLayerBudget(99, 1, 2, 3, 4, 5, 1, moe_cpu_layers=31)
    monkeypatch.setattr(GgufBackend, "_trades_experts_for_context", lambda self: True)
    monkeypatch.setattr(GgufBackend, "_auto_gpu_layers_budget", budget)
    monkeypatch.setattr(GgufBackend, "_measured_extra_bytes", lambda self, compute: 0)

    def read(params, n):
        seen["moe"] = params["n_cpu_moe"]
        return Measured(1, 1, 1, 0), ""
    monkeypatch.setattr(_measured, "read", read)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    got = _measured.estimate_for_file(str(f), 4096, 99, 0, measure=True,
                                      free=13579, total=16304)
    assert seen == {"reading": (13579, 16304), "moe": 31}
    assert got["moe_cpu_layers"] == 31 and got["room_ctx"] == 32768


def test_a_count_of_every_layer_is_answered_as_the_full_offload(sized, monkeypatch):
    monkeypatch.setattr(sized, "_cached_layer_count", lambda: 48)
    monkeypatch.setattr(sized, "_plan_kv_tokens", lambda: 4096)
    monkeypatch.setattr(sized, "_measured_extra_bytes", lambda compute: 0)
    monkeypatch.setattr(sized, "_cpu_held_weight_bytes", lambda layers, moe: None)
    monkeypatch.setattr(sized, "_measured_read", lambda *a: Measured(1, 1, 1, 0))
    layers, _figures = sized._measured_layer_fit(10 ** 12, 40, 0)
    assert layers == sized._DEFAULT_GPU_LAYERS


class _Padded(_Llm):
    """A runtime that creates cells in steps of 256, as llama.cpp does."""

    def measure_breakdown(self, n):
        self.asked.append(n)
        return _Breakdown((n + 255) // 256 * 256 // 64)


def test_the_per_token_figure_counts_the_cells_the_runtime_creates(tmp_path):
    b = _grow_backend(tmp_path, _Padded())
    charge, per_token, _in_ram = b._ctx_grow_charge(8193, 8192, 99)
    assert charge == 4 * MIB and per_token == MIB // 64


def test_the_window_reads_the_charge_without_creating_a_context(tmp_path, monkeypatch):
    class Read(_Llm):
        def context_bytes_estimate(self, n):
            return n // 64 * MIB
    llm = Read()
    b = _grow_backend(tmp_path, llm)
    charge, per_token, _in_ram = b._ctx_grow_charge(8192, 4096, 99, measure=False)
    assert charge == 64 * MIB and per_token == MIB // 64 and llm.asked == []


def test_context_bytes_are_estimated_from_two_read_sizes():
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    llm = LlamaCpp.__new__(LlamaCpp)
    read = SimpleNamespace(figures={"ROCm0": bd.BufferFigures(0, 1000, 0)})
    wider = SimpleNamespace(figures={"ROCm0": bd.BufferFigures(0, 3000, 0)})
    llm._breakdown_measured = {4096: read}
    assert llm.context_bytes_estimate(8192) is None
    llm._breakdown_measured = {4096: read, 4097: wider}
    assert llm.context_bytes_estimate(4608) == 5000


def test_a_load_reads_both_figures_at_two_sizes(monkeypatch):
    from localm.inference.backends.llamacpp._worker import GgufWorker
    asked = []
    llm = SimpleNamespace(
        _ctx_capacity=8192,
        measure_compute_buffer=lambda n: asked.append(("compute", n)),
        measure_breakdown=lambda n: asked.append(("breakdown", n)))
    worker = GgufWorker.__new__(GgufWorker)
    worker._llm = llm
    worker.effective_gpu_layers = 99
    worker.ctx_auto = True
    worker.n_ctx_grow = 4096
    worker._measure_two_compute_sizes()
    assert asked == [("compute", 8192), ("breakdown", 8192),
                     ("compute", 12288), ("breakdown", 12288)]


_PLATFORMS = [("win32", "ggml-hip.dll", True), ("win32", "ggml-vulkan.dll", False),
              ("win32", "ggml-cuda.dll", False), ("linux", "libggml-hip.so", False),
              ("linux", "libggml-vulkan.so", False), ("linux", "libggml-cuda.so", False),
              ("darwin", "libggml-metal.dylib", False)]


@pytest.mark.parametrize("platform, library, measured", _PLATFORMS)
@pytest.mark.parametrize("compute", [500 * MIB, 3000 * MIB])
def test_a_load_never_reserves_less_than_the_flat_overhead_where_nothing_was_measured(
        tmp_path, monkeypatch, platform, library, measured, compute):
    (tmp_path / library).write_bytes(b"")
    monkeypatch.setattr(_measured.sys, "platform", platform)
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: tmp_path)
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    b = GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)
    for name in ("_spec_extra_vram_bytes", "_projector_vram_bytes", "_adapter_bytes"):
        monkeypatch.setattr(b, name, lambda: 0)
    flat = int(b._VRAM_OVERHEAD_BYTES)
    overhead = compute + b._measured_extra_bytes(compute)
    if measured:
        assert overhead == compute + 300 * MIB
    elif (platform, library) == ("linux", "libggml-vulkan.so"):
        # The Vulkan runtime's margin and its copy of one layer of 4096 tokens.
        assert overhead == max(flat, compute + 512 * MIB) + 16 * MIB
    else:
        assert overhead == max(flat, compute + (450 if "cuda" in library else 300) * MIB)


@pytest.mark.parametrize("compute_mib", [500, 3000])
def test_the_layer_search_fits_the_reserve_the_compute_buffer_leaves(sized, monkeypatch,
                                                                     compute_mib):
    flat_mib = 1430

    def read(self, layers, moe, ctx, n_ubatch=0):
        n = LAYERS if layers >= 99 else layers
        return _figures(250 * n, 20 * n, compute_mib)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", read)
    monkeypatch.setattr(sized, "_measured_extra_bytes",
                        lambda compute: max(flat_mib * MIB - compute, 300 * MIB))
    layers, _figures_read = sized._measured_layer_fit(9000 * MIB, 40, 0)
    overhead_mib = max(flat_mib, compute_mib + 300)
    assert layers == (9000 - overhead_mib) // 270


# ---- the estimate after a reading that failed ---------------------------------

_BIG_VOCAB = 248320


def _logits(rows, vocab=_BIG_VOCAB):
    return rows * vocab * 4


_REAL_MEASURED_READ = VramSizingMixin._measured_read


@pytest.fixture
def unread(sized, monkeypatch):
    """:func:`sized` with a runtime whose reading fails and a file of a large
    vocabulary."""
    monkeypatch.setattr(VramSizingMixin, "_measured_read", _REAL_MEASURED_READ)
    monkeypatch.setattr(_measured, "read", lambda params, n_ctx: (None, "refused"))
    monkeypatch.setattr(_measured, "runtime_context_bytes", lambda: 300 * MIB)
    monkeypatch.setattr("localm.model_manager.gguf._gguf_split_layout_meta",
                        lambda path: (LAYERS, sized.vocab))
    monkeypatch.setattr(sized, "_measure_params",
                        lambda layers, moe, ctx, n_ubatch=0: {"model_path": "m"})
    sized.vocab = _BIG_VOCAB
    return sized


def test_a_failed_reading_charges_the_logits_of_one_micro_batch(unread):
    floor = _logits(2048) + (256 + 300) * MIB
    budget = unread._auto_gpu_layers_budget()
    assert budget.overhead == floor > unread._VRAM_OVERHEAD_BYTES
    weights = 9000 * MIB - budget.kv - floor
    assert budget.layers == int(weights / (250 * LAYERS * MIB) * LAYERS)


def test_an_expert_placement_is_made_again_after_a_failed_reading(unread, monkeypatch):
    by_layer = {i: 100 * MIB for i in range(LAYERS)}
    monkeypatch.setattr(unread, "_moe_expert_bytes_by_layer", lambda: by_layer)
    monkeypatch.setattr(unread, "_vram_model_bytes", lambda n: (250 * LAYERS - 100 * n) * MIB)
    monkeypatch.setattr(unread, "_free_vram_bytes", lambda: 14000 * MIB)
    floor = _logits(2048) + (256 + 300) * MIB
    budget = unread._auto_gpu_layers_budget()
    assert budget.overhead == floor
    assert (250 * LAYERS - 100 * budget.moe_cpu_layers) * MIB + budget.kv + floor <= 14000 * MIB


def test_a_draft_is_moved_off_before_the_placement_is_announced(unread, monkeypatch):
    unread.spec_source = "draft"
    unread.spec_draft_model = "draft.gguf"
    unread.draft_model_on_gpu = True
    unread.n_gpu_layers_auto = True
    monkeypatch.setattr(unread, "_plan_gpu_placement", lambda: None)
    monkeypatch.setattr(unread, "_decide_draft_placement",
                        lambda: setattr(unread, "draft_model_on_gpu", False) or False)
    seen = []
    real = unread._auto_gpu_layers_budget
    monkeypatch.setattr(unread, "_auto_gpu_layers_budget",
                        lambda: seen.append(unread.draft_model_on_gpu) or real())
    unread._effective_gpu_layers()
    assert seen == [True, False]


def test_the_logits_rows_follow_a_context_smaller_than_the_micro_batch(unread):
    unread.n_ctx = 1024
    assert unread._logits_overhead_bytes() == _logits(1024) + (256 + 300) * MIB


def test_a_small_vocabulary_keeps_the_flat_overhead(unread):
    unread.vocab = 32000
    assert unread._auto_gpu_layers_budget().overhead == unread._VRAM_OVERHEAD_BYTES


def test_a_split_keeps_the_flat_overhead_after_a_failed_reading(unread):
    unread.vocab = 400000
    unread._reading_failed = True
    assert unread._logits_overhead_bytes() > 2 * unread._VRAM_OVERHEAD_BYTES
    assert unread._split_overhead_bytes(2) == 2 * unread._VRAM_OVERHEAD_BYTES


def test_nothing_is_raised_before_a_reading_has_failed(unread):
    assert unread._split_overhead_bytes(1) == unread._VRAM_OVERHEAD_BYTES
