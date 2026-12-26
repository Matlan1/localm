# SPDX-License-Identifier: AGPL-3.0-or-later
"""With the Vulkan runtime on Linux a growing context leaves room for the copy of
one layer of its KV cache that the runtime makes while the context fills, beside
a larger margin than the other runtimes get. The figures are the ones measured
on an NVIDIA A40 with a 30B (48 layers with a cache) and a hybrid 9B (8 of its 32
layers)."""

import ctypes
import struct
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _runner, _sizing, _slots, _vulkan_copy
from localm.inference.backends.llamacpp._gpu_plan import DeviceLoad, Placement, PlanDevice
from localm.inference.backends.llamacpp._runner import ModelRunner
from localm.inference.backends.llamacpp._slots import SlotScheduler
from localm.kv_cache import f16_bytes_of, kv_bytes_for_type
from localm.model_manager.gguf import gguf_kv_bytes_per_token, gguf_kv_largest_layer
from tests._bare_llama import make_bare_llama
from tests.test_model_capabilities import _kv_string, _kv_uint32, write_gguf
from tests.test_slot_scheduler import _collect, _reference, _run_threads, _SimContext

MIB = 1024 ** 2
MARGIN = _vulkan_copy.MARGIN_BYTES
A40 = "NVIDIA A40"


def _int_array(values):
    return (struct.pack("<I", 9) + struct.pack("<I", 4) + struct.pack("<Q", len(values))
            + b"".join(struct.pack("<I", v) for v in values))


def _model(path, kv_heads, width, extra=()):
    """A GGUF header of a model with *kv_heads* KV heads, one number for all of 48
    layers or a list with one per layer, whose keys and values are *width* wide."""
    per_layer = isinstance(kv_heads, list)
    return write_gguf(path, [
        ("general.architecture", _kv_string("m")),
        ("m.block_count", _kv_uint32(len(kv_heads) if per_layer else 48)),
        ("m.attention.head_count", _kv_uint32(32)),
        ("m.attention.head_count_kv", _int_array(kv_heads) if per_layer else _kv_uint32(kv_heads)),
        ("m.attention.key_length", _kv_uint32(width)),
        ("m.attention.value_length", _kv_uint32(width)), *extra])


@pytest.fixture
def big(tmp_path):
    return _model(tmp_path / "30b.gguf", 4, 128)


@pytest.fixture
def hybrid(tmp_path):
    return _model(tmp_path / "9b.gguf", [0, 0, 0, 4] * 8, 256)


@pytest.fixture
def box(monkeypatch):
    """Linux with the Vulkan runtime and *free* bytes of free VRAM on an A40."""
    state = SimpleNamespace(free=0, runtime="vulkan", gpus=[A40])
    monkeypatch.setattr(_sizing, "sys", SimpleNamespace(platform="linux", modules={}))
    monkeypatch.setattr("localm.setup_llama.runtime_dir.runtime_in_use",
                        lambda: {"dir": None, "source": None, "backend": state.runtime})
    monkeypatch.setattr("localm.inference.backends.llamacpp._loader.gpu_devices_isolated",
                        lambda: [{"index": i, "name": f"Vulkan{i}", "description": d}
                                 for i, d in enumerate(state.gpus)])
    monkeypatch.setattr(GgufBackend, "_free_vram_bytes", classmethod(lambda cls: state.free))
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
    return state


def _backend(path, *, slots=4, cache="f16", **llm):
    b = GgufBackend(str(path), n_gpu_layers=99, n_ctx=4096, kv_cache_type=cache)
    b._llm = SimpleNamespace(**{"_offload_kqv": True, "n_parallel": slots, "copied_cells": 0, **llm})
    b._spec_kv_per_token = lambda: 0
    return b


# -- the sum ---------------------------------------------------------------- #

@pytest.mark.parametrize("cache", ["f16", "q8_0"])
def test_the_sum_is_what_was_measured(box, big, hybrid, cache):
    """129,328 tokens in the context: 208 MiB on top of 48 already copied (30B), 449 on
    top of 64 (9B), whatever the cache is stored as."""
    for path, per_token, measured in ((big, 2048, 208 + 48), (hybrid, 4096, 449 + 64)):
        b = _backend(path, cache=cache)
        assert b._engine_copy_per_token() == pytest.approx(per_token, abs=1)
        assert abs(b._engine_copy_growth(129_328) - measured * MIB) <= 16 * MIB


def test_the_vulkan_margin_holds_what_was_measured():
    """The most seen beside the copy: 552 MiB in all, with at least 96 copied."""
    assert (552 - 96) * MIB <= MARGIN < 2 * (552 - 96) * MIB
    assert MARGIN > _sizing.ENGINE_DECODE_BYTES


def test_the_largest_layer_counts_not_the_average(tmp_path, hybrid):
    assert gguf_kv_bytes_per_token(hybrid) == 8 * 4096
    assert gguf_kv_largest_layer(hybrid) == (1 / 8, False)
    uneven = _model(tmp_path / "uneven.gguf", [2, 2, 12], 64)
    assert gguf_kv_largest_layer(uneven) == (12 / 16, False)


def test_a_header_without_the_shape_counts_an_eighth(box, tmp_path):
    f = tmp_path / "unread.gguf"
    f.write_bytes(b"GGUF" + b"\0" * 64)
    assert gguf_kv_largest_layer(f) == (0.0, False)
    b = _backend(f)
    b._kv_bytes_per_token = lambda: 80_000
    assert b._engine_copy_per_token() == 10_000


def test_a_cache_size_goes_to_f16_and_back():
    for size in (32, 98_304, 1_000_000):
        assert f16_bytes_of(size, None) == f16_bytes_of(size, "f16") == size
        assert 0 <= f16_bytes_of(kv_bytes_for_type(size, "q8_0"), "q8_0") - size <= 2


# -- who makes a copy ------------------------------------------------------- #

@pytest.mark.parametrize("slots, cache, indexed, gpus, copies", [
    (4, "f16", False, [A40], True),
    (1, "q8_0", False, [A40], True),
    (1, "f16", True, [A40], True),
    (1, "f16", False, [A40], False),
    (1, "f16", False, ["Intel(R) Arc(tm) A770 Graphics (DG2)"], False),
    (1, "f16", False, ["AMD Radeon RX 9070 XT (RADV NAVI48)"], False),
    (1, "f16", False, ["AMD Radeon RX 9060 XT (RADV GFX1200)"], False),
    (1, "f16", False, ["AMD Radeon RX 7900 XTX (RADV NAVI31)"], True),
    (1, "f16", False, ["AMD Radeon RX 6800 (RADV NAVI21)"], True),
    (1, "f16", False, [A40, "AMD Radeon RX 6800 (RADV NAVI21)"], True),
    (1, "f16", False, [""], True),
    (1, "f16", False, [], True),
])
def test_only_a_card_known_to_read_in_place_is_not_charged(slots, cache, indexed, gpus, copies):
    assert _vulkan_copy.makes_copy(slots, cache, indexed, gpus) is copies


def test_one_conversation_on_a_card_that_makes_no_copy_loses_nothing(box, big):
    assert _backend(big, slots=1)._engine_copy_per_token() == 0
    box.gpus = ["AMD Radeon RX 6800 (RADV NAVI21)"]
    assert _backend(big, slots=1)._engine_copy_per_token() == 2048


def test_a_draft_beside_a_compressed_cache_makes_a_second_copy(box, big):
    for cache, copies in (("q8_0", 2), ("f16", 1)):
        b = _backend(big, cache=cache)
        b._spec_kv_per_token = lambda: 100
        assert b._engine_copy_per_token() == pytest.approx(copies * 2048, abs=2)


@pytest.mark.parametrize("platform, runtime, margin", [
    ("linux", "vulkan", MARGIN), ("linux", "cuda", _sizing.ENGINE_DECODE_BYTES),
    ("linux", "hip", _sizing.ENGINE_DECODE_BYTES), ("win32", "vulkan", 0), ("darwin", "metal", 0)])
def test_only_vulkan_on_linux_is_charged(box, big, monkeypatch, platform, runtime, margin):
    monkeypatch.setattr(_sizing, "sys", SimpleNamespace(platform=platform, modules={}))
    box.runtime = runtime
    b = _backend(big)
    kv, copy = 8192 * 98_304, 32 * MIB if margin == MARGIN else 0
    box.free = kv + copy + margin
    assert b._check_context_fit(12_288, current_ctx=4096, hint=False) is True
    box.free -= 1
    assert b._check_context_fit(12_288, current_ctx=4096, hint=False) is False


# -- growing ---------------------------------------------------------------- #

def test_a_long_chat_growing_step_by_step_stays_on_the_card(box, big):
    """Each step frees the copy the smaller context made: it fits when the card holds
    the larger context, the larger copy and the margin, and not with a byte less."""
    b = _backend(big)
    for live in range(4096, 56_000, 4096):
        b._llm.copied_cells = live
        card = (live + 4096) * 98_304 + _vulkan_copy.copy_bytes(2048, live + 4096) + MARGIN
        box.free = card - live * 98_304 - _vulkan_copy.copy_bytes(2048, live)
        assert b._check_context_fit(live + 4096, current_ctx=live, hint=False) is True
        box.free -= 1
        assert b._check_context_fit(live + 4096, current_ctx=live, hint=False) is False


def test_a_cache_in_system_ram_is_charged_the_whole_copy(box, big):
    b = _backend(big, _offload_kqv=False, copied_cells=100_000)
    box.free = 100_000 * 98_304 + 208 * MIB + MARGIN
    assert b._check_context_fit(100_000, 100_000, hint=False) is True
    box.free -= 1
    assert b._check_context_fit(100_000, 100_000, hint=False) is False


@pytest.mark.parametrize("copied", [0, 8192])
def test_the_window_ends_where_the_gate_ends(box, big, copied):
    b = _backend(big, copied_cells=copied)
    box.free = 8 * 1024 * MIB
    window = b._vram_window_now(8192, True)
    assert window is not None and window > 60_000
    assert b._check_context_fit(window, current_ctx=8192, hint=False) is True
    assert b._check_context_fit(window + 1024, current_ctx=8192, hint=False) is False


def test_every_gpu_of_a_split_is_charged_a_copy_of_its_own(box, big, monkeypatch):
    b = _backend(big)
    kv, copy = 1000 * MIB, 208 * MIB
    monkeypatch.setattr(b, "_split_pushed_out", lambda names, pci: dict.fromkeys(names, 0))
    for short, fits in ((0, True), (1, False)):
        monkeypatch.setattr(b, "_split_cards_now", lambda names, short=short: (
            {"Vulkan0": 9 * kv, "Vulkan1": kv + copy + MARGIN - short}, {}, []))
        got = b._split_grow_fits(100_000, {"Vulkan0": kv, "Vulkan1": kv}, hint=False)
        assert got is fits


# -- the load --------------------------------------------------------------- #

def test_the_load_keeps_room_for_the_copy_of_the_context_it_plans(box, big):
    b = _backend(big)
    b.n_ctx = 160_000
    b.ctx_auto = False
    b._spec_extra_vram_bytes = b._projector_vram_bytes = b._adapter_bytes = lambda: 0
    with_copy = b._measured_extra_bytes(2000 * MIB)
    box.runtime = "cuda"
    assert with_copy - b._measured_extra_bytes(2000 * MIB) == 320 * MIB + (MARGIN - 300 * MIB)


def test_the_window_named_at_a_load_leaves_the_copy_out(box, big, monkeypatch):
    monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
    b = _backend(big)
    b._effective_model_bytes_for_vram = lambda: 0
    box.free = 12 * 1024 * MIB
    windows = {}
    for box.runtime in ("cuda", "vulkan"):
        windows[box.runtime] = b._auto_ctx_sized(capped=False)[0]
    assert windows["vulkan"] < windows["cuda"]
    assert windows["vulkan"] / windows["cuda"] == pytest.approx(48 / 49, abs=0.02)


def test_the_window_named_after_a_load_is_the_one_the_gate_grants(box, tmp_path, monkeypatch):
    """The readings of a 30B with a q8_0 cache and 36 GiB free: before the load
    219,136 tokens came out for the card, and 204,800 did not fit it."""
    from localm.inference.backends.llamacpp._worker import GgufWorker
    b = _backend(_model(tmp_path / "30b.gguf", 4, 128), cache="q8_0")
    sizes = {4096: 1_513_220_997, 204_800: 2_388_855_357, 215_040: 2_430_955_683}
    slope = (sizes[215_040] - sizes[204_800]) / 10_240

    def size(n):
        return sizes.get(n) or int(sizes[204_800] + (n - 204_800) * slope)

    b._llm = SimpleNamespace(
        _ctx_ptr=1, _ctx_capacity=4096, _offload_kqv=True, copied_cells=0, n_parallel=4,
        compute_buffer_bytes=lambda: sizes[4096], measure_compute_buffer=size,
        compute_buffer_estimate=size, kv_bytes_per_token=52_224)
    monkeypatch.setattr(b, "_kv_bytes_per_token", lambda: 52_224)
    monkeypatch.setattr(b, "_spec_kv_per_token", lambda: 0)
    monkeypatch.setattr(b, "_trained_ctx", lambda: 262_144)
    monkeypatch.setattr(_sizing, "ram_reading", lambda: (50 * 10 ** 9, 11_630_000_000))
    box.free = 11_666_980_864
    b.ctx_auto, b.ctx_vram_window = True, 219_136
    b._ctx_source, b._mapped_weights = "from free VRAM", lambda: None
    b._refresh_ctx_ceiling = lambda: b.live_ctx_ceiling(4096, True)
    b._vram_margin = lambda: 0

    b.live_context = GgufWorker.live_context.fget(b)
    named = b.live_context["ctx_in_vram"]
    assert b._check_context_fit(named, 4096, hint=False) is True
    assert b._check_context_fit(204_800, 4096, hint=False) is False
    printed = []
    monkeypatch.setattr(_sizing.console, "print", lambda s, *a, **k: printed.append(s))
    b._say_ctx_window(b.live_context["ctx_ceiling"])
    assert printed == [f"[dim]  ctx auto : window may grow to 217,088 tokens (from free VRAM "
                       f"up to {named:,}, past it in free RAM)[/dim]"]


@pytest.mark.parametrize("gpus", [1, 2])
def test_the_window_over_several_gpus_counts_a_copy_and_a_margin_on_each(
        box, big, monkeypatch, gpus):
    free = 20 * 1024 * MIB
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes",
                        classmethod(lambda cls: (free, 2 * free, gpus)))
    monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
    b = _backend(big)
    window = b._vram_window_now(8192, True)
    copy = _vulkan_copy.copy_bytes(2048, window)
    assert (window - 8192) * 98_304 + gpus * (copy + MARGIN) <= free
    assert (window + 2048 - 8192) * 98_304 + gpus * (copy + MARGIN) > free
    b._effective_model_bytes_for_vram = b._recurrent_state_vram_bytes = lambda: 0
    b._projector_vram_bytes = lambda: 0
    named = b._auto_ctx_sized(capped=False)[0]
    room = free - b._split_overhead_bytes(gpus)
    assert named == room // (98_304 + gpus * 2048) // 1024 * 1024


def test_the_share_of_each_gpu_keeps_room_for_the_copy(box, tmp_path, monkeypatch):
    from localm import discover
    from localm.inference.backends.llamacpp import _loader
    from tests.test_projector_vram_sizing import _backend as plain
    from tests.test_projector_vram_sizing import _two_gpu_model
    b = plain(_two_gpu_model(tmp_path))
    b.parallel_copies = 4
    monkeypatch.setattr(discover, "implicit_split_devices", lambda *a, **k: [
        {"index": i, "source_index": i, "free": 10**7, "total": 2 * 10**7} for i in range(2)])
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: False)
    reserves = {}
    for box.runtime in ("cuda", "vulkan"):
        reserves[box.runtime] = (b._placement_units().reserve_bytes,
                                 b._implicit_split_inputs(99)["fit_kw"]["reserve_bytes"])
    copy = b._planned_copy_bytes()
    assert copy >= 16 * MIB
    assert reserves["vulkan"] == tuple(r + copy for r in reserves["cuda"])


def test_the_window_of_a_split_counts_the_copy():
    load = DeviceLoad(device=PlanDevice(slot=0, index=0, name="Vulkan0", free=1000 * MIB,
                                        total=2000 * MIB), kv_per_token=1000)
    placed = Placement(loads=[load], n_gpu_layers=99, n_cpu_moe=0, n_layer=48, fits=True)
    free = 1000 * MIB - load.need
    assert placed.max_ctx(4096) == 4096 + free // 1000
    assert placed.max_ctx(4096, extra_per_token=250) == 4096 + free // 1250


# -- what the live context copied ------------------------------------------- #

def test_only_batches_large_enough_to_make_a_copy_count():
    llm = make_bare_llama(_ctx_ptr=1, _offload_kqv=True)
    llm.copying_batch = 64
    llm.note_batch(5000, 63)
    assert llm.copied_cells == 0
    llm.note_batch(5000, 64)
    llm.note_batch(3000, 2048)
    assert llm.copied_cells == 5000
    llm._place_kv(8192, True)
    assert llm.copied_cells == 0


@pytest.mark.parametrize("slots, cache, indexed, tokens", [
    (4, "f16", False, 64), (1, "q8_0", False, 64), (1, "f16", True, 64), (1, "f16", False, 256)])
def test_the_smallest_batch_that_makes_a_copy(slots, cache, indexed, tokens):
    assert _vulkan_copy.copying_batch(slots, cache, indexed) == tokens


def test_a_decoded_batch_is_counted_per_conversation(monkeypatch):
    from localm.inference.backends.llamacpp import _api
    codes = [0]
    monkeypatch.setattr(_api, "llama_decode", lambda ctx, batch: codes[0], raising=False)
    monkeypatch.setattr(_api, "llama_batch_free", lambda batch: None, raising=False)
    n = 400
    seqs = [(ctypes.c_int32 * 1)() for _ in range(n)]
    batch = SimpleNamespace(
        n_tokens=0, token=(ctypes.c_int32 * n)(), pos=(ctypes.c_int32 * n)(),
        n_seq_id=(ctypes.c_int32 * n)(), logits=(ctypes.c_int8 * n)(),
        seq_id=(ctypes.POINTER(ctypes.c_int32) * n)(
            *[ctypes.cast(s, ctypes.POINTER(ctypes.c_int32)) for s in seqs]))
    monkeypatch.setattr(_api, "llama_batch_init", lambda *a: batch, raising=False)
    llm = make_bare_llama(_ctx_ptr=1, _offload_kqv=True)
    ops = _slots.LlamaSlotOps(llm)
    part = [(7, 700 + i, 0, False) for i in range(300)] + [(7, 3000 + i, 1, False) for i in range(50)]
    codes[0] = 1
    ops.decode(part)
    assert llm.copied_cells == 0
    codes[0] = 0
    ops.decode(part)
    assert llm.copied_cells == 1000


def test_a_prompt_of_the_only_conversation_is_counted(monkeypatch):
    from tests.test_prefill_progress import _fake_llama
    llm = _fake_llama(monkeypatch)
    llm.copied_cells = 0
    assert llm._decode_prompt(list(range(2100)), 0, 2048) == 0
    assert llm.copied_cells == 2048


@pytest.mark.parametrize("runtime, copies", [("vulkan", True), ("cuda", False)])
def test_the_worker_says_whether_prompts_need_unlike_parts(box, big, runtime, copies):
    from tests.test_gguf_worker import _StubLlm, _worker
    box.runtime = runtime
    llm = _StubLlm()
    llm.n_parallel = 4
    module = MagicMock()
    module.LlamaCpp.return_value = llm
    with patch("localm.inference.backends.llamacpp._loader.load_lib"), \
            patch.dict(sys.modules, {"localm.inference.backends.llamacpp": module}):
        _worker(str(big)).load()
    assert llm.engine_copies is copies
    assert llm.copying_batch == 64


# -- prompts read together -------------------------------------------------- #

def test_prompts_read_together_keep_their_replies():
    ctx = _SimContext(capacity=8192, n_ctx_max=8192)
    ctx.copies = True
    sched = SlotScheduler(ctx, 4, timer=ctx.timer)
    prompts = [[10 + k] * 300 for k in range(4)]
    results = {}
    try:
        _run_threads([lambda k=k: _collect(sched, prompts[k], 5, results=results, key=k)
                      for k in range(4)])
    finally:
        sched.close(timeout=5)
    for k, prompt in enumerate(prompts):
        assert (results[k]["out"], results[k]["reason"]) == _reference(prompt, 5)


def test_a_part_as_long_as_another_is_shortened():
    assert _slots._unlike(300, [300]) == 299
    assert _slots._unlike(300, [300, 299, 1]) == 298
    assert _slots._unlike(300, [200, 1]) == 300
    assert _slots._unlike(63, [63]) == 63


def test_one_batch_never_holds_two_long_parts_of_the_same_length():
    for copies, unlike in ((True, True), (False, False)):
        ctx = _SimContext(capacity=8192, n_ctx_max=8192)
        ctx.copies = copies
        sched = SlotScheduler(ctx, 4, timer=ctx.timer)
        try:
            for k, slot in enumerate(sched._slots):
                slot.stream, slot.pending, slot.todo, slot.order = object(), None, [5] * 300, k
            lengths = [len(part) for part, _row in sched._compose().values()]
        finally:
            for slot in sched._slots:
                slot.stream, slot.todo = None, []
            sched.close(timeout=5)
        assert len(lengths) == 4
        assert (len(set(lengths)) == 4) is unlike


# -- a full card is named --------------------------------------------------- #

VULKAN_FULL = "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory"
FULL = ("The graphics card had no free memory left, so the model stopped in the middle of this "
        "reply. It loads again with your next message.")


@pytest.mark.parametrize("line, fault, memory", [
    (VULKAN_FULL, True, True),
    ("CUDA error: out of memory", True, True),
    ("what():  vk::Queue::submit: ErrorDeviceLost", True, False),
    ("vk::Device::allocateMemory: ErrorOutOfHostMemory", False, False),
    ("llama_decode: failed to decode", False, False),
])
def test_the_runtimes_own_words_for_a_full_card_are_known(line, fault, memory):
    from localm.debuglog import GPU_FAULT_RE, GPU_MEMORY_RE
    assert bool(GPU_FAULT_RE.search(line)) is fault
    assert bool(GPU_MEMORY_RE.search(line)) is memory


def _lost_reply(monkeypatch, fault, mode, mux, before=0):
    """The error of a reply whose real worker process dies by *fault* in session
    mode *mode*, after *before* memory faults that were got over."""
    monkeypatch.setenv(_runner._FAULT_ENV, fault)
    monkeypatch.setenv("LOCALM_MODE", mode)
    # The system's crash report is logged by a thread of its own, after this test.
    monkeypatch.setattr("localm.bugreport.coredump.log_worker_crash", lambda *a, **k: None)
    r = ModelRunner()
    r._spawn()
    r._gpu_memory_faults.value = before
    if mux:
        r._start_mux()
    try:
        with pytest.raises(RuntimeError) as failed:
            list(r.chat_stream(messages=[{"role": "user", "content": "hi"}]))
    finally:
        r.shutdown(grace=0)
    from localm.debuglog import GPU_FAULT_RE
    assert failed.value.exit_reason
    assert bool(GPU_FAULT_RE.search(failed.value.fault_text)) is (fault == "card-full")
    return str(failed.value)


@pytest.mark.parametrize("mux", [False, True], ids=["single", "slots"])
@pytest.mark.parametrize("mode", ["privacy", "log"])
def test_a_reply_lost_to_a_full_card_says_so(monkeypatch, mode, mux):
    text = _lost_reply(monkeypatch, "card-full", mode, mux)
    assert text == FULL


@pytest.mark.parametrize("mux", [False, True], ids=["single", "slots"])
def test_a_memory_fault_from_before_the_reply_is_not_its_cause(monkeypatch, mux):
    text = _lost_reply(monkeypatch, "abort", "log", mux, before=3)
    assert "Native inference fault" in text and FULL not in text
