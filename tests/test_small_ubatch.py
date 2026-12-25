# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model that does not fit a card whole with a micro batch of 2048 tokens is
loaded with one of 512 where that puts more layers on the GPU, and the model
switch, the figures of the page and the model process use the same one."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _measured
from localm.inference.backends.llamacpp._measured import Measured
from localm.inference.backends.llamacpp._sizing import VramSizingMixin
from localm.model_manager.gguf import gguf_projector_splits_media
from tests.test_gguf_architecture_roles import _gguf, _kv_string
from tests.test_gguf_worker import _worker

MIB = 1024 ** 2
LAYERS = 48
_REAL_READ = VramSizingMixin.__dict__["_measured_read"]


@pytest.fixture
def runtime(monkeypatch):
    """The runtime's answers for a 48-layer model: 160 MiB of weights and 20 MiB of
    KV cache per layer, and a compute buffer of 2300 MiB, or 600 with 512."""
    state = SimpleNamespace(asked=[], compute={2048: 2300, 512: 600}, fails=())

    def read(params, n_ctx, **_):
        ubatch = params.get("n_ubatch", 2048)
        n = min(LAYERS, params["n_gpu_layers"])
        state.asked.append((n, ubatch))
        if ubatch in state.fails:
            return None, "refused"
        return Measured(160 * n * MIB, 20 * n * MIB, state.compute[ubatch] * MIB, 0), ""

    monkeypatch.setattr(_measured, "read", read)
    monkeypatch.setattr(_measured, "cached", lambda params, n_ctx: read(params, n_ctx)[0])
    monkeypatch.setattr(_measured, "runtime_context_bytes", lambda: 0)
    monkeypatch.setattr(VramSizingMixin, "_measured_read", _REAL_READ)
    monkeypatch.setattr(VramSizingMixin, "_measured_refusals", set())
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes", lambda self: (None, None, 0))
    monkeypatch.setattr(GgufBackend, "_total_vram_bytes", lambda self: 12288 * MIB)
    monkeypatch.setattr(GgufBackend, "_free_within_budget", lambda self, free, total=None: free)
    monkeypatch.setattr(GgufBackend, "_plan_gpu_placement", lambda self: None)
    monkeypatch.setattr(GgufBackend, "_placement_full_offload_need", lambda self, *a, **k: None)
    monkeypatch.setattr(GgufBackend, "_cached_layer_count", lambda self: LAYERS)
    monkeypatch.setattr(GgufBackend, "_vram_model_bytes", lambda self, n: 160 * LAYERS * MIB)
    monkeypatch.setattr(GgufBackend, "_cpu_held_weight_bytes", lambda self, layers, moe: None)
    return state


def _backend(tmp_path, monkeypatch, free=11000, arch="llama", **options):
    monkeypatch.setattr(GgufBackend, "_free_vram_bytes", lambda self: free * MIB)
    b = GgufBackend(str(_gguf(tmp_path / "m.gguf", arch)), n_ctx=4096, n_gpu_layers=99, **options)
    b.n_gpu_layers_auto = True
    return b


def _projector(tmp_path, *types):
    keys = ("clip.projector_type", "clip.vision.projector_type", "clip.audio.projector_type")
    return str(_gguf(tmp_path / "mmproj.gguf", "clip",
                     [(k, _kv_string(t)) for k, t in zip(keys, types, strict=False) if t]))


# ---- the load ------------------------------------------------------------------


@pytest.mark.parametrize("free, layers, ubatch", [
    (12000, 99, 0),      # whole with 2048
    (11000, 99, 512),    # whole only with 512
    (9000, 42, 512),     # not whole: 42 layers, 35 with 2048
    (1500, 0, 0),        # no layer either way
])
def test_the_micro_batch_follows_what_fits(tmp_path, monkeypatch, runtime, free, layers, ubatch):
    b = _backend(tmp_path, monkeypatch, free)

    assert b._effective_gpu_layers() == layers
    assert b.effective_n_ubatch == ubatch
    assert b.last_gpu_sizing.get("n_ubatch", 0) == ubatch


def test_the_large_batch_stays_when_the_small_one_brings_no_layer(tmp_path, monkeypatch, runtime):
    runtime.compute[2048] = 700
    b = _backend(tmp_path, monkeypatch, 9000)

    assert b._effective_gpu_layers() == 42
    assert b.effective_n_ubatch == 0


def test_a_later_load_with_more_room_goes_back_to_the_large_batch(tmp_path, monkeypatch, runtime):
    b = _backend(tmp_path, monkeypatch, 9000)
    b._effective_gpu_layers()
    monkeypatch.setattr(GgufBackend, "_free_vram_bytes", lambda self: 12000 * MIB)

    assert (b._effective_gpu_layers(), b.effective_n_ubatch) == (99, 0)


def test_a_runtime_that_does_not_answer_for_the_small_batch_keeps_the_large_one(
        tmp_path, monkeypatch, runtime):
    runtime.fails = (512,)
    b = _backend(tmp_path, monkeypatch, 9000)

    assert (b._effective_gpu_layers(), b.effective_n_ubatch) == (35, 0)


def _mixture(b, monkeypatch):
    monkeypatch.setattr(b, "_moe_expert_bytes_by_layer", lambda: dict.fromkeys(range(LAYERS), MIB))


def _by_hand(b, monkeypatch):
    b.n_gpu_layers_auto = False


def _short(b, monkeypatch):
    b.n_ctx = 512


@pytest.mark.parametrize("arch, change", [
    ("llama", _mixture), ("llama", _by_hand), ("llama", _short), ("t5", None), ("dream", None)])
def test_which_models_keep_the_large_batch(tmp_path, monkeypatch, runtime, arch, change):
    b = _backend(tmp_path, monkeypatch, arch=arch)
    if change is not None:
        change(b, monkeypatch)

    assert b._may_shrink_ubatch() is False


@pytest.mark.parametrize("types, expected", [
    (("gemma3",), True), (("qwen3vl_merger",), True), (("", "gemma4v", "gemma4a"), False),
    (("gemma3", "gemma4v"), False), (("gemma3", "", "a_sound_of_tomorrow"), False),
    (("gemma4uv",), False), (("sensenova_u1",), False), (("deepseek4v",), False),
    (("a_type_of_tomorrow",), False), ((), False),
])
def test_which_projectors_allow_the_small_batch(tmp_path, monkeypatch, runtime, types, expected):
    projector = _projector(tmp_path, *types)
    b = _backend(tmp_path, monkeypatch, mmproj_path=projector)

    assert gguf_projector_splits_media(Path(projector)) is expected
    assert b._may_shrink_ubatch() is expected


def test_a_projector_that_cannot_be_read_keeps_the_large_batch(tmp_path):
    (tmp_path / "p.gguf").write_bytes(b"GGUF\x03")

    assert gguf_projector_splits_media(tmp_path / "p.gguf") is False
    assert gguf_projector_splits_media(tmp_path / "missing.gguf") is False


# ---- the model switch and the figures of the page ---------------------------------


def test_the_model_switch_asks_for_the_room_the_small_batch_needs(tmp_path, monkeypatch, runtime):
    b = _backend(tmp_path, monkeypatch)
    small = 180 * LAYERS * MIB + b._VRAM_OVERHEAD_BYTES

    assert b.gpu_offload_needs() == (small, small)


@pytest.mark.parametrize("measure", [True, False])
@pytest.mark.parametrize("free, compute", [(12000, 2300), (11000, 600), (9000, 600)])
def test_the_page_shows_the_figure_of_the_batch_the_load_takes(tmp_path, monkeypatch, runtime,
                                                               free, compute, measure):
    b = _backend(tmp_path, monkeypatch)
    monkeypatch.setattr("localm.inference.engine.create_backend", lambda path, **k: b)
    monkeypatch.setattr("localm.config.load_config", lambda: {"n_ctx": 4096})

    got = _measured.estimate_for_file(b.model_path, 4096, 99, 0, measure=measure,
                                      free=free * MIB)

    assert got["overhead"] == compute * MIB + b._measured_extra_bytes(compute * MIB)


def test_a_kept_figure_of_the_other_batch_is_not_shown(tmp_path, monkeypatch, runtime):
    runtime.fails = (512,)
    b = _backend(tmp_path, monkeypatch)
    monkeypatch.setattr("localm.inference.engine.create_backend", lambda path, **k: b)
    monkeypatch.setattr("localm.config.load_config", lambda: {"n_ctx": 4096})

    assert _measured.estimate_for_file(b.model_path, 4096, 99, 0, measure=False,
                                       free=11000 * MIB) is None


def test_the_figure_of_a_running_load_uses_its_own_batch(tmp_path, monkeypatch, runtime):
    b = _backend(tmp_path, monkeypatch)
    monkeypatch.setattr("localm.inference.engine.create_backend", lambda path, **k: b)
    monkeypatch.setattr("localm.config.load_config", lambda: {"n_ctx": 4096})

    _measured.estimate_for_file(b.model_path, 4096, 42, 0, measure=False, n_ubatch=512)

    assert runtime.asked == [(42, 512)]


# ---- the model process --------------------------------------------------------------


def test_the_model_process_is_given_the_batch(tmp_path, monkeypatch, runtime):
    b = _backend(tmp_path, monkeypatch)
    b.effective_gpu_layers = b._effective_gpu_layers()
    sent = []

    def spawn(*args, **kwargs):
        sent.extend(a for a in [*args, *kwargs.values()] if isinstance(a, dict))
        return {"n_layers": LAYERS, "kv_bytes_per_token": 0, "supports_images": False}

    monkeypatch.setattr(b, "_idle_cap_for_worker", lambda layers, total: None)
    with patch("localm.discover.list_gpus", return_value=([], "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner.spawn_and_load",
               side_effect=spawn):
        b._load_native()

    assert sent[0]["n_ubatch"] == 512
    assert _worker("m.gguf", n_ubatch=512).effective_n_ubatch == 512


@pytest.mark.parametrize("given, cells, expected", [(512, 4096, 512), (0, 4096, 2048),
                                                    (512, 256, 256)])
def test_every_context_of_the_model_gets_the_batch(monkeypatch, given, cells, expected):
    from localm.inference.backends.llamacpp import llama
    monkeypatch.setattr(llama.api, "llama_context_default_params",
                        lambda: SimpleNamespace(n_ctx=0, n_batch=0, n_ubatch=0, offload_kqv=True))
    llm = object.__new__(llama.LlamaCpp)
    llm._n_ubatch, llm._kv_cache_type, llm._n_threads, llm.n_parallel = given, None, None, 1
    monkeypatch.setattr(llm, "_apply_moe_cache", lambda cp: None)
    monkeypatch.setattr(llama, "apply_kv_cache_type", lambda cp, kind: None)

    cp = llm._main_context_params(cells, True)

    assert (cp.n_batch, cp.n_ubatch) == (min(cells, 2048), expected)


def test_the_first_context_of_the_model_gets_the_batch(monkeypatch):
    from tests import test_gguf_encoder_decoder as models
    make = models.TestLoad()
    api = make._api(has_encoder=False)

    make._build(api, monkeypatch, n_ubatch=512)

    cp = api.llama_init_from_model.call_args_list[0].args[1]
    assert (cp.n_batch, cp.n_ubatch) == (2048, 512)


def test_the_slots_divide_the_batch_the_context_has():
    from tests.test_gguf_parallel_slots import _llm
    llm = _llm()
    llm._n_ubatch = 512

    slots, note = llm._resolve_parallel(3, 4096)

    assert slots == 2 and "512" in note
