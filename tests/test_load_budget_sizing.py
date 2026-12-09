# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load is sized against the lowest Windows video memory budget known, the
adapter's budget for this process or the lowest a worker of the model
reported, less the margin the context gate keeps; the lowest budget is
reported by the worker, kept by the backend and carried into a reload."""

from types import SimpleNamespace

from localm import gpu_usage
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _sizing as sizing
from tests.test_gguf_worker import _worker

GIB = 1024 ** 3
_REAL_ADAPTER_BUDGET = gpu_usage.adapter_vram_budget


def _backend(tmp_path, **kw):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    return GgufBackend(str(f), n_gpu_layers=99, n_ctx=4096, **kw)


def test_free_vram_is_lowered_to_the_adapter_budget_less_the_margin(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    b = _backend(tmp_path)
    assert b._free_within_budget(16 * GIB) == 15 * GIB - sizing.VRAM_MARGIN_BYTES
    assert b._free_within_budget(10 * GIB) == 10 * GIB


def test_a_lower_budget_a_worker_reported_and_a_learned_margin_lower_it_further(
        tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    b = _backend(tmp_path, vram_budget_low=13 * GIB, vram_margin=2 * GIB)
    assert b._free_within_budget(16 * GIB) == 11 * GIB


def test_no_budget_known_leaves_free_vram(tmp_path):
    assert _backend(tmp_path)._free_within_budget(16 * GIB) == 16 * GIB


def test_the_auto_budget_sizes_against_the_lowered_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    b = _backend(tmp_path)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 1))
    monkeypatch.setattr(b, "_free_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    assert b._auto_gpu_layers_budget().free == 15 * GIB - sizing.VRAM_MARGIN_BYTES


def test_the_backend_keeps_the_lowest_budget_a_worker_reported(tmp_path):
    b = _backend(tmp_path)
    b._keep_vram_margin({"vram_budget_low": 14 * GIB})
    b._keep_vram_margin({"vram_budget_low": 15 * GIB})
    assert b._vram_budget_low == 14 * GIB


def test_the_worker_starts_from_and_reports_the_lowest_budget():
    w = _worker("m.gguf", vram_budget_low=13 * GIB)
    assert w._lowest_vram_budget(14 * GIB) == 13 * GIB
    w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=4096, _offload_kqv=True,
                             memory_pushed_out=0, pushed_out_reading=None)
    w.effective_gpu_layers = 0
    assert w.live_context["vram_budget_low"] == 13 * GIB


def test_a_reload_carries_the_lowest_budget(monkeypatch):
    from localm.inference import engine as engine_mod

    seen = {}

    class _Built(Exception):
        pass

    def _create(path, **args):
        seen.update(args)
        raise _Built()
    monkeypatch.setattr(engine_mod, "create_backend", _create)
    e = engine_mod.Engine.__new__(engine_mod.Engine)
    e.model_path = "m.gguf"
    e._backend_args = {"n_ctx": 4096}
    e._backend_fresh = False
    e._backend = SimpleNamespace(vram_margin=None, _vram_budget_low=13 * GIB)
    try:
        e._load_locked()
    except _Built:
        pass
    assert seen["vram_budget_low"] == 13 * GIB


def test_the_factory_hands_the_lowest_budget_to_a_gguf_backend(tmp_path):
    from localm.inference.engine import create_backend
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    assert create_backend(str(f), vram_budget_low=13 * GIB)._vram_budget_low == 13 * GIB


def _adapters(monkeypatch, *readings):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", _REAL_ADAPTER_BUDGET)
    monkeypatch.setattr(gpu_usage.sys, "platform", "win32")
    monkeypatch.setattr(gpu_usage, "_dxgi_adapters", lambda group: list(readings))


def test_one_adapter_gives_its_budget(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB))
    assert gpu_usage.adapter_vram_budget() == 15 * GIB
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_beside_an_integrated_gpu_the_adapter_matching_the_device_is_taken(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2), (15 * GIB, 0, 16 * GIB))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_several_adapters_without_the_device_total_give_none(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2), (15 * GIB, 0, 16 * GIB))
    assert gpu_usage.adapter_vram_budget() is None


def test_two_matching_cards_give_the_lower_budget(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB), (14 * GIB, 0, 16 * GIB))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 14 * GIB


def test_no_adapter_matching_the_device_gives_none(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB))
    assert gpu_usage.adapter_vram_budget(8 * GIB) is None


def test_the_auto_budget_passes_the_device_total(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget",
                        lambda total=None: asked.append(total) or None)
    b = _backend(tmp_path)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 1))
    monkeypatch.setattr(b, "_free_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: 16 * GIB)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    b._auto_gpu_layers_budget()
    assert asked == [16 * GIB]
