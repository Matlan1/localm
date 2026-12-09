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


def test_free_vram_is_lowered_to_the_adapter_budget_less_a_learned_margin(tmp_path,
                                                                          monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    assert _backend(tmp_path)._free_within_budget(16 * GIB) == 15 * GIB
    b = _backend(tmp_path, vram_margin=GIB)
    assert b._free_within_budget(16 * GIB) == 14 * GIB
    assert b._free_within_budget(10 * GIB) == 10 * GIB


def test_the_margin_starts_at_zero():
    assert sizing.VRAM_MARGIN_BYTES == 0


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
    assert b._auto_gpu_layers_budget().free == 15 * GIB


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
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget() == 15 * GIB
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_beside_an_integrated_gpu_the_adapter_matching_the_device_is_taken(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2, "iGPU"), (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 15 * GIB


def test_several_adapters_without_the_device_total_give_none(monkeypatch):
    _adapters(monkeypatch, (3 * GIB, 0, 512 * 1024 ** 2, "iGPU"), (15 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget() is None


def test_two_matching_cards_give_the_lower_budget(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"), (14 * GIB, 0, 16 * GIB, "Card"))
    assert gpu_usage.adapter_vram_budget(16 * GIB) == 14 * GIB


def test_no_adapter_matching_the_device_gives_none(monkeypatch):
    _adapters(monkeypatch, (15 * GIB, 0, 16 * GIB, "Card"))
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


def _partial(b, held):
    from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
    b._sizing_margin_held = held
    b._vram_holder_hint = lambda: "another program uses VRAM."
    return b._auto_gpu_layers_cause(_AutoLayerBudget(30, int(13.5 * GIB), 16 * GIB,
                                                     13 * GIB, 1 * GIB, 0, 1))[0]


def test_a_partial_offload_a_learned_margin_caused_names_the_margin(tmp_path):
    cause = _partial(_backend(tmp_path, vram_margin=int(1.5 * GIB)), int(1.5 * GIB))
    assert "keeps 1.5 GB free below the Windows video memory budget" in cause
    assert "another program" not in cause


def test_a_partial_offload_the_budget_caused_names_the_budget(tmp_path):
    cause = _partial(_backend(tmp_path), GIB)
    assert "the Windows video memory budget lets localm use 13.5 of 16.0 GB" in cause
    assert "another program" not in cause


def test_without_the_margin_the_cause_is_other_programs_as_before(tmp_path):
    cause = _partial(_backend(tmp_path), 0)
    assert "another program" in cause and "budget" not in cause


def test_the_lowering_is_logged_at_info(tmp_path, monkeypatch, caplog):
    import logging
    monkeypatch.setattr(gpu_usage, "adapter_vram_budget", lambda total=None: 15 * GIB)
    with caplog.at_level(logging.INFO, logger="localm"):
        _backend(tmp_path, vram_margin=int(1.5 * GIB))._free_within_budget(16 * GIB)
    assert [r for r in caplog.records
            if r.levelno == logging.INFO and "keeps 1.50 GB free below" in r.getMessage()]


def test_a_learned_margin_is_kept_and_recalled_per_model_file_and_gpu(tmp_path, monkeypatch):
    from localm.inference import vram_margins
    monkeypatch.setattr(vram_margins, "margins_path", lambda: tmp_path / "vram_margins.json")
    monkeypatch.setattr(gpu_usage, "adapter_name", lambda total=None: "Card A")
    b = _backend(tmp_path)
    b._recall_vram_margin()
    assert b.vram_margin is None
    b._keep_vram_margin({"vram_margin": 2 * GIB})
    fresh = _backend(tmp_path)
    fresh._recall_vram_margin()
    assert fresh.vram_margin == 2 * GIB
    monkeypatch.setattr(gpu_usage, "adapter_name", lambda total=None: "Card B")
    other_gpu = _backend(tmp_path)
    other_gpu._recall_vram_margin()
    assert other_gpu.vram_margin is None


def test_a_smaller_margin_does_not_replace_a_kept_one_and_deleting_the_file_resets(tmp_path,
                                                                                    monkeypatch):
    from localm.inference import vram_margins
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    model = tmp_path / "m.gguf"
    model.write_bytes(b"\0" * 4096)
    assert vram_margins.remember(str(model), "Card", 2 * GIB) is True
    assert vram_margins.remember(str(model), "Card", GIB) is False
    assert vram_margins.recall(str(model), "Card") == 2 * GIB
    path.unlink()
    assert vram_margins.recall(str(model), "Card") is None


def test_no_gpu_name_keeps_nothing(tmp_path, monkeypatch):
    from localm.inference import vram_margins
    path = tmp_path / "vram_margins.json"
    monkeypatch.setattr(vram_margins, "margins_path", lambda: path)
    assert vram_margins.remember(str(tmp_path / "m.gguf"), None, GIB) is False
    assert not path.exists()
