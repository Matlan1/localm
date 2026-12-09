# SPDX-License-Identifier: AGPL-3.0-or-later
"""The margin below the Windows video memory budget a model's contexts keep is
learned at runtime: a context creation that pushed memory out of VRAM raises
the worker's margin to the gap between the budget and the usage read right
after it plus VRAM_MARGIN_STEP_BYTES; the worker reports the margin and the
bytes pushed out in live_context, and the backend keeps the largest margin and
passes it to its next load."""

from types import SimpleNamespace

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _sizing as sizing
from tests.test_gguf_worker import _worker

MIB = 1024 ** 2


def _pushed(budget_mib=13340, usage_mib=13410, moved_mib=1600):
    return SimpleNamespace(memory_pushed_out=moved_mib * MIB, pushed_out_events=1,
                           pushed_out_last=moved_mib * MIB,
                           pushed_out_reading=(budget_mib * MIB, usage_mib * MIB),
                           _ctx_ptr=1, _ctx_capacity=16384, _offload_kqv=True)


def _worker_after_a_fit(low_mib, usage_mib, charge_mib, **kw):
    w = _worker("m.gguf", **kw)
    w._last_vram_fit = (low_mib * MIB, usage_mib * MIB, charge_mib * MIB)
    w._llm = _pushed()
    return w


def test_a_push_out_raises_the_margin_from_the_gates_last_check():
    w = _worker_after_a_fit(14052, 10000, 2000)
    assert w._vram_margin() == (14052 - 12000) * MIB + sizing.VRAM_MARGIN_STEP_BYTES


def test_a_push_out_lowers_the_lowest_budget_to_the_reading_after_it():
    w = _worker_after_a_fit(14052, 10000, 2000)
    w._vram_margin()
    assert w._vram_budget_low == 13340 * MIB


def test_a_gap_below_the_margin_keeps_it():
    w = _worker_after_a_fit(14052, 10000, 2000, vram_margin=3000 * MIB)
    assert w._vram_margin() == 3000 * MIB


def test_no_push_out_keeps_the_starting_margin():
    w = _worker("m.gguf")
    w._last_vram_fit = (14052 * MIB, 10000 * MIB, 2000 * MIB)
    w._llm = SimpleNamespace(memory_pushed_out=0, pushed_out_reading=None)
    assert w._vram_margin() == sizing.VRAM_MARGIN_BYTES


def test_live_context_reports_the_margin_and_the_bytes_pushed_out():
    w = _worker_after_a_fit(14052, 10000, 2000)
    w.effective_gpu_layers = 0
    live = w.live_context
    assert live["evicted"] == 1600 * MIB
    assert live["vram_margin"] == (14052 - 12000) * MIB + sizing.VRAM_MARGIN_STEP_BYTES


def test_a_reload_keeps_the_margin_the_old_backend_learned(monkeypatch):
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
    e._backend = SimpleNamespace(vram_margin=2300 * MIB)
    try:
        e._load_locked()
    except _Built:
        pass
    assert seen["vram_margin"] == 2300 * MIB


def test_the_factory_hands_the_margin_to_a_gguf_backend(tmp_path):
    from localm.inference.engine import create_backend
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = create_backend(str(f), vram_margin=2300 * MIB)
    assert isinstance(b, GgufBackend) and b.vram_margin == 2300 * MIB


def test_the_backend_keeps_the_largest_margin_reported(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=4096)
    assert b.vram_margin is None
    b._keep_vram_margin({"vram_margin": 2000 * MIB})
    b._keep_vram_margin({"vram_margin": 1600 * MIB})
    b._keep_vram_margin({"n_ctx": 4096})
    assert b.vram_margin == 2000 * MIB


def test_later_checks_after_one_push_out_do_not_raise_the_margin_again():
    w = _worker_after_a_fit(14052, 10000, 2000)
    first = w._vram_margin()
    w._last_vram_fit = (13340 * MIB, 7000 * MIB, 500 * MIB)
    assert w._vram_margin() == first
    w._last_vram_fit = (13340 * MIB, 7000 * MIB, 500 * MIB)
    assert w._vram_margin() == first


def test_a_second_push_out_learns_again():
    w = _worker_after_a_fit(14052, 10000, 2000)
    first = w._vram_margin()
    w._last_vram_fit = (13340 * MIB, 9000 * MIB, 1500 * MIB)
    w._llm.pushed_out_events = 2
    assert w._vram_margin() == (13340 - 10500) * MIB + sizing.VRAM_MARGIN_STEP_BYTES > first


def test_a_push_out_with_no_check_before_it_adds_the_bytes_moved():
    w = _worker_after_a_fit(14052, 10000, 2000)
    w._last_vram_fit = None
    assert w._vram_margin() == sizing.VRAM_MARGIN_BYTES + 1600 * MIB
