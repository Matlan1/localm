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


def _pushed(budget_mib, usage_mib, moved_mib=1600):
    return SimpleNamespace(memory_pushed_out=moved_mib * MIB,
                           pushed_out_reading=(budget_mib * MIB, usage_mib * MIB),
                           _ctx_ptr=1, _ctx_capacity=69632, _offload_kqv=True)


def test_a_push_out_raises_the_margin_to_the_gap_plus_a_step():
    w = _worker("m.gguf")
    w._llm = _pushed(14052, 12645)
    assert w._vram_margin() == (14052 - 12645) * MIB + sizing.VRAM_MARGIN_STEP_BYTES


def test_a_gap_below_the_margin_keeps_it():
    w = _worker("m.gguf", vram_margin=3000 * MIB)
    w._llm = _pushed(14052, 12645)
    assert w._vram_margin() == 3000 * MIB


def test_no_push_out_keeps_the_starting_margin():
    w = _worker("m.gguf")
    w._llm = SimpleNamespace(memory_pushed_out=0, pushed_out_reading=None)
    assert w._vram_margin() == sizing.VRAM_MARGIN_BYTES


def test_live_context_reports_the_margin_and_the_bytes_pushed_out():
    w = _worker("m.gguf")
    w.effective_gpu_layers = 0
    w._llm = _pushed(14052, 12645)
    live = w.live_context
    assert live["evicted"] == 1600 * MIB
    assert live["vram_margin"] == (14052 - 12645) * MIB + sizing.VRAM_MARGIN_STEP_BYTES


def test_the_backend_keeps_the_largest_margin_reported(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=4096)
    assert b.vram_margin is None
    b._keep_vram_margin({"vram_margin": 2000 * MIB})
    b._keep_vram_margin({"vram_margin": 1600 * MIB})
    b._keep_vram_margin({"n_ctx": 4096})
    assert b.vram_margin == 2000 * MIB
