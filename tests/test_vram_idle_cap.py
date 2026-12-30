# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free VRAM is sized against the video memory budget Windows offers the card
(read at run time from the adapter, by a reader holding little video memory),
not the driver's total; a context grow is also held to the room left under the
allocating process's own budget."""

import sys

import pytest

from localm import gpu_usage
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp import _sizing as sizing

_REAL_ADAPTER_IDLE_BUDGET = gpu_usage.adapter_idle_budget

MIB = 1024 ** 2
TOTAL = 16304 * MIB
DEDICATED = 16191 * MIB


def _adapter(budget, usage, dedicated=DEDICATED, name="Card", luid="0x00000000_0x0000a001"):
    return (budget * MIB, usage * MIB, dedicated, name, luid)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(gpu_usage, "adapter_idle_budget", _REAL_ADAPTER_IDLE_BUDGET)
    monkeypatch.setattr(gpu_usage, "_idle_budget_seen", {})
    monkeypatch.setattr(sizing, "_idle_cap_handoff", None)
    monkeypatch.setattr(GgufBackend, "_idle_cap_note", None)


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")


def _dxgi(monkeypatch, *adapters):
    monkeypatch.setattr(gpu_usage, "_dxgi_adapters",
                        lambda group, with_luid=False: list(adapters))


def _backend(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 4096)
    return GgufBackend(str(f), n_ctx=4096, n_gpu_layers=99)


# ---- gpu_usage.adapter_idle_budget -------------------------------------


def test_a_reader_holding_little_gives_the_budget_it_reads(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    got = gpu_usage.adapter_idle_budget(TOTAL)
    assert (got.budget, got.source, got.raised) == (15419 * MIB, "this process", False)


def test_a_reader_holding_much_asks_the_remote_reader(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(14000, 3000))
    got = gpu_usage.adapter_idle_budget(
        TOTAL, remote=lambda: [_adapter(15419, 151)])
    assert (got.budget, got.source) == (15419 * MIB, "probe daemon")


def test_a_reader_holding_much_with_no_remote_reader_answers_none(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(14000, 3000))
    assert gpu_usage.adapter_idle_budget(TOTAL) is None


def test_a_remote_reader_holding_much_is_not_taken(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(14000, 3000))
    assert gpu_usage.adapter_idle_budget(
        TOTAL, remote=lambda: [_adapter(14000, 2000)]) is None


def test_a_failing_remote_reader_answers_none(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(14000, 3000))

    def boom():
        raise OSError("no daemon")
    assert gpu_usage.adapter_idle_budget(TOTAL, remote=boom) is None


def test_a_higher_budget_read_earlier_stands_when_others_lower_the_offer(windows,
                                                                         monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    gpu_usage.adapter_idle_budget(TOTAL)
    _dxgi(monkeypatch, _adapter(7493, 0))
    got = gpu_usage.adapter_idle_budget(TOTAL)
    assert (got.budget, got.raised) == (15419 * MIB, True)


def test_the_highest_budget_is_kept_for_each_adapter_not_by_size(windows, monkeypatch):
    first = _adapter(15419, 0, luid="0x00000000_0x0000a001")
    second = _adapter(7493, 0, luid="0x00000000_0x0000a002")
    _dxgi(monkeypatch, first, second)
    assert gpu_usage.adapter_idle_budget(TOTAL).budget == 7493 * MIB
    _dxgi(monkeypatch, _adapter(9000, 0, luid="0x00000000_0x0000a001"), second)
    got = gpu_usage.adapter_idle_budget(TOTAL)
    assert got.budget == 7493 * MIB
    assert gpu_usage._idle_budget_seen == {"0x00000000_0x0000a001": 15419 * MIB,
                                           "0x00000000_0x0000a002": 7493 * MIB}


def test_the_kept_budget_is_dropped_when_the_adapter_is_no_longer_there(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0, luid="0x00000000_0x0000a001"))
    gpu_usage.adapter_idle_budget(TOTAL)
    _dxgi(monkeypatch, _adapter(9000, 0, luid="0x00000000_0x0000a009"))
    got = gpu_usage.adapter_idle_budget(TOTAL)
    assert (got.budget, got.raised) == (9000 * MIB, False)
    assert list(gpu_usage._idle_budget_seen) == ["0x00000000_0x0000a009"]


def test_the_adapter_matching_the_device_total_is_read(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(900, 0, dedicated=512 * MIB, name="iGPU"),
          _adapter(15419, 0))
    assert gpu_usage.adapter_idle_budget(TOTAL).budget == 15419 * MIB


def test_off_windows_there_is_no_idle_budget(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert gpu_usage.adapter_idle_budget(TOTAL) is None


def test_the_remote_reader_is_the_probe_daemons_budgets_request(monkeypatch):
    sent = []

    def fake(request, parse, **kw):
        sent.append(request)
        return parse('[[15419, 151, 16191, "Card", "0x00000000_0x0000a001"]]')
    monkeypatch.setattr(_loader, "_probe_roundtrip", fake)
    assert _loader.adapter_budgets_isolated() == [
        (15419, 151, 16191, "Card", "0x00000000_0x0000a001")]
    assert sent == ["budgets\n"]
    monkeypatch.setattr(_loader, "_probe_roundtrip",
                        lambda request, parse, **kw: parse('{"x": 1}'))
    with pytest.raises(ValueError):
        _loader.adapter_budgets_isolated()


# ---- the free figure ----------------------------------------------------


def _free_reading(monkeypatch, free_mib, total=TOTAL):
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes",
                        classmethod(lambda cls: (free_mib * MIB, total)))
    monkeypatch.setattr(GgufBackend, "_device_global_free_bytes",
                        staticmethod(lambda t: None))


def test_free_vram_is_lowered_by_what_the_card_holds_beyond_its_budget(windows,
                                                                       monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    _free_reading(monkeypatch, 12720)
    assert GgufBackend._free_vram_bytes() == 11835 * MIB
    assert GgufBackend._idle_cap_note[1] == 885 * MIB


def test_two_budgets_give_two_free_figures(windows, monkeypatch):
    _free_reading(monkeypatch, 12720)
    _dxgi(monkeypatch, _adapter(15419, 0))
    first = GgufBackend._free_vram_bytes()
    monkeypatch.setattr(gpu_usage, "_idle_budget_seen", {})
    _dxgi(monkeypatch, _adapter(14300, 0))
    second = GgufBackend._free_vram_bytes()
    assert first - second == (15419 - 14300) * MIB


def test_the_budget_is_read_at_each_call_not_kept_across_loads(windows, monkeypatch):
    _free_reading(monkeypatch, 12720)
    reads = []
    def counting(group, with_luid=False):
        reads.append(1)
        return [_adapter(15419, 0)]
    monkeypatch.setattr(gpu_usage, "_dxgi_adapters", counting)
    GgufBackend._free_vram_bytes()
    GgufBackend._free_vram_bytes()
    assert len(reads) == 2


def test_an_unreadable_budget_leaves_the_free_figure_as_it_was(windows, monkeypatch):
    _dxgi(monkeypatch)
    _free_reading(monkeypatch, 12720)
    assert GgufBackend._free_vram_bytes() == 12720 * MIB
    assert GgufBackend._idle_cap_note is None


def test_a_budget_at_the_total_changes_nothing(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(16304, 0))
    _free_reading(monkeypatch, 12720)
    assert GgufBackend._free_vram_bytes() == 12720 * MIB


def test_free_vram_never_goes_below_zero(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    _free_reading(monkeypatch, 500)
    assert GgufBackend._free_vram_bytes() == 0


def test_off_windows_the_free_figure_is_unchanged(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    _free_reading(monkeypatch, 12720)
    assert GgufBackend._free_vram_bytes() == 12720 * MIB


def test_the_worker_uses_the_budget_the_parent_read_and_reads_none_itself(windows,
                                                                          monkeypatch):
    _free_reading(monkeypatch, 12720)
    sizing.set_idle_cap_handoff(15419 * MIB)

    def forbidden(*a, **k):
        raise AssertionError("the worker read the adapter itself")
    monkeypatch.setattr(gpu_usage, "adapter_idle_budget", forbidden)
    assert GgufBackend._free_vram_bytes() == 11835 * MIB


def test_the_parent_hands_the_worker_the_budget_of_the_gpu_it_loads_on(windows,
                                                                        monkeypatch,
                                                                        tmp_path):
    _dxgi(monkeypatch, _adapter(15419, 0))
    monkeypatch.setattr(GgufBackend, "_total_vram_bytes", classmethod(lambda cls: TOTAL))
    b = _backend(tmp_path)
    assert b._idle_cap_for_worker(41) == 15419 * MIB
    assert b._idle_cap_for_worker(0) is None


def test_the_budget_for_the_worker_takes_the_total_the_load_already_holds(windows,
                                                                            monkeypatch,
                                                                            tmp_path):
    _dxgi(monkeypatch, _adapter(15419, 0))

    def forbidden(cls):
        raise AssertionError("the card was probed again")
    monkeypatch.setattr(GgufBackend, "_total_vram_bytes", classmethod(forbidden))
    b = _backend(tmp_path)
    assert b._idle_cap_for_worker(41, TOTAL) == 15419 * MIB


# ---- the load plan ------------------------------------------------------


def _plan(monkeypatch, tmp_path, budget_mib):
    _dxgi(monkeypatch, _adapter(budget_mib, 0))
    monkeypatch.setattr(gpu_usage, "_idle_budget_seen", {})
    _free_reading(monkeypatch, 12720)
    b = _backend(tmp_path)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 0))
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: TOTAL)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    return b._auto_gpu_layers_budget()


def test_the_load_plan_is_sized_against_the_capped_free_figure(windows, monkeypatch,
                                                              tmp_path):
    assert _plan(monkeypatch, tmp_path, 15419).free == 11835 * MIB
    assert _plan(monkeypatch, tmp_path, 14300).free == 10716 * MIB


def test_the_partial_offload_names_the_adapter_budget_as_the_cause(windows, monkeypatch,
                                                                  tmp_path):
    _dxgi(monkeypatch, _adapter(15419, 0))
    _free_reading(monkeypatch, 12720)
    b = _backend(tmp_path)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 0))
    monkeypatch.setattr(b, "_total_vram_bytes", lambda: TOTAL)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    budget = b._auto_gpu_layers_budget()
    budget = budget._replace(model=11000 * MIB, kv=1000 * MIB, overhead=0)
    text, blind = b._auto_gpu_layers_cause(budget)
    assert "video memory" in text and "budget" in text and "shared system memory" in text
    assert blind is False


# ---- the worker and the context gate --------------------------------------


def test_the_worker_keeps_the_budget_the_parent_read(monkeypatch):
    from tests.test_gguf_worker import _worker
    monkeypatch.setattr(sizing, "_idle_cap_handoff", None)
    _worker("m.gguf", vram_idle_cap=15419 * MIB)
    assert sizing._idle_cap_handoff == 15419 * MIB
    _worker("m.gguf")
    assert sizing._idle_cap_handoff is None


def _grow(monkeypatch, tmp_path, budget_mib):
    from tests.test_ctx_grow_free_vram_gate import _backend as grow_backend
    _dxgi(monkeypatch, _adapter(budget_mib, 0))
    monkeypatch.setattr(gpu_usage, "_idle_budget_seen", {})
    _free_reading(monkeypatch, 2064)
    b = grow_backend(tmp_path, per_token=400_000)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 0))
    return b._check_context_fit(8192, current_ctx=4096)


def test_a_grow_the_card_cannot_hold_resident_keeps_its_cache_in_system_ram(
        windows, monkeypatch, tmp_path):
    assert _grow(monkeypatch, tmp_path, 15419) is False


def test_the_same_grow_stays_in_vram_when_the_card_is_offered_all_of_it(
        windows, monkeypatch, tmp_path):
    assert _grow(monkeypatch, tmp_path, 16304) is True


def _implicit_split(monkeypatch, devices, free_mib):
    from localm import config, discover
    from localm.inference.backends.llamacpp import _loader as loader
    monkeypatch.setattr(loader, "native_lib_loaded", lambda: False)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: {})
    monkeypatch.setattr(
        discover, "implicit_split_capacity",
        lambda cfg, wait_for_inflight=False: {
            "free": free_mib * MIB, "total": TOTAL, "devices": devices})


def test_the_one_discrete_gpu_split_reading_is_lowered_by_the_budget(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    _implicit_split(monkeypatch, 1, 12720)
    assert GgufBackend._split_free_total_bytes() == (11835 * MIB, TOTAL, 1)


def test_a_reading_summed_over_several_gpus_is_not_lowered(windows, monkeypatch):
    _dxgi(monkeypatch, _adapter(15419, 0))
    _implicit_split(monkeypatch, 2, 12720)
    assert GgufBackend._split_free_total_bytes() == (12720 * MIB, TOTAL, 2)


@pytest.mark.parametrize("pushed_out, charge, fits", [
    (0, 800 * MIB, False), (0, 5 * MIB, True), (0, 5 * MIB + 1, False),
    (1286 * MIB, 1, False),
])
def test_a_grow_fits_only_in_what_the_budget_leaves_and_windows_did_not_move_out(
        windows, monkeypatch, tmp_path, pushed_out, charge, fits):
    """890 MiB free by the driver on a 16304 MiB card whose budget is 15419 MiB:
    5 MiB are left for a context to grow into, none with memory pushed out."""
    _dxgi(monkeypatch, _adapter(15419, 0))
    _free_reading(monkeypatch, 890)
    b = _backend(tmp_path)
    monkeypatch.setattr(b, "_split_free_total_bytes", lambda: (None, None, 0))
    monkeypatch.setattr(b, "_vram_pushed_out", lambda settle=False: pushed_out)
    free = b._free_vram_to_grow()
    assert sizing.grow_fits(charge, free) is fits



def test_a_load_names_the_budget_its_own_thread_read(tmp_path, monkeypatch):
    b = _backend(tmp_path)

    def reading(cls):
        cls._idle_cap_thread.note = (1, 100 * MIB, "own")
        cls._idle_cap_note = (1, 999 * MIB, "another thread's")
        return 8000 * MIB, TOTAL, 1
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes", classmethod(reading))
    monkeypatch.setattr(b, "_free_within_budget", lambda free, total=None: free)
    monkeypatch.setattr(b, "_model_bytes", lambda: 0)
    b._layers_budget()
    assert b._sizing_cap_held == 100 * MIB
