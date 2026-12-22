# SPDX-License-Identifier: AGPL-3.0-or-later
"""A Vulkan driver on Windows answers a card's free memory as the asking
process's own budget less its own allocations. The probe daemon lowers that to
what Windows' adapter counters leave of the card, so what other programs and
LocaLM's own loaded model hold is counted."""

import logging
from types import SimpleNamespace

import pytest

from localm import gpu_usage
from localm.inference.backends.llamacpp import _card_usage, _loader, _sizing, _vram_probe
from localm.inference.backends.llamacpp._worker import GgufWorker

MIB = 1024 ** 2
GIB = 1024 ** 3
CARD = 16304 * MIB
RAW = 15422 * MIB          # the driver's figure, the same whoever else holds memory


def _device(i=0, name="Vulkan0", free=RAW, total=CARD, bus=0x2d, kind=1):
    return {"index": i, "name": name, "description": "Card", "type": kind,
            "free": free, "total": total, "device_id": f"0000:{bus:02x}:00.0"}


@pytest.fixture
def card(monkeypatch):
    """Windows with one adapter at bus 0x2d: ``state`` holds its counters."""
    state = {"rows": [{"luid": "a", "dedicated": 2 * GIB, "shared": GIB}],
             "dedicated": {"a": CARD}, "addresses": {"a": (0x2d, 0, 0)}}
    monkeypatch.setattr(_card_usage.sys, "platform", "win32")
    monkeypatch.setattr(gpu_usage, "adapter_memory_usage", lambda *a: state["rows"])
    monkeypatch.setattr(_card_usage, "adapter_pci_addresses", lambda: state["addresses"])
    monkeypatch.setattr(_card_usage, "_dedicated_by_adapter", lambda: state["dedicated"])
    monkeypatch.setattr(_card_usage, "_addresses", {})
    monkeypatch.setattr(_card_usage, "_listed", frozenset())
    return state


def test_what_other_processes_hold_comes_off_the_free_figure(card):
    card["rows"][0]["dedicated"] = 9 * GIB
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == CARD - 9 * GIB and got["counted"] is True


def test_a_figure_already_below_what_is_left_of_the_card_is_kept(card):
    [got] = _card_usage.count_every_process([_device(free=3 * GIB)])
    assert got["free"] == 3 * GIB


def test_each_card_is_lowered_by_its_own_adapters_usage(card):
    card["rows"].append({"luid": "b", "dedicated": 12 * GIB, "shared": 0})
    card["addresses"]["b"] = (0x2e, 0, 0)
    card["dedicated"]["b"] = CARD
    got = _card_usage.count_every_process([_device(), _device(1, "Vulkan1", bus=0x2e)])
    assert [d["free"] for d in got] == [CARD - 2 * GIB, CARD - 12 * GIB]


def test_a_card_in_shared_memory_counts_the_shared_usage_too(card):
    card["dedicated"]["a"] = 128 * MIB
    card["rows"][0] = {"luid": "a", "dedicated": 100 * MIB, "shared": 6 * GIB}
    total = 16 * GIB
    [got] = _card_usage.count_every_process([_device(free=total, total=total)])
    assert got["free"] == total - 6 * GIB - 100 * MIB


def test_a_card_with_its_own_memory_does_not_count_the_shared_usage(card):
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == CARD - 2 * GIB


@pytest.mark.parametrize("break_it", [
    lambda s: s.update(rows=None),
    lambda s: s.update(addresses={"a": (0x10, 0, 0)}),
], ids=["no-counters", "no-adapter-at-the-cards-address"])
def test_a_card_that_cannot_be_counted_keeps_the_drivers_figure_and_says_so(card, break_it):
    break_it(card)
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == RAW and got["counted"] is False


@pytest.mark.parametrize("name", ["ROCm0", "CUDA0", "SYCL0"])
def test_a_reading_of_another_runtime_is_left_alone(card, name):
    card["rows"][0]["dedicated"] = 15 * GIB
    devices = [_device(name=name)]
    assert _card_usage.count_every_process(devices) == devices


def test_off_windows_nothing_changes(card, monkeypatch):
    monkeypatch.setattr(_card_usage.sys, "platform", "linux")
    devices = [_device()]
    assert _card_usage.count_every_process(devices) == devices


def test_an_adapter_seen_for_the_first_time_is_listed_again(card):
    _card_usage.count_every_process([_device()])
    card["rows"] = [{"luid": "after-a-driver-reset", "dedicated": 4 * GIB, "shared": 0}]
    card["addresses"] = {"after-a-driver-reset": (0x2d, 0, 0)}
    card["dedicated"] = {"after-a-driver-reset": CARD}
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == CARD - 4 * GIB


def test_a_full_card_still_reads_as_measured(card):
    card["rows"][0]["dedicated"] = CARD + GIB
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == 1 and got["counted"] is True


def test_a_card_whose_dedicated_memory_cannot_be_read_is_not_counted(card):
    card["dedicated"] = {}
    [got] = _card_usage.count_every_process([_device()])
    assert got["free"] == RAW and got["counted"] is False


def test_an_adapter_with_no_dedicated_memory_counts_its_shared_usage(card):
    card["dedicated"]["a"] = 0
    [got] = _card_usage.count_every_process([_device(free=CARD)])
    assert got["free"] == CARD - 3 * GIB


def test_an_adapter_without_a_pci_address_is_not_listed_again(card, monkeypatch):
    card["rows"].append({"luid": "software", "dedicated": 0, "shared": 0})
    listings = []
    monkeypatch.setattr(_card_usage, "adapter_pci_addresses",
                        lambda: listings.append(1) or card["addresses"])
    for _ in range(3):
        _card_usage.count_every_process([_device()])
    assert len(listings) == 1


def _loader_stub(devices, mem=(RAW, CARD), who=("Vulkan0", "0000:2d:00.0")):
    return SimpleNamespace(native_device_inventory=lambda: devices,
                           gpu_memory=lambda: mem, single_gpu_identity=lambda: who)


def test_a_memory_request_takes_no_second_memory_query(card, monkeypatch):
    monkeypatch.setattr(_vram_probe.sys, "platform", "win32")

    def inventory():
        raise AssertionError("the inventory queries device memory")
    stub = _loader_stub([_device()])
    stub.native_device_inventory = inventory
    assert _vram_probe._memory_reply(stub) == f"{CARD - 2 * GIB} {CARD}"


@pytest.mark.parametrize("name", ["ROCm0", "CUDA0"])
def test_a_memory_request_of_another_runtime_reads_no_counter(card, monkeypatch, name):
    monkeypatch.setattr(_vram_probe.sys, "platform", "win32")
    card["rows"][0]["dedicated"] = 15 * GIB
    stub = _loader_stub([], who=(name, "0000:2d:00.0"))
    assert _vram_probe._memory_reply(stub) == f"{RAW} {CARD}"


def test_the_daemons_two_replies_are_both_corrected(card, monkeypatch):
    monkeypatch.setattr(_vram_probe.sys, "platform", "win32")
    card["rows"][0]["dedicated"] = 9 * GIB
    stub = _loader_stub([_device()])
    assert _vram_probe._device_inventory(stub)[0]["free"] == CARD - 9 * GIB
    assert _vram_probe._memory_reply(stub) == f"{CARD - 9 * GIB} {CARD}"


def test_the_daemons_memory_reply_says_when_it_could_not_count(card, monkeypatch):
    monkeypatch.setattr(_vram_probe.sys, "platform", "win32")
    card["rows"] = None
    assert _vram_probe._memory_reply(_loader_stub([_device()])) == f"{RAW} {CARD} uncounted"


def test_an_uncounted_reading_is_said_once(monkeypatch, caplog):
    monkeypatch.setattr(_loader, "_uncounted_warned", False)
    replies = iter([f"{RAW} {CARD} uncounted", f"{RAW} {CARD} uncounted", f"{RAW} {CARD}"])
    monkeypatch.setattr(_loader, "_probe_roundtrip", lambda line, parse: parse(next(replies)))
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert [_loader.gpu_memory_isolated() for _ in range(3)] == [(RAW, CARD)] * 3
    assert caplog.text.count("could not be read from Windows") == 1


def test_an_uncounted_inventory_is_said_once(monkeypatch, caplog):
    monkeypatch.setattr(_loader, "_uncounted_warned", False)
    import json
    line = json.dumps([{**_device(), "counted": False}])
    monkeypatch.setattr(_loader, "_probe_roundtrip", lambda req, parse: parse(line))
    with caplog.at_level(logging.WARNING, logger="localm"):
        _loader.gpu_devices_isolated()
        _loader.gpu_devices_isolated()
    assert caplog.text.count("could not be read from Windows") == 1


@pytest.mark.parametrize("released, warns", [
    (4096, False), (_sizing.COMPUTE_RELEASED_WARN_BYTES - 1, False),
    (_sizing.COMPUTE_RELEASED_WARN_BYTES, True), (300 * MIB, True),
])
def test_only_a_release_that_matters_is_warned_about(caplog, released, warns):
    w = GgufWorker(model_path="model.gguf", mmproj_path=None, n_ctx=4096,
                   n_gpu_layers=99, n_ctx_max=None, n_ctx_grow=4096)
    w._llm = SimpleNamespace(compute_buffer_released=lambda: released)
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert w._check_compute_held() == released
    assert ("less than llama.cpp" in caplog.text) is warns
