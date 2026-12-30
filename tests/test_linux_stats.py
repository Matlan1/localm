# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Linux status-bar figures end to end: list_gpus, the meter and CPU/RAM read from
made-up driver trees, with torch missing, built for another vendor or not answering."""

import sys
import time
from unittest.mock import MagicMock

import pytest

from localm import discover, linux_gpus, sysstats, sysprog
from tests.test_linux_gpus import GB, Sources, amd, amd_apu, intel, make_card

_REAL_READ_CARDS = linux_gpus.read_cards       # conftest stubs the module attribute per test
_REAL_QUICK_VRAM = sysstats._quick_vram


@pytest.fixture
def drm(tmp_path):
    root = tmp_path / "drm"
    root.mkdir()
    return root


@pytest.fixture
def linux(monkeypatch, drm):
    """A Linux box: sys.platform, no nvidia-smi, torch never answers, and the made-up
    tree *drm* as /sys/class/drm."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sysprog, "find", lambda name: None)
    import subprocess
    monkeypatch.setattr(subprocess, "Popen", MagicMock(side_effect=FileNotFoundError("no smi")))
    monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=FileNotFoundError("no smi")))
    monkeypatch.setattr(discover, "_torch_is_resident", lambda: False)
    monkeypatch.setattr(discover, "_torch_gpus_isolated_once", lambda: [])
    from localm import gpu_usage
    monkeypatch.setattr(gpu_usage, "amd_whole_gpu_activity", lambda: None)
    monkeypatch.setattr(gpu_usage, "adapter_utilisation", lambda: {})
    reads = []

    def read_cards(src=None, **kw):
        reads.append(kw.get("nvml", True))
        return _REAL_READ_CARDS(
            Sources(drm_root=drm, pci_ids=(), dev_dri=drm.parent / "no-dev-dri"), **kw)
    monkeypatch.setattr(linux_gpus, "read_cards", read_cards)
    discover._reset_gpu_probe_cache()
    sysstats._reset_vram_probe_cache()
    for name, value in (("_gpu_util_last", None), ("_gpu_util_last_at", None),
                        ("_gpu_util_good_at", None), ("_gpu_util_inflight", False),
                        ("_gpu_busy_by_bus", {}), ("_gpu_util_drop_told", False)):
        monkeypatch.setattr(sysstats, name, value)
    return reads


# --- list_gpus / vram_info -----------------------------------------------------

def test_amd_card_is_listed_when_torch_does_not_answer(linux, drm):
    amd(drm)
    gpus, status = discover.list_gpus(return_status=True)
    assert status == discover.GPU_PROBE_OK
    assert [(g["total"], g["free"], g["source"], g["numbering"]) for g in gpus] == [
        (16 * GB, 12 * GB, "linux-drm", "driver")]
    assert linux == [True]        # nvidia-smi is absent, so NVIDIA cards would go through NVML


def test_vram_info_has_total_and_free_of_the_card_without_torch(linux, drm):
    amd(drm)
    info, status = discover.vram_info(return_status=True)
    assert status == discover.GPU_PROBE_OK
    assert info == {"total": 16 * GB, "free": 12 * GB, "free_scope": discover.FREE_SCOPE_DEVICE}


def test_a_torch_that_timed_out_still_leaves_the_card_listed_and_conclusive(linux, drm, monkeypatch):
    amd(drm)
    monkeypatch.setattr(discover, "_isolated_torch_unavailable", True)
    gpus, status = discover.list_gpus(return_status=True)
    assert gpus and status == discover.GPU_PROBE_OK


def test_torch_for_another_vendor_that_sees_no_device_leaves_the_card_listed(linux, drm):
    amd(drm)          # an NVIDIA build of torch on an AMD card enumerates nothing
    gpus = discover.list_gpus()
    assert [g["source"] for g in gpus] == ["linux-drm"]


def test_torch_answering_is_used_and_the_driver_files_are_not_read(linux, drm, monkeypatch):
    amd(drm)
    torch_entry = {"index": 0, "name": "AMD Radeon", "total": 16 * GB, "free": 1 * GB,
                   "free_scope": discover.FREE_SCOPE_DEVICE, "pci_bus_id": 3}
    monkeypatch.setattr(discover, "_torch_gpus_isolated_once", lambda: [dict(torch_entry)])
    monkeypatch.setattr(discover, "_apply_device_global_free", lambda out: None)
    assert discover.list_gpus() == [torch_entry]
    assert linux == []


def test_nvidia_smi_answering_is_used_and_the_driver_files_are_not_read(linux, drm, monkeypatch):
    amd(drm)
    import subprocess
    proc = MagicMock()
    proc.communicate.return_value = ("0, RTX 4090, 24564, 20000, 00000000:01:00.0\n", "")
    proc.returncode = 0
    monkeypatch.setattr(subprocess, "Popen", MagicMock(return_value=proc))
    monkeypatch.setattr(sysprog, "find", lambda name: "/usr/bin/nvidia-smi")
    gpus = discover.list_gpus()
    assert [g["source"] for g in gpus] == ["nvidia-smi"]
    assert linux == []


def test_nothing_is_read_off_linux(linux, drm, monkeypatch):
    amd(drm)
    monkeypatch.setattr(sys, "platform", "win32")
    assert discover._linux_driver_gpus() == []
    assert linux == []


def test_unreadable_driver_files_list_nothing_and_do_not_raise(linux, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("sysfs went away")
    monkeypatch.setattr(linux_gpus, "read_cards", boom)
    assert discover._linux_driver_gpus() == []


def test_a_card_from_the_driver_files_is_never_a_torch_device_number(linux, drm):
    amd(drm)
    [gpu] = discover.list_gpus()
    assert discover._own_numbering(gpu)
    assert discover._torch_split_slots([gpu], [gpu]) == (
        None, "the GPU readings came from nvidia-smi or the Linux drivers' files, "
              "whose numbering is their own")
    assert "drivers' own files" in discover._own_numbering_text([gpu])
    assert "nvidia-smi numbers" in discover._own_numbering_text(
        [{"numbering": discover.GPU_NUMBERING_NVIDIA_SMI}])


# --- numbers a user configured never name a card of the driver files --------------

def _two_cards(drm):
    amd(drm, 0, "0000:03:00.0", total=8 * GB, used=1 * GB, busy=10)
    amd(drm, 1, "0000:0c:00.0", total=16 * GB, used=4 * GB, busy=20)
    return discover.list_gpus()


def test_configured_device_numbers_are_passed_through_not_checked_against_driver_cards(
        linux, drm, caplog):
    gpus = _two_cards(drm)
    with caplog.at_level("WARNING", logger="localm"):
        assert discover.resolve_main_gpu_index(5, gpus=gpus) == 5
        assert discover.single_gpu_index([4], gpus=gpus) == 4
        assert [i for i, _ in discover.resolve_gpu_split([0, 6], gpus=gpus)] == [0, 6]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_without_a_saved_choice_the_meter_card_is_the_largest(linux, drm):
    gpus = _two_cards(drm)
    assert discover._vram_info_from(gpus, discover.GPU_PROBE_OK, {})["total"] == 16 * GB
    assert discover.load_gpu_entry(gpus, {})["total"] == 16 * GB


def test_with_a_saved_choice_a_driver_numbered_reading_gives_no_total(linux, drm):
    gpus = _two_cards(drm)
    for cfg in ({"main_gpu_index": 1}, {"gpu_split_indices": [1]}, {"gpu_split_indices": [0, 1]}):
        assert discover._vram_info_from(gpus, discover.GPU_PROBE_OK, cfg) == {}
        assert discover.load_gpu_entry(gpus, cfg) is None


def test_one_driver_card_is_the_load_card_whatever_is_saved(linux, drm):
    amd(drm, 0, "0000:03:00.0")
    gpus = discover.list_gpus()
    assert len(gpus) == 1
    for cfg in ({"main_gpu_index": 0}, {"main_gpu_index": 3}, {"gpu_split_indices": [1]}):
        assert discover.load_gpu_entry(gpus, cfg)["total"] == 16 * GB
        assert discover._vram_info_from(gpus, discover.GPU_PROBE_OK, cfg)["total"] == 16 * GB


def test_the_meter_still_shows_the_cards_when_a_saved_choice_cannot_be_matched(
        linux, drm, monkeypatch):
    _driver_reading(monkeypatch, drm)
    vram = sysstats._compute_vram()["vram"]
    assert vram["total"] == 16 * GB
    assert [d["total"] for d in vram["devices"]] == [16 * GB, 8 * GB]


def test_a_reading_numbered_by_torch_is_still_matched_by_its_number(linux):
    torch_numbered = [{"index": 0, "total": 8 * GB, "numbering": "torch"},
                      {"index": 1, "total": 16 * GB, "numbering": "torch"}]
    assert discover.load_gpu_entry(torch_numbered, {"main_gpu_index": 1})["total"] == 16 * GB
    assert discover.load_gpu_entry(torch_numbered, {})["total"] == 8 * GB


def test_a_configured_split_is_not_summed_over_cards_it_cannot_name(linux, drm, monkeypatch):
    cfg = {"gpu_split_indices": [0, 1]}
    _driver_reading(monkeypatch, drm, cfg)
    assert "total" not in discover.vram_capacity(cfg)
    assert discover.vram_capacity(cfg, combined_only=True) == {}


# --- a saved number comes back unchanged for callers that use it as a device ----------

def test_a_saved_number_is_not_replaced_when_the_reading_is_numbered_by_the_driver(linux, drm):
    gpus = _two_cards(drm)
    assert discover.resolve_load_gpu_index({"main_gpu_index": 1}, gpus=gpus, quiet=True) == 1
    assert discover.resolve_load_gpu_index({"gpu_split_indices": [1]}, gpus=gpus, quiet=True) == 1
    assert discover.resolve_load_gpu_index({}, gpus=gpus, quiet=True) == 0


def test_the_lone_discrete_card_step_is_skipped_for_a_driver_numbered_reading(
        linux, drm, monkeypatch):
    amd_apu(drm, 0, "0000:0c:00.0")
    amd(drm, 1, "0000:03:00.0")
    monkeypatch.setitem(linux_gpus._apu_cache, "0000:0c:00.0", True)
    monkeypatch.setitem(linux_gpus._apu_cache, "0000:03:00.0", False)
    gpus = discover.list_gpus()
    assert gpus[0]["integrated"] is False
    monkeypatch.setattr(discover, "_lone_discrete_gpu_index", lambda g: 5)
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    assert discover.resolve_load_gpu_index({}, gpus=gpus, quiet=True) == 0
    torch_numbered = [{"index": 0, "total": GB, "numbering": "torch"}]
    assert discover.resolve_load_gpu_index({}, gpus=torch_numbered, quiet=True) == 5


def _driver_reading(monkeypatch, drm, cfg=None):
    gpus = _two_cards(drm)
    monkeypatch.setattr(discover, "last_gpu_reading", lambda: gpus)
    from localm import config
    saved = {"main_gpu_index": 1} if cfg is None else cfg
    monkeypatch.setattr(config, "load_config", lambda *a, **k: dict(saved))
    return gpus


def test_the_server_reads_the_saved_main_gpu_number_not_a_driver_number(
        linux, drm, monkeypatch):
    from localm.inference import http_server
    _driver_reading(monkeypatch, drm)
    assert http_server._current_gpu_index() == 1


def test_the_load_total_is_not_the_total_of_another_card(linux, drm, monkeypatch):
    gpus = _driver_reading(monkeypatch, drm)
    assert discover.load_gpu_total(gpus) is None
    assert discover.load_gpu_total(gpus, {}) == 16 * GB


def test_the_gguf_load_takes_its_device_total_from_load_gpu_total():
    import ast
    import inspect
    from localm.inference.backends import gguf
    tree = ast.parse(inspect.getsource(gguf))
    called = [n.func.id for n in ast.walk(tree)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert "load_gpu_total_of" in called
    assert "load_index" not in names


def test_the_torch_read_asks_for_the_saved_card(linux, drm, monkeypatch):
    import types
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    _driver_reading(monkeypatch, drm, {"gpu_split_indices": [1]})
    asked = []
    cuda = types.SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 2,
        mem_get_info=lambda idx: asked.append(idx) or (1 * GB, 8 * GB))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, version=None))
    assert VramSizingMixin._torch_free_total_uncapped() == (1 * GB, 8 * GB)
    assert asked == [1]


def test_another_instance_on_the_saved_card_is_named(linux, drm, monkeypatch):
    import types
    from localm import vram
    _driver_reading(monkeypatch, drm)
    job = types.SimpleNamespace(push=lambda *a: None, cancel_requested=False)
    peers = [{"model": "m", "port": 1, "gpu_index": 1}]
    named = vram.note_other_vram_holders(
        job, {"backend": "native", "vram_estimate_bytes": 4 * GB}, "image",
        read_reading=lambda: (GB, True, discover.FREE_SCOPE_DEVICE), list_peers=lambda: peers)
    assert named == peers


def test_the_holder_hint_looks_for_the_saved_card(linux, drm, monkeypatch):
    import types
    from localm import gpu_registry, vram
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    _driver_reading(monkeypatch, drm)
    monkeypatch.setattr(vram, "loaded_native_media_runtimes", lambda: [])
    monkeypatch.setattr(gpu_registry, "list_gpu_peers",
                        lambda: [{"model": "m", "port": 7, "gpu_index": 1}])
    monkeypatch.setattr(gpu_registry, "own_status", lambda: None)
    assert "port 7" in VramSizingMixin._vram_holder_hint(types.SimpleNamespace())


def test_media_never_gets_a_driver_card_number_as_a_torch_device(linux, drm):
    gpus = _two_cards(drm)
    assert discover.resolve_preferred_device({"main_gpu_index": 1}, gpus=gpus) is None
    assert discover.resolve_preferred_device({"gpu_split_indices": [0, 1]}, gpus=gpus) is None
    assert discover.visible_device_order({"main_gpu_index": 1}, gpus=gpus) is None


def test_the_kobold_pci_order_is_not_taken_from_driver_numbers(linux, drm):
    from localm.media.koboldcpp import server
    gpus = _two_cards(drm)
    assert server.pci_order_index(1, gpus) is None
    torch_numbered = [{"index": 0, "pci_bus_id": 12}, {"index": 1, "pci_bus_id": 3}]
    assert server.pci_order_index(0, torch_numbered) == 1


# --- AMD built-in graphics ---------------------------------------------------------

def _is_apu(monkeypatch, *addresses, apu=True):
    for address in addresses:
        monkeypatch.setitem(linux_gpus._apu_cache, address, apu)


def test_a_laptop_with_a_small_carve_out_is_not_badged_too_big(linux, drm, monkeypatch):
    amd_apu(drm, 0, "0000:0c:00.0", vram=512 * 1024 ** 2, gtt=15 * GB)
    _is_apu(monkeypatch, "0000:0c:00.0")
    info = discover.vram_capacity({})
    assert info["total"] == 512 * 1024 ** 2 + 15 * GB
    for size in (1 * GB, 2 * GB, 5 * GB):
        assert discover.fit_label(size, info["total"]) == "fits"


def test_the_discrete_card_beside_a_built_in_chip_is_the_meter_and_the_capacity(
        linux, drm, monkeypatch):
    amd_apu(drm, 0, "0000:0c:00.0", gtt=60 * GB)
    amd(drm, 1, "0000:03:00.0", total=16 * GB, used=4 * GB)
    _is_apu(monkeypatch, "0000:0c:00.0")
    _is_apu(monkeypatch, "0000:03:00.0", apu=False)
    gpus = discover.list_gpus()
    assert [g["total"] for g in gpus] == [16 * GB, 512 * 1024 ** 2 + 60 * GB]
    assert discover.vram_capacity({})["total"] == 16 * GB
    assert discover.resolve_load_gpu_index({}, gpus=gpus, quiet=True) == 0
    quick = sysstats._quick_vram_linux()
    assert quick["total"] == 16 * GB


def test_two_discrete_cards_beside_a_built_in_chip_do_not_add_the_chip(linux, drm, monkeypatch):
    amd_apu(drm, 0, "0000:0c:00.0", gtt=60 * GB)
    amd(drm, 1, "0000:03:00.0", total=16 * GB, used=1 * GB)
    amd(drm, 2, "0000:04:00.0", total=8 * GB, used=1 * GB)
    _is_apu(monkeypatch, "0000:0c:00.0")
    _is_apu(monkeypatch, "0000:03:00.0", "0000:04:00.0", apu=False)
    assert discover.vram_capacity({})["total"] == 24 * GB


def test_a_built_in_chip_whose_kind_cannot_be_read_gives_no_capacity_not_the_carve_out(
        linux, drm):
    amd_apu(drm, 0, "0000:0c:00.0", vram=512 * 1024 ** 2)
    assert discover.list_gpus() == []
    assert discover.fit_label(2 * GB, (discover.vram_capacity({}) or {}).get("total")) == ""


# --- fresh readings of a kept device list ------------------------------------

def test_a_kept_torch_list_is_refreshed_from_the_driver_files_by_bus(linux, drm):
    amd(drm, used=6 * GB)
    kept = [{"index": 0, "name": "torch name", "total": 16 * GB, "free": 1 * GB,
             "free_scope": discover.FREE_SCOPE_DEVICE, "pci_bus_id": 3}]
    fresh = discover.fresh_device_readings(kept, nvidia_smi=lambda: {})
    assert fresh[0]["free"] == 10 * GB and fresh[0]["name"] == "torch name"


def test_two_cards_on_one_bus_number_are_not_guessed(linux, drm):
    amd(drm, 0, "0000:03:00.0")
    amd(drm, 1, "0001:03:00.0")
    kept = [{"index": 0, "total": 16 * GB, "free": 1 * GB, "pci_bus_id": 3}]
    assert discover.fresh_device_readings(kept, nvidia_smi=lambda: {}) is None


def test_a_card_whose_driver_gives_no_used_figure_is_not_refreshed(linux, drm):
    intel_card = intel(drm, driver="i915", address="0000:03:00.0")   # no render node data: no used
    assert intel_card.exists()
    kept = [{"index": 0, "total": 8 * GB, "free": 1 * GB, "pci_bus_id": 3}]
    assert discover.fresh_device_readings(kept, nvidia_smi=lambda: {}) is None


# --- the meter ---------------------------------------------------------------

def _wait(pred, seconds=5.0):
    end = time.monotonic() + seconds
    while not pred() and time.monotonic() < end:
        time.sleep(0.01)


def test_the_first_vram_reading_comes_from_the_driver_files(linux, drm, monkeypatch):
    amd(drm, used=4 * GB)
    monkeypatch.setattr(sysstats, "_quick_vram", _REAL_QUICK_VRAM)
    assert sysstats._quick_vram() == {"total": 16 * GB, "used": 4 * GB, "percent": 25.0}


def test_the_meter_has_total_used_and_percent_without_torch(linux, drm, monkeypatch):
    amd(drm, used=4 * GB)
    monkeypatch.setattr(sysstats, "_quick_vram", _REAL_QUICK_VRAM)
    sysstats._vram()
    _wait(lambda: sysstats._vram_last is not None)
    sysstats._join_vram_probes()
    assert sysstats._vram() == {"vram": {"total": 16 * GB, "used": 4 * GB, "percent": 25.0}}


def test_the_meter_follows_the_card_after_the_first_reading_without_asking_torch_again(
        linux, drm, monkeypatch):
    amd(drm, used=4 * GB)
    asked = []
    monkeypatch.setattr(discover, "_torch_gpus_isolated_once", lambda: asked.append(1) or [])
    monkeypatch.setattr(sysstats, "_VRAM_REFRESH_INTERVAL_S", 0.0)
    sysstats._vram()
    _wait(lambda: sysstats._vram_last is not None)
    sysstats._join_vram_probes()
    first = len(asked)
    (drm / "card0" / "device" / "mem_info_vram_used").write_text(f"{8 * GB}\n")
    for _ in range(3):
        sysstats._vram()
        sysstats._join_vram_probes()
    assert sysstats._vram()["vram"]["used"] == 8 * GB
    assert len(asked) == first


def test_first_reading_of_an_intel_card_without_vram_is_none(linux, drm):
    intel(drm)
    assert _REAL_QUICK_VRAM() == {}


# --- GPU load ------------------------------------------------------------------

def _probe_load():
    sysstats._gpu_util_inflight = True
    sysstats._gpu_util_probe()


def test_gpu_load_comes_from_the_driver_files_when_nvidia_smi_is_absent(linux, drm):
    amd(drm, busy=42)
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 42.0}}


def test_two_cards_give_each_its_own_load_in_the_vram_rows(linux, drm, monkeypatch):
    amd(drm, 0, "0000:03:00.0", busy=10)
    amd(drm, 1, "0000:44:00.0", busy=90, total=8 * GB, used=1 * GB)
    _probe_load()
    devices = [
        {"index": 0, "name": "a", "total": 16 * GB, "free": 12 * GB, "pci_bus_id": 3,
         "free_scope": discover.FREE_SCOPE_DEVICE},
        {"index": 1, "name": "b", "total": 8 * GB, "free": 7 * GB, "pci_bus_id": 0x44,
         "free_scope": discover.FREE_SCOPE_DEVICE},
    ]
    shaped = sysstats._shape_vram({"total": 24 * GB, "free": 19 * GB,
                                   "free_scope": discover.FREE_SCOPE_DEVICE},
                                  discover.GPU_PROBE_OK, devices)
    assert [d.get("gpu_percent") for d in shaped["vram"]["devices"]] == [10.0, 90.0]
    assert sysstats._gpu_util() == {"gpu": {"percent": 90.0}}


def test_a_card_that_stays_silent_keeps_its_load_for_the_hold_then_loses_it(linux, drm, monkeypatch):
    amd(drm, busy=42)
    _probe_load()
    (drm / "card0" / "device" / "gpu_busy_percent").write_text("garbage\n")
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 42.0}}
    monkeypatch.setattr(sysstats, "_gpu_util_good_at",
                        time.monotonic() - sysstats._GPU_UTIL_HOLD_S - 1)
    assert sysstats._gpu_util() == {}
    assert sysstats.cached_stats().get("gpu") is None


def test_the_hold_does_not_change_windows(linux, drm, monkeypatch):
    amd(drm, busy=42)
    _probe_load()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sysstats, "_gpu_util_good_at", time.monotonic() - 10_000)
    assert sysstats._gpu_util_current() == 42.0


def test_nvidia_smi_load_still_wins_over_graphics_inside_the_processor(linux, drm, monkeypatch):
    amd_apu(drm, busy=42)
    import subprocess
    done = MagicMock(returncode=0, stdout="17\n")
    monkeypatch.setattr(subprocess, "run", MagicMock(return_value=done))
    monkeypatch.setattr(sysprog, "require", lambda name: "/usr/bin/nvidia-smi")
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 17.0}}


def test_per_card_loads_are_read_even_where_nvidia_smi_answers(linux, drm, monkeypatch):
    amd(drm, 0, "0000:03:00.0", busy=63)
    import subprocess
    done = MagicMock(returncode=0, stdout="17\n")
    monkeypatch.setattr(subprocess, "run", MagicMock(return_value=done))
    monkeypatch.setattr(sysprog, "require", lambda name: "/usr/bin/nvidia-smi")
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 63.0}}, "the busiest card"
    assert sysstats._card_load(3) == 63.0


def test_the_first_reading_waits_for_the_full_probe_when_an_nvidia_card_cannot_be_read(
        linux, drm, monkeypatch):
    amd(drm, 0, "0000:03:00.0")
    make_card(drm, 1, vendor=0x10DE, device=0x2684, driver="nvidia", address="0000:01:00.0")
    monkeypatch.setattr(sysprog, "find", lambda name: "/usr/bin/nvidia-smi")
    assert sysstats._quick_vram_linux() == {}
    monkeypatch.setattr(sysprog, "find", lambda name: None)
    assert sysstats._quick_vram_linux() == {}      # NVML has no library here either


# --- a reading that fails once ---------------------------------------------------

def test_held_vram_stands_for_the_hold_then_is_dropped_and_says_so_once(monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")
    previous = {"vram": {"total": 16 * GB, "used": 4 * GB, "percent": 25.0}}
    now = time.monotonic()
    assert sysstats._held_vram(previous, now - 5, {}) is previous
    assert sysstats._held_vram(previous, now - 5, {"vram": {"total": 8 * GB}}) is None
    assert sysstats._held_vram(None, now - 5, {}) is None
    with caplog.at_level("DEBUG", logger="localm"):
        assert sysstats._held_vram(previous, now - sysstats._VRAM_HOLD_S - 5, {}) is None
    assert any("drops its figure" in r.getMessage() for r in caplog.records)


def test_held_vram_is_off_on_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    previous = {"vram": {"total": 16 * GB}}
    assert sysstats._held_vram(previous, time.monotonic(), {}) is None


def test_one_probe_that_finds_nothing_does_not_blank_the_meter(linux, drm, monkeypatch):
    amd(drm, used=4 * GB)
    monkeypatch.setattr(sysstats, "_VRAM_REFRESH_INTERVAL_S", 0.0)
    sysstats._vram()
    _wait(lambda: sysstats._vram_last is not None)
    sysstats._join_vram_probes()
    good = sysstats._vram()
    assert good["vram"]["total"] == 16 * GB
    monkeypatch.setattr(sysstats, "_refresh_vram", lambda: ({}, discover.GPU_PROBE_OK))
    sysstats._vram()
    sysstats._join_vram_probes()
    assert sysstats._vram() == good


# --- CPU and RAM -------------------------------------------------------------------

_STAT = ("cpu  {user} 0 {system} {idle} 0 0 0 0 0 0\ncpu0 1 1 1 1 0 0 0 0 0 0\nintr 5\n")
_MEMINFO = "MemTotal:       16000000 kB\nMemFree:  1000 kB\nMemAvailable:    4000000 kB\n"


@pytest.fixture
def no_psutil(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "psutil", None)
    stat = tmp_path / "stat"
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(_MEMINFO)
    monkeypatch.setattr(sysstats, "_PROC_STAT", stat)
    monkeypatch.setattr(sysstats, "_PROC_MEMINFO", meminfo)
    monkeypatch.setattr(sysstats, "_cgroup_memory", lambda root, proc: (None, None))
    monkeypatch.setattr(sysstats, "_cpu_meter", sysstats._CpuMeter())
    monkeypatch.setattr(sysstats.os, "sysconf", lambda name: 100, raising=False)
    stat.write_text(_STAT.format(user=1000, system=500, idle=8500))
    return stat


def test_cpu_and_ram_show_on_a_linux_install_without_psutil(no_psutil):
    assert "cpu" not in sysstats._cpu_ram()                # the first poll is the baseline
    time.sleep(0.15)
    no_psutil.write_text(_STAT.format(user=1100, system=500, idle=8600))
    out = sysstats._cpu_ram()
    assert out["cpu"] == {"percent": 50.0}                 # 100 busy of 200 ticks
    assert out["ram"] == {"used": 12_000_000 * 1024, "total": 16_000_000 * 1024, "percent": 75.0}


def test_garbage_proc_stat_leaves_cpu_out_and_keeps_ram(no_psutil, caplog):
    no_psutil.write_text("cpu  a b c\n")
    with caplog.at_level("DEBUG", logger="localm"):
        out = sysstats._cpu_ram()
    assert "cpu" not in out and out["ram"]["percent"] == 75.0
    assert any("/proc/stat" in r.getMessage() for r in caplog.records)


def test_a_container_memory_limit_is_what_the_ram_figure_shows(no_psutil, monkeypatch):
    monkeypatch.setattr(sysstats, "_cgroup_memory", lambda root, proc: (2 * GB, 1 * GB))
    out = sysstats._cpu_ram()
    assert out["ram"] == {"used": 1 * GB, "total": 2 * GB, "percent": 50.0}


def test_proc_stat_parser(tmp_path):
    path = tmp_path / "stat"
    path.write_text("cpu  100 20 30 400 5 6 7 8 9 10\n")
    t = sysstats._proc_stat_times(path, tick=100.0)
    assert (t.user, t.nice, t.system, t.idle, t.iowait, t.guest_nice) == (1.0, 0.2, 0.3, 4.0, 0.05, 0.1)
    assert sysstats._proc_stat_times(tmp_path / "missing", tick=100.0) is None
    path.write_text("nothing here\n")
    assert sysstats._proc_stat_times(path, tick=100.0) is None
    path.write_text("cpu  1 2\n")
    assert sysstats._proc_stat_times(path, tick=100.0) is None
