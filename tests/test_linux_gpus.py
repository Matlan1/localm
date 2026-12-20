# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm.linux_gpus: the Linux drivers' own files, read from made-up trees.

Every tree below follows the layout the kernel documents (amdgpu: Documentation/gpu/amdgpu;
xe and i915: drivers/gpu/drm). The struct and ioctl constants are checked against the
numbers the kernel's own uapi headers give."""

import ctypes
import errno
import pathlib
import struct

import pytest

from localm import linux_gpus
from localm.linux_gpus import Sources

_read_cards = linux_gpus.read_cards   # conftest stubs the module attribute per test

GB = 1024 ** 3


def make_card(root, number, *, vendor, device, driver, address, files=None, runtime="active",
              render=None, gt_files=None, power_files=None):
    """A ``cardN`` entry of a made-up /sys/class/drm. *files* land in ``device/``,
    *gt_files* in ``cardN/gt/gt0/``, *power_files* in ``cardN/power/``."""
    card = root / f"card{number}"
    dev = card / "device"
    (dev / "power").mkdir(parents=True)
    (dev / "uevent").write_text(f"DRIVER={driver}\nPCI_SLOT_NAME={address}\n")
    (dev / "vendor").write_text(f"{vendor:#06x}\n")
    (dev / "device").write_text(f"{device:#06x}\n")
    if runtime is not None:
        (dev / "power" / "runtime_status").write_text(runtime + "\n")
    for name, text in (files or {}).items():
        target = dev / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(text) + "\n")
    for name, text in (gt_files or {}).items():
        target = card / "gt" / "gt0" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(text) + "\n")
    for name, text in (power_files or {}).items():
        target = card / "power" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(text) + "\n")
    if render:
        (dev / "drm" / render).mkdir(parents=True)
    return card


def amd(root, number=0, address="0000:03:00.0", *, total=16 * GB, used=4 * GB, busy=37,
        device=0x7550, runtime="active", **kw):
    files = {"mem_info_vram_total": total, "mem_info_vram_used": used, "mem_busy_percent": 0}
    files.update(kw.pop("extra", {}))
    if busy is not None:
        files["gpu_busy_percent"] = busy
    return make_card(root, number, vendor=0x1002, device=device, driver="amdgpu",
                     address=address, files=files, runtime=runtime, **kw)


def amd_apu(root, number=0, address="0000:0c:00.0", *, vram=512 * 1024 ** 2, vram_used=100 * 1024 ** 2,
            gtt=15 * GB, gtt_used=2 * GB, **kw):
    """An amdgpu card as the kernel lists an APU: a small carve-out, a GTT, no
    ``mem_busy_percent``, a render node."""
    card = amd(root, number, address, total=vram, used=vram_used, render="renderD128", **kw)
    dev = card / "device"
    (dev / "mem_busy_percent").unlink()
    (dev / "mem_info_gtt_total").write_text(f"{gtt}\n")
    (dev / "mem_info_gtt_used").write_text(f"{gtt_used}\n")
    return card


class FakeAmdKernel:
    """Answers AMDGPU_INFO_DEV_INFO with the FUSION flag set or clear."""

    def __init__(self, fusion, error=None):
        self.fusion, self.error, self.calls, self.opened = fusion, error, 0, []

    def open_node(self, path):
        self.opened.append(path)
        return 9

    def close_node(self, fd):
        pass

    def ioctl(self, fd, request, buf):
        self.calls += 1
        if self.error is not None:
            raise self.error
        assert request == 0x40206445
        pointer, size, query = struct.unpack_from("<QII", bytes(buf))
        assert (size, query) == (440, 0x16)
        ctypes.memmove(pointer + 136, struct.pack("<Q", 1 if self.fusion else 0), 8)


def amd_src(drm, kernel, tmp_path):
    return kernel_src(drm, kernel, tmp_path)


@pytest.fixture
def drm(tmp_path):
    root = tmp_path / "drm"
    root.mkdir()
    return root


def src(drm, **kw):
    kw.setdefault("pci_ids", ())
    kw.setdefault("dev_dri", drm.parent / "no-dev-dri")
    return Sources(drm_root=drm, **kw)


# --- AMD -------------------------------------------------------------------

def test_amdgpu_card_gives_total_used_and_load(drm):
    amd(drm)
    [card] = _read_cards(src(drm))
    assert (card.driver, card.address, card.bus) == ("amdgpu", "0000:03:00.0", 3)
    assert (card.total, card.used, card.busy) == (16 * GB, 4 * GB, 37.0)
    assert card.integrated is None            # amdgpu offers no file that proves it


def test_amdgpu_entry_for_list_gpus_is_marked_as_the_drivers_own_numbering(drm):
    amd(drm)
    [entry] = linux_gpus.gpu_entries(_read_cards(src(drm)))
    assert entry["total"] == 16 * GB and entry["free"] == 12 * GB
    assert entry["free_scope"] == "device"
    assert entry["pci_bus_id"] == 3
    assert entry["source"] == "linux-drm" and entry["numbering"] == "driver"
    assert "integrated" not in entry


def test_card_without_load_file_keeps_its_memory_and_says_why_once(drm, caplog):
    amd(drm, busy=None)
    with caplog.at_level("DEBUG", logger="localm"):
        a = _read_cards(src(drm))[0]
        b = _read_cards(src(drm))[0]
    assert a.busy is None and a.total == 16 * GB and b.busy is None
    said = [r for r in caplog.records if "no gpu_busy_percent" in r.getMessage()]
    assert len(said) == 1


@pytest.mark.parametrize("text", ["abc", "250", "-3", "", "12.5"])
def test_garbage_load_is_no_figure_never_a_number(drm, text):
    amd(drm, busy=text)
    assert _read_cards(src(drm))[0].busy is None


@pytest.mark.parametrize("text", ["garbage", "-1", ""])
def test_garbage_total_removes_the_card_from_the_gpu_list(drm, text):
    amd(drm, total=text)
    cards = _read_cards(src(drm))
    assert cards[0].total is None and cards[0].used is None
    assert linux_gpus.gpu_entries(cards) == []


def test_used_above_total_is_clamped_to_the_card(drm):
    amd(drm, total=8 * GB, used=9 * GB)
    assert _read_cards(src(drm))[0].used == 8 * GB


def _refuse_load_file(monkeypatch, err):
    real = pathlib.Path.read_text

    def read_text(self, *a, **k):
        if self.name == "gpu_busy_percent":
            raise PermissionError(err, "refused")
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)


def test_suspended_amd_card_refusing_the_load_file_is_idle(drm, monkeypatch):
    amd(drm, runtime="suspended")
    _refuse_load_file(monkeypatch, errno.EPERM)
    card = _read_cards(src(drm))[0]
    assert card.busy == 0.0 and card.asleep is True
    assert card.total == 16 * GB          # the memory files do not need the card awake


def test_active_amd_card_refusing_the_load_file_has_no_load_figure(drm, monkeypatch):
    amd(drm, runtime="active")
    _refuse_load_file(monkeypatch, errno.EPERM)
    assert _read_cards(src(drm))[0].busy is None


def test_a_file_the_user_may_not_read_is_no_figure_not_idle(drm, monkeypatch):
    amd(drm, runtime="suspended")
    _refuse_load_file(monkeypatch, errno.EACCES)
    assert _read_cards(src(drm))[0].busy is None


def test_integrated_and_discrete_amd_cards_list_the_larger_one_first(drm):
    amd(drm, 0, "0000:03:00.0", total=512 * 1024 ** 2, used=100 * 1024 ** 2, device=0x164E)
    amd(drm, 1, "0000:0c:00.0")
    entries = linux_gpus.gpu_entries(_read_cards(src(drm)))
    assert [e["total"] for e in entries] == [16 * GB, 512 * 1024 ** 2]
    assert [e["index"] for e in entries] == [0, 1]
    assert [e["pci_bus_id"] for e in entries] == [12, 3]


def test_two_cards_load_by_bus_and_the_busiest_is_the_machine_load(drm):
    amd(drm, 0, "0000:03:00.0", busy=10)
    amd(drm, 1, "0000:44:00.0", busy=90)
    cards = _read_cards(src(drm))
    assert linux_gpus.card_loads(cards) == {3: 10.0, 0x44: 90.0}
    assert linux_gpus.whole_machine_load(cards) == 90.0


def test_cards_sharing_a_bus_number_are_not_paired_with_a_bus_number(drm):
    amd(drm, 0, "0000:03:00.0", busy=10)
    amd(drm, 1, "0001:03:00.0", busy=90)
    cards = _read_cards(src(drm))
    assert len(cards) == 2
    assert linux_gpus.unique_bus_cards(cards) == {}
    assert linux_gpus.card_loads(cards) == {}


def test_a_driver_without_vram_or_load_files_is_listed_without_figures(drm, caplog):
    make_card(drm, 0, vendor=0x10DE, device=0x2684, driver="nouveau", address="0000:01:00.0")
    with caplog.at_level("DEBUG", logger="localm"):
        [card] = _read_cards(src(drm))
    assert (card.total, card.used, card.busy) == (None, None, None)
    assert linux_gpus.gpu_entries([card]) == []
    assert any("nouveau" in r.getMessage() for r in caplog.records)


def test_connector_entries_and_missing_or_unreadable_roots_give_no_cards(tmp_path, drm):
    (drm / "card0-HDMI-A-1").mkdir()
    (drm / "version").write_text("x")
    assert _read_cards(src(drm)) == []
    assert _read_cards(src(tmp_path / "no-such-folder")) == []


def test_a_card_without_a_pci_slot_or_ids_is_skipped(drm):
    (drm / "card0" / "device").mkdir(parents=True)
    (drm / "card0" / "device" / "uevent").write_text("DRIVER=vkms\n")
    amd(drm, 1)
    assert [c.address for c in _read_cards(src(drm))] == ["0000:03:00.0"]


# --- names ------------------------------------------------------------------

def test_name_comes_from_pci_ids_and_falls_back_to_the_vendor_and_address(drm, tmp_path):
    ids = tmp_path / "pci.ids"
    ids.write_text("# list\n8086  Intel Corporation\n\t0001  Other\n1002  Advanced Micro Devices, Inc.\n"
                   "\t7550  Navi 44 [Radeon RX 9060 XT]\n\t\t1002 0b0e  subsystem line\n"
                   "\t7551  Next\n10de  NVIDIA Corporation\n\t7550  Not this one\n")
    amd(drm, 0, "0000:03:00.0", device=0x7550)
    amd(drm, 1, "0000:04:00.0", device=0x1234)
    cards = _read_cards(src(drm, pci_ids=(tmp_path / "missing.ids", ids)))
    assert cards[0].name == "AMD Navi 44 [Radeon RX 9060 XT]"
    assert cards[1].name == "AMD GPU 0000:04:00.0"


def test_product_name_file_wins(drm):
    amd(drm)
    (drm / "card0" / "device" / "product_name").write_text("Instinct Board\n")
    assert _read_cards(src(drm))[0].name == "Instinct Board"


# --- Intel ------------------------------------------------------------------

def _xe_answer(regions):
    """A drm_xe_query_mem_regions answer: (class, total, used) per region."""
    out = struct.pack("<II", len(regions), 0)
    for mem_class, total, used in regions:
        out += struct.pack("<HHIQQ", mem_class, 0, 4096, total, used) + bytes(88 - 24)
    return out


def _i915_answer(regions):
    """A drm_i915_query_memory_regions answer: (class, probed, unallocated)."""
    out = struct.pack("<IIII", len(regions), 0, 0, 0)
    for mem_class, probed, unallocated in regions:
        out += struct.pack("<HHIQQ", mem_class, 0, 0, probed, unallocated) + bytes(88 - 24)
    return out


class FakeKernel:
    """Plays the kernel's side of the two-step memory-region queries."""

    def __init__(self, answer, driver):
        self.answer, self.driver, self.calls, self.opened = answer, driver, 0, []

    def open_node(self, path):
        self.opened.append(path)
        return 7

    def close_node(self, fd):
        pass

    def ioctl(self, fd, request, buf):
        self.calls += 1
        if self.driver == "xe":
            assert request == 0xC0286440
            _ext, query, size, data, *_ = struct.unpack("<QIIQQQ", bytes(buf))
            assert query == 1
            if size == 0:
                struct.pack_into("<I", buf, 12, len(self.answer))
            else:
                ctypes.memmove(data, self.answer, len(self.answer))
        else:
            assert request == 0xC0106479
            num, _flags, items = struct.unpack("<IIQ", bytes(buf))
            assert num == 1
            item = (ctypes.c_char * 24).from_address(items)
            query_id, length, _f, data = struct.unpack("<QiIQ", bytes(item))
            assert query_id == 4
            if length == 0:
                struct.pack_into("<i", item, 8, len(self.answer))
            else:
                ctypes.memmove(data, self.answer, len(self.answer))


def intel(root, number=0, address="0000:00:02.0", *, driver="xe", runtime="active",
          files=None, **kw):
    return make_card(root, number, vendor=0x8086, device=0xE20B, driver=driver,
                     address=address, runtime=runtime, render="renderD128", files=files, **kw)


def kernel_src(drm, kernel, tmp_path, caps="0000000000000000"):
    status = tmp_path / "status"
    status.write_text(f"Name:\tx\nCapEff:\t{caps}\n")
    return src(drm, ioctl=kernel.ioctl, open_node=kernel.open_node, close_node=kernel.close_node,
               proc_status=status, dev_dri=pathlib.Path("/dev/dri"))


def test_xe_discrete_card_gives_vram_from_the_memory_region_query(drm, tmp_path):
    intel(drm, address="0000:03:00.0")
    kernel = FakeKernel(_xe_answer([(0, 64 * GB, 5 * GB), (1, 12 * GB, 3 * GB)]), "xe")
    [card] = _read_cards(kernel_src(drm, kernel, tmp_path))
    assert (card.total, card.used, card.integrated) == (12 * GB, 3 * GB, False)
    assert kernel.opened == [pathlib.Path("/dev/dri/renderD128")]


def test_xe_integrated_card_has_no_vram_and_is_named_integrated(drm, tmp_path):
    intel(drm)
    kernel = FakeKernel(_xe_answer([(0, 30 * GB, 1 * GB)]), "xe")
    [card] = _read_cards(kernel_src(drm, kernel, tmp_path))
    assert (card.total, card.used, card.integrated) == (None, None, True)
    assert linux_gpus.gpu_entries([card]) == []


def test_i915_without_perfmon_gives_the_total_only(drm, tmp_path, caplog):
    intel(drm, driver="i915", address="0000:03:00.0")
    kernel = FakeKernel(_i915_answer([(0, 30 * GB, 20 * GB), (1, 8 * GB, 8 * GB)]), "i915")
    with caplog.at_level("DEBUG", logger="localm"):
        [card] = _read_cards(kernel_src(drm, kernel, tmp_path))
    assert (card.total, card.used, card.integrated) == (8 * GB, None, False)
    entry = linux_gpus.gpu_entries([card])[0]
    assert "free" not in entry
    assert any("CAP_PERFMON" in r.getMessage() for r in caplog.records)


def test_i915_with_perfmon_gives_used_vram(drm, tmp_path):
    intel(drm, driver="i915", address="0000:03:00.0")
    kernel = FakeKernel(_i915_answer([(0, 30 * GB, 20 * GB), (1, 8 * GB, 5 * GB)]), "i915")
    caps = f"{1 << 38:016x}"
    [card] = _read_cards(kernel_src(drm, kernel, tmp_path, caps=caps))
    assert (card.total, card.used) == (8 * GB, 3 * GB)


def test_render_node_that_cannot_be_opened_names_the_cause_once(drm, tmp_path, caplog):
    intel(drm)

    def refuse(path):
        raise PermissionError(errno.EACCES, "no")
    s = src(drm, open_node=refuse)
    with caplog.at_level("DEBUG", logger="localm"):
        _read_cards(s)
        card = _read_cards(s)[0]
    assert card.total is None and card.integrated is None
    said = [r for r in caplog.records if "render" in r.getMessage()]
    assert len(said) == 1


def test_a_memory_answer_shorter_than_its_count_is_no_figure(drm, tmp_path):
    intel(drm)
    answer = _xe_answer([(1, 12 * GB, 3 * GB)])
    answer = struct.pack("<II", 5, 0) + answer[8:]
    kernel = FakeKernel(answer, "xe")
    [card] = _read_cards(kernel_src(drm, kernel, tmp_path))
    assert card.total is None and card.integrated is None


def test_a_sleeping_intel_card_is_not_asked_again_and_keeps_its_last_memory(drm, tmp_path):
    intel(drm, address="0000:03:00.0")
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    s = kernel_src(drm, kernel, tmp_path)
    assert _read_cards(s)[0].used == 3 * GB
    calls = kernel.calls
    (drm / "card0" / "device" / "power" / "runtime_status").write_text("suspended\n")
    card = _read_cards(s)[0]
    assert kernel.calls == calls
    assert (card.total, card.used, card.asleep) == (12 * GB, 3 * GB, True)


def test_a_card_never_read_is_woken_once_to_learn_its_memory(drm, tmp_path):
    intel(drm, address="0000:03:00.0", runtime="suspended")
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    s = kernel_src(drm, kernel, tmp_path)
    assert _read_cards(s)[0].total == 12 * GB
    calls = kernel.calls
    _read_cards(s)
    assert kernel.calls == calls


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def xe_residency(card, ms):
    path = card / "device" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{ms}\n")


def test_an_idle_xe_card_stays_idle_when_readers_ask_a_moment_apart(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    s = dataclasses_replace(kernel_src(
        drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path), clock=clock)
    xe_residency(card, 5000)
    _read_cards(s)
    for _ in range(3):
        clock.now += 2.5
        xe_residency(card, int((clock.now - 1000.0) * 1000) + 5000)   # idle all the time
        assert _read_cards(s)[0].busy == 0.0
        clock.now += 0.0004
        xe_residency(card, int((clock.now - 1000.0) * 1000) + 5000)
        assert _read_cards(s)[0].busy == 0.0                          # answered, not recomputed
        _read_cards(s, load=False)
        _read_cards(s, memory=False)


def test_a_busy_xe_card_stays_busy_when_readers_ask_a_moment_apart(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    s = dataclasses_replace(kernel_src(
        drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path), clock=clock)
    xe_residency(card, 5000)
    _read_cards(s)
    clock.now += 2.5
    xe_residency(card, 5000)                          # never idle
    assert _read_cards(s)[0].busy == 100.0
    clock.now += 0.0004
    xe_residency(card, 5000)
    assert _read_cards(s)[0].busy == 100.0


def test_a_reader_that_wants_no_load_leaves_the_baseline_alone(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    s = dataclasses_replace(kernel_src(
        drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path), clock=clock)
    xe_residency(card, 5000)
    _read_cards(s)
    clock.now += 2.0
    xe_residency(card, 5500)
    _read_cards(s, load=False)
    assert _read_cards(s)[0].busy == 75.0             # idle 500 ms of 2000 ms


def test_xe_load_is_the_share_of_the_window_the_gt_was_not_idle(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    s = dataclasses_replace(kernel_src(drm, kernel, tmp_path), clock=clock)
    xe_residency(card, 5000)
    assert _read_cards(s)[0].busy is None            # the first reading is the baseline
    clock.now += 2.0
    xe_residency(card, 5500)                         # idle 500 ms of 2000 ms
    assert _read_cards(s)[0].busy == 75.0
    clock.now += 2.0
    xe_residency(card, 7500)                         # idle the whole window
    assert _read_cards(s)[0].busy == 0.0


def dataclasses_replace(s, **kw):
    import dataclasses
    return dataclasses.replace(s, **kw)


def test_i915_load_reads_the_gt_rc6_counter(drm, tmp_path):
    intel(drm, driver="i915", address="0000:03:00.0", gt_files={"rc6_residency_ms": 100})
    clock = Clock()
    kernel = FakeKernel(_i915_answer([(1, 8 * GB, 8 * GB)]), "i915")
    s = dataclasses_replace(kernel_src(drm, kernel, tmp_path), clock=clock)
    _read_cards(s)
    clock.now += 4.0
    (drm / "card0" / "gt" / "gt0" / "rc6_residency_ms").write_text("3100\n")
    assert _read_cards(s)[0].busy == 25.0


def test_i915_without_the_gt_directory_uses_the_card_power_counter(drm, tmp_path):
    intel(drm, driver="i915", address="0000:03:00.0", power_files={"rc6_residency_ms": 0})
    clock = Clock()
    kernel = FakeKernel(_i915_answer([(1, 8 * GB, 8 * GB)]), "i915")
    s = dataclasses_replace(kernel_src(drm, kernel, tmp_path), clock=clock)
    _read_cards(s)
    clock.now += 1.0
    (drm / "card0" / "power" / "rc6_residency_ms").write_text("1000\n")
    assert _read_cards(s)[0].busy == 0.0


def test_intel_load_counter_going_backwards_or_a_stale_window_is_no_figure(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    s = dataclasses_replace(kernel_src(
        drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path), clock=clock)
    xe_residency(card, 9000)
    _read_cards(s)
    clock.now += 2.0
    xe_residency(card, 100)                          # reset by a power cycle
    assert _read_cards(s)[0].busy is None
    clock.now += 500.0                               # nobody asked for minutes
    xe_residency(card, 200)
    assert _read_cards(s)[0].busy is None


def test_a_sleeping_intel_card_is_idle_and_its_counter_is_not_read(drm, tmp_path, monkeypatch):
    card = intel(drm, address="0000:03:00.0")
    xe_residency(card, 5000)
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    s = kernel_src(drm, kernel, tmp_path)
    _read_cards(s)
    (card / "device" / "power" / "runtime_status").write_text("suspended\n")
    reads = []
    real = linux_gpus._read_uint
    monkeypatch.setattr(linux_gpus, "_read_uint", lambda p: (reads.append(p.name), real(p))[1])
    assert _read_cards(s)[0].busy == 0.0
    assert "idle_residency_ms" not in reads


def test_intel_card_without_a_residency_counter_says_so_once(drm, tmp_path, caplog):
    intel(drm, address="0000:03:00.0")
    s = kernel_src(drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path)
    with caplog.at_level("DEBUG", logger="localm"):
        _read_cards(s)
        assert _read_cards(s)[0].busy is None
    assert len([r for r in caplog.records if "residency" in r.getMessage()]) == 1


# --- NVIDIA without nvidia-smi ----------------------------------------------

class FakeNvmlLib:
    """The functions of libnvidia-ml.so.1 the module calls, as plain functions (a
    ctypes function object takes ``argtypes`` and ``restype`` the same way)."""

    def __init__(self, ok=True):
        self.asked = []

        def init():
            return 0 if ok else 9

        def handle_by_bus(bus_id, ref):
            self.asked.append(bus_id)
            return 0 if bus_id == b"0000:01:00.0" else 3

        def memory(handle, ref):
            ref._obj.total, ref._obj.free, ref._obj.used = 24 * GB, 20 * GB, 4 * GB
            return 0

        def utilisation(handle, ref):
            ref._obj.gpu, ref._obj.memory = 61, 10
            return 0

        def name(handle, buf, size):
            buf.value = b"NVIDIA GeForce RTX 4090"
            return 0

        self.nvmlInit_v2 = init
        self.nvmlDeviceGetHandleByPciBusId_v2 = handle_by_bus
        self.nvmlDeviceGetMemoryInfo = memory
        self.nvmlDeviceGetUtilizationRates = utilisation
        self.nvmlDeviceGetName = name


def nvidia(root, runtime="active"):
    return make_card(root, 0, vendor=0x10DE, device=0x2684, driver="nvidia",
                     address="0000:01:00.0", runtime=runtime)


def test_nvidia_card_without_nvidia_smi_is_read_through_nvml(drm):
    nvidia(drm)
    lib = FakeNvmlLib()
    [card] = _read_cards(src(drm, nvml_loader=lambda: lib))
    assert (card.name, card.total, card.used, card.busy) == (
        "NVIDIA GeForce RTX 4090", 24 * GB, 4 * GB, 61.0)
    assert lib.asked == [b"0000:01:00.0"]


def test_nvidia_card_is_left_to_nvidia_smi_when_nvml_is_not_wanted(drm):
    nvidia(drm)
    lib = FakeNvmlLib()
    [card] = _read_cards(src(drm, nvml_loader=lambda: lib), nvml=False)
    assert (card.total, card.used, card.busy) == (None, None, None)
    assert lib.asked == []


def test_a_sleeping_nvidia_card_keeps_its_last_figures_and_is_not_asked_again(drm):
    nvidia(drm)
    lib = FakeNvmlLib()
    s = src(drm, nvml_loader=lambda: lib)
    assert _read_cards(s)[0].total == 24 * GB
    (drm / "card0" / "device" / "power" / "runtime_status").write_text("suspended\n")
    asked = len(lib.asked)
    [card] = _read_cards(s)
    assert len(lib.asked) == asked
    assert (card.total, card.used, card.busy, card.asleep) == (24 * GB, 4 * GB, 0.0, True)


def test_a_sleeping_nvidia_card_never_read_is_asked_once_to_learn_its_memory(drm):
    nvidia(drm, runtime="suspended")
    lib = FakeNvmlLib()
    s = src(drm, nvml_loader=lambda: lib)
    assert _read_cards(s)[0].total == 24 * GB
    asked = len(lib.asked)
    _read_cards(s)
    assert len(lib.asked) == asked


def test_missing_nvml_library_is_no_figure_and_said_once(drm, caplog):
    nvidia(drm)

    def missing():
        raise OSError("libnvidia-ml.so.1: cannot open shared object file")
    s = src(drm, nvml_loader=missing)
    with caplog.at_level("DEBUG", logger="localm"):
        _read_cards(s)
        assert _read_cards(s)[0].total is None
    assert len([r for r in caplog.records if "NVML" in r.getMessage()]) == 1


def test_nvml_that_fails_to_initialise_is_no_figure(drm):
    nvidia(drm)
    assert _read_cards(src(drm, nvml_loader=lambda: FakeNvmlLib(ok=False)))[0].total is None


def test_nvml_that_does_not_know_the_card_is_no_figure(drm):
    make_card(drm, 0, vendor=0x10DE, device=0x2684, driver="nvidia", address="0000:02:00.0")
    assert _read_cards(src(drm, nvml_loader=lambda: FakeNvmlLib()))[0].total is None


# --- the kernel's own numbers -----------------------------------------------

def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("d") << 8) | (0x40 + nr)


def test_ioctl_numbers_and_struct_sizes_match_the_kernel_headers():
    assert struct.calcsize(linux_gpus._XE_DEVICE_QUERY_FMT) == 40
    assert linux_gpus._XE_DEVICE_QUERY_IOCTL == _iowr(0x00, 40) == 0xC0286440
    assert struct.calcsize(linux_gpus._I915_QUERY_FMT) == 16
    assert linux_gpus._I915_QUERY_IOCTL == _iowr(0x39, 16) == 0xC0106479
    assert struct.calcsize(linux_gpus._I915_ITEM_FMT) == 24
    assert (linux_gpus._XE_REGION_SIZE, linux_gpus._I915_REGION_SIZE) == (88, 88)
    assert (linux_gpus._XE_QUERY_HEADER, linux_gpus._I915_QUERY_HEADER) == (8, 16)


# --- what a caller asks for --------------------------------------------------

def test_memory_false_makes_none_of_the_memory_reads(drm, tmp_path):
    amd(drm, 0, "0000:03:00.0")
    intel(drm, 1, address="0000:04:00.0")
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    cards = _read_cards(kernel_src(drm, kernel, tmp_path), memory=False)
    assert kernel.calls == 0 and kernel.opened == []
    assert all(c.total is None and c.used is None for c in cards)
    assert cards[0].busy == 37.0


def test_load_false_reads_no_load_file_and_no_counter(drm, tmp_path, monkeypatch):
    amd(drm, 0, "0000:03:00.0")
    card = intel(drm, 1, address="0000:04:00.0")
    xe_residency(card, 5000)
    reads = []
    real = pathlib.Path.read_text

    def read_text(self, *a, **k):
        reads.append(self.name)
        return real(self, *a, **k)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    cards = _read_cards(kernel_src(drm, kernel, tmp_path), load=False)
    assert "gpu_busy_percent" not in reads and "idle_residency_ms" not in reads
    assert all(c.busy is None for c in cards)
    assert cards[0].total == 16 * GB


# --- keeping a card with runtime power management asleep ------------------------

def pm(drm_card, control="auto", delay=5000):
    power = drm_card / "device" / "power"
    (power / "control").write_text(control + "\n")
    (power / "autosuspend_delay_ms").write_text(f"{delay}\n")


def test_a_card_with_runtime_pm_is_read_no_more_often_than_its_autosuspend_delay(drm, monkeypatch):
    card = amd(drm, busy=10)
    pm(card)
    clock = Clock()
    s = dataclasses_replace(src(drm), clock=clock)
    busy_file = card / "device" / "gpu_busy_percent"
    assert _read_cards(s)[0].busy == 10.0
    busy_file.write_text("90\n")
    clock.now += 2.0
    assert _read_cards(s)[0].busy == 10.0          # inside 5 s + 1 s: the last figure stands
    clock.now += 4.5
    assert _read_cards(s)[0].busy == 90.0          # past it: read again


def test_a_card_without_runtime_pm_is_read_every_time(drm):
    card = amd(drm, busy=10)
    pm(card, control="on")
    clock = Clock()
    s = dataclasses_replace(src(drm), clock=clock)
    assert _read_cards(s)[0].busy == 10.0
    (card / "device" / "gpu_busy_percent").write_text("90\n")
    clock.now += 0.5
    assert _read_cards(s)[0].busy == 90.0


def test_a_card_that_does_not_state_a_delay_is_throttled_by_the_default(drm):
    card = amd(drm, busy=10)
    (card / "device" / "power" / "control").write_text("auto\n")
    clock = Clock()
    s = dataclasses_replace(src(drm), clock=clock)
    _read_cards(s)
    (card / "device" / "gpu_busy_percent").write_text("90\n")
    clock.now += 5.5
    assert _read_cards(s)[0].busy == 10.0
    clock.now += 1.0
    assert _read_cards(s)[0].busy == 90.0


def test_the_intel_memory_query_is_throttled_too(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    pm(card, delay=10000)
    clock = Clock()
    kernel = FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe")
    s = dataclasses_replace(kernel_src(drm, kernel, tmp_path), clock=clock)
    _read_cards(s)
    calls = kernel.calls
    clock.now += 5.0
    _read_cards(s)
    assert kernel.calls == calls
    clock.now += 7.0
    _read_cards(s)
    assert kernel.calls > calls


# --- every GT of an Intel card ---------------------------------------------------

def test_the_load_of_an_xe_card_is_the_busiest_of_its_gts(drm, tmp_path):
    card = intel(drm, address="0000:03:00.0")
    clock = Clock()
    s = dataclasses_replace(kernel_src(
        drm, FakeKernel(_xe_answer([(1, 12 * GB, 3 * GB)]), "xe"), tmp_path), clock=clock)
    for gt, ms in ((0, 1000), (1, 1000)):
        path = card / "device" / "tile0" / f"gt{gt}" / "gtidle" / "idle_residency_ms"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{ms}\n")
    _read_cards(s)
    clock.now += 2.0
    (card / "device" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms").write_text("3000\n")
    (card / "device" / "tile0" / "gt1" / "gtidle" / "idle_residency_ms").write_text("1500\n")
    assert _read_cards(s)[0].busy == 75.0           # gt0 idle all window, gt1 idle a quarter


# --- NVML that does not answer ------------------------------------------------------

def test_nvml_that_failed_to_load_is_tried_again_after_the_retry_time(drm):
    nvidia(drm)
    clock = Clock()
    outcomes = [OSError("driver not up yet"), FakeNvmlLib()]

    def loader():
        got = outcomes.pop(0)
        if isinstance(got, Exception):
            raise got
        return got
    s = dataclasses_replace(src(drm, nvml_loader=loader), clock=clock)
    assert _read_cards(s)[0].total is None
    clock.now += 10.0
    assert _read_cards(s)[0].total is None          # not yet
    clock.now += 60.0
    assert _read_cards(s)[0].total == 24 * GB


def test_an_nvml_call_that_never_returns_does_not_hold_the_caller(drm, monkeypatch):
    import threading
    nvidia(drm)
    release = threading.Event()
    lib = FakeNvmlLib()
    real = lib.nvmlDeviceGetMemoryInfo

    def stuck(handle, ref):
        release.wait(30)
        return real(handle, ref)
    lib.nvmlDeviceGetMemoryInfo = stuck
    monkeypatch.setattr(linux_gpus, "_NVML_CALL_TIMEOUT_S", 0.3)
    clock = Clock()
    s = dataclasses_replace(src(drm, nvml_loader=lambda: lib), clock=clock)
    started = __import__("time").monotonic()
    try:
        assert _read_cards(s)[0].total is None
        assert __import__("time").monotonic() - started < 5.0
        asked = len(lib.asked)
        assert _read_cards(s)[0].total is None
        assert len(lib.asked) == asked               # left alone until the wedge time passes
    finally:
        release.set()


# --- AMD APU ---------------------------------------------------------------------

def test_an_amd_apu_is_integrated_and_counts_its_carve_out_plus_gtt(drm, tmp_path):
    amd_apu(drm)
    kernel = FakeAmdKernel(True)
    [card] = _read_cards(amd_src(drm, kernel, tmp_path))
    assert card.integrated is True
    assert card.total == 512 * 1024 ** 2 + 15 * GB
    assert card.used == 100 * 1024 ** 2 + 2 * GB


def test_an_amd_discrete_card_keeps_only_its_vram(drm, tmp_path):
    amd(drm, render="renderD128", extra={"mem_info_gtt_total": 30 * GB, "mem_info_gtt_used": GB})
    [card] = _read_cards(amd_src(drm, FakeAmdKernel(False), tmp_path))
    assert (card.integrated, card.total, card.used) == (False, 16 * GB, 4 * GB)


def test_the_apu_flag_is_asked_once_per_card(drm, tmp_path):
    amd_apu(drm)
    kernel = FakeAmdKernel(True)
    s = amd_src(drm, kernel, tmp_path)
    for _ in range(3):
        _read_cards(s)
    assert kernel.calls == 1


def test_an_apu_that_cannot_be_asked_and_hides_mem_busy_percent_has_no_memory_figure(
        drm, tmp_path, caplog):
    amd_apu(drm)
    kernel = FakeAmdKernel(True, error=PermissionError(13, "denied"))
    with caplog.at_level("DEBUG", logger="localm"):
        [card] = _read_cards(amd_src(drm, kernel, tmp_path))
        _read_cards(amd_src(drm, kernel, tmp_path))
    assert (card.total, card.used, card.integrated) == (None, None, None)
    assert len([r for r in caplog.records if "may be an APU" in r.getMessage()]) == 1


def test_a_card_that_cannot_be_asked_but_has_mem_busy_percent_is_taken_as_discrete(drm, tmp_path):
    amd(drm, render="renderD128")
    kernel = FakeAmdKernel(False, error=OSError(5, "io"))
    [card] = _read_cards(amd_src(drm, kernel, tmp_path))
    assert (card.total, card.used, card.integrated) == (16 * GB, 4 * GB, None)


def test_an_amd_card_without_a_render_node_is_judged_by_mem_busy_percent(drm):
    amd_apu(drm).joinpath("device", "drm").rename(drm / "gone")
    [card] = _read_cards(src(drm))
    assert card.total is None
    amd(drm, 1, "0000:04:00.0")
    cards = _read_cards(src(drm))
    assert [c.total for c in cards] == [None, 16 * GB]


def test_an_apu_without_a_gtt_file_has_no_memory_figure(drm, tmp_path):
    card = amd_apu(drm)
    (card / "device" / "mem_info_gtt_total").unlink()
    [read] = _read_cards(amd_src(drm, FakeAmdKernel(True), tmp_path))
    assert (read.total, read.integrated) == (None, True)


def test_an_apu_beside_a_discrete_card_comes_after_it_whatever_its_size(drm, tmp_path):
    amd_apu(drm, 0, "0000:0c:00.0", gtt=60 * GB)
    amd(drm, 1, "0000:03:00.0", render="renderD129")

    class Both(FakeAmdKernel):
        def ioctl(self, fd, request, buf):
            self.fusion = fd == 9
            return super().ioctl(fd, request, buf)
    kernel = Both(True)

    s = amd_src(drm, kernel, tmp_path)
    s = dataclasses_replace(s, open_node=lambda path: 9 if str(path).endswith("renderD128") else 10)
    entries = linux_gpus.gpu_entries(_read_cards(s))
    assert [e["total"] for e in entries] == [16 * GB, 512 * 1024 ** 2 + 60 * GB]
    assert [e["integrated"] for e in entries] == [False, True]
