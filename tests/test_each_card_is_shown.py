# SPDX-License-Identifier: AGPL-3.0-or-later
"""On a computer with several graphics cards every figure and name belongs to its own card."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from localm import discover, linux_gpus, sysprog, sysstats
from localm.inference import http_server as hs
from tests.test_linux_gpus import GB, amd, amd_apu
from tests.test_linux_stats import _probe_load, drm, linux  # noqa: F401

SMI = "00000000:41:00.0, 3\n00000000:42:00.0, 80\n00000000:43:00.0, [N/A]\n"


def _smi_says(monkeypatch, text):
    monkeypatch.setattr(sysprog, "find", lambda name: name)
    monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, text, ""))


def _nvidia(card, **more):
    return {"index": card, "name": "RTX A4000", "total": 16 * GB, "free": 15 * GB, "pci_bus_id": 0x41 + card,
            "free_scope": discover.FREE_SCOPE_DEVICE, **more}


def _rows(*cards):
    shaped = sysstats._shape_vram({"total": 32 * GB, "free": 30 * GB, "free_scope": discover.FREE_SCOPE_DEVICE},
                                  discover.GPU_PROBE_OK, list(cards))
    return shaped["vram"].get("devices")


# --- load and memory ----------------------------------------------------------------------------

@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_each_nvidia_card_has_its_own_load_and_the_total_is_the_busiest(linux, monkeypatch, platform):  # noqa: F811
    monkeypatch.setattr(sys, "platform", platform)
    _smi_says(monkeypatch, SMI)
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 80.0}}
    assert [r.get("gpu_percent") for r in _rows(*map(_nvidia, range(3)))] == [3.0, 80.0, None]


def test_two_cards_with_one_bus_number_get_no_load_of_their_own():
    every, by_bus = sysstats._nvidia_loads("0000:41:00.0, 3\n0001:41:00.0, 80\n0000:42:00.0, 5\n")
    assert every == [3.0, 80.0, 5.0] and by_bus == {0x42: 5.0}


def test_a_card_of_another_maker_is_shown_beside_the_nvidia_card(linux, drm, monkeypatch):  # noqa: F811
    amd(drm, 1, "0000:03:00.0", busy=90, total=8 * GB, used=1 * GB)
    monkeypatch.setattr(linux_gpus, "_amd_is_apu", lambda *a: False)
    _smi_says(monkeypatch, "00000000:41:00.0, 7\n")
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 90.0}}
    nvidia, other = _rows(_nvidia(0))
    assert (nvidia["index"], nvidia["gpu_percent"]) == (0, 7.0)
    assert (other["index"], other["used"], other["total"], other["gpu_percent"]) == (None, 1 * GB, 8 * GB, 90.0)
    assert other["name"] and other["label"] == "AMD"


@pytest.mark.parametrize("vendors, labels", [
    ([0x1002], ["AMD"]), ([0x8086], ["Intel"]), ([0x1002, 0x1002], ["AMD 1", "AMD 2"]),
    ([0x1002, 0x8086, 0x1002], ["AMD 1", "Intel", "AMD 2"]), ([0x1234], ["GPU"]), ([0x1234, 0x1234], ["GPU", "GPU"]),
])
def test_a_card_without_a_number_is_called_by_its_maker(linux, monkeypatch, vendors, labels):  # noqa: F811
    cards = [linux_gpus.Card(address=f"0000:{i + 1:02x}:00.0", bus=i + 1, vendor=v, device_id=1, driver="d",
                             name=f"card {i}", total=(i + 1) * GB) for i, v in enumerate(vendors)]
    monkeypatch.setattr(linux_gpus, "read_cards", lambda *a, **k: list(reversed(cards)))
    others = _rows(_nvidia(0))[1:]
    assert [(r["label"], r["name"]) for r in others] == [(n, f"card {i}") for i, n in enumerate(labels)]


@pytest.mark.parametrize("told", [True, None])
def test_the_load_of_graphics_inside_the_processor_does_not_replace_the_card_s(linux, drm, monkeypatch, told):  # noqa: F811
    amd_apu(drm, 1, "0000:05:00.0", busy=73)
    monkeypatch.setattr(linux_gpus, "_amd_is_apu", lambda *a: told)
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 73.0}}, "the only graphics of the computer"
    _smi_says(monkeypatch, "00000000:41:00.0, 5\n")
    _probe_load()
    assert sysstats._gpu_util() == {"gpu": {"percent": 5.0}}


def test_the_page_is_sent_a_change_of_one_card_s_load():
    from localm.livefeed import display_key

    def key(load, name="RTX A4000"):
        return display_key({"gpu": {"percent": 80}, "vram": {"devices": [{"index": 0, "name": name, "gpu_percent": load}]}})
    assert key(3) != key(60) and key(3) != key(3, "RTX A5000")
    assert key(3.1) == key(3.2)


def test_graphics_inside_the_processor_get_no_row(linux, monkeypatch):  # noqa: F811
    inside = {"index": 0, "name": "Radeon Graphics", "total": GB, "free": GB, "pci_bus_id": 5, "integrated": True}
    monkeypatch.setattr(discover, "_linux_driver_gpus", lambda *a: [inside])
    assert _rows(_nvidia(0)) is None


# --- the log and the other LocaLM ---------------------------------------------------------------

def test_the_log_names_each_card_with_what_was_planned_for_it():
    mb = 1024 ** 2
    sizing = {"mode": "auto", "layers": 99, "n_ctx": 4096, "free_bytes": 30000 * mb, "devices": [
        {"index": 2, "name": "RTX A4000", "layers": 20, "output": False, "need_bytes": 9000 * mb, "free_bytes": 15000 * mb},
        {"index": 0, "name": "RTX A5000", "layers": 12, "output": True, "need_bytes": 7000 * mb, "free_bytes": 15000 * mb}]}
    line = hs._describe_load_placement("m", SimpleNamespace(gpu_placement=None, gpu_sizing=sizing))
    assert ("GPU 2 (RTX A4000): 20 layers, ~9000 of 15000 MB free, "
            "GPU 0 (RTX A5000): 12 layers and the output, ~7000 of 15000 MB free") in line
    assert "~0 MB" not in line


def _engine(**backend):
    return SimpleNamespace(loaded=True, _backend=SimpleNamespace(**backend))


def _on_the_cpu():
    return SimpleNamespace(loaded=True, _backend=SimpleNamespace(), gpu_placement={"gpu_layers_offloaded": 0})


@pytest.mark.parametrize("engines, cards", [
    ({"a": _engine(applied_gpu_split={"devices": [{"index": 0}, {"index": 2}]}), "b": _engine(load_gpu_index=3)}, [0, 2, 3]),
    ({"a": _engine(load_gpu_index=3), "b": _engine()}, [0, 1, 2, 3]),
    ({"a": _engine(load_gpu_index=3), "b": _on_the_cpu()}, [3]),
    ({"b": _on_the_cpu()}, [0]),
    ({}, [0, 1, 2, 3]),
])
def test_another_localm_is_told_every_card_of_the_loaded_models(monkeypatch, engines, cards):
    monkeypatch.setattr(hs, "_engines", engines)
    monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
    monkeypatch.setattr(hs, "_current_gpu_index", lambda: 0)
    monkeypatch.setattr(hs, "_load_gpu_indices", lambda gpus=None: {0, 1, 2, 3})
    assert hs._gpu_status()["gpu_indices"] == cards


@pytest.mark.parametrize("peer, may", [
    ({"gpu_index": 0, "gpu_indices": [0, 2]}, True),
    ({"gpu_index": 2, "gpu_indices": [0, 1]}, False),
    ({"gpu_index": 2}, True), ({"gpu_index": 0}, False), ({}, True),
    ({"gpu_index": 0, "gpu_indices": "2"}, False), ({"gpu_index": 2, "gpu_indices": []}, False),
])
def test_the_other_localm_is_asked_when_it_lies_on_a_card_of_this_load(monkeypatch, peer, may):
    from localm import gpu_registry
    monkeypatch.setattr(hs, "_gpu_coord", {"instance_id": "me"})
    monkeypatch.setattr(hs, "_load_gpu_indices", lambda: {2, 3})
    monkeypatch.setattr(gpu_registry, "list_gpu_peers", lambda **k: [{"model": "m", "port": 1, **peer}])
    assert bool(hs._peer_model_names()) is may
    assert bool(hs._peer_vram_holds()) is may


def test_what_holds_the_card_is_told_for_every_card_of_a_model(monkeypatch):
    from localm import gpu_registry, vram
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    peer = {"model": "m", "port": 9001, "gpu_index": 0, "gpu_indices": [0, 1]}
    monkeypatch.setattr(vram, "loaded_native_media_runtimes", lambda **k: [])
    monkeypatch.setattr(gpu_registry, "list_gpu_peers", lambda **k: [peer])
    monkeypatch.setattr(gpu_registry, "own_status", lambda: None)
    for card, named in ((1, True), (2, False)):
        monkeypatch.setattr(discover, "resolve_load_gpu_index", lambda *a, _c=card, **k: _c)
        assert ("port 9001" in VramSizingMixin()._vram_holder_hint()) is named
        said = SimpleNamespace(push=lambda line: None)
        settings = {"backend": "native", "vram_estimate_bytes": 9 * GB}
        assert bool(vram.note_other_vram_holders(
            said, settings, "image", read_reading=lambda: (GB, True, discover.FREE_SCOPE_DEVICE),
            gpu_index=card)) is named


@pytest.mark.parametrize("cards, own_numbers, shown", [
    (3, False, {"index": 1, "name": "RTX A4000"}), (3, True, {"index": 1, "name": ""}), (1, False, None)])
def test_the_page_is_told_the_one_card_of_a_model(monkeypatch, cards, own_numbers, shown):
    monkeypatch.setattr(hs, "_engines", {"m": _engine(load_gpu_index=1), "n": _engine(load_gpu_index=None)})
    monkeypatch.setattr(discover, "last_known_gpus", lambda: [_nvidia(i) for i in range(cards)])
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: own_numbers)
    assert hs.loaded_card("m") == shown
    assert hs.loaded_card("n") is None


@pytest.mark.parametrize("cards, shown", [(1, None), (2, {"index": 1, "name": "RTX A4000"})])
def test_graphics_inside_the_processor_do_not_make_a_second_card(monkeypatch, cards, shown):
    inside = {"index": 0, "name": "Radeon Graphics", "integrated": True}
    monkeypatch.setattr(hs, "_engines", {"m": _engine(load_gpu_index=1)})
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    monkeypatch.setattr(discover, "last_known_gpus",
                        lambda: [inside, *(_nvidia(i + 1, integrated=False) for i in range(cards))])
    assert hs.loaded_card("m") == shown


def test_no_name_from_a_reading_with_other_numbers(monkeypatch):
    monkeypatch.setattr(hs, "_engines", {"m": _engine(load_gpu_index=1)})
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    monkeypatch.setattr(discover, "last_known_gpus", lambda: [_nvidia(i, numbering="nvidia-smi") for i in range(3)])
    assert hs.loaded_card("m") == {"index": 1, "name": ""}


# --- the terminal and setup ---------------------------------------------------------------------

def test_doctor_names_every_nvidia_card(monkeypatch, capsys):
    import importlib
    doctor = importlib.import_module("localm.cli.doctor")
    _smi_says(monkeypatch, "RTX A4000, 16376 MiB\nRTX A5000, 24564 MiB\n")
    assert doctor._check_gpu_driver() is True
    said = capsys.readouterr().out
    assert "RTX A4000" in said and "RTX A5000" in said


def test_setup_names_every_nvidia_card():
    from localm.setup_llama.cuda import NvidiaInfo
    assert NvidiaInfo(gpu_name="A", gpus=[{"name": "A"}, {"name": "B"}]).names == "A, B"
    assert NvidiaInfo(gpu_name="A").names == "A"
    assert NvidiaInfo().names == ""


@pytest.mark.parametrize("numbering, says, silent", [
    ("driver", "the GPU drivers' own files number", "nvidia-smi"), ("nvidia-smi", "nvidia-smi numbers", "drivers'")])
def test_the_list_of_cards_says_who_numbered_them(monkeypatch, numbering, says, silent):
    from click.testing import CliRunner

    from localm.cli import main
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    monkeypatch.setattr(discover, "gpu_choice_lines", lambda: [])
    monkeypatch.setattr(discover, "left_out_sentences", lambda: [])
    monkeypatch.setattr(discover, "list_gpus", lambda **k: ([_nvidia(0, numbering=numbering)], discover.GPU_PROBE_OK))
    said = " ".join(CliRunner().invoke(main, ["gpus"]).output.split())
    assert says in said and silent not in said
