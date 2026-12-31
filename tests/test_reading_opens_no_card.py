# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a card has free is read from its driver. The runtime opens a card only to measure a model,
in a process that sees the chosen cards and has ended before the model starts."""

import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm import card_code, discover, gpu_choice, gpu_usage, sysstats
from localm.inference.backends import gguf as gguf_backend
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader, _measured, _sizing
from tests.test_gguf_architecture_roles import _gguf
from tests.test_gguf_worker import _worker

MIB = 1024 ** 2
OPENED = 422 * MIB
_REAL_MEASURED_READ = _sizing.VramSizingMixin._measured_read


class Call:
    """A native function that answers as *fn* does and takes the argtypes and restype set on it."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args):
        return self.fn(*args)


class _Daemon:
    """The probe process of *box*, which shows it the cards *seen*."""

    def __init__(self, box, seen):
        self.box, self.seen, self.asked, self.ended = box, seen, "", False
        self.stdin = SimpleNamespace(write=self._ask, flush=lambda: None)
        self.stdout = SimpleNamespace(readline=self._answer)

    def _ask(self, line):
        self.asked = line

    def _open(self, cards):
        for c in cards:
            self.box.opened.setdefault(c["index"], OPENED)

    def _answer(self):
        what = self.asked.split()[0]
        self.box.events.append(what)
        cards = [self.box.cards[i] for i in self.seen]
        if what == "breakdown":
            self._open(cards[:1])
            self.box.measured.append(json.loads(self.asked.split(" ", 1)[1])["params"])
            n = json.loads(self.asked.split(" ", 1)[1])["n_ctxs"]
            return json.dumps({"read": {str(k): {"CUDA0": [4000 * MIB, 200 * MIB, 300 * MIB]} for k in n}, "why": ""})
        if what == "devices":
            if self.box.kind != "cuda":
                self._open(cards)
            return json.dumps([{"index": k, "name": f"{'CUDA' if self.box.kind == 'cuda' else 'ROCm'}{k}", "description": c["name"],
                                "type": _loader.GGML_DEV_TYPE_GPU, "free": self.box.free(c), "total": c["total"],
                                "device_id": f"0000:{c['pci_bus_id']:02x}:00.0"} for k, c in enumerate(cards)])
        if what == "budgets":
            return "ERR"
        self._open(cards[:1])
        return f"{cards[0]['total'] - OPENED} {cards[0]['total']}" if len(cards) == 1 else "ERR"

    def poll(self):
        return 0 if self.ended else None

    def kill(self):
        if not self.ended:
            self.ended = True
            self.box.events.append("end")
            self.box.leaving, self.box.opened = dict(self.box.opened), {}

    def wait(self, timeout=None):
        return 0


class _Box:
    """A computer with one card per entry of *free* (MiB of 16 GiB). *listed*: whether the list of cards has them, as
    it does not on Windows with an AMD card and without PyTorch. *late*: looks at the cards until the memory
    of an ended process is back."""

    def __init__(self, free, kind="cuda", listed=True, late=0, name=None):
        name = name or ("NVIDIA RTX A4000" if kind != "hip" else "AMD Radeon RX 9070 XT")
        self.cards = [{"index": i, "name": name, "total": 16 * 1024 * MIB, "own": f * MIB, "pci_bus_id": 0x41 + i,
                       "integrated": False} for i, f in enumerate(free)]
        self.kind, self.listed, self.late = kind, listed, late
        self.opened, self.leaving, self.events, self.measured, self.shown = {}, {}, [], [], []

    def free(self, card):
        return card["own"] - self.opened.get(card["index"], 0) - self.leaving.get(card["index"], 0)

    def look(self):
        """The drivers' free figure of every card."""
        if self.leaving and self.late:
            self.late -= 1
        elif self.leaving:
            self.leaving = {}
        return {c["pci_bus_id"]: (c["total"], self.free(c)) for c in self.cards}

    def list(self):
        self.events.append("list")
        self.look()
        return [{**{k: v for k, v in c.items() if k != "own"}, "free": self.free(c), "free_scope": discover.FREE_SCOPE_DEVICE}
                for c in self.cards] if self.listed else []

    def used(self, gpus):
        self.look()
        by_bus = {c["pci_bus_id"]: c for c in self.cards}
        if not all("pci_bus_id" in g for g in gpus):
            return {g["index"]: g["total"] - self.free(self.cards[0]) for g in gpus} if len(self.cards) == len(gpus) == 1 else {}
        return {g["index"]: g["total"] - self.free(by_bus[g["pci_bus_id"]]) for g in gpus}

    def start(self, cards=None):
        self.events.append("start")
        self.shown.append(cards)
        value = next((v for v in (cards or {}).values() if v), None)
        return _Daemon(self, [int(i) for i in value.split(",")] if value else [c["index"] for c in self.cards])


@pytest.fixture
def computer(monkeypatch, tmp_path):
    """Puts a made-up computer in place: ``computer(free, platform=..., cfg={...}, ...)``."""
    monkeypatch.setattr("localm.config.HOME_DIR", tmp_path)
    monkeypatch.setattr(_sizing.VramSizingMixin, "_measured_read", _REAL_MEASURED_READ)
    def put(free, platform="linux", cfg=None, **more):
        box = _Box(free, **more)
        lib = {"cuda": "ggml-cuda", "hip": "ggml-hip", "vulkan": "ggml-vulkan"}[box.kind]
        settings = {"gpu_split_indices": None, "gpu_split_ratios": None, "main_gpu_index": None, **(cfg or {})}
        for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setitem(sys.modules, "torch", None)
        monkeypatch.setattr("localm.config.load_config", lambda *a, **k: dict(settings))
        monkeypatch.setattr(card_code, "answer", lambda *a, **k: {})
        monkeypatch.setattr(discover, "_llama_engine", lambda: None)
        monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: [lib])
        monkeypatch.setattr(discover, "_list_gpus_probe", box.list)
        monkeypatch.setattr(discover, "nvidia_smi_memory_by_bus", lambda: box.look() if box.kind == "cuda" else {})
        monkeypatch.setattr(discover, "_linux_used_by_bus", lambda bus, cards: next(
            (c["total"] - box.look()[bus][1] for c in box.cards if c["pci_bus_id"] == bus and box.kind == "hip"), None))
        monkeypatch.setattr(discover, "_windows_largest_adapter_registry_entry", lambda: (
            {"index": 0, "name": box.cards[0]["name"], "total": box.cards[0]["total"]} if platform == "win32" else None))
        monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: (
            box.used(gpus) if platform == "win32" and box.kind == "hip" else {}))
        monkeypatch.setattr(gpu_usage, "adapter_name", lambda total: None)
        monkeypatch.setattr(gpu_usage, "adapter_idle_budget", lambda *a, **k: None)
        monkeypatch.setattr(_loader, "runtime_identity", lambda: "runtime")
        monkeypatch.setattr(_loader, "native_lib_loaded", lambda: False)
        monkeypatch.setattr(_loader, "_probe_descendants", lambda proc: [])
        monkeypatch.setattr(_loader, "_spawn_probe_daemon", _spawner(box, monkeypatch))
        monkeypatch.setattr(_loader, "_PROBE_PROC", None)
        monkeypatch.setattr(_loader, "_PROBE_ON_CARD", False)
        monkeypatch.setattr(_loader, "_PROBE_CARDS", None)
        monkeypatch.setattr(_loader, "_LEAVE_POLL_S", 0)
        monkeypatch.setattr(_loader, "_LEAVE_WAIT_S", 0.05)
        monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(
            lambda: (_ for _ in ()).throw(AssertionError("PyTorch was asked"))))
        _measured.forget()
        return box
    yield put
    _measured.forget()


def _spawner(box, monkeypatch):
    def start(cards=None):
        monkeypatch.setattr(_loader, "_PROBE_CARDS", dict(cards) if cards else None)
        return box.start(cards)
    return start


def _load(box, tmp_path, monkeypatch, ask=None, **options):
    """``load()`` of a small file with everything real but the arithmetic of the layers and the model process.
    Returns the backend, what each sizing read as free before and after it measured the model, and the
    parameters of the model process."""
    f = tmp_path / "m.gguf"
    b = GgufBackend(str(f if f.exists() else _gguf(f, "llama")), **{"n_gpu_layers": 99, "n_ctx": 512, **options})
    seen, sent = [], []

    def free():
        both = b._split_free_total_bytes()[0]
        return (both if both is not None else b._free_vram_bytes()) // MIB

    def size():
        before = free()
        assert b._measured_read(99, 0, 512) is not None
        seen.append((before, free()))
        return 99

    def start(params, decision, timeout):
        box.events.append("model")
        sent.append((params, dict(box.opened), dict(box.leaving)))
        if ask:
            ask()
        return {"n_layers": 32, "kv_bytes_per_token": 0, "supports_images": False}, decision

    monkeypatch.setattr(b, "_effective_gpu_layers", size)
    monkeypatch.setattr(b, "_check_vram", lambda: None)
    monkeypatch.setattr(b, "_effective_ctx_max", lambda **k: 512)
    monkeypatch.setattr(b, "_load_in_worker", start)
    monkeypatch.setattr(b, "_report_vram_after_load", lambda *a: None)
    b.load()
    return b, seen, sent


CHOICES = [
    pytest.param(dict(free=[9000]), None, 9000, id="one NVIDIA card"),
    pytest.param(dict(free=[9000], platform="win32"), None, 9000, id="one NVIDIA card on Windows"),
    pytest.param(dict(free=[9000], kind="hip"), None, 9000, id="one AMD card"),
    pytest.param(dict(free=[9000], kind="hip", platform="win32"), None, 9000, id="one AMD card on Windows"),
    pytest.param(dict(free=[9000], kind="hip", platform="win32", listed=False), None, 9000, id="one AMD card on Windows, no PyTorch"),
    pytest.param(dict(free=[9000, 8000, 7000], cfg={"gpu_split_indices": [2]}), {"CUDA_VISIBLE_DEVICES": "2"}, 7000, id="one of three ticked"),
    pytest.param(dict(free=[9000, 8000, 7000], cfg={"main_gpu_index": 1}), {"CUDA_VISIBLE_DEVICES": "1"}, 8000, id="Main GPU of three"),
    pytest.param(dict(free=[9000, 8000], cfg={"gpu_split_indices": [1, 2]}), {"CUDA_VISIBLE_DEVICES": "1"}, 8000, id="one of two ticked is there"),
]


@pytest.mark.parametrize("box, shown, free", CHOICES)
def test_a_load_reads_the_driver_and_holds_no_card_when_the_model_starts(computer, tmp_path, monkeypatch, box, shown, free):
    box = computer(**box)

    _b, seen, sent = _load(box, tmp_path, monkeypatch)

    assert seen == [(free, free)]
    assert "q" not in box.events or not box.listed
    assert box.events.count("breakdown") == 1 and box.shown[-1] == shown
    assert box.events.index("list") < box.events.index("start")
    assert box.events[box.events.index("model") - 1] == "end"
    assert sent[0][1:] == ({}, {}) and box.opened == {}
    assert [c["free"] // MIB for c in sent[0][0]["driver_cards"]] == [free]


def test_measured_figures_that_are_kept_start_no_process(computer, tmp_path, monkeypatch):
    box = computer([9000])
    _load(box, tmp_path, monkeypatch)
    started = box.events.count("start")

    _load(box, tmp_path, monkeypatch)

    assert box.events.count("start") == started


@pytest.mark.parametrize("kind", ["cuda", "hip"])
def test_a_load_waits_until_the_memory_of_the_measuring_is_back(computer, tmp_path, monkeypatch, kind):
    box = computer([9000], kind=kind, late=3)

    _b, seen, sent = _load(box, tmp_path, monkeypatch)

    assert seen == [(9000, 9000)] and sent[0][2] == {}


def test_a_load_is_sized_once_more_when_the_memory_does_not_come_back(computer, tmp_path, monkeypatch):
    box = computer([9000], late=10 ** 9)

    _b, seen, sent = _load(box, tmp_path, monkeypatch)

    assert [free for free, _ in seen] == [9000, 9000 - 422]
    assert len(sent) == 1


def test_another_program_on_a_card_that_is_not_chosen_does_not_delay_the_load(computer, tmp_path, monkeypatch):
    box = computer([9000, 8000], cfg={"gpu_split_indices": [1]})
    end = _Daemon.kill

    def kill(daemon):
        box.cards[0]["own"] -= 500 * MIB
        end(daemon)
    monkeypatch.setattr(_Daemon, "kill", kill)

    _b, seen, _sent = _load(box, tmp_path, monkeypatch)

    assert seen == [(8000, 8000)]


def test_after_a_failed_load_the_card_is_read_anew(computer, tmp_path, monkeypatch):
    box = computer([9000])
    found = []

    def fail():
        box.cards[0]["own"] = 1000 * MIB
        raise RuntimeError("Failed to create llama context")
    monkeypatch.setattr(GgufBackend, "_load_failure_vram_hint", lambda self: found.append(self._free_vram_bytes() // MIB) or "")
    with pytest.raises(Exception, match="context"):
        _load(box, tmp_path, monkeypatch, ask=fail)
    assert found == [1000]


def test_a_load_on_the_processor_leaves_the_probe_of_another_thread_alone(computer, tmp_path, monkeypatch):
    box = computer([9000])
    with patch.object(_loader, "leave_cards"):
        _loader.gpu_devices_isolated()
    assert _loader._PROBE_PROC.poll() is None and _loader._PROBE_ON_CARD
    box.events.clear()
    b = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")), n_gpu_layers=0)
    monkeypatch.setattr(b, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(b, "_check_vram", lambda: None)
    monkeypatch.setattr(b, "_load_native_repairing_scales", lambda: None)

    b.load()

    assert "end" not in box.events


def test_a_vulkan_engine_is_asked_itself_and_keeps_its_probe(computer, tmp_path, monkeypatch):
    box = computer([9000], kind="vulkan")
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(lambda: (None, None)))

    _b, seen, sent = _load(box, tmp_path, monkeypatch)

    assert [e for e in box.events if e != "list"][:2] == ["start", "q"] and "end" not in box.events
    assert "driver_cards" not in sent[0][0]


def test_a_vulkan_load_goes_on_the_chosen_card_although_the_list_has_no_free_figure(computer, tmp_path, monkeypatch):
    """The runtime itself says what its cards have free, by its own numbers; the list of cards is not needed for it."""
    box = computer([9000, 8000, 7000], kind="vulkan", cfg={"gpu_split_indices": [1]})
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(lambda: (None, None)))
    monkeypatch.setattr(discover, "_list_gpus_probe", lambda: [{k: v for k, v in g.items() if k not in ("free", "free_scope")} for g in box.list()])
    assert [g.get("free") for g in discover.list_gpus()] == [None] * 3

    b, seen, sent = _load(box, tmp_path, monkeypatch)

    assert seen[0][0] == (8000 * MIB - OPENED) // MIB, "what the load is planned with: the runtime's figure of that card"
    [(params, _opened, _leaving)] = sent
    assert params["n_gpu_layers"] == 99 and [d["device_id"] for d in params["gpu_devices"]] == ["0000:42:00.0"]
    assert b.load_gpu_index == 1 and "driver_cards" not in params


# --- the need of a model switch, and the page's estimate ------------------------------------------


def test_the_need_of_a_model_switch_leaves_no_card_opened(computer, tmp_path, monkeypatch):
    box = computer([9000])
    b = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")), n_gpu_layers=99, n_ctx=512)
    monkeypatch.setattr(b, "_model_bytes", lambda: 4000 * MIB)

    needs = b.gpu_offload_needs()

    assert needs[0] > 4500 * MIB and "breakdown" in box.events
    assert box.events[-1] == "end" and box.opened == {}


def test_what_a_load_would_do_is_measured_in_one_process(computer, tmp_path, monkeypatch):
    box = computer([9000])
    b = GgufBackend(str(_gguf(tmp_path / "m.gguf", "llama")), n_gpu_layers=99, n_ctx=512)
    monkeypatch.setattr(b, "_predict_placement", lambda *a: [b._measured_read(99, 0, n) for n in (512, 1024, 2048)])

    assert None not in b.predict_placement()

    assert box.events.count("breakdown") == 3 and box.events.count("start") == 1 and box.opened == {}


def _shape(tmp_path):
    f = tmp_path / "shape.gguf"
    if not f.exists():
        f.write_bytes(b"\0" * 64)
    return {"model_path": str(f), "n_gpu_layers": 99}


def _in_a_thread(what):
    got = []
    thread = threading.Thread(target=lambda: got.append(what()))
    thread.start()
    thread.join(10)
    assert not thread.is_alive(), "it waited"
    return got[0]


def test_while_a_model_loads_the_page_measures_nothing(computer, tmp_path, monkeypatch):
    box = computer([9000])
    asked = []

    _load(box, tmp_path, monkeypatch, ask=lambda: asked.append(_in_a_thread(lambda: _measured.read(_shape(tmp_path), 4096))))

    assert asked == [(None, _measured.LOAD_RUNS)]
    assert box.events[-1] == "model"
    figures, why = _measured.read(_shape(tmp_path), 4096)
    assert figures is not None and why == "", "a refusal while a model loads is not remembered"


def test_two_that_measure_wait_for_each_other(computer, tmp_path):
    box = computer([9000])
    inside, go = threading.Event(), threading.Event()

    def first():
        with _loader.measuring() as allowed:
            inside.set()
            go.wait(10)
            return allowed
    thread = threading.Thread(target=first)
    thread.start()
    assert inside.wait(10)
    second = threading.Thread(target=lambda: _measured.read(_shape(tmp_path), 4096))
    second.start()
    second.join(0.2)
    assert second.is_alive() and "breakdown" not in box.events
    go.set()
    second.join(10)
    thread.join(10)
    assert "breakdown" in box.events and box.opened == {}


def test_who_waited_takes_what_the_other_measured(computer, tmp_path):
    box = computer([9000])
    with _loader.measuring():
        second = threading.Thread(target=lambda: _measured.read(_shape(tmp_path), 4096))
        second.start()
        second.join(0.2)
        assert _measured.read(_shape(tmp_path), 4096)[0] is not None
    second.join(10)
    assert not second.is_alive() and box.events.count("breakdown") == 1


def test_a_block_that_ends_with_an_error_lets_the_next_one_in(computer):
    computer([9000])
    with pytest.raises(ValueError), _loader.measuring(load=True):
        raise ValueError
    assert _in_a_thread(lambda: _loader.measuring().__enter__()) is True
    _loader._block = None


def test_a_card_without_room_for_an_opened_one_is_not_measured_on(computer, tmp_path):
    box = computer([400])

    assert _measured.read(_shape(tmp_path), 4096) == (None, _loader.NO_ROOM_REASON)
    assert "start" not in box.events


def test_an_update_keeps_the_measuring_process_from_starting(computer, tmp_path):
    box = computer([9000])
    with _loader.probe_daemon_held():
        assert _measured.read(_shape(tmp_path), 4096)[0] is None
    assert "start" not in box.events


# --- what an opened card takes --------------------------------------------------------------------


def test_what_an_opened_card_takes_is_measured_and_kept(computer, tmp_path):
    computer([9000])
    assert _measured.opened_card_bytes() == 450 * MIB
    assert _measured.read(_shape(tmp_path), 4096)[0] is not None
    assert _measured.opened_card_bytes() == (422 + 32) * MIB

    with patch.object(_measured, "_OPENED", {}), patch.object(_measured, "_KEPT", {}), patch.object(_measured, "_disk_read", False):
        assert _measured.opened_card_bytes() == (422 + 32) * MIB
        assert _measured.cached(_shape(tmp_path), 4096) is not None


@pytest.mark.parametrize("before, after, kept", [
    ({0: 9000}, {0: 9000 - 183}, 300),
    ({0: 9000}, {0: 9000 - 500}, 532),
    ({0: 9000, 1: 9000}, {0: 9000 - 500, 1: 9000 - 700}, 450),
    ({0: 9000}, {0: 9000 - 3000}, 450),
    ({0: 9000}, {0: 9000 + 500}, 450),
    ({}, {}, 450),
])
def test_only_a_difference_an_opened_card_can_have_is_kept(computer, before, after, kept):
    computer([9000])
    _measured.note_opened_card({i: f * MIB for i, f in before.items()}, {i: f * MIB for i, f in after.items()})
    assert _measured.opened_card_bytes() == kept * MIB


def test_one_measurement_beside_another_program_does_not_decide(computer):
    computer([9000])
    for took in (900, 420, 424):
        _measured.note_opened_card({0: 9000 * MIB}, {0: (9000 - took) * MIB})
    assert _measured.opened_card_bytes() == (424 + 32) * MIB


def test_an_amd_runtime_that_was_not_measured_keeps_what_it_kept(computer):
    computer([9000], kind="hip")
    assert _measured.opened_card_bytes() == 300 * MIB


# --- the drivers' figures -------------------------------------------------------------------------


def _a100(**more):
    return {"index": 0, "name": "A100-SXM4-80GB", "total": 81152 * MIB, "free": 1, "pci_bus_id": 7, **more}


def test_what_the_driver_keeps_for_itself_is_not_counted_twice(monkeypatch):
    lines = "00000000:07:00.0, 81920, 16000\n"
    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: SimpleNamespace(
        communicate=lambda timeout: (lines, ""), returncode=0, kill=lambda: None))
    monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})

    assert discover.fresh_device_readings([_a100()])[0]["free"] == 16000 * MIB


def test_an_nvidia_card_on_windows_goes_by_its_driver_and_not_by_the_counters(monkeypatch):
    card = _a100(name="NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {0: 1000 * MIB})
    monkeypatch.setattr(gpu_usage, "source_is_warm", lambda: True)

    assert discover.fresh_device_readings([card], nvidia_smi=lambda: {7: (81920 * MIB, 5000 * MIB)})[0]["free"] == 5000 * MIB
    assert discover.fresh_device_readings([card], nvidia_smi=dict)[0]["free"] == (81152 - 1000) * MIB
    listed = [dict(card, free=5000 * MIB)]
    discover._apply_device_global_free(listed)
    assert (listed[0]["free"], listed[0]["free_scope"]) == (5000 * MIB, discover.FREE_SCOPE_DEVICE)


@pytest.mark.parametrize("name, may", [("A100-SXM4-80GB", True), ("NVIDIA GeForce RTX 4090", True), ("Tesla T4", True),
                                       ("AMD Radeon RX 9070 XT", False), ("Intel(R) Arc(TM) B580", False), ("", False)])
def test_a_card_can_be_an_nvidia_one_unless_its_name_says_another_maker(name, may):
    assert gpu_usage.gpu_may_be_nvidia({"name": name}) is may


def test_a_free_figure_above_the_size_of_the_card_is_cut(monkeypatch):
    monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
    assert discover.fresh_device_readings([_a100()], nvidia_smi=lambda: {7: (81920 * MIB, 81920 * MIB)})[0]["free"] == 81152 * MIB


def test_a_part_of_an_nvidia_card_is_not_given_the_memory_of_the_whole_board(monkeypatch):
    monkeypatch.setattr(gpu_usage, "device_global_used_bytes", lambda gpus: {})
    part = _a100(total=9856 * MIB, free=600 * MIB)
    assert discover.fresh_device_readings([part], nvidia_smi=lambda: {7: (81920 * MIB, 72000 * MIB)}) is None


@pytest.mark.parametrize("change", [{"integrated": True}, {"free": None}, {"free_scope": discover.FREE_SCOPE_PROCESS}])
def test_a_card_the_list_cannot_vouch_for_is_asked_as_before(computer, monkeypatch, change):
    box = computer([9000], kind="hip")
    monkeypatch.setattr(discover, "_list_gpus_probe", lambda: [{**box.list()[0], **change}])
    assert discover.load_card_reading() is None


def test_a_list_that_did_not_answer_is_not_taken(computer, monkeypatch):
    computer([9000])
    discover.list_gpus()
    monkeypatch.setattr(discover, "_list_gpus_with_status", lambda *a: (discover.last_known_gpus(), discover.GPU_PROBE_TIMEOUT))
    assert discover.load_card_reading() is None


def test_several_cards_without_a_choice_are_not_read_as_one(computer):
    computer([9000, 8000])
    assert discover.load_card_reading() is None


def test_the_meter_asks_an_amd_runtime_for_its_cards_once(computer):
    box = computer([9000, 8000], kind="hip", platform="win32", listed=False)
    for _ in range(3):
        shown = sysstats._shape_vram({"total": 16 * 1024 * MIB}, discover.GPU_PROBE_OK)
        assert [d["total"] for d in shown["vram"]["devices"]] == [16 * 1024 * MIB] * 2
    assert box.events.count("devices") == 1 and box.opened == {}


def test_the_meter_asks_a_runtime_without_cards_once_a_minute(computer, monkeypatch):
    box = computer([], kind="hip", platform="win32", listed=False)
    now = [100.0]
    monkeypatch.setattr(discover, "time", SimpleNamespace(monotonic=lambda: now[0]))
    assert [discover.runtime_devices() for _ in range(3)] == [[]] * 3 and box.events.count("devices") == 1
    now[0] += discover._CUDA_NUMBERS_RETRY + 1
    discover.runtime_devices()
    assert box.events.count("devices") == 2


# --- the model process ----------------------------------------------------------------------------


@pytest.fixture
def in_worker(monkeypatch):
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: pytest.fail("the runtime was asked"))
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: pytest.fail("the runtime was asked"))
    monkeypatch.setattr(_sizing, "_driver_cards", [])
    monkeypatch.setattr(gguf_backend.GgufBackend, "_within_idle_cap", classmethod(lambda cls, free, total: free))
    monkeypatch.setattr(_sizing.VramSizingMixin, "_split_budget_held", staticmethod(lambda total: 0))


def test_the_model_process_reads_its_card_from_the_driver(computer, in_worker, monkeypatch):
    computer([9000, 7000])
    cards = discover.list_gpus()
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    _worker("m.gguf", driver_cards=[cards[1]])

    assert GgufBackend._free_vram_bytes() == 7000 * MIB


@pytest.mark.parametrize("kind, name", [("cuda", "CUDA"), ("hip", "ROCm")])
def test_the_model_process_reads_each_of_several_cards_from_the_driver(computer, in_worker, monkeypatch, kind, name):
    computer([9000, 8000, 7000], kind=kind)
    cards = discover.list_gpus()
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    _worker("m.gguf", driver_cards=[dict(cards[2], device_id="0000:43:00.0"), dict(cards[0], device_id="0000:41:00.0")])

    free, pci, uncounted = GgufBackend._split_card_reading([f"{name}0", f"{name}1"])

    assert free == {f"{name}0": 7000 * MIB, f"{name}1": 9000 * MIB} and uncounted == []
    assert pci == {f"{name}0": "0000:43:00.0", f"{name}1": "0000:41:00.0"}


@pytest.mark.parametrize("handed, asked", [(2, []), (1, ["runtime", "runtime"])])
def test_the_model_process_asks_the_runtime_for_one_figure_only_with_one_card(computer, in_worker, monkeypatch, handed, asked):
    computer([9000, 8000])
    cards = discover.list_gpus()
    calls = []
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: calls.append("runtime"))
    monkeypatch.setattr(discover, "load_device_memory_isolated", lambda *a: None)
    monkeypatch.setattr(discover, "fresh_device_readings", lambda handed_over: [])
    monkeypatch.setattr(discover, "load_card_reading", lambda *a: None)
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(lambda: (None, None)))
    _worker("m.gguf", driver_cards=cards[:handed])

    assert (GgufBackend._free_vram_bytes(), GgufBackend._total_vram_bytes()) == (None, None)
    assert calls == asked


@pytest.mark.parametrize("devices, asked", [([1, 2], []), ([1], ["runtime", "runtime"])],
                         ids=["two devices", "one device"])
def test_with_no_card_handed_over_the_runtimes_own_devices_decide(computer, in_worker, monkeypatch, devices, asked):
    computer([9000, 8000], kind="vulkan")
    calls = []
    symbols = {"ggml_backend_dev_count": Call(lambda: len(devices) + 1), "ggml_backend_dev_get": Call(lambda i: i + 1),
               "ggml_backend_dev_type": Call(lambda d: _loader.GGML_DEV_TYPE_CPU if d > len(devices)
                                             else _loader.GGML_DEV_TYPE_GPU)}
    monkeypatch.setattr(_loader, "_loaded_lib", object())
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    monkeypatch.setattr(_loader, "_ggml_dev_handles", lambda: [])
    monkeypatch.setattr(_loader, "_ggml_sym", lambda handles, name: symbols.get(name))
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: calls.append("runtime"))
    monkeypatch.setattr(discover, "load_device_memory_isolated", lambda *a: None)
    monkeypatch.setattr(discover, "load_card_reading", lambda *a: None)
    monkeypatch.setattr(GgufBackend, "_free_total_vram_bytes", staticmethod(lambda: (None, None)))

    assert (GgufBackend._free_vram_bytes(), GgufBackend._total_vram_bytes()) == (None, None)
    assert calls == asked


def test_the_cards_reach_the_model_process_in_its_own_order(computer):
    computer([9000, 8000, 7000])
    gpus = discover.list_gpus()
    chosen = [{"index": 2, "device_id": "0000:43:00.0"}, {"index": 0, "device_id": "0000:41:00.0"}]
    told = gguf_backend._driver_cards_for_worker
    assert [(c["index"], c["device_id"]) for c in told(99, gpus, chosen, None)] == [(2, "0000:43:00.0"), (0, "0000:41:00.0")]
    assert told(0, gpus, chosen, None) == [] == told(99, gpus, None, None)
    assert told(99, gpus, [*chosen, {"index": 5}], None) == []
    assert told(99, gpus, chosen, None, shown=False) == []
    assert len(told(99, gpus, chosen[:1], None, shown=False)) == 1


# --- a chosen card that is missing ----------------------------------------------------------------


def test_a_missing_card_is_named_as_the_person_chose_it(computer, caplog):
    news = [{"number": 2, "card": "RTX A4000", "missing": 1}]
    computer([9000, 8000], cfg={"gpu_split_indices": [0, 2], "gpu_choice": {"names": {}, "news": news}})
    with caplog.at_level("WARNING", logger="localm"):
        discover.resolve_gpu_split([0, 2])
        discover.gguf_split_devices()
    assert [m for m in caplog.messages if "RTX A4000 (GPU 1)" in m] and len(caplog.messages) >= 2
    assert not [m for m in caplog.messages if "GPU 2" in m or "[2]" in m]
    assert gpu_choice.named([7]) == "GPU 7"
