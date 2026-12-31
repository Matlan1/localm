# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures, video, music and a ComfyUI started by localm see the chosen graphics cards only."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

import localm.config as cfg
from localm import card_code, card_use, discover
from localm.media import comfy_client, managed_comfy, vulkan_cards
from localm.media.koboldcpp import music, server
from localm.media.sdcpp import _child, runner, runtime
from localm.media.sdcpp import budget as budgets

GB = 1024 ** 3
CUDA, HIP = "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"
MODELS = server.ModelSet("t", "d", "v")


@pytest.fixture
def cards(monkeypatch):
    """``cards(free per card in GB, uuids=True, **choice)``: a computer with these equal NVIDIA cards."""
    monkeypatch.setattr(card_use, "_entered", False)
    # PyTorch counts as not loaded for card_use alone; the rest of the process keeps its own.
    monkeypatch.setattr(card_use, "sys", SimpleNamespace(modules={k: v for k, v in sys.modules.items() if k != "torch"}))
    for name in (CUDA, HIP):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    def make(*free, uuids=True, **choice):
        listed = [{"index": i, "name": "RTX A4000", "free": f * GB, "total": 16 * GB, "pci_bus_id": 0x41 + i}
                  for i, f in enumerate(free)]
        asked = []
        monkeypatch.setattr(discover, "list_gpus", lambda *a, **k: asked.append(1) or list(listed))
        monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
        monkeypatch.setattr(card_code, "nvidia_ids",
                            lambda: {0x41 + i: f"GPU-{i}" for i in range(len(free))} if uuids else {})
        monkeypatch.setattr(cfg, "load_config", lambda: {"comfy_target": "external", **choice})
        return asked
    return make


# --- which card ---------------------------------------------------------------------------------

@pytest.mark.parametrize("choice, card", [
    ({}, None),
    ({"gpu_split_indices": [2]}, 2),
    ({"main_gpu_index": 1}, 1),
    ({"gpu_split_indices": [2], "main_gpu_index": 1}, 2),
    ({"gpu_split_indices": [0, 2]}, 2),
    ({"gpu_split_indices": [7, 0]}, 0),
])
def test_the_card_of_a_media_engine(cards, choice, card):
    asked = cards(3, 15, 9, **choice)
    chosen = discover.media_card("cuda")
    assert chosen.index == card
    assert chosen.env == (None if card is None else {CUDA: f"GPU-{card}"})
    assert choice or asked == [], "without a choice no card is asked"


def test_a_running_engine_stays_on_its_card_while_that_is_a_chosen_one(cards):
    asked = cards(3, 15, 9, gpu_split_indices=[0, 1])
    assert discover.media_card("cuda", 0) == discover.MediaCard(0, kept=True) and asked == []
    assert discover.media_card("cuda", 2).index == 1


def test_a_card_the_engine_cannot_use_is_not_taken(cards, monkeypatch):
    cards(15, 9, gpu_split_indices=[0, 1])
    monkeypatch.setattr(card_code, "unfit_cards", lambda *a, **k: [SimpleNamespace(bus=0x41)])
    assert discover.media_card("cuda", engine=object()).index == 1


def test_a_vulkan_engine_gets_the_number_and_no_environment(cards):
    cards(3, 15, gpu_split_indices=[1])
    chosen = discover.media_card("vulkan")
    assert (chosen.index, chosen.env, chosen.bus) == (1, None, 0x42)


# --- how it is shown ----------------------------------------------------------------------------

@pytest.mark.parametrize("maker, outside, shown", [
    ("cuda", {}, {CUDA: "2,0"}),
    ("cuda", {CUDA: "3,1,0"}, {CUDA: "0,3"}),
    ("rocm", {}, {HIP: "2,0"}),
    ("rocm", {HIP: "3,1,0"}, {HIP: "0,3"}),
    ("rocm", {CUDA: "3,1,0"}, {HIP: "0,3", CUDA: None}),
    (None, {}, {CUDA: "2,0", HIP: "2,0"}),
    ("cuda", {CUDA: "3,1"}, None),
])
def test_without_ids_a_card_is_named_by_its_place(cards, monkeypatch, maker, outside, shown):
    cards(9, 9, 9, uuids=False)
    for name, value in outside.items():
        monkeypatch.setenv(name, value)
    assert discover.cards_env([2, 0], discover.list_gpus(), maker) == shown


def test_an_nvidia_card_is_named_by_its_id(cards, monkeypatch):
    cards(9, 9, 9)
    monkeypatch.setenv(CUDA, "2,1,0")
    assert discover.cards_env([2, 0], discover.list_gpus()) == {CUDA: "GPU-2,GPU-0"}


def test_on_a_computer_with_one_card_nothing_is_set(cards):
    cards(9, main_gpu_index=0)
    assert discover.media_card("cuda").env is None and discover.comfy_env() is None


def test_the_ids_of_cards_that_share_a_bus_number_are_left_out(monkeypatch):
    found = [card_code.Card("A", "8.6", 1, "GPU-a"), card_code.Card("B", "8.6", 1, "GPU-b"),
             card_code.Card("C", "8.6", 2, "GPU-c")]
    monkeypatch.setattr(card_code, "_nvidia_cards", lambda: (found, (12, 4)))
    assert card_code.nvidia_ids() == {2: "GPU-c"}

    def silent():
        raise FileNotFoundError("no NVML")
    monkeypatch.setattr(card_code, "_nvidia_cards", silent)
    assert card_code.nvidia_ids() == {}


# --- pictures and video -------------------------------------------------------------------------

@pytest.fixture
def pictures(monkeypatch, tmp_path):
    """A runner whose process is a list of what it was sent, with the CUDA engine."""
    folder = tmp_path / "master-1-cuda"
    folder.mkdir()
    (folder / runtime.MARKER).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(card_code, "unfit_cards", lambda *a, **k: [])
    sent, r = [], runner.SdRunner()

    def request(name, payload, timeout, **kw):
        sent.append((name, payload))
        return {}

    def shutdown(grace=0):
        r._reset()
        return True
    monkeypatch.setattr(r, "_request", request)
    monkeypatch.setattr(r, "_spawn", lambda: setattr(r, "_proc", SimpleNamespace(is_alive=lambda: True)))
    monkeypatch.setattr(r, "shutdown", shutdown)
    return r, sent, folder


def test_the_picture_engine_sees_the_chosen_card_and_moves_with_the_choice(cards, pictures):
    r, sent, folder = pictures
    cards(3, 15, 9, gpu_split_indices=[2])
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert sent[-1][1]["cards"] == {CUDA: "GPU-2"} and r.card == 2
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert len(sent) == 1, "the loaded model is used again"
    cards(3, 15, 9, gpu_split_indices=[0])
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert sent[-1][1]["cards"] == {CUDA: "GPU-0"} and len(sent) == 2
    cards(3, 15, 9)
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert sent[-1][1]["cards"] is None and r.card is None and len(sent) == 3


def test_another_model_goes_on_the_emptiest_chosen_card(cards, pictures):
    r, sent, folder = pictures
    cards(3, 15, 9, gpu_split_indices=[0, 1])
    r.ensure_loaded("k", folder, {"model_path": "m"})
    cards(15, 3, 9, gpu_split_indices=[0, 1])
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert r.card == 1 and len(sent) == 1, "a full card is no reason to move"
    r.choose(folder)
    r.ensure_loaded("k2", folder, {"model_path": "n"})
    assert sent[-1][1]["cards"] == {CUDA: "GPU-0"}


def test_a_vulkan_picture_engine_sees_the_chosen_card(cards, pictures, monkeypatch, tmp_path):
    r, sent, _folder = pictures
    folder = tmp_path / "master-1-vulkan"
    folder.mkdir()
    monkeypatch.setattr(vulkan_cards, "listed", lambda: [_vk(0, bus=0x42), _vk(1, bus=0x41)])
    cards(3, 15, gpu_split_indices=[1])
    r.ensure_loaded("k", folder, {"model_path": "m"})
    assert sent[-1][1]["cards"] == {"GGML_VK_VISIBLE_DEVICES": "0"}


def test_the_upscaler_sees_the_chosen_card(cards, pictures):
    r, sent, folder = pictures
    cards(3, 15, gpu_split_indices=[0])
    r.upscale_image({"model_path": "u"}, folder)
    assert sent[-1][1]["cards"] == {CUDA: "GPU-0"}
    cards(3, 15, gpu_split_indices=[1])
    r.upscale_image({"model_path": "u"}, folder)
    assert sent[-1][1]["cards"] == {CUDA: "GPU-1"} and r.card == 1


def test_the_picture_process_narrows_itself_before_it_loads_its_engine(cards, monkeypatch, tmp_path):
    from localm.media.sdcpp import _binding
    cards(9, 9)
    seen = []
    monkeypatch.setattr(_binding, "load_library", lambda *a: seen.append(os.environ.get(CUDA)))
    _child._load_lib({"runtime_dir": str(tmp_path), "cards": {CUDA: "GPU-1"}})
    assert seen == ["GPU-1"]


# --- music --------------------------------------------------------------------------------------

@pytest.fixture
def song(monkeypatch):
    """Makes a song with *backend*; returns the key its server was started with."""
    keys = []

    def start(self, say, cancelled):
        keys.append(self.key)
        self.mp = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(server._Server, "start", start)
    monkeypatch.setattr(server._Server, "stop", lambda self: setattr(self, "mp", None))
    monkeypatch.setattr(server._Server, "request", lambda self, *a, **k: ("audio/wav", b"RIFF"))
    monkeypatch.setattr(server, "_arm_idle_timer", lambda: None)
    monkeypatch.setattr(server, "_server", None)
    monkeypatch.setattr(music, "resolve_models", lambda *a, **k: MODELS)
    monkeypatch.setattr(music, "runtime_paths", lambda m: m)
    monkeypatch.setattr(music.sampling, "fill", lambda *a: "")
    monkeypatch.setattr(music, "_ensure_runtime", lambda *a: SimpleNamespace(launcher="L"))
    monkeypatch.setattr(music, "broken_reason", lambda data: None)
    monkeypatch.setattr(music.runtime, "backend_worked", lambda b: True)

    def make(backend, native=None):
        music.generate_wav(native or {}, backend, {}, plan=False, choose_card=discover.media_card)
        return keys
    return make


def test_koboldcpp_sees_the_chosen_card_and_moves_with_the_choice(cards, song):
    cards(3, 15, 9, 9, 9, gpu_split_indices=[4])
    keys = song("cuda")
    assert (keys[-1].card, keys[-1].env, keys[-1].device) == (4, {CUDA: "GPU-4"}, None)
    assert server.build_argv(keys[-1], 1)[-1] == "--usecuda"
    song("cuda")
    assert len(keys) == 1, "the running server is used again"
    cards(3, 15, 9, 9, 9, gpu_split_indices=[1])
    assert song("cuda")[-1].card == 1 and len(keys) == 2
    cards(3, 15, 9, 9, 9)
    assert (song("cuda")[-1].card, keys[-1].env, len(keys)) == (None, None, 3)


@pytest.mark.parametrize("backend, uuids, device", [("cuda", False, 1), ("cpu", True, None)])
def test_koboldcpp_is_given_the_number_where_no_id_names_the_card(cards, song, backend, uuids, device):
    cards(3, 15, uuids=uuids, gpu_split_indices=[1])
    keys = song(backend)
    assert (keys[-1].device, keys[-1].env) == (device, None)
    song(backend)
    assert len(keys) == 1


def test_koboldcpp_keeps_the_chosen_card_when_its_server_is_started_again(cards, song, monkeypatch):
    cards(3, 15, 9, gpu_split_indices=[0, 1])
    song("cuda")
    monkeypatch.setattr(music, "resolve_models", lambda *a, **k: server.ModelSet("t", "other", "v"))
    keys = song("cuda")
    assert len(keys) == 2 and (keys[-1].card, keys[-1].env) == (1, {CUDA: "GPU-1"})


def test_koboldcpp_on_vulkan_is_shown_the_chosen_card(cards, song, monkeypatch):
    monkeypatch.setattr(vulkan_cards, "listed", lambda: [_vk(0, bus=0x42), _vk(1, bus=0x41)])
    cards(3, 15, gpu_split_indices=[1])
    keys = song("vulkan")
    assert (keys[-1].card, keys[-1].env, keys[-1].device) == (1, {"GGML_VK_VISIBLE_DEVICES": "0"}, None)
    assert server.build_argv(keys[-1], 1)[-1] == "--usevulkan"


def test_the_koboldcpp_process_gets_the_environment_of_its_key(cards, monkeypatch, tmp_path):
    cards(9, 9)
    monkeypatch.setenv(HIP, "1")
    given = {}

    def start(argv, cwd, env):
        given.update(env)
        raise OSError("stop here")
    monkeypatch.setattr(server._proc, "start", start)
    key = server.ServerKey("L", "cuda", MODELS, card=1, env={CUDA: "GPU-1", HIP: None})
    with pytest.raises(server.StartError):
        server._Server(key, tmp_path).start(lambda t: None, lambda: False)
    assert given[CUDA] == "GPU-1" and HIP not in given


@pytest.fixture
def old_music(monkeypatch, tmp_path):
    """The ACE-Step v1 runner whose process is a list of what it was sent, and a function that makes a
    song with a checkpoint."""
    from localm.media.acestep_v1 import runner as v1
    sent, r = [], v1.V1Runner()
    monkeypatch.setattr(v1, "check_request", lambda request: None)
    monkeypatch.setattr(v1, "check_dependencies", lambda **k: None)
    monkeypatch.setattr("localm.media.acestep_v1.parts.source_bytes", lambda s: 1)
    monkeypatch.setattr("localm.media.acestep_v1.engine.estimate_bytes", lambda n: 1)

    def spawn():
        sent.append("start")
        r._proc = SimpleNamespace(is_alive=lambda: True)
        r._req_q = SimpleNamespace(put=sent.append)
        r._cancel = SimpleNamespace(clear=lambda: None)

    def shutdown(grace=0):
        r._req_q = None
        r._reset()
        return True
    monkeypatch.setattr(r, "_spawn", spawn)
    monkeypatch.setattr(r, "shutdown", shutdown)
    monkeypatch.setattr(r, "_wait", lambda *a, **k: {"cpu_reason": None})

    def make(source):
        r.generate(source, {}, str(tmp_path / "o.wav"), choose_card=discover.media_card)
        return sent[-1][1]
    return r, sent, make


def test_the_older_music_engine_sees_the_chosen_card_alone(cards, old_music):
    r, sent, make = old_music
    cards(3, 15, 9, gpu_split_indices=[0, 1])
    assert r.probe(choose_card=discover.media_card) is None
    assert sent == ["start", ("probe", {"cards": {CUDA: "GPU-1"}})]
    job = make("m")
    assert (job["cards"], job["device_index"], sent.count("start")) == (None, None, 1)
    cards(15, 3, 9, gpu_split_indices=[0, 1])
    make("m")
    assert r.card == 1 and sent.count("start") == 1, "a loaded checkpoint stays on its card"
    assert make("n")["cards"] == {CUDA: "GPU-0"} and sent.count("start") == 2
    assert (r.source, r.held()) == ("n", (0, 0))
    cards(15, 3, 9, gpu_split_indices=[2])
    assert make("n")["cards"] == {CUDA: "GPU-2"}
    r.shutdown()
    assert r.card is None and r.held() is None
    cards(15, 3, 9)
    assert make("n")["cards"] is None and r.card is None
    starts = sent.count("start")
    make("m")
    assert sent.count("start") == starts, "with nothing chosen the process takes the next checkpoint itself"


def test_a_failed_song_leaves_nothing_that_counts_as_held(cards, old_music, monkeypatch):
    r, sent, make = old_music
    cards(3, 15, gpu_split_indices=[0, 1])

    def fail(*a, **k):
        raise RuntimeError("no room")
    monkeypatch.setattr(r, "_wait", fail)
    with pytest.raises(RuntimeError, match="no room"):
        make("m")
    assert (r.card, r.held()) == (1, None)
    cards(15, 3, gpu_split_indices=[0, 1])
    with pytest.raises(RuntimeError, match="no room"):
        make("m")
    assert r.card == 0, "nothing is loaded, so the card is chosen anew"


def test_the_older_music_engine_is_given_the_number_where_nothing_shows_the_card(cards, old_music, monkeypatch):
    _r, _sent, make = old_music
    cards(3, 15, 9, uuids=False, gpu_split_indices=[2])
    monkeypatch.setattr(discover, "cards_env", lambda *a, **k: None)
    job = make("m")
    assert (job["cards"], job["device_index"]) == (None, 2)


def test_the_older_music_process_narrows_itself_before_pytorch(cards, monkeypatch):
    import queue

    from localm.media.acestep_v1 import _child as v1_child
    cards(9, 9)
    asked, answers = queue.Queue(), queue.Queue()
    asked.put(("probe", {"cards": {CUDA: "GPU-1"}}))
    asked.put(("shutdown", None))
    monkeypatch.setattr(v1_child, "_probe", lambda: os.environ.get(CUDA))
    monkeypatch.setattr("localm._mp_spawn.install_parent_death_watchdog", lambda: None)
    monkeypatch.setattr("localm._mp_spawn.prepare_localm_process", lambda name: None)
    monkeypatch.setattr("localm._mp_spawn.ignore_interrupt_signals", lambda: None)
    monkeypatch.setattr("localm.debuglog.attach_child_logging", lambda: None)
    v1_child.worker_main(asked, answers, None, job=lambda *a: None)
    assert answers.get_nowait() == ("ok", {"cpu_reason": "GPU-1"})


# --- Vulkan -------------------------------------------------------------------------------------

def _vk(number, name="RTX A4000", bus=None, kind=2, driver=4, luid=None):
    return {"number": number, "name": name, "kind": kind, "driver": driver, "bus": bus, "luid": luid}


def _card(index, bus, *names, **kw):
    return discover.MediaCard(index, bus=bus, listed=tuple({"index": i, "name": n} for i, n in enumerate(names)), **kw)


A4000 = "RTX A4000"


@pytest.mark.parametrize("found, card, number", [
    # by the bus, whatever the order
    ([_vk(0, bus=0x43), _vk(1, bus=0x41), _vk(2, bus=0x42)], _card(1, 0x42, A4000, A4000, A4000), "2"),
    # two drivers show the card: its own one; the translation layer never where another is there
    ([_vk(0, bus=5, driver=23), _vk(1, bus=5, driver=1), _vk(2, bus=5, driver=3)], _card(0, 5, A4000), "2"),
    ([_vk(0, bus=5, driver=23), _vk(1, bus=5, driver=1)], _card(0, 5, A4000), "1"),
    # no bus: by its name, when no other has it
    ([_vk(0, "RX 580"), _vk(1, A4000)], _card(0, 5, A4000, "RX 580"), "1"),
    ([_vk(0), _vk(1)], _card(0, 5, A4000, A4000), None),
    # equal names: by the place only in Vulkan's own order, the integrated graphics left out
    ([_vk(0, "UHD", kind=1), _vk(1), _vk(2)], _card(1, None, A4000, A4000, vulkan_order=True), "2"),
    ([_vk(0), _vk(1), _vk(2)], _card(1, None, A4000, A4000, vulkan_order=True), None),
    # the bus number belongs to two cards: in two PCI domains, or as two devices of one bus
    ([_vk(0, bus=5), dict(_vk(1, bus=5), domain=1)], _card(1, 5, A4000, A4000, shares_bus=True), None),
    ([_vk(0, "RX 580", bus=0), dict(_vk(1, bus=0), device=5)], _card(1, 0, "RX 580", A4000, shares_bus=True), "1"),
    # several cards on one bus, as in a rented virtual machine, in Vulkan's own order
    ([dict(_vk(i, bus=0), device=4 + i) for i in range(3)],
     _card(2, 0, A4000, A4000, A4000, shares_bus=True, vulkan_order=True), "2"),
    # the card is not there
    ([_vk(0, bus=9), _vk(1, bus=8)], _card(0, 5, A4000), None),
    ([], _card(0, 5, A4000), None),
])
def test_a_vulkan_engine_is_shown_the_chosen_card(monkeypatch, found, card, number):
    monkeypatch.setattr(vulkan_cards, "listed", lambda: found)
    assert vulkan_cards.environment(card) == (None if number is None else {"GGML_VK_VISIBLE_DEVICES": number})


def test_the_vulkan_devices_take_their_bus_from_windows_where_the_driver_gives_none(monkeypatch):
    from localm.media.sdcpp import gpureset
    answer = [_vk(0, bus=3), _vk(1, luid="00000001000000ab"), _vk(2, luid="00000000000000ff")]
    said = SimpleNamespace(returncode=0, stdout=json.dumps(answer), stderr="")
    monkeypatch.setattr(vulkan_cards.subprocess, "run", lambda *a, **k: said)
    adapter = SimpleNamespace(luid="0x00000001_0x000000ab", bus=7)
    monkeypatch.setattr(gpureset, "Host", lambda: SimpleNamespace(adapters=lambda: [adapter]))
    assert [d["bus"] for d in vulkan_cards.listed()] == [3, 7, None]
    said.returncode = 1
    assert vulkan_cards.listed() == []


def test_the_number_of_a_vulkan_runtime_is_the_card_it_counts(cards, monkeypatch):
    cards(3, 15, 9, gpu_split_indices=[2])
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: True)
    monkeypatch.setattr(discover, "_native_backend_has_vulkan", lambda: True)
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: [
        {"index": 0, "name": A4000, "free": 9 * GB, "device_id": "0000:43:00.0"},
        {"index": 1, "name": A4000, "free": 3 * GB, "device_id": "0000:41:00.0"},
        {"index": 2, "name": A4000, "free": 15 * GB, "device_id": "0000:42:00.0"}])
    chosen = discover.media_card("cuda")
    assert (chosen.index, chosen.number, chosen.env) == (2, 1, {CUDA: "GPU-1"})
    chosen = discover.media_card("vulkan")
    assert (chosen.index, chosen.bus, chosen.env, chosen.vulkan_order) == (2, 0x42, None, True)
    assert discover.resolve_preferred_device() == 1
    names: list = []
    assert discover.comfy_env(names=names) == {CUDA: "GPU-1"} and names == [f"GPU 2 ({A4000})"]


@pytest.mark.parametrize("free, ticked, order", [
    ((15, 3, 9), [0, 2], [0, 2]), ((3, 15, 9), [0, 2], [2, 0]), ((3, 15, 9), [2, 1, 0], [1, 2, 0])])
def test_the_cards_of_comfyui_are_named_in_the_order_it_counts_them(cards, free, ticked, order):
    cards(*free, gpu_split_indices=ticked)
    names: list = ["old"]
    env = comfy_client.comfy_child_env(cfg.load_config(), names=names)
    assert env[CUDA] == ",".join(f"GPU-{i}" for i in order)
    assert names == [f"GPU {i} ({A4000})" for i in order]


def test_a_card_without_a_number_in_the_settings_is_called_by_its_name(cards, monkeypatch):
    cards(3, 15, gpu_split_indices=[1])
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: True)
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: [])
    assert discover._in_the_settings([{"index": 1, "name": A4000, "pci_bus_id": 0x42}]) == [A4000]


# --- the memory a load may use, and the chat model ------------------------------------------------

def test_the_budget_of_a_picture_model_is_the_one_of_its_card(cards, monkeypatch):
    cards(3, 15)
    gpus = [dict(g, free_scope=discover.FREE_SCOPE_DEVICE) for g in discover.list_gpus()]
    card = discover.MediaCard(0, env={HIP: "0"}, bus=0x41, number=0)

    def budget(card):
        return budgets.vram_budget("rocm", gpus=gpus, status=discover.GPU_PROBE_OK, platform="win32",
                                   devices=[["ROCm0", A4000], ["ROCm1", A4000]], card=card)
    assert (budget(card).setting, budget(card).free) == ("2.50", 3 * GB)
    assert budget(discover.MediaCard(1, env={HIP: "1"}, bus=0x42, number=1)).setting == "14.50"
    assert "not among" in budget(discover.MediaCard(5, env={HIP: "5"}, bus=0x99)).reason
    assert "ROCm1=" in budget(None).setting


def test_the_picture_engine_reloads_on_its_card_and_chooses_anew_for_another_model(cards, pictures):
    r, sent, folder = pictures
    cards(3, 15, 9, gpu_split_indices=[0, 1])
    budgets.reload_ctx(r, {}, "cuda", lambda t: None, runtime_dir=folder)
    r.ensure_loaded("k", folder, {"model_path": "m"})
    cards(15, 3, 9, gpu_split_indices=[0, 1])
    r.ensure_loaded("k with flash attention", folder, {"model_path": "m"})
    assert r.card == 1 and sent[-1][1]["cards"] == {CUDA: "GPU-1"}
    budgets.reload_ctx(r, {}, "cuda", lambda t: None, runtime_dir=folder)
    r.ensure_loaded("k2", folder, {"model_path": "n"})
    assert r.card == 0 and sent[-1][1]["cards"] == {CUDA: "GPU-0"}


def test_a_reload_without_the_budget_stays_on_its_card(cards, pictures):
    r, sent, folder = pictures
    cards(3, 15, 9, gpu_split_indices=[0, 1])
    r.ensure_loaded("k", folder, {"model_path": "m", "max_vram": "14.50"})
    cards(15, 3, 9, gpu_split_indices=[0, 1])
    calls = []

    def generate():
        calls.append(1)
        if len(calls) == 1:
            raise runner.SdBudgetRefused("does not fit")
        return "done"
    assert budgets.call_within_budget(r, generate, lambda ctx: r.ensure_loaded("k", folder, ctx),
                                      lambda t: None) == "done"
    assert (r.card, sent[-1][1]["cards"], sent[-1][1]["ctx"]) == (1, {CUDA: "GPU-1"}, {"model_path": "m"})


def test_a_chosen_card_that_cannot_be_told_is_named_in_the_log(cards, monkeypatch, caplog):
    cards(9, 9, main_gpu_index=1)
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: True)
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: None)
    assert discover.comfy_env() is None
    assert "GPU 1 of the settings could not be told apart" in caplog.text
    caplog.clear()
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)
    monkeypatch.setattr(discover, "_driver_numbered", lambda gpus: True)
    assert discover.media_card("rocm") == discover.MediaCard()
    assert "cannot be told apart, because PyTorch did not answer" in caplog.text
    assert discover.media_card("vulkan").index == 1


def test_the_question_whether_the_chat_model_goes_is_asked_of_the_card_the_job_uses(cards, monkeypatch):
    from localm import vram
    cards(4, 23, gpu_split_indices=[0, 1])
    gpus = discover.list_gpus()
    monkeypatch.setattr(discover, "list_gpus", lambda *a, return_status=False, **k:
                        (gpus, discover.GPU_PROBE_OK) if return_status else gpus)
    monkeypatch.setattr(discover, "applied_split_device_count", lambda c: 2)
    monkeypatch.setattr(discover, "picture_cards", lambda gpus, s: gpus)

    def short(held, need=14):
        return vram.media_single_device_shortfall({"vram_estimate_bytes": need * GB, "held": held})
    assert short(None) is None
    assert short((0, 6 * GB))["index"] == 0
    assert short((0, 14 * GB)) is None, "what the job's model holds already is no memory it still needs"
    assert short((7, 6 * GB)) is None, "a card that is no longer chosen is not the job's"


def test_an_engine_says_what_it_holds(cards, pictures, song, tmp_path):
    r, _sent, folder = pictures
    model = tmp_path / "m.gguf"
    model.write_bytes(b"12345")
    cards(3, 15, gpu_split_indices=[1])
    assert r.held() is None and server.held() is None
    r.ensure_loaded("k", folder, {"model_path": str(model), "vae_path": str(model), "steps": 3})
    assert r.held() == (1, 5)
    r.ensure_loaded("k2", folder, {"model_path": str(model), "max_vram": f"{3 / GB:.12f}"})
    assert r.held() == (1, 3)
    song("cuda")
    assert server.held() == (1, 0)


# --- ComfyUI ------------------------------------------------------------------------------------

@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("choice, shown", [
    ({}, None), ({"gpu_split_indices": [2]}, "GPU-2"), ({"main_gpu_index": 1}, "GPU-1"),
    ({"gpu_split_indices": [0, 2]}, "GPU-2,GPU-0"),
])
def test_a_comfyui_started_by_localm_sees_the_chosen_cards_only(cards, monkeypatch, managed, choice, shown):
    from localm.media import comfy_client
    cards(3, 15, 9, **choice)
    monkeypatch.setattr(managed_comfy, "managed_comfy_active", lambda c=None: managed)
    monkeypatch.setattr(comfy_client, "_amd_rocm_launch_env", lambda: None)
    env = comfy_client.comfy_child_env(cfg.load_config())
    assert env.get(CUDA) == shown
    assert "device" not in managed_comfy.managed_comfy_launch_cmd()


def test_the_terminal_and_the_music_page_name_the_card_the_same_way(monkeypatch):
    import inspect

    import localm.cli.maintenance  # noqa: F401
    from localm.media.koboldcpp import cli
    from localm.plugins.builtin.music.backends import native
    assert cli.choose_card is discover.media_card
    assert "choose_card=media_card" in inspect.getsource(native._generate)
    assert "choose_card=media_card" in inspect.getsource(native._generate_v1)


# --- the card an engine is restricted to --------------------------------------------------------

@pytest.mark.parametrize("env, lies_on", [({CUDA: "GPU-1"}, 1), (None, None)],
                         ids=["shown that card alone", "not restricted"])
def test_the_picture_engine_notes_the_card_it_is_restricted_to(cards, pictures, env, lies_on):
    r, _sent, folder = pictures
    cards(3, 15, 9, gpu_split_indices=[1])
    r._start_on(folder, discover.MediaCard(index=1, env=env))
    assert (r.card, r.lies_on) == (1, lies_on)
    r.shutdown()
    assert r.lies_on is None


def test_the_older_music_engine_notes_the_card_it_is_restricted_to(cards, old_music):
    r, _sent, make = old_music
    cards(3, 15, 9, gpu_split_indices=[2])
    make("m")
    assert r.lies_on == 2
    r.shutdown()
    assert r.lies_on is None


def test_koboldcpp_notes_the_card_it_is_restricted_to(cards, song):
    cards(3, 15, 9, gpu_split_indices=[2])
    assert song("cuda")[-1].lies_on == 2
    assert server.lies_on() == 2
    assert server._restricted_to(5, None, None) is None and server._restricted_to(None, 1, None) is None
