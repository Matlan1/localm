# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures, video, music and a ComfyUI started by localm see the chosen graphics cards only."""

import json
import os
from types import SimpleNamespace

import pytest

import localm.config as cfg
from localm import card_code, card_use, discover
from localm.media import managed_comfy
from localm.media.koboldcpp import music, server
from localm.media.sdcpp import _child, runner, runtime

GB = 1024 ** 3
CUDA, HIP = "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"
MODELS = server.ModelSet("t", "d", "v")


@pytest.fixture
def cards(monkeypatch):
    """``cards(free per card in GB, uuids=True, **choice)``: a computer with these equal NVIDIA cards."""
    monkeypatch.setattr(card_use, "_entered", False)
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
    assert discover.resolve_preferred_device(cfg.load_config(), keep=0) == 0


def test_a_card_the_engine_cannot_use_is_not_taken(cards, monkeypatch):
    cards(15, 9, gpu_split_indices=[0, 1])
    monkeypatch.setattr(card_code, "unfit_cards", lambda *a, **k: [SimpleNamespace(bus=0x41)])
    assert discover.media_card("cuda", engine=object()).index == 1


def test_a_vulkan_engine_gets_the_number_and_no_environment(cards):
    cards(3, 15, gpu_split_indices=[1])
    assert discover.media_card("vulkan")[:2] == (1, None)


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
    r.ensure_loaded("k2", folder, {"model_path": "n"})
    assert sent[-1][1]["cards"] == {CUDA: "GPU-0"}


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

    def make(backend, choose_card=discover.media_card):
        music.generate_wav({}, backend, {}, plan=False, choose_card=choose_card)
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


@pytest.mark.parametrize("backend, uuids, device", [("vulkan", True, 1), ("cuda", False, 1), ("cpu", True, None)])
def test_koboldcpp_is_given_the_number_where_no_id_names_the_card(cards, song, backend, uuids, device):
    cards(3, 15, uuids=uuids, gpu_split_indices=[1])
    keys = song(backend)
    assert (keys[-1].device, keys[-1].env) == (device, None)
    song(backend)
    assert len(keys) == 1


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


def test_the_older_music_engine_stays_on_its_card(cards, monkeypatch, tmp_path):
    from localm.media.acestep_v1 import runner as v1
    cards(3, 15, gpu_split_indices=[0, 1])
    r = v1.V1Runner()
    monkeypatch.setattr(v1, "check_request", lambda request: None)
    monkeypatch.setattr(v1, "check_dependencies", lambda **k: None)
    monkeypatch.setattr("localm.media.acestep_v1.parts.source_bytes", lambda s: 1)
    monkeypatch.setattr("localm.media.acestep_v1.engine.estimate_bytes", lambda n: 1)
    monkeypatch.setattr(r, "is_alive", lambda: True)
    monkeypatch.setattr(r, "_wait", lambda *a: {})
    r._req_q, r._cancel = SimpleNamespace(put=lambda m: None), SimpleNamespace(clear=lambda: None)
    r.generate("m", {}, str(tmp_path / "o.wav"), device_index=1)
    assert r.card == 1
    cards(15, 3, gpu_split_indices=[0, 1])
    assert discover.resolve_preferred_device(cfg.load_config(), keep=r.card) == 1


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
    assert "keep=shared.runner.card" in inspect.getsource(native._generate_v1)
    assert json.dumps(discover.MediaCard()._asdict())
