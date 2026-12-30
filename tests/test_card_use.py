# SPDX-License-Identifier: AGPL-3.0-or-later
"""An engine process is shown the cards of its load and no other one.

The computer has three or four equal NVIDIA cards that differ only in their PCI bus. The
runtime's own list has them in another order than the driver's numbers where a test says so."""

import contextlib
import os
import queue
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from localm import card_code, card_use, discover
from localm.inference.backends.llamacpp import _loader

GIB = 1024 ** 3
CUDA, HIP, ROCR = "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    for name in (CUDA, HIP, ROCR):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(card_use, "_entered", False)
    # PyTorch counts as not loaded for card_use alone; the rest of the process keeps its own.
    monkeypatch.setattr(card_use, "sys", SimpleNamespace(modules={k: v for k, v in sys.modules.items() if k != "torch"}))
    monkeypatch.setattr(card_code, "answer", lambda *a, **k: {})
    monkeypatch.setattr(discover, "_llama_engine", lambda: None)


def _bus(card):
    return f"0000:{0x41 + card:02x}:00.0"


@contextlib.contextmanager
def _computer(free=(15, 15, 15), cfg=None, runtime="ggml-cuda.so", order=None, inside=False):
    """A computer with one card per entry of *free* (GiB); *order*: the cards in the runtime's order;
    *inside*: graphics inside the processor too, with the number after the last card."""
    readings = [{"index": i, "name": "RTX A4000", "total": 16 * GIB, "free": int(f * GIB), "integrated": False,
                 "free_scope": discover.FREE_SCOPE_DEVICE, "pci_bus_id": 0x41 + i} for i, f in enumerate(free)]
    registry = [{"index": k, "name": f"CUDA{k}", "description": "RTX A4000", "type": _loader.GGML_DEV_TYPE_GPU,
                 "total": 16 * GIB, "free": readings[c]["free"], "device_id": _bus(c)}
                for k, c in enumerate(order or range(len(free)))]
    if inside:
        readings.append({**readings[0], "index": len(free), "name": "Radeon Graphics", "integrated": True, "pci_bus_id": 0x0b})
    settings = {"gpu_split_indices": None, "gpu_split_ratios": None, "main_gpu_index": None, **(cfg or {})}

    def cards(*a, return_status=False, **k):
        return (readings, discover.GPU_PROBE_OK) if return_status else readings
    discover._LLAMA_SLOTS_CACHE.clear()
    with mock.patch.object(discover, "list_gpus", side_effect=cards), \
            mock.patch.object(discover, "last_gpu_reading", return_value=readings), \
            mock.patch.object(discover, "_native_backend_ggml_names", return_value=[runtime]), \
            mock.patch.object(_loader, "gpu_devices_isolated", return_value=registry), \
            mock.patch.object(_loader, "probe_daemon_running", return_value=True), \
            mock.patch.object(_loader, "stop_probe_daemon"), \
            mock.patch("localm.config.load_config", return_value=settings):
        yield readings
    discover._LLAMA_SLOTS_CACHE.clear()


def _device(card, **more):
    return {"slot": card, "index": card, "name": "RTX A4000", "device_id": _bus(card), "units": 1, **more}


# --- the parent says what the process sees ---------------------------------------------------

@pytest.mark.parametrize("before, chosen, after", [
    (None, [1], "1"),
    (None, [3, 0], "3,0"),
    ("3,2,1,0", [0], "3"),
    ("GPU-a,GPU-b,GPU-c", [2, 0], "GPU-c,GPU-a"),
])
def test_the_cards_are_named_by_their_place_in_the_value_from_outside(monkeypatch, before, chosen, after):
    if before is not None:
        monkeypatch.setenv(CUDA, before)
    with _computer((15,) * 4):
        seen, env = discover.shown_cards([_device(c) for c in chosen])
    assert env == {CUDA: after}
    assert [d["slot"] for d in seen] == list(range(len(chosen)))
    assert [d["device_id"] for d in seen] == [_bus(c) for c in chosen]


def test_a_cuda_runtime_with_an_order_of_its_own_is_followed():
    with _computer((15,) * 3, order=[2, 0, 1]):
        devices, _ = discover.gguf_split_devices({"gpu_split_indices": [0]}, least=1)
        seen, env = discover.shown_cards([{**devices[0], "units": 1}])
    assert env == {CUDA: "1"}, "card 0 is the runtime's second one"
    assert seen[0]["device_id"] == _bus(0)


def test_a_value_from_outside_that_is_too_short_hides_nothing(monkeypatch):
    monkeypatch.setenv(CUDA, "0,1")
    with _computer((15,) * 3):
        devices = [_device(2)]
        assert discover.shown_cards(devices) == (devices, None)


def test_cards_beside_one_the_engine_has_no_code_for_count_without_it(monkeypatch):
    monkeypatch.setattr(card_code, "answer", lambda *a, **k: {"unfit": [["GTX 980"]], "show": "GPU-new1,GPU-new2"})
    with _computer((15,) * 3):
        assert discover.shown_cards([_device(1)])[1] == {CUDA: "GPU-new2"}


def test_an_amd_card_goes_by_the_number_of_hip(monkeypatch):
    with _computer(runtime="ggml-hip.so"):
        assert discover.shown_cards([_device(1, index=2)])[1] == {HIP: "2", CUDA: None}
        monkeypatch.setenv(HIP, "1,0,2")
        assert discover.shown_cards([_device(1, index=2)])[1] == {HIP: "2"}
        assert discover.shown_cards([_device(1, own_number=True)])[1] is None, "the driver's own number is not HIP's"


def test_vulkan_reads_no_such_variable():
    with _computer(runtime="ggml-vulkan.so"):
        devices = [_device(2)]
        assert discover.shown_cards(devices) == (devices, None)


# --- the process narrows itself --------------------------------------------------------------

def test_the_process_sees_only_its_cards_and_nothing_hides_them_again(monkeypatch):
    monkeypatch.setenv(CUDA, "GPU-a,GPU-b")
    card_use.enter({HIP: "1", CUDA: None})
    assert (os.environ[HIP], CUDA in os.environ) == ("1", False)
    monkeypatch.setattr(card_code, "answer", lambda *a, **k: {"unfit": [1], "show": "GPU-other"})
    card_code.hide_unfit_cards(SimpleNamespace(maker="amd"))
    assert os.environ[HIP] == "1"


def test_nothing_chosen_leaves_the_process_as_it_is(monkeypatch):
    monkeypatch.setenv(CUDA, "1,0")
    card_use.enter(None)
    assert os.environ[CUDA] == "1,0" and not card_use.entered()


def test_a_process_whose_engine_is_loaded_is_refused(monkeypatch):
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    with pytest.raises(RuntimeError, match="engine is loaded"):
        card_use.enter({CUDA: "1"})
    assert CUDA not in os.environ


def _run_child(monkeypatch, main, load, target):
    """Run a worker's own loop in this process for one load; the environment *target* was built in."""
    for name in ("install_parent_death_watchdog", "ignore_interrupt_signals", "suppress_native_error_dialogs"):
        monkeypatch.setattr(f"localm._mp_spawn.{name}", lambda: None)
    monkeypatch.setattr("localm._mp_spawn.prepare_localm_process", lambda *a, **k: None)
    monkeypatch.setattr("localm.debuglog.attach_child_logging", lambda: None)
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: False)
    seen = {}

    class Loaded:
        dim, declared_pooling, pooling_type, n_ctx = 1, None, 1, 512
        pipeline, sample_rate, encoder_sample_rate, projector_on_gpu = 1, 1, 1, True

        def __init__(self, *a, **k):
            seen.update({v: os.environ.get(v) for v in (CUDA, HIP, ROCR)}, params=k)

        def load(self):
            return {}

        def close(self):
            pass
    monkeypatch.setattr(target, Loaded)
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    monkeypatch.delitem(__import__("sys").modules, "torch")
    req, resp, third = queue.Queue(), queue.Queue(), queue.Queue()
    req.put(("load", load))
    req.put(None)
    try:
        main(req, resp, third)
    finally:
        third.put(None)
    assert resp.get_nowait()[0] == "ok"
    return seen


@pytest.mark.parametrize("gpu, value", [(True, "2"), (False, "-1")])
def test_each_llama_cpp_process_is_narrowed_before_its_model(monkeypatch, gpu, value):
    from localm.inference import _embedder_runner, _speech_runner
    from localm.inference.backends.llamacpp import _runner
    cards = {CUDA: "2"}
    chat = {"model_path": "m", "n_gpu_layers": 99 if gpu else 0, "cards": dict(cards)}
    other = {"model_path": "m", "cpu_only": not gpu, "cards": dict(cards)}
    for main, load, target in (
            (_runner._runner_main, chat, "localm.inference.backends.llamacpp._worker.GgufWorker"),
            (lambda q, r, c: _embedder_runner._runner_main(q, r), other, "localm.inference.embedder.GGUFEmbedder"),
            (_speech_runner._runner_main, {**other, "mmproj_path": "p"},
             "localm.inference.backends.llamacpp.mtmd_gen.SpeechSynthesizer")):
        with monkeypatch.context() as m:
            m.setattr(card_use, "_entered", False)
            m.delenv(CUDA, raising=False)
            seen = _run_child(m, main, load, target)
        assert seen[CUDA] == value, target
        assert "cards" not in seen["params"]
        for name in (CUDA, HIP, ROCR):
            os.environ.pop(name, None)


# --- the search model, a reranker and speech lie on the chosen cards ----------------------------

@pytest.mark.parametrize("cfg, cards", [
    ({"gpu_split_indices": [1]}, [(1, 5 * 1024)]),
    ({"main_gpu_index": 1}, [(1, 5 * 1024)]),
    ({"gpu_split_indices": [2, 0]}, [(2, 12 * 1024), (0, 9 * 1024)]),
    ({"gpu_split_indices": [2, 0], "main_gpu_index": 1}, [(2, 12 * 1024), (0, 9 * 1024)]),
    ({"gpu_split_indices": [2, 0], "gpu_split_ratios": [1, 3]}, [(2, 1), (0, 3)]),
    ({"gpu_split_indices": [7, 0]}, [(0, 9 * 1024)]),
])
def test_the_chosen_cards_and_what_each_gets(cfg, cards):
    with _computer((9, 5, 12), cfg):
        assert [(d["index"], d["units"]) for d in discover.chosen_cards()] == cards


@pytest.mark.parametrize("cfg, free", [({}, (15, 15, 15)), ({"gpu_split_indices": [0]}, (15,)), ({"gpu_split_indices": [7]}, (15, 15, 15))])
def test_without_a_choice_the_engine_divides_over_every_card(cfg, free):
    with _computer(free, cfg):
        assert discover.chosen_cards() is None


def test_main_gpu_inside_the_processor_leaves_the_cards_to_the_engine():
    with _computer(cfg={"main_gpu_index": 3}, inside=True):
        assert discover.chosen_cards() is None
    with _computer(cfg={"gpu_split_indices": [3]}, inside=True):
        assert discover.chosen_cards() is None
    with _computer(cfg={"gpu_split_indices": [3, 0]}, inside=True), pytest.raises(discover.GpuSplitConfigError):
        discover.chosen_cards()


@pytest.mark.parametrize("cfg, free", [({"main_gpu_index": 1}, 5), ({}, 26)])
def test_the_search_model_is_measured_against_the_cards_it_goes_on(monkeypatch, cfg, free):
    from localm.inference.embedder import IsolatedEmbedder
    monkeypatch.setattr(IsolatedEmbedder, "_idle_vram_cap", classmethod(lambda cls, total: None))
    with _computer((9, 5, 12), cfg), mock.patch.object(_loader, "native_lib_loaded", return_value=False):
        assert IsolatedEmbedder._split_free_total_bytes()[0] == free * GIB


def test_main_gpu_beside_other_choices_does_not_count_alone_for_a_chat_model():
    with _computer(cfg={"main_gpu_index": 1}):
        assert discover.chosen_cards() is None


@pytest.mark.parametrize("cfg, lead", [({}, 2), ({"main_gpu_index": 0}, 0), ({"main_gpu_index": 1}, 2)])
def test_what_lies_on_one_card_goes_on_main_gpu_or_the_emptiest(cfg, lead):
    with _computer(cfg=cfg):
        assert discover.leading_card([_device(0, free=5), _device(2, free=9)])["index"] == lead


def _embedder(tmp_path, monkeypatch, **computer):
    from localm.inference import embedder
    got = {}

    class Runner:
        def spawn_and_load(self, params, timeout=None):
            got.update(params)
            return {"dim": 3, "n_ctx": 512}
    monkeypatch.setattr("localm.inference._embedder_runner.EmbedderRunner", Runner)
    monkeypatch.setattr(discover, "left_out_note", lambda: "")
    path = tmp_path / "search.gguf"
    path.write_bytes(b"\0" * 4096)
    with _computer(**computer):
        embedder.IsolatedEmbedder(str(path))
    return got


def test_the_search_model_is_handed_the_chosen_card_and_no_split(tmp_path, monkeypatch):
    got = _embedder(tmp_path, monkeypatch, cfg={"gpu_split_indices": [1]})
    assert got["cards"] == {CUDA: "1"}
    assert [(d["slot"], d["device_id"]) for d in got["gpu_devices"]] == [(0, _bus(1))]
    assert got["gpu_split_ratios"] is None and "main_gpu" not in got


@pytest.mark.parametrize("free", [(15,), (15, 15, 15)])
def test_the_search_model_without_a_choice_is_loaded_as_before(tmp_path, monkeypatch, free):
    got = _embedder(tmp_path, monkeypatch, free=free)
    assert "cards" not in got and "gpu_devices" not in got


def test_the_search_model_is_divided_over_the_chosen_cards_only(tmp_path, monkeypatch):
    got = _embedder(tmp_path, monkeypatch, free=(9, 5, 12), cfg={"gpu_split_indices": [2, 0]})
    assert got["cards"] == {CUDA: "2,0"}
    assert [(d["slot"], d["device_id"], d["units"]) for d in got["gpu_devices"]] == [
        (0, _bus(2), 12 * 1024), (1, _bus(0), 9 * 1024)]


def test_speech_is_handed_the_chosen_card(tmp_path, monkeypatch):
    from localm.inference import speech
    got = {}

    class Runner:
        def spawn_and_load(self, params):
            got.update(params)
            return {"sample_rate": 1, "encoder_sample_rate": 1, "projector_on_gpu": True}
    monkeypatch.setattr("localm.inference._speech_runner.SpeechRunner", Runner)
    for name in ("s.gguf", "p.gguf"):
        (tmp_path / name).write_bytes(b"\0" * 64)
    model = speech.SpeechModel("s", str(tmp_path / "s.gguf"), str(tmp_path / "p.gguf"))
    with _computer(cfg={"gpu_split_indices": [2]}):
        speech.SpeechEngine(model, n_gpu_layers=99)
        assert got["cards"] == {CUDA: "2"} and got["gpu_devices"][0]["device_id"] == _bus(2)
        got.clear()
        speech.SpeechEngine(model, n_gpu_layers=0)
        assert "cards" not in got
    with _computer(cfg={"gpu_split_indices": [2, 0], "main_gpu_index": 0}):
        speech.SpeechEngine(model, n_gpu_layers=99)
        assert got["cards"] == {CUDA: "2,0"} and got["main_gpu"] == 1, "its second file goes on the main card"
    got.clear()
    with _computer():
        speech.SpeechEngine(model, n_gpu_layers=99)
        assert "cards" not in got and "gpu_devices" not in got


@pytest.mark.parametrize("module, make", [
    ("localm.inference.embedder", lambda m, d: m.GGUFEmbedder("m.gguf", gpu_devices=d)),
    ("localm.inference.backends.llamacpp.mtmd_gen", lambda m, d: m.SpeechSynthesizer("m.gguf", "p.gguf", n_gpu_layers=99, gpu_devices=d)),
])
def test_the_process_gives_llama_cpp_exactly_the_cards_of_the_list(monkeypatch, module, make):
    import importlib

    from localm.inference.backends.llamacpp import _api, mtmd
    m = importlib.import_module(module)
    params = SimpleNamespace(n_gpu_layers=0, main_gpu=0, split_mode=1, tensor_split=None, devices=None, use_mmap=True)
    api = mock.MagicMock()
    api.llama_model_default_params.return_value = params
    api.llama_model_load_from_file.return_value = None
    monkeypatch.setattr("localm.inference.backends.llamacpp._api", api)
    monkeypatch.setattr(m, "api", api, raising=False)
    monkeypatch.setattr(mtmd, "_load_lib", mock.MagicMock())
    monkeypatch.setattr(m, "bind_generation_api", mock.MagicMock(), raising=False)
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: None)
    given = []
    monkeypatch.setattr(discover, "apply_gpu_devices", lambda mp, d: given.append(d))
    monkeypatch.setattr(discover, "apply_main_gpu", lambda *a, **k: given.append("main"))
    devices = [_device(0)]
    with pytest.raises((RuntimeError, m.SpeechUnavailable if hasattr(m, "SpeechUnavailable") else RuntimeError)):
        make(m, devices)
    assert given == [devices]
    assert _api is not None


@pytest.mark.parametrize("main_gpu, card", [(1, 1), (None, 0)])
def test_the_second_file_of_speech_goes_on_the_card_it_is_given(monkeypatch, main_gpu, card):
    from localm.inference.backends.llamacpp import mtmd, mtmd_gen
    api = mock.MagicMock()
    api.llama_model_default_params.return_value = SimpleNamespace(n_gpu_layers=0, main_gpu=0, use_mmap=True)
    monkeypatch.setattr(mtmd_gen, "api", api)
    monkeypatch.setattr(mtmd_gen, "bind_generation_api", mock.MagicMock())
    monkeypatch.setattr(mtmd, "_load_lib", mock.MagicMock())
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: None)
    monkeypatch.setattr(discover, "apply_gpu_devices", lambda mp, d: None)
    opened = mock.MagicMock(side_effect=RuntimeError("opened"))
    monkeypatch.setattr(mtmd, "MtmdContext", opened)
    with pytest.raises(RuntimeError, match="opened"):
        mtmd_gen.SpeechSynthesizer("m.gguf", "p.gguf", n_gpu_layers=99, main_gpu=main_gpu,
                                   gpu_devices=[_device(0), _device(1)])
    assert opened.call_args.kwargs["gpu_index"] == card


# --- a chat model on one of several cards ------------------------------------------------------

def _chat(tmp_path, computer, **settings):
    from localm.config import DEFAULT_CONFIG
    from tests.test_gpu_placement import TestBackendLoad
    backend = TestBackendLoad()._backend(tmp_path)
    got = {}

    def spawn(runner, params, cancel_event=None, timeout=None, on_progress=None):
        got.update(params)
        return {"n_layers": 8}
    with _computer(cfg={**DEFAULT_CONFIG, "ctx_auto": False, **settings}, **computer), \
            mock.patch.object(_loader, "native_lib_loaded", return_value=False), \
            mock.patch("localm.inference.backends.llamacpp._runner.ModelRunner.spawn_and_load", spawn), \
            mock.patch("localm.model_meta.store_n_layers"):
        backend.effective_gpu_layers = backend._effective_gpu_layers()
        backend._load_native()
    return backend, got


@pytest.mark.parametrize("card", [0, 1, 3])
def test_a_chat_model_with_one_chosen_card_sees_only_that_one(tmp_path, card):
    backend, got = _chat(tmp_path, {"free": (15,) * 4}, gpu_split_indices=[card])
    assert got["cards"] == {CUDA: str(card)}
    assert [(d["slot"], d["device_id"]) for d in got["gpu_devices"]] == [(0, _bus(card))]
    assert got["main_gpu"] == 0 and got["gpu_split_ratios"] is None
    assert backend.load_gpu_index == card


@pytest.mark.parametrize("card", [0, 2])
def test_a_chat_model_with_a_main_card_alone_sees_only_that_one(tmp_path, card):
    backend, got = _chat(tmp_path, {"free": (15,) * 4}, main_gpu_index=card)
    assert got["cards"] == {CUDA: str(card)}
    assert [(d["slot"], d["device_id"]) for d in got["gpu_devices"]] == [(0, _bus(card))]
    assert backend.load_gpu_index == card


@pytest.mark.parametrize("cfg, free, chosen", [
    ({"main_gpu_index": 1}, (9, 5), [1]), ({"main_gpu_index": 0}, (9,), None), ({}, (9, 5), None),
    ({"main_gpu_index": 1, "gpu_split_indices": [0, 1]}, (9, 5), [0, 1])])
def test_the_main_card_as_the_only_choice_is_the_only_card(cfg, free, chosen):
    with _computer(free, cfg):
        discover.list_gpus()
        got = discover.llama_settings(dict(cfg), [{"index": i, "total": 1, "free": 1} for i in range(len(free))])
        assert got.get("gpu_split_indices") == chosen


def test_experts_go_to_ram_by_themselves_with_one_chosen_card(monkeypatch):
    from localm import config
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    for ticked, two in (([1], False), ([0, 1], True), (None, False)):
        monkeypatch.setattr(config, "load_config", lambda t=ticked: {"gpu_split_indices": t})
        assert VramSizingMixin._gpu_split_configured() is two


def test_a_chat_model_over_two_of_four_cards_sees_those_two_in_order(tmp_path):
    _, got = _chat(tmp_path, {"free": (15,) * 4}, gpu_split_indices=[3, 0], main_gpu_index=0)
    assert got["cards"] == {CUDA: "3,0"}
    assert [(d["slot"], d["device_id"]) for d in got["gpu_devices"]] == [(0, _bus(3)), (1, _bus(0))]
    assert got["main_gpu"] == 1, "the picture reader goes on the main card, the second one here"


@pytest.mark.parametrize("main, cards", [(None, (2, 3)), (3, (3,)), (0, (2, 3))])
def test_the_picture_reader_goes_on_the_card_it_was_planned_on(tmp_path, monkeypatch, main, cards):
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(VramSizingMixin, "_projector_vram_bytes", lambda self: 6 * 1024 ** 3)
    backend, got = _chat(tmp_path, {"free": (5, 9, 15, 15)}, gpu_split_indices=[0, 1, 2, 3], main_gpu_index=main)
    placed = backend._gpu_placement
    assert placed.projector.index in cards
    shown = [d["device_id"] for d in got["gpu_devices"]]
    assert shown[got["main_gpu"]] == _bus(placed.projector.index)


@pytest.mark.parametrize("ratios, units", [(None, [15 * 1024, 9 * 1024]), ([3, 1], [3, 1])])
def test_a_model_whose_layers_cannot_be_read_stays_on_the_chosen_cards(tmp_path, monkeypatch, ratios, units):
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(VramSizingMixin, "_placement_units", lambda self, kv_tokens=None: None)
    backend, got = _chat(tmp_path, {"free": (9, 15, 15)}, gpu_split_indices=[2, 0], gpu_split_ratios=ratios)
    assert got["cards"] == {CUDA: "2,0"}
    assert [(d["device_id"], d["units"]) for d in got["gpu_devices"]] == [(_bus(2), units[0]), (_bus(0), units[1])]
    assert got["main_gpu"] == 0
    shown = backend.applied_gpu_split
    assert shown["source"] == ("pinned" if ratios else "auto")
    assert [(d["index"], d["share"]) for d in shown["devices"]] == [(2, units[0] / sum(units)), (0, units[1] / sum(units))]


def test_a_model_whose_layers_cannot_be_read_is_loaded_as_before_without_a_choice(tmp_path, monkeypatch):
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(VramSizingMixin, "_placement_units", lambda self, kv_tokens=None: None)
    _, got = _chat(tmp_path, {"free": (9, 15, 15)})
    assert "cards" not in got and "gpu_devices" not in got


def test_a_chat_model_on_a_computer_with_one_card_is_loaded_as_before(tmp_path):
    _, got = _chat(tmp_path, {"free": (15,)})
    assert "cards" not in got and "gpu_devices" not in got
