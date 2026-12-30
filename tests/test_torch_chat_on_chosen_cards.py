# SPDX-License-Identifier: AGPL-3.0-or-later
"""Transformers and ExLlama models lie on the chosen graphics cards only, each with its part."""

import json
import os
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import localm.config as cfg
from localm import card_code, card_use, discover
from localm.inference.backends import _hf_worker, hf
from localm.plugins.builtin.exllama import backend as exl
from localm.plugins.builtin.exllama import worker as exl_worker

GB = 1024 ** 3
CUDA, HIP = "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"


@pytest.fixture
def cards(monkeypatch):
    """``cards(free per card in GB, uuids=True, **choice)``: a computer with these equal cards."""
    monkeypatch.setattr(card_use, "_entered", False)
    monkeypatch.setattr(_hf_worker, "_CARDS", None)
    # PyTorch counts as not loaded for card_use alone; the rest of the process keeps its own.
    monkeypatch.setattr(card_use, "sys", SimpleNamespace(modules={k: v for k, v in sys.modules.items() if k != "torch"}))
    for name in (CUDA, HIP):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: False)

    def make(*free, uuids=True, status=discover.GPU_PROBE_OK, numbering=None, **choice):
        listed = [{"index": i, "name": "RTX A4000", "free": f * GB, "total": 24 * GB, "pci_bus_id": 0x41 + i,
                   **({"numbering": numbering} if numbering else {})} for i, f in enumerate(free)]
        asked = []

        def list_gpus(*a, return_status=False, **k):
            asked.append(1)
            return (list(listed), status) if return_status else list(listed)
        monkeypatch.setattr(discover, "list_gpus", list_gpus)
        monkeypatch.setattr(card_code, "nvidia_ids",
                            lambda: {0x41 + i: f"GPU-{i}" for i in range(len(free))} if uuids else {})
        monkeypatch.setattr(cfg, "load_config", lambda: {"vram_overhead_mb": 0, **choice})
        return asked
    return make


# --- which cards --------------------------------------------------------------------------------

@pytest.mark.parametrize("choice, chosen, shares", [
    ({}, [], []),
    ({"gpu_split_indices": [2]}, [2], [None]),
    ({"main_gpu_index": 1}, [1], [None]),
    ({"gpu_split_indices": [2, 0], "main_gpu_index": 1}, [2, 0], [None, None]),
    ({"gpu_split_indices": [2, 0], "gpu_split_ratios": [3, 1]}, [2, 0], [3, 1]),
    ({"gpu_split_indices": [2, 0], "gpu_split_ratios": [3]}, [2, 0], [None, None]),
    ({"gpu_split_indices": [2, 9, 0], "gpu_split_ratios": [3, 5, 1]}, [2, 0], [3, 1]),
    ({"gpu_split_indices": [9]}, [], []),
])
def test_the_cards_of_a_pytorch_model(cards, choice, chosen, shares):
    asked = cards(9, 9, 9, **choice)
    found, env = discover.torch_cards("cuda")
    assert ([c["index"] for c in found], [c["share"] for c in found]) == (chosen, shares)
    assert env == ({CUDA: ",".join(f"GPU-{i}" for i in chosen)} if chosen else None)
    assert choice or asked == [], "without a choice no card is asked"


def test_on_a_rocm_build_the_cards_are_named_by_their_place(cards, monkeypatch):
    cards(9, 9, 9, 9, uuids=False, gpu_split_indices=[3, 1])
    monkeypatch.setenv(HIP, "4,5,6,7")
    assert discover.torch_cards("rocm")[1] == {HIP: "7,5"}


@pytest.mark.parametrize("state, said", [
    ({"status": discover.GPU_PROBE_TIMEOUT}, "no fresh GPU reading"),
    ({"numbering": discover.GPU_NUMBERING_NVIDIA_SMI}, "nvidia-smi numbers the GPUs its own way"),
])
def test_cards_that_cannot_be_told_are_not_guessed(cards, caplog, state, said):
    cards(9, 9, gpu_split_indices=[1], **state)
    assert discover.torch_cards("cuda") == ([], None)
    assert said in caplog.text


def test_one_card_is_left_alone(cards):
    cards(9, main_gpu_index=0)
    assert discover.torch_cards("cuda") == ([], None)


def test_the_shares_follow_a_runtime_that_numbers_the_cards_itself(cards, monkeypatch):
    cards(9, 9, 9, gpu_split_indices=[0, 2], gpu_split_ratios=[3, 1])
    monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: True)
    monkeypatch.setattr(discover, "native_gpu_devices", lambda: [
        {"index": i, "name": "RTX A4000", "device_id": f"0000:{bus}:00.0"} for i, bus in enumerate((43, 41, 42))])
    found, env = discover.torch_cards("cuda")
    assert [(c["index"], c["share"]) for c in found] == [(2, 3), (1, 1)] and env == {CUDA: "GPU-2,GPU-1"}


# --- how much each gets -------------------------------------------------------------------------

@pytest.mark.parametrize("need, free, shares, caps", [
    (30, [20, 20, 20], None, [11, 11, 20]),          # as much free, as much to do
    (30, [40, 10, 10], None, [21, 6, 10]),           # by what each has free
    (30, [20, 20, 20], [4, 1, 1], [20, 6, 20]),      # by the typed shares, never more than is free
    (28, [20, 20], [1, 2], [10, 20]),
    (30, [9, 9, 9], None, None),                     # no room
    (30, [5, 28, 2], [1, 1, 1], None),               # a card without the room for its part
    (4, [0.5, 9, 9], None, None),                    # a card an engine would pass over
    (0, [9, 9], None, None),
    (30, [0, 0], None, None),
])
def test_the_part_of_each_card(need, free, shares, caps):
    assert card_use.divide(need, free, shares, 1) == caps


@pytest.mark.parametrize("free, shares, caps", [
    ([40, 40, 40], [1, 1, 1], [16, 11, 40]),         # half a layer above the part, the first also a piece
    ([40, 40, 40], [4, 1, 1], [26, 6, 40]),
    ([29, 30, 30], [1, 1, 1], [20, 20, 30]),         # a card without the room for what the others leave
])
def test_the_parts_lie_close_to_the_shares_where_there_is_room(free, shares, caps):
    assert card_use.divide(30, free, shares, 10, 2) == caps


def test_the_largest_layer_is_told_from_a_larger_single_tensor(tmp_path):
    assert [round(x / GB, 1) for x in _hf_worker._weight_sizes(str(_model(tmp_path, 10, extra=3)))] == [13.0, 3.0, 1.0]


def test_an_fp8_model_whose_kernel_does_not_load_is_divided_again(cards, monkeypatch, tmp_path):
    from localm.inference.backends import _hf_fp8
    cards(23, 23)
    folder, placed = str(_model(tmp_path, 20, dtype="F8_E4M3", quantized={"quant_method": "fp8"})), []

    def stop(_path, _plan, _torch, _device, device_map_kwargs):
        placed.append(device_map_kwargs)
        raise RuntimeError("stop here")
    for name, value in {"_require_torch": lambda: _torch(23, 23), "_require_transformers": lambda: None,
                        "_trust_remote_code_enabled": lambda: False, "_show_cards": lambda *a: None,
                        "_on_demand_experts_device": lambda *a: None,
                        "_plan_fp8": lambda *a: SimpleNamespace(native=True),
                        "_load_fp8_kernel": lambda *a: SimpleNamespace(native=False),
                        "_refuse_fp8_too_big": stop,
                        "_CARDS": [{"index": 0, "share": 1}, {"index": 1, "share": 1}]}.items():
        monkeypatch.setattr(_hf_worker, name, value)
    monkeypatch.setattr(_hf_fp8, "native_blocker", lambda *a: None)
    monkeypatch.setattr(_hf_fp8, "triton_blocker", lambda: None)
    with pytest.raises(RuntimeError, match="stop here"):
        _hf_worker.HFWorker(folder, device="cuda").load()
    assert _gpu_parts(placed[0]) == pytest.approx({0: 23.0, 1: 23.0}, abs=0.1)


# --- Transformers -------------------------------------------------------------------------------

def _model(folder: Path, gib: float, *, layers=10, extra=0.0, dtype="BF16", quantized=None) -> Path:
    """A model folder of *layers* equal layers of *gib* GiB together, two tensors each, and one more
    tensor of *extra* GiB (a header, no data)."""
    width = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}[dtype]
    entries, at = {}, 0
    for name, part in [(f"model.layers.{i}.{x}.weight", gib / layers / 2) for i in range(layers) for x in "ab"] + (
            [("model.embed.weight", extra)] if extra else []):
        size = int(part * GB) // width * width
        entries[name] = {"dtype": dtype, "shape": [size // width], "data_offsets": [at, at + size]}
        at += size
    header = json.dumps(entries).encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    config = {"num_hidden_layers": layers, **({"quantization_config": quantized} if quantized is not None else {})}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


def _torch(*free):
    fake = MagicMock()
    fake.cuda.device_count.return_value = len(free)
    fake.cuda.mem_get_info.side_effect = lambda i: (free[i] * GB, 24 * GB)
    fake.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(is_integrated=False)
    return fake


def _gpu_parts(kwargs) -> dict:
    return {i: round(b / GB, 1) for i, b in kwargs["max_memory"].items() if isinstance(i, int)}


@pytest.mark.parametrize("seen, free, map_kind, parts", [
    ([{"index": 2, "share": 3}, {"index": 0, "share": 1}], (20, 20), "sequential", {0: 9.0, 1: 20.0}),
    ([{"index": 2, "share": None}, {"index": 0, "share": None}], (15, 5), "sequential", {0: 9.5, 1: 5.0}),
    ([{"index": 2, "share": None}, {"index": 0, "share": None}], (5, 5), "auto", {0: 5.0, 1: 5.0}),
    ([{"index": 2, "share": None}], (20,), "auto", {0: 19.5}),
    (None, (15, 5, 5), "sequential", {0: 8.0, 1: 4.0, 2: 5.0}),
])
def test_a_transformers_model_is_divided_over_the_cards_it_sees(cards, monkeypatch, tmp_path, seen, free, map_kind, parts):
    cards(*free)
    monkeypatch.setattr(_hf_worker, "_CARDS", seen)
    kwargs, keep = _hf_worker._placement(_torch(*free), str(_model(tmp_path, 10)), "cuda", None)
    assert (kwargs["device_map"], _gpu_parts(kwargs), keep) == (map_kind, pytest.approx(parts, abs=0.1), False)
    assert kwargs["max_memory"]["cpu"] > 0


@pytest.mark.parametrize("shares, free, model, map_kind, parts", [
    # quantized: divided by typed shares alone, sized as stored, with the tenth its quantizer takes off
    (None, (20, 20), dict(gib=15, quantized={"quant_method": "bitsandbytes"}), "auto", {0: 20.0, 1: 20.0}),
    (None, (20, 20), dict(gib=15, quantized={"load_in_4bit": True}), "auto", {0: 20.0, 1: 20.0}),
    ([3, 1], (20, 20), dict(gib=10, dtype="U8", quantized={"load_in_4bit": True}), "sequential", {0: 10.0, 1: 20.0}),
    ([3, 1], (20, 20), dict(gib=10, dtype="U8", quantized={"quant_method": "bitsandbytes"}), "sequential", {0: 10.0, 1: 20.0}),
    ([3, 1], (20, 20), dict(gib=10, dtype="U8", quantized={"quant_method": "gptq"}), "sequential", {0: 9.0, 1: 20.0}),
    # FP8 stays FP8 on a card that has it, else it is expanded
    ([1, 1], (20, 20), dict(gib=10, dtype="F8_E4M3", quantized={"quant_method": "fp8"}), "sequential", {0: 6.5, 1: 20.0}),
    # stored larger than it is loaded
    (None, (15, 5), dict(gib=20, dtype="F32"), "sequential", {0: 9.5, 1: 5.0}),
    # one tensor larger than a card's part
    (None, (0.8, 0.8, 0.8, 0.8), dict(gib=0.6, layers=24, extra=0.5), "auto", {0: 0.8, 1: 0.8, 2: 0.8, 3: 0.8}),
])
def test_no_card_is_given_less_than_a_piece_it_has_to_hold(cards, monkeypatch, tmp_path, shares, free, model, map_kind, parts):
    from localm.inference.backends import _hf_fp8
    cards(*free)
    monkeypatch.setattr(_hf_fp8, "native_blocker", lambda *a: None)
    monkeypatch.setattr(_hf_fp8, "triton_blocker", lambda: None)
    monkeypatch.setattr(_hf_worker, "_CARDS", [{"index": i, "share": shares and shares[i]} for i in range(len(free))])
    kwargs = _hf_worker._cuda_device_map(_torch(*free), model_path=str(_model(tmp_path, **model)))
    assert (kwargs["device_map"], _gpu_parts(kwargs)) == (map_kind, pytest.approx(parts, abs=0.1))


def test_an_fp8_model_that_is_expanded_counts_twice(tmp_path):
    folder = str(_model(tmp_path, 10, dtype="F8_E4M3", quantized={"quant_method": "fp8"}))
    assert [round(x / GB, 1) for x in _hf_worker._weight_sizes(folder)] == [20.0, 2.0, 2.0]
    assert [round(x / GB, 1) for x in _hf_worker._weight_sizes(folder, True)] == [10.0, 1.0, 1.0]


def test_chosen_cards_that_do_not_answer_are_not_counted_by_the_settings(cards, monkeypatch):
    cards(9, 9, main_gpu_index=1)
    monkeypatch.setattr(_hf_worker, "_CARDS", [{"index": 2, "share": None}, {"index": 1, "share": None}])
    torch = _torch(9, 9)
    torch.cuda.mem_get_info.side_effect = RuntimeError("driver gone")
    assert _hf_worker._cuda_device_map(torch) == {"device_map": "auto"}


def test_shares_that_cannot_be_kept_are_named(cards, monkeypatch, caplog, tmp_path):
    cards(9, 9)
    monkeypatch.setattr(_hf_worker, "_CARDS", [{"index": 0, "share": 1}, {"index": 1, "share": 1}])
    assert _hf_worker._placement(_torch(9, 9), str(tmp_path), "cuda", None)[0]["device_map"] == "auto"
    assert "could not be sized" in caplog.text


def test_the_transformers_process_narrows_itself_before_pytorch(cards, monkeypatch, tmp_path):
    cards(9, 9, 9)
    seen = []

    def torch():
        seen.append(os.environ.get(CUDA))
        raise RuntimeError("stop here")
    monkeypatch.setattr(_hf_worker, "_require_torch", torch)
    monkeypatch.setattr(_hf_worker, "_trust_remote_code_enabled", lambda: False)
    chosen = [{"index": 2, "name": "A", "share": None}]
    with pytest.raises(RuntimeError, match="stop here"):
        _hf_worker.HFWorker(str(tmp_path), cards=chosen, cards_env={CUDA: "GPU-2"}).load()
    assert seen == ["GPU-2"] and _hf_worker._CARDS == chosen


@pytest.mark.parametrize("device, shown", [(None, "GPU-2,GPU-0"), ("auto", "GPU-2,GPU-0"), ("cuda", "GPU-2,GPU-0"),
                                           ("cpu", None), ("cuda:1", None)])
def test_the_transformers_process_is_handed_the_cards(cards, monkeypatch, tmp_path, device, shown):
    cards(9, 9, 9, gpu_split_indices=[2, 0], gpu_split_ratios=[3, 1])
    monkeypatch.setattr(_hf_worker, "_torch_build", lambda: "cuda")
    runner = MagicMock()
    runner.return_value.spawn_and_load.side_effect = RuntimeError("stop here")
    monkeypatch.setattr(hf, "HFRunner", runner)
    monkeypatch.setattr(hf.HFBackend, "preflight", lambda self: None)
    with pytest.raises(RuntimeError, match="stop here"):
        hf.HFBackend(str(tmp_path), device=device).load()
    params = runner.return_value.spawn_and_load.call_args.args[0]
    assert (params.get("cards_env") or {}).get(CUDA) == shown
    assert [c["share"] for c in params.get("cards", [])] == ([3, 1] if shown else [])


# --- ExLlama ------------------------------------------------------------------------------------

@pytest.mark.parametrize("device, shown", [(None, "GPU-2,GPU-0"), ("auto", "GPU-2,GPU-0"), ("cuda:1", None)])
def test_the_exllama_process_is_handed_the_cards(cards, monkeypatch, tmp_path, device, shown):
    cards(9, 9, 9, gpu_split_indices=[2, 0], gpu_split_ratios=[3, 1])
    runner = MagicMock()
    runner.return_value.spawn_and_load.side_effect = RuntimeError("stop here")
    monkeypatch.setattr(exl, "HFRunner", runner)
    monkeypatch.setattr(exl, "load_refusal", lambda *a: None)
    monkeypatch.setattr(exl, "packages_folder", lambda: None)
    monkeypatch.setattr(exl.ExllamaBackend, "full_offload_vram_bytes", lambda self: 5)
    monkeypatch.setattr("localm.inference.hf_tokenizer_safety.validate_tokenizer_json", lambda *a: None)
    monkeypatch.setattr("localm.inference.hf_shard_index_safety.validate_shard_index", lambda *a: None)
    with pytest.raises(RuntimeError, match="stop here"):
        exl.ExllamaBackend(str(tmp_path), device=device).load()
    params = runner.return_value.spawn_and_load.call_args.args[0]
    assert ((params["cards_env"] or {}).get(CUDA), params["need_bytes"]) == (shown, 5)
    exl_worker.ExllamaWorker(**params)


@pytest.mark.parametrize("shares, free, device, parts", [
    ([3, 1], (20, 20), None, [9.0, 19.5]),
    ([None, None], (15.5, 5.5), None, [9.0, 5.0]),
    ([None, None], (6, 6), None, None),
    ([None], (20,), None, None),
    ([3, 1], (20, 20), "cuda:1", None),
])
def test_the_part_of_each_card_of_an_exllama_model(cards, tmp_path, shares, free, device, parts):
    cards(*free)
    w = exl_worker.ExllamaWorker(str(tmp_path), 256, device=device, need_bytes=10 * GB,
                                 cards=[{"index": i, "share": s} for i, s in enumerate(shares)])
    assert w._parts(_torch(*free)) == (None if parts is None else pytest.approx(parts, abs=0.01))


def test_a_card_that_does_not_answer_stops_no_exllama_model(cards, tmp_path, caplog):
    cards(9, 9)
    torch = _torch(9, 9)
    torch.cuda.mem_get_info.side_effect = RuntimeError("driver gone")
    assert exl_worker.ExllamaWorker(str(tmp_path), 256, need_bytes=GB)._parts(torch) is None
    assert "driver gone" in caplog.text


def test_the_exllama_process_narrows_itself_before_its_packages(cards, monkeypatch, tmp_path):
    cards(9, 9)
    seen = []

    def prepare(folder):
        seen.append(os.environ.get(CUDA))
        raise RuntimeError("stop here")
    monkeypatch.setattr(exl_worker, "_beside", lambda name: SimpleNamespace(prepare=prepare))
    w = exl_worker.ExllamaWorker(str(tmp_path), 256, packages="p", cards_env={CUDA: "GPU-1"})
    with pytest.raises(RuntimeError, match="stop here"):
        w.load()
    assert seen == ["GPU-1"]


# --- every engine -------------------------------------------------------------------------------

#: Every file of LocaLM that starts a process of its own through ``multiprocessing``, with the file whose
#: code narrows that process to the chosen cards, or why it needs none.
_STARTS = {
    "inference/_embedder_runner.py": "inference/_embedder_runner.py",
    "inference/_speech_runner.py": "inference/_speech_runner.py",
    "inference/backends/_hf_runner.py": "inference/backends/_hf_worker.py",
    "inference/backends/llamacpp/_runner.py": "inference/backends/llamacpp/_runner.py",
    "media/acestep_v1/runner.py": "media/acestep_v1/_child.py",
    "media/sdcpp/runner.py": "media/sdcpp/_child.py",
    "diagnostics.py": "starts nothing on a card: it looks whether a process can start",
    "voice.py": "runs on the processor",
}


def test_every_engine_process_narrows_itself_to_the_chosen_cards():
    root = Path(discover.__file__).parent
    starts = {p.relative_to(root).as_posix() for p in root.rglob("*.py")
              if re.search(r"\bctx\.Process\(", p.read_text(encoding="utf-8"))}
    assert starts == set(_STARTS), "a new process: name what shows it the chosen cards"
    for child in _STARTS.values():
        if child.endswith(".py"):
            assert "card_use.enter(" in (root / child).read_text(encoding="utf-8"), child
