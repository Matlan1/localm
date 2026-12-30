# SPDX-License-Identifier: AGPL-3.0-or-later
"""Typed shares come out with EXL2 and EXL3 models: each card ends with the piece its share ends with."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm.plugins.builtin.exllama import card_parts, worker

MIB = 1024 ** 2


class Int64(int):
    """A whole number like numpy's: what is reckoned with it stays 64 bits wide, and wraps."""

    def _of(self, other, how):
        if isinstance(other, float):
            return NotImplemented
        return Int64((how(int(self), int(other)) + 2 ** 63) % 2 ** 64 - 2 ** 63)

    def __add__(self, other):
        return self._of(other, lambda a, b: a + b)

    def __sub__(self, other):
        return self._of(other, lambda a, b: a - b)

    def __mul__(self, other):
        return self._of(other, lambda a, b: a * b)

    __radd__, __rmul__ = __add__, __mul__


class CardFull(RuntimeError):
    """The error PyTorch raises for a full card."""


class Piece:
    """A piece of a model of *mib*; loading it on a card takes that from *room* there."""

    def __init__(self, key, mib, room=None, *, caps=(), alt_key=None, cache=0, parts=()):
        self.key, self.mib, self.room, self.alt_key, self.modules = key, mib, room, alt_key, list(parts)
        self.caps, self.device = dict.fromkeys(caps, True), None
        self.cache_layers = [SimpleNamespace(storage_size=lambda: cache * MIB)] if cache else []

    def __iter__(self):
        yield self
        for part in self.modules:
            yield from part

    def unload(self):
        self.device = None

    def load(self, device, **kwargs):
        if device.type == "cuda":
            if self.room[device.index] < self.mib:
                raise CardFull
            self.room[device.index] -= self.mib
        self.device = device


def _files(**mib):
    """The tensors of the model's files by the piece they belong to."""
    return SimpleNamespace(get_tensor_sizes=lambda key: [m * MIB for m in mib.get(key.replace(".", "_"), [])])


def _model(layers=8, layer=1000, room=None):
    """An embedding that stays in RAM, equal layers and a small norm; and its files."""
    pieces = [Piece("embed", 500, room, caps=["prefer_cpu"]), *(Piece(f"layer.{i}", layer, room) for i in range(layers)),
              Piece("norm", 1, room)]
    return SimpleNamespace(modules=pieces), _files(embed=[500], norm=[1], **{f"layer_{i}": [layer] for i in range(layers)})


def _fill(model, cards):
    """Load *model* as an engine that goes on to the next of *cards* when one is full."""
    at = 0
    for piece in model.modules:
        while True:
            try:
                piece.load(SimpleNamespace(type="cpu") if piece.caps.get("prefer_cpu") else SimpleNamespace(type="cuda", index=at))
                break
            except CardFull:
                at += 1
                if at == cards:
                    raise


def test_a_piece_takes_its_tensors_its_cache_and_a_shared_output():
    files = _files(layer_0=[30, 12], embed=[580])
    layer = Piece("layer.0", 0, parts=[Piece("layer.0.attention", 0, caps=["kv_cache"], cache=8)])
    files_layer = _files(layer_0=[30, 12], layer_0_attention=[12], embed=[580])
    assert card_parts.piece_bytes(layer, files_layer) == 50 * MIB
    assert card_parts.piece_bytes(Piece("head", 0, alt_key="embed"), files) == 580 * MIB
    assert card_parts.piece_bytes(Piece("layer.0", 0, alt_key="embed"), files) == 42 * MIB
    assert card_parts.piece_bytes(Piece("head", 0, alt_key=["embed", "layer.0"]), files) == 622 * MIB
    assert card_parts.piece_bytes(Piece("embed", 0, caps=["prefer_cpu"]), files) == 0


def test_what_stays_in_ram_and_what_another_piece_holds_is_not_counted_again():
    table = Piece("layer.3.ple.table", 0, caps=["prefer_cpu"])
    ple, layer = Piece("layer.3.ple", 0, parts=[table]), Piece("layer.3", 0)
    files = _files(layer_3=[8000, 10, 200], layer_3_ple=[8000, 10], layer_3_ple_table=[8000])
    assert card_parts.piece_bytes(ple, files, [ple, layer]) == 10 * MIB
    assert card_parts.piece_bytes(layer, files, [ple, layer]) == 200 * MIB


def test_the_sizes_numpy_gives_do_not_overflow():
    model, files = _model()
    for piece in model.modules[1:-1]:
        piece.caps["kv_cache"] = True
        piece.cache_layers = [SimpleNamespace(storage_size=lambda: Int64(200 * MIB))]
    cards, _short, _why = card_parts.plan(model, files, [24000 * MIB] * 2, None)
    assert cards[1:-1] == [0] * 4 + [1] * 4


def test_an_exl2_layer_needs_room_to_be_unpacked():
    model, files = _model()
    head = Piece("head", 0)
    head.in_features, head.out_features = 5120, 152064
    model.modules.append(head)
    known = files.get_tensor_sizes
    files.get_tensor_sizes = lambda key: [600 * MIB] if key in ("head", "head.q_weight") else known(key)
    assert card_parts.unpacked_bytes(head, files) == 2 * 5120 * 152064
    assert card_parts.unpacked_bytes(model.modules[1], files) == 0
    assert card_parts.plan(model, files, [7200 * MIB] * 2, [1, 1])[0] is not None
    assert card_parts.plan(model, files, [5900 * MIB] * 2, [1, 1])[0] is None
    cards, short, _why = card_parts.plan(model, files, [8400 * MIB, 6400 * MIB], [1, 1])
    assert cards[1:-2] == [0] * 5 + [1] * 3 and short == [1]
    cards, short, _why = card_parts.plan(model, files, [7200 * MIB, 24000 * MIB], [3, 1])
    assert cards[1:-2] == [0] * 6 + [1] * 2 and short == [], "the first card unpacks nothing"


@pytest.mark.parametrize("sizes, parts, cards", [
    ([1] * 8, [1, 1], [0] * 4 + [1] * 4),
    ([1] * 9, [2, 1], [0] * 6 + [1] * 3),
    ([1] * 8, [2, 1, 1], [0] * 4 + [1] * 2 + [2] * 2),
    ([1] * 10, [1, 9], [0] + [1] * 9),
    ([1] * 4, [100, 1], [0] * 4),
    ([1] * 4, [1, 0, 1], [0, 0, 2, 2]),
    ([0, 5, 5, 0], [1, 1], [0, 0, 1, 1]),
])
def test_each_card_ends_with_the_piece_its_share_ends_with(sizes, parts, cards):
    assert card_parts.cards_of(sizes, parts) == cards


@pytest.mark.parametrize("shares, free, layers", [
    ([3, 1], [20000, 20000], [6, 2]), ([1, 1], [20000, 20000], [4, 4]), (None, [15000, 5000], [6, 2]),
    ([2, 1, 1], [20000] * 3, [4, 2, 2])])
def test_the_shares_come_out(shares, free, layers):
    room = list(free)
    model, files = _model(room=room)
    cards, short, why = card_parts.plan(model, files, [f * MIB for f in free], shares)
    assert (short, why) == ([], "")

    with card_parts.Borders(model, cards, CardFull):
        _fill(model, len(free))

    on = [sum(p.key.startswith("layer") and p.device.index == i for p in model.modules if p.device.type == "cuda") for i in range(len(free))]
    assert on == layers and model.modules[0].device.type == "cpu"
    assert not card_parts.went_elsewhere(model, cards)
    assert not [p.key for p in model.modules if "load" in vars(p)]


@pytest.mark.parametrize("error", [ValueError("stopped"), KeyboardInterrupt()])
def test_nothing_is_left_of_the_borders_after_a_load_that_ends_early(error):
    model, files = _model()
    with pytest.raises(type(error)), card_parts.Borders(model, [0] * 5 + [1] * 5, CardFull):
        assert "load" in vars(model.modules[9])
        raise error
    assert not [p.key for p in model.modules if "load" in vars(p)]


def test_a_card_that_is_full_before_its_border_is_noticed():
    model, files = _model(layers=9, room=[20000, 2000, 20000])
    cards, _short, _why = card_parts.plan(model, files, [20000 * MIB] * 3, [1, 1, 1])
    with card_parts.Borders(model, cards, CardFull):
        _fill(model, 3)
    assert [p.device.index for p in model.modules[1:-1]] == [0] * 3 + [1] * 2 + [2] * 4
    assert card_parts.went_elsewhere(model, cards)


def test_a_card_without_room_for_its_part_gets_what_fits_and_the_others_the_rest():
    model, files = _model()
    cards, short, why = card_parts.plan(model, files, [3500 * MIB, 20000 * MIB, 20000 * MIB], [2, 1, 1])
    assert cards[1:-1] == [0] * 2 + [1] * 3 + [2] * 3
    assert (short, why) == ([0], "")


def test_shares_that_just_fit_are_applied_without_a_word():
    model, files = _model(layers=80, layer=100)
    cards, short, why = card_parts.plan(model, files, [5100 * MIB, 20000 * MIB], [1, 1])
    assert cards[1:-1] == [0] * 40 + [1] * 40 and (short, why) == ([], "")


@pytest.mark.parametrize("change, why", [
    ({"free": [5000, 5000]}, "the GPUs have too little room for the model"), ({"caps": "attn_device"}, "this model keeps its attention on one card"),
    ({"files": _files()}, "the sizes of its layers are not in the file")])
def test_what_does_not_go_is_left_to_the_engine(change, why):
    model, files = _model()
    if "caps" in change:
        model.modules[3].modules.append(Piece("x", 0, caps=[change["caps"]]))
    free = [f * MIB for f in change.get("free", [20000, 20000])]
    assert card_parts.plan(model, change.get("files", files), free, [1, 1]) == (None, [], why)


# --- the worker -----------------------------------------------------------------------------------


def _runtime(monkeypatch, room, **more):
    """A runtime of the worker whose model notes how it was loaded; PyTorch is made up."""
    model, files = _model(**more)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        OutOfMemoryError=CardFull, empty_cache=lambda: None)))
    runtime = worker._V3Runtime()
    runtime.model, runtime.config, calls = model, SimpleNamespace(stc=files), []

    def load(**kwargs):
        calls.append(kwargs)
        for piece in model.modules:
            piece.room = [r // MIB for r in room]
        _fill(model, len(room))
    model.load, model.unload = load, lambda: [piece.unload() for piece in model.modules]
    return runtime, model, calls


def test_the_worker_loads_by_the_shares_with_all_the_room_there_is(monkeypatch, caplog):
    room = [20000 * MIB, 21000 * MIB]
    runtime, model, calls = _runtime(monkeypatch, room)

    runtime._load_in_parts(model, room, [3, 1], [2, 0])

    assert calls == [{"use_per_device": [pytest.approx(20000 / 1024), pytest.approx(21000 / 1024)]}]
    assert [p.device.index for p in model.modules[1:]] == [0] * 6 + [1] * 3
    assert not caplog.messages


@pytest.mark.parametrize("shares", [[3, 1], None])
def test_the_worker_says_when_typed_shares_do_not_go(monkeypatch, caplog, shares):
    room = [5000 * MIB, 5000 * MIB]
    runtime, model, calls = _runtime(monkeypatch, room)

    runtime._load_in_parts(model, room, shares, [2, 0])

    assert calls == [{}]
    said = [m for m in caplog.messages if "gpu_split_ratios are not applied: the GPUs have too little room" in m]
    assert bool(said) == bool(shares)


def test_the_worker_says_when_a_card_gets_less_than_typed(monkeypatch, caplog):
    room = [3500 * MIB, 20000 * MIB]
    runtime, model, calls = _runtime(monkeypatch, room)
    runtime._load_in_parts(model, room, [3, 1], [2, 0])
    assert len(calls) == 1 and "gpu_split_ratios are not applied exactly: GPU 2 without room for its part" in caplog.text


@pytest.mark.parametrize("error, loads", [
    (RuntimeError("Insufficient VRAM in split for model and cache"), 2), (CardFull("full"), 2),
    (RuntimeError("a broken file"), 1), (ValueError("else"), 1)])
def test_a_model_that_does_not_fit_in_these_parts_is_loaded_as_the_engine_divides_it(monkeypatch, caplog, error, loads):
    room = [20000 * MIB] * 2
    runtime, model, calls = _runtime(monkeypatch, room)
    filled = model.load

    def load(**kwargs):
        if kwargs:
            calls.append(kwargs)
            raise error
        assert not [p.key for p in model.modules if "load" in vars(p)]
        filled(**kwargs)
    model.load = load
    if loads == 1:
        with pytest.raises(type(error)):
            runtime._load_in_parts(model, room, [1, 1], [])
    else:
        runtime._load_in_parts(model, room, [1, 1], [])
        assert "does not fit with these parts" in caplog.text
    assert len(calls) == loads


@pytest.mark.parametrize("device, room, how", [
    ("cuda:1", None, [{"device": "cuda:1"}]), (None, None, [{}]), (None, [5, 7], ["in parts"])])
def test_the_worker_loads_on_its_device_in_parts_or_as_the_engine_does(monkeypatch, tmp_path, device, room, how):
    calls = []
    model = SimpleNamespace(load=lambda **k: calls.append(k))
    library = {"exllamav3": dict(Cache=MagicMock(), Generator=MagicMock(), Config=MagicMock(), Tokenizer=MagicMock(),
                                 Model=SimpleNamespace(from_config=lambda config: model)),
               "exllamav3.architecture": {}, "exllamav3.architecture.architectures": dict(get_architectures=dict)}
    for name, content in library.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**content))
    monkeypatch.setattr(worker, "_require_family", lambda *a: None)
    monkeypatch.setattr(worker._V3Runtime, "_load_in_parts",
                        lambda self, *a: calls.append("in parts") if a == (model, room, [2, 1], [2, 0]) else pytest.fail(str(a)))
    worker._V3Runtime().load(str(tmp_path), 256, device, room=room, shares=[2, 1], numbers=[2, 0])
    assert calls == how


def test_the_worker_hands_the_room_and_the_shares_to_the_load(monkeypatch, tmp_path):
    seen = []
    torch = MagicMock()
    torch.version.hip = None
    torch.cuda.get_device_name.return_value = "RTX A4000"
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", MagicMock())
    monkeypatch.setattr("localm.inference.backends._hf_worker._template_of_last_resort", lambda *a: None)
    monkeypatch.setattr(worker, "_stop_token_ids", lambda *a: [])
    monkeypatch.setattr(worker.ExllamaWorker, "_cards_now", lambda self, t: ([5, 7], [2, 1], [2, 0]))
    monkeypatch.setattr(worker._V3Runtime, "load", lambda self, *a: seen.append(a))
    (tmp_path / "tokenizer.json").write_text("{}")
    worker.ExllamaWorker(str(tmp_path), 256).load()
    assert seen[0][-3:] == ([5, 7], [2, 1], [2, 0])


def test_the_worker_hands_on_the_cards_and_shares_it_reads(monkeypatch, tmp_path):
    torch = MagicMock()
    torch.cuda.device_count.return_value = 2
    torch.cuda.mem_get_info.side_effect = lambda i: ((9 + i) * 1024 * MIB, 16 * 1024 * MIB)
    cards = [{"index": 2, "share": 3}, {"index": 0, "share": 1}]
    w = worker.ExllamaWorker(str(tmp_path), 256, cards=cards)
    assert w._cards_now(torch) == ([8.5 * 1024 * MIB, 9.5 * 1024 * MIB], [3, 1], [2, 0])
