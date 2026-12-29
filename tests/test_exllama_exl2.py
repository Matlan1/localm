# SPDX-License-Identifier: AGPL-3.0-or-later
"""EXL2 layers in the ExLlama plugin: the file's tensors (exl2_file) and the layer added to
ExLlamaV3 (exl2_layer), against a reference that reads the storage format one number at a
time, and against stand-ins for ExLlamaV3. The Triton kernel runs on a card only."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from localm.inference.backends.base import ModelRefusedError  # noqa: E402

PLUGIN = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin" / "exllama"


def _load(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(f"_localm_test_{name}", PLUGIN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def reader(monkeypatch):
    return _load(monkeypatch, "exl2_file")


def _layer_tensors(groups, width, *, seed=0, order_type=np.int32):
    """EXL2 tensors of random bits for *groups* of (bits, blocks)."""
    rng = np.random.default_rng(seed)
    pairs, words, rows = [], 0, 0
    for bits, blocks in groups:
        pairs += [bits, words]
        words += blocks * (1 if bits == 2 else bits)
        rows += blocks * (16 if bits == 2 else 32)
    return {
        "q_weight": torch.from_numpy(rng.integers(-2**31, 2**31, (words, width), dtype=np.int32)),
        "q_groups": torch.tensor(pairs, dtype=torch.int16),
        "q_scale": torch.from_numpy(rng.integers(-2**31, 2**31, (len(groups), width // 8), dtype=np.int32)),
        "q_scale_max": torch.from_numpy(rng.uniform(0.01, 0.5, len(groups)).astype(np.float16)),
        "q_invperm": torch.from_numpy(rng.permutation(rows).astype(order_type)),
    }, rows


def _reference(tensors, rows):
    """The weight as the format describes it: per block and column one little-endian bit
    stream, row r its bits [r * bits, (r + 1) * bits)."""
    words = tensors["q_weight"].numpy().astype(np.uint32)
    codes = tensors["q_scale"].numpy().astype(np.uint32)
    pairs = tensors["q_groups"].tolist()
    width = words.shape[1]
    stored = np.zeros((rows, width), np.float16)
    row = 0
    for group, (bits, start) in enumerate(zip(pairs[0::2], pairs[1::2], strict=True)):
        end = pairs[2 * group + 3] if 2 * group + 3 < len(pairs) else words.shape[0]
        per_block, per_words = (16, 1) if bits == 2 else (32, bits)
        largest = np.float16(tensors["q_scale_max"].numpy()[group] / np.float32(256))
        for at in range(start, end, per_words):
            for column in range(width):
                stream = sum(int(words[at + w, column]) << (32 * w) for w in range(per_words))
                code = (int(codes[group, column // 8]) >> (4 * (column % 8))) & 15
                scale = np.float16(np.float32((code + 1) ** 2) * np.float32(largest))
                for r in range(per_block):
                    value = ((stream >> (r * bits)) & ((1 << bits) - 1)) - (1 << (bits - 1))
                    stored[row + r, column] = np.float16(np.float32(value) * np.float32(scale))
            row += per_block
    order = tensors["q_invperm"].numpy().astype(np.int64)
    if tensors["q_invperm"].dtype == torch.int16:
        order &= 0xFFFF
    return stored[order]


def _from_tables(packed):
    """The weight the kernel's tables stand for, read as exl2_kernel documents them."""
    words = packed.words.numpy().astype(np.uint32)
    scales = packed.scales.numpy()
    out = np.zeros((packed.count, packed.width), np.float16)
    for k in range(packed.count):
        bits, first, place, per_words, group, target = packed.rows[:, k].tolist()
        for column in range(packed.width):
            stream = sum(int(words[first + w, column]) << (32 * w) for w in range(per_words))
            value = ((stream >> (place * bits)) & ((1 << bits) - 1)) - (1 << (bits - 1))
            out[target, column] = np.float16(np.float32(value) * scales[group, column])
    return out


MIXES = [
    [(8, 1), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1)],
    [(4, 3)],
    [(2, 2)],
    [(5, 1), (5, 1), (3, 2)],
]


@pytest.mark.parametrize("groups", MIXES)
def test_the_tables_stand_for_the_weight_the_format_describes(reader, groups):
    tensors, rows = _layer_tensors(groups, 64)
    packed = reader.read_layer(tensors, rows, 40, "layer")
    assert packed.width == 64 and packed.count == rows
    assert np.array_equal(_from_tables(packed).view(np.int16), _reference(tensors, rows).view(np.int16))


def test_a_row_order_stored_as_int16_is_read_the_same(reader):
    tensors, rows = _layer_tensors([(4, 2)], 32)
    wide = reader.read_layer(tensors, rows, 32, "layer")
    tensors["q_invperm"] = tensors["q_invperm"].to(torch.int16)
    assert torch.equal(reader.read_layer(tensors, rows, 32, "layer").rows, wide.rows)


def test_a_matching_group_map_is_accepted(reader):
    tensors, rows = _layer_tensors([(5, 1), (4, 1)], 32)
    tensors["q_group_map"] = torch.tensor(
        [v for group, size in enumerate((32, 32)) for left in range(size, 0, -1) for v in (group, left)],
        dtype=torch.int16)
    assert reader.read_layer(tensors, rows, 32, "layer").count == 64


def _set(name, change):
    def apply(tensors):
        tensors[name] = change(tensors[name])
    return apply


@pytest.mark.parametrize("change, said", [
    (lambda t: t.pop("q_weight"), "no q_weight"),
    (lambda t: t.pop("q_invperm"), "no q_invperm"),
    (lambda t: t.pop("q_scale"), "no q_scale"),
    (lambda t: t.pop("q_scale_max"), "no q_scale_max"),
    (lambda t: t.pop("q_groups"), "no q_groups"),
    (_set("q_weight", lambda v: v[:, :-8]), "q_weight has shape"),
    (_set("q_weight", lambda v: v.to(torch.int64)), "q_weight has shape"),
    (_set("q_weight", lambda v: v[:-1]), "is cut off"),
    (_set("q_weight", lambda v: torch.cat([v, v[-4:]])), "rows, the layer has"),
    (_set("q_groups", lambda v: v[:-1]), "list of pairs"),
    (_set("q_groups", lambda v: torch.tensor([7, 0], dtype=torch.int16)), "does not exist"),
    (_set("q_groups", lambda v: torch.tensor([5, 3, 4, 5], dtype=torch.int16)), "does not divide"),
    (_set("q_scale", lambda v: v[:, :-1]), "q_scale has shape"),
    (_set("q_scale", lambda v: v.to(torch.int16)), "q_scale holds"),
    (_set("q_scale_max", lambda v: v[:-1]), "q_scale_max has shape"),
    (_set("q_scale_max", lambda v: v.float()), "q_scale_max holds"),
    (_set("q_invperm", lambda v: torch.zeros_like(v)), "every row once"),
    (_set("q_invperm", lambda v: v + 1), "every row once"),
    (_set("q_invperm", lambda v: v[:-1]), "q_invperm has shape"),
    (lambda t: t.update(q_group_map=torch.zeros(128, dtype=torch.int16)), "does not match q_groups"),
])
def test_a_layer_that_does_not_fit_is_refused(reader, change, said):
    tensors, rows = _layer_tensors([(5, 1), (4, 1)], 64)
    change(tensors)
    with pytest.raises(ModelRefusedError, match=said) as refused:
        reader.read_layer(tensors, rows, 40, "model.layers.0.self_attn.q_proj")
    assert str(refused.value).startswith(
        "This model file does not fit the model, so it was not loaded. Layer model.layers.0.self_attn.q_proj: ")


class _Loader:
    """ExLlamaV3's tensor loader, over a dict."""

    def __init__(self, tensors):
        self.tensors = tensors

    def has_tensor(self, key):
        return key in self.tensors

    def get_tensor(self, key, device, no_defer=False):
        return self.tensors[key].to(device)

    def get_tensor_size(self, key):
        t = self.tensors[key]
        return t.numel() * t.element_size()


@pytest.fixture
def layer_module(monkeypatch):
    """exl2_layer imported against stand-ins for ExLlamaV3, with a fresh Linear."""

    class Linear:
        is_sliced = False
        inner = None
        weight_scale = 1.0
        out_dtype = None
        alt_key = None
        quant_type = None

        def __init__(self, tensors, in_features, out_features, key="layer", pad=128):
            self.config = types.SimpleNamespace(stc=_Loader(tensors))
            self.key = key
            self.in_features_unpadded, self.out_features_unpadded = in_features, out_features
            self.in_features = in_features + (-in_features % pad)
            self.out_features = out_features + (-out_features % pad)
            self.calls = []

        def load(self, device, **kwargs):
            self.calls.append("load")

        def storage_size(self):
            return 2 * self.in_features * self.out_features

        def quant_format_id(self):
            return None

    hgemm_calls = []

    def hgemm(x, weight, out):
        hgemm_calls.append(out.dtype)
        out.copy_(x.float() @ weight.float())

    def module(name, **values):
        mod = types.ModuleType(name)
        mod.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, mod)

    module("exllamav3")
    module("exllamav3.ext", exllamav3_ext=types.SimpleNamespace(hgemm=hgemm))
    module("exllamav3.modules")
    module("exllamav3.modules.linear", Linear=Linear)
    module("exllamav3.version", __version__="1.7.6")
    loaded = _load(monkeypatch, "exl2_layer")
    return types.SimpleNamespace(module=loaded, Linear=Linear, hgemm_calls=hgemm_calls)


def _kernel(tensors, rows):
    """A kernel stand-in that writes the reference weight where the real one writes."""
    weight = torch.from_numpy(_reference(tensors, rows).copy())

    def unpack_into(out, packed):
        out[: packed.count, : packed.width] = weight
        return out

    return types.SimpleNamespace(unpack_into=unpack_into), weight


def _file(tensors, key="layer", **extra):
    return {f"{key}.{name}": t for name, t in {**tensors, **extra}.items()}


def test_an_exl2_layer_multiplies_by_the_weight_of_its_file(reader, layer_module):
    tensors, rows = _layer_tensors([(5, 2), (4, 1)], 64)
    kernel, weight = _kernel(tensors, rows)
    bias = torch.linspace(-1, 1, 40, dtype=torch.float16)
    layer_module.module.add_exl2(reader, kernel)
    linear = layer_module.Linear(_file(tensors, bias=bias), rows, 40)
    linear.load(torch.device("cpu"))
    assert linear.calls == [] and linear.quant_type == "exl2" and linear.quant_format_id() == "exl2"
    assert linear.inner.bc is None

    x = torch.zeros((2, 3, linear.in_features), dtype=torch.float16)
    x[..., :rows] = torch.randn((2, 3, rows)).half()
    y = linear.inner.forward(x, {}, torch.float32)
    assert y.shape == (2, 3, 128) and y.dtype == torch.float32
    expected = x[..., :rows].float() @ weight.float()
    torch.testing.assert_close(y[..., :40], expected[..., :40] + bias.float(), atol=1e-2, rtol=1e-2)
    assert layer_module.hgemm_calls == [torch.float32]


def test_the_weight_is_zero_beyond_the_rows_and_columns_of_the_file(reader, layer_module):
    tensors, rows = _layer_tensors([(4, 1)], 64)
    kernel, weight = _kernel(tensors, rows)
    layer_module.module.add_exl2(reader, kernel)
    linear = layer_module.Linear(_file(tensors), rows, 40)
    linear.load(torch.device("cpu"))
    full = linear.inner.get_weight_tensor()
    assert full.shape == (128, 128)
    assert torch.equal(full[:rows, :64], weight)
    assert not full[rows:].any() and not full[:, 64:].any()


def test_the_size_before_a_load_is_that_of_the_file(reader, layer_module):
    tensors, rows = _layer_tensors([(4, 1)], 64)
    kernel, _ = _kernel(tensors, rows)
    layer_module.module.add_exl2(reader, kernel)
    linear = layer_module.Linear(_file(tensors), rows, 40)
    assert linear.storage_size() == sum(t.numel() * t.element_size() for t in tensors.values())


def test_a_layer_without_exl2_tensors_is_left_to_exllamav3(reader, layer_module):
    layer_module.module.add_exl2(reader, None)
    plain = layer_module.Linear({"layer.weight": torch.zeros(1)}, 32, 32)
    plain.load(torch.device("cpu"))
    assert plain.calls == ["load"] and plain.quant_format_id() is None
    assert plain.storage_size() == 2 * 128 * 128


def test_an_unquantized_tensor_under_the_first_key_wins_over_the_second(reader, layer_module):
    tensors, rows = _layer_tensors([(4, 1)], 32)
    layer_module.module.add_exl2(reader, None)
    head = layer_module.Linear({"layer.weight": torch.zeros(1), **_file(tensors, key="tied")}, rows, 32)
    head.alt_key = "tied"
    head.load(torch.device("cpu"))
    assert head.calls == ["load"]


def test_a_second_add_changes_nothing(reader, layer_module):
    layer_module.module.add_exl2(reader, None)
    load = layer_module.Linear.load
    layer_module.module.add_exl2(reader, None)
    assert layer_module.Linear.load is load


def test_another_exllamav3_is_refused_and_nothing_is_changed(reader, layer_module, monkeypatch):
    monkeypatch.setattr(layer_module.module, "exllamav3_version", "1.8.0")
    load = layer_module.Linear.load
    with pytest.raises(ModelRefusedError, match="1.7.6"):
        layer_module.module.add_exl2(reader, None)
    assert layer_module.Linear.load is load
