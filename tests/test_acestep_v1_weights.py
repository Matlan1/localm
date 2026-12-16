# SPDX-License-Identifier: AGPL-3.0-or-later
"""Splitting the ACE-Step v1 checkpoint: missing parts, strict loads, tokenizer."""

import json
import struct

import pytest

from localm.media.acestep_v1 import V1Error, weights

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
from safetensors import safe_open  # noqa: E402

FULL = ["model.diffusion_model.a", "text_encoders.umt5base.transformer.shared.weight",
        "text_encoders.spiece_model", "vae.dcae.x", "vae.vocoder.y"]


def test_missing_prefix_is_named():
    assert weights.missing_parts(FULL) == []
    assert weights.missing_parts([k for k in FULL if not k.startswith("vae.dcae.")]) == ["DCAE autoencoder"]
    assert weights.missing_parts(FULL[:1]) == [
        "UMT5 text encoder", "tokenizer", "DCAE autoencoder", "vocoder"]


def _tiny_file(tmp_path, tensors):
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file(tensors, str(path))
    return safe_open(str(path), "pt")


def test_the_checkpoint_file_reads_every_stored_dtype_without_mapping_the_file(tmp_path, monkeypatch):
    tensors = {"a": torch.arange(6, dtype=torch.float32).reshape(2, 3),
               "b": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
               "c": torch.tensor([7, 8, 9], dtype=torch.int64),
               "d": torch.zeros(0, 4), "e": torch.tensor([True, False])}
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file(tensors, str(path))
    monkeypatch.setattr("safetensors.safe_open", None)
    with weights.CheckpointFile(str(path)) as handle:
        assert sorted(handle.keys()) == sorted(tensors)
        assert handle.shape("a") == (2, 3)
        for name, expected in tensors.items():
            got = handle.get_tensor(name)
            assert got.dtype == expected.dtype and got.shape == expected.shape
            assert torch.equal(got, expected), name


def test_a_checkpoint_file_cut_short_names_the_tensor(tmp_path):
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file({"a": torch.ones(64)}, str(path))
    path.write_bytes(path.read_bytes()[:-16])
    with weights.CheckpointFile(str(path)) as handle:
        with pytest.raises(V1Error, match="ends before tensor a"):
            handle.get_tensor("a")


def test_load_into_reads_from_the_checkpoint_file(tmp_path):
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file({"p.weight": torch.ones(2, 2), "p.bias": torch.full((2,), 3.0)}, str(path))
    module = torch.nn.Linear(2, 2)
    with weights.CheckpointFile(str(path)) as handle:
        weights.load_into(module, handle, "p.")
    assert module.weight.tolist() == [[1.0, 1.0], [1.0, 1.0]] and module.bias.tolist() == [3.0, 3.0]


def _storage(parameter):
    return parameter.untyped_storage().data_ptr()


def test_a_cpu_part_places_its_large_tensors_in_one_allocation():
    def two_layers():
        return torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1024, 1024))

    size = weights.ARENA_MIN_BYTES * 16
    module = weights.build_on(two_layers, "cpu", torch.float32, arena_bytes=size)
    first, second = module[0].weight, module[1].weight
    assert _storage(first) == _storage(second)
    assert first.requires_grad and second.requires_grad
    assert first.dtype == torch.float32 and tuple(first.shape) == (1024, 1024)
    first.data.fill_(2.0)
    second.data.fill_(3.0)
    assert float(first.detach().mean()) == 2.0 and float(second.detach().mean()) == 3.0


def test_without_an_arena_every_large_tensor_has_its_own_allocation():
    def two_layers():
        return torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.Linear(1024, 1024))

    module = weights.build_on(two_layers, "cpu", torch.float32)
    assert _storage(module[0].weight) != _storage(module[1].weight)


def test_a_part_that_outgrows_its_arena_still_builds():
    module = weights.build_on(lambda: torch.nn.Linear(1024, 1024), "cpu", torch.float32,
                              arena_bytes=weights.ARENA_MIN_BYTES)
    assert tuple(module.weight.shape) == (1024, 1024) and module.weight.is_contiguous()


def test_part_bytes_pads_each_tensor_for_placement(tmp_path):
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file({"p.a": torch.zeros(10), "p.b": torch.zeros(3), "q.c": torch.zeros(5)},
                                str(path))
    with weights.CheckpointFile(str(path)) as handle:
        assert weights.part_bytes(handle, "p.", 4) == 64 + 64
        assert weights.part_bytes(handle, "p.", 2) == 64 + 64


def test_load_into_copies_matching_tensors_in_place(tmp_path):
    module = torch.nn.Linear(2, 2)
    handle = _tiny_file(tmp_path, {"p.weight": torch.ones(2, 2), "p.bias": torch.full((2,), 3.0)})
    weights.load_into(module, handle, "p.")
    assert module.weight.tolist() == [[1.0, 1.0], [1.0, 1.0]] and module.bias.tolist() == [3.0, 3.0]


def test_unexpected_extra_key_fails_strict_load(tmp_path):
    module = torch.nn.Linear(2, 2)
    handle = _tiny_file(tmp_path, {"p.weight": torch.ones(2, 2), "p.bias": torch.zeros(2),
                                   "p.extra": torch.zeros(1)})
    with pytest.raises(V1Error, match="p.extra"):
        weights.load_into(module, handle, "p.")


def test_missing_module_key_fails_strict_load(tmp_path):
    module = torch.nn.Linear(2, 2)
    handle = _tiny_file(tmp_path, {"p.weight": torch.ones(2, 2)})
    with pytest.raises(V1Error, match="bias"):
        weights.load_into(module, handle, "p.")


def test_vocoder_unused_mel_keys_are_tolerated_and_nothing_else(tmp_path):
    module = torch.nn.Linear(2, 2)
    base = {"p.weight": torch.ones(2, 2), "p.bias": torch.zeros(2)}
    handle = _tiny_file(tmp_path, {**base, "p.mel_transform.window": torch.zeros(1)})
    weights.load_into(module, handle, "p.", tolerated=("mel_transform.",))
    handle = _tiny_file(tmp_path, {**base, "p.mel_transform.window": torch.zeros(1),
                                   "p.other": torch.zeros(1)})
    with pytest.raises(V1Error, match="other"):
        weights.load_into(module, handle, "p.", tolerated=("mel_transform.",))


def test_shape_mismatch_names_the_key(tmp_path):
    module = torch.nn.Linear(2, 2)
    handle = _tiny_file(tmp_path, {"p.weight": torch.ones(3, 3), "p.bias": torch.zeros(2)})
    with pytest.raises(V1Error, match="p.weight"):
        weights.load_into(module, handle, "p.")


def test_tokenizer_from_spiece_bytes_matches_sentencepiece_and_adds_eos(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    pytest.importorskip("transformers")
    corpus = tmp_path / "c.txt"
    corpus.write_text("\n".join(["lofi hip hop mellow piano soft drums dreamy",
                                 "rock electric guitar loud drums",
                                 "jazz saxophone slow smooth night"] * 20), encoding="utf-8")
    prefix = tmp_path / "m"
    spm.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(prefix), vocab_size=30, hard_vocab_limit=False,
                                   pad_id=0, eos_id=1, bos_id=2, unk_id=3)
    raw = (tmp_path / "m.model").read_bytes()
    tok = weights.build_tokenizer(raw)
    proc = spm.SentencePieceProcessor(model_file=str(tmp_path / "m.model"))
    for text in ("lofi piano", "rock drums loud"):
        assert tok.encode(text).ids == proc.encode(text) + [1]


class _LegacyParameter(torch.nn.Module):
    """A module whose parameter comes from the legacy ``torch.Tensor`` constructor."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.bias_u = torch.nn.Parameter(torch.Tensor(2, 3))


def test_build_on_puts_every_parameter_on_the_device_including_legacy_constructors():
    module = weights.build_on(_LegacyParameter, "meta", torch.bfloat16)
    assert {p.device.type for p in module.parameters()} == {"meta"}
    assert {p.dtype for p in module.parameters()} == {torch.bfloat16}


def test_the_vendored_lyric_encoder_builds_entirely_on_the_requested_device():
    pytest.importorskip("diffusers")
    from localm.media.acestep_v1.vendor.ace_step_transformer import ACEStepTransformer2DModel
    module = weights.build_on(lambda: ACEStepTransformer2DModel(**weights._config("dit.json")),
                              "meta", torch.bfloat16)
    assert {p.device.type for p in module.parameters()} == {"meta"}
    assert {b.device.type for b in module.buffers()} <= {"meta"}


def test_the_checkpoint_file_reads_float8_and_unsigned_tensors(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    stored = {"a": torch.tensor([1.0, -2.0], dtype=torch.float32).to(torch.float8_e4m3fn),
              "b": torch.tensor([4.0, 0.5], dtype=torch.float32).to(torch.float8_e5m2),
              "c": torch.tensor([1, 65000], dtype=torch.uint16),
              "d": torch.tensor([7], dtype=torch.uint32)}
    path = tmp_path / "t.safetensors"
    safetensors_torch.save_file(stored, str(path))
    with weights.CheckpointFile(str(path)) as handle:
        for name, tensor in stored.items():
            got = handle.get_tensor(name)
            assert got.dtype == tensor.dtype, name
            assert torch.equal(got.to(torch.float64), tensor.to(torch.float64)), name
    safetensors_torch.save_file({"weight": stored["a"].reshape(1, 2)}, str(tmp_path / "w.safetensors"))
    module = torch.nn.Linear(2, 1, bias=False)
    with weights.CheckpointFile(str(tmp_path / "w.safetensors")) as handle:
        weights.load_into(module, handle, "")
    assert module.weight.detach().tolist() == [[1.0, -2.0]]


def _raw_checkpoint(path, header):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 8)
    return path


def test_a_dtype_the_engine_cannot_read_is_refused_by_name_from_the_header(tmp_path):
    name = weights.DIT_PREFIX + "odd"
    path = _raw_checkpoint(tmp_path / "v1.safetensors",
                           {name: {"dtype": "F4_X", "shape": [2], "data_offsets": [0, 1]}})
    with pytest.raises(weights.V1Error, match="odd as F4_X"):
        weights.check_checkpoint(path)
    with weights.CheckpointFile(path) as handle:
        with pytest.raises(weights.V1Error, match="odd as F4_X"):
            handle.get_tensor(name)
    other = _raw_checkpoint(tmp_path / "other.safetensors",
                            {"unused.x": {"dtype": "F4_X", "shape": [2], "data_offsets": [0, 1]}})
    weights.check_checkpoint(other)


@pytest.mark.parametrize("header", [[1], "x", {"a": 1}])
def test_a_header_that_is_no_table_of_tensors_is_refused_with_the_file_closed(tmp_path, monkeypatch, header):
    import builtins

    opened = []

    def spy(*a, **k):
        opened.append(builtins.open(*a, **k))
        return opened[-1]

    path = _raw_checkpoint(tmp_path / "bad.safetensors", header)
    monkeypatch.setattr(weights, "open", spy, raising=False)
    with pytest.raises(ValueError) as e:
        weights.CheckpointFile(path)
    assert opened and opened[0].closed, e
    with pytest.raises(weights.V1Error, match="header cannot be read"):
        weights.check_checkpoint(path)
