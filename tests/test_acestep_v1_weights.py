# SPDX-License-Identifier: AGPL-3.0-or-later
"""Splitting the ACE-Step v1 checkpoint: missing parts, strict loads, tokenizer."""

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
