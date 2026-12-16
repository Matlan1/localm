# SPDX-License-Identifier: AGPL-3.0-or-later
"""Splitting an all-in-one ACE-Step v1 checkpoint into its model parts."""

import contextlib
import json
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from . import V1Error

VENDOR = Path(__file__).parent / "vendor"
DIT_PREFIX = "model.diffusion_model."
UMT5_PREFIX = "text_encoders.umt5base.transformer."
SPIECE_KEY = "text_encoders.spiece_model"
DCAE_PREFIX = "vae.dcae."
VOCODER_PREFIX = "vae.vocoder."
VOCODER_UNUSED = ("mel_transform.",)
TAG_MAX_TOKENS = 256

_PARTS = (
    ("DiT transformer", lambda k: k.startswith(DIT_PREFIX)),
    ("UMT5 text encoder", lambda k: k.startswith(UMT5_PREFIX)),
    ("tokenizer", lambda k: k == SPIECE_KEY),
    ("DCAE autoencoder", lambda k: k.startswith(DCAE_PREFIX)),
    ("vocoder", lambda k: k.startswith(VOCODER_PREFIX)),
)


@dataclass
class Components:
    dit: object
    umt5: object
    dcae: object
    vocoder: object
    tokenizer: object
    lyric_tokenizer: object


def missing_parts(keys) -> list:
    """Names of the model parts that no key of *keys* belongs to."""
    keys = list(keys)
    return [name for name, belongs in _PARTS if not any(belongs(k) for k in keys)]


def build_tokenizer(spiece: bytes):
    """A fast tokenizer for the UMT5 prompt encoder from the checkpoint's sentencepiece
    bytes: truncates at 256 tokens and ends every sequence with the end-of-sequence id.
    Characters outside the vocabulary map to the unknown token (no byte fallback)."""
    from transformers.convert_slow_tokenizer import T5Converter

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "spiece.model"
        path.write_bytes(spiece)
        ids = {"</s>": 1, "<pad>": 0, "<unk>": 3}
        slow = SimpleNamespace(vocab_file=str(path), additional_special_tokens=[], _extra_ids=0,
                               extra_ids=0, legacy=False, add_prefix_space=True,
                               convert_tokens_to_ids=ids.__getitem__)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tokenizer = T5Converter(slow).converted()
    tokenizer.enable_truncation(TAG_MAX_TOKENS)
    return tokenizer


def load_into(module, handle, prefix: str, tolerated=()) -> None:
    """Copy the tensors of *handle* (an open safetensors file) under *prefix* into the
    same-named tensors of *module*, one at a time. Keys under *tolerated* name
    prefixes are ignored; any other unexpected, missing or mis-shaped key raises
    :class:`V1Error`. Tied tensors count as present when their twin is."""
    own = module.state_dict()
    stored = {k[len(prefix):]: k for k in handle.keys() if k.startswith(prefix)}
    unexpected = sorted(k for k in stored if k not in own and not k.startswith(tuple(tolerated)))
    if unexpected:
        raise V1Error(f"The checkpoint has tensors this model does not use: "
                      f"{', '.join(prefix + k for k in unexpected[:5])}")
    tied = {own[k].data_ptr() for k in stored if k in own}
    missing = sorted(k for k in own if k not in stored and own[k].data_ptr() not in tied)
    if missing:
        raise V1Error(f"The checkpoint lacks tensors this model needs: "
                      f"{', '.join(prefix + k for k in missing[:5])}")
    for key, full in stored.items():
        if key not in own:
            continue
        tensor = handle.get_tensor(full)
        if tuple(tensor.shape) != tuple(own[key].shape):
            raise V1Error(f"Tensor {full} has shape {tuple(tensor.shape)}, the model expects "
                          f"{tuple(own[key].shape)}")
        own[key].copy_(tensor)


def _config(name: str) -> dict:
    data = json.loads((VENDOR / "configs" / name).read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def float32_bytes(path: str) -> int:
    """Bytes the transformer, UMT5 encoder, autoencoder and vocoder of the checkpoint at
    *path* take as float32 weights, from the file's header alone."""
    import math

    from safetensors import safe_open

    prefixes = (DIT_PREFIX, UMT5_PREFIX, DCAE_PREFIX, VOCODER_PREFIX)
    with safe_open(path, "pt") as handle:
        return sum(math.prod(handle.get_slice(key).get_shape()) * 4
                   for key in handle.keys() if key.startswith(prefixes))


@contextlib.contextmanager
def _built_on(device: str, dtype):
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(previous)


def build_on(factory, device: str, dtype):
    """``factory()`` built with *dtype* on *device*, with every parameter and buffer,
    including those created through legacy tensor constructors, moved there."""
    with _built_on(device, dtype):
        module = factory()
    return module.eval().to(device=device, dtype=dtype)


def load_components(path: str, device: str, dtype) -> Components:
    """Build the transformer, UMT5 encoder (both in *dtype*), autoencoder and vocoder
    (float32), the prompt tokenizer and the lyric tokenizer from the all-in-one
    checkpoint at *path*, on *device*. Raises :class:`V1Error` naming any missing part."""
    import torch
    from diffusers import AutoencoderDC
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import UMT5Config, UMT5EncoderModel

    from .vendor.ace_step_transformer import ACEStepTransformer2DModel
    from .vendor.music_vocoder import ADaMoSHiFiGANV1

    with safe_open(path, "pt", device=device) as handle:
        missing = missing_parts(handle.keys())
        if missing:
            raise V1Error("This file is not a complete ACE-Step v1 checkpoint; it lacks: "
                          + ", ".join(missing))
        dit = build_on(lambda: ACEStepTransformer2DModel(**_config("dit.json")), device, dtype)
        umt5 = build_on(lambda: UMT5EncoderModel(UMT5Config.from_dict(_config("umt5.json"))),
                        device, dtype)
        dcae = build_on(lambda: AutoencoderDC.from_config(_config("dcae.json")), device,
                        torch.float32)
        vocoder = build_on(lambda: ADaMoSHiFiGANV1(**_config("vocoder.json")), device,
                           torch.float32)
        load_into(dit, handle, DIT_PREFIX)
        load_into(umt5, handle, UMT5_PREFIX)
        load_into(dcae, handle, DCAE_PREFIX)
        load_into(vocoder, handle, VOCODER_PREFIX, tolerated=VOCODER_UNUSED)
        spiece = bytes(handle.get_tensor(SPIECE_KEY).cpu().numpy().tobytes())
    lyric_tokenizer = Tokenizer.from_file(str(VENDOR / "vocab.json"))
    if lyric_tokenizer.get_vocab_size() != dit.lyric_embs.num_embeddings:
        raise V1Error("The lyric vocabulary does not match this checkpoint's transformer")
    return Components(dit, umt5, dcae, vocoder, build_tokenizer(spiece), lyric_tokenizer)
