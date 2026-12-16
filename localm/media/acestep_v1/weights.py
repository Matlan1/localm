# SPDX-License-Identifier: AGPL-3.0-or-later
"""Splitting an all-in-one ACE-Step v1 checkpoint into its model parts."""

import contextlib
import json
import math
import struct
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
    dit: Any
    umt5: Any
    dcae: Any
    vocoder: Any
    tokenizer: Any
    lyric_tokenizer: Any

_DTYPES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
           "F8_E4M3": "float8_e4m3fn", "F8_E4M3FNUZ": "float8_e4m3fnuz",
           "F8_E5M2": "float8_e5m2", "F8_E5M2FNUZ": "float8_e5m2fnuz", "C64": "complex64",
           "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8",
           "U64": "uint64", "U32": "uint32", "U16": "uint16", "U8": "uint8", "BOOL": "bool"}


class CheckpointFile:
    """A safetensors file read tensor by tensor with ordinary file reads. Opening it
    takes only the header; no mapping of the file is held, so the system memory a load
    takes is the tensors built, not the size of the file. Use as a context manager."""

    def __init__(self, path):
        self._file = open(path, "rb")
        try:
            (size,) = struct.unpack("<Q", self._file.read(8))
            header = json.loads(self._file.read(size))
            if isinstance(header, dict):
                header.pop("__metadata__", None)
            if not isinstance(header, dict) or not all(isinstance(v, dict) for v in header.values()):
                raise ValueError("the header is not a table of tensors")
        except Exception:
            self._file.close()
            raise
        self._header = header
        self._base = 8 + size

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._file.close()

    def keys(self) -> list:
        return list(self._header)

    def shape(self, name: str) -> tuple:
        return tuple(self._header[name]["shape"])

    def dtype_name(self, name: str) -> str:
        """The stored dtype of the tensor *name*, as the file spells it."""
        return str(self._header[name].get("dtype"))

    def get_tensor(self, name: str):
        """The tensor *name* as a CPU tensor of its stored dtype."""
        import torch

        entry = self._header[name]
        dtype = getattr(torch, _DTYPES.get(self.dtype_name(name), ""), None)
        if dtype is None:
            raise V1Error(_unreadable(name, self.dtype_name(name)))
        start, end = entry["data_offsets"]
        shape = tuple(entry["shape"])
        if end == start:
            return torch.empty(shape, dtype=dtype)
        buffer = bytearray(end - start)
        self._file.seek(self._base + start)
        if self._file.readinto(buffer) != len(buffer):
            raise V1Error(f"The checkpoint ends before tensor {name} does")
        return torch.frombuffer(buffer, dtype=torch.uint8).view(dtype).reshape(shape)


def _unreadable(name: str, dtype_name: str) -> str:
    return (f"The checkpoint stores the tensor {name} as {dtype_name}, which this PyTorch "
            "cannot read; use another ACE-Step v1 all-in-one checkpoint")


def check_checkpoint(path) -> None:
    """Raise :class:`V1Error` when the header of the checkpoint at *path* cannot be read, or
    stores a tensor of a model part in a dtype the engine does not read. Reads the header
    only and does not import torch."""
    prefixes = (DIT_PREFIX, UMT5_PREFIX, DCAE_PREFIX, VOCODER_PREFIX, SPIECE_KEY)
    try:
        with CheckpointFile(path) as handle:
            for name in _names(handle):
                if name.startswith(prefixes) and handle.dtype_name(name) not in _DTYPES:
                    raise V1Error(_unreadable(name, handle.dtype_name(name)))
    except (OSError, ValueError, struct.error) as e:
        raise V1Error(f"The checkpoint header cannot be read: {e}") from e


ARENA_MIN_BYTES = 1 << 20
_ARENA_ALIGN = 64


class _CpuArena:
    """A torch function mode that serves the large tensors a module creates with
    ``torch.empty`` as slices of one allocation of *capacity* bytes. One allocation
    takes its own size from system memory; the many large allocations of a module's
    weights each take more than their size. A request that does not fit takes an
    ordinary allocation."""

    def __new__(cls, capacity: int):
        import torch
        from torch.overrides import TorchFunctionMode

        class Arena(TorchFunctionMode):
            def __init__(self):
                super().__init__()
                self.buffer = torch.empty(capacity, dtype=torch.uint8)
                self.used = 0

            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.empty and kwargs.get("device") in (None, "cpu", torch.device("cpu")) \
                        and not kwargs.get("pin_memory"):
                    size = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list, torch.Size)) \
                        else args
                    dtype = kwargs.get("dtype") or torch.get_default_dtype()
                    nbytes = math.prod(size) * torch.empty((), dtype=dtype).element_size()
                    start = self.used
                    if nbytes >= ARENA_MIN_BYTES and start + nbytes <= capacity:
                        self.used = start + -(-nbytes // _ARENA_ALIGN) * _ARENA_ALIGN
                        view = self.buffer[start:start + nbytes].view(dtype).reshape(tuple(size))
                        return view.requires_grad_(bool(kwargs.get("requires_grad")))
                return func(*args, **kwargs)

        return Arena()


def _names(handle) -> list:
    """The tensor names of *handle* (a :class:`CheckpointFile` or a safetensors handle)."""
    return list(handle.keys())


def part_bytes(handle, prefix, itemsize: int) -> int:
    """Bytes the tensors of *handle* under *prefix* take stored with *itemsize*-byte
    elements, each padded for placement in an arena."""
    return sum(-(-math.prod(handle.shape(k)) * itemsize // _ARENA_ALIGN) * _ARENA_ALIGN
               for k in _names(handle) if k.startswith(prefix))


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
    stored = {k[len(prefix):]: k for k in _names(handle) if k.startswith(prefix)}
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
    prefixes = (DIT_PREFIX, UMT5_PREFIX, DCAE_PREFIX, VOCODER_PREFIX)
    with CheckpointFile(path) as handle:
        return sum(math.prod(handle.shape(key)) * 4
                   for key in _names(handle) if key.startswith(prefixes))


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


def build_on(factory, device: str, dtype, arena_bytes: int = 0):
    """``factory()`` built with *dtype* on *device*, with every parameter and buffer,
    including those created through legacy tensor constructors, moved there. On the CPU
    with *arena_bytes* above zero the module's large tensors are placed in one
    allocation of that size."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(_built_on(device, dtype))
        if device == "cpu" and arena_bytes > 0:
            stack.enter_context(_CpuArena(arena_bytes))
        module = factory()
    return module.eval().to(device=device, dtype=dtype)


def import_runtime() -> None:
    """Import the libraries a load needs, so they take their memory before it starts."""
    import diffusers  # noqa: F401
    import tokenizers  # noqa: F401
    import transformers  # noqa: F401

    from .vendor import ace_step_transformer, music_vocoder  # noqa: F401


def load_components(path: str, device: str, dtype) -> Components:
    """Build the transformer, UMT5 encoder (both in *dtype*), autoencoder and vocoder
    (float32), the prompt tokenizer and the lyric tokenizer from the all-in-one
    checkpoint at *path*, on *device*. Raises :class:`V1Error` naming any missing part."""
    import torch
    from diffusers.models.autoencoders.autoencoder_dc import AutoencoderDC
    from tokenizers import Tokenizer
    from transformers import UMT5Config, UMT5EncoderModel

    from .vendor.ace_step_transformer import ACEStepTransformer2DModel
    from .vendor.music_vocoder import ADaMoSHiFiGANV1

    with CheckpointFile(path) as handle:
        missing = missing_parts(handle.keys())
        if missing:
            raise V1Error("This file is not a complete ACE-Step v1 checkpoint; it lacks: "
                          + ", ".join(missing))
        size = torch.empty((), dtype=dtype).element_size()
        dit = build_on(lambda: ACEStepTransformer2DModel(**_config("dit.json")), device, dtype,
                       part_bytes(handle, DIT_PREFIX, size))
        umt5 = build_on(lambda: UMT5EncoderModel(UMT5Config.from_dict(_config("umt5.json"))),
                        device, dtype, part_bytes(handle, UMT5_PREFIX, size))
        dcae = build_on(lambda: AutoencoderDC.from_config(_config("dcae.json")), device,
                        torch.float32, part_bytes(handle, DCAE_PREFIX, 4))
        vocoder = build_on(lambda: ADaMoSHiFiGANV1(**_config("vocoder.json")), device,
                           torch.float32, part_bytes(handle, VOCODER_PREFIX, 4))
        load_into(dit, handle, DIT_PREFIX)
        load_into(umt5, handle, UMT5_PREFIX)
        load_into(dcae, handle, DCAE_PREFIX)
        load_into(vocoder, handle, VOCODER_PREFIX, tolerated=VOCODER_UNUSED)
        spiece = bytes(handle.get_tensor(SPIECE_KEY).cpu().numpy().tobytes())
    lyric_tokenizer = Tokenizer.from_file(str(VENDOR / "vocab.json"))
    if lyric_tokenizer.get_vocab_size() != dit.lyric_embs.num_embeddings:
        raise V1Error("The lyric vocabulary does not match this checkpoint's transformer")
    return Components(dit, umt5, dcae, vocoder, build_tokenizer(spiece), lyric_tokenizer)
