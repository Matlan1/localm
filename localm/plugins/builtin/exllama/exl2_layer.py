# SPDX-License-Identifier: AGPL-3.0-or-later
"""ExLlamaV3 loading EXL2 linear layers, added from Python: :func:`add_exl2` once in a
process, before a model is loaded. A layer stays packed in the card's memory and is
unpacked each time it is used."""

from __future__ import annotations

from typing import Any

import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.linear import Linear
from exllamav3.version import __version__ as exllamav3_version

from localm.inference.backends.base import ModelRefusedError

# The ExLlamaV3 whose Linear this was written against.
EXLLAMAV3_VERSION = "1.7.6"
WRONG_VERSION = ("EXL2 models run here with ExLlamaV3 {wanted}, and this installation has {found}, so the "
                 "model was not loaded. EXL3 models are not affected.")


class Exl2Linear:
    """What ExLlamaV3 asks of the inside of a Linear, for a packed EXL2 layer. It is on none
    of the fused paths: ``quant_type`` is its own and ``bc`` is None."""

    quant_type = "exl2"
    bc = None

    def __init__(self, linear, packed, bias, unpack_into):
        self.packed: Any = packed
        self.unpack_into = unpack_into
        self.key, self.out_dtype = linear.key, linear.out_dtype
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.global_scale = linear.weight_scale
        if bias is not None:
            padded = bias.new_zeros(self.out_features, dtype=torch.half)
            padded[: bias.shape[0]] = bias
            bias = padded
        self.bias = bias

    @property
    def device(self):
        return self.packed.words.device

    def storage_bytes(self) -> int:
        parts = [self.packed.words, self.packed.scales, self.packed.rows]
        parts += [] if self.bias is None else [self.bias]
        return sum(t.numel() * t.element_size() for t in parts)

    def get_weight_tensor(self) -> torch.Tensor:
        """A fresh half precision (in_features, out_features) weight, zero beyond the file's
        rows and columns."""
        weight = torch.empty((self.in_features, self.out_features), dtype=torch.half, device=self.device)
        weight[self.packed.count:].zero_()
        weight[:, self.packed.width:].zero_()
        self.unpack_into(weight, self.packed)
        return weight.mul_(self.global_scale) if self.global_scale != 1.0 else weight

    def get_bias_tensor(self):
        return self.bias

    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        dtype = out_dtype or self.out_dtype or torch.half
        rows = x.reshape(-1, x.shape[-1])
        weight = self.get_weight_tensor()
        if dtype == rows.dtype == torch.half:
            out = rows @ weight
        else:
            # ExLlamaV3's half precision product, summed in full precision.
            out = torch.empty((rows.shape[0], self.out_features), dtype=dtype, device=x.device)
            ext.hgemm(rows, weight, out)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*x.shape[:-1], self.out_features)

    def unload(self) -> None:
        self.packed = self.bias = None


def add_exl2(reader, kernel) -> None:
    """Teach ExLlamaV3's Linear the EXL2 layers, with *reader* (:mod:`exl2_file`) and *kernel*
    (:mod:`exl2_kernel`). A second call changes nothing. Raises ModelRefusedError for another
    ExLlamaV3 than :data:`EXLLAMAV3_VERSION`."""
    if exllamav3_version.split("+")[0] != EXLLAMAV3_VERSION:
        raise ModelRefusedError(WRONG_VERSION.format(wanted=EXLLAMAV3_VERSION, found=exllamav3_version))
    if getattr(Linear, "_localm_exl2", False):
        return
    original_load, original_size = Linear.load, Linear.storage_size
    original_format = Linear.quant_format_id

    def packed_key(linear):
        """The tensor key of *linear* that holds EXL2 tensors, or None."""
        stc = linear.config.stc
        for key in [linear.key] + ([linear.alt_key] if linear.alt_key else []):
            if stc.has_tensor(f"{key}.q_weight"):
                return key
            if stc.has_tensor(f"{key}.weight"):
                return None
        return None

    def load(self, device, **kwargs):
        key = packed_key(self)
        if key is None:
            return original_load(self, device, **kwargs)
        if self.is_sliced:
            raise ModelRefusedError(f"EXL2 layers cannot be split across cards by tensor (layer {key}).")
        stc = self.config.stc

        def get(name):
            return stc.get_tensor(f"{key}.{name}", device, no_defer=True)

        tensors = {name: get(name) for name in reader.NAMES if stc.has_tensor(f"{key}.{name}")}
        packed = reader.read_layer(tensors, self.in_features_unpadded, self.out_features_unpadded, key)
        bias = get("bias") if stc.has_tensor(f"{key}.bias") else None
        if bias is not None and (bias.dim() != 1 or bias.numel() > self.out_features):
            raise ModelRefusedError(reader.WRONG_FILE.format(key=key, what=f"bias has shape {list(bias.shape)}"))
        self.device = device
        self.inner = Exl2Linear(self, packed, bias, kernel.unpack_into)
        self.quant_type = Exl2Linear.quant_type

    def storage_size(self):
        """Before a load, an EXL2 layer counts the bytes of its file tensors."""
        key = packed_key(self) if self.inner is None else None
        if key is None:
            return original_size(self)
        stc = self.config.stc
        return sum(stc.get_tensor_size(f"{key}.{name}") for name in (*reader.NAMES, "bias")
                   if stc.has_tensor(f"{key}.{name}"))

    def quant_format_id(self):
        return Exl2Linear.quant_type if packed_key(self) else original_format(self)

    Linear.load = load
    Linear.storage_size = storage_size
    Linear.quant_format_id = quant_format_id
    Linear._localm_exl2 = True
