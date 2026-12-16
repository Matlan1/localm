"""Quantize and dequantize rows with the ggml library shipped in localm's own
runtime, for tests that need honest blocks of every tensor type.

``Quantizer()`` raises :class:`HarnessUnavailable` when the runtime has no
ggml base library or it lacks the functions used here.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from localm.model_manager.gguf import GGML_TYPE_BLOCKS


class HarnessUnavailable(RuntimeError):
    """The ggml library of the runtime cannot be used."""


# Types ggml_quantize_chunk aborts the process on: Q8_1, Q8_K and the integer and F64 types.
_NO_QUANTIZER = frozenset({9, 15, 24, 25, 26, 27, 28})


class _Traits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


_TO_FLOAT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


def _library_names() -> list[str]:
    if sys.platform == "win32":
        return ["ggml-base.dll"]
    if sys.platform == "darwin":
        return ["libggml-base.dylib"]
    return ["libggml-base.so"]


def _runtime_folder() -> Optional[Path]:
    explicit = os.environ.get("LLAMA_CPP_LIB")
    if explicit:
        p = Path(explicit)
        return p if p.is_dir() else p.parent
    from localm.config import find_binary_dir
    found = find_binary_dir()
    return Path(found) if found else None


class Quantizer:
    """ggml's quantizers and ``to_float`` converters, through ctypes."""

    def __init__(self, folder: Optional[Path] = None):
        folder = folder or _runtime_folder()
        if folder is None:
            raise HarnessUnavailable("no runtime folder")
        lib = next((folder / n for n in _library_names() if (folder / n).is_file()), None)
        if lib is None:
            raise HarnessUnavailable(f"no ggml base library in {folder.name}")
        if sys.platform == "win32":
            os.add_dll_directory(str(folder))
        try:
            self._lib = ctypes.CDLL(str(lib))
            self._lib.ggml_quantize_chunk.restype = ctypes.c_size_t
            self._lib.ggml_quantize_chunk.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            self._lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
            self._lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
            self._lib.ggml_validate_row_data.restype = ctypes.c_bool
            self._lib.ggml_validate_row_data.argtypes = [
                ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
            self._lib.ggml_get_type_traits.restype = ctypes.POINTER(_Traits)
            self._lib.ggml_get_type_traits.argtypes = [ctypes.c_int]
            self._lib.ggml_blck_size.restype = ctypes.c_int64
            self._lib.ggml_blck_size.argtypes = [ctypes.c_int]
            self._lib.ggml_type_size.restype = ctypes.c_size_t
            self._lib.ggml_type_size.argtypes = [ctypes.c_int]
        except (OSError, AttributeError) as exc:
            raise HarnessUnavailable(f"{lib.name} cannot be used: {exc}") from exc

    def known(self, type_id: int) -> bool:
        """Whether the library knows *type_id* with the block size and byte size
        of ``GGML_TYPE_BLOCKS``."""
        spec = GGML_TYPE_BLOCKS.get(type_id)
        if spec is None:
            return False
        try:
            return (self._lib.ggml_blck_size(type_id) == spec[1]
                    and self._lib.ggml_type_size(type_id) == spec[2])
        except OSError:
            return False

    def _traits(self, type_id: int) -> _Traits:
        ptr = self._lib.ggml_get_type_traits(type_id)
        if not ptr:
            raise HarnessUnavailable(f"no type traits for type {type_id}")
        traits = ptr.contents
        spec = GGML_TYPE_BLOCKS[type_id]
        if traits.blck_size != spec[1] or traits.type_size != spec[2]:
            raise HarnessUnavailable("the type traits layout does not match this library")
        return traits

    def requires_imatrix(self, type_id: int) -> bool:
        return bool(self._lib.ggml_quantize_requires_imatrix(type_id))

    def can_quantize(self, type_id: int) -> bool:
        """Whether a row of zeros quantizes to a valid block of *type_id*."""
        if type_id in _NO_QUANTIZER or not self.known(type_id):
            return False
        try:
            blk = GGML_TYPE_BLOCKS[type_id][1]
            data = self.quantize(type_id, [0.0] * blk, imatrix=[1.0] * blk)
        except (HarnessUnavailable, ValueError, OSError):
            return False
        return len(data) == GGML_TYPE_BLOCKS[type_id][2]

    def can_dequantize(self, type_id: int) -> bool:
        """Whether the library has a ``to_float`` for *type_id*."""
        return bool(self.known(type_id) and self._traits(type_id).to_float)

    def quantize(self, type_id: int, values: Sequence[float],
                 imatrix: Optional[Sequence[float]] = None) -> bytes:
        """The blocks of *type_id* for one row of *values* (a whole number of
        blocks). An imatrix is passed to the quantizer when given; types that
        require one get all ones."""
        spec = GGML_TYPE_BLOCKS.get(type_id)
        if spec is None or type_id in _NO_QUANTIZER or not self.known(type_id):
            raise ValueError(f"type {type_id} cannot be quantized by this library")
        n = len(values)
        if n == 0 or n % spec[1]:
            raise ValueError("values must be a whole number of blocks")
        if imatrix is None and self.requires_imatrix(type_id):
            imatrix = [1.0] * n
        src = (ctypes.c_float * n)(*values)
        out_size = n // spec[1] * spec[2]
        dst = ctypes.create_string_buffer(out_size)
        im = None
        if imatrix is not None:
            if len(imatrix) != n:
                raise ValueError("the imatrix needs one value per weight")
            im = (ctypes.c_float * n)(*imatrix)
        written = self._lib.ggml_quantize_chunk(type_id, src, dst, 0, 1, n, im)
        if written != out_size:
            raise ValueError(f"the quantizer wrote {written} bytes, expected {out_size}")
        return dst.raw

    def dequantize(self, type_id: int, data: bytes, n: int) -> list[float]:
        """The *n* weights *data* holds, through the library's ``to_float``."""
        traits = self._traits(type_id)
        if not traits.to_float:
            raise ValueError(f"type {type_id} has no to_float")
        buf = ctypes.create_string_buffer(bytes(data), len(data))
        out = (ctypes.c_float * n)()
        _TO_FLOAT(traits.to_float)(ctypes.cast(buf, ctypes.c_void_p), out, n)
        return list(out)

    def valid(self, type_id: int, data: bytes) -> bool:
        """The library's own check of *data* (``ggml_validate_row_data``)."""
        buf = ctypes.create_string_buffer(bytes(data), len(data))
        return bool(self._lib.ggml_validate_row_data(
            type_id, ctypes.cast(buf, ctypes.c_void_p), len(data)))
