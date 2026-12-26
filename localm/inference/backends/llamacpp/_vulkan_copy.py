# SPDX-License-Identifier: AGPL-3.0-or-later
"""The video memory ggml-vulkan takes for itself while a context fills: a copy
of the K and V of one layer, as f16, for the cells the attention reads. It
grows in steps of :data:`STEP_BYTES`, is made by batches of at least
:data:`MIN_BATCH_TOKENS` tokens (:func:`copying_batch`), stays until the context is freed and is in no figure the runtime
reports. Each GPU of a split has one of its own.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from localm.kv_cache import KV_CACHE_F16

STEP_BYTES = 16 * 1024 ** 2
MIN_BATCH_TOKENS = 64
SURE_BATCH_TOKENS = 256

# Free VRAM a growing context leaves on each GPU beside the copy, on Linux with
# the Vulkan runtime. See test_the_vulkan_margin_holds_what_was_measured.
MARGIN_BYTES = 512 * 1024 ** 2

# The largest layer's part of a token's KV bytes when the header does not give it.
UNREAD_SHARE = 1 / 8

# Device descriptions of GPUs that read a normal cache of one conversation
# without copying it: NVIDIA, Intel and AMD RDNA4.
_NO_COPY = re.compile(r"nvidia|geforce|\bintel\b|\brx ?90\d\d\b|\bnavi ?4\d\b|\bgfx12\d\d\b",
                      re.IGNORECASE)


def makes_copy(conversations: int, kv_cache_type: Optional[str], indexed: bool,
               gpus: Iterable[str]) -> bool:
    """Whether the runtime copies a layer for a context of *conversations*
    sequences whose cache is stored as *kv_cache_type* (None means f16):
    False only for one conversation with an f16 cache, attention that does not
    pick its cells by an index (*indexed*), and *gpus* (device descriptions)
    that are all known to read it in place. No description counts as unknown."""
    if conversations > 1 or indexed or (kv_cache_type or KV_CACHE_F16) != KV_CACHE_F16:
        return True
    names = list(gpus)
    return not names or not all(_NO_COPY.search(name or "") for name in names)


def copying_batch(conversations: int, kv_cache_type: Optional[str], indexed: bool) -> int:
    """The fewest tokens a batch needs to make the copy, for a context as in
    :func:`makes_copy`: 256 for one conversation with an f16 cache read in
    place, else :data:`MIN_BATCH_TOKENS`."""
    rows = conversations > 1 or indexed or (kv_cache_type or KV_CACHE_F16) != KV_CACHE_F16
    return MIN_BATCH_TOKENS if rows else SURE_BATCH_TOKENS


def copy_bytes(per_token: int, cells: int) -> int:
    """Bytes of the copy for *cells* cells at *per_token* bytes each, in whole
    steps."""
    return -(-max(0, int(per_token) * int(cells)) // STEP_BYTES) * STEP_BYTES
