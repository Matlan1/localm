# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stand-in GGUF file for tests that mock the load: it passes the header check."""

from __future__ import annotations


def stub_gguf(size: int = 4096, tag: bytes = b"") -> bytes:
    """A whole version 3 GGUF header with no metadata and no tensors, then *tag*,
    zero padded to *size* bytes. A different *tag* gives a different file."""
    return (b"GGUF\x03".ljust(24, b"\0") + tag).ljust(size, b"\0")
