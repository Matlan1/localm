# SPDX-License-Identifier: AGPL-3.0-or-later
"""The [gpu] ROCm stack is pinned by URL, never by index.

uv keeps an index-installed package when the new requirement is another index but
replaces it for a URL requirement. torch and torchvision are URL sources, so a
`rocm` or `rocm-sdk-core` taken from an index would stay at another GPU family's
same-version build after a card swap, and `rocm_sdk` would keep reporting that
family as DEFAULT_TARGET_FAMILY.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

_PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
_STACK = ("torch", "torchvision", "torchaudio", "rocm", "rocm-sdk-core")


def _sources() -> dict:
    return tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["tool"]["uv"]["sources"]


def _bad(sources: dict) -> list[str]:
    """The stack packages whose source is not a URL on the family index torch uses."""
    family_base = sources["torch"][0]["url"].rsplit("/", 1)[0] + "/"
    bad = []
    for name in _STACK:
        entries = sources.get(name, [])
        if not entries:
            bad.append(f"{name}: no source")
        for entry in entries:
            if not entry.get("url", "").startswith(family_base):
                bad.append(f"{name}: {entry}")
    return bad


def test_the_gpu_rocm_stack_is_pinned_by_url_on_the_family_index_torch_uses():
    assert _bad(_sources()) == []


@pytest.mark.parametrize("name", ["rocm", "rocm-sdk-core"])
def test_an_index_source_for_the_stack_is_caught(name):
    sources = _sources()
    sources[name] = [{"index": "rocm-gfx1030", "marker": "sys_platform == 'win32'"}]
    assert any(line.startswith(f"{name}:") for line in _bad(sources))
