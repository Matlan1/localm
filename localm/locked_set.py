# SPDX-License-Identifier: AGPL-3.0-or-later
"""The package versions a release was made with, read from its ``uv.lock``, for the steps
that install PyTorch's side of localm with ``uv pip`` and so do not read that file
themselves. Imports only the standard library: the update program loads it by path."""

from __future__ import annotations

import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path

#: PyTorch's own packages. Their build follows the graphics card, never the lock.
TORCH = ("torch", "torchvision", "torchaudio")
#: The extras of the Hugging Face step, and the packages it adds to them on every system.
HF_EXTRAS = ("hf", "audio")
HF_MORE = ("timm", "open-clip-torch")
#: The oldest PyTorch the locked Hugging Face packages can be installed beside.
TORCH_FLOOR = (2, 10)


def _reached(root, extras: Iterable[str], more: Iterable[str], through_torch: bool,
             applies: Callable[[str], bool] = lambda _marker: True) -> dict:
    """``{name: {versions}}`` of what the lock at *root* names for localm's dependencies,
    *extras* and the packages *more*; past PyTorch's packages only with *through_torch*,
    and only where *applies* holds for the marker. Empty without a readable lock."""
    try:
        with open(Path(root) / "uv.lock", "rb") as f:
            entries = tomllib.load(f).get("package") or []
    except (OSError, ValueError, RecursionError):
        return {}
    named: dict = {}
    for entry in entries:
        named.setdefault(entry.get("name"), []).append(entry)
    todo = [{"name": "localm", "extra": list(extras)}, *({"name": n} for n in more)]
    out: dict = {}
    seen = set()
    while todo:
        want = todo.pop()
        name, version = want["name"], want.get("version")
        key = (name, version, *want.get("extra", ()))
        if key in seen or (name in TORCH and not through_torch) or not applies(want.get("marker", "")):
            continue
        seen.add(key)
        for entry in named.get(name, ()):
            if version in (None, entry.get("version")):
                out.setdefault(name, set()).add(entry.get("version"))
                todo += entry.get("dependencies", [])
                for extra in want.get("extra", ()):
                    todo += entry.get("optional-dependencies", {}).get(extra, [])
    out.pop("localm", None)
    return out


def versions(root, extras: Iterable[str] = HF_EXTRAS, more: Iterable[str] = HF_MORE,
             applies: Callable[[str], bool] = lambda _marker: True) -> dict:
    """``{name: version}`` of what the lock at *root* names for localm's dependencies,
    *extras* and *more* where *applies* holds for the marker, without PyTorch's packages
    and what only they need. A package locked in several versions is left out."""
    return {name: next(iter(found)) for name, found in
            sorted(_reached(root, extras, more, False, applies).items()) if len(found) == 1}


def torch_only(root, extras: Iterable[str]) -> list:
    """The packages the lock at *root* names for *extras* that follow the installed PyTorch:
    its own, and what it needs and neither localm nor the Hugging Face packages do."""
    there = set(_reached(root, extras, (), True))
    if not there & set(TORCH):
        return []
    return sorted((there & set(_reached(root, (), TORCH, True))) - set(_reached(root, HF_EXTRAS, HF_MORE, False)))


def too_old(torch: str) -> bool:
    """Whether the PyTorch version *torch* ("2.9.1+cu126") is older than :data:`TORCH_FLOOR`."""
    try:
        return tuple(int(p) for p in torch.split("+")[0].split(".")[:2]) < TORCH_FLOOR
    except ValueError:
        return False


def constraints(root, torch: str = "") -> list:
    """The lines ``name==version`` that hold the Hugging Face step to the lock at *root*;
    none beside a PyTorch (*torch*, its version) that is too old for them."""
    return [] if too_old(torch) else [f"{n}=={v}" for n, v in versions(root).items()]
