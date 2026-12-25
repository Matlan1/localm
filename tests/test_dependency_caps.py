# SPDX-License-Identifier: AGPL-3.0-or-later
"""Upper bounds in pyproject.toml that keep a fresh install resolvable.

setup.bat, setup.sh and the graphical installer install from uv.lock, and fall
back to `uv pip install -e .` (which resolves from pyproject.toml) when the
folder has none, so these bounds are what a new install without a lock gets.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def _base_requirement(name: str) -> Requirement:
    deps = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = [Requirement(d) for d in deps["project"]["dependencies"]]
    found = [r for r in reqs if r.name.lower() == name]
    assert len(found) == 1, f"expected one {name} requirement, got {found}"
    return found[0]


def test_huggingface_hub_stays_below_what_tokenizers_accepts():
    """tokenizers, which faster-whisper and transformers pull in, requires
    huggingface-hub<3.0. Allowing 3.x makes the resolver take it and fall back
    to tokenizers 0.13.3, which has no Python 3.12 wheel and needs a Rust
    compiler to build, so the install fails on most machines."""
    spec = _base_requirement("huggingface-hub").specifier
    assert not spec.contains("3.0.0"), spec
    assert spec.contains("2.8.0"), spec


def test_the_lock_agrees_with_the_cap():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    hub = [p for p in lock["package"] if p["name"] == "huggingface-hub"]
    assert hub, "huggingface-hub is missing from uv.lock"
    for p in hub:
        assert _base_requirement("huggingface-hub").specifier.contains(p["version"]), p


def test_the_way_back_to_an_older_version_stays_open():
    """The update programs of 0.3.4 to 0.3.7b2, which carry out the way back to those versions,
    see the older packages in front of the installed ones. opentelemetry has no __init__.py, so
    Python joins both folders, and opentelemetry/logs, new in 1.46, is found beside an
    environment_variables that lacks what it imports: fastapi does not load, and the way back
    is refused."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    found = [p["version"] for p in lock["package"] if p["name"] == "opentelemetry-api"]
    assert len(found) == 1 and tuple(int(n) for n in found[0].split(".")[:2]) < (1, 46), found
