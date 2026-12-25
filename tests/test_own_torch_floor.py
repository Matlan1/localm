# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM's own PyTorch is 2.10 or newer everywhere LocaLM pins one. The dependency check's
exceptions are for the older one in the ExLlama plugin's own folder and hold project-wide."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.version import Version

from localm import hwdetect

ROOT = Path(__file__).resolve().parents[1]
FLOOR = Version("2.10")


def _too_old(versions):
    return [v for v in versions if Version(v) < FLOOR]


def test_the_lock_holds_no_older_torch():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [p["version"] for p in lock["package"] if p["name"] == "torch"]
    assert versions and _too_old(versions) == []


def test_no_pin_of_localms_own_names_an_older_torch():
    pins = re.findall(r"\btorch==([0-9][^\s;\"']*)", (ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pins.append(hwdetect._AMD_ROCM_WIN_TORCH.partition("==")[2])
    assert len(pins) > 1 and _too_old(pins) == []
