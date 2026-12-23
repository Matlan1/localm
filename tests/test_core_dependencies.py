# SPDX-License-Identifier: AGPL-3.0-or-later
"""Packages every install of localm has, whatever extras it was installed with."""

import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _core_names():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return {d.split(">")[0].split("=")[0].split("[")[0].strip() for d in project["dependencies"]}


def test_psutil_is_installed_with_every_localm():
    assert "psutil" in _core_names()
