# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test helper: make the localm tree look like a pip install, which has no
``runtime`` folder beside its package, so the runtime folder is the one of the
``localm_llama_runtime`` package a test puts into ``sys.modules``."""

from __future__ import annotations

from pathlib import Path

from localm import runtime_location


def as_pip_install(monkeypatch, root) -> None:
    monkeypatch.setattr(runtime_location, "install_root", lambda: Path(root))
