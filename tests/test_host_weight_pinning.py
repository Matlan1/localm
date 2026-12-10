# SPDX-License-Identifier: AGPL-3.0-or-later
"""A GPU load keeps the weights it holds in system RAM in the GPU backend's
pinned host buffer: no localm code outside the llama_model_params layout
names no_host, so the native default (pinned) always holds."""

from pathlib import Path

import localm

LAYOUT = Path(localm.__file__).parent / "inference" / "backends" / "llamacpp" / "_structs.py"


def test_no_localm_code_sets_no_host():
    root = Path(localm.__file__).parent
    found = [str(p.relative_to(root)) for p in root.rglob("*.py")
             if p != LAYOUT and "no_host" in p.read_text(encoding="utf-8", errors="replace")]
    assert found == []


def test_the_layout_still_declares_the_field():
    assert "no_host" in LAYOUT.read_text(encoding="utf-8")
