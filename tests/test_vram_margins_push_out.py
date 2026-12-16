# SPDX-License-Identifier: AGPL-3.0-or-later
"""A margin learned from a context push-out is not applied; one learned from a
model process's death is."""

import json

import pytest

from localm.inference import vram_margins

GIB = 1024 ** 3


@pytest.fixture
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(vram_margins, "margins_path", lambda: tmp_path / "vram_margins.json")
    f = tmp_path / "m.gguf"
    f.write_bytes(b"\0" * 64)
    return str(f)


@pytest.mark.parametrize("source, applied", [
    (vram_margins.PUSH_OUT, False), (None, False),
    (vram_margins.DEATH_GPU_FAULT, True), (vram_margins.DEATH_AFTER_GROW, True),
])
def test_only_a_margin_learned_from_a_death_is_applied(model, source, applied):
    key = vram_margins.margin_key(model, "Card")
    entry = {"margin": 4 * GIB}
    if source is not None:
        entry["source"] = source
    vram_margins.margins_path().write_text(json.dumps({key: entry}), encoding="utf-8")
    assert vram_margins.recall(model, "Card") == (4 * GIB if applied else None)


def test_a_smaller_margin_from_a_death_replaces_one_from_a_push_out(model):
    assert vram_margins.remember(model, "Card", 4 * GIB, vram_margins.PUSH_OUT) is True
    assert vram_margins.remember(model, "Card", GIB, vram_margins.DEATH_GPU_FAULT) is True
    assert vram_margins.recall(model, "Card") == GIB
