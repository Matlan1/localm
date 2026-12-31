# SPDX-License-Identifier: AGPL-3.0-or-later
"""The developer scripts save a file whole (scripts/save_whole.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import save_whole  # noqa: E402


def test_the_file_holds_the_new_text(tmp_path):
    target = tmp_path / "report.json"
    target.write_text("old", encoding="utf-8")

    save_whole.save_text(target, "one\ntwo\n", newline="\n")

    assert target.read_bytes() == b"one\ntwo\n"
    assert list(tmp_path.iterdir()) == [target]


def test_a_write_cut_short_leaves_what_the_file_held(tmp_path, monkeypatch):
    target = tmp_path / "report.json"
    target.write_text("old", encoding="utf-8")

    def cut(self, text, **kwargs):
        self.write_bytes(text.encode("utf-8")[:2])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", cut)
    with pytest.raises(OSError):
        save_whole.save_text(target, "new content")

    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_a_replace_refused_for_a_moment_is_tried_again(tmp_path, monkeypatch):
    target = tmp_path / "report.json"
    real, refused = save_whole.os.replace, []

    def replace(src, dst):
        if len(refused) < 2:
            refused.append(dst)
            raise PermissionError(13, "held open")
        real(src, dst)

    monkeypatch.setattr(save_whole.os, "replace", replace)
    save_whole.save_text(target, "new")

    assert len(refused) == 2 and target.read_text(encoding="utf-8") == "new"
