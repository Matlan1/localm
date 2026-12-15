# SPDX-License-Identifier: AGPL-3.0-or-later
"""``storekit.replace_file`` leaves a file with all of the new content or with
what it held before."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from localm import storekit
from localm.plugins.coder.tools.files import tool_edit_file, tool_write_file


def _names(folder: Path) -> list:
    return sorted(p.name for p in folder.iterdir())


@pytest.fixture
def target(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"old content\n")
    return p


def test_the_new_content_replaces_the_old(target):
    storekit.replace_file(target, b"new\r\ncontent")
    assert target.read_bytes() == b"new\r\ncontent"
    assert _names(target.parent) == ["a.txt"]


def test_a_new_file_is_created(tmp_path):
    storekit.replace_file(tmp_path / "new.txt", b"x")
    assert (tmp_path / "new.txt").read_bytes() == b"x"
    assert _names(tmp_path) == ["new.txt"]


@pytest.mark.parametrize("step", ["fsync", "replace"])
def test_a_write_that_fails_leaves_the_file_as_it_was(target, step):
    with patch.object(storekit.os, step, side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            storekit.replace_file(target, b"new content")
    assert target.read_bytes() == b"old content\n"
    assert _names(target.parent) == ["a.txt"]


def test_a_read_only_file_is_not_replaced(target):
    os.chmod(target, stat.S_IREAD)
    try:
        with pytest.raises(PermissionError):
            storekit.replace_file(target, b"new")
        assert target.read_bytes() == b"old content\n"
    finally:
        os.chmod(target, stat.S_IREAD | stat.S_IWRITE)


def test_every_name_of_a_hard_linked_file_gets_the_content(target):
    other = target.with_name("b.txt")
    os.link(target, other)
    storekit.replace_file(target, b"new")
    assert other.read_bytes() == b"new"


def test_a_failed_in_place_write_puts_the_earlier_content_back(target):
    os.link(target, target.with_name("b.txt"))
    real = Path.write_bytes
    calls: list = []

    def fail_first(self, data):
        calls.append(data)
        if len(calls) == 1:
            real(self, b"")
            raise OSError("disk full")
        return real(self, data)

    with patch.object(Path, "write_bytes", fail_first):
        with pytest.raises(OSError, match="disk full"):
            storekit.replace_file(target, b"new")
    assert target.read_bytes() == b"old content\n"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need a privilege on Windows")
def test_a_symlink_stays_a_link(target):
    link = target.with_name("link.txt")
    link.symlink_to(target)
    storekit.replace_file(link, b"new")
    assert link.is_symlink() and target.read_bytes() == b"new"


# A character UTF-8 cannot encode, as a model's JSON "\ud83d" gives.
_LONE = "kept line\n\ud83d\n"


def test_write_file_with_an_unencodable_character_leaves_the_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"old content\n")
    result = tool_write_file(tmp_path, "a.txt", _LONE)
    assert result.ok is False and "cannot be written" in result.output
    assert (tmp_path / "a.txt").read_bytes() == b"old content\n"


def test_edit_file_with_an_unencodable_character_leaves_the_file(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"old content\n")
    result = tool_edit_file(tmp_path, "a.txt", "old", "\ud83d")
    assert result.ok is False
    assert (tmp_path / "a.txt").read_bytes() == b"old content\n"


def test_a_file_another_process_holds_open_is_written_in_place(target):
    real = os.replace
    refusals: list = []

    def refuse(src, dst):
        refusals.append(1)
        raise PermissionError(13, "in use")

    with patch.object(storekit.os, "replace", refuse), \
         patch.object(storekit.time, "sleep"):
        storekit.replace_file(target, b"new")
    assert len(refusals) == storekit._REPLACE_ATTEMPTS
    assert target.read_bytes() == b"new"
    assert _names(target.parent) == ["a.txt"]
    assert real is os.replace


@pytest.mark.skipif(sys.platform != "win32", reason="the attributes are Windows ones")
def test_the_hidden_attribute_is_kept(target):
    import ctypes
    ctypes.windll.kernel32.SetFileAttributesW(str(target), stat.FILE_ATTRIBUTE_HIDDEN)
    storekit.replace_file(target, b"new")
    assert os.stat(target).st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN
