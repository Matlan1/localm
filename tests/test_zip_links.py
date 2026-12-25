# SPDX-License-Identifier: AGPL-3.0-or-later
"""The links in a zip archive of a Linux build are unpacked as the files they point to."""

from __future__ import annotations

import logging
import zipfile

import pytest

from localm.setup_llama import download


def _zip(path, files, links):
    with zipfile.ZipFile(path, "w") as z:
        for name, target in links.items():
            link = zipfile.ZipInfo(name)
            link.create_system, link.external_attr = 3, 0o120777 << 16
            z.writestr(link, target)
        for name, data in files.items():
            z.writestr(name, data)
    return path


def test_a_link_and_a_link_to_a_link_become_the_file(tmp_path):
    arc = _zip(tmp_path / "a.zip", {"build/bin/libx.so.1.0.0": b"library", "lib/y.so.2": b"other"}, {
        "build/bin/libx.so": "libx.so.1", "build/bin/libx.so.1": "libx.so.1.0.0", "build/bin/y.so": "../../lib/y.so.2"})
    download._extract_archive(arc, tmp_path / "out")
    here = tmp_path / "out" / "build" / "bin"
    assert {p.name: p.read_bytes() for p in here.iterdir()} == {
        "libx.so": b"library", "libx.so.1": b"library", "libx.so.1.0.0": b"library", "y.so": b"other"}


@pytest.mark.parametrize("target", ["missing.so", "../../../etc/passwd", "/etc/passwd", "a.so", "folder"])
def test_a_link_to_anything_else_brings_nothing_in_and_is_logged(tmp_path, caplog, target):
    arc = _zip(tmp_path / "a.zip", {"x/b.so": b"b", "x/folder/": b""}, {"x/a.so": target})
    with caplog.at_level(logging.WARNING, logger="localm"):
        download._extract_archive(arc, tmp_path / "out")
    assert (tmp_path / "out" / "x" / "a.so").read_text() == target
    assert "x/a.so points to" in caplog.text


def test_an_archive_without_links_is_unpacked_as_it_is(tmp_path):
    download._extract_archive(_zip(tmp_path / "a.zip", {"libx.so": b"libx.so.1"}, {}), tmp_path / "out")
    assert (tmp_path / "out" / "libx.so").read_bytes() == b"libx.so.1"
