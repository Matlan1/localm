# SPDX-License-Identifier: AGPL-3.0-or-later
"""Setup puts each library of a llama.cpp build down once, with the links the build
packs (libllama.so -> libllama.so.1 -> libllama.so.1.2.0), so a program holds one
llama and one ggml whichever name asks for them."""

from __future__ import annotations

import ctypes
import io
import os
import sys
import tarfile

import pytest

import localm.setup_llama as sl
from localm import runtime_files
from localm.setup_llama import runtime_dir

links = pytest.mark.skipif(sys.platform == "win32", reason="the Windows builds pack no links")
MAC = sys.platform == "darwin"


def _names(lib: str, version: str) -> list:
    """The names of *lib*, the file first, then each link to the one before."""
    major = version.split(".")[0]
    return ([f"{lib}.{version}.dylib", f"{lib}.{major}.dylib", f"{lib}.dylib"] if MAC
            else [f"{lib}.so.{version}", f"{lib}.so.{major}", f"{lib}.so"])


LIBRARIES = {"libllama": "1.2.0", "libmtmd": "1.2.0", "libggml": "1.3.0", "libggml-base": "1.3.0"}


def _build(content) -> bytes:
    """A build as upstream packs it; ``content(lib)`` is what each library holds."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for lib, version in LIBRARIES.items():
            file, *others = _names(lib, version)
            m, data = tarfile.TarInfo(f"llama-b9/{file}"), content(lib)
            m.size = len(data)
            t.addfile(m, io.BytesIO(data))
            for name in others:
                m = tarfile.TarInfo(f"llama-b9/{name}")
                m.type, m.linkname, file = tarfile.SYMTYPE, file, name
                t.addfile(m)
    return buf.getvalue()


def _installed(tmp_path, monkeypatch, content=lambda lib: lib.encode() + os.urandom(sl._MIN_ARTIFACT_BYTES)):
    build, target = _build(content), tmp_path / "lib"
    target.mkdir()
    monkeypatch.setattr(sl, "_download", lambda url, dest: dest.write_bytes(build))
    sl._fetch_and_place("https://example.invalid/llama-b9.tar.gz", target)
    return target


@links
def test_each_library_is_put_down_once_under_all_its_names(tmp_path, monkeypatch):
    target = _installed(tmp_path, monkeypatch)
    for lib, version in LIBRARIES.items():
        names = _names(lib, version)
        assert len({os.stat(target / n).st_ino for n in names}) == 1, names
        assert all((target / n).read_bytes().startswith(lib.encode()) for n in names)
        assert [os.readlink(target / n) for n in names[1:]] == names[:-1]


@links
@pytest.mark.skipif(MAC, reason="reads the libraries of the process from /proc")
def test_the_process_holds_one_library_whichever_name_opens_it(tmp_path, monkeypatch):
    with open("/proc/self/maps", encoding="utf-8") as f:
        some = next(p for line in f for p in [line.split()[-1]] if "/libm.so" in p or "/libm-" in p)
    with open(some, "rb") as f:
        real = f.read()
    target = _installed(tmp_path, monkeypatch, lambda lib: real)
    opened = [ctypes.CDLL(str(target / n))._handle for n in _names("libllama", "1.2.0")]
    assert len(set(opened)) == 1


@links
def test_a_drive_without_links_gets_every_name_as_a_file(tmp_path, monkeypatch):
    src, target = tmp_path / "x", tmp_path / "lib"
    src.mkdir(), target.mkdir()
    file, *others = _names("libllama", "1.2.0")
    (src / file).write_bytes(b"llama")
    for name in others:
        (src / name).symlink_to(file)
        file = name

    def refuse(*a, **k):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(os, "symlink", refuse)
    assert sl._copy_binaries(src, target) == 3
    assert {p.name: (p.is_symlink(), p.read_bytes()) for p in target.iterdir() if "llama." in p.name
            and not p.name.startswith("LICENSE")} == dict.fromkeys(_names("libllama", "1.2.0"), (False, b"llama"))


@links
def test_a_link_that_leaves_its_folder_becomes_the_file(tmp_path):
    src, target, away = tmp_path / "x", tmp_path / "lib", tmp_path / "system"
    for d in (src, target, away):
        d.mkdir()
    name = _names("libggml", "1.3.0")[-1]
    (away / name).write_bytes(b"ggml")
    (src / name).symlink_to(away / name)
    sl._copy_binaries(src, target)
    assert not (target / name).is_symlink() and (target / name).read_bytes() == b"ggml"


@links
def test_a_library_put_down_over_a_link_leaves_the_linked_file_alone(tmp_path):
    src, target = tmp_path / "x", tmp_path / "lib"
    src.mkdir(), target.mkdir()
    file, _, plain = _names("libllama", "1.2.0")
    (target / file).write_bytes(b"old")
    (target / plain).symlink_to(file)
    (src / plain).write_bytes(b"new")
    sl._copy_binaries(src, target)
    assert (target / plain).read_bytes() == b"new" and (target / file).read_bytes() == b"old"


@links
def test_clearing_takes_every_link_and_leaves_a_linked_folder(tmp_path):
    target, elsewhere = tmp_path / "lib", tmp_path / "elsewhere"
    target.mkdir(), elsewhere.mkdir()
    file, *others = _names("libllama", "1.2.0")
    (target / file).write_bytes(b"llama")
    for name in others:
        (target / name).symlink_to(file)
    (target / "gone.so").symlink_to("no-such-file")
    (target / "mine").symlink_to(elsewhere, target_is_directory=True)
    assert {p.name for p in runtime_dir._clearable_files(target)} == {file, *others, "gone.so"}
    assert runtime_dir._clear_target(target) == []
    assert [p.name for p in target.iterdir()] == ["mine"]


@links
def test_a_lost_and_a_bent_link_are_noticed(tmp_path):
    file, major, plain = _names("libllama", "1.2.0")
    (tmp_path / file).write_bytes(b"llama")
    (tmp_path / "other.so").write_bytes(b"other")
    (tmp_path / major).symlink_to(file)
    (tmp_path / plain).symlink_to(major)
    runtime_files.write(tmp_path)
    found = runtime_files.compare(tmp_path, full=True)
    assert (found["checked"], found["missing"], found["differ"]) == (4, [], [])
    (tmp_path / plain).unlink()
    (tmp_path / major).unlink()
    (tmp_path / major).symlink_to("other.so")
    found = runtime_files.compare(tmp_path, full=True)
    assert (found["missing"], found["differ"]) == ([plain], [major])


@pytest.mark.parametrize("system, name", [
    ("win32", "mtmd.dll"), ("linux", "libmtmd.so"), ("darwin", "libmtmd.dylib")])
def test_the_media_library_of_the_system_opens_after_llama(tmp_path, monkeypatch, system, name):
    from localm.inference.backends.llamacpp import _loader, mtmd
    (tmp_path / name).write_bytes(b"")
    order = []

    def cdll(path, *a, **k):
        order.append(os.path.basename(path))
        raise OSError("not a library")
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(mtmd, "_lib", None)
    monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: tmp_path)
    monkeypatch.setattr(_loader, "load_lib", lambda: order.append("llama"))
    monkeypatch.setattr(mtmd.ctypes, "CDLL", cdll)
    with pytest.raises(mtmd.MtmdUnavailable):
        mtmd._load_lib()
    assert order == ["llama", name]
