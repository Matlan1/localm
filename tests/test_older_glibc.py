# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm/setup_llama/older_glibc.py: the libraries of a CUDA build get the older names of a few
system functions, and nothing else is changed. The libraries here are made up of the tables a
Linux loader reads; that the real files load on an older Linux is not shown here."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import pytest

from localm import setup_llama as sl
from localm.cli import doctor
from localm.setup_llama import cuda, older_glibc as og, pins, provision

LIBC, LIBM, CXX = "libc.so.6", "libm.so.6", "libstdc++.so.6"
OLD = (("free", LIBC, "GLIBC_2.2.5"), ("exp", LIBM, "GLIBC_2.2.5"), ("_Znwm", CXX, "GLIBCXX_3.4"))
STREAMS = ("_ZSt21ios_base_library_initv", CXX, "GLIBCXX_3.4.32")


def library(*functions, called=None, machine=62, with_old=True):
    """An x86-64 library that asks for *functions* ``(name, library, version)``; *called*: the
    names its code refers to (all)."""
    functions = [*(OLD if with_old else ()), *functions]
    texts, at = b"\0", {}
    for text in dict.fromkeys(t for f in functions for t in f):
        at[text], texts = len(texts), texts + text.encode() + b"\0"
    asked = list(dict.fromkeys((lib, version) for _, lib, version in functions))
    number = {need: i + 2 for i, need in enumerate(asked)}
    symbols, versions, relocations = bytes(24), struct.pack("<H", 0), b""
    for i, (name, lib, version) in enumerate(functions, 1):
        symbols += struct.pack("<IBBHQQ", at[name], 0x12, 0, 0, 0, 0)
        versions += struct.pack("<H", number[lib, version])
        if called is None or name in called:
            relocations += struct.pack("<QQq", 8 * i, i << 32 | 7, 0)
    needs, libs = b"", list(dict.fromkeys(lib for lib, _ in asked))
    for lib in libs:
        mine = [version for one, version in asked if one == lib]
        entries = b"".join(struct.pack("<IHHII", og._elf_hash(v), 0, number[lib, v], at[v],
                                       0 if v == mine[-1] else 16) for v in mine)
        needs += struct.pack("<HHIII", 1, len(mine), at[lib], 16,
                             0 if lib == libs[-1] else 16 + len(entries)) + entries
    head, tables = 64, [(3, 0, texts), (11, 1, symbols), (0x6FFFFFFF, 2, versions),
                        (0x6FFFFFFE, 1, needs), (4, 2, relocations)]
    sections, body = bytes(64), b""
    for kind, link, data in tables:
        sections += struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, head + len(body), len(data), link, 0, 8, 0)
        body += data
    return (b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack(
        "<HHIQQQIHHHHHH", 3, machine, 1, 0, 0, head + len(body), 0, 64, 0, 0, 64, len(tables) + 1, 0)
        + body + sections)


def asks_for(data):
    """What the loader reads in *data*: ``{(function, library, version)}``; the hash of each
    version has to fit its text."""
    lib = og._Library(data)
    for need in lib.needs.values():
        assert lib.read("I", need.entry)[0] == og._elf_hash(need.version)
    return {(name, lib.needs[n].library, lib.needs[n].version)
            for _, _, name, n in lib.imports() if n in lib.needs}


def test_the_hash_is_the_one_of_the_loader():
    assert (og._elf_hash("GLIBC_2.2.5"), og._elf_hash("GLIBC_2.7")) == (0x09691A75, 0x0D696917)


@pytest.mark.parametrize("new, older", [
    (("__isoc23_strtol", LIBC), ("strtol", LIBC, "GLIBC_2.2.5")),
    (("__isoc23_strtoll", LIBC), ("strtoll", LIBC, "GLIBC_2.2.5")),
    (("__isoc23_strtoul", LIBC), ("strtoul", LIBC, "GLIBC_2.2.5")),
    (("__isoc23_strtoull", LIBC), ("strtoull", LIBC, "GLIBC_2.2.5")),
    (("__isoc23_sscanf", LIBC), ("__isoc99_sscanf", LIBC, "GLIBC_2.7")),
    (("__isoc23_fscanf", LIBC), ("__isoc99_fscanf", LIBC, "GLIBC_2.7")),
    (("fmod", LIBM), ("fmod", LIBM, "GLIBC_2.2.5"))])
def test_each_function_gets_its_older_name(new, older):
    data = library((*new, "GLIBC_2.38"))
    changed, renamed = og.adapt(data)
    assert asks_for(changed) == {*OLD, older}
    assert renamed == [new[0]] and len(changed) == len(data) and b"GLIBC_2.38" not in changed
    assert og.adapt(changed) == (changed, [])


def test_two_libraries_and_two_older_versions_in_one_file():
    changed, _ = og.adapt(library(
        ("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("__isoc23_sscanf", LIBC, "GLIBC_2.38"),
        ("fmod", LIBM, "GLIBC_2.38"), STREAMS, called={"__isoc23_strtol", "fmod"}))
    assert asks_for(changed) == {*OLD, ("strtol", LIBC, "GLIBC_2.2.5"), ("fmod", LIBM, "GLIBC_2.2.5"),
                                 ("__isoc99_sscanf", LIBC, "GLIBC_2.7"), (STREAMS[0], CXX, "GLIBCXX_3.4")}
    assert b"3.4.32" not in changed


def test_a_version_the_file_has_already_is_used():
    c99 = ("__isoc99_sscanf", LIBC, "GLIBC_2.7")
    changed, _ = og.adapt(library(c99, ("__isoc23_fscanf", LIBC, "GLIBC_2.38")))
    assert asks_for(changed) == {*OLD, c99, ("__isoc99_fscanf", LIBC, "GLIBC_2.7")}


def test_a_library_that_needs_nothing_newer_stays_as_it_is():
    data = library(("powf", LIBM, "GLIBC_2.27"))
    assert og.adapt(data)[0] is data


@pytest.mark.parametrize("functions, called, said", [
    ([("strlcpy", LIBC, "GLIBC_2.38")], None, "strlcpy of GLIBC_2.38"),
    ([("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("arc4random", LIBC, "GLIBC_2.36")], None, "arc4random"),
    ([STREAMS], {STREAMS[0]}, STREAMS[0]),
    ([STREAMS, ("_ZSt4cerr", CXX, "GLIBCXX_3.4")], {"_ZSt4cerr"}, STREAMS[0]),
    ([STREAMS, ("_ZSt3cin", CXX, "GLIBCXX_3.4")], {"_ZSt3cin"}, STREAMS[0]),
    ([("x", CXX, "CXXABI_1.3.15")], None, "CXXABI_1.3.15")])
def test_anything_else_newer_is_refused_by_name(functions, called, said):
    with pytest.raises(og.Unknown, match=said.replace(".", r"\.")):
        og.adapt(library(*functions, called=called))


def test_a_library_of_a_program_may_use_the_streams():
    streams = [STREAMS, ("_ZSt4cout", CXX, "GLIBCXX_3.4")]
    changed, _ = og.adapt(library(*streams, called={"_ZSt4cout"}), opened=False)
    assert (STREAMS[0], CXX, "GLIBCXX_3.4") in asks_for(changed)


@pytest.mark.parametrize("data", [
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"), machine=183),
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"))[:-70],
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"), with_old=False), b"\x7fELF"],
    ids=["ARM", "cut off", "no older version in it", "only a start"])
def test_a_file_that_cannot_be_read_or_has_no_room_is_refused(data):
    with pytest.raises(og.Unknown):
        og.adapt(data)


# ------------------------------------------------------------------ the folder of a build

NEEDS_NEW = library(("__isoc23_strtol", LIBC, "GLIBC_2.38"))


def test_a_folder_is_adapted_and_the_record_holds_both_checksums(tmp_path):
    files = {"libllama.so": NEEDS_NEW, "libggml-base.so.0": library(), "LICENSE": b"MIT",
             "libllama-common.so.1": library(STREAMS, ("_ZSt4cout", CXX, "GLIBCXX_3.4"),
                                             called={"_ZSt4cout"})}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    assert og.adapt_folder(tmp_path, "2.35") == ["__isoc23_strtol"]
    now = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name != og.RECORD}
    changed = {n for n in files if now[n] != files[n]}
    assert set(now) == set(files) and changed == {"libllama.so", "libllama-common.so.1"}
    record = json.loads((tmp_path / og.RECORD).read_text(encoding="utf-8"))
    assert record == {"glibc": "2.35", "functions": ["__isoc23_strtol"], "files": {
        n: [hashlib.sha256(d).hexdigest() for d in (files[n], now[n])] for n in sorted(changed)}}
    assert og.adapted_for(tmp_path) == "2.35"


@pytest.mark.parametrize("name", ["libllama.so", "libmtmd.so.0", "libggml-cuda.so", "libggml-cpu-zen4.so"])
def test_a_library_localm_opens_may_not_use_the_streams(tmp_path, name):
    (tmp_path / name).write_bytes(library(STREAMS, ("_ZSt4cout", CXX, "GLIBCXX_3.4"), called={"_ZSt4cout"}))
    with pytest.raises(og.Unknown, match=f"^{name} of the CUDA build cannot be adapted .*glibc 2.35"):
        og.adapt_folder(tmp_path, "2.35")


def test_a_library_that_opens_one_of_the_programs_is_refused(tmp_path, monkeypatch):
    for name in ("libllama.so", "libllama-common.so"):
        (tmp_path / name).write_bytes(library())
    monkeypatch.setattr(og.elf_deps, "needed_libraries",
                        lambda p: ["libc.so.6", "libllama-common.so"] if p.name == "libllama.so" else [])
    with pytest.raises(og.Unknown, match="libllama-common.so"):
        og.adapt_folder(tmp_path, "2.35")


def test_a_link_to_a_library_stays_a_link(tmp_path):
    (tmp_path / "libllama.so.1.1").write_bytes(NEEDS_NEW)
    try:
        (tmp_path / "libllama.so").symlink_to("libllama.so.1.1")
    except OSError:
        pytest.skip("this account may not make links")
    og.adapt_folder(tmp_path, "2.35")
    assert (tmp_path / "libllama.so").is_symlink()
    assert list(json.loads((tmp_path / og.RECORD).read_text(encoding="utf-8"))["files"]) == ["libllama.so.1.1"]


def test_a_folder_that_was_not_adapted_says_nothing(tmp_path):
    assert og.adapted_for(tmp_path) == ""
    (tmp_path / og.RECORD).write_text("[" * 100_000, encoding="utf-8")
    assert og.adapted_for(tmp_path) == ""


# ------------------------------------------------------------------ setup

@pytest.fixture
def linux(monkeypatch):
    """``linux(glibc, arch)``: this PC is a Linux with that glibc."""
    def make(glibc, arch="x64"):
        monkeypatch.setattr(sl, "_platform_key", lambda: "linux")
        monkeypatch.setattr(sl, "_machine_arch", lambda: arch)
        monkeypatch.setattr(provision.sys, "platform", "linux")
        monkeypatch.setattr(cuda.platform, "libc_ver", lambda: ("glibc", glibc))
    return make


@pytest.mark.parametrize("glibc, arch, refused, adapted", [
    ("2.33", "x64", "2.33", ""), ("2.34", "x64", "", "2.34"), ("2.37", "x64", "", "2.37"),
    ("2.38", "x64", "", ""), ("2.36", "arm64", "2.36", ""), ("2.39", "arm64", "", "")])
def test_which_systems_get_the_build_as_it_is_adapted_or_not_at_all(linux, glibc, arch, refused, adapted):
    linux(glibc, arch)
    assert (cuda._old_glibc(), cuda.glibc_to_adapt_to()) == (refused, adapted)


@pytest.mark.parametrize("line", ["cuda-12", pins._CUDA_UPSTREAM])
@pytest.mark.parametrize("glibc, adapted", [("2.35", True), ("2.39", False)])
def test_the_build_is_adapted_before_nvidias_libraries_come(linux, monkeypatch, tmp_path, line, glibc, adapted):
    linux(glibc)
    steps = []
    monkeypatch.setattr(sl, "_resolve_backend_asset", lambda *a, **k: ("u", "s", "b1"))
    monkeypatch.setattr(sl, "_resolve_linux_cudart_asset", lambda *a: ("https://x/n", "s"))
    monkeypatch.setattr(sl, "_fetch_verified", lambda url, target, *a: (
        steps.append("build"), (target / "libllama.so").write_bytes(NEEDS_NEW)))

    def nvidia(*_a):
        steps.append("adapted" if (tmp_path / "libllama.so").read_bytes() != NEEDS_NEW else "as published")
        return 1
    monkeypatch.setattr(sl, "_fetch_and_place", nvidia)
    monkeypatch.setattr(sl, "_fetch_cuda_runtime_libs", nvidia)
    monkeypatch.setattr(sl, "write_nvidia_cuda_notice", lambda t: None)
    assert sl._provision_backend("cuda", tmp_path, None, True, line) == "b1"
    assert steps == ["build", "adapted" if adapted else "as published"]
    assert (og.adapted_for(tmp_path) == glibc) is adapted


def test_a_build_that_cannot_be_adapted_gives_vulkan_and_the_true_reason(linux, monkeypatch, tmp_path, capsys):
    linux("2.35")
    monkeypatch.setattr(sl, "_replace_target", lambda target, fill: fill(target))
    monkeypatch.setattr(sl, "_install_runtime_wheel", lambda *_a: None)
    monkeypatch.setattr(sl, "_lib_name", lambda: "libllama.so")
    monkeypatch.setattr(sl, "_native_loads_ok", lambda *a, **k: (True, ""))
    monkeypatch.setattr(sl, "_resolve_backend_asset", lambda backend, *a, **k: (backend, "s", "b1"))
    monkeypatch.setattr(sl, "_fetch_verified", lambda url, target, *a: (target / "libllama.so").write_bytes(
        library(("strlcpy", LIBC, "GLIBC_2.38")) if url == "cuda" else library()))
    failure: list = []
    got = sl._provision_with_fallback("cuda", tmp_path, None, True, assume_yes=True, failure=failure)
    assert got[0] == "vulkan"
    assert len(failure) == 1 and "strlcpy of GLIBC_2.38" in failure[0] and "glibc 2.35" in failure[0]
    assert "strlcpy of GLIBC_2.38" in " ".join(capsys.readouterr().out.split())


# ------------------------------------------------------------------ what is said about it

def test_doctor_and_the_problem_report_name_an_adapted_engine(monkeypatch, tmp_path, capsys):
    from localm import bugreport
    (tmp_path / og.RECORD).write_text('{"glibc": "2.36"}', encoding="utf-8")
    monkeypatch.setattr(sl, "installed_build", lambda: "b1")
    monkeypatch.setattr(sl, "installed_backend", lambda: "cuda")
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(tmp_path), "source": "provisioned",
                                                       "backend": "cuda"})
    doctor._check_runtime_build(lambda: tmp_path)
    assert "adapted by LocaLM to this Linux (glibc 2.36)" in " ".join(capsys.readouterr().out.split())
    assert bugreport.collect_diagnostics({})["native_runtime_adapted"] == "glibc 2.36"
    (tmp_path / og.RECORD).unlink()
    doctor._check_runtime_build(lambda: tmp_path)
    assert "adapted" not in capsys.readouterr().out
    assert "native_runtime_adapted" not in bugreport.collect_diagnostics({})


def test_a_new_version_with_an_unknown_function_is_named_before_it_is_pinned(tmp_path):
    import io
    import tarfile
    spec = importlib.util.spec_from_file_location(
        "cuda_builds", Path(__file__).resolve().parents[1] / "scripts" / "cuda_builds.py")
    cuda_builds = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cuda_builds)
    archive = tmp_path / "llama-b9.tar.gz"
    streams = library(STREAMS, ("_ZSt4cout", CXX, "GLIBCXX_3.4"), called={"_ZSt4cout"})
    with tarfile.open(archive, "w:gz") as t:
        for name, data in {"libllama.so": NEEDS_NEW, "libllama-common.so": streams, "libggml-cuda.so": streams,
                           "libmtmd.so": library(("strlcpy", LIBC, "GLIBC_2.38"))}.items():
            info = tarfile.TarInfo("llama-b9/" + name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    said = cuda_builds.not_adaptable(archive)
    assert [s.split(" cannot")[0] for s in said] == [
        "llama-b9.tar.gz: libggml-cuda.so", "llama-b9.tar.gz: libmtmd.so"]
    assert "strlcpy of GLIBC_2.38" in said[1]
