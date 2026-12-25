# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm/setup_llama/older_glibc.py: the libraries of a CUDA build get the older names of a few
system functions, and nothing else is changed. The libraries here are made up of the tables a
Linux loader reads; that the real files load on an older Linux is not shown here."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import struct
from pathlib import Path

import pytest

from localm import setup_llama as sl
from localm.setup_llama import cuda, native_deps, older_glibc as og, pins, provision

doctor = importlib.import_module("localm.cli.doctor")
LIBC, LIBM, CXX = "libc.so.6", "libm.so.6", "libstdc++.so.6"
OLD = (("free", LIBC, "GLIBC_2.2.5"), ("exp", LIBM, "GLIBC_2.2.5"), ("_Znwm", CXX, "GLIBCXX_3.4"))
STREAMS = ("_ZSt21ios_base_library_initv", CXX, "GLIBCXX_3.4.32")


def library(*functions, called=None, machine=62, bits=2, with_old=True, only_asked=(), hidden=(), opens=()):
    """An x86-64 library that asks for *functions* ``(name, library, version)`` and carries their
    names a second time for a debugger. *called*: the names its code refers to (all).
    *only_asked*: ``(library, version)`` without a function. *hidden*: names marked as hidden.
    *opens*: further libraries it opens."""
    functions = [*(OLD if with_old else ()), *functions]
    texts, at = b"\0", {}
    for text in dict.fromkeys([*(t for f in functions for t in f), *(t for f in only_asked for t in f), *opens]):
        at[text], texts = len(texts), texts + text.encode() + b"\0"
    asked = list(dict.fromkeys([*((lib, version) for _, lib, version in functions), *only_asked]))
    number = {need: i + 2 for i, need in enumerate(asked)}
    symbols, versions, relocations = bytes(24), struct.pack("<H", 0), b""
    for i, (name, lib, version) in enumerate(functions, 1):
        symbols += struct.pack("<IBBHQQ", at[name], 0x12, 0, 0, 0, 0)
        versions += struct.pack("<H", number[lib, version] | (0x8000 if name in hidden else 0))
        if called is None or name in called:
            relocations += struct.pack("<QQq", 8 * i, i << 32 | 7, 0)
    needs, libs = b"", list(dict.fromkeys(lib for lib, _ in asked))
    for lib in libs:
        mine = [version for one, version in asked if one == lib]
        entries = b"".join(struct.pack("<IHHII", og._elf_hash(v), 0, number[lib, v], at[v],
                                       0 if v == mine[-1] else 16) for v in mine)
        needs += struct.pack("<HHIII", 1, len(mine), at[lib], 16,
                             0 if lib == libs[-1] else 16 + len(entries)) + entries
    opened = b"".join(struct.pack("<qQ", 1, at[lib]) for lib in (*libs, *opens)) + bytes(16)
    for_debugger = b"".join(f"\0{name}@{version}".encode() for name, _, version in functions) + b"\0"
    head, tables = 64, [(3, 0, texts), (11, 1, symbols), (0x6FFFFFFF, 2, versions), (0x6FFFFFFE, 1, needs),
                        (4, 2, relocations), (6, 1, opened), (3, 0, for_debugger)]
    sections, body = bytes(64), b""
    for kind, link, data in tables:
        sections += struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, head + len(body), len(data), link, 0, 8, 0)
        body += data
    return (b"\x7fELF" + bytes([bits, 1, 1]) + bytes(9) + struct.pack(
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


FAR = library(with_old=False)[:40] + b"\xff" * 8 + library(with_old=False)[48:]      # where its tables are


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
    assert renamed == [new[0]] and len(changed) == len(data)
    assert b"\0GLIBC_2.38\0" not in changed and og.adapt(changed) == (changed, [])


def test_a_function_marked_as_hidden_keeps_its_place():
    changed, _ = og.adapt(library(("fmod", LIBM, "GLIBC_2.38"), hidden={"fmod"}))
    assert ("fmod", LIBM, "GLIBC_2.2.5") in asks_for(changed)


def test_two_libraries_and_two_older_versions_in_one_file():
    changed, _ = og.adapt(library(
        ("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("__isoc23_sscanf", LIBC, "GLIBC_2.38"),
        ("fmod", LIBM, "GLIBC_2.38"), STREAMS, called={"__isoc23_strtol", "fmod"}))
    assert asks_for(changed) == {*OLD, ("strtol", LIBC, "GLIBC_2.2.5"), ("fmod", LIBM, "GLIBC_2.2.5"),
                                 ("__isoc99_sscanf", LIBC, "GLIBC_2.7"), (STREAMS[0], CXX, "GLIBCXX_3.4")}
    assert b"\0GLIBCXX_3.4.32\0" not in changed


def test_a_version_the_file_has_already_is_used():
    c99 = ("__isoc99_sscanf", LIBC, "GLIBC_2.7")
    changed, _ = og.adapt(library(c99, ("__isoc23_fscanf", LIBC, "GLIBC_2.38")))
    assert asks_for(changed) == {*OLD, c99, ("__isoc99_fscanf", LIBC, "GLIBC_2.7")}


def test_a_library_that_needs_nothing_newer_stays_as_it_is():
    data = library(("powf", LIBM, "GLIBC_2.27"), ("f", CXX, "CXXABI_FLOAT128"), ("g", CXX, "CXXABI_TM_1"))
    assert og.adapt(data)[0] is data


@pytest.mark.parametrize("functions, called, said", [
    ([("strlcpy", LIBC, "GLIBC_2.38")], None, "strlcpy of GLIBC_2.38"),
    ([("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("arc4random", LIBC, "GLIBC_2.36")], None, "arc4random"),
    ([STREAMS], {STREAMS[0]}, STREAMS[0]),
    ([STREAMS, ("_ZSt4cerr", CXX, "GLIBCXX_3.4")], {"_ZSt4cerr"}, STREAMS[0]),
    ([STREAMS, ("_ZSt3cin", CXX, "GLIBCXX_3.4")], {"_ZSt3cin"}, STREAMS[0]),
    ([STREAMS, ("_ZSt5wclog", CXX, "GLIBCXX_3.4")], {"_ZSt5wclog"}, STREAMS[0]),
    ([("GLIBC_2.99", LIBC, "GLIBC_2.38"), ], None, "GLIBC_2.99"),
    ([("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("GLIBC_2.99", LIBC, "GLIBC_2.2.5")], None, "still names GLIBC_2.99"),
    ([("x", CXX, "CXXABI_1.3.15")], None, "CXXABI_1.3.15")])
def test_anything_else_newer_is_refused_by_name(functions, called, said):
    with pytest.raises(og.Unknown, match=said.replace(".", r"\.")):
        og.adapt(library(*functions, called=called))


def test_a_damaged_library_opens_nothing_and_names_no_version(tmp_path):
    (tmp_path / "x.so").write_bytes(FAR)
    assert og.elf_deps.needed_libraries(tmp_path / "x.so") == [] == list(og.elf_deps.glibcxx(tmp_path / "x.so"))


def test_a_need_without_a_function_is_refused_by_name():
    with pytest.raises(og.Unknown, match="it needs GLIBC_ABI_DT_RELR"):
        og.adapt(library(only_asked=[(LIBC, "GLIBC_ABI_DT_RELR")]))


def test_a_library_that_is_not_asked_for_the_second_version_is_refused():
    with pytest.raises(og.Unknown, match="libc.so.6 is not asked for GLIBC_2.2.5"):
        og.adapt(library(OLD[1], ("__isoc23_strtol", LIBC, "GLIBC_2.38"), ("__isoc23_sscanf", LIBC, "GLIBC_2.38"),
                         with_old=False))


def test_a_library_of_a_program_may_use_the_streams():
    streams = [STREAMS, ("_ZSt4cout", CXX, "GLIBCXX_3.4")]
    changed, _ = og.adapt(library(*streams, called={"_ZSt4cout"}), opened=False)
    assert (STREAMS[0], CXX, "GLIBCXX_3.4") in asks_for(changed)


@pytest.mark.parametrize("data", [
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"), machine=183),
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"), bits=1),
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"))[:-70],
    library(("__isoc23_strtol", LIBC, "GLIBC_2.38"), with_old=False), b"\x7fELF", FAR],
    ids=["ARM", "32 bit", "cut off", "no older version in it", "only a start", "tables far outside"])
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


def test_a_library_that_opens_one_of_the_programs_is_refused(tmp_path):
    (tmp_path / "libllama-common.so.1.1.1").write_bytes(library())
    (tmp_path / "libllama.so").write_bytes(library(opens=["libllama-common.so.1"]))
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


def test_an_adapted_engine_gets_the_newer_cxx_library_on_a_system_without_it(tmp_path, monkeypatch):
    needs = ("_ZNSs", CXX, "GLIBCXX_3.4.30")
    (tmp_path / "libggml-cuda.so").write_bytes(library(needs, STREAMS, called={"_ZNSs"}))
    monkeypatch.setattr(native_deps.elf_deps, "system_glibcxx", lambda: (3, 4, 29))
    monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
    (tmp_path / native_deps.elf_deps.LIBSTDCXX).write_bytes(b"there")
    files = [tmp_path / "libggml-cuda.so"]
    native_deps._bundle_newer_libstdcxx(tmp_path, files)
    assert not (tmp_path / "LICENSE.libstdcxx").exists()          # 3.4.32: Debian's is too old
    og.adapt_folder(tmp_path, "2.34")
    assert b"GLIBCXX_3.4.32" in files[0].read_bytes()             # what a debugger reads stays
    native_deps._bundle_newer_libstdcxx(tmp_path, files)
    assert (tmp_path / "LICENSE.libstdcxx").is_file()


def test_a_folder_that_was_not_adapted_says_nothing(tmp_path):
    (tmp_path / "libllama.so").write_bytes(library())
    assert og.adapt_folder(tmp_path, "2.35") == [] and og.adapted_for(tmp_path) == ""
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


def test_a_build_fetched_without_nvidias_libraries_is_adapted_too(linux, monkeypatch, tmp_path):
    linux("2.35")
    monkeypatch.setattr(sl, "_resolve_backend_asset", lambda *a, **k: ("u", "s", "b1"))
    monkeypatch.setattr(sl, "_fetch_verified", lambda url, target, *a: (target / "libllama.so").write_bytes(NEEDS_NEW))
    sl._provision_backend("cuda", tmp_path, None, False, "cuda-12")
    assert og.adapted_for(tmp_path) == "2.35"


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
    monkeypatch.setattr(sl, "_fetch_cuda_runtime_libs", lambda *a: 0)
    monkeypatch.setattr(sl, "_resolve_backend_asset", lambda backend, *a, **k: (backend, "s", "b1"))
    monkeypatch.setattr(sl, "_fetch_verified", lambda url, target, *a: (target / "libllama.so").write_bytes(
        library(("strlcpy", LIBC, "GLIBC_2.38")) if url == "cuda" else library()))
    failure: list = []
    got = sl._provision_with_fallback("cuda", tmp_path, None, True, assume_yes=True, failure=failure)
    assert got[0] == "vulkan"
    assert len(failure) == 1 and "strlcpy of GLIBC_2.38" in failure[0] and "glibc 2.35" in failure[0]
    said = " ".join(capsys.readouterr().out.split())
    assert said.count("strlcpy of GLIBC_2.38") == 1 and "provisioned but failed" not in said


    with pytest.raises(SystemExit) as stopped:      # an update keeps the engine that is there
        sl._provision_with_fallback("cuda", tmp_path, None, True, assume_yes=True, only=True)
    assert stopped.value.code == provision.BUILD_UNUSABLE_EXIT


def test_an_engine_installed_the_real_way_is_adapted_and_counts_as_undamaged(linux, monkeypatch, tmp_path):
    """Install and install again over it, with the staging folder and the list of files as in setup."""
    from localm import runtime_files
    from localm.setup_llama import cli
    linux("2.35")
    target = tmp_path / "lib"
    target.mkdir()
    for name, value in {
            "_lib_name": lambda: "libllama.so", "_warn_off_profile": lambda c: None,
            "nvidia_preflight": lambda: cuda.NvidiaInfo(present=True), "_native_loads_ok": lambda *a, **k: (True, ""),
            "_cuda_setup_dialogue": lambda *a, **k: ("cuda", True, None), "_native_gpu_loads_ok": lambda: (True, ""),
            "_resolve_backend_asset": lambda *a, **k: ("u", "s", "b1"), "_fetch_cuda_runtime_libs": lambda *a: 0,
            "_fetch_verified": lambda u, t, *a: (t / "libllama.so").write_bytes(NEEDS_NEW),
            "_bundle_missing_native_deps": lambda t: None, "_install_runtime_wheel": lambda *a: True}.items():
        monkeypatch.setattr(sl, name, value)
    monkeypatch.setattr(cli, "note_cards", lambda *a, **k: None)
    for _ in range(2):
        assert cli._provision_release("cuda", target, None, True) == ("cuda", "b1")
        assert (target / "libllama.so").read_bytes() == og.adapt(NEEDS_NEW)[0]
        assert og.adapted_for(target) == "2.35"
        found = runtime_files.compare(target, full=True)
        assert found["checked"] and found["differ"] == found["missing"] == []
        (target / "libllama.so").write_bytes(NEEDS_NEW)
        assert runtime_files.compare(target, full=True)["differ"] == ["libllama.so"]


# ------------------------------------------------------------------ what is said about it

@pytest.mark.parametrize("version", ["GLIBC_2.38", "GLIBCXX_3.4.30"])
def test_an_engine_carried_to_an_older_linux_says_why_it_does_not_start(monkeypatch, tmp_path, version):
    from localm.inference.backends.llamacpp import _loader
    error = f"/lib/libc.so.6: version `{version}' not found (required by {tmp_path}/libggml-base.so)"

    def refuse(*_a, **_k):
        raise OSError(error)
    (tmp_path / _loader.lib_filename()).write_bytes(b"x")
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: tmp_path)
    for name in ("_add_to_search_path", "_ensure_rocblas_tensile_path", "_force_vulkan_dedicated_vram",
                 "missing_dll_clause", "_vc_runtime_short"):
        monkeypatch.setattr(_loader, name, lambda *a: None)
    monkeypatch.setattr(_loader.ctypes, "CDLL", refuse)
    with pytest.raises(RuntimeError, match="older system library than this build needs. With glibc 2.34 or newer on x64") as e:
        _loader.load_lib()
    assert error in str(e.value) and "setup-llama --force" in str(e.value)


def test_doctor_and_the_problem_report_name_an_adapted_engine(monkeypatch, tmp_path, capsys):
    from localm import bugreport
    from localm.bugreport import assembly
    (tmp_path / og.RECORD).write_text('{"glibc": "2.36"}', encoding="utf-8")
    monkeypatch.setattr(sl, "installed_build", lambda: "b1")
    monkeypatch.setattr(sl, "installed_backend", lambda: "cuda")
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(tmp_path), "source": "provisioned",
                                                       "backend": "cuda"})
    doctor._check_runtime_build(lambda: tmp_path)
    assert "adapted by LocaLM for glibc 2.36" in " ".join(capsys.readouterr().out.split())
    diag = bugreport.collect_diagnostics({})
    assert diag["native_runtime_adapted"] == "glibc 2.36"
    assert "Native runtime adapted to: glibc 2.36" in " ".join(assembly._environment_lines(diag))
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

    def said(**changed):
        with tarfile.open(archive, "w:gz") as t:
            for name, data in {"libllama": NEEDS_NEW, "libllama-common": streams, **changed}.items():
                info = tarfile.TarInfo(f"llama-b9/{name}.so")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return " ".join(cuda_builds.not_adaptable(archive))
    assert said() == ""
    assert said(libmtmd=library(("strlcpy", LIBC, "GLIBC_2.38"))).startswith("llama-b9.tar.gz: libmtmd.so of")
    assert "it opens libllama-common.so" in said(libllama=library(opens=["libllama-common.so"]))
