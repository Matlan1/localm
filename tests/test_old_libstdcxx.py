# SPDX-License-Identifier: AGPL-3.0-or-later
"""A Linux whose C++ library is older than the engine needs (Red Hat 9 and its relatives)
gets Debian's newer one beside the engine, loaded only while the system's is older."""

import subprocess
import sys
from pathlib import Path

import pytest

from localm import elf_deps
from localm import setup_llama as sl
from localm.inference.backends.llamacpp import _loader
from localm.setup_llama import cli, native_deps
from localm.setup_llama.download import ArtifactError


@pytest.fixture
def linux(tmp_path, monkeypatch):
    """A Linux x86_64 with a libstdc++ of the version set through ``system``."""
    usr = tmp_path / "usr"
    usr.mkdir()
    monkeypatch.setattr(elf_deps, "_SYSTEM_FOLDERS", (str(tmp_path / "none"), str(usr)))
    monkeypatch.setattr(native_deps.sys, "platform", "linux")
    monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
    monkeypatch.setattr(native_deps, "_net_allowed", lambda: True)
    target = tmp_path / "engine"
    target.mkdir()

    def system(newest, needs="3.4.30"):
        if newest:
            (usr / "libstdc++.so.6").write_bytes(
                b"\0GLIBCXX_3.4\0GLIBCXX_3.4.9\0GLIBCXX_" + newest.encode() + b"\0")
        (target / "libllama.so.1").write_bytes(b"\0GLIBCXX_3.4.9\0GLIBCXX_" + needs.encode() + b"\0")
        return target
    return system


@pytest.fixture
def debian(monkeypatch):
    """The download and unpacking of Debian's package, replaced. The list of addresses asked."""
    asked = []
    monkeypatch.setattr(sl, "_download", lambda url, dest: asked.append(url) or dest.write_bytes(b"deb"))
    monkeypatch.setattr(native_deps, "_sha256_file", lambda p: native_deps._LIBSTDCXX_DEB_SHA256)

    def unpack(deb, workdir, name):
        out = workdir / "unpacked"
        out.write_bytes(name.encode())
        return out
    monkeypatch.setattr(native_deps, "_extract_libgomp_from_deb", unpack)
    return asked


def test_versions_compare_as_numbers(tmp_path):
    f = tmp_path / "f"
    f.write_bytes(b"GLIBCXX_3.4.9\0GLIBCXX_3.4.30\0GLIBCXX_DEBUG\0CXXABI_1.3.13\0")
    assert elf_deps.glibcxx(f) == (3, 4, 30)
    f.write_bytes(b"nothing")
    assert elf_deps.glibcxx(f) == () == elf_deps.glibcxx(tmp_path / "missing")


def test_an_older_system_gets_the_newer_library_with_its_licence(linux, debian):
    target = linux("3.4.29")
    sl._bundle_missing_native_deps(target)
    assert (target / "libstdc++.so.6.0.30").read_bytes() == b"libstdc++.so.6.0.30"
    notice = (target / "LICENSE.libstdcxx").read_text(encoding="utf-8")
    assert "GCC Runtime Library Exception" in notice and "gcc-12/12.2.0-3" in notice
    assert "gomp" not in notice
    assert debian == [native_deps._LIBSTDCXX_DEB_URL]


@pytest.mark.parametrize("system, needs", [
    ("3.4.30", "3.4.30"), ("3.4.33", "3.4.30"),     # new enough
    (None, "3.4.30"),                               # not found
    ("3.4.29", "3.4.32"),                           # Debian's is too old as well
])
def test_every_other_linux_stays_as_it_is(linux, debian, system, needs):
    target = linux(system, needs)
    sl._bundle_missing_native_deps(target)
    assert [f.name for f in target.iterdir()] == ["libllama.so.1"] and debian == []


def test_no_x86_library_on_another_processor(linux, debian, monkeypatch):
    monkeypatch.setattr(sl, "_machine_arch", lambda: "s390x")
    target = linux("3.4.29")
    sl._bundle_missing_native_deps(target)
    assert [f.name for f in target.iterdir()] == ["libllama.so.1"]


def test_a_copied_engine_folder_that_has_it_needs_no_download(linux, debian, monkeypatch):
    monkeypatch.setattr(native_deps, "_net_allowed", lambda: False)
    target = linux("3.4.29")
    (target / "libstdc++.so.6.0.30").write_bytes(b"GLIBCXX_3.4.30")
    sl._bundle_missing_native_deps(target)
    assert (target / "LICENSE.libstdcxx").is_file() and debian == []


def test_a_local_build_without_it_is_refused_with_the_reason(linux, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(native_deps, "_net_allowed", lambda: False)
    source, installed = linux("3.4.29"), tmp_path / "installed"
    with pytest.raises(SystemExit) as stop:
        cli._provision_from_dir(str(source), installed, "libllama.so.1")
    said = " ".join(capsys.readouterr().out.split())
    assert stop.value.code == 1 and not (installed / "libllama.so.1").exists()
    assert "older C++ library" in said and "The installed runtime was left as it was" in said


def test_an_arm_pc_gets_the_library_for_arm(linux, debian, monkeypatch):
    target = linux("3.4.29")
    monkeypatch.setattr(sl, "_machine_arch", lambda: "arm64")
    monkeypatch.setattr(native_deps, "_sha256_file", lambda p: native_deps._LIBSTDCXX_ARM64[1])
    sl._bundle_missing_native_deps(target)
    assert debian == [native_deps._LIBSTDCXX_ARM64[0]] and (target / "libstdc++.so.6.0.30").is_file()


@pytest.mark.parametrize("why", ["Network access is off", "sha256", "no route"])
def test_a_library_that_cannot_be_fetched_is_said_and_nothing_is_placed(
        linux, debian, monkeypatch, why):
    if why == "sha256":
        monkeypatch.setattr(native_deps, "_sha256_file", lambda p: "0" * 64)
    elif why == "no route":
        monkeypatch.setattr(sl, "_download", lambda *a: (_ for _ in ()).throw(OSError(why)))
    else:
        monkeypatch.setattr(native_deps, "_net_allowed", lambda: False)
    target = linux("3.4.29")
    with pytest.raises(ArtifactError, match=f"older C\\+\\+ library .*{why}"):
        sl._bundle_missing_native_deps(target)
    assert [f.name for f in target.iterdir()] == ["libllama.so.1"]


@pytest.mark.parametrize("system, loaded", [("3.4.29", True), ("3.4.30", False),
                                            ("3.4.33", False), (None, False)])
def test_the_start_loads_it_only_while_the_systems_is_older(linux, monkeypatch, system, loaded):
    target = linux(system)
    seen = []
    monkeypatch.setattr(elf_deps.ctypes, "CDLL", lambda path, mode=0: seen.append(Path(path)))
    elf_deps.open_cxx_library(target)
    assert seen == []                       # nothing was put there
    ours = target / "libstdc++.so.6.0.30"
    ours.write_bytes(b"x")
    elf_deps.open_cxx_library(target)
    assert seen == ([ours] if loaded else [])


def test_the_engines_start_loads_it_before_its_own_libraries(linux, monkeypatch):
    target = linux("3.4.29")
    name = _loader.lib_filename()
    for f in (name, name.replace("llama", "ggml-base"), "libstdc++.so.6.0.30"):
        (target / f).write_bytes(b"x")
    seen = []
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: target)
    monkeypatch.setattr(_loader, "_preload", lambda p: seen.append(p.name))
    monkeypatch.setattr(elf_deps, "open_cxx_library", lambda d: seen.append(d.name))
    with pytest.raises(RuntimeError, match="Failed to load"):
        _loader.load_lib()
    assert seen == [target.name, name.replace("llama", "ggml-base")]


def test_no_engine_process_loads_a_cxx_library_before_the_engine():
    """numpy and the like bring in the system's C++ library, which the engine would then use."""
    modules = ("localm.inference._embedder_runner", "localm.inference._speech_runner",
               "localm.inference.backends.llamacpp._worker",
               "localm.inference.backends.llamacpp._vram_probe",
               "localm.inference.backends.llamacpp.mtmd_gen")
    code = ("import sys, importlib\n"
            f"for m in {modules!r}: importlib.import_module(m)\n"
            "print([m for m in ('numpy', 'torch', 'PIL', 'soundfile', 'scipy') if m in sys.modules])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "[]", r.stdout + r.stderr
