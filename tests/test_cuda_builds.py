# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/cuda_builds.py: the GPU chips and the glibc read out of llama.cpp's CUDA archives,
and the bump that refuses when localm's table states others. With small made-up archives."""

from __future__ import annotations

import importlib.util
import io
import struct
import tarfile
import zipfile
from pathlib import Path

import pytest

from tests import test_older_glibc


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cuda_builds, bump_llama_pin = _script("cuda_builds"), _script("bump_llama_pin")


def _library(code, ptx, text=b"", junk=b"\x50\xed\x55\xba\x01"):
    """The bytes of a library with one fat binary of machine code and PTX for these chips."""
    out = junk + text
    for kind, chips in ((2, code), (1, ptx)):
        body = b"".join(struct.pack("<HHIQ", kind, 257, 64, 8) + bytes(12) + struct.pack("<I", c)
                        + bytes(32) + b"\x90" * 8 for c in chips)
        out += b"\x00" * 3 + struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body
    return out


def _archive(path, files):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(path, "w:gz") as t:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                t.addfile(member, io.BytesIO(data))
    return path


def test_the_chips_are_read_from_every_fat_binary():
    library = _library([86, 120], [50, 90]) + _library([89], [])
    assert cuda_builds.chips(library) == ("8.6 8.9 12.0", "5.0 9.0")
    assert cuda_builds.chips(b"no such code") == ("", "")


@pytest.mark.parametrize("name", ["a.zip", "a.tar.gz"])
def test_an_archive_is_read_with_the_glibc_of_all_its_libraries(tmp_path, name):
    lib, other = (("ggml-cuda.dll", "llama.dll") if name.endswith("zip")
                  else ("x/libggml-cuda.so", "x/libllama.so.1"))
    path = _archive(tmp_path / name, {
        lib: _library([75], [75], b"GLIBC_2.4\0GLIBC_2.34\0libcudart.so.12\0"), other: b"GLIBC_2.38\0GLIBC_2.5\0",
        "README": b"GLIBC_9.9"})
    assert cuda_builds.read(path) == ("7.5", "7.5", "12", (2, 38))


def test_an_archive_without_a_cuda_library_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no CUDA library"):
        cuda_builds.read(_archive(tmp_path / "a.zip", {"llama.dll": b"x"}))


@pytest.fixture
def made(tmp_path):
    """A table and the archives it describes; ``made.files`` may be changed."""
    class Made:
        table = {("win32", "x64"): {"cuda-12": ("12.4", "8.6", "5.0"), "cuda-13": ("13.5", "12.0", "7.5")},
                 ("linux", "x64"): {"cuda-12": ("12.9", "7.5", "7.5"),
                                    "cuda-12-upstream": ("12.8", "8.6", "5.0"),
                                    "cuda-13": ("13.0", "7.5", "7.5")}}
        names = ["llama-b9-bin-win-cuda-12.4-x64.zip", "llama-b9-bin-win-cuda-13.6-x64.zip",
                 "llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz"]
        asked: list = []
        tags: dict = {}
        other = b"GLIBC_2.38\0"
        math = {"cublas": ([50, 75, 86], [120]), "cublasLt": ([50], [75])}

        def problems(self, change=None, glibc=b"GLIBC_2.38\0", major=None):
            self.asked = []

            def get(repo, name, tag):
                self.asked.append(name)
                self.tags[name] = tag
                key = next((k for k, (_r, pattern) in cuda_builds.ARCHIVES.items()
                            if name == cuda_builds.archive_name(
                                pattern, "b9", self.table[k[:2]][k[2]][0], self.names)), None)
                if name.startswith("cudart-"):
                    form = "{}64_12.dll" if name.endswith("zip") else "x/lib{}.so.12.8.4"
                    return _archive(tmp_path / name, {form.format(lib): _library(*has, b"")
                                                      for lib, has in self.math.items()})
                if key is None:
                    return _archive(tmp_path / name, {"libllama.so": self.other})
                _, code, ptx = (change or {}).get(key) or self.table[key[:2]][key[2]]
                chips = [[int(c.replace(".", "")) for c in part.split()] for part in (code, ptx)]
                lib = "ggml-cuda.dll" if name.endswith("zip") else "libggml-cuda.so"
                cuda = major or self.table[key[:2]][key[2]][0].split(".")[0]
                text = (f"cudart64_{cuda}.dll\0".encode() if key[0] == "win32"
                        else f"libcudart.so.{cuda}\0".encode() + glibc)
                return _archive(tmp_path / name, {lib: _library(*chips, text)})
            return cuda_builds.problems("b9", self.table, (2, 38), "b7", get, self.names)
    return Made()


def test_a_table_that_is_right_has_no_problem_and_a_new_toolkit_is_found_by_name(made):
    assert made.problems() == []
    assert "llama-b9-bin-win-cuda-13.6-x64.zip" in made.asked and len(made.asked) == 10
    assert "llama-b9-bin-ubuntu-cuda-13.5-arm64.tar.gz" in made.asked


def test_the_linux_rocm_archive_is_read_at_the_tag_it_is_pinned_to(made):
    made.problems()
    rocm = "llama-b7-bin-ubuntu-rocm-10.0-x64.tar.gz"
    assert {name for name, tag in made.tags.items() if tag != "b9"} == {rocm}
    assert made.tags[rocm] == "b7"


def test_a_math_library_that_does_not_serve_a_chip_of_the_table_is_named(made):
    made.math = {"cublas": ([86], [120]), "cublasLt": ([], [50])}
    assert made.problems() == [
        "cudart-llama-bin-win-cuda-12.4-x64.zip: cublas has no code for 5.0",
        "cudart-llama-bin-win-cuda-13.5-x64.zip: cublas has no code for 7.5",
        "cudart-llama-b9-bin-ubuntu-cuda-12.8-x64.tar.gz: cublas has no code for 5.0"]
    made.math = {"cublas": ([], [50])}
    assert made.problems()[0] == "cudart-llama-bin-win-cuda-12.4-x64.zip: cublasLt is not in it"


@pytest.mark.parametrize("code, ptx, left", [
    ([86], [], ["8.0", "9.0"]),           # 8.6 runs on 8.9, not on 8.0 and not on another major version
    ([], [89], ["8.0", "8.6"]), ([80, 90], [], []), ([], [], ["8.0", "8.6", "8.9", "9.0"])])
def test_which_chips_a_library_serves(code, ptx, left):
    assert cuda_builds.unserved(_library(code, ptx, b""), "8.0 8.6 8.9 9.0") == left


def test_a_linux_archive_that_cannot_be_adapted_to_an_older_glibc_is_named(made, monkeypatch):
    monkeypatch.setattr(cuda_builds, "not_adaptable", lambda archive: [archive.name])
    assert sorted(made.problems()) == sorted(n for n in made.asked if n.startswith("llama") and n.endswith(".tar.gz"))
    assert len(made.problems()) == 5


@pytest.mark.parametrize("version, known", [("OMP_1.0", True), ("GOMP_1.0", True), ("GOMP_5.0", False),
                                            ("libcudart.so.13", True), ("hip_6.0", True), ("hip_7.0", False),
                                            ("LIBNEW_1", False)])
def test_a_need_nobody_knows_stops_the_tool(made, version, known):
    made.other = test_older_glibc.library(("f", "libnew.so.1", version))
    found = [p for p in made.problems() if version in p]
    assert (found == []) is known
    assert known or "asks libnew.so.1 for" in found[0]


def test_a_chip_gained_or_lost_and_a_newer_glibc_are_named(made):
    assert made.problems({("linux", "x64", "cuda-12"): ("", "8.6 8.9", "7.5")}) == [
        "llama-b9-bin-ubuntu-cuda-x64.tar.gz: machine code for 8.6 8.9, the table says 7.5 "
        "(linux x64 cuda-12)"]
    assert ("llama-b9-bin-ubuntu-cuda-x64.tar.gz: the CUDA runtime for 13, the table says 12 "
            "(linux x64 cuda-12)") in made.problems(major="13")
    assert made.problems(glibc=b"GLIBC_2.40\0") == [
        "the Linux archives need glibc 2.40, _CUDA_LINUX_GLIBC says 2.38"]


def test_a_build_without_a_known_archive_is_named(made):
    made.table = {**made.table, ("linux", "arm64"): {"cuda-13": ("13.5", "12.0", "7.5")}}
    assert made.problems() == ["no archive is known here for linux arm64 cuda-13"]


def test_the_table_of_localm_names_only_builds_the_tool_can_read():
    from localm.setup_llama import pins
    assert {(*machine, line) for machine, builds in pins._CUDA_BUILDS.items()
            for line in builds} == set(cuda_builds.ARCHIVES)


@pytest.mark.parametrize("found, message", [(["x: PTX for 7.5"], "correct the table first"),
                                            (OSError("no route"), "could not read the CUDA archives")])
def test_the_bump_refuses_a_table_that_is_wrong_or_cannot_be_checked(monkeypatch, tmp_path, found,
                                                                     message):
    script = tmp_path / "cuda_builds.py"
    script.write_text("def check(tag, names=()):\n"
                      + (f"    return {found!r}\n" if isinstance(found, list)
                         else "    raise OSError('no route')\n"), encoding="utf-8")
    monkeypatch.setattr(bump_llama_pin, "CUDA_SCRIPT", script)
    with pytest.raises(bump_llama_pin.Refused, match=message):
        bump_llama_pin.check_cuda_builds("b9", ["a"])
    script.write_text("def check(tag, names=()):\n    return []\n", encoding="utf-8")
    bump_llama_pin.check_cuda_builds("b9", ["a"])
