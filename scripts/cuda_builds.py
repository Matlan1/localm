#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read out of llama.cpp's CUDA archives which GPU chips they have code for, and compare it
with localm's table (``BUILDS`` and ``LINUX_GLIBC`` in localm/cuda_fit.py).

Every library of a Linux build, the ROCm one and the one for ARM64 included, has to be one
localm can adapt to a system with an older glibc (localm/setup_llama/older_glibc.py), and may
ask for no version of any other library that is not known here (``KNOWN``).

The minor version of the toolkit is not in the files: that of upstream's builds is in their
names, that of hybridgroup's in the build workflow of that repository. The major version is
compared.

A CUDA library holds "fat binaries": a header (magic 0xBA55ED50) and entries of machine code
or PTX, each for one compute capability. setup-llama picks a build by them, so a build that
gained or lost a chip has to be entered in the table before it is pinned.

NVIDIA's math libraries (cublas, cublasLt) that upstream publishes beside its builds must serve
every chip of the table too. The builds of hybridgroup get theirs from PyPI, which is not read.

Usage:
    python scripts/cuda_builds.py --tag b13361                # downloads ten archives, about 3 GB
    python scripts/cuda_builds.py --tag b13361 --dir <folder>  # keeps them there, uses those it has

Exit codes: 0 when the table is right, 1 when it differs or an archive cannot be read.
"""

from __future__ import annotations

import argparse
import re
import shutil
import struct
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
UPSTREAM, HYBRIDGROUP = "ggml-org/llama.cpp", "hybridgroup/llama-cpp-builder"
#: The archive of each build of the table: its repository and name, "{toolkit}" being the
#: version the table states.
ARCHIVES = {
    ("win32", "x64", "cuda-12"): (UPSTREAM, "llama-{tag}-bin-win-cuda-{toolkit}-x64.zip"),
    ("win32", "x64", "cuda-13"): (UPSTREAM, "llama-{tag}-bin-win-cuda-{toolkit}-x64.zip"),
    ("linux", "x64", "cuda-12"): (HYBRIDGROUP, "llama-{tag}-bin-ubuntu-cuda-x64.tar.gz"),
    ("linux", "x64", "cuda-12-upstream"): (
        UPSTREAM, "llama-{tag}-bin-ubuntu-cuda-{toolkit}-x64.tar.gz"),
    ("linux", "x64", "cuda-13"): (HYBRIDGROUP, "llama-{tag}-bin-ubuntu-cuda-13-x64.tar.gz"),
}
#: Further Linux archives that localm adapts: repository, name, the toolkit of the pin, and whether
#: the archive is of the Linux ROCm pin (``pins._HIP_LINUX_TAG``) in place of the checked tag.
ADAPTED = (
    (UPSTREAM, "llama-{tag}-bin-ubuntu-rocm-{toolkit}-x64.tar.gz", "10.0", True),
    (UPSTREAM, "llama-{tag}-bin-ubuntu-cuda-{toolkit}-arm64.tar.gz", "13.5", False),
)
#: The versions a Linux library may ask for, besides those older_glibc.py judges: they are in
#: the libraries of every system localm supports, in those localm puts beside the engine, or, for
#: ``hip_``, in ROCm 7.0, the oldest the Linux ROCm build is installed for.
KNOWN = re.compile(r"GLIBC_.*|GLIBCXX_.*|CXXABI_.*|GCC_3\.[04]|GOMP_(?:1\.0|4\.[05])|OMP_1\.0|OPENSSL_3\.0\.0"
                   r"|libcu(?:dart|blas|blasLt)\.so\.\d+|hip_(?:4\.[235]|5\.3|6\.0)")
#: NVIDIA's libraries for a build, in an archive of their own in upstream's release.
BUNDLES = {
    ("win32", "x64", "cuda-12"): "cudart-llama-bin-win-cuda-{toolkit}-x64.zip",
    ("win32", "x64", "cuda-13"): "cudart-llama-bin-win-cuda-{toolkit}-x64.zip",
    ("linux", "x64", "cuda-12-upstream"): "cudart-llama-{tag}-bin-ubuntu-cuda-{toolkit}-x64.tar.gz",
}
_MAGIC = b"\x50\xed\x55\xba"
_PTX, _CODE = 1, 2
_LIBRARY = re.compile(r"(?:lib)?ggml-cuda\.(?:dll|so)$")
_MATH = re.compile(r"(?:lib)?(cublas(?:Lt)?)(?:64_\d+\.dll|\.so[\d.]*)$")


def chips(library: bytes) -> tuple[str, str]:
    """``("8.6 8.9", "5.0 6.1")``: the compute capabilities *library* has machine code for,
    and those it has PTX for."""
    found: dict = {_PTX: set(), _CODE: set()}
    at = library.find(_MAGIC)
    while at >= 0:
        _version, head, size = struct.unpack_from("<HHQ", library, at + 4)
        entry, end = at + 16, at + 16 + size
        while head == 16 and entry + 64 <= end <= len(library):
            kind, _v, header, length = struct.unpack_from("<HHIQ", library, entry)
            if kind not in found or not 40 <= header < 512 or length <= 0:
                break
            found[kind].add(struct.unpack_from("<I", library, entry + 28)[0])
            entry += header + length
        at = library.find(_MAGIC, entry if entry > at + 16 else at + 4)
    code, ptx = (" ".join(f"{c // 10}.{c % 10}" for c in sorted(found[k])) for k in (_CODE, _PTX))
    return code, ptx


def glibc(library: bytes) -> tuple:
    """The newest glibc version *library* names, (0,) for none."""
    return max((tuple(map(int, v.split(b"."))) for v in
                re.findall(rb"GLIBC_(\d+(?:\.\d+)+)", library)), default=(0,))


def cuda_major(library: bytes) -> str:
    """The CUDA major version of the NVIDIA libraries *library* asks for, "" for none."""
    found = re.search(rb"(?:lib(?:cudart|cublas)\.so\.|(?:cudart|cublas)64_)(\d+)", library)
    return found[1].decode() if found else ""


def members(archive: Path):
    """``(name, bytes)`` of every library in *archive*, read one at a time."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith(".dll"):
                    yield name.rsplit("/", 1)[-1], z.read(name)
        return
    with tarfile.open(archive) as t:
        for m in t:
            fh = t.extractfile(m) if m.isfile() and ".so" in m.name else None
            if fh is not None:
                yield m.name.rsplit("/", 1)[-1], fh.read()


def read(archive: Path) -> tuple[str, str, str, tuple]:
    """``(code, ptx, major, glibc)`` of the build in *archive*: :func:`chips` and
    :func:`cuda_major` of its CUDA library and the newest :func:`glibc` any of its libraries
    names. ValueError without a CUDA library."""
    found, newest = None, (0,)
    for name, data in members(archive):
        newest = max(newest, glibc(data))
        if _LIBRARY.fullmatch(name):
            found = (*chips(data), cuda_major(data))
    if not found or not found[0]:
        raise ValueError(f"{archive.name} holds no CUDA library with code for a chip")
    return (*found, newest)


def unserved(library: bytes, cards: str) -> list[str]:
    """Those of the chips *cards* ("8.6 8.9") that *library* serves neither with machine code,
    which runs on a chip of the same major version with an equal or higher minor one, nor with
    PTX, which runs on any chip as new or newer."""
    code, ptx = ([tuple(map(int, c.split("."))) for c in part.split()] for part in chips(library))
    return [card for card in cards.split() for c in [tuple(map(int, card.split(".")))]
            if not any(has[0] == c[0] and has <= c for has in code) and not any(p <= c for p in ptx)]


def math_problems(archive: Path, cards: str) -> list[str]:
    """What keeps the math libraries in *archive* from serving every chip of *cards*."""
    found = {m[1]: unserved(data, cards) for name, data in members(archive)
             if (m := _MATH.fullmatch(name))}
    return [f"{archive.name}: {lib} "
            + (f"has no code for {' '.join(found[lib])}" if lib in found else "is not in it")
            for lib in ("cublas", "cublasLt") if found.get(lib, True)]


def not_adaptable(archive: Path) -> list[str]:
    """Why localm cannot adapt the libraries in *archive* to an older glibc, and what they ask
    for that is not :data:`KNOWN`; [] when they fit."""
    from localm.setup_llama import older_glibc, pins
    with tempfile.TemporaryDirectory() as tmp:
        for name, data in members(archive):
            (Path(tmp) / name).write_bytes(data)
        try:
            older_glibc.adapt_folder(Path(tmp), ".".join(map(str, pins._CUDA_LINUX_GLIBC_ADAPTED)))
        except older_glibc.Unknown as e:
            return [f"{archive.name}: {e}"]
        return [f"{archive.name}: {path.name} asks {need.library} for {need.version}, which is not "
                "known here: find out which systems have it"
                for path in sorted(Path(tmp).iterdir()) if path.read_bytes()[:4] == b"\x7fELF"
                for need in older_glibc._Library(bytearray(path.read_bytes())).needs.values()
                if not KNOWN.fullmatch(need.version)]


def archive_name(pattern: str, tag: str, toolkit: str, names) -> str:
    """The archive of *pattern* at *tag*: the one among the asset names *names* of any
    toolkit of the same CUDA major version, else the one of *toolkit*."""
    major = toolkit.split(".")[0]
    rx = re.escape(pattern.replace("{tag}", tag)).replace(r"\{toolkit\}", rf"{major}\.\d+")
    return next((n for n in sorted(names) if re.fullmatch(rx, n)),
                pattern.format(tag=tag, toolkit=toolkit))


def problems(tag: str, table: dict, oldest_glibc: tuple, hip_tag: str, get, names=()) -> list[str]:
    """What *table* and *oldest_glibc* state differently from the archives of *tag*, and what keeps
    those of *tag* and the Linux ROCm one of *hip_tag* from an older glibc;
    ``get(repo, name, tag)`` returns the path of an archive, *names* are the asset names of
    upstream's release of *tag*."""
    lines = {(*machine, line) for machine, builds in table.items() for line in builds}
    out = [f"no archive is known here for {' '.join(key)}" for key in sorted(lines - set(ARCHIVES))]
    newest = (0,)
    for key, (repo, pattern) in ARCHIVES.items():
        toolkit, code, ptx = table[key[:2]][key[2]]
        name = archive_name(pattern, tag, toolkit, names)
        try:
            archive = get(repo, name, tag)
            has_code, has_ptx, major, needs = read(archive)
        except (OSError, ValueError, struct.error, tarfile.TarError, zipfile.BadZipFile) as e:
            out.append(f"{name}: {e}")
            continue
        if key[0] == "linux":
            newest = max(newest, needs)
            out += not_adaptable(archive)
        for what, stated, there in (("machine code", code, has_code), ("PTX", ptx, has_ptx),
                                    ("the CUDA runtime", toolkit.split(".")[0], major)):
            if stated != there:
                out.append(f"{archive.name}: {what} for {there or 'nothing'}, "
                           f"the table says {stated} ({' '.join(key)})")
    for repo, pattern, toolkit, hip in ADAPTED:
        of = hip_tag if hip else tag
        name = archive_name(pattern, of, toolkit, names)
        try:
            out += not_adaptable(get(repo, name, of))
        except (OSError, struct.error, tarfile.TarError) as e:
            out.append(f"{name}: {e}")
    for key, pattern in BUNDLES.items():
        toolkit, code, ptx = table[key[:2]][key[2]]
        name = archive_name(pattern, tag, toolkit, names)
        try:
            out += math_problems(get(UPSTREAM, name, tag), f"{code} {ptx}")
        except (OSError, struct.error, tarfile.TarError, zipfile.BadZipFile) as e:
            out.append(f"{name}: {e}")
    if newest != oldest_glibc:
        out.append(f"the Linux archives need glibc {'.'.join(map(str, newest))}, "
                   f"_CUDA_LINUX_GLIBC says {'.'.join(map(str, oldest_glibc))}")
    return out


def check(tag: str, folder: Path | None = None, names=()) -> list[str]:
    """:func:`problems` of localm's own table against the archives of *tag*, downloaded into
    *folder* (default: a temporary one) unless they are there."""
    from localm.http_ssl import verified_urlopen
    from localm.setup_llama import pins
    with tempfile.TemporaryDirectory() as tmp:
        where = folder or Path(tmp)
        where.mkdir(parents=True, exist_ok=True)

        def get(repo: str, name: str, of: str) -> Path:
            path = where / name
            if not path.is_file():
                print(f"downloading {name}", flush=True)
                part = path.with_name(path.name + ".part")
                url = f"https://github.com/{repo}/releases/download/{of}/{name}"
                with verified_urlopen(url, timeout=60) as r, part.open("wb") as out:
                    shutil.copyfileobj(r, out)
                part.replace(path)
            return path
        return problems(tag, pins._CUDA_BUILDS, pins._CUDA_LINUX_GLIBC, pins._HIP_LINUX_TAG, get, names)


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--dir", type=Path)
    a = ap.parse_args()
    found = check(a.tag, a.dir)
    print("\n".join(found) or f"the table is right for {a.tag}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    sys.exit(main())
