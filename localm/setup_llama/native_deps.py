# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native dependencies that upstream's builds link but do not ship: bundling
libgomp.so.1 and, for an older system, libstdc++ on Linux, offering the Microsoft Visual C++ Redistributable on
Windows.
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Optional

import click
from rich.markup import escape

from localm import elf_deps, vc_runtime
from localm.debuglog import logger
from localm.setup_llama._common import _net_allowed, console
from localm.setup_llama.download import _sha256_file, ArtifactError
import localm.setup_llama as _sl

# Bundles libgomp.so.1: upstream's Linux release tarballs link OpenMP
# dynamically and ship no copy of their own. Pinned by sha256 to an
# immutable snapshot.debian.org URL - Debian, not Ubuntu, whose pool
# compresses a .deb's data member with zstd (unreadable by this venv's
# Python without a third-party module; Debian uses xz). See
# _extract_libgomp_from_deb.
_LIBGOMP_SONAME = "libgomp.so.1"


_LIBGOMP_DEB_URL = "https://snapshot.debian.org/file/855f73e203af87b85693b43b807f0ba1d6bb410e"


_LIBGOMP_DEB_SHA256 = "4530c95aefa48e33fd8cf4acbe5c4b559dbe7bdf4c56469986c83a203982cef1"


#: The same package for ARM64: address and sha256.
_LIBGOMP_ARM64 = ("https://snapshot.debian.org/file/932a21ab21e4f7bf6eded7e036af30bc075f8979",
                  "813af2e0b8ba0a7cea18c988cd843412ef6d0415700fc860d62816750e741670")


_LIBGOMP_DEB_MIN_BYTES = 20_000  # catches an HTML/error substitute for the real file


_LIBGOMP_LICENSE_NOTICE = """\
libgomp.so.1 (GCC's OpenMP runtime) is bundled here from Debian's libgomp1
package, licensed GPL-3.0-or-later WITH the GCC Runtime Library Exception
3.1 <https://www.gnu.org/licenses/gcc-exception-3.1.html>. That exception's
Grant of Additional Permission (section 1) permits combining the Runtime
Library with Independent Modules such as the llama.cpp/ggml binaries it
ships alongside here, under terms of your choice.

Source package: https://snapshot.debian.org/package/gcc-10/10.2.1-6/
Full GPLv3 text: https://www.gnu.org/licenses/gpl-3.0.txt
"""


# Debian's libstdc++6 12.2.0-3, for a Linux whose own is older than the engine needs (Red
# Hat 9 and its relatives). It runs from glibc 2.34 on.
_LIBSTDCXX_DEB_URL = "https://snapshot.debian.org/file/c2f22d81242d5746085c52a48fd6fa1dc800df59"
_LIBSTDCXX_DEB_SHA256 = "eff8b9a4595c03a492ed5343301b62fd3cac0f471e3445952e8d9b84e4e51db3"
#: The same package for ARM64: address and sha256.
_LIBSTDCXX_ARM64 = ("https://snapshot.debian.org/file/0e99e3091cac368e83a160d9d8ece0f4f7528dad",
                    "0b22681b2c84add5f28431cdbd9fd500ea803a8a739680196dd4d690e1552ac6")
_LIBSTDCXX_LICENSE_NOTICE = (
    _LIBGOMP_LICENSE_NOTICE
    .replace("libgomp.so.1 (GCC's OpenMP runtime)", f"{elf_deps.LIBSTDCXX} (GCC's C++ library)")
    .replace("libgomp1", "libstdc++6").replace("gcc-10/10.2.1-6", "gcc-12/12.2.0-3"))


def _read_ar_archive(path: Path) -> dict:
    """``{member_name: bytes}`` for every member of a plain ``ar`` archive -
    the container format a Debian ``.deb`` uses (``!<arch>\\n`` then one
    60-byte header per member, each content block padded to an even byte
    count). No decompression at this layer; a ``.deb``'s members
    (``debian-binary``, ``control.tar.*``, ``data.tar.*``) are themselves
    separately-compressed tarballs. Raises ArtifactError if *path* is not an
    ``ar`` archive at all."""
    data = path.read_bytes()
    if data[:8] != b"!<arch>\n":
        raise ArtifactError(f"{path.name} is not an ar archive")
    members: dict = {}
    pos = 8
    while pos + 60 <= len(data):
        header = data[pos:pos + 60]
        name = header[0:16].decode("ascii", "replace").strip().rstrip("/")
        size = int(header[48:58].decode("ascii", "replace").strip())
        pos += 60
        members[name] = data[pos:pos + size]
        pos += size + (size & 1)   # members are 2-byte aligned
    return members


def _extract_libgomp_from_deb(deb_path: Path, workdir: Path,
                              name: str = "libgomp.so.1") -> Path:
    """Pull the real ``libgomp.so.1*`` file out of a Debian ``.deb`` at
    *deb_path* using only the stdlib (``ar`` reader + :mod:`tarfile`'s xz
    support), writing it into *workdir* and returning its path. Picks the
    REGULAR FILE member (Debian ships ``libgomp.so.1 -> libgomp.so.1.0.0`` as
    a symlink to it), so the destination filename this returns is never the
    ``libgomp.so.1`` the caller will rename it to - callers must not assume
    otherwise. *name* is what the file's name begins with, a whole name for libstdc++."""
    members = _read_ar_archive(deb_path)
    data_name = next((n for n in members if n.startswith("data.tar")), None)
    if data_name is None:
        raise ArtifactError(f"{deb_path.name} has no data.tar member")
    data_tar_path = workdir / data_name
    data_tar_path.write_bytes(members[data_name])
    with tarfile.open(data_tar_path) as tf:
        member = next((m for m in tf.getmembers()
                       if m.isfile() and Path(m.name).name.startswith(name)
                       and not m.name.endswith(".py")),
                      None)
        if member is None:
            raise ArtifactError(f"{deb_path.name} contains no {name} file")
        extracted = workdir / "extracted-libgomp"
        src = tf.extractfile(member)
        if src is None:
            raise ArtifactError(f"{deb_path.name}: could not read {member.name}")
        with src, open(extracted, "wb") as dst:
            shutil.copyfileobj(src, dst)
    return extracted


# Whether this setup-llama run is unattended (--yes): the Visual C++
# Redistributable is then never offered.
_VC_UNATTENDED = {"on": False}


def set_vc_unattended(on: bool) -> None:
    """Record whether this setup-llama run is unattended (``--yes``). An
    unattended run never offers the Visual C++ Redistributable, so it never
    shows an administrator prompt."""
    _VC_UNATTENDED["on"] = bool(on)


def _vc_ask():
    """The question callback :func:`localm.vc_runtime.ensure` gets: a yes/no
    question (default yes) when a person can answer, else None."""
    if _VC_UNATTENDED["on"] or not _sl._interactive():
        return None

    def ask(text: str) -> bool:
        _sl._flush_stdin()
        return _sl._confirm(text, default=True)
    return ask


def _vc_refusal(url: str) -> Optional[str]:
    """None when Network access lets setup-llama download *url*, else the
    refusal with its remedy. Reads the policy only."""
    return None if _net_allowed() else vc_runtime.net_off_refusal()


def _say_vc(msg: str) -> None:
    console.print(f"[yellow]{escape(msg)}[/yellow]")


def offer_vc_runtime(target: Path) -> bool:
    """Windows: whether the Microsoft Visual C++ runtime the binaries in
    *target* import is present, offering to install it when a person can answer
    (:func:`localm.vc_runtime.ensure`). True off Windows. Never raises except
    for ``click.Abort`` from the question; any other failure is logged and
    printed with the remedy, and returns False."""
    try:
        return vc_runtime.ensure(target, download=lambda url, dest: _sl._download(url, dest),
                                 refusal=_vc_refusal, ask=_vc_ask(), say=_say_vc)
    except click.exceptions.Abort:
        raise
    except Exception as e:
        logger.warning("Visual C++ Redistributable check failed for %s: %s", target, e)
        names = vc_runtime.missing_from_system(target) or ["msvcp140.dll"]
        _say_vc(vc_runtime.absent_message(names, f"the check failed: {e}"))
        return False


def vc_runtime_missing(target: Path) -> bool:
    """Windows: whether the binaries in *target* import a Microsoft Visual C++
    runtime DLL that the system folder lacks at the pinned version or newer.
    False off Windows."""
    return sys.platform == "win32" and bool(vc_runtime.missing_from_system(target))


def vc_runtime_blocks_load(target: Path, error_text: str) -> bool:
    """Windows: whether a failed load of the runtime in *target*, with
    *error_text*, is down to the Microsoft Visual C++ runtime
    (:func:localm.vc_runtime.blocks_load). False off Windows."""
    return sys.platform == "win32" and vc_runtime.blocks_load(target, error_text)


def _bundle_newer_libstdcxx(target: Path, so_files: list) -> None:
    """Put Debian's C++ library beside the engine in *target* when the system's was read, is
    older than *so_files* need, and Debian's is new enough. The engine's start loads it
    (``_loader.load_lib``). One that is in *target* already stays. Raises ArtifactError when
    it cannot be fetched."""
    has = elf_deps.system_glibcxx()
    needs = max((elf_deps.glibcxx(f) for f in so_files), default=())
    address = {"x64": (_LIBSTDCXX_DEB_URL, _LIBSTDCXX_DEB_SHA256), "arm64": _LIBSTDCXX_ARM64}.get(
        _sl._machine_arch())
    if not (has and has < needs <= elf_deps.LIBSTDCXX_HAS and address):
        return
    notice = target / "LICENSE.libstdcxx"
    if (target / elf_deps.LIBSTDCXX).is_file():
        notice.write_text(_LIBSTDCXX_LICENSE_NOTICE, encoding="utf-8")
        return
    console.print("[dim]Bundling a newer C++ library (libstdc++): this Linux has an older one "
                  "than the engine needs[/dim]")
    old = "This Linux has an older C++ library (libstdc++) than the engine needs"
    if not _net_allowed():
        from localm.config import net_off_download_refusal
        raise ArtifactError(f"{old}. {net_off_download_refusal('a newer one was not downloaded')}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            deb = Path(tmp) / "libstdcxx6.deb"
            _sl._download(address[0], deb)
            if _sha256_file(deb) != address[1]:
                raise ArtifactError("the download is not the expected file (sha256)")
            shutil.copy2(_extract_libgomp_from_deb(deb, Path(tmp), elf_deps.LIBSTDCXX),
                         target / elf_deps.LIBSTDCXX)
        notice.write_text(_LIBSTDCXX_LICENSE_NOTICE, encoding="utf-8")
    except Exception as e:
        raise ArtifactError(f"{old}, and LocaLM could not add a newer one: {e}. Check the "
                            "connection, then run setup again.") from e


def _bundle_missing_native_deps(target: Path) -> None:
    """After a backend is placed in *target*, provide any native dependency its
    libraries need but neither the archive nor this runtime dir supplies: on
    Windows, offer the Microsoft Visual C++ Redistributable
    (:func:`offer_vc_runtime`), then add AMD's ROCm libraries an upstream hip
    build links (:func:`localm.setup_llama.hip_libraries.supply_hip_libraries`);
    on Linux, a newer libstdc++ for an older system (:func:`_bundle_newer_libstdcxx`) and
    ``libgomp.so.1`` (see the comment above _LIBGOMP_SONAME). A no-op
    for every other missing dependency and on macOS.

    Never raises, except ``click.Abort`` from the Visual C++ question and ArtifactError
    from the C++ library. Another failure is logged as a warning, never silently treated as success."""
    if sys.platform == "win32":
        _sl.offer_vc_runtime(target)
        _sl.supply_hip_libraries(target)
        return
    if sys.platform == "darwin":
        return
    try:
        so_files = [f for f in target.iterdir()
                   if f.is_file() and not f.is_symlink() and ".so" in f.name]
        provided = {f.name for f in so_files}
        needed: set = set()
        for f in so_files:
            needed.update(elf_deps.needed_libraries(f))
    except OSError as e:
        logger.warning("could not scan %s for native dependencies: %s", target, e)
        return
    _bundle_newer_libstdcxx(target, so_files)
    if _LIBGOMP_SONAME not in needed or _LIBGOMP_SONAME in provided:
        return
    url, sha256 = (_LIBGOMP_ARM64 if _sl._machine_arch() == "arm64"
                   else (_LIBGOMP_DEB_URL, _sl._LIBGOMP_DEB_SHA256))
    console.print(f"[dim]Bundling {_LIBGOMP_SONAME} (OpenMP runtime; upstream's Linux "
                  "builds link it dynamically and ship no copy of their own)[/dim]")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            deb = Path(tmp) / "libgomp1.deb"
            _sl._download(url, deb)
            size = deb.stat().st_size
            if size < _sl._LIBGOMP_DEB_MIN_BYTES:
                raise ArtifactError(f"libgomp1 download too small ({size} bytes)")
            got = _sha256_file(deb)
            if got != sha256:
                raise ArtifactError(
                    f"libgomp1 download sha256 mismatch (expected "
                    f"{sha256}, got {got}) - refusing to bundle a "
                    "possibly tampered or wrong file")
            so_path = _extract_libgomp_from_deb(deb, Path(tmp))
            shutil.copy2(so_path, target / _LIBGOMP_SONAME)
            (target / "LICENSE.libgomp").write_text(_LIBGOMP_LICENSE_NOTICE, encoding="utf-8")
    except Exception as e:
        logger.warning("could not bundle %s into %s (%s) - if the runtime still "
                       "does not load, the reported cause will name what is "
                       "missing", _LIBGOMP_SONAME, target, e)
