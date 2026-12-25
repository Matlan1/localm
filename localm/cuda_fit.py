# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which CUDA build of llama.cpp runs on which NVIDIA cards, drivers and Linux systems.

Standard library only: setup asks before any package is installed. The numbers are those of
the builds ``setup_llama.pins`` names; scripts/cuda_builds.py reads chips and glibc out of the
files, and scripts/bump_llama_pin.py refuses a table that differs."""

from __future__ import annotations

import re
from typing import NamedTuple, Optional

#: Upstream's own CUDA 12 build for Linux x64, beside the one of ``pins._CUDA_LINUX_REPO``.
UPSTREAM = "cuda-12-upstream"

#: The oldest glibc the Linux builds load with; ADAPTED: once older_glibc.py adapted them.
LINUX_GLIBC = (2, 38)
LINUX_GLIBC_ADAPTED = (2, 34)

#: The CUDA builds per (platform, processor): the CUDA toolkit each was made with, the GPU
#: chips (compute capability) it has machine code for, and those it has PTX for, which the
#: driver compiles on the user's PC for any chip as new or newer. :func:`pick_build` takes the
#: first one listed that fits. "cuda-13" on Linux x64 is the one of the cuda13 container image.
BUILDS = {
    ("win32", "x64"): {
        "cuda-12": ("12.4", "8.6 8.9", "5.0 6.1 7.0 7.5 8.0 9.0"),
        "cuda-13": ("13.5", "8.6 8.9 10.3 12.0 12.1", "7.5 8.0 9.0"),
    },
    ("linux", "x64"): {
        "cuda-12": ("12.9", "7.5 8.0 8.6 8.9 9.0", "7.5 8.0 8.6 8.9 9.0"),
        UPSTREAM: ("12.8", "8.6 8.9 12.0", "5.0 6.1 7.0 7.5 8.0 9.0"),
        "cuda-13": ("13.0", "7.5 8.0 8.6 8.9 9.0", "7.5 8.0 8.6 8.9 9.0"),
    },
}

#: The compute capability from which on a card needs the 13.x line where no table says more:
#: 10.0 for data-center Blackwell, 12.0 for the RTX 50 cards.
BLACKWELL = (10, 0)

#: The CUDA version of the driver, in what nvidia-smi and "nvidia-smi -q" print.
DRIVER_CUDA_RE = re.compile(r"CUDA Version[ \t]*:[ \t]*([0-9]+\.[0-9]+)")


def ver_tuple(v: str) -> Optional[tuple]:
    """The first two parts of a version somebody else printed as a tuple, None when it does
    not parse, so that what could not be read never counts as too old."""
    try:
        return tuple(int(x) for x in str(v).split(".")[:2])
    except Exception:
        return None


def ver(v: str) -> tuple:
    """The version *v* of localm's own tables ("12.4") as a tuple."""
    return tuple(int(x) for x in v.split("."))


def ver_at_least(parsed: tuple, minimum: tuple) -> bool:
    """*parsed* >= *minimum*, a version without a minor part ("10" -> (10,)) counting as
    ".0"."""
    padded = parsed + (0,) * (len(minimum) - len(parsed))
    return padded >= minimum


class CudaPick(NamedTuple):
    """A CUDA build for the cards of a machine: its *line*, the CUDA version the driver must
    support for it there (empty: no build has code for the cards), and the chips of the
    cards, newest first, for which the driver *compiles* it on this machine at first use."""
    line: str
    needs: tuple
    compiles: tuple = ()


def build_on(builds: dict, line: str, caps: list) -> Optional[CudaPick]:
    """How the build *line* of *builds* (an entry of :data:`BUILDS`) runs on cards of the
    compute capabilities *caps*, None when it has no code for one of them or is not there.
    Machine code runs with any driver of the toolkit's CUDA major version or a newer one,
    PTX only with a driver as new as the toolkit."""
    build = builds.get(line)
    if build is None:
        return None
    toolkit, code, ptx = ver(build[0]), *([ver(c) for c in part.split()] for part in build[1:])
    rest = [cap for cap in caps if cap not in code]
    if rest and min(rest) < min(ptx):
        return None
    return CudaPick(line, toolkit if rest else (toolkit[0], 0), tuple(sorted(rest, reverse=True)))


def served_caps(builds: dict, caps: list) -> list:
    """Those of the compute capabilities *caps* that any of *builds* has code for."""
    return [cap for cap in caps if any(build_on(builds, line, [cap]) for line in builds)]


def pick_build(builds: dict, caps: list, driver: Optional[tuple]) -> CudaPick:
    """The build for cards of the compute capabilities *caps* with a driver that supports
    CUDA *driver* (None: not known), leaving out a card no build has code for beside another
    one: of those that run, one with machine code for every card, else for the newest ones,
    else the first; when none runs with the driver, the one that needs the oldest."""
    caps = served_caps(builds, caps) or caps
    fits = [p for line in builds if (p := build_on(builds, line, caps))]
    now = [p for p in fits if driver is None or ver_at_least(driver, p.needs)]
    if now:
        return min(now, key=lambda p: p.compiles)
    return min(fits, key=lambda p: p.needs, default=CudaPick("cuda-12", ()))


def image_line(cap: Optional[tuple]) -> str:
    """The line of the container image for a newest card of compute capability *cap*:
    'cuda-13' from :data:`BLACKWELL` on, 'cuda-12' for the others and when it is unknown."""
    return "cuda-13" if cap is not None and ver_at_least(cap, BLACKWELL) else "cuda-12"


#: The CUDA version a driver must support for a line where :data:`BUILDS` cannot judge: that
#: of its Windows build.
MIN_DRIVER = {line: ver(build[0]) for line, build in BUILDS["win32", "x64"].items()}


def pick(system: str, arch: str, caps: list, driver: Optional[tuple]) -> CudaPick:
    """The CUDA build for the cards and the driver of a machine: one for all cards, else,
    with a driver new enough for the :func:`image_line`, one for the newest card. Cards or a
    system that :data:`BUILDS` cannot judge get their image line, unread cards on an ARM PC
    "cuda-13", the only line with an ARM build."""
    line = image_line(max(caps, default=None)) if caps or arch != "arm64" else "cuda-13"
    builds = BUILDS.get((system, arch))
    if not caps or builds is None:
        return CudaPick(line, MIN_DRIVER[line])
    best = pick_build(builds, caps, driver)
    if not runs_with(driver, best.needs) and runs_with(driver, MIN_DRIVER[line]):
        newest = pick_build(builds, [max(caps)], driver)
        return newest if runs_with(driver, newest.needs) else best
    return best


def runs_with(driver: Optional[tuple], needs: tuple) -> bool:
    """Whether a driver that supports CUDA *driver* (None: not known, never too old) is
    enough for *needs* (empty: no version is)."""
    return bool(needs) and (driver is None or ver_at_least(driver, needs))


def one_build_runs(oldest_chip: tuple, major: int, caps: list, driver: str) -> str:
    """"" when a program with one CUDA build, for chips from *oldest_chip* on and made with
    toolkit *major*, can run on cards of *caps* with a driver for CUDA *driver*, or when these
    were not read; else what is missing, as part of a sentence."""
    def dots(version: tuple) -> str:
        return ".".join(map(str, version))
    if caps and max(caps) < oldest_chip:
        return (f"the GPU has compute capability {dots(max(caps))} and the CUDA build "
                f"needs {dots(oldest_chip)} or newer")
    if driver and not runs_with(ver_tuple(driver), (major, 0)):
        return f"the NVIDIA driver supports CUDA {driver} and the CUDA build needs {major}.0 or newer"
    return ""


def glibc_below(name: str, version: str, limit: tuple) -> str:
    """*version* when ``platform.libc_ver()`` named a glibc older than *limit*, else ""."""
    have = ver_tuple(version) if name == "glibc" else None
    return version if have and not ver_at_least(have, limit) else ""


class Obstacle(NamedTuple):
    """What keeps CUDA off a PC with an NVIDIA card. *reason*: "arm" (no build for this card
    on an ARM PC), "code" (none has code for the card), "system" (glibc *has*, older than
    *needs*) or "driver" (it supports CUDA *has*, the build needs *needs*)."""
    reason: str
    needs: str = ""
    has: str = ""


def obstacle(system: str, arch: str, caps: list, driver: str,
             libc: tuple[str, str] = ("", "")) -> Optional[Obstacle]:
    """The :class:`Obstacle` on a PC with cards of the compute capabilities *caps*, a driver
    that supports CUDA *driver* ("12.4") and ``platform.libc_ver()`` *libc*. None when CUDA
    runs. What was not read ([] and "") is no obstacle by itself; with *caps* not read, a driver
    older than every build needs still is one."""
    if arch == "arm64" and caps and max(caps) < BLACKWELL:
        return Obstacle("arm")
    have = ver_tuple(driver) if driver else None
    needs = pick(system, arch, caps, have).needs
    if not needs:
        return Obstacle("code")
    if system == "linux" and (old := glibc_below(*libc, LINUX_GLIBC_ADAPTED)):
        return Obstacle("system", ".".join(map(str, LINUX_GLIBC_ADAPTED)), old)
    if not runs_with(have, needs):
        return Obstacle("driver", ".".join(map(str, needs)), driver)
    return None
