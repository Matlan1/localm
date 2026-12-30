# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Linux control groups this process runs in, as a container sets them: where the
limits of a controller are read, and how many processors they allow."""

from __future__ import annotations

from pathlib import Path

PROC_SELF = Path("/proc/self/cgroup")
ROOT = Path("/sys/fs/cgroup")


def read_int(path: Path) -> int | None:
    """The integer in the file at *path*, or None when it is missing, reads
    ``max`` or is not an integer."""
    try:
        text = path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return int(text) if text.isdigit() else None


def _is_dir(path: Path) -> bool:
    """Whether *path* is a folder; False when it may not be looked at."""
    try:
        return path.is_dir()
    except OSError:
        return False


def levels(root: Path, proc_cgroup: Path,
           controller: str = "memory") -> list[tuple[Path, bool]]:
    """``(directory, is_v2)`` for each cgroup level whose *controller* limit
    applies to this process, innermost first: its own cgroup and every ancestor
    up to the mount at *root*, from the cgroup v2 entry (``0::<path>``) and any
    v1 entry naming *controller* (under ``root/<controller>``, or under the
    joined name of the entry, such as ``root/cpu,cpuacct``) in the
    ``/proc/<pid>/cgroup``-format file *proc_cgroup*. Just the two mount roots
    when that file cannot be read or a path climbs above its namespace root."""
    fallback = [(root, True), (root / controller, False)]
    try:
        lines = proc_cgroup.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return fallback
    found = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier, controllers, rel = parts
        if hier == "0" and controllers == "":
            base, v2 = root, True
        elif controller in controllers.split(","):
            base, v2 = root / controller, False
            if not _is_dir(base) and _is_dir(root / controllers):
                base = root / controllers
        else:
            continue
        segments = [seg for seg in rel.strip().split("/") if seg]
        if ".." in segments:
            return fallback
        d = base.joinpath(*segments)
        while True:
            found.append((d, v2))
            if d == base:
                break
            d = d.parent
    return found or fallback


def processors(root: Path | None = None,
               proc_cgroup: Path | None = None) -> float | None:
    """How many processors this process's cgroups let it use, the smallest quota
    over period on any level (``cpu.max``, or v1's ``cpu.cfs_quota_us`` over
    ``cpu.cfs_period_us``), or None when no level sets one."""
    root = ROOT if root is None else root
    proc_cgroup = PROC_SELF if proc_cgroup is None else proc_cgroup
    least = None
    for d, v2 in levels(root, proc_cgroup, "cpu"):
        if v2:
            try:
                parts = (d / "cpu.max").read_text(encoding="ascii").split()
            except (OSError, UnicodeDecodeError):
                continue
            quota, period = (int(p) if p.isdigit() else None for p in (parts + ["", ""])[:2])
        else:
            quota, period = read_int(d / "cpu.cfs_quota_us"), read_int(d / "cpu.cfs_period_us")
        if quota and period:
            least = quota / period if least is None else min(least, quota / period)
    return least
