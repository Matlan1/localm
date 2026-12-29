# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native llama.cpp runtime half of a localm update.

A release pins the runtime build it was made with (``_PINNED_TAG`` for the
upstream backends, ``_ROCM_BUILD`` for amd-rocm). Applying a release compares
what the staged tree pins for the INSTALLED backend with the build recorded in
the installed runtime's marker (:func:`plan`). When they differ, the update
records a pending re-provision (:func:`write_pending`) that
:func:`finish_pending` carries out once no process holds the runtime files:
right after the swap for ``localm update``, during the server's restart (after
its models and workers are stopped) for an update applied from the GUI, else on
the next start of a command that loads models.

setup-llama provisions and tests the new build in a folder of its own and moves its
files in under a record (``setup_llama.put_in_place``), so a failed or interrupted
re-provision leaves the previous runtime. A snapshot of it is kept beside the update
backup (``_apply_update.runtime_snapshot_dir``) for a later rollback of the update.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Callable, Optional, TypeGuard

from localm import _apply_update as au

PENDING_FILE = "pending-runtime.json"
STATUS_FILE = "runtime-update.json"

KEPT_RECORD = au.RUNTIME_KEPT_RECORD
#: The ``why`` of a record made because the card of the runtime was not in the machine, or
#: had no driver, and what is said about it at a later look.
NO_CARD = "no graphics card it can use is in this PC now"
SYSTEM = "Windows" if sys.platform == "win32" else "Linux"
NO_DRIVER = f"{SYSTEM} has no working driver for its graphics card"
AWAY = {NO_CARD: "its graphics card was not in the PC at the last update; once the card is back",
        NO_DRIVER: "its graphics card had no working driver at the last update; once it has one"}

# Files that carried the runtime pins, newest layout first.
_RELEASE_TREE_FILES = ("localm/setup_llama/pins.py", "localm/setup_llama/__init__.py",
              "localm/setup_llama.py")

# Commands that load the native runtime, and so finish a pending re-provision
# before they start.
RUNTIME_COMMANDS = frozenset({"run", "serve", "gui", "chat", "coder", "bench-spec",
                              "rag", "rerank", "speak"})


def runtime_lib(root) -> Path:
    """The provisioned runtime directory of the install at *root*."""
    return Path(root) / au.RUNTIME_LIB


# ------------------------------- the decision --------------------------------

def _const(text: str, name: str) -> Optional[str]:
    m = re.search(rf'^{name}\s*=\s*"([^"]+)"\s*$', text, re.MULTILINE)
    return m.group(1) if m else None


def staged_pins(root) -> dict:
    """The runtime pins of the localm tree at *root*, read as text (never
    imported): ``{"pinned_tag", "macos_x64_tag", "hip_linux_tag", "rocm_tag",
    "rocm_cpu_tag", "rocm_build"}``, each None when that tree does not pin it. ``rocm_build`` is the build identity
    that tree's setup-llama records for amd-rocm: its ``_ROCM_BUILD``, or its
    ``_ROCM_TAG`` for a tree from before the SIMD CPU backend."""
    pins: dict[str, Optional[str]] = {"pinned_tag": None, "macos_x64_tag": None,
                                      "hip_linux_tag": None,
                                      "rocm_tag": None, "rocm_cpu_tag": None,
                                      "rocm_build": None}
    for rel in _RELEASE_TREE_FILES:
        try:
            text = (Path(root) / rel).read_text(encoding="utf-8")
        except OSError:
            continue
        if not re.search(r"^_PINNED_TAG\s*=", text, re.MULTILINE):
            continue
        pins["pinned_tag"] = _const(text, "_PINNED_TAG")
        pins["macos_x64_tag"] = _const(text, "_MACOS_X64_TAG")
        pins["hip_linux_tag"] = _const(text, "_HIP_LINUX_TAG")
        pins["rocm_tag"] = _const(text, "_ROCM_TAG")
        pins["rocm_cpu_tag"] = _const(text, "_ROCM_CPU_TAG")
        literal = _const(text, "_ROCM_BUILD")
        composed = re.search(r'^_ROCM_BUILD\s*=\s*f"\{_ROCM_TAG\}-cpu-\{_ROCM_CPU_TAG\}"\s*$',
                             text, re.MULTILINE)
        if literal:
            pins["rocm_build"] = literal
        elif composed and pins["rocm_tag"] and pins["rocm_cpu_tag"]:
            pins["rocm_build"] = f"{pins['rocm_tag']}-cpu-{pins['rocm_cpu_tag']}"
        elif not re.search(r"^_ROCM_BUILD\s*=", text, re.MULTILINE):
            pins["rocm_build"] = pins["rocm_tag"]
        break
    return pins


_CUDA_FILES = ("localm/setup_llama/cuda.py", "localm/setup_llama.py")


def cuda_pins(root) -> dict:
    """``{line: {package: version}}``: the PyPI CUDA libraries the tree at
    *root* fetches into a Linux cuda runtime, per CUDA line, read as text.
    Empty when the tree pins none."""
    import ast
    for rel in _CUDA_FILES:
        try:
            tree = ast.parse((Path(root) / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError, SyntaxError, RecursionError):
            continue
        found: dict = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
                    node.targets[0], ast.Name) and node.targets[0].id in (
                    "_CUDA_RUNTIME_PIN", "_CUDA_RUNTIME_PYPI_PACKAGES"):
                try:
                    found[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError, RecursionError):
                    continue
        pin, lines = found.get("_CUDA_RUNTIME_PIN"), found.get("_CUDA_RUNTIME_PYPI_PACKAGES")
        if isinstance(pin, dict) and isinstance(lines, dict):
            return {line: {p: pin[p][0] for p in pkgs if p in pin}
                    for line, pkgs in lines.items()}
    return {}


def _cuda_line_of(lib: Path) -> Optional[str]:
    """The CUDA line of the PyPI CUDA libraries in *lib* (``cuda-12`` or
    ``cuda-13``, from the cuBLAS file name), or None when it holds none."""
    for f in sorted(lib.glob("libcublas.so.*")):
        major = f.name.split(".so.", 1)[1].split(".", 1)[0]
        if major in ("12", "13"):
            return f"cuda-{major}"
    return None


def _cuda_state(lib: Path, staged_root, installed_root) -> Optional[tuple]:
    """``(installed, wanted)`` package versions of the PyPI CUDA libraries of the
    cuda runtime at *lib*: the installed ones from its record, or, without one,
    the ones the install at *installed_root* pins; the wanted ones those the
    tree at *staged_root* pins. None when the runtime holds no PyPI CUDA
    libraries."""
    from localm.setup_llama.cuda import pypi_libraries, read_cuda_runtime
    rec = read_cuda_runtime(lib)
    line = (rec or {}).get("line") or _cuda_line_of(lib)
    if not line or not pypi_libraries(lib):
        return None
    have = (rec or {}).get("packages")
    if have is None:
        have = cuda_pins(installed_root).get(line, {})
    want = cuda_pins(staged_root).get(line)
    if not want:
        return None
    return dict(have), dict(want)


def _is_current(lib: Path, backend: str, build: Optional[str], target: str, pins: dict,
                *, after: bool = False) -> bool:
    """Whether the runtime at *lib* is the build *target* (and, for a cuda
    runtime whose pins name its PyPI CUDA libraries, holds those versions; for
    an amd-rocm runtime, is not missing its ROCm kernel packs, see
    ``setup_llama.kernel_packs_missing``).
    With *after* (checking a re-provision just made) a cuda runtime without a
    record of its CUDA libraries counts as current: a tree from before the
    record does not write it. With *after*, the amd-rocm kernel pack check is
    skipped."""
    if backend == "amd-rocm":
        from localm import setup_llama as sl
        return (sl.rocm_build_is_current(lib, build, rocm_tag=pins.get("rocm_tag"),
                                         rocm_build_id=target,
                                         cpu_tag=pins.get("rocm_cpu_tag"))
                and (after or not sl.kernel_packs_missing(lib)))
    if build != target:
        return False
    if backend == "cuda" and pins.get("cuda"):
        from localm.setup_llama.cuda import read_cuda_runtime
        rec = read_cuda_runtime(lib)
        if rec is None:
            return after or pins.get("cuda_have") == pins["cuda"]
        return rec.get("packages") == pins["cuda"]
    return True


def release_tag_here(pins: dict, sl, backend: Optional[str]) -> Optional[str]:
    """The upstream release the tree whose *pins* (:func:`staged_pins`) these are
    installs for *backend* on this machine, *sl* being ``localm.setup_llama``: its
    ``_MACOS_X64_TAG`` on an Intel Mac, its ``_HIP_LINUX_TAG`` for ``hip`` on Linux,
    else its ``_PINNED_TAG``; a tree from before one of the first two installs its
    ``_PINNED_TAG`` there. None when the tree pins none."""
    if not pins.get("pinned_tag"):
        return None
    return sl.machine_release_tag(backend, pinned=pins["pinned_tag"],
                                  macos_x64=pins.get("macos_x64_tag") or pins["pinned_tag"],
                                  hip_linux=pins.get("hip_linux_tag") or pins["pinned_tag"])


def _manual_command(backend: str) -> str:
    return f"localm setup-llama --backend {backend} --force"


def plan(staged_root, installed_root, *, updating: bool = False,
         finds_device: bool = False) -> dict:
    """Whether applying the tree at *staged_root* over the install at
    *installed_root* must re-provision the native runtime.

    Returns ``{"reprovision", "backend", "current", "target", "source", "pins",
    "note", "kernel_packs"}``. ``reprovision`` is True only when a runtime is
    installed, its marker records its build, the build the staged release
    installs for that backend comes from the release (not from the user's pin
    or "latest" choice, see ``setup_llama.versions.runtime_target``), and it
    differs from the installed one, or it is an amd-rocm runtime missing its
    ROCm kernel packs (``kernel_packs`` True, see
    ``setup_llama.kernel_packs_missing``). With *updating* (an update the user started)
    it is also True for a build no graphics card of this machine can use: ``backend`` is
    then the fitting one, ``replaces`` the installed one and ``foreign`` its target.
    ``away`` names the backend to install by hand when there is no other card to change
    to, or the build to change to is not known (``setup_llama.foreign_build``).
    ``card`` is True when the change is made for the graphics card, which only happens
    with *updating*, or when the build is not the release's anyway; *finds_device*: the
    installed runtime finds a device, so that maker's cards are not in question. ``card_back``
    is True for a runtime kept without its card once that card is there. ``note`` is a one-line, user-facing
    sentence for the update summary, or None. Never raises: a failure to read the marker or the
    configuration answers ``reprovision`` False with a note saying so."""
    out = {"reprovision": False, "backend": None, "current": None, "target": None,
           "source": None, "pins": {}, "note": None, "kernel_packs": False}
    try:
        from localm import setup_llama as sl
        from localm.setup_llama.versions import runtime_target
        lib = runtime_lib(installed_root)
        backend = sl._provisioned_backend(lib)
        if not backend:
            return out
        current = sl._provisioned_build(lib)
        pins = staged_pins(staged_root)
        release_build = (pins["rocm_build"] if backend == "amd-rocm"
                         else release_tag_here(pins, sl, backend))
        if backend == "custom":
            out.update(backend=backend, pins=pins)
            if release_build:
                out["note"] = ("kept the llama.cpp build you installed yourself (--from or "
                               f"--url); this release ships {release_build}")
            return out
        foreign = (sl.foreign_build(backend) if updating and not finds_device and runtime_target(
            backend, pin=sl.pinned_tag(), tracking=sl.tracks_latest())[1] == "release" else "")
        separate = foreign and foreign != sl.CARD_AWAY
        replaced, installed = "" if separate else sl.replacement_backend(backend), backend
        moved = None if replaced else sl.moved_card(lib, backend)
        if (replaced or moved) and not updating:
            own, source = runtime_target(backend, pin=sl.pinned_tag(), tracking=sl.tracks_latest(),
                                         release_tag=release_tag_here(pins, sl, backend),
                                         rocm_build_id=pins["rocm_build"])
            kept = kept_runtime(lib) or {}
            if (source != "release" or not own or current is None
                    or (kept.get("target"), kept.get("kept")) == (own, current)
                    or _is_current(lib, backend, current, own, pins)):
                out.update(backend=backend, current=current, target=own, source=source, pins=pins)
                return out
        if replaced:
            backend, release_build = replaced, release_tag_here(pins, sl, replaced)
        pin = sl.pinned_tag()
        target, source = runtime_target(backend, pin=pin, tracking=sl.tracks_latest(),
                                        release_tag=release_tag_here(pins, sl, backend),
                                        rocm_build_id=pins["rocm_build"])
        out.update(backend=backend, current=current, target=target, source=source, pins=pins)
        if replaced and target:
            kept = kept_runtime(lib)
            if (kept is not None and kept["backend"] == backend and kept["target"] == target
                    and kept["kept"] == current):
                out["note"] = (f"kept the {installed} runtime {current}, which has no kernels "
                               f"for this GPU: the {backend} build {target} did not work here "
                               f"({kept['why']}); to use the GPU: localm setup-llama "
                               "--backend vulkan --force")
                return out
            out.update(reprovision=True, card=True, replaces=installed,
                       note=(f"moves the runtime from {installed} to {backend}: the "
                             f"{installed} build has no kernels for this GPU"))
            return out
        if separate and _exchange(out, foreign, sl, runtime_target):
            return out
        if foreign:
            out["away"] = foreign if separate else backend
        if moved and source == "release" and target:
            out["reprovision"] = out["card"] = True
            out["note"] = (f"re-provisions the {backend} runtime: "
                           f"{sl.moved_card_note(backend, moved)}")
            return out
        if source == "pin":
            if release_build and release_build != pin:
                out["note"] = (f"kept your pinned llama.cpp build {pin}; this release ships "
                               f"{release_build}")
            return out
        if source == "latest":
            if release_build:
                out["note"] = ("kept your choice to follow upstream's newest llama.cpp build; "
                               f"this release ships {release_build} (to update the runtime: "
                               f"{_manual_command(backend)})")
            return out
        if not target:
            return out
        if current is None:
            out["note"] = (f"the installed {backend} runtime does not record its build, so it "
                           f"was left as it is; this release ships {target} (to install it: "
                           f"{_manual_command(backend)})")
            return out
        cuda = _cuda_state(lib, staged_root, installed_root) if backend == "cuda" else None
        if cuda is not None:
            pins["cuda_have"], pins["cuda"] = cuda
        if _is_current(lib, backend, current, target, pins):
            return out
        kept = kept_runtime(lib)
        if (kept is not None and kept["backend"] == backend and kept["target"] == target
                and kept["kept"] == current and (current != target or kept["why"] in AWAY)
                and not (updating and kept["why"] in AWAY)):
            why = (AWAY[kept["why"]] if kept["why"] in AWAY else
                   f"this release's {target} did not work here ({kept['why']}); to try it again")
            out["note"] = f"kept the {backend} runtime {current}: {why}: {_manual_command(backend)}"
            out["card_back"] = kept["why"] in AWAY and _card_is_back(backend, sl) and kept["why"]
            return out
        out["reprovision"] = True
        if current == target and cuda is not None:
            out["note"] = (f"re-provisions the {backend} runtime {target} to update its CUDA "
                           "libraries ("
                           + ", ".join(f"{p} {cuda[0].get(p, '?')} -> {v}"
                                       for p, v in sorted(cuda[1].items())
                                       if cuda[0].get(p) != v) + ")")
        elif backend == "amd-rocm" and sl.rocm_build_is_current(
                lib, current, rocm_tag=pins.get("rocm_tag"), rocm_build_id=target,
                cpu_tag=pins.get("rocm_cpu_tag")):
            out["kernel_packs"] = True
            out["note"] = (f"re-provisions the {backend} runtime {current} to add the ROCm "
                           "kernel packs an earlier setup left out")
        else:
            out["note"] = f"re-provisions the {backend} runtime from {current} to {target}"
        return out
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not compare the installed llama.cpp runtime with the "
                       "release's pin: %s", e)
        out["note"] = (f"could not compare the installed llama.cpp runtime with this release's "
                       f"pin ({e}); it was left as it is")
        return out


def kept_runtime(lib) -> Optional[dict]:
    """``{"backend", "kept", "target", "why"}`` when an update kept the runtime at
    *lib* on its previous build ``kept`` because this release's ``target`` did
    not work here (``why``), else None. Never raises."""
    try:
        data = json.loads((Path(lib) / KEPT_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not all(
            isinstance(data.get(k), str) for k in ("backend", "kept", "target", "why")):
        return None
    return {k: data[k] for k in ("backend", "kept", "target", "why")}


def _card_is_back(backend: str, sl) -> bool:
    """Whether a separate card the *backend* build has code for is surely in this PC."""
    from localm import hwdetect
    det = hwdetect.detect()
    return (det.probe_ok and not sl.foreign_build(backend, det)
            and sl.card_family._BACKEND_MAKER.get(backend) in hwdetect.separate_card_vendors(det))


def _record_kept(lib: Path, backend: str, kept: str, target: str, why: str) -> None:
    """Record :func:`kept_runtime` for the runtime at *lib*, as a new file that
    replaces any earlier record (never written through a link to it). Raises
    OSError."""
    tmp = Path(lib) / (KEPT_RECORD + ".tmp")
    tmp.write_text(json.dumps({"backend": backend, "kept": kept, "target": target,
                               "why": why}), encoding="utf-8")
    os.replace(tmp, Path(lib) / KEPT_RECORD)


def _runtime_loads(lib: Path, backend: str, sl) -> tuple:
    """(ok, why) for the runtime at *lib*: it holds the llama library and that
    library loads through this localm's loader and ABI gate in a child process and
    runs a tiny model, registering a GPU device unless *backend* is cpu (the load
    test setup-llama runs). *sl* is the ``localm.setup_llama`` module."""
    library = Path(lib) / sl._lib_name()
    if not library.is_file():
        return False, f"{library.name} is missing from {lib}"
    env = dict(os.environ, LLAMA_CPP_LIB=str(library))
    loads = sl._native_loads_ok(env=env)
    return loads if backend == "cpu" or not loads[0] else sl._native_gpu_loads_ok(env=env)


def failed(status: Optional[dict]) -> TypeGuard[dict]:
    """Whether a :func:`finish_pending` *status* leaves the update unable to go on:
    ``failed`` or ``waiting``. ``kept`` (the previous working runtime was kept)
    and the other states let it continue."""
    return status is not None and status.get("state") in ("failed", "waiting")


# ------------------------------ who holds it ---------------------------------

def _proc_holders(lib: Path) -> list:
    """Processes other than this one that map a file under *lib* (Linux):
    ``[{"pid", "name"}]``."""
    found = []
    for pid in sorted(au.mapped_by_others(lib)):
        try:
            name = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
        except OSError:
            name = "?"
        found.append({"pid": pid, "name": name})
    return found


def holders(lib) -> list:
    """The processes that hold the runtime at *lib*, so it cannot be replaced
    now: ``[{"pid", "name"}]`` (pid None when Windows reports files in use but
    cannot say by whom). Empty when nothing holds it. Never raises."""
    lib = Path(lib)
    try:
        if sys.platform == "win32":
            held = au.held_files(lib)
            if not held:
                return []
            try:
                found = au.rm_holders(held)
            except Exception as e:
                from localm.debuglog import logger
                logger.warning("update: could not ask which process holds the runtime: %s", e)
                found = []
            return found or [{"pid": None, "name": f"an unidentified process ({held[0]})"}]
        if sys.platform.startswith("linux") and lib.is_dir():
            return _proc_holders(lib)
        return []
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not check whether the runtime is in use: %s", e)
    return []


def describe_holders(found: list) -> str:
    """*found* (from :func:`holders`) as text: ``name (pid N), ...``."""
    return ", ".join(f"{h['name']} (pid {h['pid']})" if h.get("pid") else str(h["name"])
                     for h in found)


# ----------------------- stopping this install's processes --------------------

# Seconds to wait, after stopping this install's processes, for the OS to
# release the runtime files they held.
RELEASE_WAIT_S = 10.0
# Seconds a single stopped process may take to exit.
_STOP_WAIT_S = 5.0
# Seconds a registered process may have started after its registry entry's
# "started" time and still be the process that wrote it.
_START_SLACK_S = 5.0


def _start_epoch(start) -> Optional[float]:
    """A process start from ``install_manifest.list_processes`` as epoch
    seconds: a FILETIME on Windows, clock ticks since boot on Linux, epoch
    seconds already elsewhere (ps). None when it cannot be converted."""
    if start is None:
        return None
    try:
        if sys.platform == "win32":
            return (int(start) - 116444736000000000) / 1e7
        if sys.platform.startswith("linux"):
            with open("/proc/stat", encoding="utf-8") as fh:
                btime = next(int(line.split()[1]) for line in fh if line.startswith("btime "))
            return btime + int(start) / os.sysconf("SC_CLK_TCK")
        return float(start)
    except (OSError, TypeError, ValueError, StopIteration):
        return None


def _entry_epoch(entry: dict) -> Optional[float]:
    from datetime import datetime
    try:
        return datetime.fromisoformat(str(entry.get("started"))).timestamp()
    except (TypeError, ValueError):
        return None


def _registered(home, by_pid: dict) -> dict:
    """``{pid: entry}`` for the localm servers in the instance registry of the
    data dir *home* whose process is running and started no later than the
    entry was written (a reused pid is not the server that wrote it)."""
    from localm import instances
    out = {}
    for entry in instances.list_entries(Path(home)):
        try:
            pid = int(entry.get("pid") or -1)
        except (TypeError, ValueError):
            continue
        if pid not in by_pid:
            continue
        started, wrote = _start_epoch(by_pid[pid][3]), _entry_epoch(entry)
        if started is not None and wrote is not None and started > wrote + _START_SLACK_S:
            continue
        out[pid] = entry
    return out


def _parent(by_pid: dict, pid: int) -> Optional[int]:
    """The proven running parent of *pid*
    (``install_manifest.process_parent``), or None."""
    from localm import install_manifest
    return install_manifest.process_parent(by_pid, pid)


def _subtree(by_pid: dict, top: int) -> list:
    """*top* and every running descendant of it, deepest first
    (``install_manifest.descendants``)."""
    from localm import install_manifest
    return install_manifest.descendants(by_pid, top)


def classify_holders(found: list, root, *, home=None, procs=None,
                     self_pid: Optional[int] = None) -> tuple:
    """Split the holders *found* (from :func:`holders`) of the runtime of the
    install at *root* into this install's own localm processes and the rest.

    A holder is this install's when it, or an ancestor of it below this process
    and its ancestors, is a process whose program file is inside *root* (the
    install's venv launcher), a localm server registered in the instance
    registry of the data dir *home* (default the configured one), or this
    process itself (a holder this process started). Never by process name.

    Returns ``(tops, foreign)``: ``tops`` maps the pid of the highest such
    process of each holder to ``{"pid", "label", "entries", "tree"}``
    (``entries`` the registry entries in its tree, ``tree`` its pids deepest
    first); ``foreign`` lists the holders that are not this install's, this
    process and its ancestors included (they cannot be stopped from here), and
    every holder Windows could not name."""
    from localm import install_manifest
    procs = install_manifest.list_processes() if procs is None else procs
    if procs is None:
        return {}, list(found)
    by_pid = {p[0]: p for p in procs}
    me = os.getpid() if self_pid is None else self_pid
    blocked = install_manifest._ancestors(procs, me)
    if home is None:
        from localm.config import home_dir
        home = home_dir()
    reg = _registered(home, by_pid)
    root_s = str(Path(root).resolve())

    def is_localm(pid: int) -> bool:
        p = by_pid[pid]
        progs = [x for x in (p[2], p[4] if len(p) > 4 else None) if x and os.path.isabs(x)]
        return pid in reg or any(install_manifest._inside(x, root_s) for x in progs)

    tops: dict = {}
    foreign = []
    for h in found:
        pid = h.get("pid")
        if not pid:
            foreign.append(h)
            continue
        if pid not in by_pid:
            continue
        if pid in blocked:
            foreign.append(dict(h, name=f"this localm process ({h.get('name')})"))
            continue
        top, cur, last = None, pid, pid
        while cur is not None and cur not in blocked:
            if is_localm(cur):
                top = cur
            last, cur = cur, _parent(by_pid, cur)
        if cur == me:
            top = last
        if top is None:
            foreign.append(h)
            continue
        tree = _subtree(by_pid, top)
        entries = [reg[p] for p in tree if p in reg]
        if entries:
            label = f"the background localm server (pid {entries[0]['pid']})"
        else:
            label = f"the localm process {Path(by_pid[top][2] or '?').name} (pid {top})"
        tops[top] = {"pid": top, "label": label, "entries": entries, "tree": tree,
                     "starts": {p: by_pid[p][3] for p in tree}}
    return tops, foreign


def _stop_tree(tree: list, deadline: float, starts: Optional[dict] = None) -> list:
    """Terminate every pid of *tree* (deepest first) and wait, until *deadline*,
    for each to exit; a pid with a start time in *starts* is ended only while it
    is still that process (``install_manifest.stop_tree``). Returns the pids still
    running."""
    from localm import install_manifest
    return install_manifest.stop_tree(tree, deadline, starts, each=_STOP_WAIT_S)


# Seconds a background server asked to stop (POSIX) gets to finish its own
# clean shutdown before the rest of its tree is ended.
_SHUTDOWN_WAIT_S = 15.0


def _ask_servers_to_stop(top: dict) -> None:
    """On POSIX, send SIGTERM to each registered server in *top*'s tree (from
    :func:`classify_holders`), which a localm server takes as a request for its
    clean shutdown (``portmux.route_stop_signals``), and wait up to
    :data:`_SHUTDOWN_WAIT_S` for them to exit. The server then ends its model
    workers and unregisters its shared memory while the multiprocessing resource
    tracker it started is still running; ended from the deepest process up, the
    tracker would go first. Windows has no such request for another process:
    nothing is done there."""
    import signal
    import time

    from localm import install_manifest
    if sys.platform == "win32":
        return
    asked = []
    for entry in top["entries"]:
        pid = int(entry["pid"])
        start = top["starts"].get(pid)
        if start is not None and install_manifest._signal_same(pid, start, signal.SIGTERM):
            asked.append(pid)
    until = time.monotonic() + _SHUTDOWN_WAIT_S
    while asked and time.monotonic() < until:
        asked = [p for p in asked if install_manifest._alive(p)]
        if asked:
            time.sleep(0.1)


def stop_own_holders(lib, root, *, home=None, say: Optional[Callable] = None,
                     wait: float = RELEASE_WAIT_S, stop: bool = True) -> list:
    """Free the runtime at *lib* of the install at *root* by stopping this
    install's own localm processes that hold it (:func:`classify_holders`):
    a registered server is first asked to shut down (:func:`_ask_servers_to_stop`,
    POSIX), then each one's whole process tree (server, model workers, probe
    daemons) still running is terminated, its registry entry removed and its
    crash marker cleared, then this waits up to *wait* seconds for the OS to
    release the files.

    Stops nothing when any holder is not this install's. A holder Windows
    cannot name (pid None, usually a process that is exiting, or this install's
    probe daemon, which is stopped) is waited out for up to *wait* seconds before
    it counts as one. *say* receives each step as
    one line of text. With *stop* False nothing is stopped and only the holders
    that are not this install's are returned.

    Returns the holders left: empty when the runtime is free, else the holders
    that are not this install's or did not exit. Never raises."""
    import time
    say = say or (lambda _m: None)
    lib = Path(lib)
    try:
        found = holders(lib)
        if not found:
            return []
        tops, foreign = classify_holders(found, root, home=home)
        if stop and foreign and all(not h.get("pid") for h in foreign):
            stop_own_probe_daemons(lib, root)
        unnamed_until = time.monotonic() + max(0.5, wait)
        while foreign and all(not h.get("pid") for h in foreign) and (
                time.monotonic() < unnamed_until):
            time.sleep(0.25)
            found = holders(lib)
            if not found:
                return []
            tops, foreign = classify_holders(found, root, home=home)
        if foreign or not stop:
            return foreign
        for top in tops.values():
            say(f"Stopping {top['label']}...")
            _ask_servers_to_stop(top)
        deadline = time.monotonic() + max(0.5, wait)
        for top in tops.values():
            # Nothing that is stopped here is started again by a restart under way.
            from localm import bugreport, restart_record
            restart_record.cancel(bugreport._crash_dir(home=home),
                                  [e.get("instance_id") for e in top["entries"]], top["tree"])
            left = _stop_tree(top["tree"], deadline, top["starts"])
            if left:
                from localm.debuglog import logger
                logger.warning("update: processes %s of %s did not exit", left, top["label"])
            for entry in top["entries"]:
                if entry.get("_path"):
                    from localm import instances
                    instances.unregister_instance(entry["_path"])
                try:
                    from localm import bugreport
                    bugreport.disarm_crash_guard(home, instance_id=entry.get("instance_id"))
                except Exception as e:
                    from localm.debuglog import logger
                    logger.warning("update: could not clear the crash marker of the stopped "
                                   "server %s: %s", entry.get("instance_id"), e)
        found = holders(lib)
        while found and time.monotonic() < deadline:
            time.sleep(0.25)
            found = holders(lib)
        return found
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not stop the processes holding the runtime: %s", e)
        return holders(lib) or [{"pid": None, "name": f"a process ({e})"}]


# The end of the runtime probe daemon's command line
# (``backends.llamacpp._loader._spawn_probe_daemon``).
_PROBE_COMMAND_TAIL = ["-u", "-m", "localm.inference.backends.llamacpp._vram_probe"]


def _is_probe_command(cmdline: Optional[str]) -> bool:
    return bool(cmdline) and cmdline.split()[-3:] == _PROBE_COMMAND_TAIL


def own_probe_daemons(found: list, root, *, procs: list,
                      read_command: Optional[Callable] = None) -> Optional[list]:
    """The pids to stop to end the holders *found* (from :func:`holders`), or
    None unless every named holder is a runtime probe daemon of the install at
    *root*. A daemon is identified by its command line and by the full path of
    its program, which is inside *root* or, for a venv launcher's base
    interpreter outside it, belongs to a parent inside *root* with the same
    command line (then both pids are listed, the holder first). Never by process
    name. *procs* is ``install_manifest.list_processes()``; a holder no longer
    in it is skipped, and so is one with no pid. *read_command* maps a pid to its
    command line (default ``install_manifest.command_line``)."""
    from localm import install_manifest
    read_command = read_command or install_manifest.command_line
    by_pid = {p[0]: p for p in procs}
    root_s = str(Path(root).resolve())

    def in_root(pid: int) -> bool:
        p = by_pid[pid]
        progs = [x for x in (p[2], p[4] if len(p) > 4 else None) if x and os.path.isabs(x)]
        return any(install_manifest._inside(x, root_s) for x in progs)

    out: list = []
    for h in found:
        pid = h.get("pid")
        if not pid or pid not in by_pid:
            continue
        if not _is_probe_command(read_command(pid)):
            return None
        if in_root(pid):
            out.append(pid)
            continue
        parent = _parent(by_pid, pid)
        if parent is None or not in_root(parent) or not _is_probe_command(read_command(parent)):
            return None
        out += [pid, parent]
    return out


def running_own_probe_daemons(root, *, procs: list,
                              read_command: Optional[Callable] = None) -> list:
    """The pids of every runtime probe daemon of the install at *root* in *procs*
    (``install_manifest.list_processes()``), by the rules of
    :func:`own_probe_daemons`, without asking which process holds what. A venv
    launcher's base interpreter comes before its parent."""
    from localm import install_manifest
    read_command = read_command or install_manifest.command_line
    by_pid = {p[0]: p for p in procs}
    root_s = str(Path(root).resolve())

    def in_root(pid: int) -> bool:
        p = by_pid[pid]
        progs = [x for x in (p[2], p[4] if len(p) > 4 else None) if x and os.path.isabs(x)]
        return any(install_manifest._inside(x, root_s) for x in progs)

    out: list = []
    for pid in by_pid:
        parent = _parent(by_pid, pid)
        own = in_root(pid)
        launched = parent is not None and in_root(parent)
        if not (own or launched) or not _is_probe_command(read_command(pid)):
            continue
        if own or _is_probe_command(read_command(parent)):
            out.append(pid)
    with_child = {_parent(by_pid, pid) for pid in out}
    return [p for p in out if p not in with_child] + [p for p in out if p in with_child]


def stop_own_probe_daemons(lib, root) -> Optional[int]:
    """Stop the runtime probe daemons of the install at *root*: every one running
    (:func:`running_own_probe_daemons`, which also finds one Windows does not name
    as a holder of the runtime at *lib*). The running localm that started one
    starts another on its next query. Returns how many pids were stopped, 0 when
    there were none, and None, having stopped nothing, when a named holder is
    anything else or processes cannot be listed. Never raises."""
    try:
        from localm import install_manifest
        procs = install_manifest.list_processes()
        if procs is None:
            return None
        named = [h for h in holders(lib) if h.get("pid")]
        pids = own_probe_daemons(named, root, procs=procs) if named else []
        if pids is None:
            return None
        pids += [p for p in running_own_probe_daemons(root, procs=procs) if p not in pids]
        return _stop_pids(pids, procs)
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not stop the runtime probe daemon: %s", e)
        return None


def stop_running_own_probe_daemons(root) -> Optional[int]:
    """Stop every runtime probe daemon of the install at *root* that is running
    (:func:`running_own_probe_daemons`: a venv launcher and its base interpreter,
    the base interpreter first), waiting for each pid to exit, whatever else
    holds the runtime. Every other process, a model worker of the same install
    included, is left running. The build hook (``hatch_build.py``) calls this.
    Returns how many pids were stopped, 0 when there were none, and None when
    processes cannot be listed. Never raises."""
    try:
        from localm import install_manifest
        procs = install_manifest.list_processes()
        if procs is None:
            return None
        return _stop_pids(running_own_probe_daemons(root, procs=procs), procs)
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not stop the runtime probe daemon: %s", e)
        return None


def _stop_pids(pids: list, procs: list) -> int:
    """Stop each of *pids* in order and wait for it to exit
    (``install_manifest._stop`` with its start time from *procs*). Returns
    ``len(pids)``."""
    from localm import install_manifest
    started = {p[0]: p[3] for p in procs}
    for pid in pids:
        install_manifest._stop(pid, timeout=_STOP_WAIT_S, start=started.get(pid))
    return len(pids)


def in_use_message(found: list, retry: str) -> str:
    """The user-facing refusal for the holders *found*: which to close, then
    *retry*."""
    return f"close {describe_holders(found)}, then {retry}"


# ------------------------------ pending marker -------------------------------

def _updates_dir() -> Path:
    from localm import updater
    return updater._updates_dir(create=True)


def write_pending(p: dict, *, root, version: str, repair: bool = False) -> None:
    """Record the re-provision :func:`plan` decided for the install at *root*,
    for :func:`finish_pending`; *repair* marks one a repair of the installed
    version recorded (not an update, so a failure rolls nothing back). Raises
    OSError when it cannot be written."""
    data = {"root": str(Path(root).resolve()), "version": version,
            "backend": p["backend"], "from": p["current"], "target": p["target"],
            "pins": p["pins"], "repair": bool(repair)}
    path = _updates_dir() / PENDING_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def read_pending() -> Optional[dict]:
    """The pending re-provision, or None. A marker that cannot be parsed is
    reported once in the log and treated as none."""
    from localm import updater
    path = updater._updates_dir(create=False) / PENDING_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as e:
        from localm.debuglog import logger
        logger.warning("update: ignoring an unreadable pending runtime update %s: %s", path, e)
        return None
    if not isinstance(data, dict) or not data.get("backend") or not data.get("target"):
        return None
    return data


# Written in the install's venv by the build hook (hatch_build.py) before it stops the
# runtime probe daemon; ignored once older than REBUILD_MARKER_MAX_AGE_S.
REBUILD_MARKER = ".localm-rebuilding"
REBUILD_MARKER_MAX_AGE_S = 300


def replacing_runtime_now(root=None) -> bool:
    """True while an update that left :data:`REBUILD_MARKER` in the venv of the install
    at *root* (default the running install) still has work ahead that needs the runtime
    free: the marker is younger than :data:`REBUILD_MARKER_MAX_AGE_S` and a runtime
    update is pending or the installed project's record is not the version in
    ``VERSION``. Never raises; False when it cannot tell."""
    try:
        import time
        from importlib import metadata

        from localm import updater
        root = Path(root) if root else updater.repo_root()
        marker = root / ".venv" / REBUILD_MARKER
        if time.time() - marker.stat().st_mtime >= REBUILD_MARKER_MAX_AGE_S:
            return False
        if read_pending() is not None:
            return True
        return metadata.version("localm") != (root / "VERSION").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return False
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("update: could not read the state of a running update: %s", e)
        return False


def _exchange(out: dict, backend: str, sl, runtime_target: Callable) -> bool:
    """Change the plan *out* of an install whose build no graphics card of this machine
    can use to install the *backend* build instead (*sl* is ``localm.setup_llama``,
    *runtime_target* its ``versions.runtime_target``). False, with *out* unchanged, when
    the user follows upstream's newest build for *backend*, whose tag is not known here."""
    pins = out["pins"]
    target, source = runtime_target(backend, pin=sl.pinned_tag(), tracking=sl.tracks_latest(),
                                    release_tag=release_tag_here(pins, sl, backend),
                                    rocm_build_id=pins["rocm_build"])
    if not target:
        return False
    replaced = out["backend"]
    out.update(reprovision=True, card=True, backend=backend, target=target, source=source,
               replaces=replaced, foreign=out["target"],
               note=(f"moves the runtime from {replaced} to {backend}: the {replaced} build "
                     "cannot use a graphics card of this PC"))
    return True


def catch_up(root=None, *, repair: bool = False) -> Optional[dict]:
    """Record a pending re-provision when none is pending and the runtime
    installed at *root* (default the running install) is not the build that
    install's own release pins for its backend, the user having chosen neither
    a pin nor "latest" (:func:`plan` of the install against itself); *repair*
    marks it as in :func:`write_pending`. Covers an
    install updated by an updater from before this check, setup re-run over an
    older runtime, and a copied install. Returns the plan when it recorded one,
    else None. Raises OSError when the marker cannot be written."""
    from localm import _version, updater
    root = Path(root) if root else updater.repo_root()
    if read_pending() is not None:
        return None
    _settle(root)
    p = plan(root, root)
    if not p["reprovision"]:
        return None
    write_pending(p, root=root, version=_version.read_version(), repair=repair)
    return p


def _settle(root) -> Optional[str]:
    """``steps.unsettled`` of the runtime of the install at *root*, also logged."""
    from localm.update_mechanism import steps
    why = steps.unsettled(Path(os.path.realpath(runtime_lib(root))).parent,
                          wait_s=steps.SETTLE_WAIT_S)
    if why:
        from localm.debuglog import logger
        logger.warning("update: the native runtime: %s", why)
    return why


def clear_pending() -> None:
    from localm import updater
    try:
        (updater._updates_dir(create=False) / PENDING_FILE).unlink()
    except FileNotFoundError:
        pass


def _write_status(status: dict) -> None:
    import time
    try:
        (_updates_dir() / STATUS_FILE).write_text(json.dumps(dict(status, at=time.time())),
                                                  encoding="utf-8")
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("update: could not record the runtime update result: %s", e)


def last_status() -> Optional[dict]:
    """The result of the last re-provision :func:`finish_pending` attempted, or None."""
    from localm import updater
    try:
        data = json.loads((updater._updates_dir(create=False) / STATUS_FILE)
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


# ------------------------------ the re-provision -----------------------------

def _command(root: Path, backend: str) -> list:
    from localm import selfcmd
    cmd = selfcmd.argv("setup-llama", "--backend", backend,
                       "--force", "--yes", "--keep-choice", "--only")
    text = ""
    for rel in ("localm/setup_llama/cli.py", "localm/setup_llama.py"):
        try:
            text += (root / rel).read_text(encoding="utf-8")
        except OSError:
            continue
    for option in ("--keep-choice", "--only"):
        if f'"{option}"' not in text:
            cmd.remove(option)
    return cmd


def finish_pending(*, root=None, runner: Optional[Callable] = None,
                   env: Optional[dict] = None, wait: float = RELEASE_WAIT_S,
                   say: Optional[Callable] = None) -> Optional[dict]:
    """Carry out the pending re-provision, if there is one for the install at
    *root* (default the running install). A pending re-provision recorded for
    another version than the one installed at *root* (the update was rolled
    back or replaced since) is dropped and None returned.

    Returns None when nothing is pending, else a status ``{"state", "backend",
    "from", "to", "holders", "error", "note", "version"}`` (also recorded for ``localm
    doctor``), ``version`` being the localm version installed. A ``waiting`` or
    ``failed`` status also has ``"why"``, the note without what to do next.
    ``state`` is:

    - ``"updated"``: the runtime now is the release's build; when setup-llama
      exited with :data:`localm.setup_spec.VC_RUNTIME_ABSENT_EXIT` it is in
      place but cannot load yet, and the note names the missing Microsoft
      Visual C++ Redistributable and how to install it;
    - ``"current"``: it already was, or the user has since chosen a build;
    - ``"waiting"``: a process that is not this install's (or did not exit)
      holds the runtime files; nothing was changed and the re-provision stays
      pending for the next start;
    - ``"kept"``: the re-provision did not produce the release's build for the
      same backend; the previous runtime is in place, it loads, and it stays in
      use. When the release's build does not work here (setup-llama says so, or
      installed another backend or build), that is recorded for
      :func:`kept_runtime` and later checks treat the kept build as current for
      this release, like a build the user pinned; otherwise (setup-llama failed
      or could not run) the re-provision is tried again on the next start;
    - ``"failed"``: the re-provision did not produce the release's build for the
      same backend and the previous runtime could not be put back or does not
      load (``error`` says what failed).

    The build it installs is the one the release at *root* pins for this machine
    (:func:`release_tag_here`), which can differ from the target recorded with the
    pending re-provision by an older localm (an Intel Mac, whose release tag that
    localm did not know).

    Before replacing anything, this install's own processes that hold the
    runtime are stopped (:func:`stop_own_holders`, which waits up to *wait*
    seconds for the OS to release their files). *say* receives each step as
    one line of text. *runner* runs the setup-llama argv and returns its exit
    code (tests); *env* is its environment."""
    import subprocess

    from localm import setup_llama as sl
    from localm import updater
    from localm.setup_llama.versions import runtime_target
    pending = read_pending()
    if pending is None:
        return None
    root = Path(root) if root else updater.repo_root()
    if Path(pending.get("root") or "").resolve() != root.resolve():
        return None
    try:
        installed_version = (root / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        installed_version = None
    if pending.get("version") and installed_version and pending["version"] != installed_version:
        clear_pending()
        return None
    lib = runtime_lib(root)
    _settle(root)
    backend, target = pending["backend"], pending["target"]
    pins = {**(pending.get("pins") or {}),
            **{k: v for k, v in staged_pins(root).items() if v}}
    release_target, source = runtime_target(backend, pin=sl.pinned_tag(),
                                            tracking=sl.tracks_latest(),
                                            release_tag=release_tag_here(pins, sl, backend),
                                            rocm_build_id=pins.get("rocm_build"))
    if source == "release" and release_target:
        target = release_target
    status = {"state": None, "backend": backend, "from": pending.get("from"), "to": target,
              "holders": [], "error": None, "note": None, "version": installed_version}
    installed = sl._provisioned_backend(lib)
    replacing = installed != backend and sl.replacement_backend(installed) == backend
    if not replacing and (source != "release" or installed != backend or (_is_current(
            lib, backend, sl._provisioned_build(lib), target, pins)
            and not sl.moved_card(lib, backend))):
        clear_pending()
        status.update(state="current", note=f"the {installed or backend} runtime was left as "
                                            "it is (it is current or was changed since)")
        _write_status(status)
        return status

    found = stop_own_holders(lib, root, say=say, wait=wait)
    if found:
        status.update(state="waiting", holders=found,
                      why=(f"the {backend} runtime is in use by {describe_holders(found)}, "
                           "so it was not changed"),
                      note=(f"the {backend} runtime is in use, so it was not changed: "
                            + in_use_message(
                                found, f"start localm again (or run: {_manual_command(backend)})")))
        _write_status(status)
        return status
    if say:
        say(f"Replacing the {backend} runtime ({pending.get('from')} -> {target})...")

    snapshot = au.runtime_snapshot_dir(updater._backup_dir(create=True))
    try:
        au.snapshot_runtime(lib, snapshot)
    except OSError as e:
        clear_pending()
        status.update(state="failed", error=f"could not keep a copy of the current runtime: {e}",
                      note=(f"the {backend} runtime was not re-provisioned because a copy of "
                            f"the current one could not be kept ({e}); to update it: "
                            f"{_manual_command(backend)}"))
        _write_status(status)
        return status

    cmd = _command(root, backend)
    if env is None:
        env = updater._deps_env(root)
    run = runner or (lambda c: subprocess.run(c, cwd=str(root), env=env).returncode)
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    vc_absent = unusable = False
    try:
        rc = int(run(cmd))
        vc_absent = rc == VC_RUNTIME_ABSENT_EXIT
        unusable = rc == sl.BUILD_UNUSABLE_EXIT
        problem = None if rc == 0 or vc_absent else (
            f"the {target} build does not work on this machine" if unusable
            else f"setup-llama exited {rc}")
    except Exception as e:
        problem = f"could not run setup-llama: {e}"
    setup_finished = problem is None or unusable
    unsettled = _settle(root)
    if unsettled:
        problem = f"{problem or 'the replacement was interrupted'}; {unsettled}"
    now_backend, now_build = sl._provisioned_backend(lib), sl._provisioned_build(lib)
    if problem is None and now_backend != backend:
        problem = f"setup-llama installed the {now_backend} runtime instead of {backend}"
    if problem is None and not _is_current(lib, backend, now_build, target, pins,
                                           after=True):
        problem = f"setup-llama installed {now_build or 'an unrecorded build'}, not {target}"
    clear_pending()
    if problem is None:
        note = (f"re-provisioned the {backend} runtime: "
                f"{pending.get('from')} -> {now_build or target}")
        if vc_absent:
            note += ("; no model can load until the Microsoft Visual C++ Redistributable is "
                     "installed: run 'localm setup-llama', which offers to install it")
        status.update(state="updated", note=note)
        _write_status(status)
        return status
    held_by = holders(lib)
    if problem is not None and held_by:
        problem += f"; the runtime is in use by {describe_holders(held_by)}"
        status["holders"] = held_by
    restore_errors = au.restore_runtime(snapshot, lib)
    if not restore_errors:
        try:
            loads, why_not = _runtime_loads(lib, backend, sl)
        except sl.LoadTestNotRun as e:
            loads, why_not, setup_finished = True, str(e), False
        if loads:
            restored = sl._provisioned_build(lib)
            previous = restored or pending.get("from") or "build"
            recorded = False
            if setup_finished and restored:
                try:
                    _record_kept(lib, backend, previous, target, problem)
                    recorded = True
                except OSError as e:
                    from localm.debuglog import logger
                    logger.warning("update: could not record the kept %s runtime: %s",
                                   backend, e)
            outcome = (f"this release's {target} did not work here ({problem})" if setup_finished
                       else f"this release's {target} could not be installed ({problem})")
            retry = (f"It is tried again on the next start; to try it now: "
                     f"{_manual_command(backend)}" if restored and not recorded
                     else f"To try it again: {_manual_command(backend)}")
            status.update(state="kept", error=problem,
                          why=f"{outcome}; the previous {backend} runtime {previous} was kept",
                          note=f"kept the {backend} runtime {previous}: {outcome}. {retry}")
            _write_status(status)
            return status
        kept = f"the previous runtime was put back but does not load either ({why_not})"
    else:
        kept = "putting the previous runtime back FAILED: " + "; ".join(restore_errors)
    status.update(state="failed", error=problem + ("; " + "; ".join(restore_errors)
                                                   if restore_errors else ""),
                  why=f"the {backend} runtime was NOT updated to {target} ({problem}); {kept}",
                  note=(f"the {backend} runtime was NOT updated to {target} ({problem}); "
                        f"{kept}. To retry: {_manual_command(backend)}"))
    from localm.debuglog import logger
    logger.warning("update: runtime re-provision failed: %s", status["error"])
    _write_status(status)
    return status
