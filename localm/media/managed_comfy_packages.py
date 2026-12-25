# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Python packages an update of the managed ComfyUI installs, fetched before
anything of it changes.

pip's own dry run names what it would install; each package is then fetched, or built,
as a wheel, and pip installs these wheels into the staging folder of the update, which
``update_mechanism.packages`` moves in.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping, Optional

from localm import selfcmd
from localm.update_mechanism import shared

# Seconds one pip command may take.
_TIMEOUT_S = 7200
_INTEL_TRITON = "triton-xpu"


def _pip(python: Path, *args: str) -> list:
    return selfcmd.foreign_argv(str(python), "pip", args[0], "--disable-pip-version-check",
                                *args[1:])


class _Set:
    """The packages to install, by canonical name: ``(name, version, url, sha256)``."""

    def __init__(self) -> None:
        self.found: dict = {}

    def add(self, report: Path) -> None:
        data = json.loads(report.read_text(encoding="utf-8"))
        for item in data.get("install") or []:
            meta, info = item["metadata"], item.get("download_info") or {}
            hashes = (info.get("archive_info") or {}).get("hashes") or {}
            name = shared.updater_components._canon(meta["name"])
            self.found[name] = (meta["name"], meta["version"], info.get("url") or "",
                                hashes.get("sha256"))


def prepare(place, python: Path, requirements: Path, *, on_progress, say: Callable,
            run: Callable, keep_torch: bool = False) -> bool:
    """Stage what brings the managed venv of *python* to this machine's PyTorch
    (``managed_comfy_fresh.comfy_torch_spec``) and to *requirements*, for the update
    *place* (``update_mechanism.steps.Place``). Returns False when nothing has to be
    installed. *run* is ``managed_comfy_provision._run``, *keep_torch* as in
    :func:`torch_args`. Raises
    ``managed_comfy_update.PrepareError`` and OSError."""
    from localm.media.managed_comfy_provision import _tail
    from localm.media.managed_comfy_update import PrepareError
    from localm.update_mechanism import disk, mover, packages, steps, steps_packages
    work = Path(disk.short_path(place.path))
    wheels = work / steps_packages.PIP_WHEELS
    wheels.mkdir(exist_ok=True)
    site = shared.updater_components.site_packages(python.parent.parent)
    if site is None:
        raise PrepareError(f"{python.parent.parent} is not a Python environment")

    def pip(what: str, *args: str) -> None:
        ok, out = run(_pip(python, *args), on_progress=on_progress, timeout=_TIMEOUT_S)
        if not ok:
            raise PrepareError(f"{what} failed: {_tail(out)}")

    def report(name: str, what: str, *args: str) -> None:
        path = work / name
        pip(what, "install", "--dry-run", "--quiet", "--report", str(path), *args)
        try:
            wanted.add(path)
        except (ValueError, KeyError, TypeError, RecursionError) as e:
            raise PrepareError(f"{what} failed: what pip would install could not be read "
                               f"({e})") from e

    def fetch(what: str) -> None:
        new = [p for p in wanted.found.values() if p[2] and not p[2].startswith("file:")
               and p[0] not in fetched]
        if not new:
            return
        lines = [f"{name} @ {url}" + (f"#sha256={sha}" if sha else "")
                 for name, _version, url, sha in new]
        listing = work / "pip-fetch.txt"
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pip(what, "wheel", "--no-deps", "--wheel-dir", str(wheels), "-r", str(listing))
        fetched.update(p[0] for p in new)

    wanted, fetched = _Set(), set()
    torch = torch_args(site, keep=keep_torch)
    constraints: list = []
    if torch:
        say("Fetching the pinned PyTorch for the managed venv ...")
        report("pip-torch.json", "Installing the pinned PyTorch", *torch)
        fetch("Installing the pinned PyTorch")
        pins = work / "pip-torch.txt"
        pins.write_text("".join(f"{n}=={v}\n" for n, v, _u, _s in wanted.found.values()),
                        encoding="utf-8")
        constraints = ["-c", str(pins), "--find-links", str(wheels)]
    if requirements.is_file():
        say("Fetching what ComfyUI requires ...")
        report("pip-requirements.json", "Reinstalling ComfyUI requirements", *constraints, "-r",
               disk.short_path(requirements))
        fetch("Reinstalling ComfyUI requirements")
    if not wanted.found:
        return False
    listing = work / steps_packages.PIP_LIST
    listing.write_text("".join(f"{n}=={v}\n" for n, v, _u, _s in wanted.found.values()),
                       encoding="utf-8")
    try:
        steps.require_space(site, sum(_unpacked(w) for w in wheels.iterdir()),
                            "installing the packages ComfyUI requires")
        stage = packages.stage_folder(place.root, place.id, step=mover.VENV)
        if not disk.remove_tree(stage):
            raise PrepareError(f"{stage} cannot be emptied")
        short = place.beside(f".pip-{place.id[:8]}")
        short.mkdir()
        pip("Reinstalling ComfyUI requirements", "install", "--no-index", "--no-deps",
            "--ignore-installed", "--no-compile", "--no-input", "--find-links", str(wheels),
            "--prefix", disk.short_path(short), "-r", str(listing))
        disk.move(short, stage, disk.Wait())
        packages.note_staged(place.root, place.id, mover.VENV, wanted.found, leaving(
            shared.updater_components.dists(site), {n: p[1] for n, p in wanted.found.items()}))
    except mover.Refused as e:
        raise PrepareError(str(e)) from e
    disk.remove_tree(place.path / steps_packages.PIP_WHEELS)
    return True


def _unpacked(wheel: Path) -> int:
    import zipfile
    with zipfile.ZipFile(wheel) as z:
        return sum(i.file_size for i in z.infolist())


def leaving(installed: Mapping, coming: Mapping) -> list:
    """The names among the packages *installed* (``updater_components.dists``) that go
    when the packages *coming* (``{name: version}``) bring another PyTorch: with Intel's
    build of it Intel's build of Triton, whose module ``triton`` PyTorch takes for one that
    works with its device, and AMD's library package of another family of cards."""
    torch = coming.get("torch") or ""
    gone = _torch(installed).endswith("+xpu") and torch and not torch.endswith("+xpu")
    library = shared.updater_components._AMD_LIBRARIES
    amd = [n for n in installed.keys() - coming.keys() if n.startswith(library)]
    return ([_INTEL_TRITON] if gone and _INTEL_TRITON in installed.keys() - coming.keys() else []) + (
        amd if any(n.startswith(library) for n in coming) else [])


def torch_args(site: Path, *, keep: bool = False) -> Optional[list]:
    """The pip arguments that install the PyTorch this machine's managed ComfyUI uses,
    None when the packages in *site* are the exact versions it pins, or it pins none and
    they are not made for other cards (:func:`_unfit`), or with *keep* when they are or
    ``updater_components.keeps_intel_torch`` holds for the installed one."""
    from localm import hwdetect
    from localm.media import managed_comfy_fresh as fresh
    det = hwdetect.detect()
    args = fresh.comfy_torch_install_args(fresh.comfy_torch_spec(det))
    installed = shared.updater_components.dists(site)
    if keep and shared.updater_components.keeps_intel_torch(_torch(installed), args, det.vendors):
        return None
    if not keep and not any("==" in a for a in args) and _unfit(installed, det, args):
        stack = [n for n in hwdetect.TORCH_PIN_PACKAGES if n in installed]
        variant = fresh.comfy_torch_spec(det).variant
        exact = {r.partition("==")[0]: f"{r}+{variant}" for r in hwdetect.torch_release(variant) if "==" in r}
        return [exact.get(n) or f"{n}!={installed[n]['version']}" for n in stack] + args[args.index("--index-url"):]
    pinned = [r for r in shared.updater_components._requirements_in(args) if "==" in r]
    if not pinned or not (shared.updater_components.unsatisfied(pinned, installed)
                          or shared.updater_components.other_amd_family(pinned, site)):
        return None
    # AMD's builds for two card families have the same version.
    same = f"torch=={_torch(installed)}" in args
    return ["--force-reinstall", "--no-deps", *args] if same else args


def _of_another_maker(installed: Mapping, det) -> str:
    """The maker the PyTorch among *installed* was made for when it has no card here and
    the one for this machine is for the maker of a card that is, else ""."""
    from localm import hwdetect
    cards = hwdetect.separate_card_vendors(det)
    return hwdetect.torch_maker(_torch(installed), cards) if _maker_here(det) in cards else ""


def _maker_here(det) -> str:
    """The maker whose cards the PyTorch for this machine is made for, "" for none."""
    from localm.media import managed_comfy_fresh as fresh
    return {"cuda": "nvidia", "rocm": "amd", "xpu": "intel"}.get(
        fresh.comfy_torch_spec(det).variant, "")


def torch_to_set_up(root: Path, det, *, any_maker: bool) -> bool:
    """Whether :func:`torch_args` replaces the PyTorch of the managed ComfyUI at *root*.
    Without *any_maker* one that runs on a card of another maker in this machine stays."""
    from localm import hwdetect
    site = shared.updater_components.site_packages(root / "venv")
    installed = shared.updater_components.dists(site) if site else {}
    if "torch" not in installed or torch_args(site) is None:
        return False
    return any_maker or hwdetect.torch_maker(
        _torch(installed), [_maker_here(det)]) not in hwdetect.separate_card_vendors(det)


def _unfit(installed: Mapping, det, args: list) -> bool:
    """Whether the PyTorch among *installed* is for another maker's cards than the one of
    *args*, or a CUDA line without code for the card: the older one for a card that needs
    the newer, or the newer one for a card from before Turing."""
    from localm import hwdetect

    def line(text: str) -> int:
        return int(text[2:]) if text[2:].isdigit() and text.startswith("cu") else 0
    have, wanted = line(_torch(installed).partition("+")[2]), line(args[-1].rpartition("/")[2])
    return bool(_of_another_maker(installed, det)) or (
        0 < have and 0 < wanted and hwdetect.cuda_line_unfit(have, wanted))


def torch_of_another_maker(root: Path, det) -> str:
    """:func:`_of_another_maker` of the managed ComfyUI at *root*, "" without one."""
    site = shared.updater_components.site_packages(root / "venv")
    return _of_another_maker(shared.updater_components.dists(site), det) if site else ""


def _torch(installed: Mapping) -> str:
    return (installed.get("torch") or {}).get("version") or ""


def torch_version(root: Path) -> str:
    """The version of the PyTorch in the managed ComfyUI at *root*, "" without one."""
    site = shared.updater_components.site_packages(root / "venv")
    return _torch(shared.updater_components.dists(site)) if site else ""


def unfit_torch(root: Path) -> Optional[dict]:
    """``{"build", "card"}`` when the managed ComfyUI at *root*, at a version localm
    pins, holds a PyTorch made for Intel graphics while this PC's AMD card would get
    AMD's (``updater_components.keeps_intel_torch``), else None. Detects the hardware,
    which starts programs, only for such a PyTorch."""
    from localm import hwdetect
    from localm.media import managed_comfy_fresh as fresh
    from localm.media import source_archive
    build = torch_version(root)
    marker = shared.updater_components._read_json(root / fresh.MARKER_FILENAME) or {}
    if (not build.endswith("+xpu") or not marker.get("comfyui_version")
            or source_archive.tree_commit(root) is None):
        return None
    det = hwdetect.detect()
    args = fresh.comfy_torch_install_args(fresh.comfy_torch_spec(det))
    if not shared.updater_components.keeps_intel_torch(build, args, det.vendors):
        return None
    return {"build": build, "card": fresh.amd_card(det)}
