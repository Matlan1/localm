# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm's side of the steps of an update (``localm.update_mechanism.steps_update``):
what the new version prepares before anything changes, and what it records when the
update is done.
"""

from __future__ import annotations

import json
import os
import re
import textwrap
from pathlib import Path
from typing import Callable, Optional

from localm.debuglog import logger

Say = Callable[[str], None]


class PrepareFailed(Exception):
    """The update cannot be made; ``str()`` is the reason for the user."""


# ------------------------------------------------------------------ prepare

def prepare(root: Path, update_id: str, uv: str, *, say: Say) -> int:
    """Prepare the steps of the update *update_id* of the install at *root* to the tree
    this code is in, with the uv at *uv*, and write them to the update's folder
    (``steps_update.PREPARED``). Returns the exit status, 1 with ``refused`` in that
    file when the update cannot be made."""
    from localm.update_mechanism import disk, mover, packages, steps, steps_update
    work = mover.work_folder(root, update_id)
    try:
        prepared = _prepare(Path(root), update_id, uv, say)
    except (PrepareFailed, *steps.STEP_ERRORS) as e:
        disk.write_json(work / steps_update.PREPARED,
                        {"refused": str(e), "output": packages.printed(e)})
        return 1
    except Exception as e:
        import traceback
        traceback.print_exc()
        disk.write_json(work / steps_update.PREPARED,
                        {"refused": f"the new version could not prepare its parts: "
                                    f"{type(e).__name__}: {e}"})
        return 1
    disk.write_json(work / steps_update.PREPARED, prepared)
    return 0


def _prepare(root: Path, update_id: str, uv: str, say: Say) -> dict:
    from localm import updater, updater_components as uc
    from localm.update_mechanism import steps_update
    tree = Path(__file__).resolve().parents[2]
    out: dict = {"format": steps_update.FORMAT, "torch": [], "uv": None, "parts": [], "kept": [], "notes": []}
    plans = {p["name"]: p for p in uc.plan(tree, root, deep=True)}
    out["notes"] += uc.remarks(plans.values())
    runtime = _runtime_plan(tree, root)
    if runtime["note"] and not runtime["reprovision"]:
        out["notes"].append(runtime["note"])
    env = updater._deps_env(root)
    if plans["pytorch"]["update"]:
        out["torch"] = _prepare_torch(root, tree, update_id, uv, plans["pytorch"], env, say)
    if plans["uv"]["update"]:
        out["uv"] = _prepare_uv(root, tree, update_id, plans["uv"], say)
    if runtime["reprovision"]:
        part = _prepare_runtime(root, update_id, runtime, out, say)
        if part:
            out["parts"].append(part)
    for name in ("sdcpp", "koboldcpp"):
        if plans[name]["update"]:
            part = _prepare_folders(root, update_id, name, plans[name], out, say)
            if part:
                out["parts"].append(part)
    if plans["comfyui"]["update"]:
        part = _prepare_comfyui(root, update_id, plans["comfyui"], say)
        if part:
            out["parts"].append(part)
    note = _prepare_browser(root, update_id, say)
    if note:
        out["notes"].append(note)
    return out


def _runtime_plan(tree: Path, root: Path) -> dict:
    """``updater_runtime.plan`` of this update. The answer about the graphics cards
    counts only while the installed runtime finds no device itself."""
    from localm import setup_llama as sl, updater_runtime as ur
    from localm.setup_llama import card_family
    plan = ur.plan(tree, root, updating=True)
    if not (plan["reprovision"] and (plan.get("away") or plan.get("foreign"))):
        return plan
    installed = plan.get("replaces") or plan["backend"]
    if plan.get("away") or not card_family.lacks_kernels(installed):
        works, _why = ur._runtime_loads(ur.runtime_lib(root), installed, sl)
        if works:
            return ur.plan(tree, root, updating=True, finds_device=True)
    return plan


def other_runtime_note() -> str:
    """What the question of an update says when the update exchanges the runtime for the
    graphics card of this machine, else "". Can take seconds: the installed runtime is
    loaded once. Never raises."""
    from localm import card_fit, hwdetect, runtime_choice, updater
    try:
        root = updater.repo_root()
        if not _runtime_plan(root, root).get("card"):
            return ""
        det = hwdetect.detect()
        return (f"Your {card_fit._name(det, runtime_choice.main_vendor(det))} needs another runtime "
                "than the one installed. The update brings it along.")
    except Exception as e:  # noqa: BLE001 - the question is asked without it
        logger.warning("could not tell whether the update exchanges the runtime: %s", e)
        return ""


def _located(root: Path, folder: Path) -> str:
    from localm.update_mechanism import job
    return job.part_path(root, folder)


def _prepare_torch(root: Path, tree: Path, update_id: str, uv: str, plan: dict, env: dict,
                   say: Say) -> list:
    from localm import updater_components as uc
    from localm.update_mechanism import steps_packages
    future = steps_packages.Future(root, update_id, uv, env=env, say=say, tree=tree)
    return uc.fetch_pytorch(future, plan["items"], say)


def _prepare_uv(root: Path, tree: Path, update_id: str, plan: dict, say: Say) -> str:
    from localm import updater_components as uc
    from localm.update_mechanism import mover, steps
    folder = steps.Place(root, update_id).new(mover.UV)
    problem = uc.stage_uv(plan["target"], tree, folder, say)
    if problem:
        raise PrepareFailed(f"the uv {plan['target']} for localm could not be fetched: {problem}")
    return plan["target"]


def _prepare_runtime(root: Path, update_id: str, plan: dict, out: dict, say: Say) -> Optional[dict]:
    """Fetch and test the runtime of the new tree beside the installed one. None when it
    does not work here and the installed one works with the new tree: that one is kept."""
    from localm import hwdetect, setup_llama as sl, updater_runtime as ur
    from localm.setup_llama import card_family
    from localm.setup_llama.library_files import RUNTIME_SUBDIRS
    from localm.setup_llama.runtime_dir import _PRESERVED_TARGET_FILES
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    from localm.update_mechanism import job, steps
    live = Path(os.path.realpath(ur.runtime_lib(root)))
    folder, backend = live.parent, plan["backend"]
    if plan.get("away") and ur._runtime_loads(live, "cpu", sl)[0]:
        why, back = ur.NO_CARD, f"When the card is back: localm setup-llama --backend {backend} --force"
        kept = f"kept the {backend} runtime {plan['current']}: no graphics card it can use is in this PC now."
        if card_family._BACKEND_MAKER.get(backend) in hwdetect.detect().driverless:
            why, back = ur.NO_DRIVER, f"Once it has one: localm setup-llama --backend {backend} --force"
            kept = f"kept the {backend} runtime {plan['current']}: {ur.SYSTEM} has no working driver for its graphics card."
        out["notes"].append(
            f"{kept} {back}"
            if plan["away"] == backend else
            f"{kept} For the card that is here: localm setup-llama --backend {plan['away']} --force")
        out["kept"].append({"backend": backend, "kept": plan["current"] or "",
                            "target": plan["target"], "why": why})
        return None
    why = steps.unsettled(folder, wait_s=steps.SETTLE_WAIT_S)
    if why:
        raise PrepareFailed(f"the native runtime cannot be replaced now: {why}")
    steps.sweep(folder)
    job.own_part(root, update_id, folder)
    place = steps.Place(folder, update_id)
    staged = place.beside(f"{live.name}.{update_id[:8]}")
    say(f"Fetching the {backend} runtime {plan['target']}...")
    code, last = _run_localm(["setup-llama", "--backend", backend, "--into", str(staged),
                              "--yes"], say)
    part = {"kind": "runtime", "label": f"{backend} runtime", "root": _located(root, folder),
            "name": live.name, "beside": staged.name, "backend": backend,
            "from": plan["current"] or "", "to": plan["target"], "unproven": False,
            "keep": list(_PRESERVED_TARGET_FILES), "folders": sorted(RUNTIME_SUBDIRS)}
    if code == VC_RUNTIME_ABSENT_EXIT:
        out["notes"].append("no model can load until the Microsoft Visual C++ Redistributable "
                            "is installed: run 'localm setup-llama', which offers to install it")
        return {**part, "unproven": True}
    if code == 0:
        built = sl._provisioned_build(staged)
        if sl._provisioned_backend(staged) != backend or not ur._is_current(
                staged, backend, built, plan["target"], plan["pins"], after=True):
            raise PrepareFailed(f"setup-llama provided the {sl._provisioned_backend(staged)} "
                                f"runtime {built}, not {backend} {plan['target']}")
        if plan.get("foreign"):
            out["notes"].append(plan["note"])
        return part
    job.discard(folder, update_id)
    if code != sl.BUILD_UNUSABLE_EXIT:
        raise PrepareFailed(f"the {backend} runtime {plan['target']} could not be fetched: {last}")
    foreign = plan.get("foreign")
    loads, why_not = ur._runtime_loads(live, "cpu" if foreign else backend, sl)
    if not loads and (foreign or not plan.get("replaces")):
        raise PrepareFailed(f"the {backend} runtime {plan['target']} does not work here ({last}), "
                            f"and the installed one does not work with the new version "
                            f"({why_not})")
    out["notes"].append(f"kept the {plan['replaces'] if foreign else backend} runtime "
                        f"{plan['current']}: this release's {backend + ' ' if foreign else ''}"
                        f"{plan['target']} did not work here ({last})")
    out["kept"].append({"backend": plan["replaces"] if foreign else backend,
                        "kept": plan["current"] or "",
                        "target": foreign or plan["target"], "why": last})
    return None


def _run_localm(args: list, say: Say) -> tuple:
    from localm import selfcmd
    from localm.update_mechanism import steps_update
    return steps_update.run_child(selfcmd.argv(*args), cwd=os.getcwd(), env=os.environ, say=say)


def _cause(error: Exception) -> str:
    """What a person needs of the *error* of a test: which library is missing, not where it
    was looked for nor the command to install it again."""
    text = " ".join(str(error).split())
    inner = re.search(r"[\\/]staging \((.+)\)\. Reinstall it with ", text)
    return textwrap.shorten(inner[1].split("; ")[0] if inner else text, 250, placeholder=" ...").rstrip(".")


def _chosen(item: str) -> bool:
    """Whether the person set the engine of pictures or of video to the build *item*."""
    from localm.config import load_config
    config = load_config()
    return any(((config.get(kind) or {}).get("native") or {}).get("runtime") == item for kind in ("image", "video"))


def _prepare_folders(root: Path, update_id: str, name: str, plan: dict, out: dict,
                     say: Say) -> Optional[dict]:
    """Fetch and test each build of the sd.cpp or KoboldCpp runtime the update installs.
    One that does not work on this machine is left out, with a note. Raises
    :class:`PrepareFailed`, also for a runtime that has to be installed again first."""
    from localm.media.koboldcpp import runtime as kobold
    from localm.media.sdcpp import runtime as sdcpp
    from localm.update_mechanism import job, mover, steps
    runtime = sdcpp if name == "sdcpp" else kobold
    base = runtime.runtimes_root()
    from localm.media.runtime_files import settle_runtimes
    try:
        if settle_runtimes(base, PrepareFailed):
            raise PrepareFailed(
                f"files of the installed {plan['label']} are lost since an install of it was "
                f"interrupted. Install it again, then update: {_command(name, plan['items'][0])}")
        steps.sweep(base)
        job.own_part(root, update_id, base)
        into = steps.Place(base, update_id).new(mover.WHOLE)
        for item in plan["items"]:
            try:
                runtime.install(item, into=into, on_progress=say)
            except sdcpp.VcRuntimeMissingError:
                out["notes"].append(f"the {item} build of the {plan['label']} {plan['target']} needs the Microsoft "
                                    "Visual C++ Redistributable, which is not installed")
            except (sdcpp.LoadTestError, kobold.LoadTestError) as e:
                why = _cause(e)
                if runtime is sdcpp and not _chosen(item):
                    out["notes"].append(f"the {item} build of the {plan['label']} {plan['target']} does not work here "
                                        f"({why}); pictures and videos are made with another one")
                else:
                    out["notes"].append(f"the {item} build of the {plan['label']} {plan['target']} does not work here "
                                        f"({why})")
                if runtime is sdcpp:
                    mark = into / f"{plan['target']}-{item}"
                    mark.mkdir(exist_ok=True)
                    (mark / sdcpp.FAILED_MARKER).write_text(json.dumps(
                        {"tag": plan["target"], "backend": item, "reason": str(e),
                         "machine": sdcpp.machine_now()}),
                        encoding="utf-8")
    except (sdcpp.ProvisionError, kobold.ProvisionError) as e:
        raise PrepareFailed(f"the {plan['label']} {plan['target']} could not be fetched: {e}") from e
    if not steps.staged_files(into):
        job.discard(base, update_id)
        return None
    return {"kind": "folders", "label": plan["label"], "root": _located(root, base)}


def _command(name: str, item: str) -> str:
    """The command that installs the build *item* of the native media runtime *name*."""
    return (f"localm setup-sdcpp --backend {item} --force" if name == "sdcpp"
            else "localm setup-music --force")


def _prepare_comfyui(root: Path, update_id: str, plan: dict, say: Say) -> Optional[dict]:
    from localm.media import managed_comfy as mc
    from localm.media import managed_comfy_update as mcu
    from localm.update_mechanism import job, steps
    folder = mc.managed_comfy_paths().root
    waited: list = []

    def while_waiting() -> None:
        # An empty line is shown nowhere; it keeps this process from being ended
        # as silent (steps_update.run_child).
        say("" if waited else "Waiting for another ComfyUI update or removal to finish...")
        waited.append(True)

    # The update is stopped by ending this process (applier._end_preparing).
    acquired, busy = mc._acquire_update_lock("update", while_waiting)
    if not acquired:
        raise PrepareFailed(str(busy))
    try:
        why = mc.why_managed_comfy_is_unsettled(steps.SETTLE_WAIT_S)
        if why:
            raise PrepareFailed(f"the managed ComfyUI cannot be updated now: {why}")
        if waited:
            # The other job may have updated or removed ComfyUI.
            from localm import updater_components as uc
            if not uc.plan_comfy(Path(__file__).resolve().parents[2])["update"]:
                return None
        steps.sweep(folder)
        job.own_part(root, update_id, folder)
        prepared = mcu.prepare(steps.Place(folder, update_id), folder, repo=mcu.COMFYUI_REPO,
                               target=mcu.COMFYUI_PINNED_COMMIT, version=None, reinstall=True,
                               on_progress=say, say=say, keep_torch=True)
    except mcu.PrepareError as e:
        raise PrepareFailed(f"the managed ComfyUI could not be prepared: {e}") from e
    finally:
        mc._release_update_lock()
    return {"kind": "comfyui", "label": plan["label"], "root": _located(root, folder),
            "removed": prepared.removed, "packages": prepared.packages,
            "indexes": mcu.package_indexes()}


def _prepare_browser(root: Path, update_id: str, say: Say) -> str:
    """Fetch the browser the new version's Browser plugin drives, when the install at
    *root* has the one of its own version and uses it. Returns the note for the user when
    it could not be fetched: the update goes on without it."""
    import time
    from localm import updater_components, updater_handoff
    from localm.browser import provision
    from localm.config import load_config
    from localm.jobmanager import _terminate_process_tree
    from localm.update_mechanism import mover
    python = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        if (load_config().get("browser_engine") or "bundled") != "bundled" or not python.is_file():
            return ""
        site = updater_components.site_packages(root / ".venv")
        if site is None or "playwright" not in updater_components.dists(site):
            return ""   # without the browser plugin nothing asks for playwright
        begun = (mover.work_folder(root, update_id) / "applier").stat().st_ctime
        left = updater_handoff.CHECK_S - (time.time() - begun) - 120
        why = provision.bring_along(str(python), time_left=left, say=say, kill=_terminate_process_tree)
    except Exception as e:  # noqa: BLE001 - the update goes on without the browser
        logger.warning("could not prepare the browser of the new version", exc_info=True)
        why = f"{type(e).__name__}: {e}"
    return why and (f"The browser that belongs to the new version could not be downloaded: {why}. Download it with the "
                    "Download browser button in Settings > Server & network or on the Browser tab.")


# ------------------------------------------------------------------- record

def record(old: str, new: str, kept: list) -> list:
    """Record what the update from *old* to *new*, which is done, changed: that the
    install record of localm was kept, the installed runtime's files and build, the
    runtimes *kept* (``steps_update.Run.kept``). Returns one line per record that could not be written."""
    from localm import install_manifest, updater, updater_parts, updater_runtime as ur
    from localm import setup_llama as sl
    from localm.setup_llama.card_family import note_cards
    root = updater.repo_root()
    lib = ur.runtime_lib(root)
    problems: list = []

    def attempt(what: str, call: Callable[[], object]) -> None:
        try:
            call()
        except Exception as e:
            problems.append(f"{what}: {e}")

    attempt("the install record", lambda: updater_parts.note_kept_record(root, old, new))
    attempt("the record of the runtime's files", lambda: install_manifest.refresh_lib(lib))
    for entry in kept:
        attempt("the kept runtime", lambda e=entry: ur._record_kept(
            lib, e["backend"], e["kept"], e["target"], e["why"]))
    backend, build = sl._provisioned_backend(lib), sl._provisioned_build(lib)
    if backend:
        attempt("the record of the graphics cards",
                lambda: note_cards(lib, backend, chosen=False))
    if backend and build:
        attempt("the runtime history", lambda: sl._record_runtime_history(backend, build))
    return problems
