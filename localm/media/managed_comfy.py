# SPDX-License-Identifier: AGPL-3.0-or-later
"""
localm-managed ComfyUI: paths, install detection, coexistence routing.

STAGE S1 (scaffolding). This module knows WHERE a localm-owned ComfyUI would
live (under LOCALM_HOME), how to tell whether one is actually installed, and
which ComfyUI localm should target when it is. It provisions nothing: copying
the user's stack is S2, the fresh hardware-matched install is S3. Everything
here is inert until a managed instance exists on disk.

The single source of truth for "which ComfyUI does localm talk to" is
``resolve_comfy_target()``. The rule:

    target the MANAGED instance  IFF  comfy_target == "own"
                                  AND  a managed instance is actually installed
    otherwise                         the user's ComfyUI, exactly as today.

When nothing is set up, the user's ComfyUI is used, untouched. The user's
ComfyUI is NEVER modified.

Layout under LOCALM_HOME:
  <HOME>/comfyui/          the managed ComfyUI checkout + its own venv (S2/S3)
  <HOME>/comfyui-models/   the localm-managed models dir (extra_model_paths.yaml
                           also points ComfyUI at the user's existing models); it also
                           holds downloads for a ComfyUI of the user's own (comfy_own)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

# filelock picks its lock class by sys.platform at its first import.
import filelock  # noqa: F401

from localm import config as localm_config
from localm import models_folder
from localm import storekit
from localm.debuglog import logger

# Serializes remove_managed_comfy() callers WITHIN this process: a GUI retry
# after a timed-out request queues behind the abandoned first call's rmtree
# instead of starting a second one. Other localm processes (the CLI, the
# update/setup children the GUI spawns) are serialized by the mkdir lock at
# _update_lock_path(), which remove_managed_comfy takes inside this one.
# LOCK ORDER: _remove_lock (outer) -> the mkdir lock (inner).
# See test_remove_managed_comfy_lock_survives_an_abandoned_caller.
_remove_lock = threading.Lock()

# Directory names under LOCALM_HOME. Kept as constants so S2/S3 and the CLI all
# agree on the one layout.
_INSTALL_DIRNAME = "comfyui"
_MODELS_DIRNAME = models_folder.COMFY_MODELS

# The managed instance runs on its OWN loopback port, distinct from the ComfyUI
# default (8188), so localm's managed ComfyUI and a user's own ComfyUI can run at
# the same time. localm claims 8642-8741 for its own server; the managed ComfyUI
# sits just above the ComfyUI default, on 8189. S2/S3 launch it here.
MANAGED_COMFY_PORT = 8189
MANAGED_COMFY_API_URL = f"http://127.0.0.1:{MANAGED_COMFY_PORT}"

# Standard ComfyUI model-folder types written into extra_model_paths.yaml. Each
# maps to a same-named subfolder under the entry's base_path. This is the common
# core set; the generated file carries a header telling the user how to add more.
_MODEL_FOLDER_TYPES = (
    "checkpoints", "clip", "clip_vision", "configs", "controlnet",
    "diffusion_models", "embeddings", "loras", "style_models",
    "text_encoders", "unet", "upscale_models", "vae", "vae_approx",
)


# The ComfyUI model folder type a registered model of each localm model_type is
# listed under; an all-in-one checkpoint goes under "checkpoints" instead.
REGISTERED_TYPE_FOLDERS = {
    "diffusion-unet": "diffusion_models", "text-encoder": "text_encoders", "vae": "vae",
    "lora": "loras", "upscaler": "upscale_models", "controlnet": "controlnet",
    "textual-inversion": "embeddings",
}
REGISTERED_SECTION = "localm_registered"
_GENERATED_SECTIONS = ("localm_managed", "user_comfyui", "user_comfyui_beside", REGISTERED_SECTION)


@dataclass(frozen=True)
class ManagedComfyPaths:
    """Resolved on-disk locations for the managed ComfyUI. Pure paths - reading
    this NEVER creates anything (S1 must not materialize dirs on a normal call)."""
    root: Path                # <HOME>/comfyui  (checkout + venv)
    models_dir: Path          # <HOME>/comfyui-models
    main_py: Path             # <root>/main.py         (ComfyUI entry point)
    venv_python: Path         # the managed venv interpreter (platform-specific)
    extra_model_paths: Path   # <root>/extra_model_paths.yaml


def _venv_python_path(root: Path) -> Path:
    """The managed venv's interpreter path for this platform (not required to
    exist here). Mirrors comfy_client._venv_python's layout (venv/, not .venv)."""
    if os.name == "nt":
        return root / "venv" / "Scripts" / "python.exe"
    return root / "venv" / "bin" / "python"


def managed_comfy_paths() -> ManagedComfyPaths:
    """Where a localm-managed ComfyUI lives under the CURRENT LOCALM_HOME.

    Uses the lazy ``home_dir()``, not the import-frozen HOME_DIR, so it always
    tracks the configured data dir."""
    root = localm_config.home_dir() / _INSTALL_DIRNAME
    return ManagedComfyPaths(
        root=root,
        models_dir=localm_config.home_dir() / _MODELS_DIRNAME,
        main_py=root / "main.py",
        venv_python=_venv_python_path(root),
        extra_model_paths=root / "extra_model_paths.yaml",
    )


def rmtree_robust(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only files. A managed ComfyUI made
    by an older localm is a git checkout, and git marks its object store read-only - on Windows plain
    rmtree then raises PermissionError (WinError 5) and the delete half-fails. Both
    ``localm comfy remove`` and S2's rollback-on-failed-provision must be able to
    remove such a tree. Re-raises the underlying OSError when a file genuinely
    cannot be removed, so a failed delete is never reported as success. Files
    deeper than 260 characters are removed too."""
    from localm.media.source_archive import long_path

    def _onerror(func, p, _exc_info):
        # Clear the read-only bit and retry; let a genuine failure propagate.
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(str(long_path(path)), onerror=_onerror)


def is_managed_comfy_installed() -> bool:
    """True when a usable managed ComfyUI is actually present on disk AND the
    provisioning pipeline (S2/S3) actually finished.

    Requires the completion marker (S2/S3's ``MARKER_FILENAME``, written as the
    SECOND-TO-LAST step of provision_fresh()/provision_by_copy(), right before
    their own final self-check) IN ADDITION TO the ComfyUI entry point
    (``main.py``) and the managed venv interpreter existing.

    main.py and venv_python both exist after step 2 of a 7-8 step pipeline (the
    source fetch, then `python -m venv`), so on their own they report an instance
    ready while torch, ComfyUI's own requirements, custom nodes and localm's
    patches are still installing - and `localm comfy status`, the Settings page
    pill and Generate-button routing all read this function. The marker is
    written only once every earlier step has succeeded."""
    paths = managed_comfy_paths()
    why_managed_comfy_is_unsettled()
    try:
        if not (paths.main_py.is_file() and paths.venv_python.is_file()):
            return False
        from localm.media.managed_comfy_provision import MARKER_FILENAME
        return (paths.root / MARKER_FILENAME).is_file()
    except OSError:
        return False


def why_managed_comfy_is_unsettled(wait_s: float = 0.0) -> Optional[str]:
    """``steps.unsettled`` of the managed ComfyUI."""
    from localm.update_mechanism import steps
    return steps.unsettled(
        managed_comfy_paths().root, wait_s=wait_s,
        repair="Reinstall it: 'localm comfy remove' then 'localm comfy setup'")


def managed_comfy_remove_targets(with_models: bool = False) -> list:
    """The on-disk paths ``remove`` would delete: the managed ComfyUI checkout, and
    (only with ``with_models``) the managed models folder. Pure path checks, deletes
    nothing - the CLI uses this to show what a remove WILL do before confirming, and
    the GUI/route uses it (via ``remove_managed_comfy``) for the actual delete. The
    user's own ComfyUI (comfy_workdir) is never a target."""
    paths = managed_comfy_paths()
    targets = []
    if paths.root.exists():
        targets.append(paths.root)
    if with_models and paths.models_dir.exists():
        targets.append(paths.models_dir)
    return targets


# --------------------------------------------------------------------------- #
#  Single-flight across PROCESSES: one mutation of the managed checkout at a   #
#  time (update, remove).                                                      #
# --------------------------------------------------------------------------- #
# An atomic mkdir at a SIBLING path of the checkout, never inside it, so an
# update's source replace and a remove's rmtree never touch the lock
# protecting them. Held by update_managed_comfy (managed_comfy_update.py) and
# remove_managed_comfy below.
_LOCK_OWNER = "owner.json"
_held_lock = None


class ManagedComfyBusy(Exception):
    """Another localm process holds the managed-checkout lock. ``reason`` names
    the holder."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _update_lock_path() -> Path:
    """Where the managed-checkout lock lives: ``<root>.update.lock``, a sibling
    of the checkout."""
    root = managed_comfy_paths().root
    return root.parent / (root.name + ".update.lock")


def _lock_holder(lock: Path) -> tuple:
    """``(pid, op)`` recorded in the lock's owner file. ``pid`` is None when it
    cannot be read; ``op`` is "update" when absent."""
    try:
        data = json.loads((lock / _LOCK_OWNER).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None, "update"
    if not isinstance(data, dict):
        return None, "update"
    pid = data.get("pid")
    op = data.get("op")
    return (pid if isinstance(pid, int) else None,
            op if isinstance(op, str) and op else "update")


def _lock_holder_pid(lock: Path) -> Optional[int]:
    """The pid recorded in the lock, or None when it cannot be read."""
    return _lock_holder(lock)[0]


#: Seconds between two tries of a caller that waits for the managed-checkout lock.
_LOCK_RETRY_S = 2.0


def _acquire_update_lock(op: str = "update",
                         on_wait: Optional[Callable[[], None]] = None) -> tuple:
    """Take the managed-checkout lock for *op* ("update" or "remove"). Returns
    ``(True, "")`` or ``(False, <reason>)``. While another holds it: fails at
    once without *on_wait*; with it, waits until the lock is free, calling it
    before the first pause and before every further one. The wait has no time
    limit, so such a caller has to be one that can be ended.
    A lock that cannot be taken at all fails either way. The system drops the
    lock of a process that ends."""
    global _held_lock
    lock = _update_lock_path()
    while True:
        try:
            held = storekit.take_process_lock(lock, _lock_holder_pid)
        except OSError as e:
            return False, f"Could not take the ComfyUI {op} lock at {lock}: {e}"
        if held is not None:
            break
        if on_wait is None:
            return False, ("Another ComfyUI update or removal is already running. "
                           "Wait for it to finish, then try again.")
        on_wait()
        time.sleep(_LOCK_RETRY_S)
    _held_lock = held
    return True, ""


def _release_update_lock() -> None:
    """Drop the managed-checkout lock, when this process holds it."""
    global _held_lock
    if _held_lock is not None:
        _held_lock.release()
        _held_lock = None


def remove_managed_comfy(with_models: bool = False) -> tuple:
    """Delete the managed ComfyUI (and its models folder with ``with_models``) under
    the localm data dir. Returns ``(removed, failed)`` - the paths deleted and the
    ones that could NOT be removed with the reason, so a caller never reports
    success for a delete that failed. Both empty means nothing was installed (an
    honest no-op, not a success). The single source of truth for the removal that
    ``localm comfy remove`` and the GUI remove route share.

    Holds ``_remove_lock`` for the whole delete, so callers in this process
    (a GUI retry after a timed-out request, two GUI clicks) queue behind the
    running delete, and the mkdir lock at ``_update_lock_path()``, so other
    localm processes (the CLI, an in-flight ``localm comfy update`` child) are
    refused. Raises ``ManagedComfyBusy`` when that lock is held.
    LOCK ORDER: _remove_lock (outer) -> the mkdir lock (inner).
    See test_remove_refuses_while_another_process_holds_the_lock."""
    with _remove_lock:
        acquired, busy = _acquire_update_lock(op="remove")
        if not acquired:
            raise ManagedComfyBusy(busy)
        try:
            removed = []
            failed = []
            for t in managed_comfy_remove_targets(with_models):
                try:
                    rmtree_robust(t)
                    removed.append(t)
                except OSError as e:
                    failed.append(f"{t} ({e})")
            return removed, failed
        finally:
            _release_update_lock()


def managed_comfy_api_url() -> str:
    """The managed instance's base URL. No-op-safe: returns the fixed managed
    loopback URL without touching disk or config (callers gate on
    ``managed_comfy_active()`` / ``is_managed_comfy_installed()`` first)."""
    return MANAGED_COMFY_API_URL


def managed_comfy_workdir() -> str:
    """The working directory to launch/target the managed ComfyUI from (its
    checkout root). No-op-safe: a pure path string, creates nothing."""
    return str(managed_comfy_paths().root)


def managed_comfy_launch_cmd() -> str:
    """The command that starts the managed instance: its OWN venv interpreter
    running its OWN ``main.py``, on the managed port - never the user's
    ``comfy_launch_cmd``/auto-discovered launcher script, which only make sense
    for a user-provided ComfyUI. A fresh/copied managed install is a raw
    checkout with no bundled .bat/.sh launcher of its own. Quoted the same way a
    user's own launch command is expected to be (see ensure_comfy's shlex/cmd
    handling).

    Always passes ``--disable-metadata``, so the managed instance's SaveImage,
    SaveAudio and SaveVideo nodes embed no workflow/prompt metadata into the
    files they write (SaveWEBM ignores the flag and always embeds it). A
    user-provided ComfyUI is launched with the user's own command and may embed
    it; the media generators strip it from the fetched copy either way, and
    say so when the container is one they cannot strip.

    Names no GPU: the cards it may use are in its environment
    (``comfy_client.comfy_child_env``), and ``--default-device`` would show it every
    card again. Creates nothing on disk.
    """
    paths = managed_comfy_paths()
    cmd = (f'"{paths.venv_python}" "{paths.main_py}" '
           f'--listen 127.0.0.1 --port {MANAGED_COMFY_PORT} --disable-metadata')
    return cmd


def managed_comfy_active(cfg: Optional[dict] = None) -> bool:
    """True when media calls should target the MANAGED instance: the target is
    "own" AND an instance is installed. Either false -> the user's ComfyUI,
    exactly as today."""
    cfg = cfg if cfg is not None else localm_config.load_config()
    if cfg.get("comfy_target", "own") != "own":
        return False
    return is_managed_comfy_installed()


def legacy_comfy_value(key: str, full_config: dict) -> str:
    """A LEGACY GLOBAL comfy_* config value (``comfy_workdir``, ``comfy_launch_cmd``),
    suppressed to "" whenever the managed instance is active.

    Every media backend.py (image/music/video) falls back to these global keys
    to seed defaults for setups that pre-date per-plugin config, and
    ``comfy_client.ensure_comfy()``'s "an explicit caller workdir/launch_cmd
    always wins over managed routing" precedence cannot tell a deliberate
    override from a years-old global default. Honouring the legacy value here
    would pass it through as if it WERE a deliberate override, defeating
    managed-instance auto-routing for anyone who ever set
    comfy_workdir/comfy_launch_cmd.

    A per-plugin override (the caller's own ``comfy_blk.get(...)``) carries the
    identical ambiguity, so each backend.py suppresses its OWN per-plugin
    comfy_blk value too, gated on the same ``managed_comfy_active()`` check this
    function uses. "own" means own for the per-plugin field as well."""
    if managed_comfy_active(full_config):
        return ""
    return full_config.get(key, "") or ""


def managed_comfy_api_url_if_active(cfg: Optional[dict] = None) -> Optional[str]:
    """The managed api_url when managed routing is active, else None. This is the
    hook ``comfy_client.default_api_url()`` consults so that EVERY existing caller
    of default_api_url() targets the managed instance when active, without the
    launch/spawn path having to change."""
    return managed_comfy_api_url() if managed_comfy_active(cfg) else None


@dataclass(frozen=True)
class ComfyTarget:
    """Which ComfyUI localm targets: its URL, working dir, launch command (None
    when the caller should fall back to its own discovery, e.g. the user's own
    install), and whether it is the managed instance (True) or the user's own
    (False)."""
    api_url: str
    workdir: Optional[str]
    launch_cmd: Optional[str]
    managed: bool


def plugin_comfy_blocks(cfg: dict, plugin: Optional[str] = None) -> dict[str, dict]:
    """``{media plugin: its comfy settings}`` as they count in *cfg*
    (``media_config.resolve_config``), for *plugin* alone or for every media plugin."""
    from localm.plugins.media_config import MEDIA_PLUGINS, resolve_config
    out = {}
    for name in (plugin,) if plugin else MEDIA_PLUGINS:
        block = resolve_config(name, cfg)[0].get("comfy")
        out[name] = block if isinstance(block, dict) else {}
    return out


def resolve_comfy_target(cfg: Optional[dict] = None,
                         plugin: Optional[str] = None) -> ComfyTarget:
    """THE single coexistence resolver. Returns the managed instance's (api_url,
    workdir, launch_cmd) when managed routing is active, else the user's ComfyUI
    exactly as today: the same api_url ``default_api_url()`` yields, the
    ``comfy_workdir`` config value, and no launch_cmd (the caller resolves or
    discovers its own).

    *plugin* ("image"/"music"/"video"), when given, resolves THAT plugin's own
    ``comfy.workdir`` (via ``media_config.resolve_config``, honouring
    "use config from") ahead of the legacy global ``comfy_workdir`` for the
    non-managed branch, which is what the plugin's own launch path uses. Omit it
    when there is no plugin context (e.g. the CLI's generic status command); that
    caller still gets a correct answer whenever the global key or the managed
    instance covers it.

    Media modules can call this to get the URL, workdir, AND launch command at
    once; the URL alone also flows automatically through ``default_api_url()``
    (which consults ``managed_comfy_api_url_if_active``)."""
    cfg = cfg if cfg is not None else localm_config.load_config()
    if managed_comfy_active(cfg):
        return ComfyTarget(api_url=managed_comfy_api_url(),
                           workdir=managed_comfy_workdir(),
                           launch_cmd=managed_comfy_launch_cmd(), managed=True)
    # User's ComfyUI. Imported here, not at module load: comfy_client imports
    # this module lazily too, so a top-level import would be circular.
    from localm.media.comfy_client import default_api_url
    workdir = cfg.get("comfy_workdir")
    if plugin:
        workdir = plugin_comfy_blocks(cfg, plugin)[plugin].get("workdir") or workdir
    return ComfyTarget(api_url=default_api_url(),
                       workdir=workdir, launch_cmd=None,
                       managed=False)


def comfy_models_dest_dir(subfolder: str, cfg: Optional[dict] = None,
                          plugin: Optional[str] = None) -> Optional[Path]:
    """Where a downloaded *subfolder* model for the ComfyUI in use
    (``resolve_comfy_target()``) goes.

    Managed -> ``<LOCALM_HOME>/comfyui-models/<subfolder>``. External with a
    configured workdir (per-plugin when *plugin* is given, else the legacy
    global ``comfy_workdir``) -> ``<folder with main.py>/models/<subfolder>``, or the
    managed one's folder unless ``comfy_downloads`` is ``comfyui``. External with no workdir
    configured anywhere -> None: there is no known-safe filesystem location to
    write into, and the caller must say so plainly rather than guessing."""
    from localm.media import comfy_own
    cfg = cfg if cfg is not None else localm_config.load_config()
    target = resolve_comfy_target(cfg, plugin=plugin)
    if target.managed or (target.workdir and comfy_own.choice(cfg) != comfy_own.SAVE_THERE):
        return managed_comfy_paths().models_dir / subfolder
    if target.workdir:
        return comfy_own.comfy_folder(target.workdir) / "models" / subfolder
    return None


# --------------------------------------------------------------------------- #
#  extra_model_paths.yaml generator                                           #
#                                                                             #
#  ComfyUI-native model sharing: point the managed ComfyUI at the user's      #
#  existing models dir (no copy, no symlink, no re-download) AND the           #
#  localm-managed models dir. This just WRITES the file; S2/S3 invoke it as    #
#  part of an install. Written by hand, with no PyYAML dependency in shipped   #
#  code.                                                                       #
# --------------------------------------------------------------------------- #

def models_dir_entry(base: Path) -> dict:
    """The extra_model_paths entry for a folder *base* laid out like ComfyUI's ``models``."""
    return {"base_path": str(base), **{t: t for t in _MODEL_FOLDER_TYPES}}


def build_extra_model_paths_config(cfg: Optional[dict] = None) -> dict:
    """The extra_model_paths structure as a plain dict: one entry per model
    source, each ``{base_path, <type>: <subdir>, ...}``.

    Always includes the localm-managed models dir. When ``comfy_workdir`` is
    known, also includes the user's existing ComfyUI models dir
    (``models`` in its folder with ``main.py``) and the ``models`` folder in
    ``comfy_workdir`` itself when that is another (``comfy_own.model_folders``), so the
    managed ComfyUI sees the user's models with zero copying. Structured so the user can hand-add more entries."""
    cfg = cfg if cfg is not None else localm_config.load_config()
    from localm.media.comfy_own import model_folders
    paths = managed_comfy_paths()
    config: dict = {"localm_managed": models_dir_entry(paths.models_dir)}

    workdir = cfg.get("comfy_workdir")
    if workdir:
        for name, folder in zip(("user_comfyui", "user_comfyui_beside"), model_folders(workdir), strict=False):
            config[name] = models_dir_entry(folder)
    registered = registered_model_folders()
    if registered:
        config[REGISTERED_SECTION] = registered
    return config


# ComfyUI's older names of two folder types; both names list the same files.
_SAME_TYPE = {"unet": "diffusion_models", "clip": "text_encoders"}


def listed_in_models_dir(folder_type: str, folder, inside: bool = False) -> bool:
    """Whether *folder* is the one of ``comfyui-models`` that its entry already names for
    *folder_type*, or, with *inside*, lies in it."""
    try:
        parts: tuple[str, ...] = Path(os.path.normcase(os.path.abspath(folder))).relative_to(
            os.path.normcase(os.path.abspath(managed_comfy_paths().models_dir))).parts
    except ValueError:
        return False
    if not parts or parts[0] not in _MODEL_FOLDER_TYPES or (len(parts) > 1 and not inside):
        return False
    return _SAME_TYPE.get(parts[0], parts[0]) == _SAME_TYPE.get(folder_type, folder_type)


def registered_model_folders(reg: Optional[dict] = None) -> dict:
    """``{ComfyUI folder type: [folder, ...]}``: the folders of the models
    registered with localm that a ComfyUI loader can use, each under the type
    of ``REGISTERED_TYPE_FOLDERS`` (an all-in-one checkpoint under
    ``checkpoints``), sorted, without repeats. Read in place, never copied. A
    registered folder (a diffusers or Hugging Face model), a GGUF chat-model
    LoRA, a file that is gone, a network or device path and a folder that the entry
    of ``comfyui-models`` names (``listed_in_models_dir``) are left out; a
    path with a line break or surrounding blanks cannot be written to the file
    and is left out with a warning. Never raises."""
    from localm.media.sdcpp import families
    from localm.pathsafe import is_unc_or_device_path
    if reg is None:
        from localm.config import load_registry
        try:
            reg = load_registry()
        except Exception as e:  # noqa: BLE001
            logger.warning("managed ComfyUI: the model registry could not be read (%s); "
                           "registered models are not listed for ComfyUI", e)
            return {}
    out: dict = {}
    for entry in reg.values():
        if not isinstance(entry, dict):
            continue
        folder_type = REGISTERED_TYPE_FOLDERS.get(str(entry.get("model_type")))
        raw = entry.get("path")
        if folder_type is None or not isinstance(raw, str) or not raw:
            continue
        if is_unc_or_device_path(raw):
            continue
        path = Path(raw)
        if entry.get("model_type") == "lora" and path.suffix.lower() == ".gguf":
            continue
        try:
            if not path.is_file():
                continue
        except OSError:
            continue
        folder = str(path.parent)
        if folder != folder.strip() or "\n" in folder or "\r" in folder:
            logger.warning("managed ComfyUI: the folder of %s cannot be written to "
                           "extra_model_paths.yaml; ComfyUI will not list it", path.name)
            continue
        if folder_type == "diffusion_models" and families.inspect_file(path).kind == "checkpoint":
            folder_type = "checkpoints"
        if not listed_in_models_dir(folder_type, folder):
            out.setdefault(folder_type, set()).add(folder)
    return {k: sorted(v) for k, v in sorted(out.items())}


def _hand_added_sections(text: str) -> list[str]:
    """The top-level sections of a managed extra_model_paths.yaml *text* that
    localm did not write (every name but the generated ones and
    ``user_extra_*``), as their lines in order. Comment lines at the left
    margin are not kept."""
    out: list[str] = []
    keep = False
    for line in text.splitlines():
        if not line.strip():
            if keep:
                out.append("")
            continue
        if line[0] not in " \t":
            if line.startswith("#"):
                continue
            m = _USER_SECTION_RE.match(line)
            name = m.group(1) if m else None
            keep = (name is not None and name not in _GENERATED_SECTIONS
                    and not name.startswith(_USER_SECTION_PREFIX))
        if keep:
            out.append(line)
    while out and not out[-1]:
        out.pop()
    return out


_USER_SECTION_RE = re.compile(r"^([A-Za-z0-9_.\-]+):\s*(?:#.*)?$")
_USER_BASE_PATH_RE = re.compile(r"^(\s+)base_path:\s*(.*?)\s*$")
_USER_CHILD_KEY_RE = re.compile(r"^(\s+)([A-Za-z0-9_.\-]+):")
_USER_SECTION_PREFIX = "user_extra_"


def _plain_yaml_scalar(raw: str) -> Optional[str]:
    """The value of a one-line YAML scalar (plain, single- or double-quoted
    without escapes), or None for anything else (a block scalar, a flow
    collection, an escape sequence)."""
    raw = re.split(r"\s#", raw, maxsplit=1)[0].strip()
    if not raw or raw[0] in "|>[{&*!":
        return None
    if raw[0] == "'" and raw.endswith("'") and len(raw) > 1:
        return raw[1:-1].replace("''", "'")
    if raw[0] == '"' and raw.endswith('"') and len(raw) > 1:
        inner = raw[1:-1]
        return None if "\\" in inner else inner
    if raw[0] in "'\"":
        return None
    return raw


def user_extra_model_paths_sections(workdir: Path,
                                    problems: Optional[list] = None) -> list[str]:
    """The sections of ``<workdir>/extra_model_paths.yaml`` (the user's own
    ComfyUI model locations, e.g. StabilityMatrix's shared models folder) as
    lines for the managed ComfyUI's file, or ``[]`` when there is none or it
    cannot be copied faithfully (then a warning is logged and the reason, a
    sentence naming the file, is appended to *problems* when given).

    Each top-level section is renamed ``user_extra_<name>`` and carries an
    absolute ``base_path``: a relative one (after expanding ``~`` and environment
    variables) is joined to *workdir*, and a section without one gets *workdir*,
    which is where ComfyUI resolves that section's relative paths from. Absolute
    paths stay as they are. ``custom_nodes`` entries are left out: custom nodes
    reach the managed ComfyUI only through the setup's own copy step."""
    src = Path(workdir) / "extra_model_paths.yaml"
    try:
        text = src.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return []
    except (OSError, UnicodeDecodeError) as e:
        logger.warning("managed ComfyUI: could not read %s (%s); its model "
                       "locations are not shared", src, e)
        if problems is not None:
            problems.append(f"{src} could not be read ({e})")
        return []

    def _skip(reason: str) -> list[str]:
        logger.warning("managed ComfyUI: %s in %s; its model locations are not "
                       "shared with localm's ComfyUI", reason, src)
        if problems is not None:
            problems.append(f"{src} has {reason}, which localm cannot copy")
        return []

    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if line.startswith("\t") or "\t" in line[:len(line) - len(line.lstrip())]:
            return _skip("tab indentation")
        m = _USER_SECTION_RE.match(line)
        if not m:
            return _skip(f"an unsupported top-level line ({line.strip()[:40]!r})")
        body: list[str] = []
        i += 1
        while i < len(lines) and (not lines[i].strip() or lines[i][0] in " #"):
            body.append(lines[i])
            i += 1
        children = [b for b in body if b.strip() and not b.lstrip().startswith("#")]
        indent = (children[0][:len(children[0]) - len(children[0].lstrip())]
                  if children else "  ")
        base = None
        kept: list[str] = []
        dropping = False
        for j, b in enumerate(body):
            if b.startswith(indent) and b[len(indent):len(indent) + 1] in ("'", '"'):
                return _skip("a quoted key")
            ck = _USER_CHILD_KEY_RE.match(b)
            if ck and ck.group(1) == indent:
                dropping = ck.group(2) == "custom_nodes"
            elif b.strip() and not b.startswith(indent + " ") and not b.lstrip().startswith("#"):
                dropping = False
            if dropping:
                continue
            bm = _USER_BASE_PATH_RE.match(b)
            if bm and bm.group(1) == indent:
                value = _plain_yaml_scalar(bm.group(2))
                nxt = next((n for n in body[j + 1:]
                            if n.strip() and not n.lstrip().startswith("#")), "")
                if value is None or nxt.startswith(indent + " "):
                    return _skip("a base_path that is not a one-line value")
                base = value
                continue
            kept.append(b)
        if base is None:
            resolved = str(Path(workdir))
        else:
            expanded = os.path.expandvars(os.path.expanduser(base))
            resolved = expanded if os.path.isabs(expanded) else str(Path(workdir) / expanded)
        out.append(f"{_USER_SECTION_PREFIX}{m.group(1)}:")
        out.append(f"{indent}base_path: {_yaml_squote(resolved)}")
        out.extend(kept)
        out.append("")
    return out


def _yaml_squote(s: str) -> str:
    """Single-quote a YAML scalar (backslash is LITERAL inside single quotes, so
    Windows paths survive; an embedded single quote is doubled per the spec)."""
    return "'" + s.replace("'", "''") + "'"


def section_yaml(config: dict) -> list[str]:
    """The sections of *config* (``build_extra_model_paths_config``) as YAML lines, an
    empty line after each."""
    lines: list[str] = []
    for name, entry in config.items():
        lines.append(f"{name}:")
        if "base_path" in entry:
            lines.append(f"  base_path: {_yaml_squote(str(entry['base_path']))}")
        for key, val in entry.items():
            if key == "base_path":
                continue
            if isinstance(val, list):
                lines.append(f"  {key}: |-")
                lines.extend(f"    {item}" for item in val)
            else:
                lines.append(f"  {key}: {_yaml_squote(str(val))}")
        lines.append("")
    return lines


def render_extra_model_paths(cfg: Optional[dict] = None,
                             problems: Optional[list] = None,
                             previous: Optional[str] = None) -> str:
    """Render the extra_model_paths.yaml TEXT from build_extra_model_paths_config.
    Hand-rolled (no PyYAML): two levels of mapping, string scalars quoted, a
    list of folders as a literal block (one absolute path per line, as ComfyUI
    splits it). Why the user's own extra_model_paths.yaml was not copied is
    appended to *problems* when given (``user_extra_model_paths_sections``).
    The sections of *previous* (the file as it was) that localm did not write
    are carried over unchanged."""
    config = build_extra_model_paths_config(cfg)
    lines = [
        "# extra_model_paths.yaml - written by localm (managed ComfyUI, stage S1).",
        "# Tells this ComfyUI where to find models WITHOUT copying them:",
        "#   localm_managed = localm's own managed models dir",
        "#   user_comfyui   = your existing ComfyUI's models (when localm knows it)",
        "#   user_comfyui_beside = the models folder beside your ComfyUI's folder, if there is one",
        f"#   {REGISTERED_SECTION} = the folders of the models registered with localm",
        "#   user_extra_<name> = the model locations in your ComfyUI's own extra_model_paths.yaml",
        "# Rewritten before localm starts this ComfyUI. A section of your own is kept.",
        "",
        *section_yaml(config),
    ]
    workdir = (cfg if cfg is not None else localm_config.load_config()).get("comfy_workdir")
    if workdir:
        from localm.media.comfy_own import comfy_folder
        copied = user_extra_model_paths_sections(comfy_folder(workdir), problems)
        if copied:
            lines.append("# Copied from your ComfyUI's own extra_model_paths.yaml:")
            lines.extend(copied)
    own = _hand_added_sections(previous) if previous else []
    if own:
        lines.append("")
        lines.append("# Your own sections:")
        lines.extend(own)
    return "\n".join(lines)


def write_extra_model_paths(cfg: Optional[dict] = None,
                            problems: Optional[list] = None) -> Path:
    """Write extra_model_paths.yaml into the managed ComfyUI dir and return its
    path. The install dir must already exist (S2/S3 create it); this writer only
    drops the file in. Rewrites what localm generates and keeps the sections of
    the previous file localm did not write; the file is replaced in one step.
    Raises ``OSError`` or ``UnicodeDecodeError`` (and leaves the file as it is)
    when the previous file cannot be read. *problems*: see
    ``render_extra_model_paths``."""
    from localm.storekit import atomic_write
    paths = managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    target = paths.extra_model_paths
    try:
        previous = target.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        previous = None
    atomic_write(target, render_extra_model_paths(cfg, problems, previous))
    return target


def _section_lines(text: str, name: str) -> list[str]:
    """The lines of the top-level section *name* of an extra_model_paths.yaml
    *text*, header included; empty when it has none."""
    out: list[str] = []
    inside = False
    for line in text.splitlines():
        if line and line[0] not in " \t#":
            inside = line.split(":", 1)[0] == name
        if inside and line.strip():
            out.append(line)
    return out


def registered_folders_in_file() -> list[str]:
    """The registered-model section of the managed ComfyUI's
    extra_model_paths.yaml as it is on disk, as lines; empty when the file or
    the section is missing or cannot be read. Never raises."""
    try:
        text = managed_comfy_paths().extra_model_paths.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return []
    return _section_lines(text, REGISTERED_SECTION)


def folders_beside_models_dir(section: list[str]) -> set[tuple[str, str]]:
    """``(ComfyUI folder type, folder)`` of a registered-model *section*
    (``registered_folders_in_file``) without the folders in ``comfyui-models`` whose
    files its own entry lists."""
    out: set[tuple[str, str]] = set()
    kind = ""
    for line in section[1:]:
        if not line.startswith("    "):
            kind = line.strip().split(":", 1)[0]
        elif not listed_in_models_dir(kind, line.strip(), inside=True):
            out.add((kind, line.strip()))
    return out


def refresh_extra_model_paths(cfg: Optional[dict] = None) -> tuple[bool, list]:
    """Rewrite the managed ComfyUI's extra_model_paths.yaml when what localm
    generates (the registered model folders included) differs from the file:
    ``(folders_changed, problems)``, *folders_changed* True when the folders of
    the registered models differ from the ones the file listed. A file that
    cannot be read or written is left as it is, with a warning logged and the
    reason in *problems*. Never raises."""
    problems: list = []
    paths = managed_comfy_paths()
    target = paths.extra_model_paths
    try:
        try:
            previous = target.read_text(encoding="utf-8-sig")
        except FileNotFoundError:
            previous = None
        wanted = render_extra_model_paths(cfg, problems, previous)
        if previous == wanted:
            return False, problems
        write_extra_model_paths(cfg, [])
        return (_section_lines(previous or "", REGISTERED_SECTION)
                != _section_lines(wanted, REGISTERED_SECTION)), problems
    except (OSError, UnicodeDecodeError) as e:
        logger.warning("managed ComfyUI: %s could not be updated (%s)", target, e)
        problems.append(f"{target.name} could not be updated ({e})")
        return False, problems
