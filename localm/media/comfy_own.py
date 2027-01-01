# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ComfyUI of the person's own (``comfy_workdir`` or a media plugin's
``workdir``) and the models localm downloads for it.

The setting ``comfy_downloads`` says where those go:

* ``localm`` (default): ``<data>/comfyui-models/<type>``. A ComfyUI localm starts is told
  about that folder with ``--extra-model-paths-config <data>/localm_model_paths.yaml``.
* ``link``: the same folder, and a link in that ComfyUI (:mod:`localm.comfy_link`)
  loads the same file at every start.
* ``comfyui``: ``<that ComfyUI>/models/<type>``.

Before a download that this ComfyUI would not find (``place_question``) localm asks
where it goes.

localm's managed ComfyUI (``managed_comfy``) is not touched by any of it."""

from __future__ import annotations

import logging
import os
import re
import shlex
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from localm.comfy_link import (link_owner, read_state, remove_link, same_folder, same_path, write_link,
                               write_state)
from localm.models_folder import COMFY_MODELS, COMFY_OWN_FILE, COMFY_PATHS_FILE
from localm.storekit import atomic_write, replace_file, store_lock

logger = logging.getLogger("localm")

SETTING = "comfy_downloads"
KEEP, LINK, SAVE_THERE = "localm", "link", "comfyui"

# Taken before the store lock, which refuses a second thread of the same process.
_lock = threading.Lock()


def choice(cfg: dict) -> str:
    """The value of ``comfy_downloads`` in *cfg*, ``localm`` for anything unknown."""
    value = cfg.get(SETTING)
    return value if value in (SAVE_THERE, LINK) else KEEP


# --------------------------------------------------------------------------- #
#  Which ComfyUI, and what was downloaded for it                               #
# --------------------------------------------------------------------------- #

def comfy_folder(workdir) -> Path:
    """The folder with ``main.py`` of the ComfyUI at *workdir*: *workdir* itself, or
    its ``ComfyUI`` subfolder (the portable package). *workdir* when neither has one.
    A network path is not looked into."""
    from localm.pathsafe import is_unc_or_device_path
    base = Path(workdir)
    if not is_unc_or_device_path(str(workdir)) and not (base / "main.py").is_file() \
            and (base / "ComfyUI" / "main.py").is_file():
        return base / "ComfyUI"
    return base


def model_folders(workdir) -> list[Path]:
    """The folders with models of the ComfyUI at *workdir*: ``models`` beside its
    ``main.py``, and the one in *workdir* itself when that is another and is there."""
    first, beside = comfy_folder(workdir) / "models", Path(workdir) / "models"
    return [first] if beside == first or not os.path.isdir(beside) else [first, beside]


def _workdirs(cfg: dict) -> list[str]:
    """Every ComfyUI folder that *cfg* names, as it is written there, each once."""
    from localm.media.managed_comfy import plugin_comfy_blocks
    return list(dict.fromkeys(str(workdir) for workdir in (
        cfg.get("comfy_workdir"), *(block.get("workdir") for block in plugin_comfy_blocks(cfg).values()))
        if workdir))


def own_folders(cfg: dict) -> list[str]:
    """The folder (``comfy_folder``) of every ComfyUI of the person's own that *cfg*
    names, each once. One on a network path is left out."""
    from localm.media.managed_comfy import managed_comfy_paths
    from localm.pathsafe import is_unc_or_device_path
    out: list[str] = []
    for workdir in _workdirs(cfg):
        if not is_unc_or_device_path(workdir):
            folder = str(comfy_folder(workdir))
            if not _among(folder, [str(managed_comfy_paths().root), *out]):
                out.append(folder)
    return out


def own_comfys(cfg: dict) -> list[dict]:
    """``[{"folder", "plugins", "can_be_told", "elsewhere"}]``: each ComfyUI folder of the
    person's own that *cfg* names, as it is written there, with the media plugins that use it,
    whether every start of it can be given localm's folder (``_can_be_told``) and whether it
    runs on another computer (``_local_address``); a folder used both ways stands there
    twice. Empty while localm's own ComfyUI is in use."""
    out: list[dict] = []
    for plugin, workdir, command, url in _starts(cfg):
        elsewhere = not _local_address(url)
        same = next((own for own in out if same_path(own["folder"], workdir)
                     and own["elsewhere"] is elsewhere), None)
        if same is None:
            out.append(same := {"folder": workdir, "plugins": [], "can_be_told": True, "elsewhere": elsewhere})
        same["plugins"].append(plugin)
        same["can_be_told"] = same["can_be_told"] and _can_be_told(workdir, command, url)
    return out


def _starts(cfg: dict) -> list[tuple[str, str, str, str]]:
    """``(media plugin, ComfyUI folder, start command, address)`` for each media plugin that
    uses a ComfyUI of the person's own, as *cfg* sets them: "" for a start command to be
    found in the folder and for the usual address. Empty while localm's own is in use."""
    from localm.media.managed_comfy import (managed_comfy_active, managed_comfy_paths,
                                            plugin_comfy_blocks)
    if managed_comfy_active(cfg):
        return []
    out = []
    for plugin, block in plugin_comfy_blocks(cfg).items():
        folder, command, url = _start(cfg, block)
        if folder and not same_path(folder, managed_comfy_paths().root):
            out.append((plugin, folder, command, url))
    return out


def _start(cfg: dict, block: dict) -> tuple[str, str, str]:
    """``(ComfyUI folder, start command, address)`` of a media plugin with the comfy
    settings *block*, each the shared one of *cfg* where *block* has none."""
    folder, command, url = (str(block.get(key) or cfg.get(f"comfy_{key}") or "")
                            for key in ("workdir", "launch_cmd", "api_url"))
    return folder, command, url


def _start_of(cfg: dict, plugin: Optional[str]) -> tuple[str, str, str]:
    """``_start`` of *plugin*, the shared settings alone without one."""
    from localm.media.managed_comfy import plugin_comfy_blocks
    return _start(cfg, plugin_comfy_blocks(cfg, plugin)[plugin] if plugin else {})


def _among(path: str, paths: list[str]) -> bool:
    return any(same_folder(path, p) for p in paths)


def note_download(path) -> None:
    """Remember the file *path*, just downloaded for the ComfyUI in use, when that is one
    of the person's own and the file lies in ``comfyui-models``. A note that cannot be
    written is logged. Never raises."""
    from localm.config import home_dir
    from localm.media.managed_comfy import managed_comfy_active
    home = home_dir()
    if managed_comfy_active() or home / COMFY_MODELS not in Path(path).parents:
        return
    _note("downloads", Path(path).relative_to(home / COMFY_MODELS).as_posix())


def note_start(workdir) -> None:
    """Remember that localm has started the ComfyUI at *workdir* with the paths file
    (``with_paths_file``). A note that cannot be written is logged. Never raises."""
    _note("started", str(comfy_folder(workdir)))


def _note(kind: str, name: str) -> None:
    """Add *name* to the list *kind* of ``comfy_link.read_state``, once."""
    from localm.config import home_dir
    home = home_dir()
    try:
        with _lock, store_lock(home / COMFY_OWN_FILE):
            state = read_state(home)
            if name not in state[kind]:
                state[kind].append(name)
                write_state(home, state)
    except (OSError, TimeoutError) as e:
        logger.warning("could not note %s (%s) for your own ComfyUI: %s", name, kind, e)


def own_downloads() -> list[str]:
    """The files in ``comfyui-models`` that were downloaded for a ComfyUI of the person's
    own and are still there, relative to that folder."""
    from localm.config import home_dir
    base = home_dir() / COMFY_MODELS
    return [name for name in read_state(home_dir())["downloads"] if (base / name).is_file()]


# --------------------------------------------------------------------------- #
#  The paths file                                                              #
# --------------------------------------------------------------------------- #

def _below(path: str, folder: str) -> bool:
    here, top = (os.path.normcase(os.path.abspath(p)) + os.sep for p in (path, folder))
    return here.startswith(top)


def write_paths_file(cfg: dict) -> Path:
    """Write ``localm_model_paths.yaml``, whole or not at all, and return its path: every
    model type of ``comfyui-models``, and the folders of the models registered with
    localm; with one ComfyUI in *cfg*, those in its own ``models`` folder are left out.
    Raises OSError."""
    from localm.config import home_dir
    from localm.media import managed_comfy
    folders = own_folders(cfg)
    theirs = [os.path.join(folders[0], "models")] if len(folders) == 1 else []
    registered = {kind: [f for f in folders if not any(_below(f, top) for top in theirs)]
                  for kind, folders in managed_comfy.registered_model_folders().items()}
    config = {"localm_models": managed_comfy.models_dir_entry(home_dir() / COMFY_MODELS),
              managed_comfy.REGISTERED_SECTION: {k: v for k, v in registered.items() if v}}
    target = home_dir() / COMFY_PATHS_FILE
    atomic_write(target, "\n".join([
        "# Written by LocaLM. The model folders it tells your own ComfyUI about.",
        "# It is written anew; changes made here are lost.", "",
        *managed_comfy.section_yaml({k: v for k, v in config.items() if v})]) + "\n")
    return target


# --------------------------------------------------------------------------- #
#  Making the link match the settings                                          #
# --------------------------------------------------------------------------- #

#: Said of a ComfyUI for which neither the link nor a start by localm helps.
_ELSEWHERE = "The ComfyUI in {folder} runs on another computer and does not find files in LocaLM's folder."


@dataclass
class LinkResult:
    """What ``sync_link`` did: whether a ComfyUI folder got a new link, whether one holds a
    link now, and a sentence for each thing that could not be done; and, from
    ``after_save``, one for each ComfyUI that will not find the files."""
    added: bool = False
    linked: bool = False
    problems: list[str] = field(default_factory=list)
    not_told: list[str] = field(default_factory=list)

    def lines(self) -> list[str]:
        """What to tell the person about it."""
        return self.problems + self.not_told + (
            ["The link was added. ComfyUI offers the files from its next start."] if self.added else [])

    def answer(self, is_owner: bool) -> dict:
        """It as entries of the answer to a page: ``comfy_link_added`` when a link was
        added, ``warnings`` for what could not be done. Those name folders, which only the
        owner is told."""
        said = self.problems + self.not_told if is_owner else self.problems and [
            "The link in the ComfyUI folder could not be changed."]
        return {**({"comfy_link_added": True} if self.added else {}),
                **({"warnings": said} if said else {})}


def _place(comfy: str, home: Path, out: LinkResult) -> None:
    """Put the link into *comfy*, or say in *out* why not."""
    try:
        if not os.path.isdir(os.path.join(comfy, "custom_nodes")):
            out.problems.append(f"There is no custom_nodes folder in {comfy}, so no link was added there.")
            return
        owner = link_owner(comfy)
        ours = owner is not None and same_folder(owner, home)
        if owner is not None and not ours and os.path.isdir(owner):
            out.problems.append(f"{comfy} already has a link to another LocaLM, whose data folder is "
                                f"{owner}. It stays as it is.")
            return
        write_link(comfy, home)
        out.linked = True
        out.added = out.added or not ours
    except OSError as e:
        out.problems.append(f"The link could not be written to {comfy}: {str(e).rstrip('.')}.")


def sync_link(cfg: Optional[dict] = None) -> LinkResult:
    """Make the links in the person's ComfyUI folders match the settings *cfg* (the
    saved ones when None): one in each ComfyUI folder in use with ``comfy_downloads``
    ``link``, none anywhere else and none in one that runs only on another computer, which
    could not read localm's folders. While localm's own ComfyUI is in use there is
    none. Running it again changes nothing. What could not be done is in
    ``problems``, a ComfyUI folder on a network path among it; a folder that is away is tried again next time. Never raises
    OSError."""
    from localm.config import home_dir, load_config
    from localm.media.managed_comfy import managed_comfy_active
    from localm.pathsafe import is_unc_or_device_path
    cfg = load_config() if cfg is None else cfg
    home = home_dir()
    out = LinkResult()
    linking = choice(cfg) == LINK and not managed_comfy_active(cfg)
    owns = own_comfys(cfg) if linking else []
    here = [str(comfy_folder(own["folder"])) for own in owns if not own["elsewhere"]]
    away = [own["folder"] for own in owns if own["elsewhere"] and not _among(str(comfy_folder(own["folder"])), here)]
    wanted = [comfy for comfy in own_folders(cfg) if not _among(comfy, [str(comfy_folder(f)) for f in away])
              ] if linking else []
    out.problems = [_ELSEWHERE.format(folder=folder) for folder in away] + [
        f"The ComfyUI folder {folder} is on the network, so no link was added there."
        for folder in _workdirs(cfg) if linking and is_unc_or_device_path(folder) and folder not in away]
    if not wanted and not read_state(home)["links"]:
        return out
    try:
        with _lock, store_lock(home / COMFY_OWN_FILE):
            state = read_state(home)
            old = [comfy for comfy in state["links"] if not _among(comfy, wanted)]
            # Noted before a link is written, so that one is always found again.
            state["links"] = old + wanted
            write_state(home, state)
            if wanted:
                write_paths_file(cfg)
            for comfy in wanted:
                _place(comfy, home, out)
            for comfy in old:
                try:
                    remove_link(comfy, home)
                    if os.path.isdir(comfy):
                        state["links"].remove(comfy)
                except OSError as e:
                    out.problems.append(f"The link could not be removed from {comfy}: {str(e).rstrip('.')}.")
            write_state(home, state)
    except (OSError, TimeoutError) as e:
        out.problems.append(f"The link could not be checked: {str(e).rstrip('.')}.")
    for problem in out.problems:
        logger.debug("%s", problem)
    return out


def try_choice(before: dict, after: dict) -> tuple[str, Optional[LinkResult]]:
    """Called before the settings *after* replace *before*. When they newly choose
    ``link``, the link is put in place: ``(refusal, result)``, with a refusal that names
    the reason when no ComfyUI folder could take it; everything is then as *before*
    says. ``("", None)`` for any other change, which ``after_save`` follows."""
    if choice(after) != LINK or choice(before) == LINK:
        return "", None
    result = sync_link(after)
    if result.linked or not result.problems:
        return "", result
    sync_link(before)
    return "The setting was not saved: " + " ".join(result.problems), result


def after_save(before: dict, after: dict) -> LinkResult:
    """Called once the settings *after* are saved: ``sync_link`` when one that counts
    for the link differs from *before*. With the choice ``localm``, and when it or how a
    ComfyUI is started is new, ``not_told`` names each ComfyUI whose start cannot be given
    the folder (``_can_be_told``)."""
    keys = (SETTING, "comfy_workdir", "comfy_api_url", "comfy_target", "plugins")
    out = sync_link(after) if any(before.get(k) != after.get(k) for k in keys) else LinkResult()
    if choice(after) == KEEP and (choice(before) != KEEP or _starts(before) != _starts(after)):
        out.not_told = [_ELSEWHERE.format(folder=own["folder"]) if own["elsewhere"] else
                        f"LocaLM cannot tell the ComfyUI in {own['folder']} about its folder at the start, so it "
                        "does not find the files. With the link it finds them."
                        for own in own_comfys(after) if not own["can_be_told"]]
    return out


def _can_be_told(folder: str, command: str, url: str) -> bool:
    """Whether the ComfyUI in *folder* gets ``localm_model_paths.yaml`` when localm starts it
    with *command* ("": the one found in the folder) at *url*: it runs on this computer and
    its start hands arguments on, or is a script that ``renew_launcher`` replaces first. A
    folder on the network is not looked into and counts as one that can."""
    from localm.media.comfy_client import discover_launch_cmd
    from localm.pathsafe import is_unc_or_device_path
    if not _local_address(url):
        return False
    if is_unc_or_device_path(folder):
        return True
    command = command or discover_launch_cmd(Path(folder)) or ""
    script = _start_script(command, folder)
    return passes_arguments(command, folder) or (isinstance(script, Path) and is_old_launcher(script))


def _local_address(url: str) -> str:
    """The address of the ComfyUI set to *url* ("": the usual one), "" when it is on another
    computer."""
    from urllib.parse import urlsplit

    from localm.bindhost import is_local_dial_host
    from localm.media.comfy_client import default_api_url, sanitize_comfy_url
    address = sanitize_comfy_url(url) if url else default_api_url()
    return address if is_local_dial_host(urlsplit(address).hostname or "") else ""


# --------------------------------------------------------------------------- #
#  Whether it finds a download, and what is asked when it does not             #
# --------------------------------------------------------------------------- #

#: The media plugin whose ComfyUI a download from CivitAI is for.
CIVITAI_PLUGIN = "image"

#: Said by every download that this ComfyUI does not find.
NOT_FOUND_THERE = ("This file is in LocaLM's folder, where your ComfyUI does not find it. The setting "
                   "\"Downloaded models for your ComfyUI\" (comfy_downloads) changes that: with \"link\" your "
                   "ComfyUI finds that folder, with \"comfyui\" downloads are saved into your ComfyUI.")
#: The same of one that runs on another computer.
NOT_FOUND_ELSEWHERE = ("This file is in LocaLM's folder, where your ComfyUI on another computer does not find it. The "
                       "setting \"Downloaded models for your ComfyUI\" (comfy_downloads) changes that: with "
                       "\"comfyui\" downloads are saved into your ComfyUI.")


#: Said where it finds them only after a start by localm and none has been seen yet: the
#: sentence of the choice "localm" on the Settings page.
FOUND_WHEN_STARTED = ("Your ComfyUI finds them when LocaLM starts it. If you start it yourself, it does not "
                      "find them.")


def their_folder(folder, plugin: Optional[str] = None, cfg: Optional[dict] = None) -> Optional[Path]:
    """The folder of the person's own ComfyUI (the one *plugin* uses) that holds the same models
    as *folder* in ``comfyui-models``. None for a folder elsewhere, while localm's own
    ComfyUI is in use and when no ComfyUI folder is set."""
    from localm.config import home_dir, load_config
    from localm.media.managed_comfy import resolve_comfy_target
    target = resolve_comfy_target(load_config() if cfg is None else cfg, plugin=plugin)
    ours = home_dir() / COMFY_MODELS
    if target.managed or not target.workdir or not Path(folder).is_relative_to(ours):
        return None
    return comfy_folder(target.workdir) / "models" / Path(folder).relative_to(ours)


def their_files(folder, name: str, size: Optional[int], plugin: Optional[str] = None,
                cfg: Optional[dict] = None) -> list[Path]:
    """The files *name* of *size* bytes (None: any size) that the person's own ComfyUI has, in
    the folder of the model type of *folder* (``their_folder``) or anywhere below it."""
    from localm.config import home_dir
    theirs = their_folder(folder, plugin, cfg)
    if theirs is None:
        return []
    deeper = len(Path(folder).relative_to(home_dir() / COMFY_MODELS).parts) - 1
    out: list[Path] = []
    seen: set[str] = set()
    for here, dirs, names in os.walk([theirs, *theirs.parents][max(deeper, 0)], followlinks=True):
        real = os.path.realpath(here)
        if real in seen:
            dirs.clear()
            continue
        seen.add(real)
        out += [path for path in (Path(here) / n for n in names if os.path.normcase(n) == os.path.normcase(name))
                if os.path.isfile(path) and (not size or os.path.getsize(path) == size)]
    return out


def will_offer(cfg: dict, plugin: Optional[str] = None) -> bool:
    """Whether the person's own ComfyUI, the one *plugin* uses, finds a download that goes
    where ``comfy_downloads`` says: into that ComfyUI, or, when it runs on this computer, into a
    folder its link names or one it was started with. When it does not run, how localm starts it counts
    (``_can_be_told``). Asks its address whether it runs."""
    return _finds(cfg, plugin) != ""


def _finds(cfg: dict, plugin: Optional[str]) -> str:
    """How ``will_offer`` comes to its answer: "" when it does not find the download, "start"
    when it does once localm starts it, else "now"."""
    from localm.config import home_dir
    from localm.media import comfy_client
    from localm.pathsafe import is_unc_or_device_path
    folder, command, url = _start_of(cfg, plugin)
    if choice(cfg) == SAVE_THERE:
        return "now"
    address = _local_address(url)
    if not address:
        return ""
    try:
        owner = None if is_unc_or_device_path(folder) else link_owner(comfy_folder(folder))
    except OSError as e:
        logger.warning("the link in %s cannot be read: %s", folder, e)
        owner = None
    if owner is not None and same_folder(owner, home_dir()):
        return "now"
    if comfy_client._comfy_alive(address):
        return "now" if comfy_client.started_with_paths_file(address) else ""
    return "start" if _can_be_told(folder, command, url) else ""


def not_found_note(path, plugin: Optional[str]) -> str:
    """What to say of the file *path*, downloaded for *plugin* into ``comfyui-models``:
    ``NOT_FOUND_THERE`` or ``NOT_FOUND_ELSEWHERE`` when the person's own ComfyUI does not find
    it there, ``FOUND_WHEN_STARTED`` when it does only once localm starts it, which with the
    choice ``localm`` has not happened yet (``note_start``), else ""."""
    from localm.config import home_dir, load_config
    cfg = load_config()
    if their_folder(Path(path).parent, plugin, cfg) is None:
        return ""
    how = _finds(cfg, plugin)
    if how:
        folder = str(comfy_folder(_start_of(cfg, plugin)[0]))
        known = how == "now" or choice(cfg) != KEEP or _among(folder, read_state(home_dir())["started"])
        return "" if known else FOUND_WHEN_STARTED
    return NOT_FOUND_THERE if _local_address(_start_of(cfg, plugin)[2]) else NOT_FOUND_ELSEWHERE


@dataclass
class PlaceQuestion:
    """What is asked before a download: whether LocaLM's folder *ours* holds the file already,
    the folder *theirs* of the person's ComfyUI, and the *ways* to go on, values of
    ``comfy_downloads``. ``localm`` among them is a download into *ours* all the same."""
    exists: bool
    ways: list[str]
    ours: Path
    theirs: Path


def place_question(folder: str, name: str, size: Optional[int], plugin: Optional[str] = None,
                   again: bool = False) -> Optional[PlaceQuestion]:
    """What to ask before the file *name* of *size* bytes (None: not known) is downloaded into
    *folder* (below ``models``) for the person's own ComfyUI. None when nothing is to be
    asked: there is none, it finds the file (``will_offer``) or has it (``their_files``). A link
    is no way for one on another computer. With *again* a file that is there does not count."""
    from localm.config import home_dir, load_config
    cfg = load_config()
    ours = home_dir() / COMFY_MODELS / folder
    theirs, file = their_folder(ours, plugin, cfg), ours / Path(name).name

    if choice(cfg) == LINK:
        sync_link(cfg)
    if theirs is None or will_offer(cfg, plugin) or (
            not again and their_files(ours, file.name, size, plugin, cfg)):
        return None
    exists = not again and os.path.isfile(file) and (not size or os.path.getsize(file) == size)
    link_helps = choice(cfg) != LINK and bool(_local_address(_start_of(cfg, plugin)[2]))
    ways = [LINK] * link_helps + [SAVE_THERE] + [KEEP] * (not exists)
    return PlaceQuestion(exists, ways, ours, theirs)


def save_choice(value: str) -> tuple[str, list[str]]:
    """Save *value* as ``comfy_downloads`` and make the link match it: ``(why it was not
    saved, "" once it is; what to tell the person)``."""
    from localm.config import ConfigUnreadable, load_config, update_config
    before = load_config()
    after = {**before, SETTING: value}
    refusal, link = try_choice(before, after)
    if refusal:
        return refusal, []
    try:
        update_config(lambda cfg: cfg.update({SETTING: value}))
    except ConfigUnreadable as e:
        sync_link(before)
        return str(e), []
    return "", (link or after_save(before, after)).lines()


# --------------------------------------------------------------------------- #
#  The start command, and the start script LocaLM offers to write              #
# --------------------------------------------------------------------------- #

_PYTHON = re.compile(r"(?:python|pythonw|py)[\d.]*(?:\.exe)?", re.I)
_SHELLS = frozenset({"sh", "bash", "zsh", "dash"})
_COMMENT = re.compile(r"\s*(#|::|@?rem\b)", re.I)
_READ_BYTES = 256 * 1024

if os.name == "nt":
    LAUNCHER_NAME = "launch-comfyui.bat"
    _LAUNCHER = ("@echo off\ncd /d \"%~dp0\"\nif exist venv\\Scripts\\activate (call venv\\Scripts\\activate)\n"
                 "python main.py %*\npause\n")
else:
    LAUNCHER_NAME = "launch-comfyui.sh"
    _LAUNCHER = ("#!/bin/bash\ncd \"$(dirname \"$0\")\"\n[ -f venv/bin/activate ] && source venv/bin/activate\n"
                 "python3 main.py \"$@\"\n")
# The text of 0.3.8 and before, which hands no argument on.
_OLD_LAUNCHER = _LAUNCHER.replace(" %*", "").replace(' "$@"', "")


def _script_text(script: Path) -> str:
    """The text of a start script, "" when it cannot be read."""
    try:
        with open(script, "rb") as f:
            return f.read(_READ_BYTES).decode("utf-8", "replace")
    except OSError as e:
        logger.debug("the ComfyUI start script %s could not be read: %s", script, e)
        return ""


def is_old_launcher(script: Path) -> bool:
    """Whether *script* is the start script exactly as an earlier LocaLM wrote it, line
    ends aside."""
    return script.name == LAUNCHER_NAME and re.sub(r"\r*\n", "\n", _script_text(script)) == _OLD_LAUNCHER


def write_launcher(script: Path) -> None:
    """Write LocaLM's start script to *script*, in place of the one there, whose mode it
    keeps. Raises OSError."""
    replace_file(script, _LAUNCHER.replace("\n", os.linesep).encode("utf-8"))


def _script_passes_on(script: Path) -> bool:
    """Whether the start script hands the arguments it got to ``main.py``: one command in it
    names both, ``%*`` in a batch file and ``"$@"`` in quotes in a shell script. A line
    that goes on in the next one counts as one."""
    batch = script.name.lower().endswith((".bat", ".cmd"))
    everything, ends = (r"%\*", r"[&|]") if batch else (r'"\$(?:@|\{@\})"', r"[&|;]|\s#")
    text = "\n".join(line for line in _script_text(script).splitlines() if not _COMMENT.match(line))
    text = text.replace("^\n" if batch else "\\\n", " ")
    return any(re.search(everything, command) and re.search(r"\bmain\.py\b", command)
               for line in text.splitlines() for command in re.split(ends, line))


def _start_script(command: str, workdir) -> Path | bool:
    """What the start *command* runs: True for ``main.py`` with Python, else the script (a
    path of its own or in *workdir*) or program it starts, False when it joins commands."""
    if os.name == "nt":
        from localm import cmdline
        line = cmdline.windows_line(command)
        if re.search(r"[&|]", re.sub(r'"[^"]*"', "", line)):
            return False
        words = cmdline.split_windows_rules(line) or [""]
    else:
        try:
            words = shlex.split(command) or [""]
        except ValueError:      # a quotation mark without its other half
            return False
    name = os.path.basename(words[0]).lower()
    if _PYTHON.fullmatch(name):
        at = 1
        while at < len(words) and words[at].startswith("-"):
            at += 2 if words[at] in ("-X", "-W") else 1
        return at < len(words) and os.path.basename(words[at]) == "main.py"
    return Path(workdir or ".") / (words[1] if name in _SHELLS and len(words) > 1 else words[0])


def passes_arguments(command: str, workdir=None) -> bool:
    """Whether an argument added to the end of the start *command* reaches ComfyUI's
    ``main.py``: the command runs ``main.py`` with Python, or a script that hands its
    arguments to it (``_script_passes_on``)."""
    runs = _start_script(command, workdir)
    return runs if isinstance(runs, bool) else _script_passes_on(runs)


def renew_launcher(command: str, workdir) -> None:
    """Bring the start script of *command* up to date when an earlier LocaLM wrote it and
    nobody changed it (``is_old_launcher``). Raises OSError."""
    script = _start_script(command, workdir)
    if isinstance(script, Path) and is_old_launcher(script):
        write_launcher(script)


def with_paths_file(command: str, workdir, cfg: dict) -> str:
    """*command*, the start command of the person's own ComfyUI, with
    ``--extra-model-paths-config "<paths file>"`` at its end, and the file written; unchanged
    with ``comfy_downloads`` ``comfyui`` and for a command that hands no argument on.
    Raises OSError when the file cannot be written."""
    if choice(cfg) == SAVE_THERE or not passes_arguments(command, workdir):
        return command
    path = str(write_paths_file(cfg))
    return f"{command} --extra-model-paths-config " + (f'"{path}"' if os.name == "nt" else shlex.quote(path))
