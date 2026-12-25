# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup for another graphics card in the two halves the server makes of it
(``/api/setup-card``). :func:`prepare` fetches and tests the new parts beside the installed
ones while localm stays in use. :func:`finish` exchanges them, without a network, during the
restart the person asks for; no other start or restart calls it.

The prepared runtime and the record of the setup lie in ``.localm-update/card`` of the
install. The record is written last, so without one nothing counts as prepared. The prepared
Python packages are kept from being swept by :func:`hold`.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from localm.debuglog import logger

_RECORD = "card.json"
#: GB of disk a part needs until the exchange; PyTorch for NVIDIA cards needs twice as much.
_ROOM_GB = {"runtime": 2, "pytorch": 5}
#: Seconds :func:`finish` waits for the files of the installed parts to be free.
_FREE_S = 10.0
#: The update id and the descriptor by which this process keeps prepared packages.
_kept: Optional[tuple] = None


class Failed(Exception):
    """*part* ("runtime", "pytorch", "pictures", "comfyui", "" for none) was not made ready or not exchanged.
    *code*: "vc" (the Microsoft Visual C++ Redistributable is missing), "space", "held" (another
    program uses the old one), "gone" (what was prepared is not there any more), "unusable" (it does not work here), else
    "other". ``str()`` is the reason, "" when none is known."""

    def __init__(self, part: str, why: str = "", code: str = "other") -> None:
        super().__init__(why)
        self.part, self.code = part, code

    def last(self, when: str) -> dict:
        """How a try that ended with this stands in the record; *when* is "prepare", with
        everything as it was, or "exchange"."""
        return {"status": "failed", "when": when, "part": self.part, "code": self.code,
                "detail": str(self)}


def _place() -> Path:
    from localm import updater
    from localm.update_mechanism import mover
    return mover.update_folder(updater.repo_root()) / "card"


def read() -> dict:
    """The record: ``now`` (what was installed when it was made) and ``cards``, what is
    prepared (``lib``, the runtime's folder, with ``backend``; ``torch``), ``comfy`` (the
    command that updates the ComfyUI of the data folder ``home`` after the restart),
    ``settings``, ``owner``, and ``last``, how the last try ended. Empty without a readable
    one."""
    try:
        data = json.loads((_place() / _RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    path = _place() / _RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _lib() -> Path:
    from localm import setup_llama as sl
    return Path(os.path.realpath(sl._repo_runtime_lib()))


def _installed() -> list:
    """What a prepared setup is for: this install, its version, runtime and PyTorch."""
    from localm import _version, setup_llama as sl, updater, updater_components as uc
    root = updater.repo_root()
    site = uc.site_packages(root / ".venv")
    torch = (uc.dists(site).get("torch") or {}).get("version") if site else None
    lib = _lib()
    return [str(root), _version.read_version(), sl._provisioned_backend(lib),
            sl._provisioned_build(lib), sl._provisioned_family(lib), torch]


def looked_at() -> list:
    """What an answer about the setup is for: :func:`_installed` and the chosen build."""
    from localm import setup_llama as sl
    return [*_installed(), sl.pinned_tag(), sl.tracks_latest()]


def _cards() -> Optional[list]:
    """The graphics cards, None when they cannot be read now."""
    from localm import hwdetect
    det = hwdetect.detect()
    return sorted(det.gpu_labels) if det.probe_ok else None


def _fits(data: dict) -> bool:
    """Whether what *data* names was prepared for what is installed and the cards there are."""
    cards = _cards()
    return data["now"] == _installed() and (None in (cards, data["cards"]) or cards == data["cards"])


def drop_misfit() -> None:
    """:func:`discard` what is prepared when it does not fit any more."""
    data = read()
    if data.get("now") and not _fits(data):
        discard(last={"status": "stale"})


def _stage(torch: dict) -> Path:
    from localm import updater
    from localm.update_mechanism import packages
    return packages.stage_folder(updater.repo_root(), str(torch["id"]))


def ready() -> list:
    """The parts that are prepared and still fit what is installed; the cards are not looked
    at (:func:`drop_misfit`)."""
    data = read()
    if not data.get("now") or data["now"] != _installed():
        return []
    return ([p for p, there in (("runtime", data.get("lib") and (_place() / data["lib"]).is_dir()),
                                ("pytorch", data.get("torch") and _stage(data["torch"]).is_dir()))
             if there])


def hold() -> bool:
    """Keep the prepared packages for as long as this process lives: whoever changes the
    install meanwhile sweeps only what nobody holds. Returns whether this process has them."""
    global _kept
    from localm import updater
    from localm.update_mechanism import disk, job
    torch = read().get("torch")
    if torch and _kept and _kept[0] == torch["id"]:
        return True
    release()
    if torch and _stage(torch).is_dir():
        with contextlib.suppress(OSError, disk.Held, disk.Unsafe):
            _kept = (torch["id"], job.hold(updater.repo_root(), torch["id"]))
    return _kept is not None


def release() -> None:
    """End :func:`hold`."""
    global _kept
    if _kept is not None:
        os.close(_kept[1])
        _kept = None


def discard(**keep) -> None:
    """Delete what was prepared, except packages another process holds (:func:`hold`); *keep*
    is all the record holds afterwards."""
    from localm import updater
    from localm.update_mechanism import disk, job
    torch, mine = read().get("torch"), hold()
    release()
    with contextlib.suppress(FileNotFoundError):
        (_place() / _RECORD).unlink()
    if mine and torch:
        with contextlib.suppress(OSError, disk.Held, disk.Unsafe):
            job.discard(updater.repo_root(), torch["id"])
    shutil.rmtree(_place(), ignore_errors=True)
    if keep:
        _write(keep)


def forget_failure() -> None:
    """:func:`discard` the record of a try that failed when nothing of it is prepared. A try
    that runs has none: it starts by deleting it."""
    if (read().get("last") or {}).get("status") == "failed" and not ready():
        discard()


def note_end(when: str, part: str, why: str) -> None:
    """Record that a program of the setup ended at *part* in *when* (:meth:`Failed.last`),
    unless it recorded that itself."""
    data = read()
    last = data.get("last") or {}
    if last.get("status") != "failed":
        _write({**data, "last": {**last, **Failed(part, why).last(when)}})


# ------------------------------------------------------------------ first half

def prepare(backend: str, torch: bool, pictures: bool, *, run: Callable[..., tuple],
            step: Callable[[str], None], say: Callable[[str], None], **keep) -> None:
    """Make the *backend* runtime ("" for none), PyTorch and the picture engine ready beside
    the installed ones, then write the record with *keep*. *run* runs a localm command and
    returns its exit code and last line; *step* is called with each part. Raises
    :class:`Failed`, with nothing left behind. Like setup, it takes Vulkan where the build
    for the card does not work (when that is installed already, it fails), and goes on without a PyTorch that the install has none of yet:
    ``last`` then says why, with the status "left"."""
    from localm import setup_llama as sl
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    from localm.update_mechanism import mover, steps
    discard()
    data: dict = {"now": _installed(), "cards": _cards(), **keep}
    first = torch and bool(backend) and data["now"][-1] is None

    def need(part: str, runtime: bool, pytorch: bool) -> None:
        room = (_ROOM_GB["runtime"] * runtime
                + _ROOM_GB["pytorch"] * (2 if backend == "cuda" else 1) * pytorch)
        try:
            steps.require_space(_lib(), room * 1024 ** 3, "the setup for your graphics card")
        except (mover.Refused, OSError) as e:
            raise Failed(part, str(e), "space") from e
    need("pytorch" if torch and not first else "runtime", bool(backend), torch and not first)
    part = ""
    try:
        if backend:
            step(part := "runtime")
            data["lib"] = uuid.uuid4().hex[:8]
            folder = _place() / data["lib"]
            folder.parent.mkdir(parents=True, exist_ok=True)
            code, last = run("setup-llama", "--backend", backend, "--into", str(folder), "--yes")
            if code == sl.BUILD_UNUSABLE_EXIT and data["now"][2] == "vulkan":
                raise Failed(part, last, "unusable")
            if code == sl.BUILD_UNUSABLE_EXIT and backend != "vulkan":
                shutil.rmtree(folder, ignore_errors=True)
                backend = "vulkan"
                code, last = run("setup-llama", "--backend", backend, "--into", str(folder), "--yes")
            if code != 0:
                raise Failed(part, last, "vc" if code == VC_RUNTIME_ABSENT_EXIT else "other")
            data["backend"] = backend
        if torch:
            step(part := "pytorch")
            try:
                if first:
                    need(part, False, True)
                data["torch"] = _stage_pytorch(backend, say)
            except Exception as e:
                if not first:
                    raise
                failed = e if isinstance(e, Failed) else Failed(part, str(e))
                data["last"] = {**failed.last("prepare"), "status": "left", "backend": backend}
                say(f"PyTorch is left out: {failed}")
        if pictures:
            step(part := "pictures")
            code, last = run("setup-sdcpp", "--yes")
            if code != 0:
                raise Failed(part, last)
        _write(data if data.get("lib") or data.get("torch") else {"last": {"status": "done"}})
    except BaseException as e:
        if data.get("torch"):
            _write(data)
        discard()
        if isinstance(e, Failed) or not isinstance(e, Exception):
            raise
        raise Failed(part, str(e)) from e


def _stage_pytorch(backend: str, say: Callable[[str], None]) -> Optional[dict]:
    from localm import updater, updater_components as uc
    from localm.update_mechanism import steps
    root = updater.repo_root()
    items = uc.plan_torch_for_card(root, backend or None)["items"]
    work = steps.Work(root)
    work.__enter__()
    commands = None
    try:
        commands = uc.stage_pytorch(work, items, updater._deps_env(root), say)
    except steps.STEP_ERRORS as e:
        raise Failed("pytorch", str(e)) from e
    finally:
        work.recorded() if commands else work.__exit__()
    return {"id": work.id, "commands": commands, "items": items} if commands else None


# ----------------------------------------------------------------- second half

def finish() -> None:
    """Exchange what is prepared, once this server's models and workers have ended. Does
    nothing, and deletes it, when the install or the cards are not those it was prepared
    for. Never uses the network, ends no other program and never raises; the record then
    holds how it ended."""
    data = read()
    if not data.get("now"):
        return
    last: dict = {"status": "done", "backend": data.get("backend")}
    try:
        if not _fits(data):
            return discard(last={"status": "stale"})
        part = "runtime" if data.get("lib") else "pytorch"
        try:
            if data.get("lib"):
                _exchange_runtime(_place() / data["lib"], data.get("settings") or {})
                part = "pytorch"
                data.update(lib="", settings={}, now=_installed())
                _write(data)
            if data.get("torch"):
                _exchange_pytorch(data["torch"])
        except Exception as e:
            failed = e if isinstance(e, Failed) else Failed(part, str(e))
            last = {**failed.last("exchange"), "backend": data.get("backend")}
            logger.warning("setup for the graphics card: %s not exchanged (%s)", failed.part,
                           failed.code, exc_info=True)
            if failed.code == "held":
                return _write({**data, "last": last})
        if last["status"] == "done" and (data.get("last") or {}).get("status") == "left":
            last = {**data["last"], "status": "failed"}
        discard(last=last, **{k: data.get(k) for k in ("comfy", "home", "owner")})
    except Exception:
        logger.warning("setup for the graphics card: not finished", exc_info=True)


def _until_free(part: str, users: Callable[[], str]) -> None:
    """Wait up to :data:`_FREE_S` until *users* names nobody that uses the old *part*."""
    deadline = time.monotonic() + _FREE_S
    while who := users():
        if time.monotonic() >= deadline:
            raise Failed(part, who, "held")
        time.sleep(0.25)


def _exchange_runtime(folder: Path, settings: dict) -> None:
    """Move the prepared runtime in and put each GPU setting of *settings* that still has its
    value there back to automatic."""
    from localm import setup_llama as sl
    from localm.setup_llama.card_family import note_cards
    from localm.config import update_config
    from localm.update_mechanism import steps
    lib = _lib()
    if not folder.is_dir():
        raise Failed("runtime", code="gone")

    def users() -> str:
        try:
            sl.refuse_runtime_in_use(lib)
        except sl.RuntimeInUseError as e:
            return str(e)
        return ""
    _until_free("runtime", users)
    try:
        with sl._provisioning_lock(lib):
            sl.put_in_place(lib, folder)
    except (sl.RuntimeInUseError, sl.ProvisioningBusyError) as e:
        raise Failed("runtime", str(e), "held") from e
    except (steps.Failed, *steps.STEP_ERRORS) as e:
        raise Failed("runtime", str(e)) from e
    backend = sl._provisioned_backend(lib) or ""
    sl._record_backend_choice(lib, None)
    note_cards(lib, backend, chosen=True)
    sl._record_runtime_history(backend, sl._provisioned_build(lib))
    sl._refresh_install_record(lib)
    update_config(lambda c: c.update({k: None for k, v in settings.items() if c.get(k) == v}))


def _exchange_pytorch(torch: dict) -> None:
    from localm import updater, updater_components as uc, updater_runtime
    from localm.update_mechanism import steps

    class Kept(steps.Place):
        """The packages :func:`hold` keeps, until the record of the change does."""
        def recorded(self) -> None:
            release()
    root = updater.repo_root()
    if not hold():
        raise Failed("pytorch", code="held" if _stage(torch).is_dir() else "gone")
    _until_free("pytorch", lambda: updater_runtime.describe_holders(uc.torch_holders(root)))
    why = uc.exchange_pytorch(Kept(root, torch["id"]), torch["commands"], torch["items"],
                              updater._deps_env(root), logger.info, network=False)
    if why:
        raise Failed("pytorch", why)
