# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm setup-card``: set up what does not use the graphics card of this PC."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

import click

from localm.card_fit import Misfit

from ._core import console, main

#: What a runtime for the backend downloads, in GB.
_RUNTIME_GB = {"cuda": 0.8, "amd-rocm": 0.6, "hip": 0.5, "sycl": 0.2, "vulkan": 0.1}
_GPU_KEYS = {"main_gpu_index": "Main GPU", "gpu_split_indices": "GPU split",
             "gpu_split_ratios": "GPU split shares"}


@dataclass
class Needed:
    """What ``setup-card`` would do on this PC; *fit* is None when the runtime is right, *saved*
    has the names of the GPU settings that go back to automatic."""
    card: str
    fit: Optional[Misfit]
    torch: bool
    comfy: bool
    pictures: bool
    saved: dict

    def parts(self) -> list:
        """``{"part", "gb"}`` of each part, the runtime's with ``backend``."""
        backend = self.fit.backend if self.fit and self.fit.made_for else ""
        runtime = {"part": "runtime", "gb": _RUNTIME_GB.get(backend, 0.1), "backend": backend}
        return [runtime] * bool(backend) + [
            {"part": part, "gb": gb} for part, there, gb in (
                ("pytorch", self.torch, 2), ("pictures", self.pictures, 0),
                ("comfyui", self.comfy, 2)) if there]


def needed(cfg: dict, det) -> Needed:
    """:class:`Needed` with the settings *cfg* and the cards *det*. Can take seconds."""
    from localm import card_fit, runtime_choice
    models = cfg.get("n_gpu_layers") != 0
    fit = card_fit.misfit(asked=True) if models else None
    pictures = _picture_engine_is_foreign()
    torch, comfy = _pytorch_to_replace(fit, det, models)
    return Needed(fit.card if fit else card_fit._name(det, runtime_choice.main_vendor(det)), fit,
                  torch, comfy, pictures, {k: name for k, name in _GPU_KEYS.items()
                                           if fit and fit.made_for and cfg.get(k) is not None})


@main.command("setup-card")
@click.option("--yes", "-y", is_flag=True, help="Do it without asking.")
@click.option("--later", is_flag=True,
              help="Not now: say nothing more about it until the cards or the parts change.")
@click.option("--prepare", is_flag=True, hidden=True,
              help="Only make the parts ready beside the installed ones (used by the server).")
@click.option("--state", is_flag=True, hidden=True,
              help="Print what would be done as JSON (used by the server).")
def setup_card(yes: bool, later: bool, prepare: bool, state: bool) -> None:
    """Set LocaLM up for the graphics card in this PC.

    For after a change of the card: replaces the runtime, PyTorch and the engine for
    pictures where they were made for other hardware. Shows what it will do and asks.
    What works is left as it is.
    """
    from rich.markup import escape

    from localm import card_fit, card_setup, hwdetect
    from localm.config import DEFAULT_CONFIG, load_config, update_config
    from localm.setup_llama.cli import _refuse_when_net_off
    from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
    cfg = load_config()
    det, models = hwdetect.detect(), cfg.get("n_gpu_layers") != 0
    if not (models or prepare or state):
        console.print("GPU layers is set to 0, so models stay on the processor. Their runtime "
                      "and PyTorch are left as they are.")
    todo = needed(cfg, det)
    if state:
        return click.echo(json.dumps(_state(todo)))
    if prepare:
        return _prepare(todo, cfg)
    fit, torch, comfy, pictures = todo.fit, todo.torch, todo.comfy, todo.pictures
    if later:
        card_setup.forget_failure()
    if fit and fit.driver:
        console.print(f"[yellow]{escape(fit.driver)}[/yellow]")
        if later:
            console.print("LocaLM says nothing more about it until the cards change.")
            return card_fit.not_now(fit)
        if not (pictures or torch or comfy):
            return console.print(f"[dim]To hear no more about it: {card_fit.COMMAND} --later[/dim]")
        fit = None
    if not (fit or pictures or torch or comfy):
        if not det.probe_ok:
            console.print("[red]The graphics cards of this PC could not be read.[/red] "
                          "'localm doctor' says why.")
            sys.exit(1)
        idle = _idle_runtime() if models else ""
        if not models:
            console.print("Nothing else to set up.")
            return
        if idle:
            console.print(f"The installed runtime is '{idle}', which does not use your graphics "
                          "card. If you want it used: localm setup-llama --backend auto --force")
        else:
            console.print("[green]Nothing to set up:[/green] no part of LocaLM that it can "
                          "replace was made for other hardware.")
        _say_pytorch_that_stays()
        return
    why = (fit.sentence() if fit else
           "PyTorch is not installed, so HuggingFace models do not run." if torch and
           _no_pytorch() else
           f"The installed PyTorch is not the one for your {todo.card}." if torch or comfy else
           "The engine for pictures and videos was made for another graphics card.")
    console.print(f"[yellow]{escape(why)}[/yellow]")
    if later:
        if fit:
            card_fit.not_now(fit)
        console.print("LocaLM says nothing more about it until the cards or its parts change. "
                      f"To set it up then: {card_fit.COMMAND}")
        return

    fit, saved = fit or Misfit(todo.card), todo.saved
    console.print(f"This sets LocaLM up for your {escape(fit.card)}:")
    if fit.made_for:
        console.print(f"  - the runtime for models: {fit.backend}, "
                      f"about {_RUNTIME_GB.get(fit.backend, 0.1)} GB to download")
        if saved:
            console.print(f"  - back to automatic: {', '.join(saved.values())}")
    if torch:
        console.print("  - PyTorch for HuggingFace models, 2 GB or more to download")
    if comfy:
        console.print("  - PyTorch of ComfyUI, 2 GB or more to download")
    if pictures:
        console.print("  - the engine for pictures and videos")
    if cfg.get("n_gpu_layers") != DEFAULT_CONFIG["n_gpu_layers"] and fit.made_for:
        console.print(f"  GPU layers stay at {cfg['n_gpu_layers']}.")
    _refuse_when_net_off()
    if not yes and not click.confirm("Do it now?", default=True):
        console.print(f"[dim]Nothing changed. To hear no more about it: {card_fit.COMMAND} "
                      "--later[/dim]")
        return

    if fit.made_for:
        auto = fit.backend == hwdetect.recommended_install_backend()
        code = _run("The runtime for models", "setup-llama", "--backend",
                    "auto" if auto else fit.backend, "--force", "--yes",
                    *["--only"] * (fit.made_for == card_fit.VULKAN), also=VC_RUNTIME_ABSENT_EXIT)
        if saved:
            update_config(lambda c: c.update(dict.fromkeys(saved)))
        if code:
            console.print("[yellow]Not finished:[/yellow] the runtime is in place and needs the "
                          "Microsoft Visual C++ Redistributable (see above). Then again: "
                          f"{card_fit.COMMAND}")
            sys.exit(code)
    restart = torch and _pytorch()
    if comfy:
        _run("PyTorch of ComfyUI", *_comfyui_command())
    if pictures:
        _run("The engine for pictures and videos", "setup-sdcpp", "--yes")
    if restart:
        console.print("[yellow]Restart LocaLM to finish:[/yellow] PyTorch is in use and is "
                      "replaced at the next start.")
        return
    left = card_fit.misfit(asked=True)
    if left is not None and not left.driver:
        console.print(f"[red]Not finished:[/red] {escape(left.sentence())}")
        sys.exit(1)
    console.print(f"[green]Done.[/green] LocaLM is set up for your {escape(fit.card)}.")
    _say_pytorch_that_stays()


def _state(todo: Needed) -> dict:
    """What the page shows of *todo*: ``needed`` is None when there is nothing to do. Deletes
    prepared parts that do not fit any more."""
    from localm import card_fit, card_setup

    from .update_prepare import other_runtime_note
    card_setup.drop_misfit()
    fit = todo.fit
    return {"card": todo.card, "later": bool(fit and card_fit.is_later(fit)),
            "driver": fit.driver if fit else "",
            "needed": {"made_for": fit.made_for if fit else "", "effect": fit.effect if fit else "",
                       "torch_for": card_fit.MADE_FOR.get(made := fit.torch or fit.comfy, made) if fit else "",
                       "parts": todo.parts(), "back_to_automatic": list(todo.saved),
                       "update_brings": bool(other_runtime_note())}
            if todo.parts() else None, "comfy": _comfyui_command() if todo.comfy else None}


def _comfyui_command() -> list:
    return ["comfy", "update", "--reinstall-requirements", *_comfyui_version()]


def _prepare(todo: Needed, cfg: dict) -> None:
    """``card_setup.prepare`` for *todo*; reports each part as job progress. ComfyUI's own
    update runs last, or after the restart when one is needed. Exits 1 when a part fails."""
    from localm import card_setup
    from localm.config import home_dir
    from localm.model_manager import PROGRESS_SENTINEL

    from .update_prepare import _run_localm
    restart = todo.torch or bool(todo.fit and todo.fit.made_for)
    parts = [p for p in todo.parts() if p["part"] != "comfyui" or not restart]
    names = [p["part"] for p in parts]

    def say(line: str) -> None:
        print(line, flush=True)

    def step(part: str) -> None:
        say(PROGRESS_SENTINEL + json.dumps({"part": part, "number": names.index(part) + 1,
                                            "of": len(names)}))
    try:
        card_setup.prepare(next((p["backend"] for p in parts if "backend" in p), ""), todo.torch,
                           todo.pictures, run=lambda *a: _run_localm(list(a), say), step=step, say=say,
                           comfy=_comfyui_command() if todo.comfy and restart else None, settings={k: cfg[k] for k in todo.saved},
                           home=str(home_dir()), owner=os.environ.get("LOCALM_SETUP_OWNER") or None)
        if todo.comfy and not restart:
            step("comfyui")
            code, last = _run_localm(_comfyui_command(), say)
            if code != 0:
                raise card_setup.Failed("comfyui", last)
    except card_setup.Failed as e:
        card_setup.discard(last=e.last("prepare"))
        sys.exit(1)


def _run(what: str, *args: str, also: int = 0) -> int:
    """Run the localm command *args*, the step *what*. Returns 0 or the exit code *also*;
    ends the program at any other."""
    from localm import card_fit, selfcmd
    console.print(f"[bold]{what}[/bold]")
    code = subprocess.run(selfcmd.argv(*args)).returncode
    if code in (0, also):
        return code
    console.print(f"[red]Not finished:[/red] {what} failed (see above). The parts before it "
                  f"are done, the others are as they were. Try again: {card_fit.COMMAND}")
    sys.exit(code)


def _pytorch_to_replace(fit, det, models: bool) -> tuple:
    """Whether the PyTorch of LocaLM (never without *models*) and the one of ComfyUI are
    replaced: one made for another maker, or for other cards of the same, and LocaLM's also
    where there is none and *fit* names no other part. Unless *fit* names
    a new runtime, one that runs on another card of this PC stays."""
    from localm import hwdetect, setup_llama as sl, updater, updater_components as uc
    from localm.media import managed_comfy, managed_comfy_packages
    new = bool(fit and fit.made_for)
    if not new and (sys.platform == "darwin" or updater.in_container_image() or not det.probe_ok
                    or not hwdetect.separate_card_vendors(det)):
        return False, False
    comfy = managed_comfy_packages.torch_to_set_up(
        managed_comfy.managed_comfy_paths().root, det, any_maker=new)
    if not new and fit and fit.torch:
        return True, comfy
    ours = new or (models and sl.runtime_in_use()["source"] == "provisioned"
                   and sl.installed_backend() not in (None, "custom"))
    return ours and bool(uc.plan_torch_for_card(
        updater.repo_root(), fit.backend if new else None,
        new_maker=new or (fit is None and _no_pytorch()))["update"]), comfy


def _no_pytorch() -> bool:
    """Whether the install has no PyTorch at all."""
    from localm import updater, updater_components as uc
    site = uc.site_packages(updater.repo_root() / ".venv")
    return site is not None and "torch" not in uc.dists(site)


def _say_pytorch_that_stays() -> None:
    """Name the PyTorch for a maker that has no graphics here, which LocaLM does not replace."""
    from localm import card_fit, hwdetect
    det = hwdetect.detect()
    maker = hwdetect.torch_maker("+" + (hwdetect.installed_torch().get("torch") or ""),
                                 hwdetect.named_vendors(det))
    if maker and det.probe_ok:
        console.print(f"[yellow]The installed PyTorch was made for {card_fit.MADE_FOR[maker]} "
                      "and stays: HuggingFace models run on the processor.[/yellow]")


def _idle_runtime() -> str:
    """The installed backend when it uses no separate graphics card of this PC, else ""."""
    from localm import hwdetect, setup_llama as sl
    from localm.setup_llama.card_family import idle
    backend, cards = sl.installed_backend() or "", hwdetect.separate_card_vendors(hwdetect.detect())
    return backend if cards and idle(backend, cards) else ""


def _comfyui_version() -> list:
    """The options that keep a managed ComfyUI at the version the user chose for it."""
    from localm import updater_components as uc
    from localm.media import managed_comfy, managed_comfy_fresh, source_archive
    root = managed_comfy.managed_comfy_paths().root
    commit = source_archive.tree_commit(root)
    ours = (uc._read_json(root / managed_comfy_fresh.MARKER_FILENAME) or {}).get("comfyui_version")
    return ["--commit", commit] if commit and not ours else []


def _picture_engine_is_foreign() -> bool:
    """Whether the installed stable-diffusion.cpp builds are only for makers without a card
    here."""
    from localm import hwdetect
    from localm.media.sdcpp import runtime
    det = hwdetect.detect()
    cards = hwdetect.separate_card_vendors(det) if det.probe_ok else []
    makers = {"cuda": "nvidia", "rocm": "amd"}
    have = [b for b in runtime.BACKENDS if runtime.installed(b)]
    return bool(have and cards) and all(b in makers and makers[b] not in cards for b in have)


def _pytorch() -> bool:
    """Exchange the PyTorch of the install, or record it for the next start when a program
    holds it (True). Exits non-zero when it fails; the old one is then in place."""
    from rich.markup import escape

    from localm import _version, updater, updater_components as uc
    console.print("[bold]PyTorch for HuggingFace models[/bold]")
    root = updater.repo_root()
    plan = uc.plan_torch_for_card(root)
    if not plan["update"]:
        return False
    uc.write_pending([plan], root=root, version=_version.read_version(),
                     repair=True, new_maker=True)
    if uc.torch_holders(root):
        return True
    status = uc.finish_pending(say=lambda m: console.print(f"[dim]{escape(m)}[/dim]")) or {}
    if status.get("state") not in ("updated", "current"):
        console.print(f"[red]Not finished:[/red] {escape(str(status.get('note')))}")
        sys.exit(1)
    return False
