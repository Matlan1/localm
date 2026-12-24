# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm setup-card``: set up what does not use the graphics card of this PC."""

import subprocess
import sys

import click

from ._core import console, main

#: What a runtime for the backend downloads, in GB.
_RUNTIME_GB = {"cuda": 0.8, "amd-rocm": 0.6, "hip": 0.5, "sycl": 0.2, "vulkan": 0.1}
_GPU_KEYS = {"main_gpu_index": "Main GPU", "gpu_split_indices": "GPU split",
             "gpu_split_ratios": "GPU split shares"}


@main.command("setup-card")
@click.option("--yes", "-y", is_flag=True, help="Do it without asking.")
@click.option("--later", is_flag=True,
              help="Not now: say nothing more about it until the cards or the parts change.")
def setup_card(yes: bool, later: bool) -> None:
    """Set LocaLM up for the graphics card in this PC.

    For after a change of the card: replaces the runtime, PyTorch and the engine for
    pictures where they were made for other hardware. Shows what it will do and asks.
    What works is left as it is.
    """
    from rich.markup import escape

    from localm import card_fit, hwdetect, selfcmd
    from localm.config import DEFAULT_CONFIG, load_config, update_config
    from localm.setup_llama.cli import _refuse_when_net_off
    fit = card_fit.misfit(asked=True)
    if fit is None:
        if not hwdetect.detect().probe_ok:
            console.print("[red]The graphics cards of this PC could not be read.[/red] "
                          "'localm doctor' says why.")
            sys.exit(1)
        console.print("[green]Nothing to set up:[/green] no part of LocaLM leaves a graphics "
                      "card of this PC unused because of other hardware.")
        return
    console.print(f"[yellow]{escape(fit.sentence())}[/yellow]")
    if later:
        card_fit.not_now(fit)
        console.print("LocaLM says nothing more about it until the cards or its parts change. "
                      f"To set it up then: {card_fit.COMMAND}")
        return

    cfg = load_config()
    saved = {k: name for k, name in _GPU_KEYS.items() if cfg.get(k) is not None}
    pictures = _picture_engine_is_foreign()
    backend = hwdetect.recommended_install_backend()
    console.print(f"This sets LocaLM up for your {escape(fit.card)}:")
    if fit.made_for:
        console.print(f"  - the runtime for models: {backend}, "
                      f"about {_RUNTIME_GB.get(backend, 0.1)} GB to download")
        if saved:
            console.print(f"  - back to automatic: {', '.join(saved.values())}")
    if fit.torch:
        console.print("  - PyTorch for HuggingFace models, 2 GB or more to download")
    if fit.comfy:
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

    def run(what: str, *args: str) -> None:
        console.print(f"[bold]{what}[/bold]")
        code = subprocess.run(selfcmd.argv(*args)).returncode
        if code:
            console.print(f"[red]Not finished:[/red] {what} failed (see above). The parts "
                          f"before it are done, the others are as they were. Try again: "
                          f"{card_fit.COMMAND}")
            sys.exit(code)

    if fit.made_for:
        run("The runtime for models", "setup-llama", "--backend", "auto", "--force", "--yes")
        if saved:
            update_config(lambda c: c.update(dict.fromkeys(saved)))
    restart = bool(fit.torch) and _pytorch()
    if fit.comfy:
        from localm.media import managed_comfy, source_archive
        root = managed_comfy.managed_comfy_paths().root
        commit = source_archive.tree_commit(root)
        run("PyTorch of ComfyUI", "comfy", "update", "--reinstall-requirements",
            *(["--commit", commit] if commit else []))
    if pictures:
        run("The engine for pictures and videos", "setup-sdcpp", "--yes")
    if restart:
        console.print("[yellow]Restart LocaLM to finish:[/yellow] PyTorch is in use and is "
                      "replaced at the next start.")
        return
    left = card_fit.misfit(asked=True)
    if left is not None:
        console.print(f"[red]Not finished:[/red] {escape(left.sentence())}")
        sys.exit(1)
    console.print(f"[green]Done.[/green] LocaLM is set up for your {escape(fit.card)}.")


def _picture_engine_is_foreign() -> bool:
    """Whether the installed stable-diffusion.cpp builds are for makers without a card
    here only, and another build is recommended."""
    from localm import hwdetect
    from localm.media.sdcpp import runtime
    have = {b for b in runtime.BACKENDS if runtime.installed(b)}
    vendors = hwdetect.named_vendors(hwdetect.detect())
    foreign = {b for b, maker in (("cuda", "nvidia"), ("rocm", "amd"))
               if b in have and maker not in vendors}
    return bool(foreign) and have == foreign


def _pytorch() -> bool:
    """Exchange the PyTorch of the install, or record it for the next start when a program
    holds it (True). Exits non-zero when it fails; the old one is then in place."""
    from rich.markup import escape

    from localm import _version, updater, updater_components as uc
    console.print("[bold]PyTorch for HuggingFace models[/bold]")
    root = updater.repo_root()
    uc.write_pending([uc.plan_torch_for_card(root)], root=root, version=_version.read_version(),
                     repair=True, new_maker=True)
    if uc.torch_holders(root):
        return True
    status = uc.finish_pending(say=lambda m: console.print(f"[dim]{escape(m)}[/dim]")) or {}
    if status.get("state") not in ("updated", "current"):
        console.print(f"[red]Not finished:[/red] {escape(str(status.get('note')))}")
        sys.exit(1)
    return False
