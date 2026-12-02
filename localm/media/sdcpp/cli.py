# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm setup-sdcpp``: install the stable-diffusion.cpp runtime used by the
native image backend."""

from __future__ import annotations

import sys

import click

from . import pins, runtime


@click.command("setup-sdcpp")
@click.option("--backend", "backend", default="auto", show_default=True,
              type=click.Choice(["auto", *runtime.BACKENDS], case_sensitive=False),
              help="Runtime build to install. 'auto' picks the best one for this machine "
                   "and falls back to vulkan, then cpu, if it does not load.")
@click.option("--force", is_flag=True, help="Reinstall even when already installed.")
@click.option("--status", is_flag=True, help="Show what is installed and exit.")
@click.option("--yes", "-y", "assume_yes", is_flag=True,
              help="Non-interactive: ask nothing. The Microsoft Visual C++ "
                   "Redistributable is then not offered when Windows lacks it.")
def main(backend: str, force: bool, status: bool, assume_yes: bool = False) -> None:
    """Install the native image generation runtime (stable-diffusion.cpp)."""
    from localm.console import SafeConsole as Console
    from rich.markup import escape
    console = Console()
    if status:
        plat = runtime.platform_key()
        console.print(f"stable-diffusion.cpp {pins.TAG} (commit {pins.COMMIT[:7]})")
        console.print(f"Platform: {plat or 'unsupported'}; recommended backend: "
                      f"{runtime.recommended_backend() if plat else '-'}")
        if plat and (note := runtime.backend_note()):
            console.print(f"[yellow]{escape(note)}[/yellow]")
        for b in runtime.available_backends(plat):
            rt = runtime.installed(b)
            failed = runtime.load_test_failed(b)
            if rt is not None:
                devs = ", ".join(f"{n} ({d})" for n, d in rt.devices) or "no devices recorded"
                console.print(f"  {b}: installed at {escape(str(rt.path))} - {escape(devs)}")
            elif failed:
                console.print(f"  {b}: did not load here ({escape(failed)})")
            else:
                console.print(f"  {b}: not installed")
        return
    def confirm(text: str) -> bool:
        return click.confirm(text, default=True)
    ask = (confirm if not assume_yes and sys.stdin is not None and sys.stdin.isatty()
           else None)
    try:
        rt = runtime.provision(backend, force=force, ask=ask,
                               on_progress=lambda m: console.print(f"[dim]{escape(m)}[/dim]"))
    except runtime.VcRuntimeMissingError as e:
        from localm.setup_spec import VC_RUNTIME_ABSENT_EXIT
        console.print(f"[yellow]The stable-diffusion.cpp runtime was not installed: "
                      f"{escape(str(e))}[/yellow]")
        sys.exit(VC_RUNTIME_ABSENT_EXIT)
    except runtime.ProvisionError as e:
        console.print(f"[red]Could not install the stable-diffusion.cpp runtime: {escape(str(e))}[/red]")
        sys.exit(1)
    console.print(f"[green]The {runtime.RUNTIME_LABEL} is installed ({rt.backend}) at "
                  f"{escape(str(rt.path))}[/green]")
