# SPDX-License-Identifier: AGPL-3.0-or-later
import sys

import click

from ._core import console, main


@main.group("tls")
def tls_group():
    """The local certificate authority (CA) behind localm's built-in HTTPS.

    \\b
    Examples:
      localm tls regenerate-ca
    """


@tls_group.command("regenerate-ca")
@click.option("--yes", "-y", is_flag=True, help="Do not ask first.")
def tls_regenerate_ca(yes):
    """Make a new local CA, replacing the one in <data dir>/tls.

    Every device that trusted the old CA (a phone, another computer) stops
    trusting localm until it trusts the new one. The old ca.crt and ca.key are
    kept in an old-ca-<date> folder inside <data dir>/tls. A running localm
    uses the new CA after it restarts."""
    from rich.markup import escape

    from localm import tls
    from localm.config import home_dir
    home = home_dir()
    console.print(
        "This makes a new local CA for localm's HTTPS. Every device that trusted the "
        "old one must trust the new one: open "
        "https://<this computer>:<port>/localm-ca.crt on each device and trust it "
        f"again. The old files are kept in {escape(str(tls.tls_dir(home)))}.")
    if not yes:
        from localm.bugreport import stdin_is_interactive
        if not stdin_is_interactive():
            console.print("[red]Not changed: confirm at a terminal, or pass --yes.[/red]")
            sys.exit(1)
        if not click.confirm("Make a new CA?", default=False):
            console.print("[dim]Not changed.[/dim]")
            sys.exit(1)
    try:
        kept = tls.regenerate_ca(home)
    except OSError as e:
        console.print(f"[red]Could not make a new CA: {escape(str(e))}[/red]")
        sys.exit(1)
    console.print(f"[green]Made a new CA[/green] in {escape(str(tls.tls_dir(home)))}.")
    if kept is not None:
        console.print(f"The old CA is in {escape(str(kept))}.")
    console.print("Restart localm if it is running, then trust the new CA on each device.")
