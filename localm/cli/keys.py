# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import sys
import time
from datetime import datetime

import click

from localm.coder_started import stop_unasked_change

from ._core import HELP_REQUESTED, console, main
from .errors import _note_env_override


# ------------------------------------------------------------------ #
#  API key management                                                  #
# ------------------------------------------------------------------ #

def _mask_key(key: str) -> str:
    """Show enough of a key to recognise it without leaking the whole secret to
    a terminal log or screen-share. Short keys are fully masked."""
    key = key.strip()
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"


def _stdin_is_interactive() -> bool:
    """True when stdin is a terminal a person can answer at
    (``bugreport.stdin_is_interactive``: on Windows also a console, which the
    NUL device is not). False for piped or redirected input, the null device
    and a closed stdin."""
    from localm.bugreport._common import stdin_is_interactive
    return stdin_is_interactive()


def _refuse_unattended_last_key_removal(action: str) -> None:
    """Exit 1 unless stdin is an attached terminal. Called before *action* when
    it would leave no API key configured (``auth.removal_leaves_no_key``); a
    piped answer and ``--yes`` do not waive it. The caller then asks for the
    confirmation even under ``--yes``."""
    if _stdin_is_interactive():
        return
    console.print(
        f"[red]Refusing to {action}:[/red] it removes the last API key and "
        "returns the server to open mode, so it needs the owner at an "
        "interactive terminal. Piped input and --yes from a script are not "
        "accepted.")
    sys.exit(1)


def _keyless_locked_text():
    """Why a server with no key refuses requests (require_auth is on, or the
    config file cannot be read), or None when it is in open mode."""
    from localm import auth
    required, unreadable = auth.require_auth_state()
    if unreadable:
        return auth.config_unreadable_detail()
    if required:
        return ("require_auth is on, so the server refuses every protected "
                "request until a key is set ('localm key generate').")
    return None


def _fmt_ts(ts) -> str:
    """A readable local timestamp for a single-line message (the 'key create'
    confirmation), or '-' when unset. Full precision, unlike the table
    columns."""
    if ts is None:
        return "-"
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return "-"


def _fmt_age(seconds) -> str:
    """A coarse human duration (Ns / Nm / NhMMm / Nd), matching
    localm.cli.models._fmt_age's granularity: this is "how long", not a
    stopwatch."""
    s = int(max(0, seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m"
    return f"{s // 86400}d"


def _fmt_since(ts) -> str:
    """Compact elapsed-time for a 'key list' table column (Age/Used) - '-' when
    unset. An absolute timestamp does not fit alongside five other columns at a
    normal terminal width; see _fmt_ts for the single-line form. No 'ago'
    suffix - the column header (Age/Used) already supplies that context."""
    if ts is None:
        return "-"
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        return "-"
    return _fmt_age(time.time() - ts)


def _fmt_expires(ts) -> str:
    """Compact expiry for the 'key list' table: 'never' (no deadline), 'in
    <time left>' (still valid; from an hour up rounded to the nearest hour, from
    24 hours up in whole days), or 'expired'. list_keys() does not filter expired keys
    out, so this column is what distinguishes a dead key from a live one."""
    if ts is None:
        return "never"
    try:
        ts = float(ts)
    except (TypeError, ValueError):
        return "-"
    delta = ts - time.time()
    if delta < 0:
        return "[red]expired[/red]"
    minutes, hours = round(delta / 60), round(delta / 3600)
    if hours >= 24:
        return f"in {hours // 24}d"
    if minutes >= 60:
        return f"in {hours}h"
    return f"in {minutes}m" if minutes else f"in {int(delta)}s"




@main.group("key")
@click.pass_context
def key_group(ctx):
    """View and manage the API key that protects localm's HTTP surface.

    localm has no accounts: "auth" is one shared owner key, presented as
    'Authorization: Bearer <key>'. With no key the server runs open (loopback
    dev); set one to require it. You can also mint named, scope-limited keys for
    clients that should only do part of what the owner can.

    \b
    Examples:
      localm key show
      localm key generate
      localm key create dashboard --scope models:read
    """
    if ctx.invoked_subcommand != "list" and not ctx.meta.get(HELP_REQUESTED):
        stop_unasked_change()




@key_group.command("show")
@click.option("--reveal", is_flag=True,
              help="Print the full key instead of a masked preview.")
def key_show(reveal):
    """Show the active owner key (masked), or whether the server is keyed
    without one, locked by require_auth with no key, or in 'open mode'."""
    from localm import auth
    active = auth.get_api_key()
    if not active and auth.any_key_configured():
        console.print("[yellow]no owner key[/yellow] - named keys, or a key file "
                      "that cannot be read, are configured, so the server "
                      "requires a key ('localm key list' shows named keys).")
        return
    if not active:
        locked = _keyless_locked_text()
        if locked:
            console.print(f"[yellow]no API key set[/yellow] - {locked}")
        else:
            console.print("[yellow]open mode[/yellow] - no API key set; the server "
                          "accepts unauthenticated requests.")
        return
    from rich.markup import escape

    env_key = os.environ.get(auth.ENV_VAR)
    from_env = bool(env_key and env_key.strip())
    source = f"{auth.ENV_VAR} env" if from_env else "auth.key file"
    shown = active if reveal else _mask_key(active)
    # escape(): unlike key_set's argument, this value can bypass set_api_key's
    # _KEY_CHARSET gate entirely - get_api_key() reads LOCALM_API_KEY or a
    # hand-edited auth.key file, neither of which is validated.
    console.print(f"API key [dim](from {source})[/dim]:")
    console.print(f"  [bold]{escape(shown)}[/bold]")
    if from_env:
        console.print(f"[dim]{auth.ENV_VAR} overrides the stored auth.key file "
                      "while it is set.[/dim]")




@key_group.command("generate")
def key_generate():
    """Generate a new random owner key, persist it, and print it once."""
    from localm import auth
    from rich.markup import escape

    key = auth.regenerate_key()
    console.print("[green]New API key (shown once - copy it now):[/green]")
    console.print(f"  [bold]{escape(key)}[/bold]")
    console.print("[dim]Clients send it as: Authorization: Bearer <key>[/dim]")
    _note_env_override("is set and overrides this stored key until it is unset.")




@key_group.command("set")
@click.argument("key")
def key_set(key):
    """Persist a specific owner KEY (use 'generate' for a random one)."""
    from localm import auth
    from rich.markup import escape

    if not key or not key.strip():
        raise click.ClickException("Key must be non-empty.")
    try:
        auth.set_api_key(key)
    except ValueError as e:
        # set_api_key rejects a key that is too short or uses characters an HTTP
        # header cannot carry. Presented as a clean CLI error; letting the
        # ValueError escape routes it to the crash/bug-report handler, which asks
        # the user to report their own typo as a localm bug.
        raise click.ClickException(str(e)) from e
    # escape(): set_api_key succeeding above proves `key` already matched
    # _KEY_CHARSET (letters/numbers/-/_), so no bracket can reach here. Escaped
    # anyway rather than relying on that gate staying in place.
    console.print(f"[green]✓[/green] API key set "
                  f"[dim]({escape(_mask_key(key))})[/dim]")




def _say_not_cleared(failed: list) -> None:
    """Print what ``auth.clear_api_key`` could not remove."""
    from rich.markup import escape
    # A security step that FAILED must never report success. The underlying
    # warnings go to debuglog only, so without this the user would see a
    # green tick while the key on disk still granted access.
    console.print("[red]x[/red] API key NOT fully cleared - credentials may "
                  "still grant access:")
    # The CLI is a LOCAL surface: the user owns this machine and needs the
    # path and the OS error to fix it by hand. The HTTP route shows only
    # "what" (see clear_api_key's docstring).
    for item in failed:
        console.print(f"  [yellow]-[/yellow] {escape(item['what'])}: "
                      f"{escape(item['path'])} ({escape(item['error'])})")
    console.print("[dim]Delete the listed file(s) by hand (not the saved keys file, "
                  "which holds yours too), then run 'localm key clear' again.[/dim]")


def _say_sessions(revoked) -> None:
    """Print what ``sessions.revoke_all`` did: *revoked* sessions, or None when the
    store could not be written."""
    from rich.markup import escape
    from localm import sessions
    if revoked is None:
        # Live sessions REMAIN live: a leftover owner cookie keeps full ADMIN
        # access once any key is configured again.
        console.print("[red]x[/red] Browser sessions were NOT signed out - a "
                      "signed-in browser may still have access:")
        console.print(f"  [yellow]-[/yellow] {escape(str(sessions.sessions_file()))}")
        console.print("[dim]Re-run 'localm key clear' once that file is "
                      "writable, or delete it by hand.[/dim]")
    elif revoked:
        console.print("[dim]Browser sessions were signed out.[/dim]")


def _leftovers() -> list[str]:
    """What an earlier clear can have left with no key set, in words."""
    from localm import auth, model_source_credentials, sessions
    left = []
    if sessions.any_stored():
        left.append("browsers that are signed in")
    saved, read_ok = model_source_credentials.own_credential_names()
    if saved or not read_ok:
        left.append("Claude and OpenAI keys saved by removed LocaLM keys")
    if auth.owner_kdf_file().exists():
        left.append("the records of an owner key")
    return left


def _clear_leftovers(yes: bool) -> None:
    """With no key set, remove what an earlier clear could not (:func:`_leftovers`),
    after asking unless *yes*. Safe to repeat. Says what it removed or could not
    remove."""
    from localm import auth, sessions
    from localm.debuglog import logger
    left = _leftovers()
    if not left:
        return
    console.print(f"No API key is set here. Left from before: {', '.join(left)}. A server "
                  "that has its key from LOCALM_API_KEY loses its browser sign-ins too, and "
                  "its key then counts as a new one.")
    if not yes and not click.confirm("Remove them?"):
        console.print("[dim]Kept.[/dim]")
        return
    if auth.any_key_configured():
        console.print("[yellow]A key was set in the meantime, so nothing was removed.[/yellow]")
        return
    try:
        removed = auth.drop_dead_own_keys()
    except Exception as e:
        # clear_api_key meets the same failure next and returns it.
        logger.debug("saved provider keys not removed yet (%s)", type(e).__name__)
        removed = 0
    failed = auth.clear_api_key()
    revoked = sessions.revoke_all()
    if failed:
        _say_not_cleared(failed)
    if removed:
        console.print("[dim]Removed the Claude and OpenAI keys that removed LocaLM "
                      "keys had saved.[/dim]")
    _say_sessions(revoked)


@key_group.command("clear")
@click.option("-y", "--yes", is_flag=True,
              help="Skip the confirmation prompt (not for removing the last key).")
def key_clear(yes):
    """Remove the owner key and every named key, returning the server to open mode.

    Removing the last key needs an interactive terminal and always asks, --yes
    included; piped input is refused."""
    from localm import auth, sessions
    if not auth.any_key_configured():
        _clear_leftovers(yes)
        locked = _keyless_locked_text()
        console.print(f"[dim]No API key set; {locked}[/dim]" if locked else
                      "[dim]No API key set (already open mode).[/dim]")
        return
    last = auth.removal_leaves_no_key(clear_all=True)
    if last:
        _refuse_unattended_last_key_removal("clear the API key")
    if (not yes or last) and not click.confirm(
            "Clear the owner key and delete every named key? The server will "
            "then accept unauthenticated requests (unless require_auth is on)"):
        console.print("[dim]Cancelled.[/dim]")
        return
    failed = auth.clear_api_key()
    # A browser owner session carries its own ADMIN scope snapshot and survives a
    # key roll (sessions are decoupled from the key value), so a leftover owner
    # cookie would keep full access after the key is gone, defeating the clear
    # when require_auth is on. Sign every browser session out here, mirroring
    # /api/auth/key/clear. Device bearer KEYS live in the keystore and are
    # untouched.
    revoked = sessions.revoke_all()
    if failed:
        _say_not_cleared(failed)
    elif revoked is not None:
        locked = _keyless_locked_text()
        console.print(f"[green]✓[/green] API key cleared - {locked or 'open mode.'}")
    _say_sessions(revoked)
    _note_env_override("is still set, so a key remains active from the environment.")




@key_group.command("recover")
def key_recover():
    """Recover owner access after a lockout (run LOCALLY on the server machine).

    Mints a FRESH owner key and prints it once - use this when you have lost the
    owner key but still need to manage the server. Existing scoped DEVICE keys are
    untouched, so devices keep working; only the owner credential is rotated. Live
    browser (cookie) sessions are signed out too, so a captured owner cookie cannot
    outlive the recovery. The local CLI is the trusted recovery path, so this does
    not require the old key. To instead drop all auth and return to open
    mode, use 'key clear'."""
    from localm import auth, sessions
    from rich.markup import escape

    had = auth.get_api_key() is not None
    key = auth.regenerate_key()
    # regenerate_key leaves browser sessions alone (a GUI key roll must not log
    # the browser out), but recovery is the compromise path. An owner cookie
    # carries its own ADMIN snapshot and is exempt from the keystore recheck, so
    # it would survive the rotation unless dropped here. Revoke every session
    # (NOT inside regenerate_key, which keeps the GUI's survive-a-roll behavior
    # intact), mirroring /api/auth/key/clear. Device bearer KEYS in the keystore
    # are untouched.
    revoked = sessions.revoke_all()
    console.print("[green]Owner access recovered. New owner key (shown once - "
                  "copy it now):[/green]")
    console.print(f"  [bold]{escape(key)}[/bold]")
    console.print("[dim]Clients send it as: Authorization: Bearer <key>[/dim]")
    if had:
        console.print("[dim]The previous owner key no longer works; scoped device "
                      "keys are unchanged.[/dim]")
    if revoked is None:
        # This command's whole purpose is locking a compromised owner OUT, and
        # unlike 'key clear' it always configures a NEW key - so a surviving
        # ADMIN cookie is not inert residue, it resolves immediately against the
        # fresh key and keeps full access.
        #
        # Reported, not raised, and the exit code stays 0 - matching the
        # credential half of `key clear` and the HTTP route (200 with
        # cleared:false). The new key is printed above and IS usable.
        console.print("[red]x[/red] Browser sessions were NOT signed out, so a "
                      "captured session cookie may still have access:")
        console.print(f"  [yellow]-[/yellow] {escape(str(sessions.sessions_file()))}")
        console.print("[dim]Delete that file by hand, then re-run "
                      "'localm key recover' to confirm.[/dim]")
    elif revoked:
        console.print("[dim]Browser sessions were reset; sign in again with the "
                      "new key.[/dim]")
    _note_env_override("is set and overrides this stored key until it is unset.")


@key_group.command("list")
def key_list():
    """List named, scope-limited keys (metadata only - never the secret)."""
    from localm import auth
    keys = auth.list_keys()
    if not auth.keystore_readable():
        name = auth.keystore_file().name
        if not keys:
            raise click.ClickException(
                f"{name} exists but could not be read as a JSON list of key "
                f"records, so its keys cannot be listed. Fix or remove it "
                f"(deleting it resets to no scoped keys).")
        console.print(f"[yellow]Warning: {name} holds entries that are not key "
                      f"records; they are skipped below. Fix or remove them.[/yellow]")
    if not keys:
        console.print("[dim]No named keys. Mint one:  "
                      "localm key create <name> --scope <scope>[/dim]")
        return
    # escape(): Table.add_row() parses "[...]" as Rich markup on a plain string
    # cell exactly like Console.print() does - a bracketed cell either loses its
    # bracketed span or has it consumed as a style directive. `name` is the
    # sharpest case: create_key() only strips it, it is never restricted to a
    # safe character class.
    from rich.markup import escape
    from rich.table import Table
    table = Table(header_style="bold cyan")
    table.add_column("ID", style="bold")
    table.add_column("Name")
    table.add_column("Scopes")
    table.add_column("Chat")
    table.add_column("FS access")
    table.add_column("RAG roots")
    table.add_column("My keys")
    table.add_column("Age")
    table.add_column("Expires")
    table.add_column("Used")
    for k in keys:
        rag_roots = k.get("rag_roots", [])
        table.add_row(escape(str(k.get("id", ""))), escape(str(k.get("name", ""))),
                      ", ".join(escape(s) for s in k.get("scopes", [])),
                      "yes" if k["can_chat"] else "no",
                      escape(str(k.get("fs_access", "none"))),
                      (", ".join(escape(r) for r in rag_roots)
                       if rag_roots else "(unrestricted)"),
                      "yes" if k.get("owner_provider_keys") else "no",
                      _fmt_since(k.get("created")),
                      _fmt_expires(k.get("expires")),
                      _fmt_since(k.get("last_used")))
    console.print(table)




@key_group.command("create")
@click.argument("name")
@click.option("-s", "--scope", "scopes", multiple=True, required=True,
              help="A capability scope to grant (repeatable).")
@click.option("--fs-access", "fs_access",
              type=click.Choice(["none", "host"]), default="none",
              show_default=True,
              help="Host filesystem reach: none (device upload only) or host (the "
                   "whole server disk). Defaults to none so a shared key cannot "
                   "browse your disk.")
@click.option("--rag-root", "rag_roots", multiple=True,
              help="A folder this key may index/query via RAG (repeatable). "
                   "Setting this CONFINES the key's RAG reach to exactly these "
                   "folders instead of your home dir + working dir + configured "
                   "allowed roots. Omit to leave the key unrestricted (falls back "
                   "to the global RAG indexing policy, same as today).")
@click.option("--expires-in", "expires_in", type=float, default=None,
              help="Expire this key after N seconds from now (e.g. 3600 for "
                   "1 hour, 86400 for 1 day). Omit for a key that never expires.")
@click.option("--allow-privileged", "allow_privileged", is_flag=True, default=False,
              help="Allow granting privileged scopes (admin, keys:admin, "
                   "plugins:admin, config:write, coder:full) to this key. "
                   "Refused by default so a routine 'key create' cannot mint "
                   "an owner-equivalent credential; pass this to mint one "
                   "deliberately instead of always reaching for the wildcard "
                   "owner key.")
@click.option("--allow-owner-provider-keys", "owner_provider_keys", is_flag=True,
              default=False,
              help="Let this key's coder sessions and jobs use your Claude and "
                   "OpenAI keys, billed to you, when its holder has not saved one. "
                   "Off by default.")
@click.option("--memory", type=click.Choice(["own", "owner"]), default="own", show_default=True,
              help="Whose memory it uses: its own, or yours (for your own phone or second computer).")
def key_create(name, scopes, fs_access, rag_roots, expires_in, allow_privileged,
               owner_provider_keys, memory):
    """Mint a named key limited to SCOPES; print the secret once.

    Privileged scopes (admin, keys:admin, plugins:admin, config:write,
    coder:full) are refused unless --allow-privileged is given, so a routine
    mint can never escalate itself by accident.

    --fs-access grants host filesystem reach (default none). The owner key always
    has full host access; this is how you let (or deny) a shared device key browse
    the server disk.

    --rag-root grants a per-key RAG-indexing folder allowlist (repeatable, default
    unrestricted). The owner key is never confined by this; use it to hand a
    shared key access to specific document folders only.

    --expires-in sets a relative time-to-live in seconds from now. Omit for a
    key that never expires.
    """
    from localm import auth
    from localm import scopes as S
    from localm.config import ConfigUnreadable
    from rich.markup import escape

    expires = time.time() + expires_in if expires_in is not None else None
    was_keyless = not auth.any_key_configured()
    mgr = None
    plugin_scopes: set = set()
    try:
        from localm.plugins.engine import PluginManager
        mgr = PluginManager(None)
        plugin_scopes = mgr.installed_scopes()
    except Exception as e:
        console.print("[yellow]Note:[/yellow] the installed plugins could not be "
                      f"read, so only localm's own scopes are known: {escape(str(e))}")
    try:
        rec = auth.create_key(name, list(scopes), allow_privileged=allow_privileged,
                              fs_access=fs_access,
                              rag_roots=list(rag_roots) or None,
                              expires=expires, plugin_scopes=plugin_scopes,
                              owner_provider_keys=owner_provider_keys, memory=memory)
    except PermissionError:
        refused = [s for s in S.normalize(scopes) if s in S.PRIVILEGED_SCOPES]
        console.print(f"[red]Refusing to grant privileged scope(s): "
                      f"{', '.join(escape(s) for s in refused)}.[/red] To mint the "
                      "key anyway, run the command again with --allow-privileged.")
        sys.exit(1)
    except (ValueError, ConfigUnreadable) as e:
        # escape(): a ValueError for an unknown scope embeds the caller's raw
        # --scope text verbatim ("Unknown scope(s): ...") - that text failed
        # validation, so it is not restricted to any safe character class.
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    # rec['name'] is not checked against a character class - create_key() only
    # strips it - and neither is rec['rag_roots'], since norm_rag_roots() only
    # de-dupes and strips. rec['scopes'], rec['fs_access'] and priv_granted are
    # each validated/clamped earlier (is_valid_scope, the --fs-access
    # click.Choice, PRIVILEGED_SCOPES) and escaped anyway rather than relying on
    # that staying true.
    rag_note = (f"; rag-roots {', '.join(escape(r) for r in rec['rag_roots'])}"
                if rec.get("rag_roots") else "")
    expires_note = (f"; expires {_fmt_ts(rec['expires'])}"
                     if rec.get("expires") else "")
    priv_granted = [s for s in rec["scopes"] if s in S.PRIVILEGED_SCOPES]
    priv_note = (f"; [yellow]privileged:[/yellow] "
                 f"{', '.join(escape(s) for s in priv_granted)}"
                 if priv_granted else "")
    console.print(f"[green]New key '{escape(rec['name'])}' "
                  f"({', '.join(escape(s) for s in rec['scopes'])}; "
                  f"fs-access {escape(rec['fs_access'])}"
                  f"{rag_note}{expires_note}{priv_note}) - shown once:[/green]")
    console.print(f"  [bold]{escape(rec['key'])}[/bold]")
    if rec["owner_provider_keys"]:
        console.print("This key may use your Claude and OpenAI keys.")
    if not rec["can_chat"]:
        console.print("This key cannot chat. To let it chat, run:  "
                      f"localm key chat {escape(rec['id'])} on")
    console.print(f"[dim]id {escape(rec['id'])}; revoke with: "
                  f"localm key rm {escape(rec['id'])}[/dim]")
    if not auth.get_api_key():
        why = ("no owner key is set, and this key turns authentication on: the web "
               "GUI and the API now ask for a key, and this scoped key is the only "
               "one that exists. Set an owner key first to keep full access:"
               if was_keyless else
               "no owner key is set, so only the named keys work. Set an owner key "
               "to have full access:")
        console.print(f"[yellow]Note:[/yellow] {why}  [bold]localm key generate[/bold]")
    # Catch at grant: if this key unlocks a plugin the host cannot serve yet
    # (not installed, or missing its pip extras), say so right here.
    warns, fixes = [], []
    try:
        if mgr is not None:
            warns = mgr.scope_deps_warnings(list(scopes))
            fixes = mgr.scope_fix_commands(list(scopes))
    except Exception:
        warns, fixes = [], []
    for w in warns:
        # escape(): built from an installed plugin's own manifest fields
        # (name/scope), which are not restricted to a safe character class.
        console.print(f"[yellow]Note:[/yellow] {escape(w)}")
    for command in fixes:
        console.print(f"[dim]To fix it, run on this machine:  {escape(command)}[/dim]")




@key_group.command("chat")
@click.argument("key_id")
@click.argument("switch", type=click.Choice(["on", "off"]))
def key_chat(key_id, switch):
    """Let a named key chat, or stop it (IDs: 'localm key list').

    Nothing else about the key changes, and a phone or browser that is signed in
    with it does not have to sign in again."""
    from localm import auth
    from localm.config import ConfigUnreadable
    from rich.markup import escape

    problems: list = []
    try:
        changed = auth.set_key_chat(key_id, switch == "on", problems)
    except (ValueError, ConfigUnreadable) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    if changed is None:
        console.print(f"[red]No such key:[/red] {escape(key_id)}")
        sys.exit(1)
    console.print(f"[green]✓[/green] {escape(key_id)} "
                  f"{'can chat now' if changed['can_chat'] else 'cannot chat any more'}.")
    for problem in problems:
        console.print(f"[yellow]{escape(problem)}[/yellow]")




@key_group.command("change")
@click.argument("key_id")
@click.option("--name", default=None, help="Its new name.")
@click.option("-s", "--scope", "scopes", multiple=True,
              help="A capability scope (repeatable). The scopes given replace the ones it has.")
@click.option("--expires-in", "expires_in", type=float, default=None,
              help="Expire this key after N seconds from now.")
@click.option("--never-expires", is_flag=True, default=False, help="Let it work for ever.")
@click.option("--allow-privileged", "allow_privileged", is_flag=True, default=False,
              help="Allow giving it a privileged scope (admin, keys:admin, plugins:admin, "
                   "config:write, coder:full) that it does not have yet.")
@click.option("--memory", type=click.Choice(["own", "owner"]), default=None,
              help="Whose memory it uses: its own, or yours.")
@click.option("--fs-access", "fs_access", type=click.Choice(["none", "host"]), default=None,
              help="Whether it may use the files on this computer: none, or host for all.")
@click.option("--rag-root", "rag_roots", multiple=True,
              help="A folder for Knowledge (repeatable). The folders given replace the ones it has.")
@click.option("--general-folders", is_flag=True, default=False,
              help="No folders of its own for Knowledge: the general rule counts.")
@click.option("--allow-owner-provider-keys/--no-owner-provider-keys", "owner_provider_keys", default=None,
              help="Whether its coder sessions and jobs may use your Claude and OpenAI keys.")
def key_change(key_id, name, scopes, expires_in, never_expires, allow_privileged, memory,
               fs_access, rag_roots, general_folders, owner_provider_keys):
    """Change a named key (IDs: 'localm key list').

    What is not given stays. A phone or browser that is signed in with the key does not
    have to sign in again. When the key loses a scope other than chat or reaches less than
    before, what runs under it ends."""
    from localm import auth
    from localm.config import ConfigUnreadable
    from rich.markup import escape

    if expires_in is not None and never_expires:
        raise click.UsageError("Give --expires-in or --never-expires, not both.")
    if rag_roots and general_folders:
        raise click.UsageError("Give --rag-root or --general-folders, not both.")
    wanted: dict = {}
    if name is not None:
        wanted["name"] = name
    if scopes:
        wanted["scopes"] = list(scopes)
    if memory is not None:
        wanted["memory"] = memory
    if fs_access is not None:
        wanted["fs_access"] = fs_access
    if rag_roots or general_folders:
        wanted["rag_roots"] = list(rag_roots)
    if owner_provider_keys is not None:
        wanted["owner_provider_keys"] = owner_provider_keys
    if never_expires:
        wanted["expires"] = None
    elif expires_in is not None:
        wanted["expires"] = time.time() + expires_in
    if not wanted:
        raise click.UsageError("Give at least one thing to change (localm key change --help).")
    try:
        from localm.plugins.engine import PluginManager
        plugin_scopes = PluginManager(None).installed_scopes()
    except Exception as e:
        plugin_scopes = set()
        console.print("[yellow]Note:[/yellow] the installed plugins could not be "
                      f"read, so only localm's own scopes are known: {escape(str(e))}")
    problems: list = []

    def change(last_admin_ok=False):
        return auth.change_key(key_id, **wanted, allow_privileged=allow_privileged,
                               plugin_scopes=plugin_scopes, last_admin_ok=last_admin_ok,
                               problems=problems)
    try:
        try:
            changed = change()
        except auth.LastAdminKey as e:
            if not click.confirm(f"{e} Change it?"):
                console.print("[dim]Cancelled.[/dim]")
                return
            changed = change(last_admin_ok=True)
    except PermissionError as e:
        console.print(f"[red]{escape(str(e))}[/red] To give it anyway, run the command "
                      "again with --allow-privileged.")
        sys.exit(1)
    except (ValueError, ConfigUnreadable) as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    if changed is None:
        console.print(f"[red]No such key:[/red] {escape(key_id)}")
        sys.exit(1)
    console.print(f"[green]✓[/green] {escape(changed['name'] or key_id)}: "
                  f"{escape(', '.join(changed['scopes']) or 'no scopes')}; "
                  f"expires {_fmt_ts(changed['expires']) if changed['expires'] else 'never'}.")
    for problem in problems:
        console.print(f"[yellow]{escape(problem)}[/yellow]")


@key_group.command("rm")
@click.argument("key_id")
@click.option("-y", "--yes", is_flag=True,
              help="Skip the confirmation prompt (not for removing the last key).")
def key_rm(key_id, yes):
    """Revoke a named key by ID (see 'localm key list').

    Revoking the last key needs an interactive terminal and always asks, --yes
    included; piped input is refused."""
    from localm import auth
    from localm.config import ConfigUnreadable
    from rich.markup import escape

    last = auth.removal_leaves_no_key(revoke_id=key_id)
    if last:
        _refuse_unattended_last_key_removal(f"revoke named key '{escape(key_id)}'")

    # click.confirm() goes through Click's own prompt, not Rich, so key_id is NOT
    # escaped here: escape() would show a literal backslash to the user instead
    # of protecting anything.
    if (not yes or last) and not click.confirm(f"Revoke named key '{key_id}'?"):
        console.print("[dim]Cancelled.[/dim]")
        return
    # key_id is an unvalidated CLI argument, only ever compared by equality
    # against stored records - escape it for both console.print() sites below.
    try:
        problems: list = []
        revoked = auth.revoke_key(key_id, problems=problems)
    except ConfigUnreadable as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        sys.exit(1)
    if revoked:
        console.print(f"[green]✓[/green] Revoked {escape(key_id)}.")
        for problem in problems:
            console.print(f"[red]{escape(problem)}[/red]")
        if problems:
            sys.exit(1)
    else:
        console.print(f"[red]No such key:[/red] {escape(key_id)}")
        sys.exit(1)
