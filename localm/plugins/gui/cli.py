# SPDX-License-Identifier: AGPL-3.0-or-later
"""CLI for the localm GUI plugin: ``localm gui``."""

from __future__ import annotations

import atexit
import functools
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path

import click

from localm import card_fit, procs
from localm.netlisten import is_wildcard_host


def _complete_model(ctx, param, incomplete):
    try:
        from localm.config import load_registry
        return sorted(n for n in load_registry() if n.startswith(incomplete))
    except Exception:
        return []


def _report_preload_failure(console, exc: Exception) -> None:
    """The background model-preload thread's failure handler: notify the console
    AND log it. ``console.print`` alone never reaches the debug log file (it is
    not a logging call), so a preload failure with no other symptom - the user
    never explicitly tries to chat - leaves NO trace a bug report could surface.
    The log call carries the full traceback, except for a ModelRefusedError (the
    expected answer for that file), which is logged as one line."""
    console.print(f"[yellow]Background model load failed: {exc}[/yellow]")
    from localm.debuglog import logger
    from localm.inference.backends.base import ModelRefusedError
    if isinstance(exc, ModelRefusedError):
        logger.warning("background model preload refused: %s", exc)
        return
    logger.exception("background model preload failed")


def _mdns_addresses(host: str):
    """Which addresses mDNS should advertise for a bind on *host*, or None to let
    ``netname.start_advertiser`` pick this machine's LAN IPv4.

    A WILDCARD bind answers on every interface, so the LAN IPv4 that
    ``start_advertiser`` finds for itself is reachable and is the right advert -
    including for ``::``, which localm binds dual-stack (see ``netlisten``), so an
    IPv4 client resolving ``<name>.local`` genuinely connects.

    A SPECIFIC literal answers on exactly one address, and advertising any other
    one publishes a name that does not resolve to a listening socket. So that bind
    advertises ITSELF. This is also what makes ``<name>.local`` usable on a
    specific IPv6 bind, where the LAN IPv4 would be pure fiction."""
    return None if is_wildcard_host(host) else [host]


def _model_less_hint(api_mode: bool, *, installed: bool = False) -> str:
    """The console line shown next to "model:" when nothing is loaded yet. *installed*:
    there is a chat model."""
    if installed:
        return "  model: [yellow]none - " + ("a request that names a model loads it" if api_mode
                                             else "pick one on the page") + "[/yellow]"
    if api_mode:
        return ("  model: [yellow]none yet - "
                "add one with `localm pull <name>`[/yellow]")
    return "  model: [yellow]none yet - add one on the Models page[/yellow]"


def _console_url_line(api_mode: bool, base_url: str, open_url: str) -> tuple:
    """(label, url) for the line naming where to reach the running server.

    api_mode never mounts a GUI, so open_url's GUI-only additions (a
    view=models/pull deep link, a browser auto-login grant) would name a page
    that is not being served; base_url is shown instead.
    """
    if api_mode:
        return "API base", base_url
    return "Open the GUI", open_url


def _phone_lan_hint(api_mode: bool) -> str:
    """Console line recommending a network bind so a phone can reach a
    loopback-bound server."""
    alt = "" if api_mode else (" or Settings > Server & network > Bind address "
                                "(set an API key first)")
    return ("  [dim]use from your phone: bind to your network with "
            "[/dim][cyan]localm gui -H 0.0.0.0[/cyan]"
            f"[dim]{alt}; see docs/phone.md[/dim]")


def _no_model_flag_hint(api_mode: bool) -> str:
    """Console line for an explicit --no-model startup."""
    if api_mode:
        return "[dim]Starting with no model loaded.[/dim]"
    return ("[dim]Opening with no model loaded - "
            "pick one on the Models page.[/dim]")


def _empty_registry_hint(api_mode: bool, pull_spec) -> str:
    """Console line for an empty model registry at startup."""
    if api_mode:
        return ("[yellow]No models registered yet.[/yellow]"
                + (" Download starting…" if pull_spec else ""))
    return ("[yellow]No models registered yet.[/yellow] "
            "Opening the GUI - add one on the Models page"
            + (" (download starting)…" if pull_spec else "."))


def _engine_load_failed_hint(api_mode: bool) -> str:
    """Console line shown after a named model's engine construction raised."""
    if api_mode:
        return "[yellow]Continuing without a model loaded.[/yellow]"
    return ("[yellow]Opening the GUI model-less - pick a model on "
            "the Models page.[/yellow]")


# How long a self-restart resume (LOCALM_RESTART_IN_PROGRESS) waits for its
# own just-held port to free before giving up - see
# _restart_port_grace_window() below and config.pick_port's
# restart_grace_window.
_RESTART_PORT_GRACE_WINDOW_S = 4.0


def _restart_port_grace_window() -> float:
    """The restart_grace_window to pass to config.pick_port(): 0.0 (no
    grace) for an ordinary launch, _RESTART_PORT_GRACE_WINDOW_S when this
    process was re-exec'd by a server restart (LOCALM_RESTART_IN_PROGRESS).

    Reads the flag non-destructively (os.environ.get, never .pop):
    _should_auto_open_browser below is the flag's consumer and must still
    see it once the server has actually started."""
    import os
    return (_RESTART_PORT_GRACE_WINDOW_S
           if os.environ.get("LOCALM_RESTART_IN_PROGRESS") else 0.0)


def _should_auto_open_browser(no_browser: bool) -> bool:
    """Whether THIS process's own startup should auto-open a browser tab.

    False with --no-browser. Also False when this process was re-exec'd by a
    server restart (LOCALM_RESTART_IN_PROGRESS is set, by
    http_server._set_restart_env) and its value, the previous run's GUI
    surface, is anything other than "window": "browser", "1" (no surface
    recorded), or an unrecognised value; a restart that could not get its port
    back opens one all the same. Pops the variable from the environment."""
    import os
    from localm import startnotes
    restart = os.environ.pop("LOCALM_RESTART_IN_PROGRESS", None)
    moved = any(entry["kind"] == "port_moved" for entry in startnotes.notes())
    tab_reconnects = restart is not None and restart != "window" and not moved
    return (not no_browser) and (not tab_reconnects)


def _resolve_gui_launch_mode(no_browser: bool) -> tuple[bool, bool]:
    """Resolve (want_native, should_open_browser) for this process startup.

    want_native: whether to run the native OS app window on the main thread.
    True when no_browser is False and appface.native_window_available() is
    True, on a fresh launch and on a restart alike.

    should_open_browser: whether to spawn the background thread opening a browser
    tab. True only when want_native is False and _should_auto_open_browser is
    True: never with --no-browser, and on a restart only when the previous run
    showed the native app window. Pops LOCALM_RESTART_IN_PROGRESS from the
    environment."""
    from localm import appface
    want_native = (not no_browser) and appface.native_window_available()
    auto_open_browser = _should_auto_open_browser(no_browser)
    return want_native, (not want_native and auto_open_browser)


def _tray_callbacks(app, hs):
    """Build the (on_restart, on_stop) callables for the tray control surface
    (appface.start_app_face).

    Returns LAZY closures over *app*, not functools.partial-bound values:
    app.state.instance_id/instance_port are set by instances.advertise()
    inside hs.run_advertised(), which is called just below this function's
    own call site - AFTER the tray is wired, not before. A partial would
    freeze instance_id/port at None (their state at wire time); these
    closures read app.state at CALL time instead - by the time a user can
    physically click Restart/Stop, run_advertised() has long since entered
    advertise()'s context and populated both.

    appface invokes on_restart/on_stop with NO arguments
    (``threading.Thread(target=self.on_restart)``, appface.py), and both
    hs._do_restart and hs._do_shutdown are keyword-only with None defaults, so
    the instance_id has to be supplied here. A tray Restart/Stop that called
    disarm_crash_guard(instance_id=None) would clear the LEGACY unscoped marker
    (localm/bugreport/crash_guard.py's per-instance-scoping fallback) and leave
    this instance's real server-crash.<instance_id>.marker still armed, so the
    NEXT start would report a crash that never happened. The HTTP routes
    (routes/admin.py's restart/stop endpoints) pass the real instance_id the
    same way. _do_restart without its port makes _restart_argv omit ``-p``, so a
    re-exec'd server can come back on a different port, stranding the tray/GUI's
    own open window on a dead one."""
    def after_saves(action):
        """Run *action* now, or, while the app window is saving a file, after the
        window asked whether to wait for it (appface.quit_when_saved)."""
        from localm import appface
        if not appface.quit_when_saved(
                lambda: threading.Thread(target=action, daemon=True).start()):
            action()

    def on_restart():
        after_saves(lambda: hs._do_restart(
            instance_id=getattr(app.state, "instance_id", None),
            port=getattr(app.state, "instance_port", None)))

    def on_stop():
        after_saves(lambda: hs._do_shutdown(
            instance_id=getattr(app.state, "instance_id", None)))

    return on_restart, on_stop


# Upper bound on how long _console_close_cleanup blocks its caller, in
# seconds. Windows allows roughly SPI_GETHUNGAPPTIMEOUT (5s by default) after
# CTRL_CLOSE_EVENT/LOGOFF/SHUTDOWN before killing the process.
_CONSOLE_CLOSE_CLEANUP_BUDGET_S = 3.0


def _console_close_cleanup() -> None:
    """Clear this instance's crash marker, then kill any running coder
    background OS subprocess (see
    localm.plugins.coder.background.JobRegistry.shutdown_all), so
    CTRL_CLOSE_EVENT/logoff/shutdown reads to the crash-recovery watchdog as a
    clean stop, the same as Ctrl+C or the GUI Stop button.

    Only the marker is cleared up front (bugreport.clear_crash_marker): the
    native-fault trace and faulthandler stay attached through the kill and are
    released (bugreport.release_crash_trace) only if the kill finishes within
    the budget. A trace left behind is handled by the next start's
    check_and_report_prior_crash(). The crash guard is left alone when no
    instance has armed one in this process (armed_instance_id() is None).

    Runs the kill on a separate daemon thread and returns within
    _CONSOLE_CLOSE_CLEANUP_BUDGET_S seconds of being called, marker removal
    included, regardless of that thread's state. Model workers
    (GGUF/embedder/STT/HF) are not touched here; see
    localm._mp_spawn.install_parent_death_watchdog.

    Passed to winconsole.register_console_handler, whose contract requires
    the callable to be quick and never raise.
    """
    deadline = time.monotonic() + _CONSOLE_CLOSE_CLEANUP_BUDGET_S
    instance_id = None
    try:
        from localm import bugreport
        instance_id = bugreport.armed_instance_id()
        if instance_id:
            bugreport.clear_crash_marker(instance_id=instance_id)
    except Exception:
        pass

    done = threading.Event()

    def _work() -> None:
        try:
            from localm.plugins.coder.background import get_registry
            get_registry().shutdown_all()
        except Exception:
            pass
        finally:
            done.set()

    threading.Thread(target=_work, daemon=True,
                     name="localm-console-close-cleanup").start()
    if done.wait(max(0.0, deadline - time.monotonic())) and instance_id:
        try:
            from localm import bugreport
            bugreport.release_crash_trace(instance_id=instance_id)
        except Exception:
            pass


def _gui_bind_warning(host: str):
    """Warning text when the GUI binds past loopback without auth, or None when
    the bind is safe. Builds on the server's check, then escalates for the GUI:
    it also exposes the coder agent (shell + file edits). Traffic itself is
    encrypted by built-in TLS on a network bind; the warning is about the coder
    agent's reach, not about cleartext.
    """
    from localm.cli import _exposed_bind_warning
    base = _exposed_bind_warning(host)
    if base is None:
        return None
    return (
        base
        + "\n  The GUI also exposes the coder agent, which can run shell "
        "commands and edit files here - only expose it on a trusted network."
    )


def _mount_remote_gui(entry: dict) -> str | None:
    """Ask a running ``api``-mode instance to mount its GUI surface on demand.
    POSTs to its loopback ``/v1/surfaces/gui`` with the instance's own registry
    attach token (a local same-user secret). Returns None when the GUI was
    mounted, otherwise a short reason it was not: an instance entry without a
    port or token, no answer, an older localm without the endpoint (404 or 405),
    a refused token (401 or 403), or the status and ``detail`` of any other
    reply."""
    import requests
    scheme = entry.get("scheme") or "http"
    port = entry.get("port")
    token = entry.get("token")
    if not port:
        return "its instance entry has no port"
    if not token:
        return "its instance entry has no attach token"
    # Dial the loopback THAT instance bound: an IPv6-bound server does not
    # answer on the IPv4 loopback, and this call is what turns a headless
    # server into a GUI one.
    from localm.bindhost import self_connect_host, url_host
    from localm.loopback_http import direct
    url = (f"{scheme}://{url_host(self_connect_host(entry.get('host')))}"
           f":{port}/v1/surfaces/gui")
    try:
        from localm.tls import requests_verify
        verify = requests_verify(url)
    except Exception as e:
        return f"could not determine TLS verification ({type(e).__name__})"
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {token}"},
                          timeout=5, verify=verify, **direct(url))
    except requests.RequestException as e:
        return f"it did not answer ({type(e).__name__})"
    if r.status_code == 200:
        return None
    if r.status_code in (404, 405):
        return "it is an older localm that cannot mount the GUI on demand"
    if r.status_code in (401, 403):
        return f"it refused this process's attach token (HTTP {r.status_code})"
    try:
        body = r.json()
    except (ValueError, RecursionError):
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    return f"HTTP {r.status_code}: {detail}" if detail else f"HTTP {r.status_code}"


def _print_qr(url: str) -> None:
    """[PoC] Print a scannable QR of *url* to the console so a phone can open
    localm without typing the address. Experimental; 'qrcode' is a core
    dependency, so this needs no separate install. Best-effort and fully
    guarded: an unexpectedly missing dep (a broken/partial install) or a
    console that cannot render block glyphs degrades to a hint and NEVER
    breaks GUI startup. If it does not scan, your terminal's colours may be
    inverted - try a light-background terminal."""
    import io
    import sys

    from localm.console import SafeConsole as Console
    con = Console()
    try:
        import qrcode
    except ImportError:
        # qrcode is a core dependency (pyproject.toml `dependencies`), so this
        # means the install is broken/partial, not that an extra is missing.
        con.print('  [yellow][PoC][/yellow] QR unavailable: the "qrcode" '
                  'package is missing from this install ([cyan]pip install '
                  'qrcode[/cyan] to fix it)')
        return
    try:
        q = qrcode.QRCode(border=2)
        q.add_data(url)
        q.make(fit=True)
        buf = io.StringIO()
        q.print_ascii(out=buf, invert=True)   # invert scans better on dark terminals
        con.print("  [yellow][PoC - experimental][/yellow] scan to open localm on your phone:")
        # Write the block glyphs as UTF-8 bytes so a legacy console code page
        # (e.g. Windows cp1252) cannot raise UnicodeEncodeError at startup.
        data = buf.getvalue().encode("utf-8", "replace")
        out = getattr(sys.stdout, "buffer", None)
        if out is not None:
            out.write(data)
            out.flush()
        else:
            sys.stdout.write(buf.getvalue())
    except Exception:
        con.print("  [yellow][PoC][/yellow] [dim](could not render the QR in this "
                  "terminal; just open the URL above on your phone)[/dim]")


# gui options that only shape a FRESH server's bind, transport or startup: an
# attach to an existing instance cannot honor them, so passing one explicitly is
# reported as a conflict. Not listed here = compatible with an attach:
# no_browser / debug / project / force_new / isolated / keep_diagnostics,
# no_model (picks a STARTUP model only), api_mode (the attach then mounts
# nothing), the load options in _ATTACH_LOAD_OPTIONS (named as not applied), or
# value-aware (model / host / port / mode) handled below.
_ATTACH_CONFLICT_FLAGS = {
    "pull_spec": "--pull", "insecure": "--insecure",
    "no_tls": "--no-tls", "tls_cert": "--tls-cert", "tls_key": "--tls-key",
    "show_qr": "--qr",
}

# Model load options. The running server loads models with its own settings,
# so on an attach these are named as not applied (_serve_on_running).
_ATTACH_LOAD_OPTIONS = (("ctx", "--ctx"), ("gpu_layers", "--gpu-layers"),
                        ("mmproj", "--mmproj"), ("device", "--device"))


FORWARDED_EXPLICIT_KEY = "localm.gui.forwarded_explicit"


def _explicit(ctx, name: str) -> bool:
    """True when *name* came from the command line (not its default). Lets us tell
    an explicit `--port 8794` apart from the unset default so we only object to
    flags the user actually typed.

    A command that runs this one through ``ctx.invoke`` (``localm serve``) puts
    the names its own user typed in ``ctx.meta[FORWARDED_EXPLICIT_KEY]``; those
    count as explicit too."""
    from click.core import ParameterSource
    try:
        if ctx.get_parameter_source(name) == ParameterSource.COMMANDLINE:
            return True
    except Exception:
        return False
    return name in (ctx.meta.get(FORWARDED_EXPLICIT_KEY) or ())


def _existing_base_url(existing: dict) -> str:
    """The ``/v1`` base URL this machine dials to reach the instance *existing*."""
    from localm.bindhost import self_connect_host, url_host
    scheme = existing.get("scheme") or "http"
    _h = url_host(self_connect_host(existing.get("host")))
    return f"{scheme}://{_h}:{existing.get('port')}/v1"


def _running_session_mode(existing: dict):
    """The session mode (``privacy``, ``log`` or ``full``) the instance
    *existing* reports as ``effective_mode`` on ``GET /v1/config``, or None when
    it cannot be read."""
    return _running_session_modes(existing).get("effective_mode")


def _running_session_modes(existing: dict) -> dict:
    """The session modes the instance *existing* reports on ``GET /v1/config``:
    each of ``effective_mode``, ``effective_chat_mode`` and
    ``effective_coder_mode`` it answers with, lower-cased. Empty when the
    config cannot be read."""
    import requests

    from localm import tls
    from localm.auth import resolve_bearer_headers
    from localm.jsonreply import response_json
    from localm.loopback_http import direct
    url = f"{_existing_base_url(existing)}/config"
    try:
        r = requests.get(url, headers=resolve_bearer_headers(existing.get("token")),
                         timeout=5, allow_redirects=False,
                         verify=tls.requests_verify(url), **direct(url))
        if r.status_code != 200:
            return {}
        body = response_json(r)
    except (requests.RequestException, ValueError):
        return {}
    if not isinstance(body, dict):
        return {}
    return {k: v.lower() for k in ("effective_mode", "effective_chat_mode",
                                   "effective_coder_mode")
            if isinstance(v := body.get(k), str) and v}


# (surface, the key a server reports that surface's mode under, how a
# conflict names that surface's own setting), for _chosen_mode_conflicts.
_CHOSEN_MODE_SURFACES = (
    ("server", "effective_mode", '"What is kept"'),
    ("chat", "effective_chat_mode", '"Saved from chats"'),
    ("coder", "effective_coder_mode",
     '"Saved from the coder"'),
)


def _chosen_mode_conflicts(existing: dict) -> list:
    """The session modes somebody chose that this process would apply and the
    instance *existing* does not (``audit.chosen_modes``: an inherited
    ``LOCALM_MODE``, the modes stored in config.json, or privacy when
    config.json cannot be read), as conflict strings for _attach_conflicts. A
    surface conflicts when *existing* reports another mode for it, or none."""
    from localm.audit import CHOSEN_BY_ENV, CHOSEN_UNREADABLE, chosen_modes
    chosen = chosen_modes()
    if not chosen:
        return []
    running = _running_session_modes(existing)
    conflicts: list = []
    for surface, reported, label in _CHOSEN_MODE_SURFACES:
        if surface not in chosen:
            continue
        mode, source = chosen[surface]
        want = mode.value
        if source == CHOSEN_BY_ENV:
            says = f"LOCALM_MODE={want}"
        elif source == CHOSEN_UNREADABLE:
            says = "an unreadable config.json (privacy)"
        else:
            says = f"your {label} setting {want}"
        have = running.get(reported)
        if have is None:
            conflicts.append(f"{says} (the running server's {surface} mode "
                             f"could not be read)")
        elif have != want:
            conflicts.append(f"{says} (the running server records {surface} "
                             f"in {have} mode)")
    return conflicts


def _attach_conflicts(ctx, existing: dict) -> list:
    """Command-line options the user passed that an attach to *existing* cannot
    honor - each a reason NOT to silently attach. Returns human-readable strings
    (empty list = attaching is fine). port/host/mode are value-aware, so
    re-passing what the running server already uses is NOT a conflict. A named
    model and the load options are not conflicts (_serve_on_running)."""
    conflicts: list = []
    if _explicit(ctx, "port"):
        want, have = ctx.params.get("port"), existing.get("port")
        try:
            same = have is not None and int(want) == int(have)
        except (TypeError, ValueError):
            same = False
        if not same:
            conflicts.append(f"--port {want} (the running server is on {have})")
    if _explicit(ctx, "host"):
        want, have = ctx.params.get("host"), existing.get("host")
        if str(want) != str(have):
            conflicts.append(f"--host {want} (the running server bound {have})")
    if _explicit(ctx, "mode") and ctx.params.get("mode"):
        want = str(ctx.params.get("mode")).lower()
        have = _running_session_mode(existing)
        if have is None:
            conflicts.append(f"--mode {want} (the running server's session "
                             f"mode could not be read)")
        elif have != want:
            conflicts.append(f"--mode {want} (the running server records in "
                             f"{have} mode)")
    else:
        conflicts.extend(_chosen_mode_conflicts(existing))
    for name, flag in _ATTACH_CONFLICT_FLAGS.items():
        if _explicit(ctx, name):
            conflicts.append(flag)
    return conflicts


def _serve_on_running(console, ctx, existing: dict, model) -> bool:
    """Make the attached instance *existing* serve the *model* named on the
    command line with server_switch.serve_requested_model (the same model is
    reused, another one is loaded through the server's load route), and name
    the load options typed on the command line that the running server does
    not apply (it loads models with its own settings).

    Prints the switch line, and the reason when the server was not switched (it
    keeps what it had). Returns False when a named model is not served, True
    otherwise, including when no model was named."""
    from rich.markup import escape

    from localm.auth import resolve_bearer_token
    load_options = [flag for name, flag in _ATTACH_LOAD_OPTIONS
                    if _explicit(ctx, name)]
    ok = True
    not_applied = load_options
    if model and _explicit(ctx, "model"):
        from localm.inference.server_switch import serve_requested_model
        served = serve_requested_model(
            _existing_base_url(existing), resolve_bearer_token(existing.get("token")),
            model, load_options=load_options, by_name=False,
            say=lambda line: console.print(f"  [dim]{escape(line)}[/dim]"))
        if served.name is None:
            console.print(f"  [yellow]{escape(served.note or '')}[/yellow]")
            ok = False
            not_applied = []
        else:
            not_applied = list(served.not_applied)
            if served.switched:
                console.print(f"  [green]It now serves {escape(served.name)}."
                              f"[/green]")
    if not_applied:
        console.print(
            f"  [yellow]Not applied to the running server: "
            f"{escape(', '.join(not_applied))}[/yellow] [dim](it loads models "
            f"with its own settings; start a separate server with them using "
            f"--new)[/dim]")
    return ok


@dataclass
class _BindPlan:
    """Where this server binds and how this machine reaches it.

    host: the effective bind host, after any loopback fallback.
    from_config: True when host came from the 'bind_host' config key, not -H.
    fallback: why a configured bind address was not applied, or None.
    ssl_certfile, ssl_keyfile: the TLS pair, or None for plain HTTP.
    port: the chosen port; 0 until _pick_gui_port runs.
    self_host: the bare address this process dials to reach itself (never a
        wildcard); "" until _pick_gui_port runs.
    """

    host: str
    from_config: bool
    fallback: str | None = None
    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None
    port: int = 0
    self_host: str = ""
    # The address the built-in certificate is made for when host is the loopback
    # fallback of it; None otherwise.
    tls_host: str | None = None

    @property
    def scheme(self) -> str:
        return "https" if self.ssl_certfile else "http"

    @property
    def self_authority(self) -> str:
        """``host:port`` for a URL that reaches this server from this machine;
        an IPv6 address is bracketed."""
        from localm.bindhost import url_host
        return f"{url_host(self.self_host)}:{self.port}"

    @property
    def base_url(self) -> str:
        return f"{self.scheme}://{self.self_authority}/"


def _prepare_console(console) -> None:
    """Prepare this process's console and app identity, then print the wordmark.

    Disables Windows QuickEdit, registers _console_close_cleanup as the console
    close handler, titles the console "LocaLM" and sets the taskbar app identity
    (applaunch.apply_window_identity), all before any window is created."""
    from localm.winconsole import (disable_quickedit, register_console_handler,
                                    set_console_title)
    disable_quickedit()
    register_console_handler(_console_close_cleanup)
    set_console_title("LocaLM")
    from localm.applaunch import apply_window_identity
    apply_window_identity()
    console.print("[bold]LocaL[/bold][bold #4f9cf9]M[/bold #4f9cf9]  [dim]local AI, offline[/dim]")


def _apply_diagnostics(console, *, debug: bool, keep_diagnostics: bool) -> None:
    """Apply --keep-diagnostics, then --debug.

    --keep-diagnostics exports LOCALM_KEEP_DIAGNOSTICS=1 for this process (read
    by config.keep_diagnostics_enabled). --debug enables the debug log and
    prints its path. Without --debug, the debug log is enabled when
    keep_diagnostics_enabled() is true; a failure there is printed and startup
    continues."""
    if keep_diagnostics:
        import os
        os.environ["LOCALM_KEEP_DIAGNOSTICS"] = "1"

    if debug:
        from localm.debuglog import enable_debug
        log_path = enable_debug()
        console.print(f"[yellow]debug log:[/yellow] "
                      f"{log_path or 'console only (the log file could not be created)'}")
        return
    try:
        from localm.config import keep_diagnostics_enabled
        if keep_diagnostics_enabled():
            from localm.debuglog import enable_debug
            log_path = enable_debug()
            console.print(f"[yellow]debug log (keep_diagnostics):[/yellow] "
                          f"{log_path or 'console only (the log file could not be created)'}")
    except Exception as e:
        console.print(
            f"[yellow]could not enable the keep_diagnostics debug log:[/yellow] "
            f"{e} - bug reports will not include one.")


def _apply_session_mode(console, *, mode, debug: bool) -> None:
    """Export --mode (audit.MODE_ENV_VAR) when given, then print the effective
    server session mode when it is not privacy, or the privacy + --debug
    notice."""
    import os
    from localm.audit import MODE_ENV_VAR, SessionMode, effective_mode
    if mode:
        os.environ[MODE_ENV_VAR] = mode.lower()
    session_mode = effective_mode("server")
    if session_mode != SessionMode.PRIVACY:
        console.print(f"[dim]session mode: {session_mode.value} "
                      f"(audit trail in <data dir>/sessions/)[/dim]")
    elif debug:
        console.print(
            "[yellow]⚠  privacy mode + --debug:[/yellow] the debug log still "
            "records operational lines (requests, timings, errors) - never "
            "raw model output or chat content, even with this flag on. "
            "Delete it after analysis if the operational detail matters to "
            "you.")


def _attach_to_running(console, *, model, project, force_new: bool, isolated: bool,
                       api_mode: bool, no_browser: bool) -> bool:
    """Attach to a localm already running for this project instead of starting one.

    Returns False when a new server should start: with --new or --isolated, in a
    restarted server (LOCALM_RESTART_IN_PROGRESS is set), or when
    instances.find_attachable finds nothing for the project root.
    Otherwise prints the attach, asks an instance whose mode is not "full" to
    mount its GUI (_mount_remote_gui) unless *api_mode* is set, prints its
    address, opens it unless --no-browser (_open_attached) and returns True.
    With *api_mode* the running instance is never asked to mount anything.
    Before the mount, a model named on the command line is served by the
    running instance (_serve_on_running). Exits 1 before any of that when an
    option given on the command line conflicts with the running instance
    (_attach_conflicts), and after the open when the named model is not
    served."""
    import os

    from localm import instances
    from localm.config import home_dir
    from localm.console import show_url
    root_dir = instances.resolve_root_dir(override=project)
    if force_new or isolated or os.environ.get("LOCALM_RESTART_IN_PROGRESS"):
        return False
    existing = instances.find_attachable(home_dir(), root_dir)
    if not existing:
        return False
    cctx = click.get_current_context()
    conflicts = _attach_conflicts(cctx, existing)
    if conflicts:
        console.print(
            f"[red]A localm server is already running for [cyan]{root_dir}"
            f"[/cyan] (pid {existing.get('pid')}, port "
            f"{existing.get('port')}); it cannot apply:[/red]")
        for c in conflicts:
            console.print(f"  [red]-[/red] {c}")
        console.print(
            "[dim]Start a SEPARATE server with your settings using "
            "[bold]--new[/bold], or drop the option(s) above to attach to "
            "the running one.[/dim]")
        sys.exit(1)
    url = instances.attach_url(existing)
    console.print(
        f"[bold green]Attaching[/bold green] to the localm already "
        f"running for [cyan]{root_dir}[/cyan] "
        f"(pid {existing.get('pid')}, port {existing.get('port')}).")
    served = _serve_on_running(console, cctx, existing, model)
    if api_mode and existing.get("mode") == "full":
        console.print("  [dim]It also serves the GUI.[/dim]")
    if not api_mode and existing.get("mode") != "full":
        reason = _mount_remote_gui(existing)
        if reason is None:
            console.print(
                "  [green]Mounted the GUI on the running instance.[/green]")
        else:
            from rich.markup import escape
            console.print(
                f"  [yellow]Could not mount the GUI on it: {escape(reason)}; "
                "opening its address anyway.[/yellow]")
    _url_label, _ = _console_url_line(api_mode, url, url)
    console.print(f"  [dim]{_url_label}:[/dim] [cyan]{show_url(url)}[/cyan]",
                  soft_wrap=True)
    if not no_browser:
        _open_attached(url)
    if not served:
        sys.exit(1)
    return True


def _open_attached(url: str) -> None:
    """Open an attached instance's *url* with a unique ``lm`` cache-busting
    query parameter added.

    Tries the native app window first (appface.run_native_window with
    hide_on_close=False, which blocks until the window closes and must run on
    the process's main thread), then a browser tab."""
    import secrets
    from localm import appface
    sep = "&" if "?" in url else "?"
    open_url = f"{url}{sep}lm={secrets.token_hex(3)}"
    if not appface.run_native_window(open_url, hide_on_close=False):
        procs.open_for_user(webbrowser.open, open_url)


def _record_data_folder() -> None:
    """Note the data folder this server runs with (datawait.record)."""
    from localm import datawait
    from localm.config import home_dir
    from localm.debuglog import logger
    try:
        datawait.record(home_dir())
    except OSError as e:
        logger.warning("the data folder could not be noted: %s", e)


def _sync_models_folder(console) -> None:
    """Reconcile the model registry with the models folder
    (model_manager.sync_models_dir; local only, no network) and print what
    changed, plus any note it returns. A damaged model list and backup are set aside
    and the folder read again; a list that is held by another process or cannot be
    read is left as it is for this start. Both leave a start note."""
    from localm import startnotes
    from localm.config import (ConfigUnreadable, registry_lock_busy,
                               set_aside_damaged_registry)
    from localm.model_manager import sync_models_dir

    def left_alone(why: str) -> None:
        startnotes.note("model_list_unread",
                        f"the model list could not be read or saved at this start ({why})")
        console.print(f"The model list is left as it is: {why}", markup=False)

    try:
        if registry_lock_busy(wait=5.0):
            left_alone("another LocaLM holds it")
            return
        try:
            _sync = sync_models_dir(backfill_mmproj=False)
        except ConfigUnreadable as e:
            kept = set_aside_damaged_registry()
            if not kept:
                left_alone(str(e))
                return
            _sync = sync_models_dir(backfill_mmproj=False)
            names = ", ".join(p.name for p in kept)
            startnotes.note("model_list_new", "the model list was damaged; it was read "
                            f"again from the models folder. The old files: {names}")
            console.print(f"The model list was damaged; kept as {names} and read again "
                          "from the models folder.", markup=False)
    except (OSError, ConfigUnreadable) as e:
        left_alone(str(e))
        return
    if _sync.changed:
        _bits = []
        if _sync.added:
            _bits.append(f"{_sync.added} new")
        if _sync.flagged:
            _bits.append(f"{_sync.flagged} missing")
        if _sync.restored:
            _bits.append(f"{_sync.restored} restored")
        if _sync.pruned:
            _bits.append(f"{_sync.pruned} pruned")
        if _bits:
            console.print(f"[dim]Models folder synced: {', '.join(_bits)}.[/dim]")
    if _sync.note:
        console.print(f"[yellow]{_sync.note}[/yellow]")


def _model_from_settings(console, registry) -> str | None:
    """The model a start that names none loads, from the ``start_model`` setting:
    the set model when it can load (start_model.start_problem), ``""`` when it cannot or
    when none is set, and None for no model in *registry* and none set. Which of the two
    it was is said on the console, and a set model that cannot load is kept as a load
    notice for the page."""
    from localm.config import load_config
    from localm.model_manager.start_model import NONE_SET, chosen, start_problem
    wanted = chosen(load_config())
    if not wanted:
        if not registry:
            return None
        console.print(f"[dim]{NONE_SET}[/dim]")
        return ""
    problem = start_problem(wanted, registry)
    if not problem:
        return wanted
    from rich.markup import escape
    from localm.inference import load_notices
    gone = load_notices.StartModelGone(wanted, problem)
    load_notices.record_now(wanted, gone, kind="start", momentary=False)
    console.print(f"[yellow]{escape(str(gone))}[/yellow]")
    return ""


def _model_before_restart() -> dict | None:
    """What the server this one replaces had loaded (http_server.model_for_restart), or
    None for any other start. Removes the variable from the environment."""
    import json
    import os
    from localm.inference.http_server import RESTART_MODEL_ENV
    told = os.environ.pop(RESTART_MODEL_ENV, None)
    if told is None:
        return None
    try:
        before = json.loads(told)
        return {"model": str(before["model"]), "loaded": before["loaded"] is True,
                "ended": before.get("ended") is True}
    except (ValueError, TypeError, KeyError, RecursionError) as e:
        from localm.debuglog import logger
        logger.warning("%s cannot be read (%s); starting as set", RESTART_MODEL_ENV, e)
        return None


def _note_ended_load(model: str, registry) -> None:
    """Say with a start note that *model* is not loaded because the server before crashed
    or froze while it loaded it."""
    from pathlib import Path

    from localm import startnotes
    name = model if model in registry else Path(model).name
    startnotes.note("start_model_ended",
                    f"localm crashed while loading the model {name}, so it is not loaded again",
                    model=name)


def _select_startup_model(console, model, *, no_model: bool, pull_spec,
                          api_mode: bool, before: dict | None = None):
    """Choose the model this server starts with. Returns
    ``(registry, model, model_less)``.

    *before* (_model_before_restart) comes first: the model it names as loaded, or no
    model, also when that one cannot be loaded any more (_start_model_if_usable) or when
    the server before went down while it loaded it (_note_ended_load).

    --no-model: model "" and model_less True. No MODEL argument and an empty
    registry: model unchanged and model_less True. No MODEL argument otherwise:
    what _model_from_settings says, with model_less True for "". Both ask
    _model_from_settings, which says why no model loads.
    A MODEL argument is returned with model_less False, a ``localm pull``
    shortcut as the name of the model its pull registered
    (registry.operator_model_name). Each model-less outcome prints its console
    hint."""
    from localm.config import load_registry
    registry = load_registry()
    model_less = False
    if before is not None:
        model = before["model"] if before["loaded"] else ""
        if before["ended"]:
            _note_ended_load(before["model"], registry)
        model = model and _start_model_if_usable(model, registry, or_set=False)
        model_less = not model
    elif no_model:
        model_less = True
        model = ""
        console.print(_no_model_flag_hint(api_mode))
    elif not model:
        picked = _model_from_settings(console, registry)
        if not registry:
            model_less = True
            console.print(_empty_registry_hint(api_mode, pull_spec))
        else:
            model = picked
            if not model:
                model_less = True
    else:
        from localm.model_manager.registry import operator_model_name
        model = operator_model_name(model, reg=registry)
    return registry, model, model_less


#: Seconds a start nobody typed waits for the address of -H, or for a port nobody
#: chose, before it goes on without it, and between two looks.
_WAIT_FOR_NETWORK_S = 30.0
_WAIT_STEP_S = 1.0
#: The port on the command line that nobody chose: the server appended it when it
#: restarted or relaunched itself.
_PORT_UNCHOSEN_ENV = "LOCALM_PORT_UNCHOSEN"


def _start_model_if_usable(model: str, registry, *, or_set: bool = True) -> str:
    """*model*, named on a start nobody typed, when it resolves and chat can load it.
    Otherwise the model set to load at the start when that one can (with *or_set*), else
    "" (no model), with a start note."""
    from localm import startnotes
    from localm.config import load_config
    from localm.model_manager.registry import chat_load_refusal, get_operator_model_info
    from localm.model_manager.start_model import chosen, start_problem

    if (get_operator_model_info(model) is not None
            and chat_load_refusal(model, registry) is None):
        return model
    wanted = chosen(load_config()) if or_set else ""
    stand_in = "" if not wanted or start_problem(wanted, registry) else wanted
    from pathlib import Path
    model = model if model in registry else Path(model).name
    startnotes.note(
        "start_model_gone",
        f"the model {model} this server was started with cannot be loaded; "
        + (f"{stand_in} is loaded instead" if stand_in else "it serves without a model"),
        model=model, instead=stand_in)
    return stand_in


def _bind_without_the_address(console, plan: _BindPlan, why: str) -> None:
    """Serve on this computer only instead of the -H address of a start nobody typed,
    keeping HTTPS where that address had it, and record a start note."""
    from localm import startnotes
    message = (f"the address {plan.host} given on the command line is not used ({why}); "
               "localm serves on this computer only")
    startnotes.note("address_unused", message, address=plan.host)
    console.print(message, markup=False)
    plan.tls_host = plan.host
    plan.host = "127.0.0.1"


def _wait_for_the_address(console, host: str, bind_error) -> str | None:
    """Why *host* still cannot be bound after up to _WAIT_FOR_NETWORK_S, or None as
    soon as it can. *bind_error* is cli._bind_preflight_error."""
    import time
    end = time.monotonic() + _WAIT_FOR_NETWORK_S
    error = bind_error(host)
    if error is not None:
        console.print(f"Waiting for the address {host}...", markup=False)
    while error is not None and time.monotonic() < end:
        time.sleep(_WAIT_STEP_S)
        error = bind_error(host)
    return error


def _resolve_gui_bind(console, host, *, insecure: bool) -> _BindPlan:
    """Resolve the effective bind host and apply the network-bind guards.

    The host is an explicit -H, else the 'bind_host' config key, else loopback
    (cli._resolve_bind_host). _guard_unauthenticated_bind runs first; a
    config-sourced host it left in place is then probed by
    _check_config_bind_is_bindable. An -H address of a start nobody typed is
    replaced by 127.0.0.1 when it has no strong API key, or cannot be bound within
    _WAIT_FOR_NETWORK_S (_bind_without_the_address)."""
    from localm import startnotes
    from localm.cli import _bind_preflight_error, _resolve_bind_host
    from localm.bindhost import is_loopback_host
    host, host_from_config = _resolve_bind_host(host)
    plan = _BindPlan(host=host, from_config=host_from_config)
    untyped_address = (not host_from_config and not startnotes.typed()
                       and not is_loopback_host(host))
    if untyped_address and not insecure and _gui_bind_warning(host):
        _bind_without_the_address(console, plan, "no API key that is safe for it is set")
        return plan
    _guard_unauthenticated_bind(console, plan, insecure=insecure)
    if plan.from_config and plan.fallback is None:
        _check_config_bind_is_bindable(console, plan)
    elif untyped_address:
        error = _wait_for_the_address(console, plan.host, _bind_preflight_error)
        if error is not None:
            _bind_without_the_address(console, plan, error)
    return plan


def _guard_unauthenticated_bind(console, plan: _BindPlan, *, insecure: bool) -> None:
    """Refuse a bind past loopback without a strong API key (_gui_bind_warning).

    With --insecure (a command-line flag only; it has no config form), prints
    the warning and proceeds. Otherwise a config-sourced host is replaced by
    127.0.0.1, with the warning printed and logged and the reason recorded in
    plan.fallback; an explicit -H prints the refusal and exits 2."""
    bind_warning = _gui_bind_warning(plan.host)
    if bind_warning and not insecure and plan.from_config:
        from localm.auth import any_key_configured
        _why = ("no API key is set" if not any_key_configured()
                else "the API key is too short to be safe")
        plan.fallback = (
            f"The configured bind address ({plan.host}) was not applied: {_why}. "
            f"The server is on 127.0.0.1 (this computer only). Set a long, "
            f"random API key (run: localm key generate), then restart the server.")
        console.print(f"[bold yellow]{bind_warning}[/bold yellow]")
        console.print(
            "[bold yellow]  Ignoring the configured bind address and binding "
            "127.0.0.1 (this computer only). Set a long, random API key, then "
            "restart.[/bold yellow]")
        from localm.debuglog import logger as _blog
        _blog.warning("config bind_host=%s not applied: %s", plan.host, _why)
        plan.host = "127.0.0.1"
    elif bind_warning and not insecure:
        console.print(f"[bold red]{bind_warning}[/bold red]")
        console.print(
            "[bold red]Refusing to start: binding past loopback without auth. "
            "Run 'localm key generate' first, or pass --insecure to override.[/bold red]")
        sys.exit(2)
    elif bind_warning:
        console.print(f"[bold yellow]{bind_warning}[/bold yellow]")
        console.print("[bold yellow]  Proceeding anyway (--insecure set).[/bold yellow]")


def _check_config_bind_is_bindable(console, plan: _BindPlan) -> None:
    """Probe a config-sourced plan.host with a real throwaway bind
    (cli._bind_preflight_error), loopback addresses included. When it cannot be
    bound on this machine right now, print and log it, bind 127.0.0.1 instead
    and record the reason in plan.fallback. Runs under --insecure too."""
    from localm.cli import _bind_preflight_error
    _bind_err = _bind_preflight_error(plan.host)
    if _bind_err is None:
        return
    plan.fallback = (
        f"The configured bind address ({plan.host}) was not applied: "
        f"this machine has no usable interface with that address "
        f"right now ({_bind_err}). The server is on 127.0.0.1 "
        f"(this computer only). Fix Settings > Server & network > Bind "
        f"address (0.0.0.0 = every interface), then restart the "
        f"server.")
    console.print(
        f"[bold yellow]The configured bind address {plan.host} cannot "
        f"be bound on this machine right now ({_bind_err}) - "
        f"ignoring it and binding 127.0.0.1 (this computer "
        f"only).[/bold yellow]")
    from localm.debuglog import logger as _plog
    _plog.warning("config bind_host=%s not applied: %s",
                  plan.host, _bind_err)
    plan.host = "127.0.0.1"


def _resolve_startup_model_file(console, model, registry, *, model_less: bool):
    """``(info, model_path, display_name)`` for the startup model, or
    ``(None, None, "")`` when model_less.

    *model* may be a registered name or a path on disk
    (registry.get_operator_model_info); display_name is the name when it is
    registered, else the resolver's display hint. Exits 1 when *model*
    resolves to nothing or is a model chat cannot load (an embedding model, a
    reranker, a text-to-speech model, a vision projector)."""
    if model_less:
        return None, None, ""
    from localm.model_manager.registry import get_operator_model_info
    info = get_operator_model_info(model)
    if info is None:
        console.print(f"[red]Model not found:[/red] {model}")
        sys.exit(1)
    from localm.model_manager.registry import chat_load_refusal
    refusal = chat_load_refusal(model, registry)
    if refusal is not None:
        from rich.markup import escape
        console.print(f"[red]{escape(refusal)}[/red]")
        sys.exit(1)
    model_path, display_hint = info
    return info, model_path, (model if model in registry else display_hint)


def _resolve_gui_tls(console, plan: _BindPlan, *, no_tls: bool, tls_cert,
                     tls_key) -> None:
    """Set plan.ssl_certfile and plan.ssl_keyfile: built-in TLS past loopback
    unless --no-tls, or the --tls-cert/--tls-key pair (cli._resolve_tls).

    For a config-sourced host, a failure other than click.UsageError is printed
    and logged, and the server binds 127.0.0.1 over plain HTTP instead, with the
    reason recorded in plan.fallback. For an explicit -H,
    cli._setup_tls_or_exit exits on a failure."""
    from localm.cli import _resolve_tls, _setup_tls_or_exit
    if not plan.from_config:
        plan.ssl_certfile, plan.ssl_keyfile = _setup_tls_or_exit(
            plan.tls_host or plan.host, no_tls=no_tls, tls_cert=tls_cert,
            tls_key=tls_key)
        return
    try:
        plan.ssl_certfile, plan.ssl_keyfile = _resolve_tls(
            plan.host, no_tls=no_tls, tls_cert=tls_cert, tls_key=tls_key)
    except click.UsageError:
        raise
    except Exception as e:
        plan.fallback = (
            f"The configured bind address ({plan.host}) was not applied: "
            f"built-in TLS could not be set up ({e}). The server is on "
            f"127.0.0.1 (this computer only). Fix TLS (or turn 'Encrypt "
            f"network traffic' off for a trusted network), then restart "
            f"the server.")
        console.print(
            f"[bold yellow]Could not set up built-in TLS: {e} - ignoring "
            f"the configured bind address and binding 127.0.0.1 (this "
            f"computer only) rather than serving the network in "
            f"cleartext.[/bold yellow]")
        from localm.debuglog import logger as _tlog
        _tlog.warning("config bind_host=%s not applied: TLS setup failed: %s",
                      plan.host, e)
        plan.host = "127.0.0.1"
        plan.ssl_certfile = plan.ssl_keyfile = None


def _pick_gui_port(console, plan: _BindPlan, port) -> None:
    """Choose the port and set plan.port and plan.self_host.

    config.pick_port probes the loopback address plan.host covers and, on a
    restart re-exec, waits for the port to free (_restart_port_grace_window).
    With no --port, the port from Settings, or the next free one at once. For a
    typed start a busy --port exits 1 and is never relocated. A start nobody typed
    waits for its --port (_wait_for_the_port). It moves to another one after
    _WAIT_FOR_NETWORK_S when nobody chose the port, or the update program made the
    start, and, for a restart, when the port is the one from Settings and another
    LocaLM holds it. _PORT_UNCHOSEN_ENV records a port that nobody chose."""
    import os
    from localm import startnotes
    from localm.bindhost import self_connect_host
    from localm.config import PORT_RANGE, PortInUseError, load_config, pick_port
    set_port = load_config().get("port", PORT_RANGE[0])
    nobody_chose = (set_port == PORT_RANGE[0] if port is None
                    else os.environ.get(_PORT_UNCHOSEN_ENV) == str(port))
    was_busy = False
    if port is not None and not startnotes.typed():
        move_if = None
        if nobody_chose or startnotes.from_update():
            move_if = _held_by_anything
        elif startnotes.replayed() and port == set_port != PORT_RANGE[0]:
            move_if = _held_by_localm
        chosen_port = _wait_for_the_port(console, port, plan.host, move_if=move_if)
        nobody_chose = nobody_chose or chosen_port != port
    else:
        try:
            chosen_port, was_busy = pick_port(
                port, host=self_connect_host(plan.host),
                restart_grace_window=_restart_port_grace_window())
        except PortInUseError as exc:
            console.print(f"[red]Port {exc.port} is already in use.[/red] "
                          "Free it, or choose another with -p/--port.")
            sys.exit(1)
    startnotes.came_up()
    if nobody_chose or was_busy:
        os.environ[_PORT_UNCHOSEN_ENV] = str(chosen_port)
    else:
        os.environ.pop(_PORT_UNCHOSEN_ENV, None)
    if was_busy:
        console.print(f"[yellow]Default port busy - using {chosen_port}.[/yellow]")
    plan.port = chosen_port
    plan.self_host = self_connect_host(plan.host)


def _port_taken(port: int, host: str) -> bool:
    """Whether *port* on *host* is in use now: something answers on it, or the socket
    the server makes cannot be bound because the address is taken. A port this account
    may not bind is not "in use"."""
    import errno
    from localm.bindhost import self_connect_host
    from localm.config import port_in_use
    from localm.netlisten import create_listen_socket
    if port_in_use(port, self_connect_host(host)):
        return True
    try:
        create_listen_socket(host, port).close()
    except OSError as e:
        return e.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", errno.EADDRINUSE))
    return False


def _held_by_anything(port: int, host: str) -> bool:
    return True


def _held_by_localm(port: int, host: str) -> bool:
    """Whether a LocaLM server answers ``/whoami`` on *port* of this machine, over
    https with any certificate or over http. No credential is sent, no proxy used and
    no redirect followed."""
    import requests
    from localm.bindhost import self_connect_host, url_host
    from localm.instances import APP_NAME
    from localm.loopback_http import local_request
    for scheme in ("https", "http"):
        url = f"{scheme}://{url_host(self_connect_host(host))}:{port}/whoami"
        try:
            reply = local_request("GET", url, timeout=0.7, verify=False)
            if reply.status_code == 200 and reply.json().get("app") == APP_NAME:
                return True
        except (requests.RequestException, ValueError, AttributeError, RecursionError):
            continue
    return False


def _wait_for_the_port(console, port: int, host: str, *, move_if) -> int:
    """*port* once it is free. After _WAIT_FOR_NETWORK_S, when ``move_if(port, host)``
    is true, the next free port instead, with a start note. Otherwise waits for as
    long as it takes; *move_if* None never moves."""
    import time
    from localm import startnotes
    from localm.config import PORT_RANGE, get_free_port
    end = time.monotonic() + _WAIT_FOR_NETWORK_S
    if _port_taken(port, host):
        console.print(f"Waiting for port {port}...", markup=False)
    while _port_taken(port, host):
        if move_if is not None and time.monotonic() >= end and move_if(port, host):
            moved = next((p for p in range(PORT_RANGE[0], PORT_RANGE[1] + 1)
                          if p != port and not _port_taken(p, host)), None) or get_free_port()
            startnotes.note("port_moved", f"port {port} stayed in use; serving on "
                            f"{moved}", port=port, instead=moved)
            return moved
        time.sleep(_WAIT_STEP_S)
    return port


def _engine_factories(model, *, ctx, gpu_layers, mmproj, device):
    """Build ``(engine_for, make_engine)`` for this run's engine options.

    engine_for(name, m_info, mmproj_path) constructs an unloaded inference
    Engine from a resolved ``(path, display_hint)`` pair, with --ctx,
    --gpu-layers and --device; its display_name is *name* when registered, else
    the hint. make_engine(name) is http_server.switch_engine's factory: it
    resolves registered names only (ValueError otherwise) and applies --mmproj
    only when *name* is the startup *model*; every other model gets its own
    projector (get_model_mmproj). See TestMmprojScopedToStartupModel."""
    from localm.config import load_registry
    from localm.inference.engine import Engine
    from localm.model_manager import get_model_info, get_model_mmproj

    def _engine_for(name: str, m_info, mmproj_path) -> Engine:
        m_path, m_hint = m_info
        return Engine(
            str(m_path),
            n_ctx=ctx,
            n_gpu_layers=gpu_layers,
            mmproj_path=mmproj_path,
            device=device,
            display_name=name if name in load_registry() else m_hint,
        )

    def _make_engine(name: str) -> Engine:
        m_info = get_model_info(name)
        if m_info is None:
            raise ValueError(f"Model not found: {name}")
        mmproj_path = (mmproj if name == model else None) or get_model_mmproj(name)
        return _engine_for(name, m_info, mmproj_path)

    return _engine_for, _make_engine


def _model_of_mmproj(named, model, registry, before: dict | None):
    """The model --mmproj belongs to: the startup *model*, or after a restart (*before*)
    the one *named* on the command line, which can be another one by then."""
    if before is None or not named:
        return model
    import os
    from localm.model_manager.registry import get_operator_model_info, operator_model_name
    named = operator_model_name(named, reg=registry)
    info = None if named in registry else get_operator_model_info(named)
    return model if info and os.path.abspath(info[0]) == model else named


def _apply_context_reserve(engine, tokens) -> None:
    """Make *engine*'s first load keep *tokens* of context usable, so a client
    that needs that window finds it already loaded. No effect when *engine* is
    None, *tokens* is empty, or the engine's backend cannot reserve a window."""
    if engine is None or not tokens:
        return
    can = getattr(engine, "can_reserve_context", None)
    if callable(can) and can() is True:
        engine.reserve_context(int(tokens))


def _build_startup_engine(console, engine_for, model, info, *, mmproj,
                          api_mode: bool):
    """Construct the startup model's unloaded Engine with --mmproj, else its
    recorded projector (registry.get_operator_model_mmproj).

    Returns ``(engine, False)``, or ``(None, True)`` after printing the error
    and the model-less hint when construction raises."""
    from localm.model_manager.registry import get_operator_model_mmproj
    try:
        return engine_for(model, info, mmproj or get_operator_model_mmproj(model)), False
    except Exception as e:
        from localm.inference import load_notices
        load_notices.record_now(model, e)
        console.print(f"[yellow]Could not load model '{model}': {e}[/yellow]")
        console.print(_engine_load_failed_hint(api_mode))
        return None, True


def _unloaded_engine(engine_for, before: dict | None, registry, own, mmproj):
    """The unloaded Engine of the model that the server before a restart had unloaded
    (*before*, _model_before_restart), with --mmproj when it is the model *own*. None for
    any other start and when that model cannot be loaded any more."""
    model = before["model"] if before and not (before["loaded"] or before["ended"]) else ""
    from localm.model_manager.registry import (chat_load_refusal, get_operator_model_info,
                                               get_operator_model_mmproj)
    info = get_operator_model_info(model) if model else None
    if info is None or chat_load_refusal(model, registry) is not None:
        return None
    try:
        return engine_for(model, info, (mmproj if model == own else None) or get_operator_model_mmproj(model))
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("the model %s that was unloaded before the restart is not kept: %s", model, e)
        return None


def _build_app(engine, make_engine, plan: _BindPlan, *, api_mode: bool, device: str | None = None):
    """Create the server app around *engine* (None: model-less) and, unless
    api_mode, mount the web GUI on it, pointed at this server's own /v1.

    Returns the app."""
    from localm import auth
    from localm.inference import http_server as hs
    from .web import attach_gui
    auth.sendable_api_key()     # says at the start that programs cannot use a key
    hs.set_engine_factory(make_engine, device=device)
    app = hs.create_app(engine, api_landing=api_mode)
    app.state.engine_factory = make_engine

    async def switch_model(name: str, *, force: bool = False, activate: bool = True,
                           keep_others: bool = False, ram_ok: bool = False) -> dict:
        """Swap engines, PREEMPTING any in-flight load so the latest selection
        wins immediately instead of waiting for an abandoned model to finish
        loading (see http_server.switch_engine). Serialised on the inference
        semaphore so no generation is mid-flight. With *activate* False the
        model is made resident without becoming the active model. *keep_others*
        loads beside the other models instead of unloading them."""
        return await hs.switch_engine(name, make_engine, force=force, activate=activate,
                                      keep_others=keep_others, ram_ok=ram_ok)

    if not api_mode:
        attach_gui(
            app,
            self_url=f"{plan.scheme}://{plan.self_authority}/v1",
            switch_model=switch_model,
            # The live active-model pointer, updated by switch_engine on load
            # and by unload_all_models/unload_one_model on unload.
            active_model=lambda: hs._active_model_name or "",
        )
    return app


def _launch_url(app, base_url: str, *, pull_spec, no_chat_model: bool) -> str:
    """The URL the launching window or browser tab opens.

    base_url, deep-linked to the Models page with a pending download and a
    single-use, spec-bound pull grant (web.mint_pull_grant) for --pull, or to
    the Models page when no chat model is installed. When an API key is set, a single-use launch
    grant (web.mint_launch_grant) is added as ``localm_token``, which the GUI
    redeems to sign the opened page in."""
    open_url = base_url
    if pull_spec:
        from urllib.parse import quote
        from .web import mint_pull_grant
        pull_token = mint_pull_grant(app, pull_spec)
        open_url = (f"{base_url}?view=models&pull={quote(pull_spec, safe='')}"
                    f"&pull_token={quote(pull_token, safe='')}")
    elif no_chat_model:
        open_url = f"{base_url}?view=models"
    from localm import auth as _auth
    from .web import mint_launch_grant
    if _auth.get_api_key():
        from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
        _p = urlparse(open_url)
        _q = dict(parse_qsl(_p.query))
        _q["localm_token"] = mint_launch_grant(app)
        open_url = urlunparse(_p._replace(query=urlencode(_q)))
    return open_url


def _announce_server(console, plan: _BindPlan, *, api_mode: bool, model_less: bool,
                     model, display_name: str, model_path, installed: bool) -> None:
    """Retitle the console with the port (and the model, when one is starting),
    then print the server banner, the model line and the stop hint. *installed*: there
    is a chat model."""
    from localm.console import show_url
    from localm.winconsole import set_console_title
    _wtitle = f"LocaLM  -  localhost:{plan.port}"
    if not model_less and (display_name or model):
        _wtitle = f"LocaLM  -  {display_name or model}  -  :{plan.port}"
    set_console_title(_wtitle)
    _srv_name = "localm API server" if api_mode else "localm GUI"
    console.print(f"[bold green]{_srv_name}[/bold green] → {show_url(plan.base_url)}")
    if model_less:
        console.print(_model_less_hint(api_mode, installed=installed))
    else:
        console.print(f"  model: [cyan]{display_name or Path(str(model_path)).stem}[/cyan]")
    console.print("  Ctrl+C to stop")


def _start_mdns(plan: _BindPlan, *, isolated: bool):
    """Advertise ``<name>.local`` over mDNS (netname.start_advertiser) for a
    network bind that is not --isolated.

    Returns ``(advertiser, fqdn)``: the advertiser, to close once serving ends,
    and the advertised name; both None when nothing is advertised."""
    from localm import netname
    from localm.bindhost import is_loopback_host
    advertiser = None
    if not is_loopback_host(plan.host) and not isolated:
        advertiser = netname.start_advertiser(
            plan.port, tls=bool(plan.ssl_certfile),
            addresses=_mdns_addresses(plan.host))
    return advertiser, (netname.mdns_fqdn() if advertiser is not None else None)


def _print_reach_hints(console, plan: _BindPlan, adv_name, *, api_mode: bool,
                       show_qr: bool) -> None:
    """Print how to reach this server from a phone or another machine.

    A loopback bind prints the network-bind hint, and with --qr the note that a
    QR needs a network bind. A network bind prints each reachable name and IP
    (netname.network_targets, including *adv_name* when advertised), or that
    none was found; on HTTPS, the one-time certificate-trust steps; the
    Tailscale rename hint when there is one; and with --qr, a QR of the first
    IP address, else of the first address."""
    from localm import netname
    from localm.bindhost import is_loopback_host, self_connect_host, url_host
    from localm.console import show_url
    host, port, scheme = plan.host, plan.port, plan.scheme
    if is_loopback_host(host):
        console.print(_phone_lan_hint(api_mode))
        if show_qr:
            console.print(
                "  [yellow][PoC][/yellow] [dim]--qr needs a network bind to be "
                "scannable: [/dim][cyan]localm gui -H 0.0.0.0 --qr[/cyan]")
        return
    targets = netname.network_targets(mdns_name=adv_name, bind_host=host)
    primary_url = None
    qr_url = None
    for _label, _target in targets:
        url = f"{scheme}://{url_host(_target)}:{port}/"
        suffix = "  [dim](open it, then Install as app)[/dim]" if primary_url is None else ""
        console.print(f"  [dim]{_label}:[/dim] [cyan]{show_url(url)}[/cyan]{suffix}")
        if primary_url is None:
            primary_url = url
        if qr_url is None and "(IP)" in _label:
            qr_url = url
    if primary_url is None:
        console.print("  [dim]no reachable network address detected - "
                      "this machine only[/dim]")
    if scheme == "https":
        _ca_host = url_host(netname.ca_trust_host(adv_name)
                            or self_connect_host(host))
        console.print(
            "  [dim]first visit shows a one-time certificate warning; tap "
            "[/dim][cyan]Install certificate[/cyan][dim] on the key screen "
            "(or open [/dim][cyan]"
            + show_url(f"{scheme}://{_ca_host}:{port}/localm-ca.crt")
            + "[/cyan][dim]) to trust it once - then no warning "
            "and the app installs.[/dim]")
        console.print(
            "  [dim]Firefox has its own certificate store: import the CA in "
            "Firefox (or set about:config security.enterprise_roots.enabled), "
            "not just Windows. The key screen shows the exact steps.[/dim]")
    _ts_hint = netname.tailscale_rename_hint()
    if _ts_hint:
        console.print(f"  [dim]{_ts_hint}[/dim]")
    if show_qr and (qr_url or primary_url):
        _print_qr(qr_url or primary_url)


def _start_preload(console, engine) -> None:
    """Load *engine* on a daemon thread named "preload"; a request that arrives
    mid-load waits on Engine.load's lock. A failure is reported by
    _report_preload_failure. No-op when engine is None, and when
    ``LOCALM_FINISH_UPDATE_AFTER_START`` is set (the server restarts shortly to
    install this version's runtime and components, and loads the model then)."""
    import os
    from localm.config import home_bound
    if engine is None or os.environ.get("LOCALM_FINISH_UPDATE_AFTER_START"):
        return

    def _preload():
        try:
            engine.load()
        except Exception as e:
            _report_preload_failure(console, e)
            return
        from localm.model_manager.start_model import note_loaded
        note_loaded(engine.display_name)

    threading.Thread(target=home_bound(_preload, name="start model"), daemon=True, name="preload").start()


def _say_unused_card(console, self_host: str, port: int, stopped: threading.Event) -> None:
    """Once ``(self_host, port)`` accepts a connection, say on *console* and in the log
    that a graphics card of this PC is not used (``card_fit.notice``,
    ``discover.left_out_sentences``), from a daemon thread that ends when the server is
    *stopped* before that."""
    import socket

    def look() -> None:
        from localm.discover import gpu_choice_lines, left_out_sentences
        while not stopped.wait(0.25):
            try:
                socket.create_connection((self_host, port), 0.5).close()
            except OSError:
                continue
            for lines in (card_fit.notice, gpu_choice_lines, left_out_sentences):
                for line in lines():
                    console.print(line, style="yellow", markup=False)
            return
    threading.Thread(target=look, daemon=True, name="card-fit").start()


def _open_when_ready(url: str, self_host: str, port: int, timeout: float = 20.0) -> None:
    """Open *url* in a browser tab once ``(self_host, port)`` accepts a TCP
    connection, polling every 0.25 s, or after *timeout* seconds regardless. A
    webbrowser.open failure is swallowed."""
    import socket
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((self_host, port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.25)
    try:
        procs.open_for_user(webbrowser.open, url)
    except Exception:
        pass


def _start_launch_surface(open_url: str, plan: _BindPlan, *, no_browser: bool) -> bool:
    """Choose this run's launch surface and record it for a restart.

    Returns want_native from _resolve_gui_launch_mode, which pops
    LOCALM_RESTART_IN_PROGRESS. When a browser tab is due, starts the
    "open-browser" daemon thread running _open_when_ready. Records "window", or
    "browser" unless --no-browser, with http_server.set_restart_ui."""
    from localm.inference import http_server as hs
    want_native, should_open_browser = _resolve_gui_launch_mode(no_browser)
    if should_open_browser:
        threading.Thread(target=_open_when_ready,
                         args=(open_url, plan.self_host, plan.port),
                         daemon=True, name="open-browser").start()
    if want_native:
        hs.set_restart_ui("window")
    elif not no_browser:
        hs.set_restart_ui("browser")
    return want_native


def _mark_ready_when_listening(app_face, self_host: str, port: int) -> None:
    """Poll ``(self_host, port)`` every 0.25 s for up to 160 attempts, then mark
    *app_face* ready either way. When LOCALM_OWN_CONSOLE is set (a launcher
    started this process with its own console), hide that console."""
    import os
    import socket
    for _ in range(160):
        try:
            with socket.create_connection((self_host, port), 0.5):
                break
        except OSError:
            time.sleep(0.25)
    app_face.set_ready()
    if os.environ.get("LOCALM_OWN_CONSOLE"):
        from localm.winconsole import hide_console
        hide_console()


def _start_app_face(plan: _BindPlan, *, on_restart, on_stop, no_browser: bool):
    """Start the tray / status window (appface.start_app_face) for plan.base_url,
    wired to *on_restart* and *on_stop*; with --no-browser only the tray
    starts, without the status window.

    When one starts, a "localm-ready" daemon thread runs
    _mark_ready_when_listening, and the hang alarm reports into it
    (http_server.set_hang_surface: set_error on a problem, set_ready on
    recovery). Returns the app face, or None."""
    from localm import appface, debuglog
    from localm.config import home_dir
    from localm.inference import http_server as hs
    app_face = appface.start_app_face(
        name="LocaLM", url=plan.base_url, logfile=home_dir() / "logs" / "recent.log",
        get_log_lines=debuglog.recent_activity,
        on_restart=on_restart, on_stop=on_stop, show_window=not no_browser)
    if app_face is not None:
        threading.Thread(target=_mark_ready_when_listening,
                         args=(app_face, plan.self_host, plan.port),
                         name="localm-ready", daemon=True).start()
        hs.set_hang_surface(
            lambda text: app_face.set_error(f"Server problem: {text}"),
            app_face.set_ready)
    return app_face


def _release_after_serving(app_face, mdns_advertiser,
                           server_stopped: threading.Event) -> None:
    """Release what startup opened, once the server has stopped: close the tray /
    status window and the mDNS advertiser (each when present), set
    *server_stopped*, then close the native app window
    (appface.close_native_window; a no-op when none is open). The GUI's coder
    sessions are closed before this, by http_server._shutdown_teardown."""
    from localm import appface
    if app_face is not None:
        app_face.close()
    if mdns_advertiser is not None:
        mdns_advertiser.close()
    server_stopped.set()
    appface.close_native_window()


def _serve_then_release(app, plan: _BindPlan, *, api_mode: bool, project,
                        isolated: bool, release) -> None:
    """Serve *app* on plan's host and port until the server stops
    (http_server.run_advertised: advertised in the instance registry unless
    isolated), then call release(), also when serving raises."""
    from localm.inference import http_server as hs
    try:
        hs.run_advertised(app, plan.host, plan.port,
                          mode="api" if api_mode else "full",
                          ssl_certfile=plan.ssl_certfile, ssl_keyfile=plan.ssl_keyfile,
                          project=project, isolated=isolated, log_level="warning")
    finally:
        release()


def ctrl_c_saving_message(names: list) -> str:
    """What Ctrl+C prints while the app window is saving the files *names*."""
    from localm.appface import saving_sentence

    saved = "it is" if len(names) == 1 else "they are"
    return (f"{saving_sentence(names)} localm stops when {saved} saved. "
            "Press Ctrl+C again to quit anyway.")


#: A press this soon after the one that was acted on counts as that press.
_SAME_PRESS_S = 1.0
#: Seconds between two looks while stopping or waiting for a save.
_CTRL_C_POLL_S = 0.2
#: Seconds for a forced exit's whole cleanup, and per step before the next.
_END_NOW_S, _END_NOW_STEP_S = 3.0, 0.6


def _end_now() -> None:
    """Exit at once: clear the crash marker, end child processes, private media
    runs and ComfyUI, remove held media, all within _END_NOW_S seconds."""
    from localm.debuglog import end_process, logger

    def media():
        from localm.inference import http_server as hs
        hs._end_private_media_runs()

    def jobs():
        from localm.jobmanager import terminate_children_for_exit
        terminate_children_for_exit()

    def comfy():
        from localm.media.comfy_client import stop_all_spawned_comfy
        stop_all_spawned_comfy()

    def held_media():
        from localm.media import held
        held.discard_all()

    def run(step):
        try:
            step()
        except Exception:
            logger.warning("gui: a step of a forced stop failed", exc_info=True)

    deadline, started = time.monotonic() + _END_NOW_S, []
    for step in (_console_close_cleanup, media, jobs, comfy, held_media):
        started.append(threading.Thread(target=run, args=(step,), daemon=True,
                                        name="localm-forced-stop"))
        started[-1].start()
        started[-1].join(max(0.0, min(_END_NOW_STEP_S, deadline - time.monotonic())))
    for thread in started:
        thread.join(max(0.0, deadline - time.monotonic()))
    end_process(130)


class _CtrlC:
    """Ctrl+C beside the app window. No save: stop as on SIGTERM. Saving: say
    so, stop once saved, stay on failure; a later press quits anyway. While
    stopping, a later press ends the process."""

    def __init__(self, server_thread: threading.Thread, *, end_now=_end_now,
                 clock=time.monotonic):
        self._server = server_thread
        self._end_now = end_now
        self._clock = clock
        self._lock = threading.RLock()
        self._state = "idle"   # "idle", "waiting" for a save, "stopping"
        self._told_at = 0.0

    def press(self) -> None:
        """One Ctrl+C. Returns at once."""
        from localm import appface

        with self._lock:
            if self._state != "idle" and self._clock() - self._told_at < _SAME_PRESS_S:
                return
            self._told_at = self._clock()
            if self._state == "waiting":
                self._state = "stopping"
                self._start(self._cancel_and_stop)
                return
            if self._state == "idle":
                names, failed_before = appface.saving_files()
                if names:
                    self._state = "waiting"
                    self._say(ctrl_c_saving_message(names))
                    self._start(self._wait_for_save, failed_before)
                else:
                    self._state = "stopping"
                    self._start(self._stop)
                return
        self._end_now()

    def _start(self, work, *args) -> None:
        threading.Thread(target=work, args=args, daemon=True,
                         name="localm-ctrl-c").start()

    def _say(self, text: str) -> None:
        from rich.markup import escape

        from localm.console import console

        console.print(f"[dim]{escape(text)}[/dim]", soft_wrap=True)

    def _stop(self) -> None:
        """Announce, then ask until the server thread has ended."""
        from localm import portmux
        from localm.inference import http_server as hs

        hs._announce_stopping()
        while self._server.ident is None or self._server.is_alive():
            portmux.request_stop()
            time.sleep(_CTRL_C_POLL_S)

    def _cancel_and_stop(self) -> None:
        from localm import appface

        appface.cancel_saving()
        self._stop()

    def _wait_for_save(self, failed_before: int) -> None:
        from localm import appface

        while True:
            time.sleep(_CTRL_C_POLL_S)
            names, failed = appface.saving_files()
            with self._lock:
                if self._state != "waiting":
                    return
                if failed > failed_before:
                    self._state = "idle"
                    self._say("A file could not be saved, so localm keeps running.")
                    return
                if not names:
                    self._state = "stopping"
                    break
        self._stop()


def _serve_beside_native_window(serve, plan: _BindPlan, open_url: str, *, on_quit,
                                server_stopped: threading.Event) -> None:
    """Run serve() on a non-daemon "localm-server" thread and give this thread,
    which must be the process's main thread, to the native app window.

    Stop signals are routed to the server thread while the window holds this
    thread (portmux.route_stop_signals), and Ctrl+C is handled by _CtrlC unless
    the window library's own handling cannot be replaced
    (appface.route_window_interrupt). The window opens once the port accepts
    a connection, after 20 s, or once *server_stopped* is set; its quit action
    sets *server_stopped* and then calls *on_quit*. When the window cannot open
    while the server is still running, a browser tab opens instead and "browser"
    is recorded for a restart; once the server has stopped, no tab opens.
    Returns once the server thread has ended."""
    import signal
    import socket
    from localm import appface, portmux
    from localm.inference import http_server as hs

    def quit_app():
        server_stopped.set()
        on_quit()

    server_thread = threading.Thread(target=serve, name="localm-server",
                                     daemon=False)
    ctrl_c = _CtrlC(server_thread)
    unrouted = appface.route_window_interrupt(portmux.ignore_interrupt)
    if unrouted:
        from localm.debuglog import logger
        logger.warning("gui: Ctrl+C here only hides the app window with this "
                       "pywebview (%s)", unrouted)
    with portmux.route_stop_signals(
            serving_elsewhere=True,
            on_interrupt=None if unrouted else ctrl_c.press):
        server_thread.start()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not server_stopped.is_set():
            try:
                with socket.create_connection((plan.self_host, plan.port), 0.5):
                    break
            except OSError:
                time.sleep(0.25)
        window_loaded = appface.run_native_window(
            open_url, on_quit=quit_app, server_stopped=server_stopped)
        if not window_loaded and not server_stopped.is_set():
            hs.set_restart_ui("browser")
            procs.open_for_user(webbrowser.open, open_url)
        # Returns only once the server thread has ended.
        # See test_native_window_close_waits_for_the_server_to_stop.
        server_thread.join()
    # A press while the process is still exiting.
    signal.signal(signal.SIGINT, lambda *_: ctrl_c.press())


@click.command("gui")
@click.argument("model", default="", required=False, shell_complete=_complete_model)
@click.option("-H", "--host", default=None,
              help="Bind address [default: config 'bind_host' (127.0.0.1)]. "
                   "Keep 127.0.0.1 unless you know what you're doing.")
@click.option("-p", "--port", default=None, type=click.IntRange(1, 65535),
              help="Port [default: config 'port' (8642), auto-bumps if busy; an "
                   "explicit --port must be free or startup errors].")
@click.option("-c", "--ctx", default=None, type=int, help="Context window size.")
@click.option("-g", "--gpu-layers", default=None, type=click.IntRange(0, 1000))
@click.option("--no-browser", is_flag=True, help="Don't open the browser automatically.")
@click.option("--no-model", "no_model", is_flag=True,
              help="Open with no model loaded even when the registry has usable "
                   "models. Pick or switch models on the Models page.")
@click.option("--pull", "pull_spec", default=None, metavar="SPEC",
              help="Open the GUI on the Models page and start downloading SPEC "
                   "(a HuggingFace repo, repo:file.gguf, or https URL). Lets you "
                   "fetch a first model with a progress bar, no model required.")
@click.option("--debug", is_flag=True,
              help="Write a debug log (<data dir>/logs/), capture native llama.cpp "
                   "stderr, and log requests. Raw model output is recorded too, "
                   "EXCEPT in privacy mode (chat content is never written there).")
@click.option("--mode", default=None,
              type=click.Choice(["privacy", "log", "full"], case_sensitive=False),
              help="What is kept for every surface of this server, the "
                   "coder's included [default: the settings: chat and the server "
                   "privacy, the coder full]. privacy = nothing saved; log = JSONL "
                   "audit of chat traffic; full = log + markdown transcript.")
@click.option("--keep-diagnostics", "keep_diagnostics", is_flag=True,
              help="Keep diagnostics (a hang stack trace, restart breadcrumbs, and "
                   "a debug log) even in privacy mode, so a bug report has "
                   "something to attach. Chat content is never recorded in privacy "
                   "mode. Same as Settings > Privacy & data > Keep diagnostics for "
                   "bug reports, for this run.")
@click.option("--insecure", is_flag=True,
              help="Allow binding past loopback WITHOUT LOCALM_API_KEY set. This "
                   "exposes the unauthenticated coder agent (shell + file edits) "
                   "to the network - only on a trusted, isolated network.")
@click.option("--no-tls", is_flag=True,
              help="Serve plain HTTP even on a network bind. Built-in TLS is on "
                   "by default past loopback; this disables it (the API key then "
                   "crosses the network in cleartext - only on a trusted LAN).")
@click.option("--tls-cert", type=click.Path(dir_okay=False), default=None,
              help="Use this certificate (PEM) instead of localm's built-in "
                   "local-CA cert. Requires --tls-key.")
@click.option("--tls-key", type=click.Path(dir_okay=False), default=None,
              help="Private key (PEM) for --tls-cert.")
@click.option("--qr", "show_qr", is_flag=True,
              help="[PoC] Print a scannable QR of the LAN URL at startup so a "
                   "phone can open localm without typing the address. Needs a "
                   "network bind (-H 0.0.0.0). Experimental.")
@click.option("--project", default=None, type=click.Path(file_okay=False),
              help="Project root that keys this instance [default: nearest "
                   ".git/.localcoder above the current directory].")
@click.option("--new", "force_new", is_flag=True,
              help="Start a fresh server even if one is already running for this "
                   "project (by default a second 'localm gui' attaches to it).")
@click.option("--isolated", is_flag=True,
              help="Start a private server that is invisible to discovery - "
                   "nothing attaches to it and it attaches to nothing (test "
                   "safety). Implies --new. Prints its id; 'localm stop <id>' "
                   "stops it.")
@click.option("--api-mode", is_flag=True,
              help="Run as an API server only (do not mount the Web GUI).")
@click.option("--context-reserve", "context_reserve", default=None,
              type=click.IntRange(1), hidden=True,
              help="Context window (tokens) the startup model's first load "
                   "keeps usable. Passed by `localm coder` when it starts this "
                   "server.")
@click.option("--mmproj", default=None,
              help="Path to multimodal projector file (for LLaVA).")
@click.option("--device", default=None,
              help="Device for every model this server loads, models loaded later over the API included: auto, cpu, cuda, cuda:N, xpu or mps (HF models). On a GGUF, cpu means no GPU offload.")
def main(model, host, port, ctx, gpu_layers, no_browser, no_model, pull_spec, debug,
         mode, keep_diagnostics, insecure, no_tls, tls_cert, tls_key, show_qr,
         project, force_new, isolated, api_mode, context_reserve, mmproj, device):
    """Open the localm web GUI - chat and the coder agent in your browser.

    \b
    MODEL is optional; defaults to the model set in Settings (Model at start). With
    none set there, with --no-model, or when the set model cannot load, the GUI opens
    without a model: you add or load one on the Models page (or pass --pull SPEC to
    start a download immediately):
      localm gui
      localm gui gemma4-4b
      localm gui --no-model
      localm gui --pull bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf
    """
    from localm import appface, startnotes
    from localm.console import console, show_url
    from localm.model_manager import auto_chat_candidates

    startnotes.read_typed()
    from localm import start_repair
    start_repair.take_marker()
    start_repair.tell_page()

    # Registered as the command ends, when a window has loaded pythonnet.
    click.get_current_context().call_on_close(
        functools.partial(atexit.register, appface.freeze_heap_for_exit))

    # Argument and config resolution.
    _prepare_console(console)
    _apply_diagnostics(console, debug=debug, keep_diagnostics=keep_diagnostics)
    _apply_session_mode(console, mode=mode, debug=debug)

    # Attach decision: open the instance already running for this project, if any.
    if _attach_to_running(console, model=model, project=project, force_new=force_new,
                          isolated=isolated, api_mode=api_mode, no_browser=no_browser):
        return

    _sync_models_folder(console)
    _record_data_folder()
    before, named = _model_before_restart(), model
    registry, model, model_less = _select_startup_model(
        console, model, no_model=no_model, pull_spec=pull_spec, api_mode=api_mode, before=before)
    plan = _resolve_gui_bind(console, host, insecure=insecure)
    if model and not model_less and not startnotes.typed():
        model = _start_model_if_usable(model, registry)
        model_less = not model
    info, model_path, display_name = _resolve_startup_model_file(
        console, model, registry, model_less=model_less)
    _resolve_gui_tls(console, plan, no_tls=no_tls, tls_cert=tls_cert, tls_key=tls_key)
    _pick_gui_port(console, plan, port)

    # Engine creation and app construction.
    own = _model_of_mmproj(named, model, registry, before)
    engine_for, make_engine = _engine_factories(
        own, ctx=ctx, gpu_layers=gpu_layers, mmproj=mmproj, device=device)
    engine = None
    if not model_less:
        engine, model_less = _build_startup_engine(
            console, engine_for, model, info, mmproj=mmproj if model == own else None,
            api_mode=api_mode)
        _apply_context_reserve(engine, context_reserve)
    unloaded = _unloaded_engine(engine_for, before, registry, own, mmproj)
    app = _build_app(engine or unloaded, make_engine, plan, api_mode=api_mode, device=device)
    if unloaded is not None:
        from localm.inference.http_server import set_active_model_aside
        set_active_model_aside()
    installed = not model_less or bool(auto_chat_candidates(registry))
    open_url = _launch_url(app, plan.base_url, pull_spec=pull_spec, no_chat_model=not installed)

    _announce_server(console, plan, api_mode=api_mode, model_less=model_less,
                     model=model, display_name=display_name, model_path=model_path,
                     installed=installed)
    mdns_advertiser, adv_name = _start_mdns(plan, isolated=isolated)
    _print_reach_hints(console, plan, adv_name, api_mode=api_mode, show_qr=show_qr)

    # Preload.
    _start_preload(console, engine)
    _url_label, _shown_url = _console_url_line(api_mode, plan.base_url, open_url)
    console.print(f"  [dim]{_url_label}:[/dim] [cyan]{show_url(_shown_url)}[/cyan]",
                  soft_wrap=True)

    # Browser / window / tray.
    want_native = _start_launch_surface(open_url, plan, no_browser=no_browser)
    app.state.bind_host = plan.host
    app.state.insecure_bind = bool(insecure)
    app.state.bind_fallback = plan.fallback
    from localm.inference import http_server as hs
    on_restart, on_stop = _tray_callbacks(app, hs)
    app_face = _start_app_face(plan, on_restart=on_restart, on_stop=on_stop,
                               no_browser=no_browser)

    # Server start; everything above is released once serving ends.
    server_stopped = threading.Event()
    _say_unused_card(console, plan.self_host, plan.port, server_stopped)
    from localm.plugins.gui.routes import setup_card
    setup_card.after_start(app)
    release = functools.partial(_release_after_serving, app_face, mdns_advertiser,
                                server_stopped)
    serve = functools.partial(_serve_then_release, app, plan, api_mode=api_mode,
                              project=project, isolated=isolated, release=release)
    if want_native:
        _serve_beside_native_window(serve, plan, open_url, on_quit=on_stop,
                                    server_stopped=server_stopped)
    else:
        serve()
