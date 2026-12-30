# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import sys
from glob import glob
from typing import Any, Optional

from localm import typedtext
from localm.stdio import force_utf8_stdio

# Force UTF-8 output on Windows so Rich's Unicode markup doesn't crash
force_utf8_stdio()

import click
from localm.console import SafeConsole as Console
from ..bindhost import self_connect_host, url_host


console = Console()
err_console = Console(stderr=True)




def _exposed_bind_warning(host: str) -> Optional[str]:
    """
    Warning text when binding beyond loopback unsafely. Two unsafe cases, both of
    which serve a takeable LLM API to the whole network:
      * no API key set at all (unauthenticated), or
      * a key is set but is shorter than MIN_KEY_LEN (e.g. a 1-char
        LOCALM_API_KEY env var or a hand-edited auth.key); the floor is enforced
        only at SET time, so an env/file-sourced key bypasses it.
    Returns None when the configuration is safe (loopback, or a strong key).
    """
    from localm.auth import MIN_KEY_LEN, any_key_configured, get_api_key
    from localm.bindhost import is_loopback_host
    if is_loopback_host(host):
        return None
    if not any_key_configured():
        return (
            f"⚠ Binding to {host} WITHOUT authentication - anyone on the network "
            f"can use this server, unload your model, and read every response.\n"
            f"  Set an API key first:  localm key generate  "
            f"(clients send it as a Bearer token)"
        )
    key = get_api_key() or ""
    if len(key) < MIN_KEY_LEN:
        return (
            f"⚠ Binding to {host} with a WEAK API key ({len(key)} "
            f"char{'s' if len(key) != 1 else ''}) - a key this short is trivially "
            f"guessable, so the server is effectively unauthenticated on the "
            f"network.\n"
            f"  Generate one:  localm key generate\n"
            f"  ({MIN_KEY_LEN}+ characters silences this warning, but only a "
            f"randomly generated key is actually hard to guess.)"
        )
    return None




def _resolve_bind_host(cli_host: Optional[str]):
    """Resolve the effective bind host for a fresh server start. Returns
    ``(host, from_config)``.

    Precedence: an explicit ``-H/--host`` wins for that process, and survives
    an in-place restart, which re-execs the same argv. With no explicit flag,
    the GUI-settable ``bind_host`` config key applies (Applies.RESTART: it is
    read in the fresh process, so a Settings-driven bind takes effect across
    the Restart server button). Otherwise loopback.

    ``from_config`` is True when the value came from config, i.e. was possibly
    set from the GUI by a user with NO terminal. A failed precondition past
    that point (no strong API key, TLS unavailable) must degrade LOUDLY to a
    loopback bind rather than exit; explicit CLI binds keep their fail-hard
    behavior.

    A config value that is not even well-FORMED (possible only via a
    hand-edited config.json - PATCH /v1/config and `localm config` both
    validate at write time) is treated as unset, with a warning. An explicit
    ``-H/--host`` that is not well-formed (``bindhost.is_valid_bind_host``: an
    IP literal or ``localhost``, never a hostname) raises
    ``click.BadParameter``, so the command exits in front of the operator who
    typed it. Syntax is all this helper judges; whether the address is
    bindable RIGHT NOW is a runtime question answered by
    _bind_preflight_error at the call site."""
    if cli_host is not None:
        from localm.bindhost import is_valid_bind_host
        if not is_valid_bind_host(str(cli_host)):
            raise click.BadParameter(
                f"{cli_host!r} is not a bindable address; use an IP literal "
                f"(127.0.0.1, 0.0.0.0 for every interface, ::1, or one of this "
                f"machine's interface addresses) or localhost. A hostname is "
                f"not accepted.", param_hint="'-H' / '--host'")
        return str(cli_host), False
    from localm.config import load_config
    cfg_host = str(load_config().get("bind_host") or "").strip()
    if not cfg_host:
        return "127.0.0.1", False
    from localm.bindhost import is_valid_bind_host
    if not is_valid_bind_host(cfg_host):
        from rich.markup import escape

        from localm.debuglog import logger
        msg = (f"config 'bind_host' is not a bindable address: {cfg_host!r} - "
               f"ignoring it and binding 127.0.0.1 (use an IP literal like "
               f"0.0.0.0, or localhost)")
        logger.warning(msg)
        console.print(f"[yellow]{escape(msg)}[/yellow]")
        return "127.0.0.1", False
    return cfg_host, True


def _bind_preflight_error(host: str) -> Optional[str]:
    """Why *host* cannot be bound on this machine RIGHT NOW, or None when it
    can. Probes with a real throwaway bind to an ephemeral port.

    Catches a SPECIFIC interface IP that is no longer assigned (DHCP gave the
    machine a different address after the value was saved), which uvicorn
    would die on at the socket bind. Loopback and the wildcards bind
    trivially; the probe costs one socket.

    The address can still disappear in the window between this probe and the
    real bind, so a None result is not a guarantee."""
    import socket
    try:
        infos = socket.getaddrinfo(host, 0, type=socket.SOCK_STREAM,
                                   flags=socket.AI_PASSIVE)
        family, stype, proto, _name, addr = infos[0]
        with socket.socket(family, stype, proto) as s:
            s.bind(addr)
        return None
    except OSError as e:
        return str(e)


def _pair_problem(cert: str, key: str) -> Optional[tuple]:
    """Why the certificate pair *cert*/*key* cannot be used, as ``(kind, what)`` with
    kind "gone", "unreadable" or "damaged"; None when it loads as a certificate chain
    with its key. A key with a password is not loaded here: at a terminal a person can
    see, the server asks for it when it starts; otherwise the pair counts as
    "damaged"."""
    import ssl

    from localm import startnotes
    head = b""
    for path in (cert, key):
        try:
            with open(path, "rb") as f:
                head = f.read(65536)
        except FileNotFoundError:
            return "gone", f"{path} is not there"
        except OSError as e:
            return "unreadable", f"{path} cannot be read: {e.strerror or e}"
    if b"ENCRYPTED" in head:
        hidden = not startnotes.typed() and os.environ.get("LOCALM_OWN_CONSOLE")
        if startnotes.can_ask() and not hidden:
            return None
        return "damaged", f"{key} needs a password and there is no terminal to type it at"
    try:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
    except (OSError, ValueError) as e:
        return "damaged", f"{cert} does not load with {key}: {e}"
    return None


def _config_tls_pair(cfg: dict):
    """The usable custom TLS pair from config, or ``None``.

    ``(tls_cert, tls_key)`` when both keys are set and the pair loads
    (:func:`_pair_problem`). Anything else returns None with a WARNING naming what
    is wrong and, when one of the keys is set, a start note; the caller serves with
    the built-in certificate."""
    from rich.markup import escape

    from localm import startnotes
    cert = str(cfg.get("tls_cert") or "").strip()
    key = str(cfg.get("tls_key") or "").strip()
    if not cert and not key:
        return None
    if not (cert and key):
        problem = ("both tls_cert and tls_key must be set (only "
                   + ("tls_cert" if cert else "tls_key") + " is)")
    else:
        found = _pair_problem(cert, key)
        if found is None:
            return cert, key
        problem = found[1]
    msg = (f"configured TLS certificate pair is unusable ({problem}) - "
           f"using localm's built-in certificate instead")
    startnotes.note("tls_own_unused", msg)
    console.print(f"[yellow]{escape(msg)}[/yellow]")
    return None


def _stand_in_tls(hostnames: list, why: Exception) -> tuple:
    """A certificate under ``<home>/tmp`` for this run, with a start note."""
    from localm import startnotes, tls
    from localm.config import home_dir
    pair = tls.ensure_cert(home_dir() / "tmp" / "tls-stand-in", hostnames=hostnames)
    startnotes.note("tls_stand_in", f"the built-in certificate cannot be used ({why}); "
                    "a stand-in serves until it can be read again.")
    return pair


def _built_in_tls(host) -> tuple:
    """``(cert_path, key_path)`` of the built-in certificate for *host*. A damaged one
    is moved aside (``tls.set_aside``) and a new one made. When the files cannot be
    read, a stand-in under ``<home>/tmp`` serves this run and they stay as they are.
    Either case leaves a start note."""
    from localm import netname, startnotes, tls
    from localm.config import home_dir
    # Put the reachable NAMES (localm.local, <hostname>.local, the Tailscale
    # MagicDNS name) in the cert alongside the bind IP. Best-effort; never
    # blocks TLS.
    hostnames = [host, *netname.cert_hostnames()]
    try:
        return tls.ensure_cert(home_dir(), hostnames=hostnames)
    except tls.CADamaged as e:
        damage = e
    except (tls.CAUnusable, OSError) as e:
        return _stand_in_tls(hostnames, e)
    try:
        kept = tls.set_aside(home_dir())
        pair = tls.ensure_cert(home_dir(), hostnames=hostnames)
    except (tls.CAUnusable, OSError) as e:
        return _stand_in_tls(hostnames, e)
    if kept is not None:
        startnotes.note("tls_new", f"{damage} A new certificate was made; the old files "
                        f"are in {kept}.")
    return pair


def _resolve_tls(host, *, no_tls, tls_cert, tls_key):
    """Decide TLS for a bind and return ``(ssl_certfile, ssl_keyfile)`` - or
    ``(None, None)`` for plain HTTP.

    Built-in TLS: on any non-loopback bind localm mints its own local-CA
    certificate (:func:`_built_in_tls`), so the API key and all traffic are
    encrypted. ``--no-tls`` forces plain HTTP; ``--tls-cert``/``--tls-key``
    override with a user-supplied pair on any bind. A pair from the command line
    that cannot be used is replaced by the built-in certificate, on loopback too,
    with a start note. Raises click.UsageError on a half-specified override and,
    for a typed start, on a file that is not there. The cert-generation path may
    raise on a broken crypto stack, and the caller refuses to fall back to
    cleartext.

    The GUI-settable config keys are the persistent, flag-less forms and CLI
    flags win over all of them: ``tls_enabled`` False acts as --no-tls (only
    when --no-tls was not itself passed), and a usable ``tls_cert``/
    ``tls_key`` pair acts as the override pair (see _config_tls_pair).
    """
    from localm import startnotes
    if tls_cert or tls_key:
        if not (tls_cert and tls_key):
            raise click.UsageError(
                "--tls-cert and --tls-key must be provided together.")
        found = _pair_problem(str(tls_cert), str(tls_key))
        if found is None:
            return str(tls_cert), str(tls_key)
        kind, what = found
        if kind == "gone" and startnotes.typed():
            raise click.UsageError(f"--tls-cert/--tls-key: {what}.")
        msg = (f"the certificate given on the command line is not used ({what}); "
               "localm serves with its built-in certificate")
        startnotes.note("tls_own_unused", msg)
        console.print(msg, markup=False)
        return _built_in_tls(host)
    from localm.bindhost import is_loopback_host
    from localm.config import load_config
    cfg = load_config()
    if not no_tls and cfg.get("tls_enabled", True) is False:
        no_tls = True
    if no_tls or is_loopback_host(host):
        return None, None
    pair = _config_tls_pair(cfg)
    if pair is not None:
        return pair
    return _built_in_tls(host)


def _setup_tls_or_exit(host, *, no_tls, tls_cert, tls_key):
    """Resolve TLS for *host*, or exit(2) rather than silently serve a network
    bind in cleartext. Returns ``(ssl_certfile, ssl_keyfile)`` (cert is None for
    plain HTTP)."""
    from rich.markup import escape

    try:
        return _resolve_tls(host, no_tls=no_tls, tls_cert=tls_cert, tls_key=tls_key)
    except click.UsageError:
        raise
    except Exception as e:
        from localm.debuglog import logger
        logger.error("could not set up built-in TLS for %s, refusing the bind: %s", host, e)
        console.print(f"[bold red]Could not set up built-in TLS: {escape(str(e))}[/bold red]")
        console.print(
            "[bold red]Refusing to serve a network bind in cleartext. Re-run with "
            "--no-tls to force HTTP (the API key would cross the network "
            "unencrypted), or pass --tls-cert/--tls-key.[/bold red]")
        sys.exit(2)




def _complete_model_name(ctx, param, incomplete):
    """Shell-completion callback: registered model names matching the prefix."""
    try:
        from localm.config import load_registry as _lr
        return sorted(n for n in _lr() if n.startswith(incomplete))
    except Exception:
        return []




def _stdout_is_a_pipe() -> bool:
    """True when stdout is a PIPE - the only shape in which a downstream consumer
    (``localm ... | head``, ``| findstr``) can close the far end under us.

    This is the discriminator for a bare EINVAL, which Windows raises for a broken
    pipe AND for a broad set of genuine I/O misuse. On Windows an early pipe close
    surfaces as OSError errno=22 with isinstance(e, BrokenPipeError) False, so the
    exception alone cannot be trusted, while os.fstat reports S_ISFIFO True for
    that same stdout at the handler and False for a console or a file redirect."""
    import os
    import stat
    try:
        return stat.S_ISFIFO(os.fstat(sys.stdout.fileno()).st_mode)
    except Exception:
        # No fileno (a wrapped/replaced stdout) or stdout is gone: not a pipe we
        # can confirm, so an EINVAL here is treated as a REAL error and reported.
        return False


SUBCOMMAND_ARGS = "localm.subcommand_args"


def _session_mode_param(cmd):
    """The parameter of *cmd* that selects the session mode: an option whose
    type is a ``click.Choice`` of exactly the ``audit.SessionMode`` values, or
    None."""
    from localm.audit import SessionMode
    modes = {m.value for m in SessionMode}
    for p in cmd.params:
        if (isinstance(p, click.Option) and isinstance(p.type, click.Choice)
                and {str(c).lower() for c in p.type.choices} == modes):
            return p
    return None


def _export_subcommand_mode(ctx) -> None:
    """When the subcommand in *ctx* takes a session-mode option
    (:func:`_session_mode_param`) and was given a value, export it as
    ``audit.MODE_ENV_VAR``, as that subcommand does itself, so the steps the
    group runs before it follow the same session mode. The arguments are parsed
    by the subcommand's own parser without callbacks. Arguments it cannot parse
    export nothing (the subcommand then reports them); any other failure exports
    nothing and is logged at debug level. Never raises."""
    import os
    try:
        from localm.audit import MODE_ENV_VAR, SessionMode
        args = ctx.meta.get(SUBCOMMAND_ARGS)
        if not args:
            return
        name, cmd, rest = ctx.command.resolve_command(ctx, list(args))
        if cmd is None:
            return
        param = _session_mode_param(cmd)
        if param is None:
            return
        sub = cmd.make_context(name, list(rest), parent=ctx, resilient_parsing=True)
        mode = sub.params.get(param.name)
        if isinstance(mode, str) and mode.strip():
            os.environ[MODE_ENV_VAR] = SessionMode(mode.strip().lower()).value
    except click.ClickException:
        return
    except Exception as e:   # noqa: BLE001 - see test_a_failing_mode_read_never_stops_the_command
        try:
            from localm.debuglog import logger
            logger.debug("could not read the subcommand's --mode before the start-up "
                         "steps (%s: %s); they follow the configured mode",
                         type(e).__name__, e)
        except Exception:   # noqa: BLE001
            pass

HELP_REQUESTED = "localm.help_requested"
HELP_OPTION_NAMES = ["-h", "--help"]


def _own_help_names(cmd: click.Command) -> None:
    """Give *cmd* and every command nested in it ``HELP_OPTION_NAMES`` unless
    it names its own help options."""
    cmd.context_settings.setdefault("help_option_names", list(HELP_OPTION_NAMES))
    for sub in getattr(cmd, "commands", {}).values():
        _own_help_names(sub)


#: Parameters without the type ``click.Path`` whose text may name a file or folder.
PATH_PARAMETERS = frozenset({
    "cwd", "draft_model", "mmproj", "model", "model_spec", "out", "path", "paths",
    "pull_spec", "rag_roots", "target"})


def _opened(text, several: bool) -> list:
    """*text* as a file name typed on Windows: ``~``, ``$NAME`` and ``%NAME%``
    replaced, then ``*``, ``?`` and ``[...]`` by the files they match: all of them
    when *several*, otherwise only a single match. Without one, the text stays.
    The name of something that exists is never taken for a pattern."""
    if not isinstance(text, str) or os.path.lexists(text):
        return [text]
    text = os.path.expandvars(os.path.expanduser(text))
    matches = [] if os.path.lexists(text) else glob(text, recursive=True)
    return matches if matches and (several or len(matches) == 1) else [text]


def _names_a_file(param, ctx) -> bool:
    """True when what is typed for *param* names a file or folder: by its type, by
    ``PATH_PARAMETERS``, or as the value of a setting that is one."""
    if isinstance(param.type, click.Path) or param.name in PATH_PARAMETERS:
        return True
    from localm.settings_schema import is_path_setting
    return param.name == "value" and is_path_setting(ctx.params.get("key") or "")


def _open_file_names(cmd) -> None:
    """Make every parameter of *cmd* and of the commands inside it that names a file
    or folder take what is typed on Windows through ``_opened``. The command
    ``coder`` takes its file names as typed, too."""
    for name, sub in getattr(cmd, "commands", {}).items():
        if name != "coder":
            _open_file_names(sub)
    for param in cmd.params:
        def cast(ctx, value, param=param, cast=param.type_cast_value):
            if value is not None and _names_a_file(param, ctx):
                many = param.multiple or param.nargs != 1
                found = [x for v in (value if many else [value]) for x in _opened(v, param.nargs == -1)]
                value = found if many else found[0]
            return cast(ctx, value)
        param.type_cast_value = cast


def _hand_typed_arguments(group, ctx, args, chain=()) -> None:
    """Register the typed arguments of the command *args* names under *group*
    (``typedtext.HANDED_FIELDS``, and a job's name) before it runs, and keep
    the arguments that name a model or a file, a model search's words included."""
    if not args:
        return
    command = group.get_command(ctx, args[0])
    if command is None:
        return
    sub = command.make_context(args[0], list(args[1:]), parent=ctx, resilient_parsing=True)
    chain = (*chain, args[0])
    if isinstance(command, click.Group):
        rest = [*(getattr(sub, "_protected_args", None) or ()), *sub.args]
        _hand_typed_arguments(command, sub, rest, chain)
        return
    fields = typedtext.HANDED_FIELDS | ({"name"} if "job" in chain else set())
    for key, value in sub.params.items():
        if key in fields and chain[0] != "search":
            typedtext.hand_fields(value, handed=True)
        elif chain[0] == "search" or key in typedtext.TECHNICAL_FIELDS or key == "name":
            typedtext.keep_all(value)


class _GracefulGroup(click.Group):
    """Single, cross-cutting failure handler for the whole CLI.

    Every subcommand (run, gui, serve, coder, setup-llama, ...) is invoked
    through this group, so an unexpected crash anywhere is caught in ONE place:
    it prints "sorry, X went wrong because Y" and offers a prefilled, editable
    bug report. A command that hits a known problem raises bugreport.LocalmError
    with a summary/reason; it does no reporting itself.

    User errors (ClickException / bad usage), Ctrl+C, and clean exits pass
    through untouched. A model load refusal (ModelRefusedError) is printed as a
    refusal and exits 1, with no bug report."""

    def main(self, args=None, prog_name=None, complete_var=None,
             standalone_mode=True, windows_expand_args=True, **extra):
        """Run as ``click.Group.main`` does, with the arguments as typed whatever
        *windows_expand_args* says: only a parameter that names a file or folder has
        ``~``, variables and ``*`` replaced on Windows (``_open_file_names``)."""
        options: dict[str, Any] = dict(
            extra, prog_name=prog_name, complete_var=complete_var,
            standalone_mode=standalone_mode, windows_expand_args=False)
        return super().main(args, **options)

    def parse_args(self, ctx, args):
        """Parse as ``click.Group`` does and keep the subcommand's name and
        arguments in ``ctx.meta[SUBCOMMAND_ARGS]`` for the group callback."""
        rest = super().parse_args(ctx, args)
        ctx.meta[SUBCOMMAND_ARGS] = [*getattr(ctx, "_protected_args", ()), *ctx.args]
        return rest

    def add_command(self, cmd, name=None) -> None:
        """Register *cmd* with ``-h`` and ``--help`` as its own help options,
        and those of every command inside it, so its help option is the same
        whether it is first invoked through this group or on its own (Click
        builds a command's help option once, from the first context)."""
        _own_help_names(cmd)
        super().add_command(cmd, name)

    def resolve_command(self, ctx, args):
        """Resolve the subcommand and record in ``ctx.meta[HELP_REQUESTED]``
        whether its arguments ask for help (``-h`` or ``--help`` before any
        ``--``). The group callback runs before the subcommand parses."""
        given = list(args[1:])
        if "--" in given:
            given = given[:given.index("--")]
        ctx.meta[HELP_REQUESTED] = any(a in ("-h", "--help") for a in given)
        return super().resolve_command(ctx, args)

    def invoke(self, ctx):
        try:
            _hand_typed_arguments(self, ctx, ctx.meta.get(SUBCOMMAND_ARGS, []))
        except Exception:
            # The command itself parses the same arguments next and reports a bad one.
            from localm.debuglog import logger as _log
            _log.debug("the command's typed arguments were not registered", exc_info=True)
        try:
            return super().invoke(ctx)
        except (SystemExit, KeyboardInterrupt, click.exceptions.Abort,
                click.exceptions.Exit, click.ClickException):
            raise
        except OSError as e:
            from localm.storekit import StoreFileBusy
            if isinstance(e, StoreFileBusy):
                raise click.ClickException(e.strerror or str(e)) from e
            # A downstream consumer closing the pipe early (`localm ... | head`,
            # `| findstr`) surfaces as BrokenPipeError, or on Windows as an OSError
            # EPIPE/EINVAL from the stdout flush. Do not report that; exit as if
            # killed by SIGPIPE. A real OSError falls through to reporting.
            #
            # EINVAL counts as a pipe close ONLY when stdout is actually a pipe,
            # because Windows also raises errno 22 for genuine I/O misuse: reading
            # a directory as a file, an invalid or reserved path, a bad handle,
            # some native/ctypes and socket calls. EPIPE needs no such
            # qualification. A genuine EINVAL raised while stdout happens to be a
            # pipe is still read as a pipe close.
            import errno
            if (isinstance(e, BrokenPipeError)
                    or e.errno == errno.EPIPE
                    or (e.errno == errno.EINVAL and _stdout_is_a_pipe())):
                try:
                    sys.stdout.close()
                except Exception:
                    pass
                raise SystemExit(0) from e
            self._report_failure(ctx, e)
            raise SystemExit(1) from e
        except Exception as e:
            from localm.inference.backends.base import ChosenCardMissingError, ModelRefusedError
            if isinstance(e, ModelRefusedError):
                from .missing_cards import commands
                more = commands() if isinstance(e, ChosenCardMissingError) else ""
                raise click.ClickException(f"{e} {more}".strip()) from e
            if getattr(ctx, "invoked_subcommand", None) in _SERVER_COMMANDS:
                _repair_start(e)
            self._report_failure(ctx, e)
            raise SystemExit(1) from e

    @staticmethod
    def _report_failure(ctx, e):
        # Guarded so reporting can never itself crash the handler; a failure to
        # report falls back to a one-line message.
        try:
            from localm import bugreport
            from localm.audit import automatic_write_allowed, request_privacy
            interactive = bugreport.stdin_is_interactive()
            command = getattr(ctx, "invoked_subcommand", None)
            from localm.debuglog import logger as _log
            _log.debug("command %s failed", command, exc_info=(type(e), e, e.__traceback__))
            # A failed chat command reports under the chat surface's mode.
            with request_privacy(command == "run"
                                 and not automatic_write_allowed("chat")):
                if isinstance(e, bugreport.LocalmError):
                    bugreport.report_failure(
                        summary=e.summary, reason=e.reason,
                        error=e.__cause__ or e, context=e.context,
                        interactive=interactive)
                else:
                    bugreport.report_failure(
                        summary="localm hit an unexpected error",
                        reason=str(e), error=e,
                        context={"command": command},
                        interactive=interactive)
        except Exception:
            # Broken-pipe is handled above, so stdout is live here for a real
            # failure.
            from rich.markup import escape
            console.print(f"[red]localm failed:[/red] {escape(str(e))}")




def running_server(*, allow_url_override: bool = True):
    """The localm server serving this directory: ``(url, headers)``, or None.

    ``url`` is a bare origin (no trailing slash), ``headers`` already carries
    the right credential: the owner key (``LOCALM_API_KEY`` env, else the
    persisted ``auth.key``) when one is configured, otherwise the discovered
    instance's own attach token - the 0600 per-instance registry field that
    the open-mode management gate accepts in place of a key. A caller that
    skips this and builds its own headers gets a 403 on the default, keyless
    install.

    Returns None rather than exiting, leaving the caller to decide what to do
    without a server.

    *allow_url_override*: honour ``LOCALM_URL`` (a server root or a ``/v1``
    base) for a different instance. Its attach token comes from this home's
    registry entry at exactly that address; with none, a keyless server there
    needs ``LOCALM_API_KEY``.
    """
    from .. import instances
    from ..auth import resolve_bearer_headers
    from ..config import home_dir

    if allow_url_override:
        from ..localm_url import env_root, registry_token
        override = env_root()
        if override:
            return override, resolve_bearer_headers(registry_token(override))
    entry = instances.find_attachable(home_dir(), instances.resolve_root_dir())
    if entry is None:
        return None
    scheme = entry.get("scheme", "http")
    url = f"{scheme}://{url_host(self_connect_host(entry.get('host')))}:{entry.get('port')}"
    return url, resolve_bearer_headers(entry.get("token"))


def server_call(url, headers, method: str, path: str, *, timeout: float = 30.0,
                params=None, json_body=None, not_found: str = "unsupported") -> tuple:
    """Call *path* on a discovered localm server. Returns ``(state, payload)``.

    *state* is one of:
      ``"ok"``           - payload is the parsed body
      ``"unauthorized"`` - the server wants a credential this client lacks
      ``"unsupported"``  - this server has no such route (an older localm, or
                           a plugin whose routes are not mounted)
      ``"missing"``      - 404 on a route whose 404 means "no such object"
      ``"http"``         - some other HTTP status; payload is ``(code, detail)``
      ``"unreachable"``  - could not connect; payload is a short reason

    *not_found* names what a 404 MEANS on this particular path, because the
    status code alone cannot tell you. On ``/v1/comfy/status`` a 404 is an
    older server with no such route; on ``/api/jobs/<id>/cancel`` the route
    exists and 404s for an id that is not there (or not yours). Pass
    ``not_found="missing"`` where the object, not the route, is what is
    absent. A 405 is never *not_found*; it always maps to ``unsupported``.
    """
    import requests

    from .. import tls
    from ..credential_redirects import CredentialRedirectRefused
    from ..http_ssl import send
    try:
        r = send(method, f"{url}{path}", generic=True, headers=headers,
                 params=params, json=json_body, timeout=timeout,
                 verify=tls.requests_verify(url))
    except CredentialRedirectRefused as e:
        return "unauthorized", str(e)
    except requests.RequestException as e:
        return "unreachable", type(e).__name__
    if r.status_code in (401, 403):
        return "unauthorized", r.status_code
    if r.status_code == 404:
        return not_found, r.status_code
    if r.status_code == 405:
        # A POST to a path this server does not serve comes back 405, not 404
        # (only GET produces a 404 there), so 405 means the route is absent.
        # Always "unsupported", never *not_found*: a mounted route with a
        # genuinely absent object answers 404 with its own detail.
        return "unsupported", r.status_code
    if not r.ok:
        detail = ""
        try:
            detail = (r.json() or {}).get("detail", "")
        except (ValueError, AttributeError, RecursionError):
            detail = (r.text or "")[:200]
        return "http", (r.status_code, detail)
    try:
        return "ok", r.json()
    except (ValueError, RecursionError):
        # A 200 whose body is not JSON means something other than localm
        # answered on that port, not an empty/negative result.
        return "http", (r.status_code, "the reply was not JSON")


def report_server_failure(state, payload, what: str) -> None:
    """Print why *what* could not be done, naming WHICH failure happened.

    Never prints a negative RESULT - every branch here is "could not ask".

    *what* is caller-supplied and is escaped. *payload* is escaped for the
    "unreachable" branch (``type(e).__name__``) and for ``detail`` (the
    "http" branch, untrusted server-response text). ``code`` is
    ``r.status_code`` from ``requests``, always an ``int``, so it is left
    unescaped."""
    from rich.markup import escape

    what = escape(what)
    if state == "unreachable":
        console.print(f"[red]Could not reach the localm server[/red] to {what} "
                      f"({escape(str(payload))}).")
    elif state == "unauthorized" and isinstance(payload, str):
        console.print(f"[red]The localm server refused this request[/red] "
                      f"({what}): {escape(payload)}")
    elif state == "unauthorized":
        console.print(f"[red]The localm server refused this request[/red] "
                      f"({what}). Set LOCALM_API_KEY to the server's key, or "
                      "run from the install whose auth.key it uses.")
    elif state == "unsupported":
        console.print(f"[yellow]![/yellow]  This server has no route to {what} "
                      "(it predates this feature).")
    elif state == "missing":
        console.print(f"[red]Could not {what}[/red]: the server has no such "
                      "item (it may have already finished and been forgotten).")
    else:
        code, detail = payload if isinstance(payload, tuple) else (payload, "")
        console.print(f"[red]Could not {what} (HTTP {code})[/red]"
                      + (f": {escape(str(detail))}" if detail else ""))


def no_server_message(what: str) -> None:
    """Say that *what* needs a running localm server, and how to get one.

    *what* is caller-supplied (see report_server_failure); the directory is a
    real filesystem path from ``instances.resolve_root_dir()`` and can
    legitimately contain brackets. Both escaped."""
    from rich.markup import escape

    from .. import instances
    console.print(f"[red]No running localm server found for this directory[/red] "
                  f"- {escape(what)} needs one.")
    console.print(f"[dim]Directory:[/dim] {escape(instances.resolve_root_dir())}")
    console.print("[dim]Start one with[/dim] localm gui  [dim]or[/dim]  "
                  "localm serve <model>[dim], or set LOCALM_URL to target a "
                  "different instance.[/dim]")


def _read_version_for_cli() -> str:
    """Version string for ``localm --version``: the live VERSION file, falling
    back to a static string if unreadable."""
    try:
        from localm._version import read_version
        return read_version()
    except Exception:
        from localm import __version__
        return __version__




@click.group(cls=_GracefulGroup, context_settings={"help_option_names": HELP_OPTION_NAMES})
@click.version_option(_read_version_for_cli(), prog_name="localm")
def main() -> None:
    """Run local LLMs offline - HuggingFace and GGUF models, AMD/NVIDIA/CPU."""
    # Install the process-wide graceful-failure net: a crash anywhere - a
    # background thread (preload, jobs, coder), or any uncaught main-thread
    # error - becomes a "sorry X for Y" + bug-report offer instead of a hard
    # crash. _GracefulGroup still handles per-command errors; this covers
    # everything the group does not wrap.
    from localm import bugreport
    from localm.debuglog import honor_env_debug, install_ring_buffer
    # Always-on, in-memory recent-activity buffer a bug report can carry, even
    # without --debug. INFO+ only, so chat content (logged at DEBUG) never
    # enters it.
    install_ring_buffer()
    # Honour LOCALM_DEBUG=1 by opening the log file, not just flipping verbose
    # semantics. No-op unless the env var is set.
    honor_env_debug()
    from localm._mp_spawn import prepare_localm_process
    prepare_localm_process("localm")
    bugreport.install_global_handlers()
    ctx = click.get_current_context()
    _export_subcommand_mode(ctx)
    if not ctx.meta.get(HELP_REQUESTED):
        _update_steps_at_start(ctx.invoked_subcommand)
        if ctx.invoked_subcommand in _SERVER_COMMANDS:
            from localm import integrity
            integrity.startup(say=lambda text: click.echo(f"localm: {text}", err=True),
                              on_close=ctx.call_on_close)


def _update_steps_at_start(command) -> None:
    """The update steps at the start of *command*: none in a process a restart
    of this localm re-executed (it carried them out; ``LOCALM_UPDATE_STEPS_DONE``
    names this version, and is removed here whatever it names), one later
    restart in a server a restart by an older localm re-executed
    (:func:`_defer_update_steps_to_a_restart`), else the pending or caught-up
    runtime and component updates now. A marker naming another version was
    carried through an older build's restart and does not count."""
    import os
    from localm import _version
    _log_applied_update(command)
    done = os.environ.pop("LOCALM_UPDATE_STEPS_DONE", None)
    if done and done == _version.read_version():
        _old_client_checks(command)
        return
    if os.environ.get("LOCALM_RESTART_IN_PROGRESS") and command in _SERVER_COMMANDS:
        if not _defer_update_steps_to_a_restart():
            _old_client_checks(command)
        return
    _finish_pending_runtime_update(command)
    _finish_pending_component_update(command)
    _old_client_checks(command)


def _log_applied_update(command) -> None:
    """Record the last update in the management log once the version it installed runs
    (``updater.log_applied_update``), except in a process an update started
    (``LOCALM_UPDATE_ID``) and in localm's hidden commands."""
    import os
    if "LOCALM_UPDATE_ID" in os.environ or str(command or "").startswith("_"):
        return
    from localm import updater
    from localm.config import home_dir
    updater.log_applied_update(home_dir())


def _old_client_checks(command) -> None:
    """The checks of the first start after an older localm installed this version with
    its own updater (``updater_old_clients.at_start``), skipped in a process an update
    started (``LOCALM_UPDATE_ID``), in localm's hidden commands, in ``localm mcp``
    (its stdout is the protocol; a later start runs them), in a pip install, in the
    container image and in a git clone (its files are git's). What they say goes to
    stderr. When they failed and this version must not go on, print why, start the
    previous version with this command's arguments where it is back
    (``updater_old_clients.go_on``) and exit with its status, else with status 1."""
    import os
    if ("LOCALM_UPDATE_ID" in os.environ or str(command or "").startswith("_")
            or command == "mcp"):
        return
    from rich.markup import escape
    try:
        from localm import _version, updater, updater_old_clients
        root = updater.repo_root()
        if (updater.is_site_packages_install(root) or updater.in_container_image()
                or updater.is_git_clone(root)):
            return
        from localm.config import home_dir
        note = updater_old_clients.at_start(
            root=root, home=home_dir(), version=_version.read_version(),
            say=lambda m: err_console.print(f"[dim]{escape(m)}[/dim]"),
            warn=lambda m: err_console.print(f"[yellow]{escape(m)}[/yellow]"),
            server=command in _SERVER_COMMANDS)
    except Exception as e:
        err_console.print(f"[yellow]The checks of the last update could not run "
                          f"({escape(str(e))}); they run at the next start.[/yellow]")
        return
    if note:
        err_console.print(f"[yellow]{escape(note)}[/yellow]")
        raise SystemExit(updater_old_clients.go_on(
            note, root=root, argv=sys.argv[1:],
            say=lambda m: err_console.print(escape(m)),
            warn=lambda m: err_console.print(f"[yellow]{escape(m)}[/yellow]")))


# Commands whose process a restart re-executes (a server).
_SERVER_COMMANDS = frozenset({"gui", "serve"})


def _defer_update_steps_to_a_restart() -> bool:
    """In a server a restart by an older localm re-executed (one whose restart
    does not carry out the update steps, so ``LOCALM_UPDATE_STEPS_DONE`` is
    unset): when a runtime or component update is pending, or this version's
    pins differ from what is installed, set ``LOCALM_FINISH_UPDATE_AFTER_START``
    so the server restarts itself once it is answering, and that restart (this
    version's) carries the steps out with its models unloaded
    (``http_server._finish_pending_runtime_update``). The server first answers,
    so an older build's update watchdog sees it come up. Returns whether it set
    it. Never raises."""
    import os
    try:
        from localm import updater, updater_components, updater_runtime
        root = updater.repo_root()
        needed = (updater_runtime.read_pending() is not None
                  or updater_components.read_pending() is not None
                  or updater_runtime.plan(root, root).get("reprovision")
                  or any(p["update"] for p in updater_components.plan(root, root, deep=False)))
    except Exception as e:
        console.print(f"[yellow]Could not check whether this localm version's runtime and "
                      f"components are installed ({e}); they are checked on the next start."
                      "[/yellow]")
        return False
    if needed:
        os.environ["LOCALM_FINISH_UPDATE_AFTER_START"] = "1"
        console.print("[dim]This localm version's native runtime or components are not "
                      "installed yet; localm restarts once to install them.[/dim]")
    return bool(needed)


def _finish_pending_runtime_update(command) -> None:
    """Before *command* (the subcommand name) loads the native runtime, carry out
    the runtime re-provision the last update left pending, or one
    ``updater_runtime.catch_up`` finds needed because the installed runtime is
    not the build this release pins (``updater_runtime.finish_pending``), and
    print its outcome. Skipped for every other command. The start-up hook skips
    it in a process a restart re-executed: a restart of this localm carried the
    steps out already (``LOCALM_UPDATE_STEPS_DONE``), and after a restart by an
    older build the server restarts once to carry them out
    (:func:`_defer_update_steps_to_a_restart`). A failure is printed, the
    previous runtime stays in use, the command still runs, and the next start
    tries again. When the re-provision an update left pending fails and the
    previous runtime cannot be kept (``state`` ``failed``), the update is rolled
    back (:func:`_roll_back_update_at_start`), unless a repair recorded it."""
    from localm import updater_runtime
    if command not in updater_runtime.RUNTIME_COMMANDS:
        return
    try:
        from rich.markup import escape
        pending = updater_runtime.read_pending()
        if pending is not None:
            console.print(f"[dim]Finishing the native runtime update from the last localm "
                          f"update ({escape(str(pending.get('backend')))} "
                          f"{escape(str(pending.get('target')))}) ...[/dim]")
        else:
            found = updater_runtime.catch_up(repair=True)
            if found is None:
                return
            if found.get("kernel_packs"):
                console.print(f"[dim]This localm release {escape(str(found['note']))} "
                              "...[/dim]")
            else:
                console.print(f"[dim]This localm release uses the "
                              f"{escape(str(found['backend']))} runtime "
                              f"{escape(str(found['target']))}, but "
                              f"{escape(str(found['current']))} is installed; updating it "
                              "...[/dim]")
        status = updater_runtime.finish_pending(
            say=lambda m: console.print(f"[dim]{escape(m)}[/dim]"))
    except Exception as e:
        console.print(f"[yellow]The pending native runtime update could not be carried out "
                      f"({e}); it stays pending.[/yellow]")
        return
    if status is not None:
        from rich.markup import escape
        style = "green" if status["state"] in ("updated", "current") else "yellow"
        console.print(f"[{style}]Native runtime: {escape(status['note'])}[/{style}]")
        if status["state"] == "failed" and pending is not None and not pending.get("repair"):
            from localm import updater_components
            updater_components.clear_pending()
            _roll_back_update_at_start("the native runtime of this update could not be "
                                       "installed")



def _finish_pending_component_update(command) -> None:
    """Before *command* (the subcommand name) uses a provisioned component,
    carry out the component update the last update left pending, or one
    ``updater_components.catch_up`` finds needed because an installed
    component (the sd.cpp or KoboldCpp runtime, the managed ComfyUI, the uv
    inside localm) is not at the pin this release ships
    (``updater_components.finish_pending``), and print each step and the
    outcome. Skipped for every other command, and by the start-up hook in a
    process a restart re-executed (see :func:`_finish_pending_runtime_update`).
    A failure is printed, the previous versions stay in use, the command still
    runs, and the next start tries again; when the component update an update
    left pending fails (``state`` ``failed``; ``waiting`` keeps it pending), the
    update is rolled back
    (:func:`_roll_back_update_at_start`), unless a repair recorded it."""
    from localm import updater_components
    if command not in updater_components.COMPONENT_COMMANDS:
        return
    from rich.markup import escape
    pending = None
    try:
        pending = updater_components.read_pending()
        if pending is not None:
            console.print("[dim]Finishing the component update from the last localm "
                          "update ...[/dim]")
        else:
            found = updater_components.catch_up(repair=True)
            if found is None:
                return
            pending = updater_components.read_pending()
            console.print(f"[dim]This localm release ships other versions of installed "
                          f"components: {escape(updater_components.summary(found) or '')}"
                          " ...[/dim]")
        status = updater_components.finish_pending(
            say=lambda m: console.print(f"[dim]{escape(m)}[/dim]"))
        if status is None and updater_components.catch_up(repair=True) is not None:
            pending = updater_components.read_pending()
            status = updater_components.finish_pending(
                say=lambda m: console.print(f"[dim]{escape(m)}[/dim]"))
    except Exception as e:
        console.print(f"[yellow]The pending component update could not be carried out "
                      f"({escape(str(e))}); it is retried on the next start.[/yellow]")
        return
    if status is not None and status.get("note"):
        style = "green" if status["state"] in ("updated", "current") else "yellow"
        console.print(f"[{style}]Components: {escape(status['note'])}[/{style}]")
    if (status is not None and status["state"] == "failed"
            and pending is not None and not pending.get("repair")):
        _roll_back_update_at_start("the components of this update could not be installed")


def _repair_start(error: Exception) -> None:
    """``start_repair.handle`` for a server start that failed with *error*."""
    try:
        from localm import start_repair
        start_repair.handle(error)
    except Exception as e:
        console.print(f"localm: the repair could not run: {type(e).__name__}: {e}", markup=False)


def _roll_back_update_at_start(why: str) -> None:
    """Roll the last update back (``updater.rollback_last``: components and venv,
    runtime, code) because *why*, print each step and the outcome, and run the command
    again in a new process, which runs the code put back; its exit status ends this one.
    Exits with status 1 when the rollback fails, or when this process already is that
    second run. Never returns."""
    from rich.markup import escape
    # Loaded before the rollback replaces the files.
    from localm import _version, start_repair, updater
    from localm.bugreport import LocalmError
    console.print(f"[yellow]localm {escape(_version.AT_START)}: {escape(why)}; rolling the "
                  "update back ...[/yellow]")
    try:
        updater.rollback_last(say=lambda m: console.print(f"[dim]{escape(m)}[/dim]"))
    except LocalmError as e:
        console.print(f"[red]The update could not be rolled back ({escape(e.summary)}: "
                      f"{escape(str(e.reason))}). localm {escape(_version.read_version())} is "
                      "installed; `localm doctor` shows which parts disagree.[/red]")
        raise SystemExit(1) from None
    if start_repair.after_rollback():
        console.print(f"[yellow]localm {escape(_version.read_version())} and its parts were put "
                      "back.[/yellow]")
        raise SystemExit(1)
    console.print(f"[yellow]localm {escape(_version.read_version())} and its parts were put "
                  "back. Starting it again...[/yellow]")
    start_repair.run_again(start_repair.ROLLED_BACK_ENV)


def console_main() -> None:
    """The ``localm`` console-script entry point (pyproject [project.scripts]).

    Guards that the process is inside the project venv, then runs the CLI
    group. Separate from ``main``, which in-process callers invoke directly and
    which applies no venv gate."""
    from localm._venvguard import require_venv
    require_venv()
    main()
