# SPDX-License-Identifier: AGPL-3.0-or-later
import logging
import sys

import click

from localm.debuglog import defer_log

from ._core import console, main


# ------------------------------------------------------------------ #
#  Plugin CLI wiring (first-party plugins that ship a Click group)      #
# ------------------------------------------------------------------ #

def _wire_plugin_cli_entries() -> None:
    """Wire each first-party plugin's CLI Click group from its manifest's
    ``cli`` entry point (PluginManager.cli_entries()), so shipping a new
    first-party plugin with a CLI surface needs a manifest line, not a new
    block here. A plugin's optional pip extras gate it via ImportError. It is
    NOT gated on `plugin install`/enabled state, so e.g. `localm coder` stays
    reachable regardless of that toggle.

    The Click command/group's OWN declared name (e.g. jobs/cli.py's
    ``@click.group(name="job")``) is used as-is, not the plugin's catalog
    name: jobs' catalog name is "jobs" but its CLI verb is "job"."""
    import importlib

    from ..plugins.engine import PluginManager
    mgr = PluginManager(None)
    wired = set()
    for name, entry in mgr.cli_entries():
        mod_name, _, attr = entry.partition(":")
        attr = attr or "main"
        try:
            mod = importlib.import_module(mod_name)
            main.add_command(getattr(mod, attr))
            wired.add(name)
        except ImportError as e:
            # An ImportError here is usually an optional pip extra that is not
            # installed (the verb is simply unavailable), but it also catches a
            # broken first-party plugin module. Recorded rather than failing
            # startup, so the two stay distinguishable.
            #
            # defer_log, NOT logger.debug: this runs at module-import time,
            # before Click invokes main() to install any handler, so a direct
            # logger.debug() is dropped at the call.
            defer_log(logging.DEBUG, "plugin CLI %r not wired (import failed): %s",
                      name, e)
    if "coder" not in wired:
        @main.command("coder", context_settings={"ignore_unknown_options": True})
        def _coder_stub(**_):
            """Offline AI coding agent (run: localm plugin install coder to enable)."""
            console.print(
                '[yellow]The coder plugin is not installed or could not be loaded.[/yellow]\n'
                'Install it with:  [bold]localm plugin install coder[/bold]'
            )


_wire_plugin_cli_entries()


def _wire_gui_cli() -> None:
    """Wire the GUI (the WebUI) directly rather than through cli_entries():
    it is core kernel surface, not a PluginManager-tracked plugin (no
    plugin.toml - it is not an installable feature)."""
    try:
        from ..plugins.gui.cli import main as _gui_main
        main.add_command(_gui_main, name="gui")
    except ImportError as e:
        # defer_log, NOT logger.debug: this runs at module-import time, before
        # Click invokes main() to install any handler.
        defer_log(logging.DEBUG, "gui CLI not wired (import failed): %s", e)

        @main.command("gui", context_settings={"ignore_unknown_options": True})
        def _gui_stub(**_):
            """The web UI (currently unavailable - see the error below)."""
            console.print(
                '[yellow]The GUI could not be loaded.[/yellow]\n'
                'It is core to localm, not an optional extra, so this usually '
                'means a broken or partial install. Run with '
                '[bold]LOCALM_DEBUG=1[/bold] to see the import error, then '
                'try:  [bold]pip install -e .[/bold]'
            )


_wire_gui_cli()



# Provision the native llama.cpp binaries into localm's own venv (self-contained).
from ..setup_llama import main as _setup_llama_main


main.add_command(_setup_llama_main, name="setup-llama")


from ..media.sdcpp.cli import main as _setup_sdcpp_main  # noqa: E402

main.add_command(_setup_sdcpp_main, name="setup-sdcpp")

from ..discover import listed_gpus as _listed_gpus  # noqa: E402
from ..media.koboldcpp import cli as _music_cli  # noqa: E402
from ..media.koboldcpp.cli import main as _setup_music_main  # noqa: E402

_music_cli.gpu_list = _listed_gpus
main.add_command(_setup_music_main, name="setup-music")


@main.command("setup-embeddings")
@click.option("--model", "model", default=None,
              help="Embedding model to install (a known key, a registered model "
                   "name, or a path to a GGUF). Persisted as the embedding_model "
                   "config. Default: the current embedding_model config.")
@click.option("-y", "--yes", "yes", is_flag=True,
              help="Skip the pre-switch collection-impact confirmation.")
def setup_embeddings(model, yes=False):
    """Install the on-device embedding model for semantic search (memory + RAG).

    Semantic retrieval uses a small dedicated model (bge-small, ~25 MB) rather
    than the chat model: the bundled GGUF runtime cannot embed a chat model (the
    ctypes binding exposes no create_embedding). This downloads it into
    <home>/models/embeddings/ so memory and RAG retrieval become semantic instead
    of lexical. Respects net_mode=off (a hard kill switch). A freshly downloaded
    known model is also synced into the Model Manager registry (type "embedding")
    so it shows up in `localm list` / the GUI Models page; this sync is best-effort
    and never touches an already-registered or user-pointed model.

    Before anything is written, the model is loaded on the CPU and embeds a test
    string (``probe_embedding_model``). A model that cannot is reported with the
    reason and the command exits 1; with ``--model`` the configured embedding
    model then stays as it was."""
    from pathlib import Path

    from rich.markup import escape

    from ..config import load_config, update_config
    from ..inference.embedder import (DEFAULT_EMBEDDING_MODEL,
                                      KNOWN_EMBEDDING_MODELS,
                                      EmbeddingProbeFailed,
                                      embedding_model_refusal, last_error,
                                      probe_embedding_model,
                                      resolve_embedding_model_path)
    # Whether the ready banner below prints its "existing collections stay
    # lexical" reminder. See
    # TestSetupEmbeddingsPreSwitchConfirm.test_switch_to_model_matching_existing_collection_skips_reembed_note.
    reembed_hint = True
    current = str(load_config().get("embedding_model") or "")
    switching = bool(model) and model != current
    if model:
        refusal = embedding_model_refusal(model)
        if refusal:
            console.print(f"[red]Not switching the embedding model:[/red] {escape(refusal)}")
            sys.exit(1)
        if switching:
            # The third writer of embedding_model, alongside the RAG picker
            # (POST /api/rag/embedding) and PATCH /v1/config. Like those two, it
            # warns what the switch is about to invalidate BEFORE it happens.
            from ..rag import (collection_provenance_note, collection_provenance_report,
                               lexical_only_collection_names)
            affected = collection_provenance_report(candidate_model=model)
            if affected:
                console.print(
                    f"[yellow]{escape(collection_provenance_note(model, affected))}[/yellow]")
                for c in affected:
                    built = (f" (built with {escape(c['built_with'])})"
                             if c.get("built_with") else "")
                    if c.get("mixed"):
                        built += " (mixed: vectors from more than one model)"
                    chunks = f" - {c['n_chunks']} chunks" if c.get("n_chunks") is not None else ""
                    console.print(f"  - {escape(c['name'])}{built}{chunks}")
                if not yes:
                    # NOT abort=True: a script or non-interactive run with
                    # nobody to answer PROCEEDS with the switch. A collection's
                    # chunk text and existing vectors stay on disk either way,
                    # falling back to lexical search until re-embedded.
                    try:
                        proceed = click.confirm("Continue with the switch?")
                    except click.Abort:
                        console.print(
                            "[yellow]Not an interactive terminal, so nothing can "
                            "answer that. Proceeding with the switch - pass --yes "
                            "to silence this prompt next time.[/yellow]")
                        proceed = True
                    if not proceed:
                        raise click.Abort()
            else:
                reembed_hint = bool(lexical_only_collection_names())
    name = (model or current or DEFAULT_EMBEDDING_MODEL).strip()
    kept = (f" The embedding model stays {escape(current or DEFAULT_EMBEDDING_MODEL)}."
            if switching else "")
    console.print(f"Installing embedding model: [bold cyan]{escape(name)}[/bold cyan]")
    path = resolve_embedding_model_path(allow_download=True, spec=name)
    if not path:
        why = last_error()
        console.print(
            "[red]Could not install the embedding model.[/red] "
            + (f"{escape(why)} " if why else "")
            + f"It must be a known key {tuple(KNOWN_EMBEDDING_MODELS)}, a registered "
            "model, or a GGUF path, and network must be enabled (net_mode is not "
            f"'off').{kept}")
        sys.exit(1)
    console.print("Loading it and embedding a test string ...")
    from ..debuglog import native_console_paused
    try:
        with native_console_paused():
            dim = probe_embedding_model(path)
    except EmbeddingProbeFailed as e:
        console.print(
            f"[red]{escape(name)} cannot be used as the embedding model:[/red] "
            f"{escape(str(e))}.{kept}")
        sys.exit(1)
    if switching:
        update_config(lambda c: c.update({"embedding_model": model}))

    synced_note = ""
    try:
        p = Path(path).resolve()
        # Only register a KNOWN-key download (lives directly under the dedicated
        # embeddings dir) - never a user-pointed external GGUF or an already
        # registered model, which keep whatever registration/type they already
        # have (never silently override an existing choice).
        from ..inference.embedder import _EMBEDDING_PINS, _embeddings_dir
        if p.parent == _embeddings_dir().resolve():
            from localm.config import load_registry
            from ..model_manager import find_aliases_by_path, _register, _sanitize_name
            if not find_aliases_by_path(p, load_registry()):
                reg_name = _sanitize_name(f"embedding-{name}")
                known = KNOWN_EMBEDDING_MODELS.get(name)
                pin = _EMBEDDING_PINS.get(known) if known else None
                digest = None
                if pin is not None:
                    from ..inference.embedder import file_sha256
                    if file_sha256(p) == pin[1].lower():
                        digest = pin[1]
                _register(reg_name, p, source="setup-embeddings", model_type="embedding",
                          sha256=digest)
                synced_note = (f"\nRegistered as [bold]{escape(reg_name)}[/bold] "
                               "(type 'embedding') - visible in `localm list` / the GUI.")
    except Exception as e:
        # Best-effort visibility sync only - the embedding model itself is
        # already installed and fully functional regardless of whether this
        # optional Model-Manager registration succeeds. Surfaced at debug
        # level rather than silenced.
        from ..debuglog import logger as _logger
        _logger.debug("setup-embeddings: could not sync into the model registry (%s)", e)

    # Memory records written before an embedder existed carry NO vector, and
    # nothing else fills them in: backfill_vectors' only other caller is the
    # consolidation pass, which is optional and may never run. Below
    # VEC_COVERAGE the semantic gate is unusable and recall falls back to
    # promoting profile facts by IMPORTANCE, so backfill them here and report
    # what actually happened in the ready message below.
    mem_note = ""
    try:
        from ..inference.embedder import get_embedder
        from ..memory.backfill import backfill_all, vectorless_scan
        from ..memory.store import _memory_root as _mem_root

        _root = _mem_root(None)
        pending, unreadable_ns = vectorless_scan(_root)
        if pending or unreadable_ns:
            if pending:
                console.print(f"  Embedding {pending} stored memory item(s) ...")
            from ..debuglog import native_console_paused
            with native_console_paused():
                embedder = get_embedder()
                if embedder is None:
                    raise RuntimeError("the embedding model could not be loaded")
                res = backfill_all(_root, embedder.embed)
            if res["remaining"] or res["unreadable"]:
                bits = []
                if res["embedded"]:
                    bits.append(f"embedded {res['embedded']} item(s)")
                if res["remaining"]:
                    bits.append(f"{res['remaining']} could not be embedded")
                if res["unreadable"]:
                    bits.append(
                        f"{res['unreadable']} namespace(s) could not be read")
                mem_note = ("\nMemory: " + "; ".join(bits) +
                            " - stay lexical, re-run to retry.")
            elif res["embedded"]:
                mem_note = (f"\nMemory: {res['embedded']} stored item(s) embedded, "
                            "so recall is semantic for those too.")
    except Exception as e:
        # Never fail the install over the backfill, and never claim it happened
        # either.
        from ..debuglog import logger as _logger
        _logger.debug("setup-embeddings: memory vector backfill skipped (%s)", e)
        mem_note = ("\nMemory: stored items could not be embedded just now, so "
                    "recall stays lexical for them until this succeeds.")

    reembed_note = (
        "\nExisting RAG collections stay lexical (BM25) until re-embedded: run "
        "`localm rag reembed <name>` for each (works from the chunk text already "
        "stored, no original files needed), or click 're-embed' on the Knowledge "
        "page.") if reembed_hint else ""
    server_note = ("\nA running localm server switches to it with its next embedding."
                   if switching else "")
    console.print(
        f"[green]Embedding model ready:[/green] {escape(str(path))} ({dim}-dim)"
        f"{synced_note}{mem_note}\n"
        "New memory items are embedded as they are written."
        f"{reembed_note}{server_note}")


@main.command("make-launcher")
@click.option("--force", is_flag=True,
              help="Rebuild the launcher even if it already exists (use after a "
                   "Python upgrade to refresh the copied interpreter).")
@click.option("--quiet", is_flag=True,
              help="Only report problems. For callers that print their own next "
                   "steps (setup), so this step does not hand out a competing "
                   "way to start localm.")
def make_launcher_cmd(force: bool, quiet: bool) -> None:
    """Build the native app launcher so the server runs as LocaLM, not python.

    Windows: creates <venv>\\localm-app\\LocaLM.exe (a branded copy of the venv
    interpreter, with the LocaLM icon) - launch it as `LocaLM.exe -P -m localm gui`
    and Task Manager shows LocaLM.exe. Linux: creates <venv>/bin/LocaLM and a
    LocaLM.desktop launcher. It is a branded copy of the interpreter, not a
    compiled binary; it stays inside this clone's venv. Re-runnable; setup runs it
    for you."""
    from localm import applaunch
    from rich.markup import escape
    res = applaunch.make_launcher(force=force)
    shown = res.notes
    if quiet:
        shown = res.problems or ([] if res.ok else res.notes)
    for note in shown:
        console.print(f"  [dim]-[/dim] {escape(note)}")
    if not res.ok:
        console.print("[yellow]Could not build the native launcher.[/yellow] "
                      "`localm gui` still works.")
        sys.exit(1)
    if quiet:
        return
    if res.path:
        console.print(f"[green]App executable ready:[/green] {escape(str(res.path))}")
    if res.desktop_file:
        console.print(f"[dim]Desktop entry:[/dim] {escape(str(res.desktop_file))}")
    if sys.platform == "win32" and res.path:
        console.print(f'[dim]Launch it:[/dim] "{escape(str(res.path))}" -P -m localm gui')


def _live_server_stall_stacks() -> str:
    """The newest recorded stall with every thread's stack from a running
    localm server of this install (``GET /v1/server/stall-stacks``), asking
    the most recently started identity-verified instance first and returning
    the first non-empty answer. "" when no server runs or none has such a
    stall. A server that cannot be asked is named in one dim console line and
    the debug log, and the report is saved without its stacks. Never raises."""
    from rich.markup import escape

    from ..bindhost import is_own_address, self_connect_host, url_host
    from ..config import home_dir
    from ..debuglog import logger as _logger
    try:
        from .. import instances
        from ..selfclient import read_stall_stacks
        rows = instances.snapshot(home_dir(), reap=False, include_token=True)
    except Exception as e:
        _logger.debug("bug-report: could not list running servers: %s", e,
                      exc_info=True)
        return ""
    for e in sorted(rows, key=lambda r: r.get("started") or "", reverse=True):
        dial = self_connect_host(e.get("host"))
        if not e.get("alive") or not is_own_address(dial):
            continue
        scheme = e.get("scheme", "http")
        where = f"{scheme}://{url_host(dial)}:{e.get('port')}"
        try:
            state, payload = read_stall_stacks(scheme, e.get("port"), e.get("token"),
                                               e.get("host"))
        except Exception as exc:
            state, payload = "error", type(exc).__name__
        if state == "ok":
            if payload:
                return payload
            continue
        _logger.debug("bug-report: stall stacks of %s not read: %s (%s)",
                      where, state, payload)
        console.print(f"[dim]Could not read the stall record of the server at "
                      f"{escape(where)} ({escape(state)} {escape(str(payload))}); "
                      f"the report is saved without it.[/dim]")
    return ""


_ATTACH_READ_LIMIT = 8 * 1048576


def _attachments_from_paths(paths: tuple) -> list:
    """The sanitised files for the ``--attach`` paths of ``localm bug-report``. Prints
    what was done to each and exits 1, naming the file and the reason, when a file
    cannot be read or attached."""
    from pathlib import Path

    from localm import bugreport
    from rich.markup import escape
    items = []
    for raw in paths:
        path = Path(raw).expanduser()
        try:
            with path.open("rb") as handle:
                data = handle.read(_ATTACH_READ_LIMIT + 1)
            if len(data) > _ATTACH_READ_LIMIT:
                console.print(f"[yellow]Not attached:[/yellow] {escape(path.name)} is larger than "
                              f"{_ATTACH_READ_LIMIT // 1048576} MB, more than a picture or text "
                              "file can be.", soft_wrap=True)
                sys.exit(1)
        except OSError as e:
            console.print(f"[yellow]Could not read {escape(str(path))}:[/yellow] "
                          f"{escape(e.strerror or str(e))}", soft_wrap=True)
            sys.exit(1)
        try:
            item = bugreport.sanitize(path.name, data)
            reason = bugreport.unsendable_reason(item)
            if reason:
                raise bugreport.AttachmentRefused(f"{item.name}: {reason}")
            bugreport.check_batch([*items, item])
        except bugreport.AttachmentRefused as e:
            console.print(f"[yellow]Not attached:[/yellow] {escape(e.reason)}", soft_wrap=True)
            sys.exit(1)
        items.append(item)
        console.print(f"[green]Attached[/green] {escape(item.name)}: {escape(item.note)}.",
                      soft_wrap=True)
    return items


@main.command("bug-report")
@click.option("-m", "--message", default="", help="What were you doing?")
@click.option("-e", "--expected", default="",
              help="What did you expect to happen? (optional)")
@click.option("-w", "--happened", default="", help="What actually happened?")
@click.option("--no-log", "no_log", is_flag=True,
              help="Do not attach the debug log tail of the running localm server "
                   "(or of this command when no server runs) even if one exists. "
                   "Attached by default when present (debug mode only - a normal "
                   "run has none to attach - and always scrubbed, never chat "
                   "content).")
@click.option("-s", "--send", is_flag=True,
              help="Send it to the maintainer immediately via the hosted proxy - "
                   "no GitHub account needed. Works from any shell, interactive or "
                   "not (a script, a non-tty launcher, an SSH session).")
@click.option("--send-anyway", "send_anyway", is_flag=True,
              help="Send it immediately, as --send does, also with Network access "
                   "off: a connection to the bug-report server for this report "
                   "only. Network access stays off.")
@click.option("--attach", "attach", multiple=True, type=click.Path(dir_okay=False),
              help="Attach a picture (PNG, JPEG, GIF, WebP) or a text, JSON, YAML, log, "
                   "Markdown or CSV file; repeat for more (up to 5). A text file is "
                   "cleaned of personal paths, addresses and secret-named values, a "
                   "picture of its hidden details; each is kept in a folder beside the "
                   "saved report, uploaded with the report when you send it and linked "
                   "in the issue.")
def bug_report_cmd(message: str, expected: str, happened: str,
                   no_log: bool, send: bool, send_anyway: bool, attach: tuple) -> None:
    """Generate an editable bug report and offer to send it to the maintainer.

    Three DISTINCT questions - what you were doing, what you expected, what
    actually happened - the same three the GUI's "Report a bug" form asks, built
    from the same template. Answer inline with -m/-e/-w for a scripted or
    non-interactive run; run with no flags in a real terminal and you are
    prompted for each (Enter to skip). At least one of "what were you doing" /
    "what actually happened" is required.

    Collects a useful, safe diagnostic snapshot (OS, GPU, driver, backend, the
    loaded model, an allowlisted config subset, key dependency versions, and the
    in-memory recent-activity log - never your API key, config secrets, or chat
    content), saves an editable markdown file, and offers to send it via the
    account-less hosted channel, email it, or hand it off yourself. Pass --send
    to skip the menu and send it immediately, or --send-anyway to send it
    immediately even while Network access is off (this report only; the
    setting stays off). No GitHub account is ever needed."""
    from localm import bugreport
    from rich.markup import escape
    interactive = bugreport.stdin_is_interactive()
    description, what_expected, what_happened = message, expected, happened
    if interactive:
        console.print("[bold]Filing a bug report.[/bold] Press Enter to skip a question.")
        if not description:
            description = click.prompt("What were you doing?",
                                       default="", show_default=False)
        if not what_expected:
            what_expected = click.prompt("What did you expect to happen? (optional)",
                                         default="", show_default=False)
        if not what_happened:
            what_happened = click.prompt("What actually happened?",
                                         default="", show_default=False)
    description = description.strip()
    what_expected = what_expected.strip()
    what_happened = what_happened.strip()
    if not description and not what_happened:
        console.print("[yellow]Describe the problem first (-m/-w, or answer the "
                      "prompt) - an empty report helps no one.[/yellow]")
        sys.exit(1)

    attachments = _attachments_from_paths(attach)
    summary = bugreport.report_title("", what_happened, description)
    console.print(f"[bold]Filing a bug report:[/bold] {escape(summary)}")
    # The reporter's server may have hung in a DIFFERENT process (this CLI is not
    # it), so its captured freeze trace is found via the live instance registry,
    # not this process's pid.
    hang = bugreport.live_server_hang_trace()
    stall_stacks = "" if hang else _live_server_stall_stacks()
    try:
        path = bugreport.save_user_report(
            description, what_i_expected=what_expected, what_happened=what_happened,
            include_log=not no_log, extra_hang_trace=hang, stall_stacks=stall_stacks,
            log_pid=None if no_log else bugreport.live_server_log_pid(),
            attachments=attachments)
    except bugreport.AttachmentRefused as e:
        console.print(f"[yellow]Nothing was saved or sent.[/yellow] {escape(e.reason)}",
                      soft_wrap=True)
        sys.exit(1)
    if path is not None and attachments:
        _say_attachments_saved(path, attachments, "report")
    if path is not None:
        console.print(
            f"[dim]A bug report was saved (edit it before sending):[/dim] {escape(str(path))}",
            soft_wrap=True)
    else:
        console.print("[yellow]Could not save a report file; you can still copy the "
                      "details above.[/yellow]")
        if attachments:
            console.print("[yellow]Nothing was sent: the report could not be saved with its "
                          "attached files.[/yellow]", soft_wrap=True)
            sys.exit(1)
    sent = bugreport.offer_to_send(summary, path, "", interactive=interactive,
                                   auto_send=send, send_anyway=send_anyway)
    if (send or send_anyway) and not sent:
        sys.exit(1)


def _say_attachments_saved(path, attachments, noun: str) -> None:
    """After a save with attachments: say where the files are. Every file is kept, cleaned,
    in a folder beside the saved *noun* and uploaded, then linked in the issue, only when
    the *noun* is sent."""
    from localm import bugreport
    from rich.markup import escape
    texts = [a.name for a in attachments if a.kind != "image"]
    pictures = [a.name for a in attachments if a.kind == "image"]
    folder = escape(str(bugreport.sidecar_dir(path)))
    if texts:
        console.print(f"[dim]Text files ({escape(', '.join(texts))}) are kept in {folder} with "
                      f"secret-named values and personal paths replaced, and are uploaded with the "
                      f"{noun} only when you send it. Only obvious secrets are removed: read them "
                      "there first.[/dim]", soft_wrap=True)
    if pictures:
        console.print(f"[dim]Pictures ({escape(', '.join(pictures))}) are kept in {folder} with "
                      f"hidden details removed, and are uploaded with the {noun} only when you "
                      "send it. Look at them there first.[/dim]", soft_wrap=True)


@main.command("feedback")
@click.option("-m", "--message", default="", help="What you want to say.")
@click.option("--suggestion", is_flag=True,
              help="It is a suggestion or feature request, not general feedback.")
@click.option("-s", "--send", is_flag=True,
              help="Send it to the maintainer immediately via the hosted proxy - "
                   "no GitHub account needed.")
@click.option("--send-anyway", "send_anyway", is_flag=True,
              help="Send it immediately, as --send does, also with Network access "
                   "off: a connection to the bug-report server for this report "
                   "only. Network access stays off.")
@click.option("--attach", "attach", multiple=True, type=click.Path(dir_okay=False),
              help="Attach a picture (PNG, JPEG, GIF, WebP), or a text, JSON, YAML, log, "
                   "Markdown or CSV file; repeat for more (up to 5). It is cleaned like a "
                   "bug report's file; each file is uploaded with the text when it is "
                   "sent and linked in the issue.")
def feedback_cmd(message: str, suggestion: bool, send: bool, send_anyway: bool,
                 attach: tuple) -> None:
    """Write feedback or a suggestion and offer to send it to the maintainer.

    Only your text, the localm version and any files you attach are included: no diagnostics, log,
    settings or chat content. It is saved as an editable markdown file first,
    and becomes a public GitHub issue when sent. No GitHub account is needed.
    To report a problem use localm bug-report."""
    from rich.markup import escape

    from localm import bugreport
    kind = "suggestion" if suggestion else "feedback"
    interactive = bugreport.stdin_is_interactive()
    text = bugreport.feedback_text(message)
    if interactive and not text:
        text = bugreport.feedback_text(click.prompt(
            "My suggestion" if suggestion else "My feedback", default="", show_default=False))
    if not text:
        console.print("[yellow]Write something first (-m, or answer the prompt).[/yellow]")
        sys.exit(1)
    attachments = _attachments_from_paths(attach)
    try:
        report = bugreport.build_feedback(text, attachments)
        path = bugreport.save_feedback(text, kind, attachments=attachments)
    except bugreport.AttachmentRefused as e:
        console.print(f"[yellow]Nothing was saved or sent.[/yellow] {escape(e.reason)}",
                      soft_wrap=True)
        sys.exit(1)
    if path is not None and attachments:
        _say_attachments_saved(path, attachments, "text")
    if path is not None:
        console.print(f"[dim]Saved (edit it before sending):[/dim] {escape(str(path))}",
                      soft_wrap=True)
    else:
        console.print("[yellow]Could not save a file; you can still copy this:[/yellow]")
        console.print(escape(report), soft_wrap=True)
        if attachments:
            console.print("[yellow]Nothing was sent: the text could not be saved with its "
                          "attached files.[/yellow]", soft_wrap=True)
            sys.exit(1)
    sent = bugreport.offer_to_send(
        bugreport.report_title_from_markdown(report), path, report, interactive=interactive,
        auto_send=send, send_anyway=send_anyway, kind=kind,
        command="localm feedback --suggestion" if suggestion else "localm feedback")
    if (send or send_anyway) and not sent:
        sys.exit(1)




def _update_list(updater) -> None:
    """Print the releases ``localm update --to`` can install."""
    from localm.bugreport import LocalmError
    from rich.markup import escape
    try:
        info = updater.list_versions()
    except LocalmError as e:
        console.print(f"[yellow]Could not list releases:[/yellow] {escape(e.summary)} "
                      f"({escape(e.reason)}).")
        sys.exit(1)
    rels = info["releases"]
    if not rels:
        console.print(f"[dim]No releases published yet. You are on "
                      f"{escape(info['current'])}.[/dim]")
        return
    console.print(f"[bold]Releases[/bold] [dim](you have {escape(info['current'])})[/dim]")
    for rel in rels:
        mark = {"same": "installed", "older": "older", "newer": "newer"}.get(
            rel["direction"], "?")
        date = escape(str(rel.get("published_at") or "")[:10])
        pre = " prerelease" if rel["prerelease"] else ""
        line = f"  {escape(rel['version']):<14} {date}  [dim]{mark}{pre}[/dim]"
        if not rel["installable"]:
            line += f"  [yellow]not installable: {escape(rel['reason'])}[/yellow]"
        console.print(line)
        for w in rel["warnings"]:
            if rel["direction"] == "same" or w.startswith("older than"):
                continue
            console.print(f"      [yellow]{escape(w)}[/yellow]")
    console.print("[dim]Install one with: localm update --to <version>[/dim]")


def _install_with_applier(asset_id, signature, *, yes: bool, target_version=None,
                          allow_unverified: bool = False, expect=None) -> None:
    """Install the build *asset_id* through its update program
    (``localm.updater_handoff``): prepares and checks it, asks about the other processes
    of localm it ends, hands it over and exits with ``HANDED_OFF`` to the waiting
    ``localm update`` that started this process (``localm._update_parent``). Raises
    LocalmError, with nothing changed when no such ``localm update`` started this
    process, or ``updater.UnverifiedBuild``."""
    import os

    from localm import _update_parent, updater_handoff
    from localm.bugreport import LocalmError
    from rich.markup import escape
    if os.environ.get(_update_parent.WORK) != "1":
        raise LocalmError("the update was not started; nothing was changed",
                          reason="start it with the localm command: localm update")
    prepared = updater_handoff.prepare(asset_id, signature=signature,
                                       target_version=target_version,
                                       allow_unverified=allow_unverified, expect_sha256=expect,
                                       say=_say_step)
    try:
        if prepared.processes:
            named = updater_handoff.describe(prepared.processes)
            console.print(f"[yellow]The update restarts or ends these processes of "
                          f"localm:[/yellow] {escape(named)}. A server restarts into the new "
                          "version by itself, and its helpers end with it and start again "
                          "(crash watchdog, KoboldCpp, ComfyUI); a chat or a command ends; "
                          "an MCP server is started again by its client.")
            lost = prepared.lost()
            if yes and lost:
                console.print("[red]Not installed:[/red] --yes restarts the servers, ends the "
                              "MCP servers (their clients start them again) and ends nothing "
                              f"else that is running: "
                              f"{escape(updater_handoff.describe(lost))}. Close them, or run "
                              "the update without --yes and agree.")
                sys.exit(1)
            if not yes and not (sys.stdin.isatty()
                                and click.confirm("  Restart or end them and update?",
                                                  default=False)):
                console.print("[dim]Not installed.[/dim]")
                sys.exit(1)
        for rel in prepared.edited:
            console.print(f"[yellow]You changed {escape(rel)}:[/yellow] your version is kept "
                          "in .localm-update/kept.")
        updater_handoff.hand_off(prepared, mode="command",
                                 confirmed=[p["key"] for p in prepared.processes],
                                 ask=not yes and sys.stdin.isatty() and sys.stderr.isatty(),
                                 say=_say_step)
    except BaseException:
        prepared.discard()
        raise
    sys.exit(updater_handoff.HANDED_OFF)


def _say_other_runtime() -> None:
    """Say before the question of an update that it exchanges the runtime for the card."""
    from .update_prepare import other_runtime_note
    console.print("[dim]Checking whether the runtime fits the graphics card ...[/dim]")
    note = other_runtime_note()
    if note:
        console.print(note, style="yellow", markup=False)


def _update_to(updater, version: str, *, yes: bool, allow_unverified: bool) -> None:
    """Install the release *version* (``localm update --to``)."""
    from localm import _version
    from localm.bugreport import LocalmError
    from rich.markup import escape
    try:
        rel = updater.fetch_release(version)
    except LocalmError as e:
        console.print(f"[yellow]Could not find {escape(version)}:[/yellow] "
                      f"{escape(e.summary)} ({escape(e.reason)}).")
        sys.exit(1)
    asset = rel.get("asset") or {}
    if not asset.get("id"):
        console.print(f"[yellow]{escape(rel['version'])} has no downloadable build "
                      "attached.[/yellow]")
        sys.exit(1)
    cur = _version.read_version()
    direction = updater._direction(rel["version"], cur)
    if direction == "older":
        console.print(f"[bold yellow]{escape(rel['version'])} is OLDER than the installed "
                      f"{escape(cur)}: this is a downgrade.[/bold yellow] It can bring back "
                      "problems that later releases fixed. Your settings, model registry, "
                      "coder sessions, memory and plugins are copied aside first, and "
                      "`localm update --rollback` returns to this version.")
    elif direction == "same":
        console.print(f"[yellow]{escape(rel['version'])} is the installed version; it will "
                      "be reinstalled.[/yellow]")
    elif direction == "unknown":
        console.print(f"[yellow]Could not tell whether {escape(rel['version'])} is older or "
                      f"newer than {escape(cur)}.[/yellow]")
    if direction != "older":
        _say_other_runtime()
    if not yes and not click.confirm(f"  Install {rel['version']}?", default=False):
        console.print("[dim]Not installed.[/dim]")
        return

    console.print(f"[dim]Downloading and checking {escape(rel['version'])} ...[/dim]")
    expect = None
    accept = False
    while True:
        try:
            _install_with_applier(asset["id"], rel.get("signature"), yes=yes,
                                  target_version=rel["version"], allow_unverified=accept,
                                  expect=expect)
            return
        except updater.UnverifiedBuild as e:
            console.print(f"[bold yellow]Warning: the signature of {escape(rel['version'])} "
                          f"does not verify:[/bold yellow] {escape(e.reason)}.")
            console.print("[yellow]Install it only if you trust where it came "
                          "from.[/yellow]")
            if accept:
                console.print("[red]Not installed:[/red] the build did not verify again.")
                sys.exit(1)
            if yes:
                if not allow_unverified:
                    console.print("[dim]Not installed. Run it again with --allow-unverified "
                                  "to install it anyway.[/dim]")
                    sys.exit(1)
            elif not click.confirm("  Install it anyway?", default=False):
                console.print("[dim]Not installed.[/dim]")
                return
            expect, accept = e.sha256, True
        except LocalmError as e:
            console.print(f"[red]Install failed:[/red] {escape(e.summary)} "
                          f"({escape(e.reason)}).")
            sys.exit(1)


def _catch_up_after_rollback() -> None:
    """Bring the native runtime and the components to the pins of the version a
    rollback restored, as a server's restart does: an older version's own start
    may not (``cli/_core.py``). Prints each outcome; a failure is printed and
    stays visible to ``localm doctor``."""
    from localm.cli import _core
    _core._finish_pending_runtime_update("gui")
    _core._finish_pending_component_update("gui")


def _update_repair() -> None:
    """``localm update --repair``: print the parts that differ from the installed
    version, then repair them (``updater_parts.repair``)."""
    from localm import updater_parts
    from localm.bugreport import LocalmError
    from rich.markup import escape
    parts = updater_parts.installed_parts(files="now")
    if parts["damaged"] and parts["damaged"].get("failed"):
        console.print("could not look for packages with lost files: "
                      + escape(parts["damaged"]["failed"]))
    if parts["damaged"] and parts["damaged"]["foreign"]:
        console.print("[yellow]Not from LocaLM:[/yellow] files of these packages are missing: "
                      + escape(", ".join(parts["damaged"]["foreign"])))
    if parts["consistent"]:
        console.print(f"[green]Every part of localm {escape(parts['app'])} matches.[/green]")
        return
    console.print(f"[bold]Parts that differ from localm {escape(parts['app'])}:[/bold]")
    for line in parts["problems"]:
        console.print(f"  - {escape(line)}")
    try:
        res = updater_parts.repair(say=_say_step)
    except LocalmError as e:
        console.print(f"[red]Repair failed:[/red] {escape(e.summary)} ({escape(e.reason)}).")
        sys.exit(1)
    for note in res["notes"]:
        console.print(f"[dim]{escape(note)}[/dim]")
    after = updater_parts.installed_parts(files="now")
    if after["consistent"]:
        console.print("[green]Repaired.[/green] Restart localm to use it.")
    else:
        console.print("[yellow]Still differs:[/yellow] " + escape("; ".join(after["problems"])))
        sys.exit(1)


def _say_step(text: str) -> None:
    """Print one step of an update or rollback."""
    from rich.markup import escape
    console.print(f"[dim]{escape(text)}[/dim]")


@main.command("update")
@click.option("--check", "check_only", is_flag=True,
              help="Only report whether an update is available; do not apply.")
@click.option("-y", "--yes", is_flag=True, help="Apply without the confirmation prompt.")
@click.option("--rollback", "do_rollback", is_flag=True,
              help="Go back to the version the last update replaced. An update keeps "
                   "no backup, so that version is downloaded and installed again, as "
                   "with --to; the backup an update by localm 0.3.2 to 0.3.4b4 left is "
                   "restored from disk instead.")
@click.option("--list", "list_only", is_flag=True,
              help="List the releases you can install with --to.")
@click.option("--to", "to_version", metavar="VERSION", default=None,
              help="Install this release, older or newer than the installed one.")
@click.option("--allow-unverified", is_flag=True,
              help="With --to and --yes: install the release even when its signature "
                   "does not verify.")
@click.option("--repair", "do_repair", is_flag=True,
              help="Bring every part of the install (dependencies, native runtime, "
                   "components) to the installed localm version.")
@click.option("--remove-old-backup", "remove_old_backup", is_flag=True,
              help="Remove the backup an older localm's update left that is kept because "
                   "it cannot be proven to be this install's.")
def update_cmd(check_only: bool, yes: bool, do_rollback: bool, list_only: bool,
               to_version, allow_unverified: bool, do_repair: bool = False,
               remove_old_backup: bool = False) -> None:
    """Check for a newer localm build and apply it. You always initiate it - localm
    never updates itself automatically.

    Most updates apply with just a restart (the install is editable); localm tells you
    what an update entails before applying. Requires the update channel to be
    configured (the bug-report proxy with an update token).

    --list shows every release, and --to VERSION installs the one you choose,
    including an older one (a downgrade). Before a downgrade localm copies your
    settings, model registry, coder sessions, memory and plugins to a dated folder
    under the data dir's updates/. A release whose signature does not verify is
    installed only after you confirm a warning that says why.

    --rollback goes back to the version the last update replaced. An update keeps no
    backup once it is done, so that version is downloaded, checked and installed again
    as with --to, and needs the update channel. The backup an update carried out by
    localm 0.3.2 to 0.3.4b4 left is restored from disk, with no download.

    --repair shows which parts of the install differ from the installed version
    (its dependencies, the native runtime, the components) and brings them to it."""
    from localm import updater
    from localm.bugreport import LocalmError
    from rich.markup import escape

    if sum(map(bool, (do_rollback, list_only, to_version, check_only, do_repair,
                      remove_old_backup))) > 1:
        console.print("[yellow]Use only one of --check, --rollback, --list, --to, "
                      "--repair and --remove-old-backup.[/yellow]")
        sys.exit(2)
    if remove_old_backup:
        from .old_backup import remove_old_backup as _remove_old_backup
        _remove_old_backup(yes=yes)
        return
    if do_repair:
        _update_repair()
        return
    if list_only or to_version:
        if not updater.available():
            console.print("[yellow]The updater is not configured.[/yellow] Set the update "
                          "endpoint in config to list or install releases.")
            sys.exit(1)
        if list_only:
            _update_list(updater)
        else:
            _update_to(updater, to_version, yes=yes, allow_unverified=allow_unverified)
        return

    if do_rollback:
        back = updater.rollback_info()
        if back.get("reinstall"):
            if not updater.available():
                console.print("[yellow]The updater is not configured.[/yellow] Set the update "
                              f"endpoint in config to install {escape(back['version'])} again.")
                sys.exit(1)
            _update_to(updater, back["version"], yes=yes, allow_unverified=False)
            return
        try:
            updater.rollback_last(say=_say_step)
        except LocalmError as e:
            console.print(f"[yellow]{escape(e.summary)}[/yellow] ({escape(e.reason)}).")
            sys.exit(1)
        console.print("[green]Rolled back.[/green] Restart localm to load the previous build.")
        _catch_up_after_rollback()
        return

    if not updater.available():
        console.print("[yellow]The updater is not configured.[/yellow] Ask the maintainer "
                      "for an updated build, or set the update endpoint in config.")
        sys.exit(1)
    try:
        info = updater.check()
    except LocalmError as e:
        console.print(
            f"[yellow]Could not check for updates:[/yellow] {escape(e.summary)} "
            f"({escape(e.reason)}).")
        sys.exit(1)

    cur, latest = info["current"], info["latest"]
    if not latest:
        console.print(f"[dim]No releases published yet. You are on {escape(cur)}.[/dim]")
        return
    if not info["newer"]:
        if not info.get("comparable", True):
            console.print(
                f"[yellow]Could not tell whether {escape(latest)} is newer than your "
                f"version {escape(cur)}[/yellow] (unrecognized version format) - "
                "check the release notes yourself before assuming you are up to date.")
        else:
            console.print(f"[green]localm is up to date[/green] "
                          f"(running {escape(cur)}; latest {escape(latest)}).")
        return

    console.print(f"[bold]Update available:[/bold] {escape(latest)}  "
                  f"[dim](you have {escape(cur)})[/dim]")
    if info.get("notes"):
        console.print(f"[dim]{escape(str(info['notes'])[:500])}[/dim]")
    _say_other_runtime()
    if check_only:
        console.print("[dim]Run `localm update` to apply it.[/dim]")
        return

    asset = info.get("asset") or {}
    if not asset.get("id"):
        console.print("[yellow]This release has no downloadable build attached.[/yellow] "
                      "Ask the maintainer for the build.")
        return
    if not yes and not click.confirm(f"  Download and apply {latest}?", default=True):
        console.print("[dim]Not applied.[/dim]")
        return

    console.print(f"[dim]Downloading and applying {escape(latest)} ...[/dim]")
    try:
        _install_with_applier(asset["id"], info.get("signature"), yes=yes)
    except LocalmError as e:
        console.print(f"[red]Update failed:[/red] {escape(e.summary)} ({escape(e.reason)}).")
        sys.exit(1)




@main.command("issues")
@click.argument("number", required=False, type=int)
def issues_cmd(number) -> None:
    """Show the reports this install filed, or any issue of the localm
    tracker by NUMBER (marked when this install did not file it).

    Read-only, through the bug-report proxy - no GitHub account needed. Lets a tester
    see whether a report they filed is answered or fixed. Requires the proxy to be
    configured."""
    from localm import issue_tracker
    from localm.bugreport import LocalmError
    from rich.markup import escape

    if not issue_tracker.available():
        console.print("[yellow]The issues tracker is not configured.[/yellow]")
        sys.exit(1)
    try:
        if number is not None:
            it = issue_tracker.get_issue(number)
            if not it:
                console.print(f"[yellow]Issue #{number} not found.[/yellow]")
                return
            st = it.get("state", "?")
            # number/state/title come straight from the GitHub API via the
            # proxy, so they are untrusted content and are escaped: a bracketed
            # issue title must not be parsed as markup.
            console.print(
                f"[bold]#{escape(str(it.get('number')))}[/bold] {escape(str(st))}: "
                f"{escape(str(it.get('title', '')))}")
            if it.get("html_url"):
                console.print(f"[dim]{escape(str(it['html_url']))}[/dim]")
            filed = {str(e.get("number")) for e in issue_tracker.recorded()}
            if str(number) not in filed:
                console.print("[dim]This install did not file this issue.[/dim]")
            return
        issues = issue_tracker.filed_status()
    except LocalmError as e:
        console.print(
            f"[yellow]Could not load issues:[/yellow] {escape(e.summary)} ({escape(e.reason)}).")
        return

    if not issues:
        console.print("[dim]This install has not filed any reports. "
                      f"All issues: {issue_tracker.ISSUES_URL}[/dim]")
        return
    for it in issues:
        st = it.get("state") or it.get("error") or "?"
        color = "green" if st == "closed" else "yellow"
        # No literal square brackets around dynamic text - rich would parse them as
        # markup tags and drop them. The interpolated data (number/state/title) is
        # externally sourced (the GitHub API via the proxy) and is escaped so it
        # cannot be parsed as markup either, regardless of what it contains.
        console.print(
            f"  [{color}]#{escape(str(it.get('number')))} {escape(str(st))}[/{color}]  "
            f"{escape(str(it.get('title', '')))}")
    console.print(f"[dim]{len(issues)} issue(s). Detail: localm issues <number>. "
                  f"All issues: {issue_tracker.ISSUES_URL}[/dim]")
