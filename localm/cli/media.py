# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
from pathlib import Path

import click

from ..plugins.media_config import REQUEST_RANGES
from ._core import _opened, console, main


def _media_plugin(plugin: str, submodule: str):
    """The media plugin's *submodule*, or exit 1 with a message when the plugin
    is not installed and enabled."""
    from rich.markup import escape

    from ..plugins.lookup import PluginUnavailable, plugin_api
    try:
        return plugin_api(plugin, submodule)
    except PluginUnavailable as e:
        console.print(f"[yellow]{escape(str(e))}[/yellow]")
        sys.exit(1)


def _open_file(path: Path) -> None:
    """Open *path* with the OS default application (best-effort, never fatal)."""
    import os as _os
    import subprocess as _sp

    from rich.markup import escape

    from localm import procs
    try:
        if sys.platform == "win32":
            procs.open_for_user(_os.startfile, str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            procs.open_for_user(_sp.Popen, ["open", str(path)])
        else:
            procs.open_for_user(_sp.Popen, ["xdg-open", str(path)])
    except Exception as e:
        console.print(f"[dim]Could not open it automatically: {escape(str(e))}[/dim]")




def _is_interactive() -> bool:
    """True when stdin is a terminal a person can answer at: not piped, not the
    null device, not scripted."""
    from ..bugreport import stdin_is_interactive
    return stdin_is_interactive()


def _offer_open(path: Path) -> None:
    """In an interactive terminal, offer to open the just-generated media in
    the OS default app. Skipped silently in a non-interactive shell.
    """
    if not _is_interactive():
        return
    try:
        ans = console.input("  Open it now? [Y/n] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print("")
        return
    if ans in ("", "y", "yes"):
        _open_file(path)


def _remember_func_shim() -> None:
    """Persist comfy_func_shim=True so every future localm-spawned ComfyUI gets
    the in-memory __func__ shim automatically."""
    from ..config import update_config
    update_config(lambda cfg: cfg.__setitem__("comfy_func_shim", True))


def _maybe_apply_func_shim_and_retry(message: str, api_url: str, retry):
    """React to a media generation that failed with the known ComfyUI __func__
    regression. On an interactive terminal, offer localm's in-memory,
    localm-side shim and, on consent, apply it to a ComfyUI localm SPAWNS and retry
    ONCE. Returns the (possibly retried) ``(ok, message)``; a decline, an unrelated
    error, or a non-interactive shell returns ``(False, message)`` unchanged. Never
    touches a ComfyUI localm did not start.

    *retry* is a zero-arg callable that re-runs the exact same generation and returns
    its own ``(ok, message)``."""
    from ..media.comfy_client import (
        enable_func_shim_once,
        is_known_comfy_func_regression,
        restart_comfy,
        spawned_pid,
    )
    if not is_known_comfy_func_regression(message):
        return False, message
    if not _is_interactive():
        return False, message
    console.print(
        "[yellow]This looks like the known ComfyUI __func__ regression "
        "(Comfy-Org/ComfyUI #12116).[/yellow] localm can apply an in-memory, "
        "localm-side fix to a ComfyUI it starts: it writes nothing into your "
        "ComfyUI install and self-expires once ComfyUI ships its own fix.")
    # Alongside the fix-this-run shim, offer localm's own managed, patched
    # ComfyUI - once only, and only while the user has no managed instance.
    from ..media.comfy_client import (
        managed_comfy_setup_offer_message,
        mark_managed_comfy_setup_offered,
        should_offer_managed_comfy_setup,
    )
    if should_offer_managed_comfy_setup(message):
        console.print("[cyan]" + managed_comfy_setup_offer_message() + "[/cyan]")
        mark_managed_comfy_setup_offered()
    try:
        ans = console.input(
            "  Apply localm's fix? [o]nce / [r]emember (stop asking) / [N]o: "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        console.print("")
        return False, message
    if ans in ("o", "once"):
        enable_func_shim_once()
    elif ans in ("r", "remember"):
        enable_func_shim_once()
        _remember_func_shim()
    else:
        return False, message
    # Applies to a ComfyUI localm spawns only. If localm launched the live one,
    # restart it with the fix; otherwise the user's own instance is left
    # untouched and they are asked to close it, so the retry starts a fixed one.
    if spawned_pid(api_url) is not None:
        console.print("[dim]Restarting the ComfyUI localm launched, with the fix...[/dim]")
        restart_comfy(api_url)
    else:
        console.print(
            "[yellow]localm did not start this ComfyUI, so it will not touch it. "
            "Close your ComfyUI, then press Enter and localm will start a fixed one "
            "(needs comfy_workdir set).[/yellow]")
        try:
            console.input("  Press Enter when ComfyUI is closed (Ctrl-C to skip): ")
        except (EOFError, KeyboardInterrupt):
            console.print("")
            return False, message
    console.print("[dim]Retrying generation with the fix...[/dim]")
    return retry()




def _generate_or_abort(api_url: str, run):
    """Run a media generation, and on Ctrl-C tell ComfyUI to stop the render.

    On KeyboardInterrupt it calls ``interrupt_comfy`` (abort the running prompt
    and clear the queue) and ``free_comfy_vram`` - plain HTTP calls that work
    from any process - reports whether the abort actually landed, and re-raises
    the KeyboardInterrupt.
    """
    from rich.markup import escape

    from ..media.comfy_client import free_comfy_vram, interrupt_comfy
    try:
        return run()
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted - telling ComfyUI to stop...[/yellow]")
        aborted = False
        try:
            aborted = interrupt_comfy(api_url)
            free_comfy_vram(api_url)
        except Exception as e:
            console.print(f"[yellow]![/yellow]  Could not reach ComfyUI to stop it "
                          f"({escape(str(e))}). It may still be rendering and holding VRAM.")
            raise
        if aborted:
            console.print("[dim]Render aborted, queue cleared, VRAM freed.[/dim]")
        else:
            # interrupt_comfy swallows its own transport errors and returns
            # False, which means "could not tell it to stop".
            console.print("[yellow]![/yellow]  ComfyUI did not accept the abort "
                          "(it may already have stopped, or be unreachable). "
                          "Check with [dim]localm comfy status[/dim]")
        raise


def _say_comfy_left_running(api_url: str, what: str) -> None:
    """When this process launched the ComfyUI at *api_url*, say that it keeps
    running for the next *what*, and how to stop it: `localm comfy stop` when
    its launch record was written, else that localm could not record it and
    which process to end."""
    from rich.markup import escape

    from ..media.comfy_client import launch_record_outcome, spawned_pid
    outcome = launch_record_outcome(api_url)
    if outcome is None:
        return
    noun = {"music": "track"}.get(what, what)
    written, reason = outcome
    if written:
        console.print(f"[dim]ComfyUI keeps running for the next {noun}; "
                      "[/dim]localm comfy stop[dim] stops it and frees its VRAM.[/dim]")
        return
    pid = spawned_pid(api_url)
    console.print(f"[yellow]![/yellow]  ComfyUI keeps running for the next {noun} "
                  f"(process {pid}), but localm could not record it "
                  f"({escape(reason)}), so localm comfy stop cannot end it from "
                  f"another command. End process {pid} and its child processes yourself to "
                  "free its VRAM.")


def _lyrics_text(path: str) -> str:
    """The words of the lyrics file *path*, in whichever encoding it is saved; exit 2
    when it is no text."""
    from rich.markup import escape

    from .. import textfile
    loaded = textfile.load(Path(path).read_bytes())
    if loaded is None:
        console.print(f"[red]{escape(path)} is not a text file.[/red]")
        sys.exit(2)
    return textfile.line_feeds(loaded.text)


def _refuse_unsaved_private(explicit: bool) -> None:
    """Exit 2, before anything runs, when the result could only be thrown away:
    privacy mode keeps no media, no output path was given and nobody is at the
    terminal to save it."""
    if explicit or _media_kept() or _is_interactive():
        return
    console.print("[red]Privacy mode keeps no generated media: give an output file with -o, "
                  "or turn on keeping media with[/red] localm config privacy_keep media")
    sys.exit(2)


def _media_kept() -> bool:
    """Whether a file written without a path from the user may stay on disk."""
    from ..audit import automatic_write_allowed, privacy_keeps
    return automatic_write_allowed("server") or privacy_keeps("media")


def _offer_save(held_path: Path, out_path: Path) -> None:
    """Ask whether to keep the held *held_path* as *out_path*, and for another path
    while it cannot be saved there; remove what is held once it is saved or
    declined. Says so when a file could not be removed."""
    from rich.markup import escape

    from ..media import held
    question = f"  Privacy mode: not kept. Save it as {out_path}? [Y/n] "
    while True:
        try:
            ans = console.input(question, markup=False).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("")
            break
        if ans.lower() in ("n", "no"):
            break
        if ans.lower() not in ("", "y", "yes"):
            out_path = Path(ans)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            held.save_copy(held_path, out_path)
            console.print(f"[green]Saved to {escape(str(out_path))}[/green]")
            break
        except OSError as e:
            console.print(f"[red]Could not save it: {escape(str(e))}[/red]")
            question = "  Another path, Enter to try again, or n to give it up: "
    if not held.discard_all():
        console.print("[yellow]The held file could not be removed yet (another program has it "
                      "open); localm removes it at its next start.[/yellow]")


def _workflow_input_options(f):
    """Add ``--input KEY=FILE`` and ``--set NODE.INPUT=VALUE`` (both repeatable) to
    a media command."""
    f = click.option(
        "--set", "sets", multiple=True, metavar="NODE.INPUT=VALUE",
        help="Set a field of the ComfyUI workflow, e.g. --set 6.shift=8 (repeatable; "
             "the value is read as JSON when it parses, else as text).")(f)
    return click.option(
        "--input", "inputs", multiple=True, metavar="KEY=FILE",
        help="A file for one of the ComfyUI workflow's own inputs: KEY is the "
             "loader's title, its node id, or start_image / end_image (repeatable).")(f)


def _workflow_kwargs(media_backend, s: dict, inputs, sets, named: dict,
                     native_keys: tuple = ()) -> dict:
    """``generate`` keyword arguments for ``--input``/``--set`` and the command's
    named files (*named*: ``{"end_image": path or None, ...}``). On a backend that
    takes no workflow (the built-in one) the files keyed by *native_keys* go to it
    as keyword arguments of those names. Exits 2 on a malformed option, a file that
    does not exist, or on the built-in backend any field or any other file."""
    import json as _json

    from rich.markup import escape

    from ..media import request_inputs

    def _fail(text: str) -> None:
        console.print(f"[red]{escape(text)}[/red]")
        sys.exit(2)

    files: dict = {}
    for item in inputs:
        key, sep, path = item.partition("=")
        if not sep or not key.strip() or not path:
            _fail(f"--input takes KEY=FILE, not {item!r}.")
        if sys.platform == "win32":
            path = _opened(path, False)[0]
        if not Path(path).is_file():
            _fail(f"--input {key}: file not found: {path}")
        if key.strip() in files:
            _fail(f"Two files were given for {key.strip()!r}.")
        files[key.strip()] = Path(path)
    for key, path in named.items():
        if path is not None:
            if key in files:
                _fail(f"Two files were given for {key!r}.")
            files[key] = Path(path)
    fields: dict = {}
    for item in sets:
        target, sep, raw = item.partition("=")
        node_id, dot, name = target.partition(".")
        if not sep or not dot or not node_id or not name:
            _fail(f"--set takes NODE.INPUT=VALUE, not {item!r}.")
        try:
            value = _json.loads(raw)
        except (ValueError, RecursionError):
            value = raw
        fields.setdefault(node_id, {})[name] = value
    if not files and not fields:
        return {}
    if media_backend.supports(s, "SUPPORTS_JOB_OPTIONS"):
        refused = request_inputs.native_refusal(files=files, workflow_inputs=fields or None,
                                                start_keys=native_keys)
        if refused:
            _fail(refused)
        return {k: files[k] for k in native_keys if k in files}
    out: dict = {"owner": True}
    if files:
        out["images"] = files
    if fields:
        out["workflow_inputs"] = fields
    return out


def _via_backend(media_backend, s: dict, prompt: str, out_path: Path, what: str,
                 *, explicit: bool, **gen_kwargs) -> None:
    """``localm image`` / ``localm music`` / ``localm video`` through the
    plugin's backend facade (``media_config.generate_media``), whichever backend
    is selected: configuration notes, the backend's request refusal,
    availability, generation with progress lines, then the backend's VRAM is
    released. A backend that needs a ComfyUI server also gets the Ctrl-C abort
    of the running render and the offer to apply the ``__func__`` fix. *what*
    names the worker in the interrupt message; *gen_kwargs* go to ``generate``
    together with the privacy, sidecar and VRAM-swap arguments set here. Exits 1
    on failure. With *explicit* False (no ``-o``) in privacy mode that keeps no
    media, the file is held for this command and the person is asked whether to
    save it as *out_path*."""
    import os

    from rich.markup import escape

    from ..audit import SessionMode, effective_mode
    from ..media.comfy_client import localm_v1_base
    from ..plugins import media_config

    def say(text: str) -> None:
        console.print(f"[dim]{escape(str(text))}[/dim]")

    is_privacy = effective_mode("server") == SessionMode.PRIVACY
    localm_url = localm_v1_base(os.environ.get("LOCALM_URL"))
    asked_path = out_path
    holding = not explicit and not _media_kept()
    if is_privacy:
        from ..media import held
        held.sweep_leftovers()
    if holding:
        from ..media import held
        try:
            out_path = held.folder(what) / out_path.name
        except OSError as e:
            console.print(f"[red]Cannot use the folder for held media: {escape(str(e))}[/red]")
            sys.exit(1)

    def run():
        return media_config.generate_media(
            media_backend, s, prompt, out_path, on_progress=say,
            self_url=localm_url, write_sidecar=not is_privacy,
            swap=bool(localm_url), privacy=is_privacy,
            **gen_kwargs)

    comfy_url = None
    try:
        if media_backend.supports(s, "NEEDS_COMFY_SERVER"):
            api_url = comfy_url = s["api_url"]
            ok, message, path = _generate_or_abort(api_url, run)
            if not ok:
                ok, message = _maybe_apply_func_shim_and_retry(
                    message, api_url, lambda: _generate_or_abort(api_url, run)[:2])
        else:
            ok, message, path = run()
    except KeyboardInterrupt:
        console.print(f"\n[yellow]Interrupted - stopping the {what} worker...[/yellow]")
        media_backend.free_vram(s)
        raise
    color = "green" if ok else "red"
    console.print(f"[{color}]{escape(str(message))}[/{color}]")
    if comfy_url is not None:
        _say_comfy_left_running(comfy_url, what)
    if not ok:
        sys.exit(1)
    _offer_open(path)
    if holding:
        _offer_save(path, asked_path.with_suffix(path.suffix))


@main.command("image")
@click.argument("prompt")
@click.option("--negative", default=None,
              help="Negative prompt (things to steer away from).")
@click.option("--guidance", type=float, default=None,
              help="FluxGuidance scale (default ~3.5; higher = follows prompt harder).")
@click.option("--cfg", type=float, default=None,
              help="CFG scale for the negative-prompt path (only applies with "
                   "--negative; default 3.5).")
@click.option("--seed", type=int, default=None, help="Reproducible seed.")
@click.option("--image", "input_image", type=click.Path(exists=True), default=None,
              help="Use this picture as a base (image-to-image) instead of noise.")
@click.option("--denoise", type=click.FloatRange(*REQUEST_RANGES["denoise"][:2]), default=None,
              help="img2img strength 0-1 (lower keeps more of the base image).")
@click.option("--lora", "lora_name", default=None,
              help="Optional LoRA file name (in ComfyUI's loras dir) to apply.")
@click.option("--size", default=None, metavar="WIDTHxHEIGHT",
              help="Image size, e.g. 768x512 (multiples of 8, 64-2048 per side).")
@click.option("-o", "--out", default=None,
              help="Output .png path [default: ./image_<timestamp>.png]")
@_workflow_input_options
def image_cmd(prompt, negative, guidance, cfg, seed, input_image, denoise,
              lora_name, size, out, inputs, sets):
    """Generate an image with the image plugin's backend: the built-in native
    one (stable-diffusion.cpp) or ComfyUI, as set in the image settings
    ('auto' uses ComfyUI when it is set up, else native).

    \b
    Examples:
      localm image "a red fox in snow, photographic"
      localm image "a lighthouse at dusk" --size 768x512
      localm image "make it look like sunset" --image photo.png --denoise 0.6

    The native backend installs its runtime on first use and needs an image
    model (it names the one to download when none is set up). ComfyUI must be
    running, or startable from comfy_launch_cmd. The CLI cannot show the image,
    so it is saved to --out (or ./image_<timestamp>.png) and, in an interactive
    terminal, you are offered to open it.

    In privacy mode nothing is kept unless you say so: without --out you are
    asked whether to save it (with nobody to ask, --out is required), unless
    'localm config privacy_keep media' is set.
    """
    from ..storekit import timed_name

    from rich.markup import escape

    from ..config import load_config

    width = height = None
    if size:
        from fastapi import HTTPException

        parse_image_size = _media_plugin("image", "plug").parse_image_size
        try:
            parsed = parse_image_size(size)
        except HTTPException as e:
            console.print(f"[red]{escape(str(e.detail))}[/red]")
            sys.exit(2)
        if parsed:
            width, height = parsed

    _refuse_unsaved_private(bool(out))
    out_path = Path(out) if out \
        else Path(timed_name("image_", ".png"))
    _cfg = load_config()
    image_backend = _media_plugin("image", "backend")
    s = image_backend.prepare_for_job(image_backend.settings(_cfg), _cfg)
    kwargs = {k: v for k, v in (
        ("negative_prompt", negative), ("guidance", guidance), ("cfg", cfg),
        ("seed", seed), ("denoise", denoise), ("lora_name", lora_name),
    ) if v is not None}
    if input_image:
        kwargs["input_image"] = Path(input_image)
    if width is not None:
        kwargs["width"], kwargs["height"] = width, height
    kwargs.update(_workflow_kwargs(image_backend, s, inputs, sets, {}))
    _via_backend(image_backend, s, prompt, out_path, "image", explicit=bool(out), **kwargs)


@main.command("music")
@click.argument("tags")
@click.option("--lyrics", type=click.Path(exists=True), default=None,
              help="Lyrics file ([verse]/[chorus] markers supported); "
                   "omit for an instrumental.")
@click.option("-d", "--duration", default=120.0, show_default=True,
              help="Track length in seconds, 1 to 3600.")
@click.option("-o", "--out", default=None,
              help="Output path [default: ./music_<timestamp>.wav with the native backend, "
                   ".flac with ComfyUI]")
@click.option("--seed", type=int, default=None, help="Reproducible seed.")
@click.option("--steps", type=int, default=None,
              help="Sampler steps (default: 8 with a turbo model, 50 with a base or SFT model, "
                   "60 with ACE-Step v1, 50 with ComfyUI).")
@click.option("--cfg", type=float, default=None, help="Guidance (default: 1 with a turbo model, 7 with a base or SFT model, "
                   "15 with ACE-Step v1, 5 with ComfyUI).")
@click.option("--diffusion-model", default=None,
              help="Registered model to use as the diffusion model for this song, instead "
                   "of Settings > Media > Music (an ACE-Step v1 checkpoint or transformer "
                   "selects the ACE-Step v1 engine; an ACE-Step 1.5 .safetensors model is "
                   "converted once).")
@click.option("--variant", type=click.Choice(["turbo", "base"]), default=None,
              help="For an ACE-Step 1.5 .safetensors diffusion model without its config.json: "
                   "turbo, or base (also for SFT models).")
@click.option("--shift", type=float, default=None, help="Sampler shift (default 3.0 for ACE-Step v1).")
@click.option("--sampler", default=None,
              help="ACE-Step v1 sampler: euler (default), heun or pingpong.")
@click.option("--lyrics-strength", type=float, default=None,
              help="ACE-Step v1: scale of the lyrics conditioning, 0 to 10 (default 1).")
@click.option("--guidance-type", type=click.Choice(["apg", "cfg", "cfg_star"]), default=None,
              help="ACE-Step v1 guidance: apg (default), cfg or cfg_star.")
@click.option("--omega", type=float, default=None, help="ACE-Step v1 omega scale (default 10).")
@click.option("--guidance-interval", type=float, default=None,
              help="ACE-Step v1: share of the steps, in the middle, that use guidance (default 0.5).")
@click.option("--guidance-decay", type=float, default=None,
              help="ACE-Step v1: how far the guidance scale falls toward the minimum, 0 to 1 (default 0).")
@click.option("--min-guidance", type=float, default=None,
              help="ACE-Step v1: lowest guidance scale when the decay is above 0 (default 3).")
@click.option("--text-guidance", type=float, default=None,
              help="ACE-Step v1 double-condition guidance: text scale (needs --lyric-guidance, both above 1).")
@click.option("--lyric-guidance", type=float, default=None,
              help="ACE-Step v1 double-condition guidance: lyric scale (needs --text-guidance).")
@click.option("--no-erg-tag", is_flag=True, help="ACE-Step v1: do not weaken the unconditional tag encoding.")
@click.option("--no-erg-lyric", is_flag=True, help="ACE-Step v1: do not weaken the unconditional lyric encoding.")
@click.option("--no-erg-diffusion", is_flag=True,
              help="ACE-Step v1: do not weaken the unconditional attention queries.")
@click.option("--step-list", default=None,
              help="ACE-Step v1: comma-separated step numbers to run from a schedule as long "
                   "as the highest (euler and pingpong).")
@click.option("--bpm", type=click.IntRange(10, 300), default=None,
              help="Tempo for an ACE-Step 1.5 ComfyUI workflow.")
@click.option("--key", "keyscale", default=None, help='Key, e.g. "C major" (ACE-Step 1.5, ComfyUI).')
@click.option("--time-signature", "timesignature", type=click.Choice(["2", "3", "4", "6"]),
              default=None, help="Beats per bar (ACE-Step 1.5, ComfyUI).")
@click.option("--language", default=None, help="Vocal language code, e.g. en (ACE-Step 1.5, ComfyUI).")
@click.option("--reference-audio", "reference_audio", type=click.Path(exists=True), default=None,
              help="A file for the workflow's audio input (ComfyUI).")
@_workflow_input_options
def music_cmd(tags, lyrics, duration, out, seed, steps, cfg, diffusion_model, variant, shift, sampler,
              lyrics_strength, guidance_type, omega, guidance_interval, guidance_decay,
              min_guidance, text_guidance, lyric_guidance, no_erg_tag, no_erg_lyric,
              no_erg_diffusion, step_list, bpm, keyscale, timesignature, language,
              reference_audio, inputs, sets):
    """Generate a music track with ACE-Step, through the music plugin's backend:
    the built-in native one (ACE-Step 1.5 on KoboldCpp) or ComfyUI, as set in
    the music settings ('auto' uses ComfyUI when it is set up, else native).

    \b
    Examples:
      localm music "synthwave, 80s, 120 bpm, dreamy"
      localm music "folk ballad, acoustic guitar" --lyrics song.txt -d 180

    With ComfyUI, ComfyUI must be running (or start it via the GUI, which can
    auto-launch it when comfy_launch_cmd is configured).
    """
    from ..storekit import timed_name

    from rich.markup import escape

    from ..config import load_config
    _refuse_unsaved_private(bool(out))
    music_backend = _media_plugin("music", "backend")
    lyr = _lyrics_text(lyrics) if lyrics else None
    kwargs = {k: v for k, v in
              (("seed", seed), ("steps", steps), ("cfg", cfg), ("shift", shift),
               ("sampler_name", sampler), ("lyrics_strength", lyrics_strength))
              if v is not None}
    v1 = {k: v for k, v in
          (("guidance_type", guidance_type), ("omega", omega),
           ("guidance_interval", guidance_interval), ("guidance_decay", guidance_decay),
           ("min_guidance", min_guidance), ("text_guidance", text_guidance),
           ("lyric_guidance", lyric_guidance), ("oss_steps", step_list),
           ("erg_tag", False if no_erg_tag else None),
           ("erg_lyric", False if no_erg_lyric else None),
           ("erg_diffusion", False if no_erg_diffusion else None)) if v is not None}
    if v1:
        kwargs["acestep_v1"] = v1
    _cfg = load_config()
    _s = music_backend.prepare_for_job(music_backend.settings(_cfg), _cfg)
    if diffusion_model or variant:
        from ..media.native_models import check_request
        wanted = {k: v for k, v in (("dit", diffusion_model), ("variant", variant)) if v}
        try:
            choice, _ = check_request(wanted, None, "music")
        except Exception as e:  # noqa: BLE001
            console.print(f"[red]{escape(str(getattr(e, 'detail', e)))}[/red]")
            sys.exit(2)
        refused = music_backend.native_choice_refusal(_s, choice)
        if refused:
            console.print(f"[red]{escape(refused)}[/red]")
            sys.exit(2)
        _s = music_backend.apply_job_choice(_s, choice, _cfg)
    encoder = {k: v for k, v in (("bpm", bpm), ("keyscale", keyscale),
                                 ("timesignature", timesignature), ("language", language))
               if v is not None}
    if encoder and music_backend.supports(_s, "SUPPORTS_JOB_OPTIONS"):
        console.print("[red]--bpm, --key, --time-signature and --language apply to a ComfyUI "
                      "ACE-Step 1.5 workflow; the built-in backend does not take them yet.[/red]")
        sys.exit(2)
    kwargs.update(encoder)
    kwargs.update(_workflow_kwargs(music_backend, _s, inputs, sets,
                                   {"reference_audio": reference_audio}))
    declared = getattr(music_backend._impl(_s), "OUTPUT_SUFFIX", None)
    suffix = declared or ".flac"
    out_path = Path(out) if out \
        else Path(timed_name("music_", suffix))
    if declared and out_path.suffix.lower() != declared:
        console.print(f"[red]The {escape(str(_s.get('backend')))} music backend writes "
                      f"{declared} files; give an output path ending in {declared}.[/red]")
        sys.exit(2)
    _via_backend(music_backend, _s, tags, out_path, "music", lyrics=lyr,
                 explicit=bool(out), duration_seconds=duration, **kwargs)


@main.command("video")
@click.argument("prompt")
@click.option("--negative", default=None,
              help="Negative prompt (default suppresses blur/watermarks).")
@click.option("-d", "--duration", default=5.0, show_default=True,
              help="Clip length in seconds, 0.1 to 20 (snapped to Wan's 4k+1 frame "
                   "rule; ~5s is the model's native length).")
@click.option("--fps", type=click.IntRange(min=1), default=None,
              help="Frame rate (default: the one the model or the ComfyUI workflow is "
                   "made for).")
@click.option("--width", type=int, default=None,
              help="Width (multiple of 16; default the model's native resolution: "
                   "1280 for ComfyUI Wan 2.2, 832 for the native Wan2.1 1.3B; "
                   "quality collapses well below it).")
@click.option("--height", type=int, default=None,
              help="Height (multiple of 16; default 704 for ComfyUI, 480 native).")
@click.option("--image", "input_image", type=click.Path(exists=True),
              default=None,
              help="Animate this picture instead of starting from noise "
                   "(image-to-video).")
@click.option("-o", "--out", default=None,
              help="Output .mp4 path [default: ./video_<timestamp>.mp4]")
@click.option("--seed", type=int, default=None, help="Reproducible seed.")
@click.option("--steps", type=int, default=None, help="Sampler steps (default 30).")
@click.option("--cfg", type=float, default=None, help="Guidance (default: the model's own).")
@click.option("--end-image", "end_image", type=click.Path(exists=True), default=None,
              help="The last frame (a first-last-frame ComfyUI workflow).")
@_workflow_input_options
def video_cmd(prompt, negative, duration, fps, width, height, input_image,
              out, seed, steps, cfg, end_image, inputs, sets):
    """Generate a short video clip with the video plugin's backend: the built-in
    native one (stable-diffusion.cpp, Wan2.1 1.3B by default) or the ComfyUI
    Wan 2.2 workflow, as set in the video settings ('auto' uses ComfyUI when
    it is set up, else native).

    \b
    Examples:
      localm video "a red fox running through snow, tracking shot"
      localm video "waves rolling in at dusk" --image beach.png -d 5
      localm video "the day turns to night" --image day.png --end-image night.png

    On ComfyUI it must be running (or start it via the GUI, which can
    auto-launch it when comfy_launch_cmd is configured). Video is the slowest
    generator - expect many minutes per clip; see docs/video.md for model setup.
    """
    from ..storekit import timed_name

    from ..config import load_config

    _refuse_unsaved_private(bool(out))
    out_path = Path(out) if out \
        else Path(timed_name("video_", ".mp4"))
    kwargs = {k: v for k, v in
              (("negative_prompt", negative), ("fps", fps), ("width", width),
               ("height", height), ("seed", seed), ("steps", steps),
               ("cfg", cfg)) if v is not None}
    _cfg = load_config()
    video_backend = _media_plugin("video", "backend")
    s = video_backend.prepare_for_job(video_backend.settings(_cfg), _cfg)
    kwargs.update(_workflow_kwargs(video_backend, s, inputs, sets, {"end_image": end_image},
                                   native_keys=("end_image",)))
    _via_backend(video_backend, s, prompt, out_path, "video", explicit=bool(out),
                 seconds=duration,
                 input_image=Path(input_image) if input_image else None, **kwargs)
