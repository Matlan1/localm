# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ComfyUI ACE-Step music generation.

Mirrors localm.image_gen.comfy: standalone module, reachable from the GUI,
the CLI, or any other caller.  Uses the same ComfyUI server as image
generation - the checkpoint (``ace_step_v1_3.5b.safetensors``) must be in
ComfyUI's ``models/checkpoints`` directory (ComfyUI ships native ACE-Step
support since v0.3.34).

Track length is arbitrary: the ACE-Step latent is sized directly from the
requested duration in seconds, so 30-second jingles and 10-minute ambient
tracks go through the same path.  Output is lossless FLAC.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Optional

# Bound in this namespace so patch.object(comfy.urllib.request, "urlopen", ...)
# resolves; the shared client calls the SAME (global) module object.
import urllib.request  # noqa: F401

# Shared ComfyUI plumbing from localm.media.comfy_client, imported as bare
# module globals so a test patching localm.music_gen.comfy.<name> still rebinds
# what generate_music calls.
from localm.media.comfy_client import (
    _localm_unload,
    _with_warning,
    apply_model_overrides,
    comfy_console_tail_start,
    comfy_console_warnings_since,
    comfy_exec_error_message,
    comfy_fetch_output,
    comfy_http_error_detail,
    comfy_poll_until_done,
    comfy_wait_heartbeat,
    comfy_submit_prompt,
    apply_weight_dtype,
    contain_comfy_artifacts,
    default_api_url,
    ensure_comfy,
    find_node_by_class,
    inject_device_placement,
    POLL_CANCELLED,
    POLL_EXEC_ERROR,
    POLL_TIMEOUT,
    preflight_models,
    set_seed_on_all,
    SUBMIT_ERROR,
    SUBMIT_HTTP_ERROR,
    SUBMIT_NO_ID,
    SUBMIT_URL_ERROR,
    UploadedInputCopy,
    _upload_image,
    upload_input,
)
from localm.media import comfy_client as _comfy_client
from localm.media import comfy_inputs as ci

# ace_workflow.json is the committed generic template (public ACE-Step
# checkpoint).  An ace_workflow_local.json next to it (gitignored) overrides it
# with your own checkpoint/graph.
_WORKFLOW_PATH = Path(__file__).parent / "ace_workflow.json"
_WORKFLOW_LOCAL_PATH = Path(__file__).parent / "ace_workflow_local.json"


def workflow_path() -> Path:
    # 1. a workflow the user selected for the music plugin, 2. the legacy
    # ace_workflow_local.json, 3. the committed template. Selection is additive.
    try:
        from localm.media_workflows import active_workflow_path
        selected = active_workflow_path("music")
        if selected is not None:
            return selected
    except Exception:
        pass
    return _WORKFLOW_LOCAL_PATH if _WORKFLOW_LOCAL_PATH.is_file() else _WORKFLOW_PATH

# Instrumental marker ACE-Step understands when no lyrics are given
_INSTRUMENTAL = "[inst]"


# ACE-Step 1.5 encoder inputs set from the call, by input name.
_ACE15_FIELDS = ("bpm", "keyscale", "timesignature", "language")


def _build_music_workflow(
    workflow: dict,
    *,
    tags: str,
    lyrics_text: str,
    duration_seconds: float,
    seed: int,
    steps: int,
    cfg: float,
    lyrics_strength: float,
    ckpt_name: Optional[str],
    float_type: Optional[str],
    sampler_name: Optional[str] = None,
    scheduler: Optional[str] = None,
    shift: Optional[float] = None,
    bpm: Optional[int] = None,
    keyscale: Optional[str] = None,
    timesignature: Optional[str] = None,
    language: Optional[str] = None,
    files: Optional[dict] = None,
    info: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
    check_only: bool = False,
) -> tuple[bool, str, Optional[ci.PreparedInputs]]:
    """Shape the ACE-Step workflow in place from the call's parameters. Uploads nothing.

    Returns ``(ok, message, prepared)``: ``ok=False`` with an error message when
    the graph has no sampler or latent node localm can drive, an input file is
    missing, a value is not one the encoder offers, a file key or workflow field
    is refused, or a media loader the run needs has no file; ``prepared`` holds
    where each file goes once uploaded and notes to show (None when ``ok`` is
    False).

    Tags, lyrics and lyrics strength go to the text nodes traced back from the
    first sampler; an ACE-Step 1.5 encoder there also gets the seed and the
    duration, and *bpm*, *keyscale*, *timesignature* and *language* when given.
    A given value the workflow has no input for is a note. Steps, cfg, sampler
    and scheduler go to every sampler of the chain. *workflow_inputs* go first, so
    the call's own values win where both set an input (each such field is a note).
    *check_only* shapes the graph for a model check: files and workflow fields are
    neither bound nor refused."""
    warnings: list = []
    chain = ci.sampler_chain(workflow, info)
    head = workflow.get(chain[0]) if chain else None
    latent_id = ci.link_source_id(head, "latent_image") if head else None
    latent = workflow.get(latent_id) if latent_id is not None else None
    if head is None or not isinstance(latent, dict):
        return False, (
            "The music workflow has no sampler / latent node localm can "
            "drive. Export an ACE-Step workflow from ComfyUI (Save -> API format) "
            "and select it on the Workflow panel of the Music page."), None
    for path in (files or {}).values():
        if not Path(path).is_file():
            return False, f"Input file not found: {path}", None
    written: dict = {}
    if not check_only:
        try:
            ci.apply_workflow_inputs(workflow, workflow_inputs, info, owner=owner, media="music")
        except ci.WorkflowInputError as e:
            return False, str(e), None
        written = ci.workflow_field_values(workflow, workflow_inputs)

    wrote_duration = False
    if "seconds" in latent.get("inputs", {}) and not ci.is_link(latent["inputs"]["seconds"]):
        latent["inputs"]["seconds"] = float(duration_seconds)
        wrote_duration = True
    pos, _neg = ci.sampler_text_nodes(workflow, chain[0], info)
    given = {"bpm": bpm, "keyscale": keyscale, "timesignature": timesignature,
             "language": language}
    placed: set = set()
    wrote_text = False
    for nid in pos:
        pin = workflow[nid].get("inputs", {})
        cls = workflow[nid].get("class_type")
        if cls in ci.NAMED_TEXT_FIELDS:
            for name, value in (("tags", tags), ("lyrics", lyrics_text),
                                ("lyrics_strength", lyrics_strength)):
                if name in pin and not ci.is_link(pin[name]):
                    pin[name] = value
                    wrote_text = True
            if "duration" in pin and not ci.is_link(pin["duration"]):
                pin["duration"] = float(duration_seconds)
                wrote_duration = True
            if "seed" in pin and not ci.is_link(pin["seed"]):
                pin["seed"] = seed
            for name in _ACE15_FIELDS:
                value = given[name]
                if value is None or name not in pin or ci.is_link(pin[name]):
                    continue
                options = ci.combo_options((info or {}).get(cls), name)
                if options and str(value) not in options:
                    return False, (f"{name} {value!r} is not one this workflow's encoder "
                                   f"offers ({', '.join(options[:12])}"
                                   f"{', ...' if len(options) > 12 else ''})."), None
                pin[name] = str(value) if options else value
                placed.add(name)
        elif ci.write_prompt(workflow, [nid], tags, info):
            wrote_text = True
    if not wrote_text:
        warnings.append(ci.NO_PROMPT_WARNING)
    if not wrote_duration:
        warnings.append("This workflow has no duration input localm can set, so the "
                        f"duration ({duration_seconds:g} s) was not used.")
    note = ci.prompt_spread_note(workflow, pos, info, "tags")
    if note:
        warnings.append(note)
    for name, value in given.items():
        if value is not None and name not in placed:
            warnings.append(f"This workflow has no {name} input, so the {name} was not used.")
    set_seed_on_all(workflow, seed)
    ci.set_chain_steps(workflow, chain, steps)
    ci.set_chain_value(workflow, chain, "cfg", cfg)
    if sampler_name:
        ci.set_chain_value(workflow, chain, "sampler_name", sampler_name)
    if scheduler:
        ci.set_chain_value(workflow, chain, "scheduler", scheduler)
    if shift is not None:
        _, model_sampling = find_node_by_class(workflow, "ModelSamplingSD3")
        if model_sampling is not None and "shift" in model_sampling.get("inputs", {}):
            model_sampling["inputs"]["shift"] = shift
    if ckpt_name:
        _, ckpt_loader = find_node_by_class(
            workflow, "CheckpointLoaderSimple", "CheckpointLoader")
        if ckpt_loader is not None and "ckpt_name" in ckpt_loader.get("inputs", {}):
            ckpt_loader["inputs"]["ckpt_name"] = ckpt_name

    dtype_note = apply_weight_dtype(workflow, float_type)
    if dtype_note:
        warnings.append(dtype_note)
    if check_only:
        return True, "", ci.PreparedInputs([], warnings)
    warnings.extend(ci.overridden_fields(workflow, written))
    try:
        bindings = ci.bind_media_inputs(workflow, files or {}, info)
    except ci.MediaInputError as e:
        return False, str(e), None
    return True, "", ci.PreparedInputs(bindings, warnings,
                                      ci.sent_fields(workflow, workflow_inputs))


def generate_music(
    tags: str,
    output_path: Path,
    *,
    lyrics: Optional[str] = None,
    duration_seconds: float = 120.0,
    api_url: Optional[str] = None,
    seed: Optional[int] = None,
    steps: int = 50,
    cfg: float = 5.0,
    lyrics_strength: float = 0.99,
    sampler_name: Optional[str] = None,
    scheduler: Optional[str] = None,
    shift: Optional[float] = None,
    ckpt_name: Optional[str] = None,
    model_overrides: Optional[dict] = None,
    localm_url: Optional[str] = None,
    instance_token: Optional[str] = None,
    max_poll_seconds: int = 1800,
    on_progress=None,
    write_sidecar: bool = True,
    launch_cmd: Optional[str] = None,
    workdir: Optional[str] = None,
    float_type: Optional[str] = None,
    swap: bool = True,
    cancel_check: Optional[callable] = None,
    delete_outputs: bool = False,
    containment_required: bool = False,
    placement: Optional[dict] = None,
    bpm: Optional[int] = None,
    keyscale: Optional[str] = None,
    timesignature: Optional[str] = None,
    language: Optional[str] = None,
    images: Optional[dict] = None,
    workflow_inputs: Optional[dict] = None,
    owner: bool = True,
) -> tuple[bool, str]:
    """
    Generate a music track and save it to *output_path* (FLAC).

    Parameters
    ----------
    tags
        Comma-separated style description - genre, mood, instruments, BPM,
        vocal type (e.g. ``"synthwave, 80s, female vocals, 120 bpm, dreamy"``).
    output_path
        Destination file (.flac).  Parent directories are created if needed.
    lyrics
        Song lyrics, optionally with section markers like ``[verse]`` /
        ``[chorus]``.  None or empty generates an instrumental track.
    duration_seconds
        Track length in seconds - arbitrary; the latent is sized from it.
        Long tracks take proportionally longer and use more VRAM.
    api_url
        ComfyUI base URL; defaults to the shared image-gen URL resolution
        (FLUX_API_URL env var, else http://127.0.0.1:8188).
    seed
        Noise seed for reproducible output.  Randomised if not given.
    steps / cfg
        Sampler settings.  The defaults (50 / 5.0) match the official
        ComfyUI ACE-Step template - raise steps for more polish.
    lyrics_strength
        How strongly the lyrics steer generation (0..1).
    sampler_name / scheduler
        Override the KSampler's sampler/scheduler (defaults from the workflow
        template: "euler" / "simple"). Any value ComfyUI's own KSampler accepts;
        an unsupported one is rejected by ComfyUI at submit time with a clear
        error, not validated here.
    shift
        Override the ModelSamplingSD3 node's shift value (default from the
        workflow template: 3.0).
    ckpt_name
        Override the checkpoint filename inside ComfyUI's models/checkpoints.
    model_overrides
        Generic per-node model-slot overrides (see image_gen.comfy.generate_image's
        docstring for the full explanation) - ``{node_id: {input_name: value}}``,
        applied before ckpt_name/any other shaping, so an explicit ckpt_name for
        the same field still wins if both are given.
    localm_url
        localm server /v1 URL to unload before generation (VRAM handoff).
    instance_token
        This server's own attach token, forwarded to the ``localm_url``
        unload call so it authenticates on a keyless (open-mode) server too -
        see ``selfclient.self_request``'s docstring. Only used as a fallback
        when no owner API key is configured.
    max_poll_seconds
        Timeout waiting for ComfyUI (default 30 minutes - long tracks are slow).
    bpm / keyscale / timesignature / language
        ACE-Step 1.5 encoder values (tempo, key such as ``"C major"``, beats per
        bar ``"2"``/``"3"``/``"4"``/``"6"``, vocal language code); a value the
        workflow has no input for is reported, not used.
    images
        ``{key: path}`` files for the workflow's own loaders (a reference audio
        for a LoadAudio): the key is a loader's node id or title.
    workflow_inputs
        ``{node_id: {input_name: value}}`` values for the workflow's own fields,
        checked against ComfyUI's node list.
    owner
        Whether the caller may set single-line text fields.
    on_progress
        Optional ``Callable[[str], None]`` for status lines.

    Returns
    -------
    (ok, message)
    """
    def _say(text: str) -> None:
        if on_progress:
            try:
                on_progress(text)
            except Exception:
                pass

    api_url = (api_url or default_api_url()).rstrip("/")
    if duration_seconds <= 0:
        return False, "Duration must be positive."

    # Make sure ComfyUI is up (auto-launching when configured), before the
    # LLM unload
    ok, msg = ensure_comfy(api_url, on_progress=_say,
                           launch_cmd=launch_cmd, workdir=workdir)
    if not ok:
        return False, msg

    # The LLM unload (the VRAM handoff) is deferred to AFTER the workflow is
    # built and the model preflight passes, so a missing checkpoint fails
    # before the unload.

    try:
        workflow = json.loads(workflow_path().read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"Failed to load ACE-Step workflow template: {e}"
    if model_overrides:
        apply_model_overrides(workflow, model_overrides)

    seed = seed if seed is not None else random.randint(1, 10 ** 12)
    lyrics_text = (lyrics or "").strip() or _INSTRUMENTAL

    info = _comfy_client.comfy_object_info(api_url)
    ok, msg, prepared = _build_music_workflow(
        workflow,
        tags=tags,
        lyrics_text=lyrics_text,
        duration_seconds=duration_seconds,
        seed=seed,
        steps=steps,
        cfg=cfg,
        lyrics_strength=lyrics_strength,
        sampler_name=sampler_name,
        scheduler=scheduler,
        shift=shift,
        ckpt_name=ckpt_name,
        float_type=float_type,
        bpm=bpm,
        keyscale=keyscale,
        timesignature=timesignature,
        language=language,
        files=images,
        info=info,
        workflow_inputs=workflow_inputs,
        owner=owner,
    )
    if not ok:
        return False, msg
    warnings = prepared.warnings if prepared is not None else []
    for note in warnings:
        _say(note)
    input_copy = UploadedInputCopy(None, api_url, delete_outputs=delete_outputs,
                                   comfy_workdir=workdir)
    ok, message = input_copy.run(lambda: _music_job(
        workflow, prepared, input_copy, api_url=api_url, say=_say,
        on_progress=on_progress, localm_url=localm_url, instance_token=instance_token,
        swap=swap, placement=placement, cancel_check=cancel_check,
        max_poll_seconds=max_poll_seconds, output_path=output_path,
        delete_outputs=delete_outputs, containment_required=containment_required,
        write_sidecar=write_sidecar, tags=tags, lyrics=lyrics, lyrics_text=lyrics_text,
        duration_seconds=duration_seconds, seed=seed, steps=steps, cfg=cfg,
        lyrics_strength=lyrics_strength, sampler_name=sampler_name,
        scheduler=scheduler, shift=shift, workdir=workdir, node_info=info))
    if ok and warnings:
        message = _with_warning(message, "\n".join(warnings))
    return ok, message


def _music_job(workflow: dict, prepared, input_copy, *, api_url, say, on_progress, node_info,
               localm_url, instance_token, swap, placement, cancel_check,
               max_poll_seconds, output_path, delete_outputs, containment_required,
               write_sidecar, tags, lyrics, lyrics_text, duration_seconds, seed, steps, cfg,
               lyrics_strength, sampler_name, scheduler, shift, workdir) -> tuple[bool, str]:
    """Model preflight, input uploads, VRAM handover, submit, poll and save of one
    music job built by :func:`generate_music`. Returns ``(ok, message)``."""
    _say = say

    # Pre-submit model validation: confirm the ACE-Step checkpoint exists
    # (substituting an unambiguous precision variant), failing EARLY with the exact
    # missing file BEFORE the LLM unload. Best-effort when /object_info is unreachable.
    pf_ok, pf_msg = preflight_models(workflow, api_url, on_progress=_say, info=node_info)
    if not pf_ok:
        return False, pf_msg
    up_ok, up_msg = ci.upload_bindings(
        workflow, prepared, lambda path, kind: _upload_image(Path(path), api_url)
        if kind == "image" else upload_input(Path(path), api_url, kind),
        input_copy.add)
    if not up_ok:
        return False, up_msg

    # Now free VRAM (the workflow is valid). swap=False keeps the chat model hot.
    if swap:
        _localm_unload(localm_url, instance_token, on_failure=_say, label="music")

    # Per-component GPU placement (opt-in, multi-GPU only): inject the core Select*Device
    # nodes per the plan resolve_media_placement() decided. A component whose loader is
    # absent from this graph is surfaced to the user, never silently dropped; the
    # happy-path summary already went out via the placement notice.
    if placement:
        for _note in inject_device_placement(workflow, placement):
            if "could not place" in _note:
                _say(_note)

    # Queue. Mark 'now' in ComfyUI's own console log FIRST (comfy_console_tail_start),
    # so any silent partial-apply warning it prints while running THIS prompt (a
    # mismatched checkpoint's UNet/CLIP/VAE keys, ...) is attributed to this
    # generation and not an earlier one. None when localm did not launch this
    # ComfyUI itself; comfy_console_warnings_since() then always reports
    # checked=False.
    console_tail_start = comfy_console_tail_start(api_url)
    kind, value = comfy_submit_prompt(api_url, workflow)
    if kind == SUBMIT_NO_ID:
        return False, (
            "ComfyUI accepted the request but returned no prompt_id.\n"
            "Check the ComfyUI console for workflow validation errors - a "
            "missing ace_step_v1_3.5b.safetensors checkpoint is the usual "
            "cause (download it into ComfyUI/models/checkpoints)."
        )
    elif kind == SUBMIT_HTTP_ERROR:
        return False, (
            f"ComfyUI rejected the ACE-Step workflow (HTTP {value.code}):\n"
            f"{comfy_http_error_detail(value)}\n"
            "The usual cause is a missing checkpoint - ACE-Step needs "
            "ace_step_v1_3.5b.safetensors in ComfyUI/models/checkpoints "
            "(or your own checkpoint via ace_workflow_local.json), and "
            "ComfyUI v0.3.34+ for the ACE-Step nodes."
        )
    elif kind == SUBMIT_URL_ERROR:
        return False, f"Could not connect to ComfyUI at {api_url}: {value}"
    elif kind == SUBMIT_ERROR:
        return False, f"Error queuing prompt in ComfyUI: {value}"
    prompt_id = value
    input_copy.prompt_id = str(prompt_id)

    # Poll history until the track is rendered, reporting the ComfyUI queue
    # position while queued and the elapsed rendering time every 15s. start_time
    # is taken here so the sidecar's elapsed_seconds covers poll + download.
    start_time = time.time()
    _tick = comfy_wait_heartbeat(api_url, prompt_id, _say) if on_progress else None

    status, payload = comfy_poll_until_done(
        api_url, prompt_id,
        max_poll_seconds=max_poll_seconds,
        cancel_check=cancel_check,
        on_tick=_tick,
    )
    if status == POLL_CANCELLED:
        return False, "Generation cancelled."
    if status == POLL_EXEC_ERROR:
        return False, comfy_exec_error_message(payload, api_url)
    if status == POLL_TIMEOUT:
        timeout_msg = (
            f"Music generation timed out after {max_poll_seconds // 60} minutes."
        )
        if payload is not None:
            # Surface the last poll error: an unreachable ComfyUI looks like a timeout otherwise.
            timeout_msg += (
                f" The last attempt to reach ComfyUI failed: {payload}"
            )
        return False, timeout_msg

    # status == POLL_FINISHED means ComfyUI reported no execution_error - but a
    # node whose weights only partly matched (a mismatched checkpoint's UNet/CLIP
    # keys, ...) is not an execution_error to ComfyUI, only a console warning, and
    # the run still "succeeds" with that component silently under-applied. Check
    # for any KNOWN warning of that shape printed while THIS prompt ran.
    # console_checked reflects whether a real read actually happened just now,
    # not whether console_tail_start found a process before the prompt was even
    # submitted.
    console_checked, comfy_console_warnings = comfy_console_warnings_since(
        api_url, console_tail_start)
    comfy_console_warning_text = ("; ".join(comfy_console_warnings)
                                  if comfy_console_warnings else None)
    comfy_console_msg = (
        "WARNING: ComfyUI's own console reported: "
        + comfy_console_warning_text
        + ". The generation still completed, but the requested model weights "
          "may not have fully applied - see comfy-launch.log."
    ) if comfy_console_warning_text else ""

    # status == POLL_FINISHED: find the rendered track (presence-based - the
    # first node carrying an "audio" entry wins).
    audio_info = None
    for node_output in payload.get("outputs", {}).values():
        if "audio" in node_output:
            audio_info = node_output["audio"][0]
            break

    if not audio_info:
        return False, (
            "Generation finished but no audio output was found in ComfyUI "
            "history. Check the ComfyUI console - a SaveAudio node error or "
            "an outdated ComfyUI (need v0.3.34+ for ACE-Step) is likely."
        )

    # Fetch the file from ComfyUI and save locally
    try:
        output_sha256 = comfy_fetch_output(api_url, audio_info, output_path, timeout=60)
    except Exception as e:
        return False, f"Failed to download generated track from ComfyUI: {e}"

    # Output containment (opt-in): clear ComfyUI's history entry and delete its
    # own copy of the track ONLY when delete_outputs is set (user opted in, or
    # privacy mode forces no-trace). ACE-Step's SaveAudio node writes into
    # ComfyUI's output dir and records the job in /history, both of which its
    # output browser surfaces. The default keeps ComfyUI's own copies.
    contain_warning = contain_comfy_artifacts(
        api_url, prompt_id,
        {"filename": audio_info.get("filename"),
         "subfolder": audio_info.get("subfolder", ""),
         "type": audio_info.get("type", "output")},
        comfy_workdir=workdir,
        output_sha256=output_sha256,
        delete_outputs=delete_outputs,
    )
    if containment_required and contain_warning:
        return False, f"Output withheld: {contain_warning}"

    # Sidecar JSON - everything needed to reproduce or tweak the track.
    # Skipped entirely in privacy mode (write_sidecar=False): with the container
    # metadata stripped by the backend facade, the sidecar is the only file that records the
    # tags and lyrics. The console warning is still reported in the message
    # either way; only the sidecar's record of it is suppressed.
    output_warning = "\n".join(w for w in (contain_warning,) if w)
    if not write_sidecar:
        return True, _with_warning(
            _with_warning(
                f"Track saved to {output_path} "
                f"(seed {seed} - reuse it to reproduce)", output_warning),
            comfy_console_msg)
    try:
        sidecar = {
            "tags": tags,
            "lyrics": None if lyrics_text == _INSTRUMENTAL else lyrics_text,
            "duration_seconds": duration_seconds,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "lyrics_strength": lyrics_strength,
            **(prepared.record() if prepared is not None else {}),
            "comfy_console_warning": comfy_console_warning_text,
            "comfy_console_checked": console_checked,
            "elapsed_seconds": round(time.time() - start_time, 1),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        output_path.with_suffix(output_path.suffix + ".json").write_text(
            json.dumps({k: v for k, v in sidecar.items() if v is not None},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as e:
        # Note the sidecar miss in the message instead of failing; the track
        # itself is already saved.
        output_warning = _with_warning(
            "the reproducibility sidecar could not be saved "
            f"({e}); the track itself was saved.", output_warning)

    return True, _with_warning(
        _with_warning(
            f"Track saved to {output_path} "
            f"(seed {seed} - reuse it to reproduce)", output_warning),
        comfy_console_msg)
