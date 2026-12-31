# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP tools over the model inventory: listing, HuggingFace and CivitAI discovery, pull,
embedding-model setup, and removal."""

from __future__ import annotations

import json
import re
from pathlib import Path

from localm.pathsafe import is_unc_or_device_path

from ..server import EngineCache, _quiet_stdout, _text_result, bool_arg


# What `repo` may be: owner/name with an optional @revision, or a CivitAI version id with
# an optional file id.
_HF_REPO = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9_][\w.-]*(@[^\s:]+)?", re.ASCII)
_CIVITAI = re.compile(r"civitai:(\d+)(:\d+)?", re.ASCII)
_NOT_A_SOURCE = ("'repo' must be a HuggingFace repository ('owner/name') or a CivitAI version "
                 "('civitai:VERSION', from search_models).")
_MOST_VERSIONS = 10


def _civitai_row(item: dict) -> dict:
    """The search result *item* of CivitAI without its descriptions and pictures."""
    versions = [v for v in item.get("modelVersions") or [] if isinstance(v, dict)]
    return {"name": item.get("name"), "type": item.get("type"), "nsfw": item.get("nsfw") is True,
            "downloads": (item.get("stats") or {}).get("downloadCount"),
            "more_versions": max(0, len(versions) - _MOST_VERSIONS),
            "versions": [{"repo": f"civitai:{v.get('id')}", "name": v.get("name"),
                          "base_model": v.get("baseModel")} for v in versions[:_MOST_VERSIONS]]}


def _civitai_file(repo: str, f: dict) -> dict:
    """One file of a CivitAI version, with what pull_model takes for it."""
    pull = {"repo": repo, "file": str(f.get("id"))}
    return {"name": f.get("name"), "size_bytes": int((f.get("sizeKB") or 0) * 1024),
            "format": (f.get("metadata") or {}).get("format"), "older_format": f["legacy"],
            "civitai_virus_scan": f.get("virusScanResult"),
            "civitai_code_scan": f.get("pickleScanResult"),
            "pull": {**pull, "legacy_formats": True} if f["legacy"] else pull}


def _held(spec: str) -> dict:
    """``{record id: what the check said}`` of the downloads of *spec* that it kept out."""
    from localm.model_manager import pending_pulls
    return {d["id"]: d["held"] for d in pending_pulls.list_interrupted()
            if d["held"] and d["spec"] == spec}


def _why_not_added(held: list, spec: str, legacy_formats: bool) -> str:
    """What a program can do after the download of *spec* failed, or an empty string. *held*
    is what the check said when it kept the file of this download out."""
    if held:
        return (" Not added: the check found something or could not read the whole file: "
                f"{'; '.join(held)}. Ask the user first; keep_anyway adds it all the same.")
    if spec.startswith("civitai:") and not legacy_formats:
        return (" If the file is in an older format, such as .ckpt, it needs legacy_formats: "
                "true. Such files can run code when they are loaded: ask the user first.")
    return ""


def _from_civitai(ask) -> dict:
    """The answer of a tool that asks CivitAI: *ask*'s result as JSON, or the error."""
    from localm.model_manager.sources import ModelSourceError
    try:
        return _text_result(json.dumps(ask()))
    except ModelSourceError as e:
        return _text_result(str(e), is_error=True)
    except (TypeError, ValueError, AttributeError) as e:
        from localm.debuglog import logger
        logger.warning("mcp: an answer of CivitAI could not be read", exc_info=True)
        return _text_result(f"LocaLM cannot read what CivitAI answered ({e}).", is_error=True)


def build(engines: EngineCache) -> dict[str, dict]:
    """``list_models``, ``search_models``, ``list_model_files``, ``pull_model``,
    ``setup_embeddings`` and ``remove_model``. *engines* is this server's
    engine cache: ``pull_model`` loads into it and ``remove_model`` refuses to
    delete a file one of its residents holds."""
    def _scan_suffix(info: dict, path: Path) -> str:
        """``  scan: <state>`` for a model the integrity scan covers, else an
        empty string. A record that cannot be read reads as unreadable."""
        from localm.model_manager import model_scan
        try:
            words = model_scan.state_words(model_scan.integrity_summary(info, path))
        except Exception:  # noqa: BLE001 - a record that cannot be read lists as unreadable.
            words = ("scan record unreadable", "warn")
        return f"  scan: {words[0]}" if words else ""

    def list_models(args: dict) -> dict:
        from localm.config import load_registry
        from localm.model_manager import _entry_path
        reg = load_registry()
        if not reg:
            return _text_result("No models registered.")
        lines = []
        for name, info in sorted(reg.items()):
            epath = _entry_path(info)
            if epath is None:
                # Match the CLI: a single malformed entry is shown corrupt, never
                # allowed to crash / blank the whole listing (removable via the
                # remove_model tool). Guards a hand-edited/half-written registry.
                lines.append(f"{name}  [corrupt]  (malformed registry entry)")
                continue
            # These stats run INLINE: this dispatcher has no event loop to
            # protect, since MCPStdioServer.run_stdio is a synchronous
            # `for line in stdin` loop and handle() is a plain def, so a thread
            # hop would only move the block. What keeps a pathological row (a
            # UNC path that blocks in the SMB redirector) out of this loop is
            # the REGISTRATION gate, not a probe here.
            p = Path(epath)
            if p.is_dir():
                size = "dir (HF format)"
            elif p.is_file():
                b = p.stat().st_size
                size = f"{b/1024**3:.2f} GB" if b >= 1024**3 else f"{b/1024**2:.0f} MB"
            else:
                size = "missing"
            lines.append(f"{name}  [{size}]  {info.get('source', 'local')}{_scan_suffix(info, p)}")
        return _text_result("\n".join(lines))

    def search_models(args: dict) -> dict:
        source = args.get("source") or "huggingface"
        nsfw = bool_arg(args, "nsfw", False)
        if source == "civitai":
            from localm.model_manager.sources import civitai_search
            query, limit = args.get("query") or "", args.get("limit") or 20
            if not isinstance(query, str) or not isinstance(limit, int):
                return _text_result("'query' must be text and 'limit' a whole number.", is_error=True)
            return _from_civitai(lambda: [_civitai_row(item) for item in civitai_search(
                query, limit=min(limit, 50), nsfw=nsfw)["items"]])
        if source != "huggingface":
            return _text_result("'source' must be 'huggingface' or 'civitai'.", is_error=True)
        from localm.discover import DiscoverError, hf_search
        try:
            results = hf_search(args.get("query", ""), limit=args.get("limit", 20))
        except DiscoverError as e:
            return _text_result(str(e), is_error=True)
        return _text_result(json.dumps(results))

    def list_model_files(args: dict) -> dict:
        repo = args.get("repo", "")
        if not repo:
            return _text_result("'repo' is required (e.g. 'bartowski/Qwen2.5-7B-Instruct-GGUF')",
                                 is_error=True)
        if version := _CIVITAI.fullmatch(repo):
            from localm.model_manager.sources import civitai_list_files
            return _from_civitai(lambda: [_civitai_file(f"civitai:{version[1]}", f) for f in
                                          civitai_list_files(version[1], include_legacy_formats=True)])
        from localm.discover import DiscoverError, fit_label, hf_gguf_files, vram_capacity_joined
        try:
            files = hf_gguf_files(repo)
        except DiscoverError as e:
            return _text_result(str(e), is_error=True)
        from localm.inference.backends.llamacpp._sizing import VramSizingMixin
        total_vram = vram_capacity_joined(llama=True)[0].get("total")
        total_vram = VramSizingMixin.fit_ceiling(total_vram)
        for f in files:
            f["fit"] = fit_label(f.get("vram_bytes", f["size_bytes"]), total_vram,
                                 f.get("moe", False))
        return _text_result(json.dumps(files))

    def pull_model(args: dict) -> dict:
        repo = args.get("repo", "")
        name = args.get("name", "")
        load = bool_arg(args, "load", True)
        keep_anyway = bool_arg(args, "keep_anyway", False)
        legacy_formats = bool_arg(args, "legacy_formats", False)
        if not repo:
            return _text_result("'repo' is required", is_error=True)
        if not name:
            return _text_result(
                "'name' is required - pick a short registry name for this model",
                is_error=True)
        # `repo` is an MCP-CLIENT-supplied string, not a path the local user
        # picked, so is_unc_or_device_path's "remote value" contract applies:
        # refuse UNC/device syntax unconditionally, BEFORE the
        # Path(repo).exists() sink below ever runs. On Windows that sink dials
        # SMB and auto-authenticates for a UNC target, and can stall for minutes
        # inline in this handler.
        #
        # NOT gated on os.name, unlike reject_unsafe_path_string's `//`-form
        # check: no real HuggingFace repo id contains a backslash or starts with
        # `//`, on any platform.
        #
        # The message does not echo `repo` back, unlike the local-add message
        # below: this string never reached a safe-to-display check.
        if is_unc_or_device_path(repo):
            return _text_result(
                "'repo' looks like a filesystem path (UNC or device syntax), not "
                "a HuggingFace repo id. pull_model downloads a model by repo id "
                "(e.g. 'owner/name').", is_error=True)
        # A LOCAL PATH IS NOT A PULL. pull_model treats an existing path as a
        # local add, registering an arbitrary directory under a client-chosen
        # name; that name is then a registered model, so it passes the
        # membership check and resolves through get_model_info's registry
        # lookup. A refused add still
        # probes the path (config.json read, rglob, sha256). An MCP client pulls
        # from HuggingFace; registering something already on this disk is
        # `localm add`.
        try:
            if Path(repo).expanduser().exists():
                return _text_result(
                    f"{repo!r} is a path on this machine, not a HuggingFace repo. "
                    "pull_model downloads a model by repo id (e.g. "
                    "'owner/name'). To register a model already on this disk, run "
                    "'localm add <path>' on the host.", is_error=True)
        except OSError:
            pass          # unreadable/oversized path: not a local add, fall through
        if not (_HF_REPO.fullmatch(repo) or _CIVITAI.fullmatch(repo)):
            return _text_result(_NOT_A_SOURCE, is_error=True)
        spec = f"{repo}:{args['file']}" if args.get("file") else repo

        from localm.model_manager.pull import pull_model as _pull
        from localm.model_manager.pull import progress_listener

        from ..server import report_progress

        # pull_model()'s progress bars/messages print via a rich Console (a
        # module-level singleton in model_manager/_shared.py, imported by value
        # into pull.py at load time). redirect_stdout catches it regardless of
        # which Console instance is in play.
        before = _held(spec)
        with _quiet_stdout(), progress_listener(report_progress):
            try:
                ok = _pull(spec, name=name, allow_local=False, keep_anyway=keep_anyway,
                           legacy_formats=legacy_formats)
            except Exception as e:
                return _text_result(f"pull failed: {e}", is_error=True)
        if not ok:
            held = [line for pull_id, said in _held(spec).items() if pull_id not in before for line in said]
            return _text_result(f"pull failed for {spec!r} - see server stderr for detail."
                                f"{_why_not_added(held, spec, legacy_formats)}", is_error=True)

        from localm.config import load_registry
        path = (load_registry().get(name) or {}).get("path")
        if not path and _CIVITAI.fullmatch(repo):
            return _text_result(f"Nothing was added as {name!r}: this computer has the file already.")

        from localm.model_manager.model_scan import load_check
        refusal, note = load_check(name, keep_anyway=keep_anyway)
        if refusal is not None:
            return _text_result(f"pulled and registered as {name!r} but NOT loaded: {refusal}",
                                 is_error=True)
        suffix = f" ({note})" if note else ""
        if path and _CIVITAI.fullmatch(repo):
            from localm.media import comfy_own
            unfound = comfy_own.not_found_note(path, comfy_own.CIVITAI_PLUGIN)
            suffix += f" {unfound}" if unfound else ""

        if not load:
            return _text_result(f"pulled and registered as {name!r} (not loaded){suffix}")
        from localm.model_manager.registry import NON_CHAT_TYPES
        if (load_registry().get(name) or {}).get("model_type") in NON_CHAT_TYPES:
            return _text_result(f"{name!r} was downloaded and added. It is not a chat model, so "
                                f"it was not loaded.{suffix}")

        try:
            # Output printed while loading goes to stderr, not to the JSON-RPC
            # stream on stdout. get_loaded() builds the engine and loads it
            # before returning; one that fails to load is removed from the
            # cache.
            with _quiet_stdout():
                engine = engines.get_loaded(name)
        except Exception as e:
            return _text_result(
                f"pulled and registered as {name!r}, but loading it failed: {e}",
                is_error=True)
        msg = f"pulled, registered, and loaded {name!r} - ready to use{suffix}"
        # gpu_placement is None whenever the backend cannot report per-layer
        # placement for this engine - never fabricate a degraded warning without
        # evidence a load actually happened. When it IS known and partial/zero,
        # say so: a model too big to fully fit VRAM still loads, because the
        # backend's own sizing defers to a partial/zero GPU offload rather than
        # refusing.
        placement = getattr(engine, "gpu_placement", None)
        if placement and placement.get("degraded"):
            from localm.inference.engine import describe_gpu_placement, placement_moves_layers
            slower = " - slower" if placement_moves_layers(placement) else ""
            msg += f" ({describe_gpu_placement(placement)}{slower})"
        return _text_result(msg)

    def setup_embeddings(args: dict) -> dict:
        model = args.get("model")
        from localm.config import load_registry
        from localm.config_write import set_global_config_key
        from localm.config import load_config
        from localm.inference.embedder import (DEFAULT_EMBEDDING_MODEL,
                                               KNOWN_EMBEDDING_MODELS,
                                               EmbeddingProbeFailed,
                                               probe_embedding_model,
                                               resolve_embedding_model_path)
        # `model` is a free-form string chosen by the MCP CLIENT, and this
        # writes the admin_only `embedding_model` key. stdio gives no principal
        # to gate on, so the gate here is on the VALUE: a known key or a
        # registered model name only, never a raw path. Pointing the setting at
        # an arbitrary GGUF stays available to the owner through
        # `localm setup-embeddings` and the GUI. Refuse loudly rather than
        # silently ignoring the argument, so a caller is never told a selection
        # took effect when it did not.
        if model:
            if model not in KNOWN_EMBEDDING_MODELS and model not in load_registry():
                return _text_result(
                    f"Refusing to set the embedding model to {model!r}: over MCP it "
                    f"must be a known key {tuple(KNOWN_EMBEDDING_MODELS)} or an "
                    "already-registered model name, not a filesystem path. Use "
                    "'localm setup-embeddings <path>' or the GUI to point it at a "
                    "GGUF of your own.",
                    is_error=True)
            from localm.inference.embedder import embedding_model_refusal
            why = embedding_model_refusal(model)
            if why:
                return _text_result(
                    f"Refusing to set the embedding model: {why}", is_error=True)
        spec = (model or str(load_config().get("embedding_model") or "")
                or DEFAULT_EMBEDDING_MODEL).strip()

        from ..server import report_progress
        with _quiet_stdout():
            try:
                path = resolve_embedding_model_path(allow_download=True,
                                                    on_progress=report_progress,
                                                    spec=spec)
            except Exception as e:
                return _text_result(f"Failed to setup embeddings: {e}", is_error=True)
            if not path:
                return _text_result(
                    "Could not install the embedding model. It must be a known "
                    f"key {tuple(KNOWN_EMBEDDING_MODELS)}, a registered model, or a GGUF "
                    "path, and network must be enabled (net_mode is not 'off').",
                    is_error=True
                )
            try:
                dim = probe_embedding_model(path)
            except EmbeddingProbeFailed as e:
                return _text_result(
                    f"{spec} cannot be used as the embedding model: {e}. The "
                    "embedding model setting was not changed.", is_error=True)
        if model:
            set_global_config_key("embedding_model", model, is_owner=True)
        from localm.inference.embedding_entry import register_embedding_download
        register_embedding_download(path, spec)
        return _text_result(
            f"Embedding model ready: {path} ({dim}-dim). The embed tool and memory use it for new "
            "items; a RAG collection built with another model, or without one, "
            "stays lexical until re-embedded ('localm rag reembed <name>').")

    def _local_hold(model: str, reg: dict, delete_file: bool | None):
        """Whether an engine resident in THIS process is holding *model*'s file.

        The MCP server keeps its own residents (chat, embed and the coder tool
        all load through ``engines``), so this process can be the very thing
        holding the file open while it deletes it.
        """
        from localm.model_manager.registry import engine_holding_model_file
        candidates = [
            (name, getattr(engine, "model_path", None))
            for name, engine in list(getattr(engines, "_engines", {}).items())
            if getattr(engine, "loaded", False)
        ]
        return engine_holding_model_file(model, reg, candidates, (), delete_file)

    def remove_model(args: dict) -> dict:
        model = args.get("model", "")
        if not model:
            return _text_result("'model' is required", is_error=True)
        delete_file = bool_arg(args, "delete_file")
        from localm.model_manager import remove_models as _rm
        from localm.config import load_registry
        reg = load_registry()
        if model not in reg:
            return _text_result(f"Model not found: {model}", is_error=True)

        # Removing a registered model DELETES ITS FILE when that file lives in
        # the models dir, and nothing downstream of here asks whether anything
        # is still using it: model_manager.remove_model is the same code path
        # `localm rm` runs, with no server and no engine map in front of it.
        # Both holders are checked here - the engines resident in this process,
        # and any running server - and either one refuses.
        hold = _local_hold(model, reg, delete_file)
        if hold is not None:
            if hold.reason is None:
                why = f"this MCP server still has its file loaded as {hold.key!r}"
            else:
                why = (f"this MCP server has {hold.key!r} loaded and "
                       f"{hold.reason}, so it cannot be ruled out as holding "
                       f"this file")
            return _text_result(
                f"Refusing to remove {model!r}: {why}. Removing it would "
                f"delete the model file while it is in use. Unload it first "
                f"(or restart this MCP server), then try again.",
                is_error=True)
        from localm.selfclient import remote_hold_reason
        remote = remote_hold_reason(model, (), delete_file)
        if remote is not None:
            return _text_result(
                f"Refusing to remove {model!r}: {remote}. Removing it could "
                f"delete the model file while it is in use. Unload it there "
                f"(or stop that server), then try again.",
                is_error=True)

        with _quiet_stdout():
            try:
                done = _rm([model], delete_file)
            except Exception as e:
                return _text_result(f"Failed to remove model: {e}", is_error=True)
        if not done:
            return _text_result(f"Model not found: {model}", is_error=True)
        return _text_result(done[0].result(), is_error=bool(done[0].error))

    return {
        "list_models": {
            "description": "List locally registered models with size, source and the state of their integrity scan.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "title": "List models"},
            "handler": list_models,
        },
        "search_models": {
            "description": (
                "Search HuggingFace for GGUF model repos (empty query = most downloaded), or "
                "CivitAI for picture models and their parts, such as LoRAs."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search text (optional)"},
                    "limit": {"type": "integer", "description": "Max results (default 20, max 50)"},
                    "source": {"type": "string", "enum": ["huggingface", "civitai"],
                               "description": "Where to search (default huggingface)"},
                    "nsfw": {"type": "boolean",
                             "description": "CivitAI only: also show adult content (default false)"},
                },
            },
            "annotations": {"readOnlyHint": True, "title": "Search models"},
            "handler": search_models,
        },
        "list_model_files": {
            "description": (
                "List a HuggingFace repo's GGUF files (quant, size, the bytes that "
                "go to the GPU, role 'model'/'mmproj'/'draft', moe, and a fit "
                "badge - 'fits'/'tight'/'too-big'/'experts-in-ram' - against this "
                "machine's VRAM, an estimate from the file size) so you can pick "
                "the right quant before pulling. For a CivitAI version, its files with "
                "CivitAI's own scan results and what to give pull_model."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string",
                             "description": "HuggingFace repo id, e.g. 'bartowski/Qwen2.5-7B-Instruct-GGUF', "
                                            "or 'civitai:VERSION' from search_models"},
                },
                "required": ["repo"],
            },
            "annotations": {"readOnlyHint": True, "title": "List repo GGUF files"},
            "handler": list_model_files,
        },
        "pull_model": {
            "description": (
                "Download a model from HuggingFace or CivitAI, register it under 'name', "
                "and (by default) load it if it is a chat model - blocks until ready. Use "
                "list_model_files to pick the file/quant. The download is scanned for hidden "
                "data and a poisoned "
                "chat template; a model with findings, or one the scan could not "
                "fully check, is registered but not loaded unless keep_anyway is true, "
                "and the result says why."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "HuggingFace repo id, or 'civitai:VERSION'"},
                    "file": {"type": "string",
                             "description": "Specific GGUF filename from list_model_files (omit for a full snapshot pull); "
                                            "for CivitAI the file id (omit for the main file)"},
                    "name": {"type": "string", "description": "Registry name to give this model"},
                    "load": {"type": "boolean",
                             "description": "Load it into the engine after pulling (default true)"},
                    "keep_anyway": {"type": "boolean",
                                    "description": "Keep and load the model as it is even when "
                                                   "the integrity scan finds a problem or cannot "
                                                   "check everything; findings are recorded as "
                                                   "acknowledged until the file changes "
                                                   "(default false)"},
                    "legacy_formats": {"type": "boolean",
                                       "description": "CivitAI only: also take a file in an older "
                                                      "format, such as .ckpt, which can run code "
                                                      "when it is loaded; it is checked before it "
                                                      "is added (default false)"},
                },
                "required": ["repo", "name"],
            },
            "handler": pull_model,
        },
        "setup_embeddings": {
            "description": "Install the on-device embedding model for semantic search (memory + RAG).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "Optional embedding model to set. Must be a known key (bge-small-en-v1.5, nomic-embed-text-v1.5) or an already-registered model name - a filesystem path is refused here; use 'localm setup-embeddings <path>' or the GUI for that."}
                }
            },
            "handler": setup_embeddings,
        },
        "remove_model": {
            "description": "Remove a model from the list, and delete the file when it lies in localm's own models folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model": {"type": "string", "description": "Registered model name to remove"},
                    "delete_file": {"type": "boolean", "description": "Also delete a file in a shared models folder. Ask the user first."},
                },
                "required": ["model"],
            },
            # Deletes the model file on disk - declare it so an MCP client can prompt
            # for confirmation before calling (confirmation belongs at the client).
            "annotations": {"destructiveHint": True, "title": "Remove model"},
            "handler": remove_model,
        },
    }
