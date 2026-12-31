# SPDX-License-Identifier: AGPL-3.0-or-later
"""
In-app model discovery: search HuggingFace for GGUF models and judge,
per quantization, whether a file fits this machine's VRAM.

Discovery is a user-initiated prelude to ``localm pull`` and sits in the same
policy category (explicit user action - see docs/network.md): it is not
routed through the net_allow/net_deny domain rules, but ``net_mode = off``
still blocks it by default - ``net_allow_model_downloads`` exempts it, the
same override an explicit ``localm pull`` respects.

"Fits your VRAM" badges compare against TOTAL VRAM, not currently-free VRAM:
the active chat model occupies the GPU while you browse, and it will be
unloaded before the new one loads. The estimate is weights + ~3.3 GB overhead
for KV cache and compute buffers; the GGUF backend reads the exact figure from
the runtime when a model is loaded.
"""

from __future__ import annotations

import ctypes
import inspect
import os
import re
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Optional

from localm import gpu_choice
from localm.debuglog import logger

HF_API = "https://huggingface.co"
_TIMEOUT = 20

# HuggingFace library-tag filter for each discoverable model format. GGUF repos
# carry the "gguf" tag; transformers-native (safetensors / pytorch) repos carry
# the "transformers" library tag, which is exactly the set localm's HF backend
# loads. Both are real HF /api/models filter values, so classification comes from
# WHICH query a repo answered, not from parsing per-result tag fields the list
# response may omit.
_FORMAT_FILTER = {"gguf": "gguf", "hf": "transformers"}

# Type-scoped search narrows on TWO orthogonal, independently-selectable axes -
# model TYPE (llm/embedding/diffusion/lora/vae/text-encoder/unknown) and file
# FORMAT (gguf vs safetensors). Both are surfaced as explicit checkboxes in the
# GUI (a type is never inferred silently from the active tab). Every filter value
# below is LIVE-VERIFIED against the real HF /api/models API (not assumed): the
# list endpoint accepts expand[]=pipeline_tag,library_name,tags directly (no
# per-repo fetch to classify a result), and both `pipeline_tag=` and repeated
# `filter=` (ANDed) work as query params.
#
# The HF query narrows each (type, format) pair as far as HF's own filters allow;
# hf_search then keeps only rows whose detected type is one the caller ticked
# (_keep_requested_types), so a ticked type chip is never answered with another
# type. The "hf" (non-gguf / safetensors) side of the format axis narrows PER TYPE
# where HF exposes a reliable signal:
_HF_TYPE_FILTER = {
    "llm": {"filter": "transformers"},
    "embedding": {"pipeline_tag": "feature-extraction"},
    "diffusion-unet": {"pipeline_tag": "text-to-image"},
    "lora": {"filter": "peft"},
}
# vae / text-encoder / unknown carry NO reliable type signal on HF - the single
# most-used real-world repo for each has none at all (stabilityai/sd-vae-ft-mse
# has no "vae" tag or pipeline_tag; comfyanonymous/flux_text_encoders has no tag
# beyond a license marker). A hard TYPE filter would systematically exclude
# exactly the repos users search for. But the FORMAT axis is still reliable for
# them: filter=safetensors returns the canonical diffusers VAEs/encoders, and
# filter=gguf the GGUF ones (both verified live). So these types narrow by format
# only at the query; their type comes from the result badge (classify_hf_metadata,
# plus _refine_unknown_type's repo-name hint) and the row filter, and at pull
# time from the checkbox the user searched under.
_HF_TYPE_FILTER_DEFAULT = {"filter": "safetensors"}
_ALL_SEARCHABLE_TYPES = frozenset(
    {"llm", "embedding", "diffusion-unet", "lora", "vae", "text-encoder", "unknown"})
# Sentinel model_type for the "all types selected" broad search: the widest
# reliable format filter (gguf / safetensors), badged, so nothing is excluded.
_ANY_TYPE = "__any__"

# Single-sourced from localm.vram, the same overhead (KV cache + compute buffers)
# and weight safety factor GgufBackend._check_vram / sysstats.estimate_vram use,
# so the fit badge and the loader agree on "does it fit". Kept as module-level
# names so the value has one home while fit_label still reads a local constant.
from localm.vram import VRAM_ESTIMATE_OVERHEAD_BYTES as _OVERHEAD_BYTES
from localm.vram import VRAM_WEIGHT_FACTOR as _WEIGHT_FACTOR

# Single-sourced from model_manager.gguf, the same verified llama.cpp
# encoder/embedding architecture allowlist gguf_embedding_signal() uses on a
# freshly-downloaded file's own header - so a search-time badge and a
# post-download registration never disagree about the SAME architecture value.
# No cycle: gguf.py (and the model_manager package it lives in) never imports
# discover, only the reverse (verified live before wiring this in).
from localm.model_manager.gguf import (_GGUF_EMBEDDING_ARCHITECTURES,
                                       GGUF_TEXT_ENCODER_ARCHITECTURES)

# Quantization label inside a GGUF filename, e.g. Q4_K_M, Q8_0, IQ4_XS,
# Q6_K, F16, BF16, MXFP4_MOE, TQ1_0. Matched case-insensitively on word-ish
# boundaries.
_QUANT_RE = re.compile(
    r"(?i)(?<![A-Z0-9])(IQ\d+_[A-Z0-9]+|Q\d+_K(?:_[SML])?|Q\d+_\d+|TQ[12]_0"
    r"|MXFP4(?:_MOE)?|BF16|F16|F32|FP16|FP32)(?![A-Z0-9])")

# Split GGUF naming: model-00001-of-00003.gguf
_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$",
                       re.IGNORECASE)


class DiscoverError(Exception):
    """Discovery failed - network off, HF unreachable, or repo unusable.

    *off* is True specifically for the net_mode=off refusal."""

    def __init__(self, message: str, *, off: bool = False):
        super().__init__(message)
        self.off = off


def _ensure_online() -> None:
    from localm.netpolicy import downloads_allowed_when_off, network_mode
    if network_mode() == "off" and not downloads_allowed_when_off():
        from localm.config import net_off_download_refusal
        raise DiscoverError(net_off_download_refusal("nothing was searched"), off=True)


def _hf_auth_headers(token: Optional[str]) -> Optional[dict]:
    """{"Authorization": "Bearer <token>"} when *token* is set, else None -
    HF's own REST API convention. Optional throughout: every call site below
    works anonymously when no token is configured."""
    return {"Authorization": f"Bearer {token}"} if token else None


def _get(url: str, params: Optional[dict] = None, *,
         token: Optional[str] = None) -> object:
    """Policy-checked GET returning parsed JSON.

    Routes through ``netpolicy.safe_fetch_bytes`` so the request is pinned to the
    validated IP and EVERY redirect hop is re-checked against the network
    policy: a DNS-rebind of the HF host, or a redirect from the HF API,
    cannot bounce discovery into a loopback / link-local / private address. The
    same protection the model-pull path uses."""
    import json as _json
    import urllib.parse

    from localm import netpolicy
    # doseq=True so a list-valued param (expand[]=safetensors&expand[]=downloads
    # ...) encodes as repeated keys, which is how the HF models API takes expand.
    full = url + ("?" + urllib.parse.urlencode(params, doseq=True) if params else "")
    try:
        _final, _ctype, body = netpolicy.safe_fetch_bytes(
            full, max_bytes=32 * 1024 * 1024, timeout=int(_TIMEOUT),
            allow_when_off=netpolicy.downloads_allowed_when_off(),
            extra_headers=_hf_auth_headers(token))
        return _json.loads(body.decode("utf-8"))
    except netpolicy.NetworkPolicyError as e:
        raise DiscoverError(f"HuggingFace request failed: {e}", off=e.off) from e
    except Exception as e:
        raise DiscoverError(f"HuggingFace request failed: {e}") from e


# Tag-set fallback for LLM / embedding-ness, consulted alongside pipeline_tag
# (never instead of it): a HF-repacked GGUF-only upload routinely carries no
# pipeline_tag at all (that field belongs to the ORIGINAL checkpoint's model
# card, which a pure-GGUF quantizer repo often never fills in) while still
# carrying the base model's standard HF tags. Exact tokens only, same
# substring-safety rule as the tag checks above.
_LLM_TAGS = frozenset({"conversational", "text-generation", "text2text-generation"})
_EMBEDDING_TAGS = frozenset({"feature-extraction", "sentence-similarity"})


def classify_hf_metadata(pipeline_tag: Optional[str], library_name: Optional[str],
                          tags, architecture: Optional[str] = None) -> str:
    """Classify a model_manager.registry MODEL_TYPES value from HARD HF metadata
    (pipeline_tag, library_name, exact tag tokens, GGUF architecture) - no
    network, pure function.

    ``architecture`` is the repo's ``gguf.architecture`` (or, for a non-GGUF
    result, ``config.model_type``) expand field - the model's OWN declared
    architecture, read from the file/config itself rather than a repo author's
    free-text tags. Optional and defaults to None so every existing 3-arg call
    site (``_hf_pipeline_tag_to_type``, which does not fetch it) is unaffected.

    Matching is EXACT, never substring: a tag that merely CONTAINS 'vae' / 'lora' /
    'clip' (e.g. 'exploration' contains 'lora') must NOT be misclassified.

    Order matters:

    - The exact-tag checks (vae/lora/text-encoder) run BEFORE every other check.
      A repo can carry a diffusion-flavored pipeline_tag (inherited from its base
      model) AND an exact 'lora'/'vae' tag at the same time - e.g. a FLUX LoRA has
      pipeline_tag=text-to-image (from the base checkpoint) and tags including
      'lora'. The tag is the more specific signal and must win, or every
      diffusion LoRA misclassifies as a full diffusion-unet.
    - ``architecture`` is checked next, before pipeline_tag/tagset: it is read
      straight from the model's own header, the single hardest signal this
      function has, so it outranks a pipeline_tag or tag a repo author set (or
      left stale/absent). Checked against the SAME verified embedding-only
      architecture allowlist a post-download GGUF header read uses
      (``localm.model_manager.gguf._GGUF_EMBEDDING_ARCHITECTURES``) - an exact
      allowlist membership test, so an architecture string that fails to match
      (a different naming convention, e.g. a non-GGUF config.model_type) just
      falls through to the pipeline_tag/tagset checks below rather than
      misclassifying anything. POSITIVE-EMBEDDING ONLY - there is no matching
      "these architectures mean llm" list, so a non-embedding architecture
      abstains and falls through to the tag layer. An encoder-only T5 family
      architecture (``GGUF_TEXT_ENCODER_ARCHITECTURES``) is the text encoder of
      an image, video or music model, and only an exact retrieval pipeline_tag or
      tag (feature-extraction, sentence-similarity) makes it an embedding.

    KNOWN FAILURE MODE of the architecture check: ``_GGUF_EMBEDDING_ARCHITECTURES``
    was built (and is verified) against llama.cpp's OWN ``LLM_ARCH_NAMES`` strings,
    read by this codebase's local post-download header parse. At search time,
    ``architecture`` instead comes from HF's SERVER-SIDE parse of the same GGUF
    header (the ``gguf.architecture`` expand field) - a different parser reading
    the same bytes. If HF ever normalizes that string differently from
    llama.cpp's own naming (case, punctuation, a renamed architecture), the exact
    match below fails SILENTLY: no exception, no wrong classification - just an
    abstain that falls through to the pipeline_tag/tagset checks, so a real
    embedding model would classify by tag alone instead of by its header
    architecture. Abstaining is a legal outcome, so nothing reports it; "why did
    this classify by tag instead of architecture" is the only symptom. HF's
    parser and llama.cpp's naming can drift apart independently at any time.

    Returns the 'unknown' sentinel - not a silent 'llm' - when no hard signal
    resolves, so an ambiguous result is never guessed into the wrong bucket."""
    tag = pipeline_tag
    library = (library_name or "").strip().lower()
    # Exact, lowercased tag tokens - a set so membership is equality, not
    # substring containment.
    tagset = {str(t).strip().lower() for t in (tags or []) if isinstance(t, str)}
    arch = str(architecture).strip().lower() if architecture else ""

    if "vae" in tagset:
        return "vae"
    if "lora" in tagset or library == "peft":
        return "lora"
    if {"text-encoder", "clip"} & tagset:
        return "text-encoder"
    if arch in _GGUF_EMBEDDING_ARCHITECTURES:
        return "embedding"
    if arch in GGUF_TEXT_ENCODER_ARCHITECTURES:
        retrieval = tag in ("feature-extraction", "sentence-similarity") or tagset & _EMBEDDING_TAGS
        return "embedding" if retrieval else "text-encoder"
    # Media / diffusion signal, checked after the exact tag tokens above (a
    # LoRA/VAE repo commonly also carries its base model's diffusion pipeline_tag).
    if tag in ("text-to-image", "image-to-image", "text-to-audio", "audio-to-audio"):
        return "diffusion-unet"
    if tag in ("feature-extraction", "sentence-similarity") or tagset & _EMBEDDING_TAGS:
        return "embedding"
    # image-text-to-text: a vision-language model is still an LLM (a chat model
    # that additionally accepts image input), never a diffusion pipeline - HF
    # uses this pipeline_tag for VLM chat checkpoints (e.g. a Qwen-VL GGUF).
    if (tag in ("text-generation", "text2text-generation", "conversational",
                "image-text-to-text")
            or tagset & _LLM_TAGS):
        return "llm"
    return "unknown"


def _hf_pipeline_tag_to_type(repo_id: str) -> str:
    """Classify a HuggingFace repo's model type by fetching its metadata and
    running it through classify_hf_metadata(). Returns 'unknown' - not a silent
    'llm' - on a failed/offline query, so an ambiguous pull is registered
    honestly and is not auto-loaded as the chat model."""
    try:
        from localm.model_source_credentials import get_hf_token
        data = _get(f"{HF_API}/api/models/{repo_id}", {"full": "false"},
                    token=get_hf_token())
        if isinstance(data, dict):
            return classify_hf_metadata(
                data.get("pipeline_tag"), data.get("library_name"), data.get("tags", []))
    except Exception as e:
        logger.debug("HF pipeline tag query failed for %s: %s", repo_id, e)
        return "unknown"
    return "unknown"


def hf_param_bytes(safetensors: Optional[dict]) -> Optional[int]:
    """Estimated GPU weight footprint in bytes for an HF model, from its
    safetensors param metadata (the ``safetensors`` expand field of the HF models
    API: ``{"total": <param count>, "parameters": {...}}``).

    localm's HF backend loads in bf16 on GPU with no on-load quantization (see
    inference/backends/hf.py), so the footprint is ``total_params * 2`` regardless
    of the STORED dtype - the loader casts to bf16. This is the weight size only;
    fit_label() adds KV-cache / compute overhead, the same way it does for a GGUF
    file size. Returns None when the repo has no usable param count, so the GUI
    shows "size unknown" rather than a guessed badge - an unknown is never
    treated as zero or as a fit."""
    if not isinstance(safetensors, dict):
        return None
    total = safetensors.get("total")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        return None
    return total * 2


# Name-based MoE fallback for when the header signal (architecture containing
# "moe") is absent or - per the Mixtral counter-example below - the header lies
# by omission: TheBloke/Mixtral-8x7B-v0.1-GGUF (a real MoE model, live-verified)
# reports gguf.architecture == "llama", an older GGUF conversion predating
# llama.cpp's dedicated mixtral arch tag. Matches the two common MoE naming
# conventions: "8x7B"/"8x22B" style (Mixtral) and "A3B"/"A22B" active-param
# style (Qwen3's MoE line), plus a bare "moe" token. Inherently incomplete (a
# DeepSeek-style repo carries neither convention in its name), so it is only
# ever the FALLBACK behind the header signal, and a caller labels a match from
# it as inferred, never as confirmed.
_MOE_NAME_RE = re.compile(r"(?i)\bmoe\b|\b\d+x\d+b\b|\ba\d+b\b")


def _moe_signal(architecture: Optional[str], repo_id: str) -> Optional[str]:
    """MoE-ness for a search-result row: ``"confirmed"`` (the model's own
    ``architecture`` string says so - reliable, see the module note above),
    ``"likely"`` (name pattern only - a guess, must be labelled as such in the
    GUI), or ``None`` (no evidence either way). Never returns a "dense" verdict:
    the absence of a MoE signal does not prove the model is dense."""
    if architecture and "moe" in str(architecture).lower():
        return "confirmed"
    if _MOE_NAME_RE.search(repo_id):
        return "likely"
    return None


def _param_count(row_fmt: str, gguf_meta: object, safetensors_meta: object) -> Optional[int]:
    """Total parameter count for a classified row, or None when unavailable.

    ``gguf.total`` (gguf-format rows) and ``safetensors.total`` (hf-format
    rows, the same field hf_param_bytes() already reads) are both the model's
    total parameter count, not a byte size: three quantizations of one repo
    report the same ``gguf.total`` while their file sizes differ several-fold.
    Same isinstance/positive guard as hf_param_bytes - a malformed or
    adversarial expand field degrades this row's count to None rather than
    crashing the rest of the search."""
    src = gguf_meta if row_fmt == "gguf" else safetensors_meta
    if not isinstance(src, dict):
        return None
    total = src.get("total")
    if not isinstance(total, int) or isinstance(total, bool) or total <= 0:
        return None
    return total


def _rows_from_items(data: object, limit: int, *, fmt: Optional[str],
                      classify: bool) -> list[dict]:
    """Build result rows from a raw HF /api/models list response.

    ``fmt`` given (bucket A / legacy path): every row is tagged with that one
    format, matching today's behavior exactly. ``fmt=None`` (bucket B/C, no
    format-split query): the format is derived from the item's OWN raw tags -
    the Hub-assigned "gguf" tag is a mechanical marker ("this repo contains
    .gguf files"), reliable independent of semantic classification.

    ``classify``: attach a ``detected_type`` (localm.model_manager.registry
    MODEL_TYPES value, or "unknown") from the item's pipeline_tag/library_name/
    tags fields: the row badge, and what hf_search filters a type-scoped search on. Also attaches
    ``architecture`` (the raw gguf.architecture/config.model_type string),
    ``moe`` ("confirmed"/"likely"/None, see _moe_signal), and ``param_count``
    (see _param_count) - all display-only, all omitted entirely when False, so
    a non-type-scoped caller's response shape is the plain one."""
    if not isinstance(data, list):
        raise DiscoverError("Unexpected response from HuggingFace search")
    out = []
    for item in data[:limit]:
        repo = item.get("id") or item.get("modelId")
        if not repo:
            continue
        raw_tags = item.get("tags") or []
        row_fmt = fmt if fmt else ("gguf" if "gguf" in raw_tags else "hf")
        row = {
            "id": repo,
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "updated": item.get("lastModified", ""),
            "formats": [row_fmt],
        }
        if row_fmt == "hf":
            # bf16 weight footprint from the param count, or None when HF has no
            # safetensors metadata (the row then shows "size unknown").
            row["size_bytes"] = hf_param_bytes(item.get("safetensors"))
        if classify:
            # gguf.architecture (gguf-format results) wins when present - the
            # model's own header; config.model_type (hf-format results, when
            # HF has a config.json) is the fallback so both format branches
            # get an architecture-based classification attempt. isinstance-
            # guarded like hf_param_bytes' safetensors check above: a
            # malformed/adversarial API response returning a truthy non-dict
            # for either expand field must degrade this ONE row's signal to
            # None, not crash the whole hf_search() call for every row.
            gguf_meta = item.get("gguf")
            config_meta = item.get("config")
            architecture = (
                (gguf_meta.get("architecture") if isinstance(gguf_meta, dict) else None)
                or (config_meta.get("model_type") if isinstance(config_meta, dict) else None))
            row["detected_type"] = classify_hf_metadata(
                item.get("pipeline_tag"), item.get("library_name"), raw_tags,
                architecture)
            # Display-only "what is this model" fields - see _moe_signal /
            # _param_count docstrings for the reliability contract each carries.
            row["architecture"] = architecture or None
            row["moe"] = _moe_signal(architecture, repo)
            row["param_count"] = _param_count(
                row_fmt, gguf_meta, item.get("safetensors"))
        out.append(row)
    return out


# Over-fetch factor for a type-scoped query: the row filter below drops rows of
# other types, so each HF query asks for more than the caller's limit.
_TYPED_FETCH_FACTOR = 5
_HF_FETCH_CAP = 100

_VAE_NAME_RE = re.compile(r"(?i)(?<![a-z0-9])vae(?![a-z0-9])")
_ENCODER_NAME_RE = re.compile(
    r"(?i)text[_-]?encoders?|(?<![a-z0-9])clip(?![a-z0-9])")


def _refine_unknown_type(repo_id: str) -> str:
    """Type hinted by a repo NAME, for a repo whose metadata carries no type
    signal (the canonical VAE and text-encoder repos have none). Only ever used
    on rows classify_hf_metadata left as 'unknown'."""
    name = repo_id.split("/", 1)[-1]
    if _VAE_NAME_RE.search(name):
        return "vae"
    if _ENCODER_NAME_RE.search(name):
        return "text-encoder"
    return "unknown"


def _keep_requested_types(rows: list[dict], wanted: frozenset) -> list[dict]:
    """Rows whose detected type is one of *wanted*. A row classified 'unknown'
    by its metadata is first re-typed from its repo name."""
    kept = []
    for row in rows:
        if row.get("detected_type") == "unknown":
            row["detected_type"] = _refine_unknown_type(row["id"])
        if row.get("detected_type") in wanted:
            kept.append(row)
    return kept


def _type_fmt_filter(model_type: Optional[str], fmt: str) -> dict:
    """HF query narrowing (a params fragment: ``filter=`` and/or
    ``pipeline_tag=``) for one (model_type, format) pair.

    ``model_type is None`` is the LEGACY path (CLI ``localm search`` / MCP
    ``search_models``): the plain per-format library tag - gguf -> "gguf",
    hf -> "transformers".

    Otherwise the gguf side is the reliable, type-independent "gguf" Hub tag
    (diffusion additionally ANDs "diffusers" so a gguf search isn't drowned by
    unrelated gguf repos), and the hf (safetensors) side narrows per type where
    HF exposes a reliable signal, else the plain "safetensors" format tag."""
    if model_type is None:
        return {"filter": _FORMAT_FILTER[fmt]}
    if fmt == "gguf":
        if model_type == "diffusion-unet":
            return {"filter": ["gguf", "diffusers"]}
        return {"filter": "gguf"}
    if model_type == _ANY_TYPE:
        return {"filter": "safetensors"}
    return _HF_TYPE_FILTER.get(model_type, _HF_TYPE_FILTER_DEFAULT)


def _run_query(query: str, limit: int, fmt: str, model_type: Optional[str],
                classify: bool, token: Optional[str] = None) -> list[dict]:
    """One HF /api/models query for a single (format, type), rows tagged *fmt*.

    ``classify`` requests the pipeline_tag/library_name/tags expand fields and
    attaches a ``detected_type`` badge to each row (display only, never a filter
    on results). Off for the legacy CLI/MCP path."""
    params: dict = {"sort": "downloads", "direction": "-1", "limit": str(limit)}
    if query.strip():
        params["search"] = query.strip()
    params.update(_type_fmt_filter(model_type, fmt))
    expand: list[str] = []
    if fmt == "hf":
        # Expand the safetensors param metadata so each result carries a param
        # count we can turn into a VRAM fit estimate inline (no per-repo tree
        # fetch). `expand` is restrictive - it drops the default stat fields - so
        # re-request downloads/likes/lastModified alongside it.
        expand += ["safetensors", "downloads", "likes", "lastModified"]
    elif classify:
        # gguf never requests safetensors, so without this the stats vanish
        # too: `expand` is restrictive (drops every default field once ANY
        # field is requested), and classify below always requests at least
        # pipeline_tag, so a classified gguf query asking only for
        # pipeline_tag/library_name/tags would drop downloads AND likes from
        # every row (both default-present with no expand at all).
        expand += ["downloads", "likes", "lastModified"]
    if classify:
        expand += ["pipeline_tag", "library_name", "tags", "config"]
        if fmt == "gguf":
            # The real llama.cpp architecture, read from the GGUF header
            # itself (see classify_hf_metadata) - only meaningful for
            # gguf-format results; an hf/safetensors repo has no gguf
            # metadata to expand.
            expand += ["gguf"]
    if expand:
        params["expand[]"] = expand
    data = _get(f"{HF_API}/api/models", params, token=token)
    return _rows_from_items(data, limit, fmt=fmt, classify=classify)


def _spec_key(model_type: Optional[str], fmt: str):
    """Hashable identity of the HF request a (type, fmt) pair resolves to, so
    two selected types that produce the SAME query (e.g. vae + text-encoder both
    -> filter=safetensors on the hf side) fire ONE call, not two. Safe because a
    result's badge comes from its own metadata, not the query's type."""
    frag = _type_fmt_filter(model_type, fmt)
    return (fmt, tuple(sorted(
        (k, tuple(v) if isinstance(v, list) else v) for k, v in frag.items())))


def _saved_hf_token() -> Optional[str]:
    """The saved HF token (credentials file, else its environment fallback), or
    None."""
    from localm.model_source_credentials import get_hf_token
    return get_hf_token()


def hf_search(query: str = "", limit: int = 20, formats: Sequence[str] = ("gguf",),
              model_type: Optional[str] = None,
              model_types: Optional[Sequence[str]] = None,
              token: Optional[str] = None) -> list[dict]:
    """Search HF for model repos. Empty query = most downloaded.

    Two independent axes, both from explicit GUI controls:

    - *formats*: a subset of {"gguf", "hf"} ("hf" == the non-gguf / safetensors
      world). One HF query runs per requested format.
    - *model_types*: which registry types to search for (a subset of
      _ALL_SEARCHABLE_TYPES). Each is narrowed server-side where HF exposes a
      reliable signal, and every result is badged with its detected type. When
      ALL searchable types are selected it collapses to the widest reliable
      format filter (2 queries), not a fan-out. *model_type* (singular) is the
      back-compat alias for a single-element *model_types*.

    Results across every (type, format) query are merged de-duped by repo id and
    round-robin interleaved so no single query crowds the others out of *limit*.

    Returns [{id, downloads, likes, updated, formats, size_bytes?, detected_type?}].
    ``detected_type`` is present only when a type was requested (display only,
    never a filter on results). With NEITHER *model_types* nor *model_type* (the
    CLI ``localm search`` / MCP ``search_models`` default) the query shape and
    response are the plain, unscoped ones.

    *token*: HF API token, sent as an Authorization header. Raises rate limits
    and lets gated repos appear in results. None (the default) sends the saved
    one (``localm config hf_token``, or the environment fallback), if any; ""
    sends none."""
    _ensure_online()
    token = _saved_hf_token() if token is None else token
    limit = max(1, min(int(limit), 50))

    # Resolve the requested type set. model_types (GUI) wins; else the singular
    # model_type (back-compat); else None = legacy broad search (no type scoping,
    # no classify) so the CLI/MCP path is untouched.
    if model_types is not None:
        types: Optional[list[str]] = [t for t in model_types if t in _ALL_SEARCHABLE_TYPES]
        if not types:
            raise DiscoverError("No valid model type requested for search.")
    elif model_type is not None:
        if model_type not in _ALL_SEARCHABLE_TYPES:
            raise DiscoverError(f"Unknown model type for search: {model_type}")
        types = [model_type]
    else:
        types = None

    fmts = [f for f in formats if f in _FORMAT_FILTER]
    if not fmts:
        raise DiscoverError(
            "No valid model format requested (choose gguf and/or hf).")

    classify = types is not None
    if types is None:
        query_types: list[Optional[str]] = [None]
    elif set(types) == _ALL_SEARCHABLE_TYPES:
        # Everything selected: the widest reliable format filter, not N*fmts
        # near-duplicate calls. Still classified, so results are badged.
        query_types = [_ANY_TYPE]
    else:
        query_types = list(types)

    # Build the (type, fmt) query list, collapsing pairs that resolve to the
    # SAME HF request so a multi-type selection never fires duplicate calls.
    seen_specs: set = set()
    query_specs: list[tuple] = []
    for mt in query_types:
        for fmt in fmts:
            key = _spec_key(mt, fmt)
            if key in seen_specs:
                continue
            seen_specs.add(key)
            query_specs.append((mt, fmt))

    # One list per query (each already download-sorted by the API), de-duped by
    # repo id: a repo surfacing under several queries stays in the FIRST it
    # appeared in and unions its formats there.
    seen: dict[str, dict] = {}
    per_query: list[list[dict]] = []
    narrow_to = (frozenset(types) if types is not None
                 and set(types) != _ALL_SEARCHABLE_TYPES else None)
    fetch_limit = (min(_HF_FETCH_CAP, limit * _TYPED_FETCH_FACTOR)
                   if narrow_to is not None else limit)
    for mt, fmt in query_specs:
        lst: list[dict] = []
        rows = _run_query(query, fetch_limit, fmt, mt, classify, token=token)
        if narrow_to is not None:
            rows = _keep_requested_types(rows, narrow_to)
        for item in rows:
            existing = seen.get(item["id"])
            if existing:
                for f in item["formats"]:
                    if f not in existing["formats"]:
                        existing["formats"].append(f)
                # A repo entering via a gguf query carried no size; keep the hf
                # query's size estimate if that pass has one.
                if existing.get("size_bytes") is None and item.get("size_bytes") is not None:
                    existing["size_bytes"] = item["size_bytes"]
            else:
                seen[item["id"]] = item
                lst.append(item)
        per_query.append(lst)

    # Round-robin interleave by per-query rank, then trim to `limit`. A plain
    # merge-then-sort-by-downloads would let the highest-download query (HF repos
    # routinely dwarf GGUF repacks) crowd the others out of the top `limit`
    # entirely, so a "show GGUF" toggle could return zero GGUF. Interleaving keeps
    # every enabled query visible while still leading each with its most popular.
    out: list[dict] = []
    rank = 0
    while len(out) < limit and any(rank < len(lst) for lst in per_query):
        for lst in per_query:
            if rank < len(lst):
                out.append(lst[rank])
                if len(out) >= limit:
                    break
        rank += 1
    return out


def hf_backend_available() -> bool:
    """True when the HF/transformers runtime can actually RUN a model here: both
    torch and transformers are importable. Uses importlib.util.find_spec, a cheap
    capability probe with no heavy import side effect.

    When False, an HF (transformers-format) model can still be DOWNLOADED via
    pull - it simply cannot be loaded until the ``.[gpu]`` extra (torch +
    transformers) is installed. The GUI surfaces exactly that, and does NOT block
    the download (a user may only want the files)."""
    import importlib.util
    try:
        return bool(importlib.util.find_spec("torch")
                    and importlib.util.find_spec("transformers"))
    except (ImportError, ValueError):
        # find_spec can raise on a half-installed namespace package; treat an
        # unresolvable probe as "not available" rather than crash discovery.
        return False


def hf_gguf_files(repo: str, token: Optional[str] = None) -> list[dict]:
    """
    List the GGUF files of *repo* with size and quant label. Split files
    (``-00001-of-0000N``) are grouped into one logical entry whose ``file``
    is the first part (what ``localm pull repo:file`` expects) and whose
    size is the sum of all parts. Sorted smallest-first.

    *token*: HF API token (see hf_search) - required for a gated repo's tree
    to be visible at all. None sends the saved one, "" sends none.
    """
    _ensure_online()
    token = _saved_hf_token() if token is None else token
    repo = repo.strip().strip("/")
    if not re.match(r"^[\w.-]+/[\w.-]+$", repo):
        raise DiscoverError(f"Not a HuggingFace repo id: {repo}")
    try:
        tree = _get(f"{HF_API}/api/models/{repo}/tree/main",
                    {"recursive": "true"}, token=token)
    except DiscoverError as e:
        status = getattr(getattr(e.__cause__, "response", None), "status_code", None)
        if status in (401, 403, 404):
            raise DiscoverError(
                f"Repository {repo} was not found, or it is private or gated "
                "(HuggingFace answers the same way for all three). Check the "
                "name; for a private or gated repo set a token with "
                "`localm config hf_token hf_xxx` and accept the repo's terms "
                "on huggingface.co.") from e
        raise
    if not isinstance(tree, list):
        raise DiscoverError(f"Unexpected tree response for {repo}")

    singles: list[dict] = []
    groups: dict[tuple, dict] = {}
    # Each listed file to read the head of: (entry it informs, path, size, oid, kind).
    heads: list[tuple[dict, str, int, Optional[str], str]] = []
    for entry in tree:
        path = entry.get("path", "")
        if not path.lower().endswith(".gguf"):
            continue
        size = entry.get("size") or (entry.get("lfs") or {}).get("size") or 0
        oid = (entry.get("lfs") or {}).get("oid")
        m = _SPLIT_RE.match(path)
        if m:
            key = (m.group("stem").lower(), m.group("total"))
            g = groups.setdefault(key, {
                "file": None, "size_bytes": 0, "n_parts": 0,
                "quant": _quant_of(m.group("stem")),
            })
            g["size_bytes"] += size
            g["n_parts"] += 1
            if m.group("part") == "00001":
                g["file"] = path
                heads.append((g, path, size, oid, "first"))
            else:
                heads.append((g, path, size, oid, "part"))
        else:
            single = {
                "file": path,
                "quant": _quant_of(path),
                "size_bytes": size,
                "n_parts": 1,
            }
            singles.append(single)
            heads.append((single, path, size, oid, "single"))

    files = singles + [g for g in groups.values() if g["file"]]
    if not files:
        raise DiscoverError(
            f"{repo} has no GGUF files. It may be a transformers-format "
            f"repo - pull it whole with:  localm pull {repo}")
    _read_heads(repo, [h for h in heads if h[0]["file"]], token)
    for f in files:
        f["vram_bytes"] = max(0, f["size_bytes"] - f.pop("_host_bytes", 0))
        f.setdefault("role", "model")
        f.setdefault("moe", False)
    files.sort(key=lambda f: f["size_bytes"])
    return files


# Leading bytes read from each GGUF file of a repo listing: they hold the
# general.* keys and <arch>.block_count / expert_count, and the whole header of
# a split part that carries no tokenizer.
_HEAD_PROBE_BYTES = 256 * 1024
# Most distinct files read for one listing, the reads in flight at once, and
# the seconds one listing waits for them; each read is bounded by the same
# number of seconds.
_HEAD_PROBE_MAX = 64
_HEAD_PROBE_WORKERS = 16
_HEAD_PROBE_SECONDS = 10.0
# What each file was read to say, (gguf_head_summary dict, input-layer bytes or
# None), keyed by its LFS sha256, or "repo/path:size" for a file without one.
_HEAD_FACTS: dict[str, tuple[dict, Optional[int]]] = {}
_HEAD_FACTS_MAX = 4096
_HEAD_FACTS_LOCK = threading.Lock()


def _head_facts(repo: str, path: str, size: int, token: Optional[str]
                ) -> tuple[dict, Optional[int]]:
    """``(gguf_head_summary, gguf_head_input_layer_bytes)`` of *path* in *repo*
    (*size* bytes), from its first ``_HEAD_PROBE_BYTES``. Raises what the fetch
    raises."""
    import urllib.parse

    from localm import netpolicy
    from localm.model_manager.gguf import gguf_head_input_layer_bytes, gguf_head_summary
    url = f"{HF_API}/{repo}/resolve/main/{urllib.parse.quote(path)}"
    _final, _ctype, head = netpolicy.safe_fetch_bytes(
        url, max_bytes=_HEAD_PROBE_BYTES, timeout=int(_HEAD_PROBE_SECONDS),
        total_timeout=_HEAD_PROBE_SECONDS,
        allow_when_off=netpolicy.downloads_allowed_when_off(),
        extra_headers=_hf_auth_headers(token))
    return gguf_head_summary(head), gguf_head_input_layer_bytes(head, size)


def _read_heads(repo: str, heads: list, token: Optional[str]) -> None:
    """Fill in, on the entries of :func:`hf_gguf_files`, what the GGUF headers
    of their files say, read concurrently, at most ``_HEAD_PROBE_MAX`` distinct
    files and ``_HEAD_PROBE_SECONDS`` in all. *heads* holds ``(entry, path,
    size, oid, kind)`` with *kind* ``"single"``, ``"first"`` (a split's first
    part) or ``"part"`` (a later part).

    - ``"_host_bytes"``: bytes of the input-layer tensors llama.cpp keeps in
      system RAM (``token_embd``, ``per_layer_token_embd``, ...) in the files
      whose whole tensor list fits in the bytes read (a part holding only such a
      table does; a first part with a large tokenizer does not), summed per
      entry.
    - ``"role"``: ``"mmproj"`` for a vision/audio projector, ``"draft"`` for a
      single file that is a draft head for speculative decoding (an
      architecture that is not a chat model, such as ``dflash``, or fewer
      tensors than its architecture has blocks, an MTP head alone).
    - ``"moe"``: True when the header names more than one expert.

    A file not read (over the limit, a failed or late read) adds nothing, so
    its entry keeps its whole size; each such file is logged at debug level."""
    import concurrent.futures as cf

    todo: dict[str, tuple[str, int]] = {}
    for _entry, path, size, oid, _kind in heads:
        key = oid or f"{repo}/{path}:{size}"
        with _HEAD_FACTS_LOCK:
            known = key in _HEAD_FACTS
        if not known and key not in todo and len(todo) < _HEAD_PROBE_MAX:
            todo[key] = (path, size)
    if todo:
        pool = cf.ThreadPoolExecutor(max_workers=_HEAD_PROBE_WORKERS)
        futures = {pool.submit(_head_facts, repo, path, size, token): (key, path)
                   for key, (path, size) in todo.items()}
        done, late = cf.wait(futures, timeout=_HEAD_PROBE_SECONDS)
        pool.shutdown(wait=False, cancel_futures=True)
        for fut in done:
            key, path = futures[fut]
            try:
                facts = fut.result()
            except Exception as e:
                logger.debug("discover: could not read the GGUF header of %s in %s (%s: %s)",
                             path, repo, type(e).__name__, e)
                continue
            with _HEAD_FACTS_LOCK:
                if len(_HEAD_FACTS) >= _HEAD_FACTS_MAX:
                    _HEAD_FACTS.clear()
                _HEAD_FACTS[key] = facts
        for fut in late:
            logger.debug("discover: the GGUF header of %s in %s was not read within %.0f s",
                         futures[fut][1], repo, _HEAD_PROBE_SECONDS)
    for entry, path, size, oid, kind in heads:
        with _HEAD_FACTS_LOCK:
            facts = _HEAD_FACTS.get(oid or f"{repo}/{path}:{size}")
        if facts is None:
            if (oid or f"{repo}/{path}:{size}") not in todo:
                logger.debug("discover: %s in %s is over the header read limit", path, repo)
            continue
        summary, input_bytes = facts
        entry["_host_bytes"] = entry.get("_host_bytes", 0) + (input_bytes or 0)
        if kind == "part":
            continue
        arch = summary.get("architecture")
        entry["moe"] = summary.get("expert_count", 0) > 1
        if summary.get("type") == "mmproj" or arch == "clip":
            entry["role"] = "mmproj"
        elif kind == "single" and (
                arch in _DRAFT_ARCHITECTURES
                or summary.get("tensor_count", 0) < summary.get("block_count", 0)):
            entry["role"] = "draft"


# Architectures of standalone draft models for speculative decoding.
_DRAFT_ARCHITECTURES = frozenset({"dflash", "eagle3", "gemma4-assistant"})


def _quant_of(name: str) -> str:
    """The single quant label for *name*, preferring an MXFP4/MXFP4_MOE match
    over any earlier one in the string. A mixed-precision MoE export commonly
    names the non-expert tensor precision FIRST (e.g.
    '...-bf16_MXFP4_MOE.gguf'), which would otherwise win under plain
    re.search - it returns the LEFTMOST match regardless of alternation
    order - misreporting the actual expert quantization as a plain
    unquantized BF16/F16 dtype."""
    matches = _QUANT_RE.findall(name)
    if not matches:
        return ""
    for m in matches:
        if m.upper().startswith("MXFP4"):
            return m.upper()
    return matches[0].upper()


# ---- GPU probe safety: a hardware probe must never block its caller -------- #
# _list_gpus_probe() calls the GPU driver: torch.cuda.mem_get_info (which, on a
# torch ROCm build, calls into HIP) has NO timeout, and nvidia-smi is a
# subprocess. A busy or wedged driver call would block the CALLER for as long as
# the driver takes. The public list_gpus() below makes the probe safe by
# construction: it runs on a helper thread with a hard DEADLINE; if it overruns,
# the caller gets the last-known-good reading (or []) and moves on. A wedged
# NATIVE call cannot be interrupted from Python, so that one helper thread is
# abandoned; the in-flight guard means at most ONE such thread ever exists, and
# the overrun is surfaced at debug level, never silently eaten.
#
# WHAT THE DEADLINE BOUNDS. No production caller probes ON THE EVENT LOOP: the
# GUI routes all run_in_executor, and the GPU-registry heartbeat resolves its
# device against last_gpu_reading() without probing. So the deadline does NOT
# protect the loop; it
# only bounds how long one worker thread (or a blocking CLI call) waits on a
# wedged driver before degrading.
#
# The default is COLD-INIT-TOLERANT. The first torch.cuda / HIP call of a
# process initializes the ROCm/CUDA driver, which takes several seconds, and a
# timeout is served as [] / a frozen last-known-good, which a bare-list caller
# cannot tell apart from "no GPU at all". So the deadline must sit ABOVE any
# legitimate cold init. The cost on a truly wedged driver is one worker thread
# parked for the deadline ONCE - the in-flight guard hands every concurrent
# caller an instant BUSY, and after the overrun the last-known-good path takes
# over - so nothing user-facing ever freezes for it.
#
# NOTE - NO freshness/TTL cache: every call re-probes. A TTL cache would hand a
# STALE "free" reading to callers that need a live one, most critically
# switch_engine's eviction loop, whose wait_for_vram_release polls free-VRAM to
# confirm a native free has landed before re-checking; a stale value there would
# defeat that guard and over-evict. The last-known-good value is kept ONLY as
# the wedge fallback, never to short-circuit a live probe.
#
# What IS kept is the device LIST the out-of-process torch probe answered with
# (names, totals, PCI buses, index space): a round re-reads every device's free
# VRAM from the device-global sources that never import torch
# (:func:`fresh_device_readings`) instead of starting that child again. See
# _kept_torch_gpus.
_GPU_PROBE_DEADLINE = 15.0    # seconds a probe may block its caller; must exceed
                              # a legitimate COLD driver init (see above)
# Alias, kept for the call sites that opt into it by name (doctor,
# `localm gpus`, switch_engine). Same value as _GPU_PROBE_DEADLINE.
_GPU_PROBE_CLI_DEADLINE = _GPU_PROBE_DEADLINE

# Outcome of a probe, surfaced by list_gpus(..., return_status=True) so a caller
# can tell a slow / timed-out probe apart from a genuine "nothing here" reading
# and not misattribute the former. A user-facing "no GPU" message MUST branch
# on this.
GPU_PROBE_OK = "ok"            # a fresh probe completed - an empty list means genuinely none
GPU_PROBE_TIMEOUT = "timeout"  # probe exceeded the deadline (cold driver init / wedge); INCONCLUSIVE
GPU_PROBE_BUSY = "busy"        # another probe is inflight, or the probe thread could not start
# The probe completed WITHIN its deadline (unlike TIMEOUT) but no source could
# conclusively rule out a GPU: the isolated torch enumeration could not be asked
# this round (latched-unavailable, or wedged on this attempt - see
# _torch_gpus_isolated_once) and nvidia-smi, the only other source, also found
# nothing - which proves nothing on an AMD/Intel box nvidia-smi cannot see at
# all. An empty list under this status is INCONCLUSIVE, same as TIMEOUT, and
# for the same reason a caller must not retry-with-a-longer-deadline expecting
# it to help: nvidia-smi's answer will not change no matter how long you wait.
GPU_PROBE_INCONCLUSIVE = "inconclusive"

_gpu_probe_lock = threading.Lock()
_gpu_last_good: Optional[list] = None    # last SUCCESSFUL probe; served on a wedge
_gpu_probe_inflight = False
# Published TOGETHER with _gpu_probe_inflight (under _gpu_probe_lock) when a probe
# thread is started, and cleared when it lands, so a PATIENT off-loop caller can
# JOIN the running probe instead of being handed an instant GPU_PROBE_BUSY. The
# default guard behaviour is still to refuse to pile a second probe on a driver
# already being probed (BUSY) - that instant answer is what keeps the WebUI
# responsive on a permanent wedge. Joining is strictly opt-in (list_gpus'
# wait_for_inflight), for a caller already OFF the event loop that can afford to
# wait out a cold driver init: it is the ONLY thing that lets a generous deadline
# actually help on a cold box, because there the first probe (typically the
# /api/stats heartbeat's) holds the in-flight slot for the whole cold init, so
# every other caller in that window would otherwise short-circuit on BUSY
# without ever probing.
_gpu_probe_done: Optional[threading.Event] = None
_gpu_probe_result: Optional[dict] = None
# Bumped by _reset_gpu_probe_cache() to ORPHAN any probe thread still in flight.
# An abandoned probe (see the DEADLINE note above) is by definition still running
# and will write its reading whenever the native call finally returns - which can
# be long after the reset. Clearing the globals alone cannot prevent that write,
# so a stale thread's result is fenced out by epoch instead of raced against.
_gpu_probe_epoch = 0


def last_known_gpus() -> list:
    """The most recent SUCCESSFUL :func:`list_gpus` reading, WITHOUT probing.

    ``list_gpus`` has no TTL cache - every call re-probes so a live ``free`` is
    never stale - which makes it the wrong thing to call for a second,
    incidental use right after something else has already probed. A probe can
    spawn a torch-importing subprocess, which costs seconds.

    This is for exactly that case: a caller that has JUST driven a probe (e.g. via
    :func:`vram_capacity`) and wants the per-device detail behind the number it
    already has. Returns ``[]`` when no probe has ever succeeded - never a
    fabricated or partial reading, and never a fresh probe.

    NOT a substitute for ``list_gpus`` when the reading must be current: the value
    here is as fresh as whatever last probed, and nothing about it says when.
    """
    return list(_gpu_last_good or [])


def last_gpu_reading() -> Optional[list]:
    """A copy of the most recent :func:`list_gpus` reading a probe in THIS
    process completed, or ``None`` when none has. Never probes, never blocks
    on a probe in flight beyond the lock."""
    with _gpu_probe_lock:
        return list(_gpu_last_good) if _gpu_last_good is not None else None


def _reset_gpu_probe_cache() -> None:
    """Test hook: drop the last-known-good GPU reading + in-flight flag, and
    INVALIDATE any probe still in flight so it cannot bleed into the next test.

    Clearing the globals is not enough on its own: an overrunning probe is
    abandoned, not cancelled (a wedged native call cannot be interrupted from
    Python), so that thread outlives this reset and would otherwise write its
    reading into _gpu_last_good AFTERWARDS: a cold ROCm/CUDA init can overrun
    _GPU_PROBE_DEADLINE, so the abandoned thread lands its write seconds later,
    inside whichever test is running by then. Bumping the epoch makes that late
    write a no-op (see _run), which the clears alone cannot do."""
    global _gpu_last_good, _gpu_probe_inflight, _gpu_probe_epoch
    global _gpu_probe_done, _gpu_probe_result, _isolated_torch_unavailable
    global _runtime_devices_kept, _runtime_total_kept
    _runtime_devices_kept, _runtime_total_kept = (None, [], 0.0), (None, 0)
    global _isolated_torch_broken_warned, _child_stderr_cap_reported
    global _isolated_torch_unanswered, _torch_round_unanswered
    global _isolated_torch_retry_wait, _isolated_torch_retry_at
    global _isolated_torch_timeouts
    global _kept_torch_topology, _kept_torch_env, _kept_torch_at
    global _kept_torch_reuse_logged, _gpu_reenumeration_requested, _cuda_numbers_kept
    _LLAMA_SLOTS_CACHE.clear()
    _cuda_numbers_kept = (None, 0.0, None)
    with _gpu_probe_lock:
        _kept_torch_topology = None
        _kept_torch_env = None
        _kept_torch_at = 0.0
        _kept_torch_reuse_logged = False
        _gpu_reenumeration_requested = False
        _TORCH_INDEX_OF_BUS.clear()
        _isolated_torch_timeouts = 0
        _torch_round_unanswered = False
        _gpu_last_good = None
        _gpu_probe_inflight = False
        _isolated_torch_unanswered = False
        _isolated_torch_retry_wait = 0.0
        _isolated_torch_retry_at = 0.0
        # Cleared with the rest of the probe state: a test (or a caller) resetting
        # the cache must get a clean slate, or one test's simulated spawn failure
        # would silently disable the torch path for every later test in the worker.
        _isolated_torch_unavailable = False
        _isolated_torch_broken_warned = False
        # The child-stderr latch has the SAME cross-test leak as the line above and
        # therefore belongs in the same reset: without it, one test's simulated
        # probe failure suppresses the stderr relay for every later test in the
        # worker, which reads as "the relay is broken" rather than "it already
        # said this once".
        _child_stderr_seen.clear()
        _child_stderr_cap_reported = False
        # Unpublish the join handles too: after a reset the slot reads free, so no
        # caller should join a probe from the epoch just retired. An abandoned
        # thread still holding its own local done/result is unaffected (it sets its
        # local event and, epoch-mismatched, will not touch these globals again).
        _gpu_probe_done = None
        _gpu_probe_result = None
        _gpu_probe_epoch += 1
    # The resolved source selection has the same cross-test leak as the latches
    # above: without this, one test's resident-HIP or rocm_sdk state would decide
    # the answer for every later test in the worker, and the skip decision would
    # stay announced so a later test could not observe it being made. Taken
    # outside _gpu_probe_lock: _source_selection_lock is a leaf and nothing is
    # ever held while acquiring it.
    global _native_hip_resident, _rocm_sdk_present, _torch_doomed_announced
    global _native_sycl_resident, _intel_sycl_rt_present
    with _source_selection_lock:
        _native_hip_resident = None
        _rocm_sdk_present = None
        _native_sycl_resident = None
        _intel_sycl_rt_present = None
        _torch_doomed_announced = None
    try:
        from localm import gpu_usage
        gpu_usage._reset_source_selection_notices()
    except Exception:
        # gpu_usage unimportable is a real bug, not an environment condition, but
        # a test-state reset must not be the thing that raises for it.
        logger.debug("gpu-probe reset: gpu_usage notice reset unavailable")


def list_gpus(*, deadline: float = _GPU_PROBE_DEADLINE, return_status: bool = False,
              wait_for_inflight: bool = False):
    """Every GPU device visible right now: ``[{"index", "name", "total",
    "free"}, ...]``, or ``[]`` when nothing is measurable.

    Safe by construction: the real driver probe (:func:`_list_gpus_probe`) runs on
    a helper thread with a hard ``deadline``-second timeout, so this call NEVER
    blocks its caller for longer than ``deadline`` even if the GPU driver wedges.
    Every call re-probes (see the module note above: no TTL cache, so a live
    "free" reading is never stale); on an overrun the last-known-good value (or
    ``[]``) is returned and the stuck probe thread is abandoned. The default
    ``deadline`` is generous enough to wait out a legitimate COLD
    driver init rather than misreport it (see the module note above); override it
    only in tests, or where a caller genuinely wants a faster degraded answer
    (:data:`_GPU_PROBE_CLI_DEADLINE` is an alias of the default).

    When ``return_status`` is True, returns ``(gpus, status)`` where ``status`` is
    :data:`GPU_PROBE_OK` (a fresh probe completed - an empty ``gpus`` then means
    genuinely no measurable GPU), :data:`GPU_PROBE_TIMEOUT` (the probe exceeded
    ``deadline`` - typically a cold ROCm/CUDA driver init that has not finished, so
    an empty ``gpus`` is INCONCLUSIVE and a retry with a longer deadline may
    succeed), :data:`GPU_PROBE_BUSY` (another probe is already inflight or the
    probe thread could not start; no fresh reading was taken), or
    :data:`GPU_PROBE_INCONCLUSIVE` (the probe completed, but the isolated torch
    enumeration could not be asked this round and nvidia-smi - the only other
    source - also found nothing; unlike TIMEOUT, a longer deadline will not help,
    since nvidia-smi's answer does not change with time). A caller that renders a
    user-facing "no GPU" message MUST branch on this so a slow cold probe, or an
    inconclusive one, is not misreported as "no torch / no GPU".
    ``return_status`` defaults to False, which is the bare-list contract every
    existing caller relies on.

    Tries torch first (CUDA/ROCm - torch's ROCm build aliases torch.cuda.* to
    HIP under the hood, so an AMD card enumerates through the exact same API,
    no special-casing needed) since it also gives a device name; falls back to
    a name-aware ``nvidia-smi`` listing (ALL devices, not just the first) for
    the GGUF-only install that has no torch.

    ``wait_for_inflight`` (opt-in, default False) changes ONLY what happens when a
    probe is already in flight: instead of returning :data:`GPU_PROBE_BUSY` at once
    with the last-known-good reading, this call JOINS the running probe and waits on
    its completion, bounded by its own ``deadline``. This is what makes a longer
    ``deadline`` actually help on a cold box: there the FIRST probe (typically the
    GUI's /api/stats heartbeat, executor-offloaded) holds the in-flight slot for
    the entire cold ROCm/CUDA init, so a model-load probe arriving in that window
    would otherwise short-circuit on BUSY without ever probing. Set it ONLY
    together with a long ``deadline`` and ONLY off the event loop: like the long
    deadline itself, a joining wait can block the caller up to ``deadline``
    seconds, which must never land on the server's single loop. It never spawns a
    second probe, so it cannot pile onto a wedged driver; a permanent wedge still
    just times the joiner out at its own ``deadline``.

    Does NOT fall back to the Windows display-adapter registry: that tier (see
    vram_info()) can only report one aggregate "largest adapter" number with no
    per-device identity, so it cannot support GPU *selection* - only
    vram_info()'s single-number "total VRAM for fit badges" use case.

    Between :func:`start_shared_gpu_reading` and :func:`end_shared_gpu_reading`
    on the calling thread, a call after one that completed with
    :data:`GPU_PROBE_OK` answers with a copy of that reading and status OK
    without probing."""
    shared = getattr(_shared_reading, "state", None)
    result: tuple
    if shared is not None and shared["gpus"] is not None:
        result = ([dict(g) for g in shared["gpus"]], GPU_PROBE_OK)
    else:
        result = _list_gpus_with_status(deadline, wait_for_inflight)
        if shared is not None and result[1] == GPU_PROBE_OK:
            shared["gpus"] = [dict(g) for g in result[0]]
    gpus, status = result
    return (gpus, status) if return_status else gpus


def listed_gpus() -> list:
    """:func:`list_gpus` with its defaults: every GPU device visible right
    now, in its order, or ``[]``."""
    return list(list_gpus())


# The calling thread's shared list_gpus reading: {"gpus": list | None} between
# start_shared_gpu_reading() and end_shared_gpu_reading(), else absent or None.
_shared_reading = threading.local()


def start_shared_gpu_reading() -> None:
    """Make :func:`list_gpus` on THIS thread probe at most once until
    :func:`end_shared_gpu_reading`: the first call that completes with
    :data:`GPU_PROBE_OK` stores its reading and later calls answer with a copy
    of it. A call that completes with any other status stores nothing, so the
    next call probes again. Other threads are not affected. For one model
    load's sizing, which reads the same devices several times in a row.
    Calling it while a shared reading is already open keeps that reading."""
    if getattr(_shared_reading, "state", None) is None:
        _shared_reading.state = {"gpus": None}


def end_shared_gpu_reading() -> None:
    """End THIS thread's shared reading (see :func:`start_shared_gpu_reading`);
    later :func:`list_gpus` calls probe again. A no-op when none is open."""
    _shared_reading.state = None


def new_shared_gpu_reading() -> dict:
    """A shared reading that no thread uses yet, for several threads to use
    one after another through :func:`using_shared_gpu_reading`. It holds no
    reading until a :func:`list_gpus` call made under it completes with
    :data:`GPU_PROBE_OK`. Not safe for two threads to use at the same time."""
    return {"gpus": None}


def gpu_probe_in_flight() -> bool:
    """Whether a :func:`list_gpus` probe is running now."""
    return bool(_gpu_probe_inflight)


def shared_gpu_reading_taken(state: Optional[dict]) -> bool:
    """Whether *state* (from :func:`new_shared_gpu_reading`) holds a reading."""
    return state is not None and state.get("gpus") is not None


def using_shared_gpu_reading(state: Optional[dict], fn, *args, **kwargs):
    """Call ``fn(*args, **kwargs)`` with *state* (from
    :func:`new_shared_gpu_reading`) as this thread's shared reading (see
    :func:`start_shared_gpu_reading`) and return its result; the thread's
    previous shared reading is restored afterwards. With *state* None, *fn*
    runs under no shared reading."""
    previous = getattr(_shared_reading, "state", None)
    _shared_reading.state = state
    try:
        return fn(*args, **kwargs)
    finally:
        _shared_reading.state = previous


def _list_gpus_with_status(deadline: float, wait_for_inflight: bool = False) -> tuple:
    """The real probe driver behind :func:`list_gpus`, returning ``(gpus, status)``
    where status is one of :data:`GPU_PROBE_OK` / :data:`GPU_PROBE_TIMEOUT` /
    :data:`GPU_PROBE_BUSY` / :data:`GPU_PROBE_INCONCLUSIVE`. Split out so
    ``list_gpus`` can expose the status opt-in without duplicating the thread +
    deadline machinery. ``wait_for_inflight``: see
    :func:`list_gpus` - a patient off-loop caller JOINS a probe already in flight
    (bounded by ``deadline``) rather than short-circuiting on BUSY."""
    global _gpu_last_good, _gpu_probe_inflight, _gpu_probe_done, _gpu_probe_result
    global _probe_deadline_at   # published with the slot for the cold-budget check
    join_done = None
    join_result = None
    with _gpu_probe_lock:
        if _gpu_probe_inflight:
            if wait_for_inflight and _gpu_probe_done is not None:
                # A patient off-loop caller. Rather than pile a second probe on a
                # driver already being probed (or be handed an instant BUSY for a
                # reading that is on its way), JOIN the in-flight probe: wait on ITS
                # completion event, bounded by our own deadline. Both handles are
                # captured HERE, under the same lock that observed the in-flight
                # slot, so a concurrent completion cannot null them between this
                # check and the wait below.
                join_done = _gpu_probe_done
                join_result = _gpu_probe_result
            else:
                # Default: never pile on. Hand back the last-known-good reading so
                # this caller stays free. No fresh reading was taken, so the status
                # is BUSY (not a clean OK); [] is the safe "unknown" answer when
                # nothing has succeeded yet. This instant answer is what keeps the
                # event loop responsive on a permanent wedge.
                served = list(_gpu_last_good) if _gpu_last_good is not None else []
                logger.debug("list_gpus: another GPU probe is still running; "
                             "answering busy with the last reading (%d device(s)) "
                             "instead of starting a second one", len(served))
                return served, GPU_PROBE_BUSY
        else:
            _gpu_probe_inflight = True
            # Published under the SAME lock that claims the in-flight slot (only one
            # probe is ever in flight, so there is only one deadline to describe):
            # the probe body reads it to decide whether it can afford a cold
            # device-global VRAM source without overrunning this deadline. See
            # _apply_device_global_free.
            _probe_deadline_at = time.monotonic() + deadline
            # Captured under the SAME lock that claims the in-flight slot: an
            # unlocked read here could pair this probe with an epoch a concurrent
            # reset has already retired, which is the exact race the epoch exists to
            # close.
            my_epoch = _gpu_probe_epoch
            # Created and PUBLISHED under the lock, atomically with the in-flight
            # slot, so any joiner that sees inflight=True also sees these handles
            # (never a half-published state). Cleared by _run when the probe lands.
            result: dict = {}
            done = threading.Event()
            _gpu_probe_done = done
            _gpu_probe_result = result

    # JOIN path: we did not start a probe; wait on the one already running.
    if join_done is not None:
        if join_done.wait(deadline):
            # The joined probe landed. Its result carries a "value" key iff its
            # thread actually ran to completion; the key is ABSENT only when the
            # starting caller could not spawn the thread and woke joiners via
            # done.set() so they would not hang - that is a BUSY, not a fresh OK.
            if "value" in join_result:
                v = join_result["value"]
                status = (GPU_PROBE_OK if join_result.get("conclusive", True)
                         else GPU_PROBE_INCONCLUSIVE)
                return (list(v) if v is not None else []), status
            with _gpu_probe_lock:
                served = list(_gpu_last_good) if _gpu_last_good is not None else []
            return served, GPU_PROBE_BUSY
        # Our own deadline expired while waiting on the in-flight probe: same
        # outcome as starting one that overran - the driver is stuck, serve
        # last-known-good and report TIMEOUT (never mistaken for "no GPU"). We
        # spawned nothing, so this never piled onto the wedge.
        logger.debug("list_gpus: waited %.1fs on an in-flight GPU probe that did "
                     "not complete; returning last-known GPU info", deadline)
        with _gpu_probe_lock:
            served = list(_gpu_last_good) if _gpu_last_good is not None else []
            return served, GPU_PROBE_TIMEOUT

    # START path: we own the in-flight slot.
    def _run() -> None:
        global _gpu_last_good, _gpu_probe_inflight, _gpu_probe_done, _gpu_probe_result
        global _probe_deadline_at
        value = None
        try:
            value = _list_gpus_probe()
        except Exception as e:   # the probe swallows its own errors; belt-and-braces
            logger.debug("list_gpus: probe raised unexpectedly: %s", e)
        with _gpu_probe_lock:
            # CONCLUSIVENESS (GPU_PROBE_INCONCLUSIVE): an EMPTY value is
            # conclusive unless torch could not be TRUSTED this round -
            # either _isolated_torch_unavailable (the isolated probe itself
            # did not answer in time; never set for an honest "torch
            # answered, zero devices" - see
            # test_a_real_empty_answer_does_NOT_latch) or
            # _torch_gpu_probe_known_doomed() (torch was never even asked,
            # see TestListGpusAmdSingleAdapterFallback). A non-empty reading
            # is conclusive regardless of either - the sm_120 case this
            # isolation exists for is NVIDIA, where nvidia-smi still answers
            # while torch sits out. Read under this same lock (not a
            # separate one) because it is the same global _torch_gpus_isolated_once
            # mutates, and this probe thread is the only writer while it runs.
            conclusive = not (not value and (_isolated_torch_unavailable
                                             or _isolated_torch_unanswered
                                             or (_torch_gpu_probe_known_doomed()
                                                 and _torch_gpu_probe_doomed_reason()
                                                 != "sycl")))
            if _gpu_probe_epoch != my_epoch:
                # A reset retired this probe while it ran: its reading describes a
                # state the owner has explicitly dropped, and the in-flight slot is
                # no longer ours to clear (a later probe may already own it). Drop
                # BOTH writes rather than corrupt the current epoch's state.
                # Surfaced, not silenced; debug is the right altitude because
                # this is a consequence of a reset, not a fault.
                logger.debug("list_gpus: discarding probe result from retired "
                             "epoch %s (current %s)", my_epoch, _gpu_probe_epoch)
            else:
                if value is not None and (value or conclusive):
                    _gpu_last_good = value
                _gpu_probe_inflight = False
                # Unpublish alongside the in-flight slot: a NEW caller must start a
                # fresh probe, not join one that has already landed. A joiner that
                # already captured its local handle is unaffected - it waits on that
                # same `done`, which is set unconditionally just below.
                _gpu_probe_done = None
                _gpu_probe_result = None
                # Cleared with the in-flight slot too: the budget describes
                # THIS probe and nothing else. Leaving it set would hand a later
                # reader an expired deadline, which reads as "no budget left" and
                # would skip a cold source that in fact had all the time in the world.
                _probe_deadline_at = None
        # OUTSIDE the epoch gate and unconditional: a caller still
        # inside its deadline - the starter OR any joiner - is waiting on `done`,
        # and withholding it would make it wait out the full deadline and report a
        # COMPLETED probe as a TIMEOUT, manufacturing the very "no GPU"/inconclusive
        # lie the status contract above exists to prevent.
        result["value"] = value
        result["conclusive"] = conclusive
        done.set()

    try:
        threading.Thread(target=_run, name="localm-gpu-probe", daemon=True).start()
    except Exception as e:
        # Could not spawn the probe thread (e.g. OS thread exhaustion). Reset the
        # in-flight guard so a LATER call can retry (never leave it stuck True with
        # no thread to clear it), surface it at debug, and degrade to the
        # last-known-good reading rather than propagating a 500 to the caller. No
        # fresh reading was taken -> BUSY. Epoch-gated for the same reason as the
        # clear in _run: if a reset retired us, the slot is no longer ours and may
        # already belong to a newer probe we must not clear.
        with _gpu_probe_lock:
            if _gpu_probe_epoch == my_epoch:
                _gpu_probe_inflight = False
                _gpu_probe_done = None
                _gpu_probe_result = None
        # Wake any caller that joined between our publish above and this failure, so
        # it does not wait out its full deadline on a probe that will never run.
        # `result` has no "value" key (the thread never set it), which the join
        # path reads as BUSY - the honest status here.
        done.set()
        logger.debug("list_gpus: could not start probe thread: %s", e)
        served = list(_gpu_last_good) if _gpu_last_good is not None else []
        return served, GPU_PROBE_BUSY
    if done.wait(deadline):
        # Fresh probe finished in time: return ITS result (never a cached one).
        v = result.get("value")
        status = (GPU_PROBE_OK if result.get("conclusive", True)
                 else GPU_PROBE_INCONCLUSIVE)
        return (list(v) if v is not None else []), status
    # Deadline exceeded: the driver call is stuck in native code and cannot be
    # cancelled. Serve the last-known-good value and let the abandoned thread
    # finish (or never); _gpu_probe_inflight stays True until it does, so a wedge
    # spawns no further threads. Surfaced, not silenced. The status is
    # TIMEOUT so a caller does not mistake an inconclusive probe for "no GPU".
    logger.debug("list_gpus: GPU probe exceeded %.1fs deadline (driver call stuck); "
                 "returning last-known GPU info so the caller does not block", deadline)
    with _gpu_probe_lock:
        served = list(_gpu_last_good) if _gpu_last_good is not None else []
        return served, GPU_PROBE_TIMEOUT


# Resolved source-selection state, guarded by _source_selection_lock. This lock is
# a LEAF: it is never held across a call out of this block, and no other lock in
# this module or in gpu_usage is acquired while it is held.
#
# _native_hip_resident: the native_hip_runtime_resident() answer once the glob has
# resolved it, or None while the native lib is unloaded and it is still open.
# _rocm_sdk_present: the find_spec("rocm_sdk") answer, or None before it is taken.
# _native_sycl_resident / _intel_sycl_rt_present: the same two roles as the pair
# above, for native_sycl_runtime_resident() / _intel_sycl_rt_installed().
# _torch_doomed_announced: the last _torch_gpu_probe_known_doomed() answer written
# to the log, or None before anything has been.
_source_selection_lock = threading.Lock()
_native_hip_resident: bool | None = None
_rocm_sdk_present: bool | None = None
_native_sycl_resident: bool | None = None
_intel_sycl_rt_present: bool | None = None
_torch_doomed_announced: bool | None = None


def native_hip_runtime_resident() -> bool:
    """True when llama.cpp's bundled HIP-linked runtime is resident IN THIS
    process on Windows: the native lib has been loaded (``_loader.load_lib``)
    and the resolved runtime ships a HIP ggml backend (same shipped-DLL-set
    authority as :func:`_native_backend_has_vulkan`).

    This is the platform signal for TWO distinct conclusions, each taken by its
    own caller with its own extra narrowing:

    - :func:`_torch_gpu_probe_known_doomed` below: a FRESH ``import torch``
      here collides with the resident HIP DLLs (it adds the torch-absence and
      ``rocm_sdk`` conditions on top).
    - ``gpu_usage.raw_reading_is_process_scoped``: the raw free-VRAM readings
      this process can take are HIP-sourced, and the HIP runtime's reading on
      Windows is the blind one (``ggml_backend_dev_memory`` and torch's
      ``mem_get_info`` are byte-identical and equally blind; see gpu_usage's
      module docstring) - so blindness can be answered truthfully even where
      torch itself cannot be consulted at all (the GGUF worker).

    Fails closed (False) when the check itself errors: both callers treat
    False as "no special handling", today's behavior.

    Once the native lib is loaded, the answer is LATCHED for the life of the
    process (cleared only by :func:`_reset_gpu_probe_cache`), EITHER WAY: a
    resolved True and a resolved False are both kept, so the directory glob and
    the ``runtime_binary_dir()`` resolution behind it run at most once per
    process rather than on every call. The latch relies on this INVARIANT: a
    native lib that has been loaded is never unloaded and the DLL set it shipped
    with does not change, so neither answer can flip once the glob has read it.

    The answer is NOT latched while the lib is unloaded, because it can still
    load later. That path returns False on the ``native_lib_loaded()`` check
    alone and never reaches the glob, so re-deriving it is cheap.

    While the answer is latched it no longer re-resolves
    ``runtime_binary_dir()``, so it can no longer drift from the dir the
    resident lib actually loaded from."""
    global _native_hip_resident
    import sys
    if sys.platform != "win32":
        return False
    with _source_selection_lock:
        if _native_hip_resident is not None:
            return _native_hip_resident
    try:
        from localm.inference.backends.llamacpp import _loader
        if not _loader.native_lib_loaded():
            return False
        d = _loader.runtime_binary_dir()
        resident = d is not None and any(
            "hip" in p.name.lower() for p in d.glob(_loader._ggml_glob()))
    except Exception as e:
        logger.debug("native-HIP-resident check failed (%s); answering False",
                     type(e).__name__)
        return False
    with _source_selection_lock:
        _native_hip_resident = resident
    return resident


def _rocm_sdk_installed() -> bool:
    """Whether ``rocm_sdk`` is importable, resolved once per process.

    The answer is latched (cleared only by :func:`_reset_gpu_probe_cache`) so the
    ``sys.path`` walk ``find_spec`` performs runs at most once, rather than on
    every GPU probe. Latching relies on this INVARIANT: a package is not
    installed or removed part-way through a process."""
    global _rocm_sdk_present
    with _source_selection_lock:
        if _rocm_sdk_present is not None:
            return _rocm_sdk_present
    import importlib.util
    present = importlib.util.find_spec("rocm_sdk") is not None
    with _source_selection_lock:
        _rocm_sdk_present = present
    return present


def native_sycl_runtime_resident() -> bool:
    """True when llama.cpp's bundled SYCL-linked runtime is resident IN THIS
    process on Windows: the native lib has been loaded (``_loader.load_lib``)
    and the resolved runtime ships a SYCL ggml backend (same shipped-DLL-set
    authority as :func:`_native_backend_has_sycl`).

    Consumed by :func:`_torch_gpu_probe_known_doomed`, which combines this
    with :func:`_intel_sycl_rt_installed` - see that function's docstring for
    how the two are combined and how confident that combination actually is.

    Fails closed (False) when the check itself errors.

    Latched for the life of the process once resolved (cleared only by
    :func:`_reset_gpu_probe_cache`), on the same invariant as
    :func:`native_hip_runtime_resident`: a loaded native lib is never
    unloaded and its shipped DLL set does not change."""
    global _native_sycl_resident
    import sys
    if sys.platform != "win32":
        return False
    with _source_selection_lock:
        if _native_sycl_resident is not None:
            return _native_sycl_resident
    try:
        from localm.inference.backends.llamacpp import _loader
        if not _loader.native_lib_loaded():
            return False
        d = _loader.runtime_binary_dir()
        resident = d is not None and any(
            "sycl" in p.name.lower() for p in d.glob(_loader._ggml_glob()))
    except Exception as e:
        logger.debug("native-SYCL-resident check failed (%s); answering False",
                     type(e).__name__)
        return False
    with _source_selection_lock:
        _native_sycl_resident = resident
    return resident


def _intel_sycl_rt_installed() -> bool:
    """Whether the ``intel-sycl-rt`` distribution (Intel's oneAPI DPC++/SYCL
    compiler runtime, a real pip-installable package torch's ``+xpu`` wheels
    depend on) is installed, resolved once per process (cleared only by
    :func:`_reset_gpu_probe_cache`).

    Checked via ``importlib.metadata`` rather than ``importlib.util.find_spec``
    (:func:`_rocm_sdk_installed`'s approach): unlike ``rocm_sdk``, nothing
    confirms ``intel-sycl-rt`` exposes an importable Python module rather than
    being a redistributed-binaries-only package, and a distribution-metadata
    lookup is the check that works regardless of which shape it has."""
    global _intel_sycl_rt_present
    with _source_selection_lock:
        if _intel_sycl_rt_present is not None:
            return _intel_sycl_rt_present
    import importlib.metadata
    try:
        importlib.metadata.distribution("intel-sycl-rt")
        present = True
    except importlib.metadata.PackageNotFoundError:
        present = False
    with _source_selection_lock:
        _intel_sycl_rt_present = present
    return present


def _announce_torch_doomed(doomed: bool) -> bool:
    """Record *doomed* as the current torch-consultability answer, and return
    whether it CHANGED what was last announced.

    True means the caller should write its log line: either nothing has been
    announced yet, or the answer has flipped since it was. False means this
    answer is a repeat and the line would say what the log already says.

    A flip in either direction re-arms the announcement, so a decision that
    becomes doomed for a fresh reason is never hidden by an earlier one."""
    global _torch_doomed_announced
    with _source_selection_lock:
        changed = _torch_doomed_announced != doomed
        _torch_doomed_announced = doomed
    return changed


def _torch_gpu_probe_known_doomed() -> bool:
    """True when :func:`_torch_gpu_probe_doomed_reason` names a combination."""
    return _torch_gpu_probe_doomed_reason() is not None


def _torch_gpu_probe_doomed_reason() -> str | None:
    """``"hip"`` or ``"sycl"`` when :func:`_list_gpus_probe`'s ``import torch`` attempt below is
    KNOWN, ahead of time, to fail in this exact process state - so the probe
    skips it at the root instead of triggering the failure and catching the
    aftermath.

    THE DOOMED COMBINATION (root-caused live, and documented with the same
    skip in ``_loader.native_lib_loaded`` / ``_sizing._free_total_vram_bytes``):
    on Windows, once llama.cpp's bundled HIP-linked runtime has been loaded
    into this process (anything that reaches ``_loader.load_lib()`` -
    ``compute_devices()`` / ``has_max_devices()``, a worker, a mixed test
    run), its bundled ROCm/HIP DLLs are resident under the same names a
    ROCm-for-Windows torch resolves during import via its ``rocm_sdk``
    preload. The OS loader hands torch the already-resident, ABI-incompatible
    copies and the import fails with STATUS_ENTRYPOINT_NOT_FOUND (0xc0000139).
    The failure is caught below and the probe degrades to nvidia-smi, but each
    attempt prints a "Windows fatal exception" faulthandler trace to stderr,
    and Python evicts the faulted module from ``sys.modules`` - and list_gpus
    re-probes on every call (see the no-TTL note above), so the doomed import
    re-runs and re-traces for the rest of the process's life. A concurrent
    second import can even take the process down outright
    (``gpu_usage.raw_reading_is_process_scoped``); never starting the doomed
    import removes that trigger as well.

    NARROWER THAN _sizing's blanket ``native_lib_loaded()`` skip: _sizing can
    skip torch outright because its fallback, ``gpu_memory_isolated()``,
    answers exactly as well.
    THIS probe's fallback is nvidia-smi, which cannot see AMD devices, so a
    blanket skip would trade away real, working torch enumeration on every
    setup where torch and a resident native runtime coexist. Each condition
    below narrows the skip to the PROVEN-doomed combination - where the torch
    attempt fails every time, so skipping provably loses nothing - and any
    setup outside it keeps today's behavior, torch attempt included:

    - torch not already resident in ``sys.modules``: a resident torch was
      imported successfully (before the runtime loaded, or on a setup where
      the two coexist) and importing it again is a free cache hit - no
      preload runs, nothing can fault, and its working enumeration is kept.
    - :func:`native_hip_runtime_resident` (Windows + the native lib loaded +
      the resolved runtime ships a HIP ggml backend): the conflict is Windows
      OS-loader same-name resolution against resident HIP DLLs. Nothing
      resident yet means no conflict - a fresh process (the common probe
      context) keeps its torch enumeration - and a vulkan/cpu/cuda build
      leaves no HIP DLLs resident for torch's preload to collide with. If
      the shipped-DLL-set authority ever proves wrong for some exotic build,
      the cost is today's pre-guard noise, never a lost probe.
    - ``rocm_sdk`` is importable: the failing preload belongs to the
      ROCm-for-Windows torch; a CPU/CUDA torch (or no torch at all) never
      runs it. Importability is necessary, not sufficient (the rocm-sdk
      wheels also serve the HIP llama build itself), but firing with a
      non-ROCm torch loses nothing material: a CPU torch enumerates no
      CUDA devices, and a CUDA torch's NVIDIA devices are exactly what the
      nvidia-smi fallback reports anyway.

    A SECOND, LESS CERTAIN COMBINATION (:func:`native_sycl_runtime_resident`
    + :func:`_intel_sycl_rt_installed`): the bundled Windows SYCL llama.cpp
    build ships Intel's own oneAPI DPC++/SYCL runtime DLLs (sycl8.dll, the
    oneMKL/oneTBB/Unified-Runtime libraries), and a torch ``+xpu`` install
    pulls in the same runtime family under the same DLL names - across
    ``intel-sycl-rt`` and ten sibling oneAPI packages (``mkl``,
    ``onemkl-sycl-blas``, ``tbb``, ``intel-openmp``, ``tcmlib``, ``umf``,
    ``intel-cmplr-lib-rt``/``-ur`` among them) that a real ``+xpu`` wheel's
    own metadata names as direct dependencies. 16 of the bundle's 18
    DLL/EXE basenames match, each independently downloaded and
    sha256-verified against its package's own published digest. Torch's own
    ``_load_dll_libraries`` (``torch/__init__.py``, read directly from the
    matching release tag) separately confirms it adds
    ``sys.exec_prefix/Library/bin`` - exactly where those packages
    install - to the process DLL search path before loading its own bundled
    DLLs: the same class of mechanism as the proven HIP case.
    ``_intel_sycl_rt_installed`` checks only ``intel-sycl-rt`` (which alone
    ships just one of the 16 matched names, ``sycl8.dll``) because it is a
    confirmed unconditional direct dependency of every ``+xpu`` build, so it
    stands in reliably for the whole set without needing to be the package
    that ships the overlap itself.
    UNLIKE THE HIP COMBINATION ABOVE, THIS ONE HAS NOT BEEN ROOT-CAUSED ON
    REAL HARDWARE: no Intel GPU was available to reproduce an actual
    collision, and no PE import table was inspected to confirm torch's own
    compiled code references any of these DLLs by name - the basename
    overlap and the directory-visibility mechanism are both confirmed real;
    the collision itself is not. It is still wired in because the cost of
    being wrong is asymmetric and small: this probe enumerates only
    torch.cuda devices (the HF backend separately enumerates torch.xpu, in
    ``backends/_hf_worker.py``), and :func:`_list_gpus_probe` treats this
    skip as torch answering no CUDA device (no AMD single-adapter fallback,
    a conclusive empty answer), so skipping the torch.cuda attempt here
    changes nothing this probe returns, while catching it if the collision
    is real avoids the HIP case's exact symptoms (a crash-prone import, a
    repeating stderr trace).

    Fails OPEN: if either detector pair errors, the probe proceeds with its
    normal torch attempt (which catches its own failures) - detection must
    never break the working path. The skip is surfaced at debug level, not
    silenced, the first time it is decided and again whenever the decision
    changes; an unchanged repeat is not re-logged, and the logged reason
    names which of the two combinations actually fired.

    Every input that costs anything to evaluate - both resident-runtime
    globs, the ``rocm_sdk`` ``sys.path`` walk, the ``intel-sycl-rt``
    distribution lookup - is resolved once per process, so a caller polling
    this on every GPU probe re-runs none of them. Only the ``sys.modules``
    membership test is re-evaluated, which is what lets the answer still
    flip when torch becomes resident. None when neither combination applies."""
    import sys
    if "torch" in sys.modules:
        # A resident torch (imported for real before the runtime loaded, or a
        # test's injected stand-in) makes `import torch` a plain cache hit: no
        # preload runs, so neither conflict can occur and the working
        # enumeration must be kept. On either doomed combo torch can never BE
        # resident - the faulted module is evicted on every attempt - so this
        # never defuses the real guard.
        _announce_torch_doomed(False)
        return None
    doomed_reason: str | None = None
    try:
        if native_hip_runtime_resident() and _rocm_sdk_installed():
            doomed_reason = "hip"
        elif native_sycl_runtime_resident() and _intel_sycl_rt_installed():
            doomed_reason = "sycl"
    except Exception as e:
        logger.debug("list_gpus: torch-conflict detector failed (%s); "
                     "proceeding with the normal torch attempt", type(e).__name__)
        _announce_torch_doomed(False)
        return None
    if doomed_reason is None:
        _announce_torch_doomed(False)
        return None
    if not _announce_torch_doomed(True):
        return doomed_reason
    if doomed_reason == "hip":
        logger.debug(
            "list_gpus: skipping the torch GPU probe: the bundled HIP llama.cpp "
            "runtime is already loaded in this process and a ROCm (rocm_sdk) torch "
            "is installed, so `import torch` here is a known-doomed DLL-identity "
            "conflict (STATUS_ENTRYPOINT_NOT_FOUND; see "
            "_torch_gpu_probe_known_doomed's docstring); using the non-torch sources")
    else:
        logger.debug(
            "list_gpus: skipping the torch GPU probe: the bundled SYCL llama.cpp "
            "runtime is already loaded in this process and intel-sycl-rt (the "
            "pip-installed Intel oneAPI SYCL runtime torch's +xpu wheels depend on) "
            "is installed, so `import torch` here may hit the same class of "
            "DLL-identity conflict as the proven HIP case - unconfirmed on real "
            "Intel hardware; see _torch_gpu_probe_known_doomed's docstring); using "
            "the non-torch sources")
    return doomed_reason


# How long the out-of-process torch enumeration may take before it is abandoned
# and the probe falls through to nvidia-smi.
#
# Must fit INSIDE _GPU_PROBE_DEADLINE together with the nvidia-smi fallback's own
# timeout, and must sit above a legitimate cold driver init.
_ISOLATED_TORCH_PROBE_TIMEOUT = 10.0

# Bound on the pipe drain attempted after killing a wedged isolated-torch-probe
# child. See _torch_gpus_isolated: subprocess.run's own post-kill drain on
# Windows has no timeout of its own and can block forever, so this module
# calls Popen.communicate() directly instead and bounds BOTH attempts itself.
# Kept well under _ISOLATED_TORCH_PROBE_TIMEOUT so the two together still fit
# inside _GPU_PROBE_DEADLINE.
_ISOLATED_TORCH_DRAIN_TIMEOUT = 3.0

# True from the moment the out-of-process torch enumeration times out until a later
# child answers. The child is asked again after the retry wait below. Read/written
# under _gpu_probe_lock, cleared by _reset_gpu_probe_cache. This is not a reading
# cache (see the no-TTL note above): what is remembered is "torch did not answer in
# time", never a VRAM number, so nothing stale can reach switch_engine's eviction
# loop.
_isolated_torch_unavailable = False

# Latched once the isolated probe has been reported BROKEN. Unlike
# _isolated_torch_unavailable, which disables a capability, this only suppresses a
# repeated log line: broken isolation keeps retrying (it still enumerates,
# in-process), so the warning would otherwise repeat on every probe.
_isolated_torch_broken_warned = False

# True for the probe round in which the isolated probe could not answer AND the
# in-process fallback was refused (:func:`_in_process_torch_import_can_freeze`).
# Cleared at the start of every probe round and by _reset_gpu_probe_cache. It never
# skips the next round's isolated attempt by itself; the retry wait below does.
# Read/written under _gpu_probe_lock.
_isolated_torch_unanswered = False

# Wait before the isolated probe child is spawned again after it could not
# answer (spawn failure, nothing printed, unusable reply, timeout): the first
# wait, and the cap it doubles up to. A round inside the wait takes the same path
# as a round whose child failed. Cleared by an answer and by
# _reset_gpu_probe_cache. Read/written under _gpu_probe_lock.
_ISOLATED_TORCH_RETRY_FIRST = 30.0
_ISOLATED_TORCH_RETRY_MAX = 600.0
_isolated_torch_retry_wait = 0.0
_isolated_torch_retry_at = 0.0

# Timeouts in a row after which the child is not asked again in this process, so
# at most this many children can stay stuck in a driver call. Cleared by an answer
# and by _reset_gpu_probe_cache. Read/written under _gpu_probe_lock.
_ISOLATED_TORCH_TIMEOUTS_MAX = 8
_isolated_torch_timeouts = 0

# A child that exited printing nothing is asked once more in the same round: the
# pause before it, and the least time left of _ISOLATED_TORCH_PROBE_TIMEOUT it needs.
# Both attempts together stay inside _ISOLATED_TORCH_PROBE_TIMEOUT.
_ISOLATED_TORCH_REASK_PAUSE = 0.5
_ISOLATED_TORCH_REASK_MIN_LEFT = 2.0

# Out-of-process torch probes running now, and how many holders of
# torch_probes_held() are active (no new probe is spawned while it is above 0).
_torch_probe_procs: set = set()
_torch_probe_holds = 0


def torch_probes_running() -> int:
    """How many out-of-process torch probe children are running now."""
    with _gpu_probe_lock:
        return sum(1 for p in _torch_probe_procs if p.poll() is None)


class torch_probes_held:
    """Context manager: while active, :func:`list_gpus` spawns no
    out-of-process torch probe (it answers as in a round whose probe could not
    answer), so no process of this install loads PyTorch's native libraries
    for it. On entry it waits up to *wait* seconds for the probes already
    running to exit. Nests."""

    def __init__(self, wait: float = 10.0):
        self.wait = wait

    def __enter__(self):
        global _torch_probe_holds
        with _gpu_probe_lock:
            _torch_probe_holds += 1
        deadline = time.monotonic() + max(0.0, self.wait)
        while torch_probes_running() and time.monotonic() < deadline:
            time.sleep(0.05)
        return self

    def __exit__(self, *exc):
        global _torch_probe_holds
        with _gpu_probe_lock:
            _torch_probe_holds = max(0, _torch_probe_holds - 1)
        return False


def _in_process_torch_import_can_freeze() -> bool:
    """True where a cold ``import torch`` in this process can hold the OS loader
    lock for tens of seconds and freeze every thread (Windows; see
    :mod:`localm._torch_gpu_probe`), so a failed isolated probe must not be
    retried by importing here."""
    import sys
    return sys.platform == "win32"


def isolated_torch_unavailable() -> bool:
    """True from the moment the isolated probe timed out, in a child process,
    until a later child answers (see :func:`_torch_gpus_isolated_once`, which
    sets and clears the latch this reads).

    Public because the conclusion is not this module's alone to act on. The
    latch's own contract - "retrying this import IN-PROCESS would reproduce the
    multi-minute startup hang the isolation exists to prevent, so this one must
    never fall back that way" - binds every OTHER caller that was about to
    ``import torch`` on a hot path too, and until this reader existed the only
    way to honour it was to be inside this module.

    Specifically it binds ``_sizing.VramSizingMixin._free_total_vram_bytes``,
    which sits on the model-LOAD path: an unbounded ``import torch`` there, on a
    box where torch just did not answer in time, can wedge the whole load.

    False means "no timeout standing", NOT "torch works" - the probe may
    simply never have run. It is a reason to SKIP an attempt, never evidence
    that an attempt will succeed, so a caller still needs its own bound.
    """
    with _gpu_probe_lock:
        return _isolated_torch_unavailable


# The child probe's stderr routinely starts with a long virtualenv install-path
# prefix from Python's own warnings.warn() formatting
# (``<path>:<line>: <Category>: <message>``), which on its own can exceed a
# short cap and leave the actionable message body (e.g. "The following list of
# GPU architectures compatible with this version of PyTorch...") cut off. The
# cap is generous rather than a truncation from a fixed front or back: this
# stderr can carry either a warnings.warn() message (the point comes AFTER the
# file:line: Category: prefix) or an uncaught exception's traceback (the point
# is the LAST line), so a truncation direction that helps one shape guts the
# other. Any truncation beyond this limit is marked, never silent.
_CHILD_STDERR_LOG_CAP = 2000


def _capped_stderr(text: str, limit: int = _CHILD_STDERR_LOG_CAP) -> str:
    """*text* (child-probe stderr), capped to *limit* chars for a log line.
    Marks the cut explicitly when it actually truncates - a silently cut
    diagnostic is the same rule-5 shape as swallowing it outright."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated, {len(text) - limit} more chars]"


# Distinct child-stderr texts already reported this process, and whether the cap
# below has been announced. Guarded by _gpu_probe_lock (probes can overlap).
_CHILD_STDERR_SEEN_CAP = 8
_child_stderr_seen: set[str] = set()
_child_stderr_cap_reported = False


def _child_stderr_once(err: str) -> str | None:
    """The child's stderr, capped, the FIRST time this exact text is seen this
    process. ``None`` once it is a repeat, so the caller can leave it out.

    LATCHED because ``list_gpus`` re-probes on every call (no TTL, so the live
    "free" reading is never stale) and the GUI's VRAM meter polls it roughly
    every 2.5s, so on a box where the probe keeps failing an unconditional relay
    of the child's whole stderr blob writes it about 24 times a minute for the
    life of the server - the same log flood the
    ``_isolated_torch_broken_warned`` latch further down prevents.

    KEYED ON THE TEXT rather than a plain once-only bool like that neighbour:
    that latch guards a FIXED sentence, while here the message IS the
    diagnostic and a second, DIFFERENT failure carries real information. Keying
    on the text kills the repeat and keeps the change.

    The cap bounds a pathological case (stderr that varies every probe, e.g. one
    carrying a timestamp or an address) rather than a realistic one - a genuinely
    broken box repeats one text. Reaching it is announced rather than silently
    going blind.
    """
    global _child_stderr_cap_reported
    if not err:
        return None
    capped = _capped_stderr(err)
    with _gpu_probe_lock:
        if capped in _child_stderr_seen:
            return None
        if len(_child_stderr_seen) >= _CHILD_STDERR_SEEN_CAP:
            if _child_stderr_cap_reported:
                return None
            _child_stderr_cap_reported = True
            return (f"[{_CHILD_STDERR_SEEN_CAP} distinct probe failures already "
                    "logged this process; further distinct causes suppressed]")
        _child_stderr_seen.add(capped)
    return capped


class _IsolatedTorchWedged(Exception):
    """The out-of-process torch probe ran but did not finish in time: torch is
    wedging on this box (the sm_120 case) or is slow right now. Distinct from the
    child mechanism being broken, and the distinction decides the fallback:
    retrying this import IN-PROCESS can reproduce the multi-minute startup hang
    the isolation exists to prevent, so this one must never fall back that way."""


class _TorchProbeChildDied(Exception):
    """The out-of-process torch probe exited without printing a line."""


def _torch_is_resident() -> bool:
    """True when torch is ALREADY imported in this process, so enumerating here
    is a free ``sys.modules`` cache hit that takes no OS loader lock.

    False while another thread is still importing it: a module sits in
    ``sys.modules`` before its body has finished running, and touching it in
    that window blocks on the per-module import lock for the rest of that
    import (see :func:`localm.gpu_usage.torch_fully_imported`)."""
    from localm.gpu_usage import torch_fully_imported
    return torch_fully_imported()


def _torch_gpus_resident() -> list:
    """torch's device list, read IN THIS PROCESS. Only safe to call when
    :func:`_torch_is_resident` - see :mod:`localm._torch_gpu_probe` for why a
    COLD import here freezes every thread in the process. Same entry shape as
    :func:`localm._torch_gpu_probe._enumerate`."""
    import torch
    from localm._torch_gpu_probe import devices
    out = devices(torch, _may_open())
    _say_opened(out, f"this process ({os.getpid()})")
    return out


def _may_open() -> Optional[dict]:
    """The NVIDIA cards that may be opened to ask for their free memory, for ``nvidia_look.may_be_opened``: the
    chosen ones by their number, with the UUID kept of the card where the choice follows the card. None for each:
    nothing is chosen, or this process sees only its own cards. Empty where the numbers of the settings are not
    CUDA's."""
    from localm import card_use, gpu_choice
    from localm.config import load_config
    cfg = load_config()
    chosen = cfg.get("gpu_split_indices") or [i for i in [cfg.get("main_gpu_index")] if i is not None]
    if card_use.entered() or not chosen:
        return None
    if _native_gpu_index_space_is_opaque():
        return {}
    ids = {} if cfg.get("gpu_choice_follows") == "number" else gpu_choice._state(cfg).get("ids", {})
    kept = {i: str(ids.get(str(i))) for i in chosen if type(i) is int}
    return {i: card if card.startswith("GPU-") else None for i, card in kept.items()}


# The cards of the last reading of each kind of process that opened any, for :func:`_say_opened`.
_opened_said: dict = {}


def _say_opened(devices: list, process: str) -> None:
    """Log which NVIDIA cards *process* opened to list *devices*, and take that mark off them: at INFO, and at DEBUG
    while each reading of that kind of process opens the same cards."""
    cards = [d for d in devices if d.pop("opened", False)]
    kind, numbers = process.partition(" (")[0], tuple(d["index"] for d in cards)
    before = _opened_said.get(kind, ())
    _opened_said[kind] = numbers
    if not cards:
        return
    (logger.debug if numbers == before else logger.info)(
        "opened for their free memory, because neither the NVIDIA driver nor nvidia-smi told it: %s; by %s",
        card_names(cards), process)


def _torch_gpus_isolated() -> Optional[list]:
    """torch's device list read from a CHILD process, for the case where torch
    is not yet resident and importing it HERE would take the Windows OS loader
    lock and block thread creation process-wide, stalling the event loop (full
    mechanism in :mod:`localm._torch_gpu_probe`).

    Returns the device list (possibly ``[]``: with exit 0 torch sees no CUDA/HIP
    device, and with exit 1 torch failed, noted through
    :func:`_note_torch_round_unanswered`), or ``None`` when the child COULD NOT
    ANSWER at all - spawn failure, an unusable reply, or a child that exited
    printing nothing and then did not answer when asked again. Raises
    :class:`_IsolatedTorchWedged` when the first child runs out the whole timeout.
    The caller falls through to nvidia-smi on all of these, so a box
    where torch simply has no device is not mistaken for one where torch
    cannot be asked - "nothing there" and "could not look" never collapse into
    one silent path. The child inherits this process's
    environment, so ``CUDA_VISIBLE_DEVICES`` selects and orders devices
    identically and the TORCH index space :func:`list_gpus` promises is
    preserved.

    A child that exited printing nothing is asked once more, after
    ``_ISOLATED_TORCH_REASK_PAUSE`` seconds, with what is left of
    ``_ISOLATED_TORCH_PROBE_TIMEOUT``; with less than
    ``_ISOLATED_TORCH_REASK_MIN_LEFT`` seconds left the answer is ``None``.
    See test_a_child_killed_from_outside_is_asked_again."""
    started = time.monotonic()
    try:
        return _ask_torch_probe_child(_ISOLATED_TORCH_PROBE_TIMEOUT)
    except _TorchProbeChildDied:
        pass
    time.sleep(_ISOLATED_TORCH_REASK_PAUSE)
    left = _ISOLATED_TORCH_PROBE_TIMEOUT - (time.monotonic() - started)
    if left < _ISOLATED_TORCH_REASK_MIN_LEFT:
        logger.debug("list_gpus: %.1fs left of the isolated probe's time; not "
                     "asking the child again this round", left)
        return None
    try:
        return _ask_torch_probe_child(left)
    except (_TorchProbeChildDied, _IsolatedTorchWedged):
        return None


def _may_open_argument() -> tuple:
    """:func:`_may_open` for the torch probe child."""
    from localm.nvidia_look import as_text
    allowed = _may_open()
    return () if allowed is None else (f"--may-open={as_text(allowed)}",)


def _ask_torch_probe_child(timeout: float) -> Optional[list]:
    """One run of the :mod:`localm._torch_gpu_probe` child, waited on for
    *timeout* seconds. Returns the device list, or ``None`` on a spawn failure or
    an unusable reply. Raises :class:`_TorchProbeChildDied` when it exited
    printing nothing and :class:`_IsolatedTorchWedged` when it did not finish in
    time.

    Spawned via ``interpreter_for_localm_children()``, NOT bare
    ``sys.executable``: inside a Windows multiprocessing-spawn worker the latter
    is the BASE interpreter, whose children get no venv context and so cannot
    import torch or localm at all (the same trap documented on
    ``_loader._spawn_probe_daemon``). Started with no console window on Windows.

    Spawns nothing and returns ``None`` while :class:`torch_probes_held` is
    active. How long the child took is logged at debug level, whatever it
    answered."""
    import subprocess
    from localm import comgr_temp, selfcmd
    from localm._mp_spawn import interpreter_for_localm_children
    comgr_temp.watch()
    started = time.monotonic()
    try:
        may_open = _may_open_argument()
        with _gpu_probe_lock:
            if _torch_probe_holds > 0:
                return None
            proc = subprocess.Popen(
                selfcmd.module_argv("localm._torch_gpu_probe", *may_open,
                                    python=interpreter_for_localm_children(), flags=("-u",)),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _torch_probe_procs.add(proc)
    except Exception as e:
        logger.debug("list_gpus: could not spawn the out-of-process torch probe "
                     "(%s); falling through to nvidia-smi", type(e).__name__)
        return None
    outcome = "raised"
    try:
        devices = _read_torch_probe(proc, timeout)
        outcome = ("an unusable reply" if devices is None
                   else f"{len(devices)} device(s)")
        return devices
    except _IsolatedTorchWedged:
        outcome = "no answer in time"
        raise
    except _TorchProbeChildDied:
        outcome = "nothing printed"
        raise
    finally:
        with _gpu_probe_lock:
            _torch_probe_procs.discard(proc)
        logger.debug("list_gpus: torch probe child (pid %s, rc=%s) took %.2fs: %s",
                     getattr(proc, "pid", None), getattr(proc, "returncode", None),
                     time.monotonic() - started, outcome)


def _read_torch_probe(proc, timeout: float) -> list | None:
    """The reply of the torch probe child *proc*, waited on for *timeout* seconds,
    as :func:`_ask_torch_probe_child` returns it."""
    import json
    import subprocess
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Surfaced, not silenced: this is the wedged-driver case, and a silent
        # [] here is indistinguishable from "this box has no GPU".
        proc.kill()
        try:
            # subprocess.run's own Windows kill-path calls communicate() a
            # SECOND time with NO timeout of its own to drain the pipes
            # (verified directly against CPython's subprocess.run source: the
            # comment there reads "communicate() _after_ kill() is required
            # to collect that"). If this probe's child left a grandchild
            # alive holding the inherited pipe handle, that drain never sees
            # EOF and blocks forever - which would wedge the shared
            # single-flight probe lock (_gpu_probe_inflight) permanently for
            # the rest of the process's life, well past this function
            # returning. Bound the drain ourselves so a killed-but-not-fully-
            # reaped child cannot do that; give up on its output rather than
            # risk an unbounded wait.
            stdout, stderr = proc.communicate(timeout=_ISOLATED_TORCH_DRAIN_TIMEOUT)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        logger.debug("list_gpus: out-of-process torch probe did not answer "
                     "within %.1fs; falling through to nvidia-smi", timeout)
        raise _IsolatedTorchWedged() from None
    except Exception as e:
        proc.kill()
        logger.debug("list_gpus: could not spawn the out-of-process torch probe "
                     "(%s); falling through to nvidia-smi", type(e).__name__)
        return None
    err = (stderr or "").strip()
    raw = (stdout or "").strip()
    if not raw:
        # The child ALWAYS prints one line, "[]" included on its own failure path,
        # so empty stdout means it died before printing (killed, hard crash, a
        # native fault taking the process down). That is COULD NOT ASK, not
        # "torch sees no device" - collapsing the two would report "no GPU" on a
        # box whose GPU torch can see perfectly well.
        said = _child_stderr_once(err)
        logger.debug("list_gpus: out-of-process torch probe printed nothing "
                     "(rc=%s)%s; treating as unavailable, not as 'no device'",
                     proc.returncode, f"; child said: {said}" if said else "")
        raise _TorchProbeChildDied()
    try:
        devices = json.loads(raw)
        if not isinstance(devices, list) or not all(
                isinstance(d, dict) and isinstance(d.get("index"), int)
                and isinstance(d.get("total"), int)
                and isinstance(d.get("free", 0), int)
                for d in devices):
            raise ValueError("torch probe reply has the wrong shape")
        _say_opened(devices, f"the PyTorch probe ({getattr(proc, 'pid', None)})")
    except Exception as e:
        said = _child_stderr_once(err)
        logger.debug("list_gpus: out-of-process torch probe reply unusable "
                     "(%s)%s; falling through to nvidia-smi", e,
                     f"; child said: {said}" if said else "")
        return None
    if proc.returncode:
        _note_torch_round_unanswered()
    if err:
        # The child prints its own failure cause here before answering [], so it
        # must not die with the discarded stream. Latched: this line carries
        # NOTHING but the stderr, so once it is a repeat there is nothing left
        # worth writing.
        said = _child_stderr_once(err)
        if said:
            logger.debug("list_gpus: out-of-process torch probe reported: %s", said)
    return devices


def _torch_gpus_isolated_once() -> list:
    """:func:`_torch_gpus_isolated`, spawned again only after a wait once it
    could not answer. Returns the device list, or ``[]`` so the caller falls
    through to nvidia-smi.

    The latch is what keeps a wedged torch from costing the FULL timeout on every
    single probe: `list_gpus` re-probes on every call (no TTL, see above), so
    without this a wedged torch pays the full timeout on every probe and never
    reaches the fallback inside the caller's deadline.

    TWO FAILURES THAT LOOK ALIKE AND MUST NOT BE TREATED ALIKE:

    - TORCH DID NOT FINISH IN TIME (timeout). Latch, and never retry in-process -
      that import is precisely the multi-minute hang this whole change exists to
      remove. The child itself is asked again after the wait below; an answer
      clears the latch. See test_a_slow_first_import_answers_on_a_later_round.
    - ISOLATION IS BROKEN (cannot spawn, unusable reply). We learned nothing
      about torch. Falling through to nvidia-smi would SILENTLY LOSE real GPU
      enumeration on any box nvidia-smi cannot see - every AMD and Intel box -
      turning "we could not look" into a confident "no GPU". Off Windows, degrade
      to the IN-PROCESS import and say plainly at WARNING that the isolation was
      lost. On Windows
      (:func:`_in_process_torch_import_can_freeze`) that import can freeze the
      server and a child that keeps dying printing nothing may mean torch's import
      itself faults, so return ``[]`` without importing, say so at WARNING, and
      set ``_isolated_torch_unanswered`` for the round: the empty reading is then
      reported inconclusive and the AMD registry fallback in
      :func:`_list_gpus_probe` runs. A safety net for a genuine runtime failure,
      not the design.

    While latched, this returns [] and the probe falls through to
    nvidia-smi. On a box where nvidia-smi ALSO cannot answer - an AMD or Intel
    card whose torch wedges - an empty reading is "could not determine", not
    "genuinely no GPU", and that distinction is propagated from this same latch:
    :func:`_list_gpus_with_status` reads
    ``_isolated_torch_unavailable`` once this call returns, and reports
    :data:`GPU_PROBE_INCONCLUSIVE` instead of :data:`GPU_PROBE_OK` exactly when
    the reading came back empty AND this latch is set - never for a non-empty
    reading (nvidia-smi finding real hardware, e.g. the sm_120 case this
    isolation exists for, is conclusive regardless of the latch).

    This function's OWN return type is a bare ``list``, never ``None``: every
    caller of :func:`_list_gpus_probe`, and every double that monkeypatches it,
    relies on that contract. The status channel is a separate, additive path
    through module state, not a change to this function's signature.

    OUT OF SCOPE: :func:`_torch_gpu_probe_known_doomed` skips the torch attempt
    ENTIRELY on its narrower doomed combination (Windows + resident HIP runtime
    + rocm_sdk torch) without touching this latch, so that skip is not detected
    as inconclusive here either. Closing it would need :func:`_list_gpus_probe`
    itself to track conclusiveness across every source it tries, not just this
    one.

    After a round in which the child could not answer it is not spawned again
    until ``_isolated_torch_retry_at``: the wait starts at
    ``_ISOLATED_TORCH_RETRY_FIRST`` seconds and doubles per further failure up to
    ``_ISOLATED_TORCH_RETRY_MAX``. A round inside the wait is handled exactly as
    a round whose child could not answer. Any answer from the child clears the
    wait; while latched, a ``[]`` from a child that exited non-zero is not an
    answer. After ``_ISOLATED_TORCH_TIMEOUTS_MAX`` timeouts in a row the child is
    not spawned again in this process.

    An answer from a child that exited 0 becomes the kept device list
    (:func:`_kept_torch_gpus`); an empty answer drops it."""
    global _isolated_torch_unavailable, _isolated_torch_timeouts
    global _isolated_torch_unanswered
    global _isolated_torch_retry_wait, _isolated_torch_retry_at
    with _gpu_probe_lock:
        waiting = time.monotonic() < _isolated_torch_retry_at
        if _isolated_torch_unavailable and waiting:
            return []
        held = _torch_probe_holds > 0
    if held:
        logger.debug("list_gpus: torch probes are held (an update step needs "
                     "PyTorch's libraries free); not spawning one")
        with _gpu_probe_lock:
            _isolated_torch_unanswered = True
        return []
    try:
        if waiting:
            logger.debug("list_gpus: isolated probe failed recently; not "
                         "spawning it again before the retry wait ends")
            devices = None
        else:
            devices = _torch_gpus_isolated()
            with _gpu_probe_lock:
                if devices is None or (_isolated_torch_unavailable
                                       and _torch_round_unanswered):
                    _isolated_torch_retry_wait = min(
                        _ISOLATED_TORCH_RETRY_MAX,
                        _isolated_torch_retry_wait * 2
                        or _ISOLATED_TORCH_RETRY_FIRST)
                    _isolated_torch_retry_at = (time.monotonic()
                                                + _isolated_torch_retry_wait)
                else:
                    _isolated_torch_unavailable = False
                    _isolated_torch_timeouts = 0
                    _isolated_torch_retry_wait = 0.0
                    _isolated_torch_retry_at = 0.0
                    if not _torch_round_unanswered:
                        _keep_torch_topology(devices)
    except _IsolatedTorchWedged:
        with _gpu_probe_lock:
            _isolated_torch_unavailable = True
            _isolated_torch_timeouts += 1
            stop_asking = _isolated_torch_timeouts >= _ISOLATED_TORCH_TIMEOUTS_MAX
            _isolated_torch_retry_wait = min(
                _ISOLATED_TORCH_RETRY_MAX,
                _isolated_torch_retry_wait * 2 or _ISOLATED_TORCH_RETRY_FIRST)
            _isolated_torch_retry_at = (
                float("inf") if stop_asking
                else time.monotonic() + _isolated_torch_retry_wait)
            wait = _isolated_torch_retry_wait
        if stop_asking:
            logger.debug(
                "list_gpus: torch did not finish enumerating in %d isolated probes "
                "in a row; using the non-torch sources for the rest of this process",
                _ISOLATED_TORCH_TIMEOUTS_MAX)
        else:
            logger.debug(
                "list_gpus: torch did not finish enumerating within %.1fs in an "
                "isolated probe; using the non-torch sources and asking it again "
                "in %.0fs", _ISOLATED_TORCH_PROBE_TIMEOUT, wait)
        return []
    if devices is None:
        global _isolated_torch_broken_warned
        with _gpu_probe_lock:
            still_latched = _isolated_torch_unavailable
        if still_latched:
            logger.debug("list_gpus: isolated probe could not answer after an "
                         "earlier timeout; using the non-torch GPU sources")
            return []
        with _gpu_probe_lock:
            first = not _isolated_torch_broken_warned
            _isolated_torch_broken_warned = True
        if _in_process_torch_import_can_freeze():
            if first:
                logger.warning(
                    "list_gpus: could not run the isolated GPU probe. Importing "
                    "torch in this process can freeze the server on Windows, so "
                    "GPU detection uses the non-torch sources (nvidia-smi, the "
                    "display-adapter registry) until the probe works again. "
                    "Please report this - the isolated probe is meant to work "
                    "everywhere.")
            else:
                logger.debug("list_gpus: isolated probe still unavailable; "
                             "using the non-torch GPU sources")
            with _gpu_probe_lock:
                _isolated_torch_unanswered = True
            return []
        if first:
            # ONCE per process, not once per probe. The live VRAM meter polls
            # /api/stats every 2.5s and each poll drives a probe, so an
            # unconditional warning here would emit ~24 lines a minute for the
            # life of the server - a real defect of its own, and the kind of
            # noise that trains people to ignore the log. The condition is
            # permanent-ish and identical every time, so repeating it adds no
            # information; later occurrences stay at debug.
            logger.warning(
                "list_gpus: could not run the isolated GPU probe, falling back "
                "to importing torch in this process. GPU detection still works; "
                "on Windows this import can briefly stall the server (see "
                "localm._torch_gpu_probe). Please report this - the isolated "
                "probe is meant to work everywhere.")
        else:
            logger.debug("list_gpus: isolated probe still unavailable; using "
                         "the in-process torch import again")
        import sys
        from localm.gpu_usage import torch_fully_imported
        if "torch" in sys.modules and not torch_fully_imported():
            with _gpu_probe_lock:
                _isolated_torch_unanswered = True
            return []
        return _torch_gpus_resident()
    return devices


_TORCH_RESIDENT_READ_TIMEOUT = 3.0


def _torch_gpus_resident_bounded(timeout: float = _TORCH_RESIDENT_READ_TIMEOUT) -> list:
    """Like :func:`_torch_gpus_resident`, but bounded and safe to call from a
    caller with its own deadline.

    ``"torch" in sys.modules`` becomes True the moment ANY thread starts
    importing torch, before that import finishes: CPython inserts a module
    into ``sys.modules`` before running its body, so a concurrent
    ``_torch_is_resident()`` check can read True while another thread is still
    deep inside torch's own (slow, on some ROCm/HIP builds) DLL-loading
    ``__init__.py``. Calling :func:`_torch_gpus_resident` in that window does
    a bare ``import torch``, which blocks on Python's per-module import lock
    for the remaining duration of that other thread's import.

    Runs the read in a background thread with a short bound; on overrun,
    returns ``[]`` so the caller falls through exactly as if torch had not
    been resident at all. Never raises."""
    result: dict = {}
    done = threading.Event()

    def _read() -> None:
        try:
            result["value"] = _torch_gpus_resident()
        except Exception:
            pass
        finally:
            done.set()

    try:
        threading.Thread(target=_read, name="localm-torch-gpus-resident",
                         daemon=True).start()
    except Exception:
        _note_torch_round_unanswered()
        return []
    if not done.wait(timeout) or "value" not in result:
        _note_torch_round_unanswered()
        return []
    return result["value"]


def _list_gpus_probe() -> list:
    """The actual (blocking) GPU driver probe. Call :func:`list_gpus`, not this -
    this one has no timeout and can wedge on a busy/broken driver.

    With torch not resident, a kept torch device list (:func:`_kept_torch_gpus`)
    answers instead of the torch probe child, and again when that child could
    not answer."""
    # Whether torch was actually asked this round, as opposed to being
    # skipped outright because it is known-doomed. Read by the AMD/Windows
    # fallback at the end of this function.
    global _isolated_torch_unanswered, _torch_round_unanswered
    with _gpu_probe_lock:
        _isolated_torch_unanswered = False
        _torch_round_unanswered = False
    torch_asked = not _torch_gpu_probe_known_doomed()
    skipped_for_sycl = not torch_asked and _torch_gpu_probe_doomed_reason() == "sycl"
    if torch_asked:
        try:
            if _torch_is_resident():
                out = _torch_gpus_resident_bounded()
            else:
                kept = _kept_torch_gpus()
                if kept is not None:
                    return kept
                try:
                    out = _torch_gpus_isolated_once()
                except Exception as e:
                    logger.debug("list_gpus: torch enumeration failed (%s: %s)",
                                 type(e).__name__, e)
                    out = []
                if not out:
                    kept = _kept_torch_gpus(torch_was_asked=True)
                    if kept is not None:
                        return kept
            if out:
                _apply_device_global_free(out)
                _note_torch_numbering(out)
                return out
        except Exception:
            pass

    try:
        import subprocess

        from localm import sysprog
        smi = sysprog.find("nvidia-smi")
        if not smi:
            raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")
        proc = subprocess.Popen(
            [smi, "--query-gpu=index,name,memory.total,memory.free,pci.bus_id",
             "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            nvidia_smi_out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # See _torch_gpus_isolated: subprocess.run's own Windows kill-path
            # drains the pipes with a SECOND communicate() call that carries
            # no timeout of its own, which can block forever. Bound the
            # post-kill drain here the same way.
            proc.kill()
            try:
                nvidia_smi_out, _ = proc.communicate(timeout=_ISOLATED_TORCH_DRAIN_TIMEOUT)
            except subprocess.TimeoutExpired:
                nvidia_smi_out = ""
        if proc.returncode == 0 and nvidia_smi_out.strip():
            out = []
            for line in nvidia_smi_out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                idx_s, name, total_mb, free_mb = parts[0], parts[1], parts[2], parts[3]
                bus = _pci_bus_number(parts[4]) if len(parts) > 4 else None
                try:
                    out.append({
                        "index": int(idx_s), "name": name,
                        "total": int(total_mb) * 1024 ** 2,
                        "free": int(free_mb) * 1024 ** 2,
                        # nvidia-smi's memory.free is the whole board's, across
                        # every process (that is what it exists to report), so
                        # unlike the torch path above it needs no correction.
                        "free_scope": FREE_SCOPE_DEVICE,
                        # nvidia-smi numbers devices in its own order, which
                        # need not match the CUDA runtime's device ordinals.
                        "source": GPU_SOURCE_NVIDIA_SMI,
                    })
                    if bus is not None:
                        out[-1]["pci_bus_id"] = bus
                except ValueError:
                    continue   # a malformed line never hides the rest
            if out:
                return _nvidia_smi_numbering(out, torch_asked)
    except Exception:
        pass

    entries = _linux_driver_gpus()
    if entries:
        return _driver_numbering(entries, torch_asked)

    # AMD/Windows single-adapter fallback: pair the one registry-reported
    # adapter via ADL/PDH, same source and rule as vram_info()'s registry
    # tier. Runs ONLY when torch itself could not be trusted this round
    # (skipped for the HIP conflict, or the isolated-torch latch is engaged)
    # - never when torch was asked and answered honestly empty, or skipped
    # for the SYCL conflict, where it would answer no CUDA device. See
    # test_amd_single_adapter_fallback_is_conclusive and
    # test_fires_control_genuine_no_gpu_box_stays_ok.
    if ((not torch_asked and not skipped_for_sycl)
            or _isolated_torch_unavailable or _isolated_torch_unanswered):
        entry = _windows_largest_adapter_registry_entry()
        if entry is not None:
            _apply_device_global_free([entry])
            if "free" in entry:
                return [entry]

    return []


def _linux_driver_gpus(cards: list | None = None) -> list:
    """The list_gpus() entries of the Linux cards whose driver offers a VRAM total
    (:func:`localm.linux_gpus.gpu_entries`), or ``[]`` off Linux and when none does.
    Never raises."""
    if not sys.platform.startswith("linux"):
        return []
    try:
        from localm import linux_gpus
        return linux_gpus.gpu_entries(
            cards if cards is not None
            else linux_gpus.read_cards(nvml=_nvml_wanted(), load=False))
    except Exception as e:
        logger.debug("list_gpus: the Linux driver files could not be read (%s: %s)",
                     type(e).__name__, e)
        return []


def _nvml_wanted() -> bool:
    """Whether NVIDIA cards are read through NVML: only where there is no
    nvidia-smi to ask."""
    from localm import sysprog
    return sysprog.find("nvidia-smi") is None


# How much of the world a GPU entry's "free" actually accounts for. A caller that
# presents free VRAM as CURRENT FACT (a "will it fit" refusal, a freed-bytes report)
# must know the difference; a caller that only wants a fit CEILING ("total") does not.
FREE_SCOPE_DEVICE = "device"    # every process's VRAM is counted - the number is the board's
FREE_SCOPE_PROCESS = "process"  # ONLY this process's own allocations are counted (see below)

# ``source`` tag on a list_gpus() entry read from nvidia-smi rather than torch.
# Its ``index`` is nvidia-smi's own numbering, not a CUDA device ordinal, unless
# the entry carries ``"numbering": GPU_NUMBERING_TORCH`` (_nvidia_smi_numbering).
GPU_SOURCE_NVIDIA_SMI = "nvidia-smi"

# ``numbering`` of an nvidia-smi or Linux driver entry: renumbered to CUDA's device numbers (torch's
# or the llama.cpp runtime's), or left in nvidia-smi's own order beside such numbers.
GPU_NUMBERING_TORCH = "torch"
GPU_NUMBERING_NVIDIA_SMI = "nvidia-smi"

# ``source`` tag and ``numbering`` of an entry read from the Linux kernel
# drivers' own files (:mod:`localm.linux_gpus`). Its ``index`` is that module's
# own order (largest VRAM first), not a torch or runtime device number, unless the
# entry carries ``"numbering": GPU_NUMBERING_TORCH`` (_driver_numbering).
GPU_SOURCE_LINUX_DRM = "linux-drm"
GPU_NUMBERING_DRIVER = "driver"


def _own_numbering(gpu) -> bool:
    """True for a list_gpus() entry whose ``index`` is not torch's device number:
    one numbered by nvidia-smi on a box where torch numbers the GPUs, or one
    read from the Linux drivers' files."""
    numbering = gpu.get("numbering") if isinstance(gpu, dict) else None
    return numbering in (GPU_NUMBERING_NVIDIA_SMI, GPU_NUMBERING_DRIVER)


def load_gpu_entry(gpus, config: Optional[dict] = None, *,
                   quiet: bool = True) -> Optional[dict]:
    """The entry of reading *gpus* that the load device's VRAM figures come from,
    or None when it cannot be told. A reading numbered by torch, nvidia-smi or
    llama.cpp is matched by :func:`resolve_load_gpu_index`. A reading numbered by
    the Linux driver files (:data:`GPU_NUMBERING_DRIVER`) cannot be matched to a
    configured device number: with one card the answer is that card, with several
    and a GPU choice saved it is None, else the first entry, the card with the most
    VRAM."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    entries = [g for g in gpus or [] if isinstance(g, dict)]
    if _driver_numbered(entries):
        if len(entries) > 1 and _device_choice_configured(cfg):
            return None
        return entries[0]
    idx = resolve_load_gpu_index(cfg, gpus=gpus, quiet=quiet)
    return next((g for g in entries if g.get("index") == idx), None)


def load_gpu_total(gpus, config: Optional[dict] = None) -> Optional[int]:
    """The total VRAM of the load device in reading *gpus* (:func:`load_gpu_entry`),
    or None when it cannot be told."""
    entry = load_gpu_entry(gpus, config)
    return entry.get("total") if entry else None


def _driver_numbered(gpus) -> bool:
    """True when an entry of *gpus* is numbered by the Linux drivers' files
    (:data:`GPU_NUMBERING_DRIVER`)."""
    return any(isinstance(g, dict) and g.get("numbering") == GPU_NUMBERING_DRIVER
               for g in gpus or [])


def _index_space_unmatched(gpus) -> bool:
    """True when the device numbers a user configured (llama.cpp's or torch's)
    cannot be checked against *gpus*: the runtime's own numbering is opaque to
    list_gpus(), or *gpus* carries the Linux drivers' own numbering."""
    return _native_gpu_index_space_is_opaque() or _driver_numbered(gpus)


def _own_numbering_text(gpus) -> str:
    """Why the numbers of the entries of *gpus* cannot be matched to torch's: the
    sentence naming who numbers them (nvidia-smi, else the Linux drivers' files)."""
    if any(isinstance(g, dict) and g.get("numbering") == GPU_NUMBERING_NVIDIA_SMI
           for g in gpus or []):
        return "nvidia-smi numbers the GPUs its own way"
    return "the GPU drivers' own files number the GPUs their own way"

# torch's device number of each PCI bus, from the last torch reading in which
# every GPU reported a distinct bus. Guarded by _gpu_probe_lock.
_TORCH_INDEX_OF_BUS: dict = {}

# True for a probe round in which torch failed (the isolated probe exited
# non-zero, or the resident read failed or overran). Guarded by _gpu_probe_lock.
_torch_round_unanswered = False


def _note_torch_round_unanswered() -> None:
    """Record that torch failed to answer this probe round."""
    global _torch_round_unanswered
    with _gpu_probe_lock:
        _torch_round_unanswered = True


def _note_torch_numbering(out: list) -> None:
    """Remember torch's device number of each GPU's PCI bus from torch reading
    *out*, when every entry reports a distinct bus."""
    buses = [d.get("pci_bus_id") for d in out]
    if buses and all(isinstance(b, int) for b in buses) and len(set(buses)) == len(buses):
        with _gpu_probe_lock:
            _TORCH_INDEX_OF_BUS.clear()
            _TORCH_INDEX_OF_BUS.update({b: d.get("index")
                                        for b, d in zip(buses, out, strict=True)})


def _nvidia_smi_numbering(out: list, torch_asked: bool) -> list:
    """nvidia-smi reading *out* in the GPU numbering ``localm gpus`` and the
    GUI show.

    With *torch_asked*, when the last torch
    reading (:func:`_note_torch_numbering`) covered exactly *out*'s PCI buses,
    each entry takes torch's number for its bus and ``"numbering":
    GPU_NUMBERING_TORCH``, sorted by that number. Otherwise, when torch could
    not answer (``_isolated_torch_unavailable``, ``_isolated_torch_unanswered``
    or ``_torch_round_unanswered``), each entry keeps nvidia-smi's number and
    carries ``"numbering": GPU_NUMBERING_NVIDIA_SMI``.

    Without torch, or when it answered with no GPU, two or more cards take the
    numbers of :func:`_runtime_numbers`; a card CUDA does not show is left out. When
    the runtime could not be asked they are marked as nvidia-smi's own numbers;
    when it is no CUDA runtime *out* is returned unchanged."""
    buses = [d.get("pci_bus_id") for d in out]
    with _gpu_probe_lock:
        index_of_bus = dict(_TORCH_INDEX_OF_BUS) if torch_asked else {}
    if index_of_bus and len(set(buses)) == len(buses) and set(buses) == set(index_of_bus):
        return sorted((dict(d, index=index_of_bus[d["pci_bus_id"]],
                            numbering=GPU_NUMBERING_TORCH) for d in out),
                      key=lambda d: d["index"])
    if torch_asked and (_isolated_torch_unavailable or _isolated_torch_unanswered
                        or _torch_round_unanswered):
        return [dict(d, numbering=GPU_NUMBERING_NVIDIA_SMI) for d in out]
    numbers = _runtime_numbers(buses, "cuda") if len(out) > 1 else {}
    if numbers == {}:
        return out
    known = numbers or {}
    seen = [dict(d, index=known[d["pci_bus_id"]], numbering=GPU_NUMBERING_TORCH)
            for d in out if d.get("pci_bus_id") in known]
    return (sorted(seen, key=lambda d: d["index"])
            or [dict(d, numbering=GPU_NUMBERING_NVIDIA_SMI) for d in out])


def _driver_numbering(out: list, torch_asked: bool) -> list:
    """Reading *out* of the Linux drivers' files in the numbers of the installed llama.cpp runtime
    (:func:`_runtime_numbers`), as :data:`GPU_NUMBERING_TORCH`, sorted by them; a card the runtime does
    not show is left out. *out* unchanged with one card, when torch was asked and could not answer, and
    when the runtime does not number these cards."""
    if len(out) < 2 or (torch_asked and (_isolated_torch_unavailable or _isolated_torch_unanswered
                                         or _torch_round_unanswered)):
        return out
    known = _runtime_numbers([d.get("pci_bus_id") for d in out], "hip", "cuda") or {}
    seen = [dict(d, index=known[d["pci_bus_id"]], numbering=GPU_NUMBERING_TORCH)
            for d in out if d.get("pci_bus_id") in known]
    return sorted(seen, key=lambda d: d["index"]) or out


# The last answer of _runtime_numbers with what it was asked for and when.
_cuda_numbers_kept: tuple = (None, 0.0, None)
_CUDA_NUMBERS_RETRY = 60.0   # seconds until a runtime that did not answer is asked again


def _runtime_numbers(buses: list, *kinds: str) -> Optional[dict]:
    """``{PCI bus: device number}`` of the cards as the installed llama.cpp runtime
    counts them, ``{}`` when it is of none of *kinds* ("cuda", "hip") or shows no card, None
    when it did not answer or two cards share a bus. Asked once for the same runtime,
    *buses* and environment (:func:`_device_visibility_env`)."""
    global _cuda_numbers_kept
    names = _native_backend_ggml_names()
    if not any(kind in n for n in names for kind in kinds):
        return {}
    key = (tuple(names), tuple(buses), _device_visibility_env(), os.environ.get("CUDA_DEVICE_ORDER"))
    kept, at, numbers = _cuda_numbers_kept
    if kept != key or (numbers is None and time.monotonic() - at > _CUDA_NUMBERS_RETRY):
        registry = _runtime_device_registry()
        shown = [_pci_bus_number(d.get("device_id")) for d in _registry_gpus(registry or [])]
        numbers = {b: n for n, b in enumerate(shown)}
        if registry is None or None in numbers or len(numbers) < len(shown):
            numbers = None
        _cuda_numbers_kept = (key, time.monotonic(), numbers)
    return numbers


# The device list of the last out-of-process torch probe child that answered with
# exit 0 and at least one device, with the device-visibility environment it was
# read under and when (monotonic). None until such an answer, and again after a
# child answered with no device. Guarded by _gpu_probe_lock.
_kept_torch_topology: list | None = None
_kept_torch_env: tuple | None = None
_kept_torch_at = 0.0
# Whether the use of the current kept list has been logged. Guarded by
# _gpu_probe_lock.
_kept_torch_reuse_logged = False
# Set by request_gpu_reenumeration(): the next probe round that would answer
# from the kept list asks the torch probe child instead. Guarded by
# _gpu_probe_lock.
_gpu_reenumeration_requested = False

# The environment variables that select and order the devices the torch probe
# child sees (it inherits this process's environment).
_DEVICE_VISIBILITY_VARS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                           "ROCR_VISIBLE_DEVICES")


def _device_visibility_env() -> tuple:
    """The current values of :data:`_DEVICE_VISIBILITY_VARS`."""
    return tuple(os.environ.get(name) for name in _DEVICE_VISIBILITY_VARS)


def _keep_torch_topology(devices: list) -> None:
    """Keep *devices*, the answer of a torch probe child that exited 0, as the
    device list later rounds re-read free VRAM for (:func:`_kept_torch_gpus`).
    An empty *devices* drops the kept list. The caller holds _gpu_probe_lock."""
    global _kept_torch_topology, _kept_torch_env, _kept_torch_at
    global _kept_torch_reuse_logged
    _kept_torch_topology = [dict(d) for d in devices] if devices else None
    _kept_torch_env = _device_visibility_env()
    _kept_torch_at = time.monotonic()
    _kept_torch_reuse_logged = False


def request_gpu_reenumeration() -> None:
    """Make the next :func:`list_gpus` round that would answer from the kept
    torch device list (:func:`_kept_torch_gpus`) ask the out-of-process torch
    probe instead, so a device added or removed since is seen. When that child
    cannot answer, the round still answers from the kept list. For a caller that
    re-enumerates on a schedule (the stats meter's topology interval)."""
    global _gpu_reenumeration_requested
    with _gpu_probe_lock:
        _gpu_reenumeration_requested = True


def _kept_torch_gpus(*, torch_was_asked: bool = False) -> list | None:
    """The kept torch device list with every device's free VRAM re-read now from
    the device-global sources (:func:`fresh_device_readings`), or None when this
    probe round must ask the torch probe child: nothing is kept, the
    device-visibility environment changed since it was read, a free reading
    cannot be re-read for every device, or (unless *torch_was_asked*, a round
    whose child could not answer) a re-enumeration was requested
    (:func:`request_gpu_reenumeration`; the request is then used up).

    Only the free VRAM changes between rounds; the names, totals, PCI buses and
    index space are those torch reported. Its entries are the torch entries
    with ``free`` and ``free_scope`` (:data:`FREE_SCOPE_DEVICE`) replaced, so a
    caller cannot tell them from a fresh torch answer."""
    global _gpu_reenumeration_requested, _kept_torch_reuse_logged
    with _gpu_probe_lock:
        kept = _kept_torch_topology
        if kept is None or _kept_torch_env != _device_visibility_env():
            return None
        if _gpu_reenumeration_requested and not torch_was_asked:
            _gpu_reenumeration_requested = False
            logger.debug("list_gpus: re-enumeration requested; asking the torch "
                         "probe child again")
            return None
        age = time.monotonic() - _kept_torch_at
        first_use = not _kept_torch_reuse_logged
    fresh = fresh_device_readings(kept)
    if fresh is None:
        logger.debug("list_gpus: free VRAM of the kept device list cannot be "
                     "re-read for every device; asking the torch probe child")
        return None
    if torch_was_asked:
        logger.debug("list_gpus: the torch probe child did not answer; using the "
                     "device list it gave %.0fs ago with free VRAM re-read now",
                     age)
    elif first_use:
        with _gpu_probe_lock:
            _kept_torch_reuse_logged = True
        logger.debug("list_gpus: using the device list the torch probe child gave "
                     "%.0fs ago (%d device(s)) with free VRAM re-read from the "
                     "device-global sources; not starting the child again until a "
                     "re-enumeration is requested", age, len(fresh))
    return fresh


def nvidia_smi_memory_by_bus() -> dict[int, tuple[int, int]]:
    """``{pci_bus_number: (total_bytes, free_bytes)}`` for every board nvidia-smi
    lists, or ``{}`` when nvidia-smi is absent, fails or times out. Whole-board
    figures, counting every process and what the driver keeps for itself. A bus number
    two boards share names neither and is left out. Never raises."""
    import subprocess

    from localm import sysprog
    smi = sysprog.find("nvidia-smi")
    if not smi:
        return {}
    try:
        proc = subprocess.Popen(
            [smi, "--query-gpu=pci.bus_id,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.communicate(timeout=_ISOLATED_TORCH_DRAIN_TIMEOUT)
            except subprocess.TimeoutExpired:
                pass
            logger.debug("nvidia-smi free VRAM: no answer within 5s")
            return {}
        if proc.returncode != 0:
            logger.debug("nvidia-smi free VRAM: exited with %s", proc.returncode)
            return {}
        boards: dict[int, tuple[int, int]] = {}
        shared: set[int] = set()
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            bus = _pci_bus_number(parts[0])
            try:
                total, free = int(parts[1]) * 1024 ** 2, int(parts[2]) * 1024 ** 2
            except ValueError:
                continue
            if bus is not None:
                if bus in boards:
                    shared.add(bus)
                boards[bus] = (total, free)
        return {bus: memory for bus, memory in boards.items() if bus not in shared}
    except Exception as e:
        logger.debug("nvidia-smi free VRAM: query failed: %s", e)
        return {}


def fresh_device_readings(devices: list, *, nvidia_smi=None,
                          linux_cards: list | None = None) -> list | None:
    """Copies of *devices* (a list_gpus() reading) with each device's ``free`` and
    ``free_scope`` re-read from sources that never import torch, or None when any
    device that reports ``free`` has no such source, or none reports ``free``. A part of
    an NVIDIA card (MIG) has none: nvidia-smi names the whole board.

    Sources, in order: nvidia-smi for a card that can be an NVIDIA one
    (:func:`localm.gpu_usage.gpu_may_be_nvidia`), matched on the device's ``pci_bus_id``
    (*nvidia_smi*, default :func:`nvidia_smi_memory_by_bus`), the Windows ADL/PDH device-global
    reading (:func:`localm.gpu_usage.device_global_used_bytes`), then on Linux the drivers' own files matched
    on the same bus number (*linux_cards*, default
    :func:`localm.linux_gpus.read_cards`; read only when a device is still
    unmatched). The re-read ``free`` is device-global and
    tagged ``FREE_SCOPE_DEVICE``. An NVIDIA device without ``free`` gets it where one of
    them says it; every other device without it is returned as it was."""
    from localm import gpu_usage
    fresh = [dict(d) for d in devices]
    wanted = [d for d in fresh if d.get("free") is not None]
    if not wanted:
        return None
    unknown = [d for d in fresh if d.get("free") is None and gpu_usage.gpu_may_be_nvidia(d)]
    asked, free = [*wanted, *unknown], {}
    if any(gpu_usage.gpu_may_be_nvidia(d) for d in asked):
        boards = (nvidia_smi or nvidia_smi_memory_by_bus)()
        for d in asked:
            if gpu_usage.gpu_may_be_nvidia(d) and d.get("pci_bus_id") in boards:
                board, left = boards[d["pci_bus_id"]]
                if board > int(d["total"]) * 1.2:
                    return None
                free[d["index"]] = left
    if any(d["index"] not in free for d in asked):
        try:
            used = dict(gpu_usage.device_global_used_bytes(fresh))
        except Exception as e:
            logger.debug("device-global used VRAM reading unavailable: %s", e)
            used = {}
        free.update({d["index"]: int(d["total"]) - int(used[d["index"]]) for d in asked
                     if d["index"] not in free and d["index"] in used})
    if any(d["index"] not in free for d in asked) and sys.platform.startswith("linux"):
        for d in asked:
            if d["index"] in free:
                continue
            u = _linux_used_by_bus(d.get("pci_bus_id"), linux_cards)
            if u is not None:
                free[d["index"]] = int(d["total"]) - int(u)
    if any(d["index"] not in free for d in wanted):
        return None
    for d in (d for d in asked if d["index"] in free):
        d["free"] = max(0, min(int(d["total"]), int(free[d["index"]])))
        d["free_scope"] = FREE_SCOPE_DEVICE
    return fresh


def reads_from_driver() -> bool:
    """Whether the installed llama.cpp runtime is one (CUDA or HIP) whose cards the
    drivers' own sources read as well: opening a card for its free memory is then
    not needed. False for a runtime that numbers and bounds its cards itself."""
    return (any("cuda" in n or "hip" in n for n in _native_backend_ggml_names())
            and not _native_gpu_index_space_is_opaque())


def driver_free() -> dict:
    """``{index: free bytes}`` of the graphics cards now, from sources that open none and
    count every process: the cards of the last :func:`list_gpus` reading, else the one
    card of the Windows registry. {} when they do not answer for each. Never probes."""
    from localm import gpu_usage
    try:
        known = last_gpu_reading()
        if known:
            fresh = fresh_device_readings(known) or []
            return {d["index"]: d["free"] for d in fresh if d.get("free") is not None}
        entry = _windows_largest_adapter_registry_entry()
        used = gpu_usage.device_global_used_bytes([entry]) if entry else {}
        return {0: max(0, entry["total"] - used[0])} if entry and 0 in used else {}
    except Exception as e:
        logger.debug("free VRAM not read from the drivers (%s: %s)", type(e).__name__, e)
        return {}


# ``(runtime and environment, total bytes)`` of the one card as the runtime last reported it.
_runtime_total_kept: tuple = (None, 0)


# ``(runtime and environment, devices, when)`` of the last :func:`runtime_devices` answer.
_runtime_devices_kept: tuple = (None, [], 0.0)


def _runtime_loader():
    """The module that loads the llama.cpp runtime and asks its probe daemon."""
    from localm.inference.backends.llamacpp import _loader
    return _loader


def runtime_devices() -> list:
    """The installed llama.cpp runtime's own devices (``_loader.gpu_devices_isolated``) for what
    does not change about them. Asked once where asking opens a card (:func:`reads_from_driver`),
    then without ``free``; [] when it does not answer or lists none, and then asked again after
    :data:`_CUDA_NUMBERS_RETRY` seconds. Blocks."""
    global _runtime_devices_kept
    _loader = _runtime_loader()
    if not reads_from_driver():
        return list(_loader.gpu_devices_isolated() or [])
    key = (_loader.runtime_identity(), _device_visibility_env())
    kept, devices, at = _runtime_devices_kept
    if kept != key or (not devices and time.monotonic() - at > _CUDA_NUMBERS_RETRY):
        found = _loader.gpu_devices_isolated() or []
        _runtime_devices_kept = (key, [{k: v for k, v in d.items() if k != "free"} for d in found], time.monotonic())
    return [dict(d) for d in _runtime_devices_kept[1]]


def _runtime_total() -> Optional[int]:
    """The memory of the one card of the installed llama.cpp runtime as it counts it, asked
    of it once; None when it has not exactly one or does not answer. Blocks."""
    global _runtime_total_kept
    _loader = _runtime_loader()
    key = (_loader.runtime_identity(), _device_visibility_env())
    if _runtime_total_kept[0] != key:
        found = _loader.gpu_memory_isolated()
        if found is None or found == _loader.NO_ROOM:
            return None
        _runtime_total_kept = (key, int(found[1]))
    return _runtime_total_kept[1]


def load_card_reading() -> Optional[dict]:
    """``{"free", "total", "card"}`` of the one card a llama.cpp load runs on, read without opening
    it: bytes, *free* counting every process, *card* its :func:`list_gpus` entry, or that of the
    Windows registry. None when the load runs on several, when the card is graphics inside the
    processor, when the runtime bounds its cards itself (:func:`reads_from_driver`), when no
    fresh reading of the whole card is there, and in a process that has loaded the runtime. Blocks."""
    from localm import gpu_usage
    if _runtime_loader().native_lib_loaded() or not reads_from_driver():
        return None
    try:
        gpus, status = _list_gpus_kw(return_status=True, wait_for_inflight=True)
        cfg = llama_settings()
        if status != GPU_PROBE_OK or load_spans_several_gpus(cfg, len(gpus or [])):
            return None
        if gpus:
            card = load_gpu_entry(gpus, cfg)
            if (card is None or card.get("integrated") or card.get("free") is None
                    or card.get("free_scope") != FREE_SCOPE_DEVICE):
                return None
            return {"free": int(card["free"]), "total": int(card["total"]), "card": dict(card)}
        entry = _windows_largest_adapter_registry_entry()
        used = gpu_usage.device_global_used_bytes([entry]) if entry else {}
        total = _runtime_total() if entry and 0 in used else None
        if entry is None or total is None:
            return None
        free = max(0, total - int(used[0]))
        return {"free": free, "total": total, "card": {**entry, "total": total, "free": free}}
    except Exception as e:
        logger.debug("the card of the load was not read from its driver (%s: %s)", type(e).__name__, e)
        return None

def _linux_used_by_bus(bus, cards: list | None) -> int | None:
    """Used VRAM in bytes of the Linux card on PCI bus number *bus*, or None when
    no card with that number alone has a reading. *cards* is a
    :func:`localm.linux_gpus.read_cards` result, read now when None."""
    if not isinstance(bus, int) or isinstance(bus, bool):
        return None
    try:
        from localm import linux_gpus
        if cards is None:
            cards = linux_gpus.read_cards(nvml=_nvml_wanted(), load=False)
        card = linux_gpus.unique_bus_cards(cards).get(bus)
    except Exception as e:
        logger.debug("device used VRAM from the Linux driver files unavailable: %s", e)
        return None
    return card.used if card is not None else None


# Probe budget below which a COLD (not-yet-opened) device-global source is skipped
# rather than risk overrunning the probe deadline. The cold open costs about
# 750ms, and this is that with margin, since overrunning costs the caller its
# free reading entirely. See _apply_device_global_free.
_CORRECTION_COLD_BUDGET_S = 1.5

# When the in-flight probe's deadline expires (monotonic), or None outside a probe.
# Set by _list_gpus_with_status under the same lock that claims the in-flight slot,
# so the probe body can tell how much of its budget is left before spending ~750ms
# on a cold source. Safe as a module global precisely because _gpu_probe_inflight
# serialises probes: only ever one in flight to describe.
_probe_deadline_at = None


def _windows_largest_adapter_registry_entry() -> dict | None:
    """``{"index": 0, "name": <DriverDesc>, "total": <bytes>}`` for the
    LARGEST adapter (skips an iGPU) in the Windows display-adapter class
    registry key, or ``None`` off Windows / when nothing readable.

    Shared by two torch-less tiers: :func:`vram_info`'s registry fallback
    (the only "total" source on a GGUF-only / non-NVIDIA install) and
    :func:`_list_gpus_probe`'s AMD single-adapter ADL fallback. The synthetic
    index 0 never feeds GPU SELECTION - both callers are single-adapter tiers
    by construction - it only carries the name so
    :func:`gpu_usage._gpu_is_amd` can authorise the ADL pairing."""
    import sys
    if sys.platform != "win32":
        return None
    try:
        import winreg
        best = 0
        best_desc = ""
        base = (r"SYSTEM\CurrentControlSet\Control\Class"
                r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
            i = 0
            while True:
                try:
                    sub = winreg.EnumKey(root, i)
                except OSError:
                    break
                i += 1
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub) as key:
                        val, _typ = winreg.QueryValueEx(
                            key, "HardwareInformation.qwMemorySize")
                        if isinstance(val, int) and val > best:
                            best = val   # largest adapter wins (skip iGPU)
                            try:
                                desc, _dt = winreg.QueryValueEx(key, "DriverDesc")
                                best_desc = str(desc or "")
                            except OSError:
                                best_desc = ""
                except OSError as e:
                    # Unexpected (vs the EnumKey end-of-list break above):
                    # access denied or a removed key. Surface under --debug
                    # so incomplete VRAM detection is diagnosable; the silent
                    # fallback is deliberate (a note beats crashing fit badges).
                    logger.debug("vram registry: subkey %s unreadable: %s", sub, e)
                    continue
        if not best:
            return None
        return {"index": 0, "name": best_desc, "total": int(best)}
    except Exception:
        return None


def _apply_device_global_free(gpus: list) -> None:
    """Correct each entry's ``free`` to a DEVICE-GLOBAL figure where this platform's
    driver query is not one already, and tag every entry with ``free_scope`` so a
    caller can tell a whole-board number from a process-local one. Mutates *gpus*.

    On Windows with an AMD ROCm/HIP torch build, ``torch.cuda.mem_get_info``
    reports ``total - the calling process's own allocations`` and is blind to
    every other process. Not a staleness bug (the probe here is FRESH and still
    wrong), and not llama.cpp-specific: a plain torch tensor in a child process
    is equally invisible. It matters here because every GGUF load is
    out-of-process (backends/gguf.py), so the model's own VRAM is ALWAYS in
    another process from the server measuring it - as is a game or a ComfyUI.

    On Linux, and on NVIDIA, the driver query is device-global BY DOCUMENTATION (CUDA
    specifies *free as "free according to the OS" and warns that another process can
    move it), so nothing is corrected there and the reading is tagged
    :data:`FREE_SCOPE_DEVICE` unchanged.

    When no better source can answer on Windows, the entry keeps the driver's number
    but is tagged :data:`FREE_SCOPE_PROCESS` rather than silently passing a
    known-process-local figure off as the board's. That tag is what makes
    /v1/models/unload say its reading is uncertain instead of asserting a wrong
    one as fact.

    An empty *gpus* returns immediately without consulting any scope source."""
    if not gpus:
        return
    import sys
    if sys.platform != "win32":
        for g in gpus:
            g["free_scope"] = FREE_SCOPE_DEVICE
        return

    # The scope to use when a device-global correction is NOT available for an entry
    # (source cold-skipped, unmappable, or failed). Tag PROCESS only where the raw
    # reading is KNOWN blind (Windows + an AMD ROCm/HIP torch build); elsewhere on
    # Windows the raw cudaMemGetInfo is device-global by documentation (NVIDIA), so
    # tagging it PROCESS would assert a blindness that does not hold and raise a
    # spurious uncertainty flag. Computed up front so it is defined on every path
    # below, including the import-failure except.
    try:
        from localm.gpu_usage import raw_reading_is_process_scoped
        uncorrected_scope = (FREE_SCOPE_PROCESS if raw_reading_is_process_scoped()
                             else FREE_SCOPE_DEVICE)
    except Exception:
        # gpu_usage unimportable is a real bug, not an environment condition, but
        # it must not crash a probe. Conservative default: DEVICE - never assert a
        # blindness that cannot be confirmed.
        uncorrected_scope = FREE_SCOPE_DEVICE

    try:
        from localm.gpu_usage import device_global_used_bytes, source_is_warm
        # This runs INSIDE the deadline-bounded probe, so it spends the SAME budget
        # the driver call already spent. Opening the source costs ~750ms ONCE per
        # process (a driver init); a warm read costs ~0.02ms. Measured under the
        # old 4.0s default, that cold 750ms pushed cold probes from a comfortable
        # 2.9-3.5s to 3.6-4.0s and started timing them out - and a timeout costs
        # the caller its free reading ENTIRELY (list_gpus serves [] and vram_info
        # falls to the registry tier, which has no "free" at all). A correct
        # number is not worth trading for no number, so a COLD source is skipped
        # when the remaining budget is too thin to absorb it; the reading is then
        # tagged with the uncorrected scope instead of silently uncorrected. The
        # cold-tolerant default deadline has room for it on the first go, so this
        # guard matters only to a caller that passes a short deadline; a warm
        # source is free and always runs.
        if not source_is_warm():
            remaining = None
            if _probe_deadline_at is not None:
                remaining = _probe_deadline_at - time.monotonic()
            if remaining is not None and remaining < _CORRECTION_COLD_BUDGET_S:
                logger.debug(
                    "list_gpus: %.2fs left of the probe budget is too thin for a "
                    "cold device-global source (~%.1fs); leaving this reading "
                    "%s rather than risking a timeout that would return no free VRAM "
                    "at all", remaining, _CORRECTION_COLD_BUDGET_S, uncorrected_scope)
                for g in gpus:
                    g["free_scope"] = uncorrected_scope
                return
        used = device_global_used_bytes(gpus)
    except Exception as e:
        # Surfaced, not silenced: the entries below are then tagged with the
        # uncorrected scope (PROCESS only where the raw reading is known blind), so a
        # real blindness is reported without over-claiming one where it is not.
        logger.debug("list_gpus: device-global VRAM source failed: %s", e)
        used = {}
    from localm.gpu_usage import gpu_may_be_nvidia
    for g in gpus:
        if g.get("free") is not None and uncorrected_scope == FREE_SCOPE_DEVICE and gpu_may_be_nvidia(g):
            # The free figure of an NVIDIA driver counts every process.
            g["free_scope"] = FREE_SCOPE_DEVICE
            continue
        u = used.get(g.get("index"))
        if u is None:
            g["free_scope"] = uncorrected_scope
            continue
        total = int(g["total"])
        # Clamp: the used figure and `total` come from different sources (the driver's
        # total vs the adapter's dedicated usage), so their difference can land just
        # outside [0, total] without either being wrong enough to matter.
        g["free"] = max(0, min(total, total - int(u)))
        g["free_scope"] = FREE_SCOPE_DEVICE


_ggml_names_scope = threading.local()


def _native_backend_ggml_names() -> list:
    """Lowercased basenames of the ggml backend libraries in the
    currently-resolved native runtime directory, or ``[]`` when unresolved or
    on any error.

    When called from WITHIN a :func:`_native_gpu_index_space_is_opaque` call
    on this same thread, reuses that call's own resolution instead of
    resolving again - see that function. A standalone call (the common case:
    :func:`_native_backend_has_vulkan` / :func:`_native_backend_has_sycl`
    called on their own) always resolves fresh, exactly as before."""
    cached = getattr(_ggml_names_scope, "names", None)
    if cached is not None:
        return cached
    try:
        from localm.inference.backends.llamacpp._loader import (
            runtime_binary_dir, _ggml_glob,
        )
        d = runtime_binary_dir()
        if d is None:
            return []
        return [p.name.lower() for p in d.glob(_ggml_glob())]
    except Exception:
        return []


def _native_backend_has_vulkan() -> bool:
    """True when the currently-resolved native runtime directory ships the
    Vulkan ggml backend (a ``ggml-vulkan.*`` file) - i.e. the active install
    is the ``vulkan`` build.

    ``list_gpus()`` (above) enumerates ONLY via torch.cuda (CUDA, or HIP under
    a ROCm-build torch) or nvidia-smi - it never calls the Vulkan loader, so it
    is structurally blind to any device only visible through Vulkan. On the
    vulkan build, the REAL device selection at load time happens entirely
    inside ggml-vulkan/llama.dll's own enumeration, a different index space
    list_gpus() cannot see or validate against: list_gpus() reports a non-empty
    but VULKAN-INCOMPLETE device list rather than an empty one, which drops a
    valid configured split device and a valid configured main_gpu_index alike.
    The two callers below handle "empty" as "unmeasurable, pass through
    unchecked", and this handles "non-empty but for the wrong backend" the same
    way.

    Checks the actual shipped DLL/SO set, NOT the ``.localm-backend``
    provisioning marker (setup_llama): the marker can be absent (a
    ``--from`` build, an install predating the marker) or generic (e.g.
    ``"custom"`` for a ``--url``/``--sha256`` provision) - the real file set
    is always authoritative for which backend will actually be loaded."""
    return any("vulkan" in n for n in _native_backend_ggml_names())


# Substrings of a ggml backend library name that runs on a GPU (ggml-cpu*,
# ggml-blas and ggml-rpc do not).
_GPU_BACKEND_MARKERS = ("cuda", "hip", "vulkan", "sycl", "metal", "opencl",
                        "musa", "cann", "webgpu")


def native_backend_has_gpu() -> Optional[bool]:
    """Whether the currently-resolved native runtime directory ships a GPU
    ggml backend library (CUDA, HIP, Vulkan, SYCL, Metal, OpenCL, MUSA, CANN
    or WebGPU), or None when the directory is unresolved or lists no ggml
    library. Same shipped-file-set authority as :func:`_native_backend_has_vulkan`."""
    names = _native_backend_ggml_names()
    if not names:
        return None
    return any(m in n for n in names for m in _GPU_BACKEND_MARKERS)


def native_backend_has_hip() -> bool:
    """True when the currently-resolved native runtime directory ships the HIP
    ggml backend (a ``ggml-hip.*`` file), whether or not the runtime is loaded
    in this process. That directory is the one the isolated VRAM probe daemon
    loads. Same shipped-file-set authority as :func:`_native_backend_has_vulkan`;
    False when the directory is unresolved or on any error."""
    return any("hip" in n for n in _native_backend_ggml_names())


def _native_backend_has_sycl() -> bool:
    """True when the currently-resolved native runtime directory ships the
    SYCL ggml backend (a ``ggml-sycl.*`` file) - i.e. the active install is
    the ``sycl`` build.

    Same shipped-DLL-set authority as :func:`_native_backend_has_vulkan`, for
    the same reason: ggml-sycl enumerates Intel GPU devices through its own
    Level-Zero/SYCL registry, a different index space from list_gpus()'s
    torch-derived one, which list_gpus() never queries and is therefore
    structurally blind to."""
    return any("sycl" in n for n in _native_backend_ggml_names())


def _native_gpu_index_space_is_opaque() -> bool:
    """True when the active native llama.cpp backend enumerates its own GPU
    devices in an index space list_gpus() (torch.cuda / nvidia-smi) cannot
    see at all - currently :func:`_native_backend_has_vulkan` or
    :func:`_native_backend_has_sycl`. On such a build the real device
    selection happens entirely inside the native runtime's own backend, so a
    configured ``main_gpu_index``/``gpu_split_indices`` is passed through
    unchecked below rather than cross-checked against list_gpus(), and any
    per-device figure comes from :func:`native_gpu_devices` (the native
    registry, via the isolated probe daemon) instead.

    Resolves :func:`_native_backend_ggml_names` once up front and publishes
    it (thread-scoped) for the two leaf calls below to reuse, so a real,
    unmocked check of both backends pays for the runtime-directory
    resolution and glob only once rather than once per leaf."""
    names = _native_backend_ggml_names()
    _ggml_names_scope.names = names
    try:
        return _native_backend_has_vulkan() or _native_backend_has_sycl()
    finally:
        _ggml_names_scope.names = None


def _llama_visible_devices(devices: list) -> list:
    """The subset of a native non-CPU device inventory that llama.cpp will
    actually place layers on, RENUMBERED into the index space ``mp.main_gpu``
    and ``mp.tensor_split`` consume - i.e. what a configured ``main_gpu_index``
    / ``gpu_split_indices`` has to be expressed in to name the card the user
    meant.

    THE TWO SEQUENCES ARE NOT THE SAME.
    ``_loader.native_device_inventory`` is a faithful registry
    inventory: it numbers EVERY non-CPU device in raw
    ``ggml_backend_dev_get`` order. Upstream
    ``llama_prepare_model_devices`` instead builds ``model->devices`` as:

        RPC-backed devices, hoisted to the FRONT
        + GPU-type devices in registry order, deduplicated by device_id
        + at most ONE integrated GPU, and ONLY when no discrete GPU was found
        CPU and ACCEL devices are SKIPPED; META aborts fatally

    So on a box with a discrete card beside integrated graphics - an ordinary
    laptop, or any desktop CPU with an iGPU - the inventory carries a device
    llama.cpp's list does not. If the iGPU enumerates first, EVERY index is
    off by one.

    RPC hoisting and device_id dedup cannot arise here, so neither is
    emulated: ``ggml_backend_rpc_add_server`` is never called anywhere in this
    project (so the RPC backend registers zero devices even though its library
    ships and loads), and ggml-vulkan already dedups one physical GPU seen
    under two drivers by ``deviceUUID``/``deviceLUID`` before it reaches the
    registry, on a build that provisions one GPU backend at a time.

    ALLOWLISTS ``GPU`` RATHER THAN EXCLUDING THE OTHERS BY VALUE, as
    ``implicit_split_capacity`` does: the enum has GROWN (IGPU was inserted
    AHEAD of ACCEL, so one value has meant ACCEL on an older runtime and
    INTEGRATED GPU on a newer one) and this module cannot know which llama.cpp
    is provisioned, so an allowlist is version-independent where a denylist is
    not. A device whose type the probe did not report fails the filter rather
    than being assumed discrete.

    WHEN NO GPU-TYPE DEVICE IS PRESENT THE LIST IS RETURNED UNCHANGED. An
    iGPU-only box (a very common laptop) has llama.cpp fall back to its single
    integrated GPU as device 0, which is exactly what this inventory already
    numbers 0, so the two agree and a load works. Returning an empty list there
    would hide a working device behind a "no GPU here" reading. Identifying an
    IGPU device POSITIVELY would need the unstable enum value above."""
    from localm.inference.backends.llamacpp._loader import GGML_DEV_TYPE_GPU
    gpus = [d for d in devices
            if isinstance(d, dict) and d.get("type") == GGML_DEV_TYPE_GPU]
    if not gpus:
        return list(devices)
    return [{**d, "index": i} for i, d in enumerate(gpus)]


def _cards_by_number() -> Optional[dict]:
    """``{number: name}`` of the cards in the numbers the settings use, None when they
    cannot be told now, as for a reading of one card where the runtime lists more. Asks the driver or
    the runtime."""
    from localm.runtime_choice import short_card
    if _native_gpu_index_space_is_opaque():
        gpus = native_gpu_devices()
    else:
        gpus, status = list_gpus(return_status=True, wait_for_inflight=True)
        if (status != GPU_PROBE_OK or any(map(_own_numbering, gpus))
                or (len(gpus) == 1 and len(native_gpu_devices() or []) > 1)):
            gpus = None
    return {g["index"]: short_card(str(g.get("name") or "")) for g in gpus} if gpus else None


_last_card_ids: Optional[dict] = None    # the NVIDIA cards settle_gpu_choice last saw


def _ids_by_number(ids: dict) -> dict:
    """What tells each card from an equal one, in the numbers of :func:`_cards_by_number`: its UUID from
    *ids* (``card_code.nvidia_ids``), else its slot as ``pci:<bus>``. A card whose bus is not known or is
    shared has none."""
    gpus = (native_gpu_devices() or []) if _native_gpu_index_space_is_opaque() else listed_gpus()
    buses = [_bus_of(g) for g in gpus]
    return {g["index"]: ids.get(bus) or f"pci:{bus:02x}" for g, bus in zip(gpus, buses, strict=True)
            if bus is not None and buses.count(bus) == 1}


def settle_gpu_choice() -> None:
    """:func:`localm.gpu_choice.settle` with this PC's cards and runtime. A change of the NVIDIA cards
    since the last call has the cards listed anew. Can take seconds."""
    global _last_card_ids
    if not gpu_choice.is_made():
        return
    from localm.card_code import nvidia_ids
    ids = nvidia_ids()
    if _last_card_ids is not None and ids != _last_card_ids:
        request_gpu_reenumeration()
    _last_card_ids = ids
    namer = ("driver" if not _native_gpu_index_space_is_opaque() else
             "vulkan" if _native_backend_has_vulkan() else "sycl")
    gpu_choice.settle(_cards_by_number, (_native_backend_ggml_names(), ids), lambda: _ids_by_number(ids), namer)


def cards_to_choose() -> list:
    """``[{"number", "name", "total"?}]`` of the cards that are there, in the numbers of the settings, or
    of the runtime when those cannot be told now; [] when that lists none. Asks the driver or the runtime."""
    from localm.runtime_choice import short_card
    names, own = _cards_by_number(), _native_gpu_index_space_is_opaque()
    gpus = (native_gpu_devices() or []) if own or names is None else listed_gpus()
    if names is None:
        names = {g["index"]: short_card(str(g.get("name") or "")) for g in gpus}
    return [{"number": g["index"], "name": names[g["index"]], **({"total": g["total"]} if g.get("total") else {})}
            for g in gpus if g.get("index") in names]


def choose_card(number: Optional[int]) -> None:
    """:func:`localm.gpu_choice.choose` for a card of :func:`cards_to_choose`, None for every card. Where
    the numbers of the settings cannot be told now, the card is kept by its id and its name in the
    runtime's list."""
    global _unclear_choice
    _unclear_choice = None
    if number is None or _cards_by_number():
        return gpu_choice.choose(number)
    from localm.card_code import nvidia_ids
    from localm.runtime_choice import short_card
    uuids, listed, mine = nvidia_ids(), {}, ("", "")
    for g in native_gpu_devices() or []:
        bus, name = _bus_of(g), short_card(str(g.get("name") or ""))
        ident = "" if bus is None else uuids.get(bus) or f"pci:{bus:02x}"
        listed[ident or f"at:{g['index']}"] = name
        if g["index"] == number:
            mine = (name, ident)
    gpu_choice.choose(number, *mine, listed)


def missing_cards_refusal() -> Optional[str]:
    """The sentence a load is refused with when every card the person chose is missing
    (``gpu_choice.refusal`` of :func:`missing_cards`) or, also when asked once more, it cannot be told
    which card one is (``gpu_choice.untold``), else None. Brings the choice up to the cards first. Can
    take seconds."""
    settle_gpu_choice()
    if gpu_choice.untold():
        request_gpu_reenumeration()
        list_gpus(wait_for_inflight=True)
        settle_gpu_choice()
    gone = missing_cards()
    if gone:
        return gpu_choice.refusal(gone)
    untold = gpu_choice.untold()
    return _unclear_refusal(untold) if untold else None


def _unclear_refusal(chosen: list) -> str:
    """The sentence a load is refused with when it cannot be told which cards the numbers *chosen* are."""
    return (f"LocaLM cannot tell right now which graphics {'card is' if len(chosen) == 1 else 'cards are'} "
            + " and ".join(f"GPU {i}" for i in chosen) + ". Nothing was started on another card.")


_unclear_choice: Optional[list] = None      # the chosen numbers the last load was refused for as not told


def _why_not_told(chosen: list, cfg: dict) -> str:
    """Why it cannot be told which cards the numbers *chosen* are, with other cards there, "" when it can
    or one card alone is known. *cfg*: the settings with *chosen* as gpu_split_indices. Raises
    GpuSplitConfigError for graphics inside the processor. Asks the driver and the runtime."""
    readings = last_gpu_reading() or []
    devices, reason = gguf_split_devices(cfg, gpus=readings or None, wait_for_inflight=True, least=1)
    if devices or any(known in reason for known in _CHOICE_IS_CLEAR):
        return ""
    gone = any(map(_own_numbering, readings)) and _on_the_runtimes_list(chosen) == []
    if not gone and len(chosen) == 1 and single_gpu_placement(cfg, wait_for_inflight=True) is not None:
        return ""
    known = max(len(_engine_devices(readings)), len(native_gpu_devices() or []))
    return reason if known > len(chosen) or gone else ""


def unclear_cards() -> list:
    """The news (as of :func:`missing_cards`, with ``unclear``) of the chosen cards of which it cannot be
    told which they are (``gpu_choice.untold``, or the last load was refused for it), [] otherwise, after
    another choice and once they can be told."""
    from localm.config import load_config
    global _unclear_choice
    if gpu_choice.untold():
        settle_gpu_choice()
    if untold := gpu_choice.untold():
        return _unclear_news(untold)
    cfg, chosen = load_config(), _unclear_choice
    if not chosen or chosen != (cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]):
        return []
    try:
        if not _why_not_told(chosen, dict(cfg, gpu_split_indices=chosen, gpu_split_ratios=None)):
            _unclear_choice = None
            return []
    except GpuSplitConfigError:
        _unclear_choice = None
        return []
    return _unclear_news(chosen)


def _unclear_news(chosen: list) -> list:
    """The entries of :func:`unclear_cards` for the numbers *chosen*."""
    from localm.config import load_config
    names = (load_config().get("gpu_choice") or {}).get("names") or {}
    return [{"number": n, "card": names.get(str(n), ""), "missing": n, "unclear": True} for n in chosen]


def unusable_choice_refusal() -> Optional[str]:
    """The sentence a llama.cpp load is refused with when other cards are there and none of the chosen
    ones can take it: llama.cpp cannot compute on them (:func:`left_out_cards`), one is graphics inside
    the processor, or which card a chosen number is cannot be told this time, also not when asked once
    more, though it was told before (``gpu_choice`` keeps their names or ids). None when one can, when nothing
    is chosen, where one card alone is known and where the numbers were never told. Asks the engine and
    the driver; can take seconds."""
    from localm.config import load_config
    global _unclear_choice
    _unclear_choice = None
    cfg = load_config()
    ticked, main = cfg.get("gpu_split_indices"), cfg.get("main_gpu_index")
    chosen = list(ticked) if isinstance(ticked, (list, tuple)) and ticked else [main]
    if chosen == [None]:
        return None
    nothing = "Nothing was started on another card."
    if left_out_note() and not _native_gpu_index_space_is_opaque():
        out = left_out_cards(_placement_reading(None, True))
        if all(i in out for i in chosen):
            return " ".join([*(out[i].sentence() for i in chosen), nothing])
    alone = dict(cfg, gpu_split_indices=chosen, gpu_split_ratios=None)
    try:
        why = _why_not_told(chosen, alone)
        if why and _never_told(chosen, cfg):
            logger.warning("which cards the chosen numbers %r are was never told: %s", chosen, why)
            return None
        if why:
            request_gpu_reenumeration()
            list_gpus(wait_for_inflight=True)
            why = _why_not_told(chosen, alone)
    except GpuSplitConfigError as e:
        return f"{e.card} is an integrated GPU. llama.cpp does not use it while a discrete GPU is present. {nothing}"
    if not why:
        return None
    logger.warning("the chosen cards %r are not told from the others: %s", chosen, why)
    _unclear_choice = chosen
    return _unclear_refusal(chosen)


def missing_cards() -> list:
    """The news of the chosen cards (``gpu_choice.missing``) when every one that counts is missing, []
    when one is there, none was chosen or the cards cannot be told now. Where the environment hides
    cards, the chosen numbers are looked up among those it shows. Can take seconds."""
    if not gpu_choice.is_made():
        return []
    if not gpu_choice.hidden_from_outside():
        gone, every = gpu_choice.missing()
        return gone if every else []
    from localm.config import load_config
    cfg = load_config()
    chosen = list(dict.fromkeys(cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]))
    cards = _cards_by_number()
    if not cards or any(n in cards for n in chosen):
        return []
    return [{"number": n, "card": "", "missing": n} for n in chosen]


def gpu_choice_lines() -> list:
    """What a terminal says about chosen GPUs that changed or are missing, once (:func:`settle_gpu_choice`)."""
    settle_gpu_choice()
    return gpu_choice.lines()


def native_gpu_devices() -> Optional[list]:
    """Selector-shaped devices from the ACTIVE native runtime's OWN registry,
    read crash-isolated (the probe daemon - ``_loader.gpu_devices_isolated``):
    ``[{"index", "name", "total"?, "free"?}, ...]``, or ``None`` when the
    daemon/registry cannot answer this call. An empty list is a real answer
    (the runtime registers no non-CPU device).

    The ``index`` values are the index space a configured
    ``gpu_split_indices`` / ``main_gpu_index`` actually means at load time -
    on a build whose GPU index space is opaque to list_gpus() (vulkan or
    sycl - see :func:`_native_gpu_index_space_is_opaque`) the only source
    that can express it at all (:func:`list_gpus` is structurally blind to
    it). That
    is NOT simply the registry's own numbering: llama.cpp drops integrated
    GPUs whenever a discrete card exists and skips accelerators outright, so
    the raw inventory from ``_loader.native_device_inventory`` is passed
    through :func:`_llama_visible_devices` first, which keeps the devices the
    loader will really use and renumbers them into the space it indexes. See
    that helper for the upstream construction and for the
    iGPU-only case. Every consumer here wants
    that same list: the GUI selectors write these numbers into config,
    :func:`resolve_auto_split_ratios` pairs a configured index BACK to a
    device by it, and :func:`implicit_split_capacity` sums over the set.

    This is the enumeration source for the GUI's split/main-GPU SELECTORS on
    that build. NOT merged into :func:`list_gpus`: its torch/nvidia-smi index
    space feeds the torch-side reads (:func:`vram_capacity`'s per-device sums,
    :func:`gpu_split_shortfall`), and the two index spaces must never be
    mixed.

    ``name`` prefers the registry's human description ("AMD Radeon RX 6900
    XT...") over the backend's terse name ("Vulkan0"). ``total``/``free`` are
    included only when the registry reported positive bytes - the GUI drops
    its size suffix for an absent key rather than showing "0.0 GB"."""
    raw = _runtime_loader().gpu_devices_isolated()
    if raw is None:
        return None
    out = []
    for d in raw:
        try:
            entry: dict = {"index": int(d["index"])}
        except (KeyError, TypeError, ValueError):
            continue   # defensive: gpu_devices_isolated already shape-checked
        name = str(d.get("description") or "").strip() or str(d.get("name") or "").strip()
        entry["name"] = name or f"device {entry['index']}"
        for key in ("total", "free"):
            v = d.get(key)
            if isinstance(v, int) and v > 0:
                entry[key] = v
        # ggml_backend_dev_type, passed through so a caller can tell a DISCRETE
        # GPU from an integrated one or an accelerator. llama.cpp treats them
        # very differently when placing layers - it skips ACCEL entirely and
        # uses an iGPU ONLY when no discrete GPU exists - so a caller summing
        # capacity across "the devices this load will spread over" must be able
        # to filter. Absent when the probe did not report one; a caller that
        # NEEDS the distinction must then decline rather than assume.
        t = d.get("type")
        if isinstance(t, int):
            entry["type"] = t
        device_id = d.get("device_id")
        if isinstance(device_id, str) and device_id:
            entry["device_id"] = device_id
        out.append(entry)
    return _llama_visible_devices(out)


def resolve_main_gpu_index(configured, *, gpus: Optional[list] = None,
                           quiet: bool = False) -> int:
    """The GPU device index to actually use, given the user's ``main_gpu_index``
    config value.

    None (not configured) resolves to device 0 - today's behaviour - with no
    detection work done at all. An explicitly configured index is validated
    against the devices ``list_gpus()`` (or the injected *gpus*, for tests)
    currently sees: an index that does not match any of them is a real
    problem (silently substituting the wrong GPU, or handing llama.cpp's
    native loader an index past the end of its device array, is worse than
    device 0), so it is surfaced as a WARNING and swapped for device 0 rather
    than trusted blindly.

    An index above ``_MAX_GPU_SPLIT_INDEX`` is rejected unconditionally, the
    same sanity ceiling :func:`resolve_gpu_split` applies to its indices -
    checked BEFORE any device-membership branching below, so it still applies
    when detection is unmeasurable or skipped (see next paragraph).

    When detection itself is unmeasurable (``list_gpus()`` returns nothing -
    no torch, no nvidia-smi) OR the active native backend's own device
    enumeration is opaque to list_gpus() (vulkan or sycl - see
    :func:`_native_gpu_index_space_is_opaque`), the configured index cannot be
    cross-checked against a reliable, backend-matching device list either
    way; it is passed through unchecked (aside from the ceiling above) rather
    than discarding an explicit user choice we have no way to disprove (the
    same documented boundary as the Windows-registry VRAM fallback)."""
    if configured is None:
        return 0
    try:
        idx = int(configured)
    except (TypeError, ValueError):
        logger.warning("main_gpu_index=%r is not a valid integer; using device 0",
                       configured)
        return 0
    if idx < 0:
        logger.warning("main_gpu_index=%d is negative; using device 0", idx)
        return 0
    if idx > _MAX_GPU_SPLIT_INDEX:
        logger.warning(
            "main_gpu_index=%d is above the sanity ceiling (%d); using device 0",
            idx, _MAX_GPU_SPLIT_INDEX)
        return 0
    if idx == 0:
        return 0   # the native default anyway - no need to enumerate devices
    if gpus is None:
        gpus = list_gpus()
    # Check membership by the "index" field, NOT list position: a device that
    # fails to report (list_gpus() skips it rather than hide the rest) leaves a
    # gap, so "idx < len(gpus)" alone could wrongly wave through an idx that
    # does not actually correspond to any detected device. Skipped entirely
    # when the active backend's index space is opaque to list_gpus() (vulkan
    # or sycl): a non-empty result here does not mean it is authoritative for
    # THIS backend's index space.
    if gpus and not _index_space_unmatched(gpus) and not any(
            g.get("index") == idx for g in gpus):
        (logger.debug if quiet else logger.warning)(
            "main_gpu_index=%d does not match any of the %d GPU(s) detected "
            "right now; falling back to device 0", idx, len(gpus))
        return 0
    return idx


def apply_main_gpu(mp, *, config: Optional[dict] = None,
                   slot: Optional[int] = None) -> None:
    """Set ``mp.main_gpu`` from the configured ``main_gpu_index``, validated via
    :func:`resolve_main_gpu_index`. Leaves the native default (0, set by
    ``llama_model_default_params()``) untouched when unset. Shared by the
    llama.cpp chat backend and the embedder so both native-load call sites
    honour the same selection with the same fallback/warning behaviour.

    *slot*, when given, is ``main_gpu_index`` already resolved by the parent
    as a device in llama.cpp's own numbering (:class:`SplitPlacement`); it is
    written as-is and the config is not read."""
    if slot is not None:
        mp.main_gpu = int(slot)
        return
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    configured = cfg.get("main_gpu_index")
    if configured is None:
        return
    mp.main_gpu = resolve_main_gpu_index(configured)


# llama.cpp's LLAMA_SPLIT_MODE_LAYER (see llamacpp/_structs.py / _abi.py's
# split_mode notes: 0=NONE/single-GPU, 1=LAYER, 2=ROW, 3=TENSOR). LAYER splits
# whole layers across devices proportional to tensor_split - the right default
# for "spread a too-big model over N cards" (as opposed to ROW/TENSOR, which
# split individual tensors and generally need fast inter-GPU interconnect to
# be worthwhile).
_LLAMA_SPLIT_MODE_LAYER = 1
# llama.cpp's LLAMA_SPLIT_MODE_NONE: the load uses only device ``main_gpu``.
_LLAMA_SPLIT_MODE_NONE = 0

# Fallback tensor_split array capacity when llama_max_devices() cannot be
# probed (an older build without the symbol). Matches LLAMA_MAX_DEVICES from
# the pre-dynamic-backend-registry era this build's own _structs.py docstring
# says it predates. tensor_split is a raw `const float*` with no length of its
# own, so under-allocating would be a genuine out-of-bounds read - this is a
# best-effort safety net, not a verified value (no multi-GPU hardware or
# provisioned native runtime was available to confirm it against the actual
# bundled build; see apply_gpu_split).
_TENSOR_SPLIT_FALLBACK_CAPACITY = 16

# Sanity ceiling for a gpu_split_indices entry - no real machine has anywhere
# near this many GPU devices, so an index above it is a config error, never a
# legitimate one. Bounds the ctypes tensor_split allocation apply_gpu_split
# eventually drives: without this, [0, 500000] would attempt a 500,001-element
# allocation before the native loader is ever invoked. settings_schema.py's
# MAX_GPU_SPLIT_INDEX applies the same value at config WRITE time; this is the
# independent check at READ time, so a hand-edited config.json that bypasses
# schema validation entirely is still bounded here.
#
# Also used by resolve_main_gpu_index below to bound a single main_gpu_index:
# the same sanity reasoning applies to one device index as to a list of them,
# and both values reach the identical ctypes.c_int32 main_gpu field.
_MAX_GPU_SPLIT_INDEX = 127


def resolve_gpu_split(configured_indices, configured_ratios=None, *,
                       gpus: Optional[list] = None) -> list:
    """Validate a configured multi-GPU split (``gpu_split_indices`` /
    ``gpu_split_ratios``) against the devices ``list_gpus()`` (or the injected
    *gpus*, for tests) currently sees, returning ``[(index, ratio), ...]``
    ready to write into ``tensor_split``.

    Mirrors :func:`resolve_main_gpu_index`'s posture: an index that does not
    match a currently-detected device is dropped with a WARNING rather than
    trusted blindly - a stale config referencing a since-removed GPU does not
    mis-target VRAM or crash a load. Duplicate indices keep their first
    occurrence. Fewer than 2 valid indices after validation means "no
    explicit split" (returns ``[]``): llama.cpp's own default, an implicit
    layer split over every GPU, unless a GGUF chat load runs on the one device
    a 1-entry list names (:func:`single_gpu_load_slot`). This validation is
    SKIPPED (indices pass through unchecked)
    when the active native backend's device enumeration is opaque to
    list_gpus() - see :func:`_native_gpu_index_space_is_opaque` (vulkan or
    sycl): list_gpus() cannot see those devices, so on such a backend a
    non-empty result here is not authoritative: acting on it collapses a
    configured split to single-device and replaces the user's
    ``gpu_split_ratios`` with llama.cpp's own unrelated auto-split.

    ``configured_ratios``, when given, must be the SAME LENGTH as
    ``configured_indices`` (before validation) to be honoured - a length
    mismatch is a real misconfiguration (WARNED), not something to silently
    truncate/pad, so it falls back to an equal split across the surviving
    indices. ``None`` (or any non-positive entry) also means an equal split;
    llama.cpp treats tensor_split entries as relative proportions, not values
    that must sum to 1, so "equal" here is simply the same weight per device.
    """
    if not configured_indices:
        return []
    try:
        raw_indices = [int(i) for i in configured_indices]
    except (TypeError, ValueError):
        logger.warning(
            "gpu_split_indices=%r is not a list of integers; ignoring the "
            "split (single-GPU behavior)", configured_indices)
        return []
    if any(i < 0 for i in raw_indices):
        logger.warning(
            "gpu_split_indices=%r contains a negative index; ignoring the "
            "split (single-GPU behavior)", configured_indices)
        return []
    if any(i > _MAX_GPU_SPLIT_INDEX for i in raw_indices):
        logger.warning(
            "gpu_split_indices=%r contains an index above the sanity ceiling "
            "(%d); ignoring the split (single-GPU behavior)",
            configured_indices, _MAX_GPU_SPLIT_INDEX)
        return []

    seen: set = set()
    deduped: list = []
    for i in raw_indices:
        if i not in seen:
            seen.add(i)
            deduped.append(i)

    if gpus is None:
        gpus = list_gpus()
    if gpus and not _index_space_unmatched(gpus):
        known = {g.get("index") for g in gpus}
        valid = [i for i in deduped if i in known]
        dropped = [i for i in deduped if i not in known]
        if dropped:
            from localm.gpu_choice import named
            logger.warning(
                "gpu_split_indices contains %d device(s) not currently "
                "detected (%s); dropping them from the split",
                len(dropped), named(dropped))
    else:
        # Detection unmeasurable (no torch, no nvidia-smi) OR the active
        # native backend's index space is opaque to list_gpus() (vulkan or
        # sycl - list_gpus() cannot see those devices, so a non-empty result
        # here would not be authoritative for this backend's index space):
        # same boundary as resolve_main_gpu_index -
        # no cross-check is possible either way, so the configured indices pass
        # through unchanged.
        valid = deduped

    if len(valid) < 2:
        return []

    ratios: Optional[list] = None
    if configured_ratios:
        try:
            raw_ratios = [float(r) for r in configured_ratios]
        except (TypeError, ValueError):
            raw_ratios = None
        if raw_ratios is not None and any(r <= 0 for r in raw_ratios):
            raw_ratios = None
        if raw_ratios is not None and len(raw_ratios) == len(raw_indices):
            # Re-pair by ORIGINAL position so a ratio still lines up with its
            # index even when another index was dropped/de-duped above.
            by_index = dict(zip(raw_indices, raw_ratios, strict=True))
            ratios = [by_index[i] for i in valid]
        else:
            logger.warning(
                "gpu_split_ratios (%d entries) does not match gpu_split_indices "
                "(%d entries); falling back to an equal split",
                len(configured_ratios), len(raw_indices))

    if ratios is None:
        ratios = [1.0] * len(valid)

    return list(zip(valid, ratios, strict=True))


def single_gpu_index(configured_indices, *, gpus: Optional[list] = None,
                     quiet: bool = False) -> Optional[int]:
    """The device a 1-entry ``gpu_split_indices`` names, or ``None`` when the
    value is not a 1-entry list or its index is unusable.

    Validated like one :func:`resolve_gpu_split` entry: a non-integer,
    negative or above-ceiling index, or one that is not among the devices
    ``list_gpus()`` (or the injected *gpus*) detects, is WARNED (at debug with
    *quiet*) and answers ``None``. Detection is skipped when it is
    unmeasurable or the native index space is opaque
    (:func:`_native_gpu_index_space_is_opaque`)."""
    if not isinstance(configured_indices, (list, tuple)) or len(configured_indices) != 1:
        return None
    log = logger.debug if quiet else logger.warning
    try:
        idx = int(configured_indices[0])
    except (TypeError, ValueError):
        log("gpu_split_indices=%r is not a list of integers; ignoring it",
            configured_indices)
        return None
    if idx < 0 or idx > _MAX_GPU_SPLIT_INDEX:
        log("gpu_split_indices=%r names an index outside 0..%d; ignoring it",
            configured_indices, _MAX_GPU_SPLIT_INDEX)
        return None
    if gpus is None:
        gpus = list_gpus()
    if gpus and not _index_space_unmatched(gpus) and not any(
            g.get("index") == idx for g in gpus):
        log("gpu_split_indices names device %d, which is not one of the %d "
            "GPU(s) detected right now; ignoring it", idx, len(gpus))
        return None
    return idx


def _llama_engine():
    """The llama.cpp build a load uses now (``card_family.engine``), or None."""
    from localm.setup_llama import card_family, runtime_in_use
    folder = runtime_in_use()["dir"]
    return card_family.engine(folder) if folder else None


def left_out_cards(devices) -> dict:
    """``{index: card_code.Unfit}`` of the cards of GPU reading *devices* the installed llama.cpp
    cannot compute on, by PCI bus, as the last load found them (:func:`left_out_note`)."""
    buses = {g.get("pci_bus_id"): g.get("index") for g in devices or [] if isinstance(g, dict)}
    if len(buses) < 2:
        return {}
    from localm.card_code import unfit_cards
    return {buses[c.bus]: c for c in unfit_cards(_llama_engine()) if c.bus in buses}


def left_out_sentences() -> list:
    """Asks which cards the installed llama.cpp cannot compute on (blocks): a sentence for each,
    or the one that says why the cards could not be told apart."""
    from localm import card_code
    found = card_code.answer(_llama_engine(), ask=True, kept=False)
    return ([card_code.Unfit(*c).sentence() for c in found.get("unfit", [])]
            or [note for note in [found.get("note")] if note])


def left_out_note() -> str:
    """At the start of a llama.cpp load: ask which cards the engine cannot compute on (blocks);
    the sentences about those the saved split or main GPU names, or ""."""
    from localm import card_code, config
    found = card_code.answer(_llama_engine(), ask=True, kept=False)
    if not found.get("unfit"):
        return found.get("note", "")
    cfg, readings = config.load_config(), _placement_reading(None, True)
    if llama_settings(cfg, readings) is cfg:
        return ""
    named = [*(cfg.get("gpu_split_indices") or []), cfg.get("main_gpu_index")]
    return " ".join(c.sentence() for i, c in left_out_cards(readings).items() if i in named)


def llama_settings(config: Optional[dict] = None, gpus: Optional[list] = None, ask: bool = False) -> dict:
    """The settings a llama.cpp load is planned with: *config* (the saved ones when None)
    without the :func:`left_out_cards` of reading *gpus* (else :func:`last_gpu_reading`): off
    gpu_split_indices with their shares, and as main_gpu_index the first other card. A
    main_gpu_index that is the only choice is the only entry of gpu_split_indices, unless it is one of
    those cards or the reading has a single card and the runtime lists none of its own. *config* itself when nothing of this applies, or the
    reading numbers the cards its own way. With *ask* the cards are asked first when no load did so
    yet (blocks)."""
    from localm.card_code import answer
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    if ask and answer(_llama_engine(), ask=True).get("unfit"):
        gpus = _placement_reading(gpus, True)
    split, main = cfg.get("gpu_split_indices"), cfg.get("main_gpu_index")
    if not split and main is None:
        return cfg
    readings = gpus or last_gpu_reading() or []
    out = {} if any(_own_numbering(g) for g in readings) else left_out_cards(readings)
    chosen = list(split) if isinstance(split, (list, tuple)) else []
    if not split and main not in out and (len(readings) != 1 or _native_gpu_index_space_is_opaque()):
        return dict(cfg, gpu_split_indices=[main], gpu_split_ratios=None)
    if not out.keys() & {*chosen, main}:
        return cfg
    stay, shares = [p for p, i in enumerate(chosen) if i not in out], cfg.get("gpu_split_ratios")
    cfg = dict(cfg, gpu_split_indices=[chosen[p] for p in stay] or None)
    if main in out:
        cfg["main_gpu_index"] = _engine_devices(readings)[0].get("index")
    if isinstance(shares, (list, tuple)) and len(shares) == len(chosen):
        cfg["gpu_split_ratios"] = [shares[p] for p in stay] or None
    return cfg


def main_gpu_of_its_own(saved: dict, planned: dict) -> int:
    """The main GPU of a load that gets no placement from *planned* (:func:`llama_settings` of *saved*):
    the saved main_gpu_index where it was the only choice and still is, else 0."""
    main = saved.get("main_gpu_index")
    return main if main is not None and not saved.get("gpu_split_indices") and planned.get("main_gpu_index") == main else 0


def picture_cards(devices: list, settings: dict) -> list:
    """*devices* (a GPU reading) without the cards the installed stable-diffusion.cpp cannot
    compute on, when it is the ``native_engine`` of media *settings*; else *devices*."""
    if settings.get("native_engine") != "sdcpp":
        return devices
    from localm.card_code import unfit_cards
    from localm.media.sdcpp import runtime
    found = runtime.resolve((settings.get("native") or {}).get("runtime") or "auto")
    out = {c.bus for c in unfit_cards(runtime.card_engine(found.path), ask=True)} if found else {}
    return [g for g in devices if g.get("pci_bus_id") not in out] or devices


def _lone_discrete_gpu_index(readings, as_saved: bool = False) -> Optional[int]:
    """The ``index`` of the only discrete GPU in a torch reading of 2+ GPUs
    whose other entries are integrated GPUs llama.cpp leaves out
    (:func:`_llama_visible_torch_devices`), or the first GPU beside
    :func:`left_out_cards` (unless *as_saved*), else ``None``."""
    if not isinstance(readings, list) or len(readings) < 2:
        return None
    kept = (_llama_visible_torch_devices if as_saved else _engine_devices)(readings)
    if len(kept) != 1 and (as_saved or not left_out_cards(readings)):
        return None
    idx = kept[0].get("index") if isinstance(kept[0], dict) else None
    return idx if isinstance(idx, int) else None


def load_spans_several_gpus(config: dict, torch_device_count: int) -> bool:
    """True when a GGUF load under *config* spreads over 2+ GPUs: a
    ``gpu_split_indices`` that is not a 1-entry list, or none configured and
    llama.cpp's default layer split covering 2+ devices. Those devices are the
    ones :func:`_llama_visible_torch_devices` keeps of the last completed
    :func:`list_gpus` reading, or, with no reading, the *torch_device_count*
    devices torch sees. Never probes."""
    configured = llama_settings(config).get("gpu_split_indices")
    if configured:
        return not (isinstance(configured, (list, tuple)) and len(configured) == 1)
    readings = [g for g in (last_gpu_reading() or []) if isinstance(g, dict)]
    if readings:
        return len(_engine_devices(readings)) >= 2
    return torch_device_count >= 2


def resolve_load_gpu_index(config: Optional[dict] = None, *,
                           gpus: Optional[list] = None, quiet: bool = False, as_saved: bool = False) -> int:
    """The device a GGUF load's single-device VRAM readings are taken from, in
    the numbering of :func:`list_gpus`:

    1. the one device a 1-entry ``gpu_split_indices`` names
       (:func:`single_gpu_index`);
    2. with neither ``gpu_split_indices`` nor ``main_gpu_index`` configured,
       the only discrete GPU of a reading whose other GPUs are integrated
       ones llama.cpp leaves out
       (:func:`_lone_discrete_gpu_index`; the reading is *gpus*, else
       :func:`last_gpu_reading`, so this step never probes);
    3. :func:`resolve_main_gpu_index` of the configured ``main_gpu_index``.

    *gpus*, when given, is the reading every step validates against. With
    *quiet* the warnings of steps 1 and 3 are logged at DEBUG. The answer is a
    device number of torch or llama.cpp, so it is never taken from a reading
    numbered by the Linux driver files (:data:`GPU_NUMBERING_DRIVER`): step 2 skips
    such a reading, and a configured number comes back unchanged. To pick the
    entry of a reading, use :func:`load_gpu_entry`. *as_saved* takes *config* as it is, with
    the cards llama.cpp leaves out (:func:`left_out_cards`)."""
    cfg = config if as_saved and config else llama_settings(config, gpus)
    configured = cfg.get("gpu_split_indices")
    single = single_gpu_index(configured, gpus=gpus, quiet=quiet)
    if single is not None:
        return single
    if not configured and cfg.get("main_gpu_index") is None:
        own = gpus if gpus is not None else last_gpu_reading()
        lone = None if _driver_numbered(own) else (
            _lone_discrete_gpu_index(own, True) if as_saved else _lone_discrete_gpu_index(own))
        if lone is not None and not _native_gpu_index_space_is_opaque():
            return lone
    return resolve_main_gpu_index(cfg.get("main_gpu_index"), gpus=gpus, quiet=quiet)


class GpuSplitConfigError(RuntimeError):
    """A configured ``gpu_split_indices`` names a GPU llama.cpp does not load
    on, proven against the runtime's own device list. The message says which
    GPU and what to change, *card* names the GPU."""
    card: str = ""


class SplitPlacement(NamedTuple):
    """A GGUF load's GPU placement resolved by the parent, in llama.cpp's own
    device numbering, handed to the worker as ``gpu_split_ratios`` and
    ``main_gpu``.

    ``mapping`` is ``{llama.cpp device: share}``: one entry loads on that
    device alone (``LLAMA_SPLIT_MODE_NONE``), two or more write that
    ``tensor_split``, and an empty mapping keeps llama.cpp's default split.
    ``main_gpu`` is ``main_gpu_index`` as a llama.cpp device, or ``None`` when
    the worker reads it from the config (not configured)."""
    mapping: dict
    main_gpu: Optional[int]


def _integrated_gpu_refusal(index: int, reading: Optional[dict]) -> GpuSplitConfigError:
    """The :class:`GpuSplitConfigError` for a split that names integrated GPU
    *index* (*reading* is its :func:`list_gpus` entry)."""
    name = (reading or {}).get("name") or f"GPU {index}"
    refusal = GpuSplitConfigError(
        f"gpu_split_indices includes GPU {index} ({name}), an integrated GPU. "
        f"llama.cpp does not use an integrated GPU while a discrete GPU is "
        f"present, so this split cannot be loaded as configured. Untick GPU "
        f"{index} under Split across GPUs in Settings, or set gpu_split_indices "
        f"without it.")
    refusal.card = f"GPU {index} ({name})"
    return refusal


def _torch_llama_numbering(readings: list) -> tuple[Optional[dict], str]:
    """``({torch index: llama.cpp device}, "")`` for every GPU of torch
    reading *readings* that llama.cpp's device list holds, or
    ``(None, reason)`` when neither numbering below is proven.

    The runtime's own registry is read once. The first numbering is
    llama.cpp leaving out the integrated GPUs beside a discrete one
    (:func:`_llama_visible_torch_devices`, renumbered in order); the second is
    llama.cpp keeping every GPU, each torch index being its own llama.cpp
    device. A numbering is proven when the reading passes
    :func:`_torch_split_slots`'s checks and the registry's GPU-type devices
    match it in count and per-position total memory
    (:func:`_totals_mismatch`). Beside :func:`left_out_cards`, :func:`_llama_slots` matches them."""
    kept = _engine_devices(readings)
    if len(kept) < len(_llama_visible_torch_devices(readings)):
        if any(_own_numbering(g) for g in readings):
            return None, _own_numbering_text(readings)
        slots, reason = _llama_slots(kept, readings)
        return slots and {i: s[0] for i, s in slots.items()}, reason
    out, reason = _torch_split_slots(kept, readings, check_runtime=False,
                                     check_free_scope=False)
    if out is None:
        return None, reason
    registry = _runtime_device_registry()
    if registry is None:
        return None, "the llama.cpp runtime's device list could not be read"
    native = _registry_gpus(registry)
    reason = _totals_mismatch(out, native)
    if not reason:
        return {d.get("index"): p for p, d in enumerate(kept)}, ""
    every = sorted(readings, key=lambda d: d.get("index"))
    if len(kept) != len(readings) and all(isinstance(d.get("total"), int) for d in every) \
            and not _totals_mismatch([{"total": d["total"]} for d in every], native):
        return {d.get("index"): d.get("index") for d in every}, ""
    return None, reason


def _is_identity(slot_of: dict, readings: list) -> bool:
    """Whether *slot_of* holds every GPU of *readings* and each torch index is
    its own llama.cpp device (llama.cpp keeps every GPU torch reports). See
    test_a_trailing_integrated_gpu_is_still_left_out."""
    return len(slot_of) == len(readings) and all(t == s for t, s in slot_of.items())


def _primary_slot(cfg: dict, readings: list, slot_of: dict,
                  used: list) -> Optional[int]:
    """The ``main_gpu`` to hand the worker for a load on llama.cpp devices
    *used* (non-empty, in order), *slot_of* mapping the torch indices of
    *readings* to llama.cpp devices.

    ``None`` when ``main_gpu_index`` is not configured. Otherwise the
    configured GPU's llama.cpp device when it is one of *used*, else
    ``used[0]``. A configured GPU llama.cpp does not use, or one outside
    *used*, is WARNED with its torch index (the number ``localm gpus`` and the
    GUI show); an index :func:`resolve_main_gpu_index` rejects (it warns)
    answers ``used[0]`` with no further warning."""
    configured = cfg.get("main_gpu_index")
    if configured is None:
        return None
    first = used[0]
    gpu_of = {s: t for t, s in slot_of.items()}
    idx = resolve_main_gpu_index(configured, gpus=readings)
    try:
        wanted = int(configured)
    except (TypeError, ValueError):
        wanted = None
    if wanted != idx:
        return first
    slot = slot_of.get(idx)
    if slot is None:
        logger.warning("main_gpu_index=%d is an integrated GPU, which llama.cpp "
                       "does not use beside a discrete GPU; GPU %s is the primary "
                       "instead", idx, gpu_of.get(first, first))
        return first
    if slot not in used:
        logger.warning("main_gpu_index=%d is not one of the GPUs this load uses "
                       "(%s); GPU %s is the primary instead", idx,
                       ", ".join(str(gpu_of.get(s, s)) for s in used),
                       gpu_of.get(first, first))
        return first
    return slot


def _placement_reading(gpus: Optional[list], wait_for_inflight: bool) -> list:
    """The torch reading a placement is numbered from: *gpus* when it holds a
    GPU, else :func:`last_gpu_reading`, else a probe's reading (fresh, or the
    last-known-good a timed-out or busy probe serves); ``[]`` when none
    holds a GPU."""
    if gpus:
        return list(gpus)
    last = last_gpu_reading()
    if last:
        return last
    readings, _status = _list_gpus_reading(wait_for_inflight=wait_for_inflight)
    return list(readings or [])


def _never_told(numbers: list, cfg: dict) -> bool:
    """Whether the settings keep no name or id of a card for one of *numbers*."""
    kept = cfg.get("gpu_choice") or {}
    known = {**(kept.get("listed") or {}), **(kept.get("ids") or {}), **(kept.get("names") or {})}
    return not all(known.get(str(n)) for n in numbers)


def untold_spread(planned: dict, placement: Optional[SplitPlacement], read: bool) -> list:
    """The chosen card numbers of a chat load that may go over more cards than these because they cannot
    be matched: no GPU reading (*read* False), a card never told (:func:`_never_told`) and no *placement*
    that holds the load to them, with more cards on the runtime's list. Else []."""
    chosen = list(planned.get("gpu_split_indices") or [])
    held = bool(placement.mapping) if placement is not None else len(chosen) > 1
    if read or held or not chosen or not _never_told(chosen, planned):
        return []
    return chosen if len(native_gpu_devices() or []) > len(chosen) else []


def single_gpu_placement(config: Optional[dict] = None, *,
                         wait_for_inflight: bool = False) -> Optional[SplitPlacement]:
    """The :class:`SplitPlacement` that loads on the one device a 1-entry
    ``gpu_split_indices`` names (``mapping`` = ``{llama.cpp device: 1.0}``),
    or ``None`` when the setting is not a 1-entry list or the device's
    position in llama.cpp's own device list cannot be proven.

    On a build whose index space is opaque (vulkan or sycl) the configured
    index is already the native number and must be one of
    :func:`native_gpu_devices`; ``main_gpu`` is then ``None``. Otherwise it is
    a torch index (:func:`single_gpu_index`) numbered by
    :func:`_torch_llama_numbering` from the probe's reading (fresh or the
    last-known-good it serves); ``main_gpu`` is :func:`_primary_slot` for
    that one device. A position that cannot be proven is logged at INFO.

    Raises :class:`GpuSplitConfigError` when the numbering is proven and the
    device is an integrated GPU llama.cpp leaves out. Never raises
    otherwise."""
    configured = None
    try:
        cfg = llama_settings(config)
        configured = cfg.get("gpu_split_indices")
        if not isinstance(configured, (list, tuple)) or len(configured) != 1:
            return None
        if _native_gpu_index_space_is_opaque():
            idx = single_gpu_index(configured, gpus=[])
            if idx is None:
                return None
            native = native_gpu_devices()
            if native is not None and not any(d.get("index") == idx for d in native):
                reason = f"llama.cpp lists no device {idx}"
            else:
                return SplitPlacement({idx: 1.0}, None)
        else:
            readings, status = _list_gpus_kw(return_status=True,
                                             wait_for_inflight=wait_for_inflight)
            if not readings:
                reason = f"no GPU reading (probe status {status})"
            else:
                configured = llama_settings(cfg, readings).get("gpu_split_indices")
                idx = single_gpu_index(configured, gpus=readings)
                if idx is None:
                    return None
                slot_of, reason = _torch_llama_numbering(readings)
                entry = next((g for g in readings if g.get("index") == idx), None)
                if slot_of is not None and idx not in slot_of and entry is not None:
                    raise _integrated_gpu_refusal(idx, entry)
                if slot_of is not None and entry is None:
                    slot_of, reason = None, f"no GPU has the number {idx}"
                if slot_of is not None:
                    pos = slot_of[idx]
                    logger.info("gpu_split_indices=%r: loading on GPU %d only "
                                "(llama.cpp device %d)", configured, idx, pos)
                    return SplitPlacement(
                        {pos: 1.0}, _primary_slot(cfg, readings, slot_of, [pos]))
    except GpuSplitConfigError:
        raise
    except Exception as e:
        reason = f"the check failed ({type(e).__name__}: {e})"
    logger.info("gpu_split_indices=%r: the GPU cannot be matched to llama.cpp's "
                "device list (%s); keeping llama.cpp's default split",
                configured, reason)
    return None


def single_gpu_load_slot(config: Optional[dict] = None, *,
                         wait_for_inflight: bool = False) -> Optional[int]:
    """The llama.cpp device :func:`single_gpu_placement` loads on, or
    ``None`` when it answers ``None``. Raises what it raises."""
    placement = single_gpu_placement(config, wait_for_inflight=wait_for_inflight)
    return next(iter(placement.mapping)) if placement is not None else None


def load_device_memory_isolated(config: Optional[dict] = None) -> Optional[tuple]:
    """``(free, total)`` bytes of the device a single-device GGUF load reads
    from (:func:`resolve_load_gpu_index`), as the active native runtime's own
    registry reports it through the crash-isolated probe daemon
    (:func:`_runtime_device_registry`), or ``None`` when that device cannot be
    named in the registry or the load does not run on one device.

    The load runs on one device when ``gpu_split_indices`` is a 1-entry list
    naming a detected GPU (:func:`single_gpu_index`), or when none is
    configured and the registry read this call lists exactly one GPU-type
    device. A split of 2+ entries, a 1-entry split that names no detected GPU,
    and 2+ GPU-type devices with no split configured (llama.cpp's default
    layer split spreads the load over all of them) answer ``None``. The free
    and total figures are always the registry's own, read this call.

    The device's registry position comes from :func:`_torch_llama_numbering`
    of the last completed :func:`list_gpus` reading (:func:`last_gpu_reading`);
    without one, a probe is taken, except in a process that has loaded the
    native runtime, which answers ``None``. A build whose GPU index space is
    opaque to list_gpus (:func:`_native_gpu_index_space_is_opaque`) answers
    ``None``. Never raises."""
    from localm.inference.backends.llamacpp import _loader
    try:
        cfg = llama_settings(config)
        configured = cfg.get("gpu_split_indices")
        if configured and not (isinstance(configured, (list, tuple))
                               and len(configured) == 1):
            return None
        readings = last_gpu_reading()
        if not readings:
            if _loader.native_lib_loaded():
                return None
            readings, _status = _list_gpus_reading(wait_for_inflight=True)
        readings = [g for g in (readings or []) if isinstance(g, dict)]
        if not readings or _native_gpu_index_space_is_opaque():
            return None
        if configured and single_gpu_index(configured, gpus=readings,
                                           quiet=True) is None:
            return None
        idx = resolve_load_gpu_index(cfg, gpus=readings, quiet=True)
        slot_of, reason = _torch_llama_numbering(readings)
        if slot_of is None or idx not in slot_of:
            logger.debug("load device memory: GPU %s cannot be placed in the "
                         "llama.cpp runtime's device list (%s)", idx,
                         reason or "llama.cpp does not use it")
            return None
        registry = _runtime_device_registry()
        native = _registry_gpus(registry) if registry is not None else []
        if not configured and len(native) != 1:
            logger.debug("load device memory: no gpu_split_indices and the "
                         "llama.cpp runtime lists %d GPUs, so the load is not "
                         "on one device", len(native))
            return None
        slot = slot_of[idx]
        if slot >= len(native):
            return None
        free, total = native[slot].get("free"), native[slot].get("total")
        if not (isinstance(free, int) and isinstance(total, int) and total > 0):
            return None
        return free, total
    except Exception as e:
        logger.debug("load device memory: the per-device reading failed (%s: %s)",
                     type(e).__name__, e)
        return None


def configured_split_placement(config: Optional[dict] = None, *,
                               ratios: Optional[list] = None,
                               gpus: Optional[list] = None,
                               wait_for_inflight: bool = False
                               ) -> Optional[SplitPlacement]:
    """The :class:`SplitPlacement` for a configured ``gpu_split_indices`` of
    2+ entries on a box where torch numbers integrated GPUs that llama.cpp's
    device list may leave out. ``None`` when the configured split applies in
    the worker unchanged: fewer than 2 entries, entries that are not
    integers, an opaque index space (vulkan or sycl), no reading holding a
    GPU after a probe that completed or was inconclusive, a reading in which
    no integrated GPU is left out, or a runtime proven to keep every GPU
    (torch's numbering is then llama.cpp's). No reading after a timed-out or
    busy probe: a WARNING and an empty mapping, ``main_gpu`` 0.

    The reading is *gpus*, else :func:`last_gpu_reading`, else a probe's
    (fresh, or the last-known-good a timed-out or busy probe serves), so a
    caller holding a reading adds no probe. It is numbered by
    :func:`_torch_llama_numbering`. Unproven: a WARNING and
    an empty mapping (llama.cpp's default split), ``main_gpu`` 0. Proven: the
    split validated by :func:`resolve_gpu_split` against the reading, with
    *ratios* (else ``gpu_split_ratios``) paired by position, renumbered into
    llama.cpp's devices (fewer than 2 surviving entries: an empty mapping);
    ``main_gpu`` is :func:`_primary_slot` for the mapped devices.

    Raises :class:`GpuSplitConfigError` when the numbering is proven and the
    split names an integrated GPU llama.cpp leaves out."""
    cfg = llama_settings(config, gpus)
    indices = cfg.get("gpu_split_indices")
    if not isinstance(indices, (list, tuple)) or len(indices) < 2:
        return None
    try:
        raw = [int(i) for i in indices]
    except (TypeError, ValueError):
        return None
    if _native_gpu_index_space_is_opaque():
        return None
    readings = list(gpus) if gpus else (last_gpu_reading() or [])
    status = GPU_PROBE_OK
    if not readings:
        readings, status = _list_gpus_reading(wait_for_inflight=wait_for_inflight)
        readings = list(readings or [])
    if not readings:
        if status in (GPU_PROBE_TIMEOUT, GPU_PROBE_BUSY):
            logger.warning("gpu_split_indices=%r: no GPU reading (probe status %s), "
                           "so the GPUs cannot be matched to llama.cpp's device "
                           "list; keeping llama.cpp's default split",
                           list(indices), status)
            return SplitPlacement({}, 0)
        return None
    if len(_engine_devices(readings)) == len(readings):
        return None
    try:
        slot_of, reason = _torch_llama_numbering(readings)
    except Exception as e:
        slot_of, reason = None, f"the check failed ({type(e).__name__}: {e})"
    if slot_of is None:
        logger.warning("gpu_split_indices=%r: the GPUs cannot be matched to "
                       "llama.cpp's device list (%s); keeping llama.cpp's default "
                       "split", list(indices), reason)
        return SplitPlacement({}, 0)
    if _is_identity(slot_of, readings):
        return None
    by_index = {g.get("index"): g for g in readings}
    integrated = next((i for i in raw if i in by_index and i not in slot_of
                       and i not in left_out_cards(readings)), None)
    if integrated is not None:
        raise _integrated_gpu_refusal(integrated, by_index.get(integrated))
    pairs = resolve_gpu_split(raw, ratios if ratios else cfg.get("gpu_split_ratios"),
                              gpus=readings)
    mapping = {slot_of[i]: r for i, r in pairs if i in slot_of}
    if len(mapping) < 2:
        mapping = {}
    used = list(mapping) or sorted(set(slot_of.values()))
    main = _primary_slot(cfg, readings, slot_of, used)
    if mapping:
        logger.info("gpu_split_indices=%r: splitting over GPUs %s (llama.cpp "
                    "devices %s)", list(indices), [i for i, _ in pairs],
                    list(mapping))
    return SplitPlacement(mapping, main)


def default_split_main_gpu(config: Optional[dict] = None, *,
                           gpus: Optional[list] = None,
                           wait_for_inflight: bool = False) -> Optional[int]:
    """``main_gpu_index`` as a llama.cpp device for a load that writes no
    ``tensor_split`` of its own choosing (llama.cpp's default split over every
    GPU it uses), or ``None`` when the worker applies ``main_gpu_index``
    unchanged: not configured, a ``gpu_split_indices`` configured, an opaque
    index space, no reading holding a GPU, a reading in which no integrated
    GPU is left out, or a runtime proven to keep every GPU.

    Otherwise the reading (:func:`_placement_reading`) is numbered by
    :func:`_torch_llama_numbering` and the answer is :func:`_primary_slot` over
    every llama.cpp device; unproven, a WARNING and 0."""
    cfg = llama_settings(config, gpus)
    if cfg.get("main_gpu_index") is None or cfg.get("gpu_split_indices"):
        return None
    if _native_gpu_index_space_is_opaque():
        return None
    readings = _placement_reading(gpus, wait_for_inflight)
    if not readings or len(_engine_devices(readings)) == len(readings):
        return None
    try:
        slot_of, reason = _torch_llama_numbering(readings)
    except Exception as e:
        slot_of, reason = None, f"the check failed ({type(e).__name__}: {e})"
    if slot_of is None:
        logger.warning("main_gpu_index=%s cannot be matched to llama.cpp's device "
                       "list (%s); llama.cpp's device 0 is the primary",
                       cfg.get("main_gpu_index"), reason)
        return 0
    if _is_identity(slot_of, readings):
        return None
    return _primary_slot(cfg, readings, slot_of, sorted(set(slot_of.values())))


def fit_main_gpu(config: Optional[dict] = None, *, source_index: dict,
                 used: list) -> Optional[int]:
    """``main_gpu_index`` as a llama.cpp device for a load the implicit split
    fit placed on llama.cpp devices *used*, *source_index* mapping each of the
    fit's devices to its index in the torch reading it came from
    (:func:`implicit_split_devices` ``with_source_index``). ``None`` when every
    device is its own source index (the worker applies ``main_gpu_index``
    unchanged) or ``main_gpu_index`` is not configured; otherwise
    :func:`_primary_slot`, validated against :func:`last_gpu_reading`."""
    if not used or all(s == t for s, t in source_index.items()):
        return None
    cfg = llama_settings(config)
    slot_of = {t: s for s, t in source_index.items()}
    return _primary_slot(cfg, last_gpu_reading() or [], slot_of, list(used))


def resolve_auto_split_ratios(config: Optional[dict] = None, *,
                              gpus: Optional[list] = None,
                              wait_for_inflight: bool = False) -> Optional[list]:
    """Free-VRAM-proportional split ratios for the configured
    ``gpu_split_indices``, or ``None`` when automatic distribution does not
    apply - the parent-side decision behind "query free vram from each card,
    compare and distribute".

    Returns a list of positive floats aligned 1:1 BY POSITION with
    ``cfg["gpu_split_indices"]`` (the exact shape a configured
    ``gpu_split_ratios`` would have, so :func:`resolve_gpu_split`'s
    re-pair-by-original-position logic applies unchanged), normalized to sum
    1.0 and proportional to each device's CURRENT free VRAM. Callers pin the
    result into the isolated load worker (``gguf.py`` -> ``GgufWorker`` ->
    ``LlamaCpp``; ``IsolatedEmbedder._reload`` -> ``GGUFEmbedder``) via
    ``apply_gpu_split(ratios_override=...)`` - the worker itself never probes
    (a torch import inside a native-runtime process is the Windows + AMD DLL
    conflict this exists to prevent, and only the parent holds the
    device-global corrected readings anyway).

    ``None`` (caller keeps today's config-driven behavior, i.e. the equal
    split) in every case where auto would be dishonest or unwanted:

    - Fewer than 2 configured indices, or non-integer indices: no split will
      be applied at all (``resolve_gpu_split`` warns/degrades on its own).
      Answered from config alone, with NO hardware probe.
    - ``gpu_split_ratios`` is explicitly configured: the user pinned the
      shares, and an explicit choice is never silently overridden.
    - Per-device free VRAM is not measurable for EVERY configured device
      (all-or-nothing, mirroring ``vram_capacity``'s "free" key): guessing a
      share for a blind device could overload it.
    - The probe did not complete fresh this call (non-``GPU_PROBE_OK``): a
      frozen last-known-good snapshot is never distributed over, matching
      ``gpu_split_shortfall``'s probe-freshness contract.
    - (``list_gpus()`` path only) any configured device's reading is not
      device-global (``free_scope != FREE_SCOPE_DEVICE``) - see the
      TRUSTWORTHINESS section below.
    - (``list_gpus()`` path only) the reading is in nvidia-smi's own
      numbering on a box where torch numbers the GPUs
      (``"numbering": GPU_NUMBERING_NVIDIA_SMI``, :func:`_nvidia_smi_numbering`).

    On a build whose GPU index space is opaque to list_gpus() (vulkan or
    sycl - see :func:`_native_gpu_index_space_is_opaque`) the reading comes
    from :func:`native_gpu_devices` (the isolated probe daemon's view of
    ggml's own registry) - the ONLY per-device source in that backend's own
    index space, which is the space ``tensor_split`` actually consumes
    (``list_gpus()`` is structurally blind there and
    speaks torch's index space). Everywhere else the reading is
    ``list_gpus()``'s, reusing the caller-injected *gpus* snapshot when given
    (``gpu_split_shortfall`` passes its own fresh ``GPU_PROBE_OK`` reading,
    so gate and shares are computed from ONE snapshot).

    TRUSTWORTHINESS, per branch:

    * Freshness is a non-issue on BOTH branches. The ``list_gpus()`` branch's
      ``GPU_PROBE_OK`` check above is the explicit form of it;
      :func:`native_gpu_devices` needs no such check: its contract (see its own
      and ``_probe_roundtrip``'s docstrings) is fresh-or-``None`` with NO
      last-known-good caching at all - a non-``None`` reply is this call's own
      live round-trip to the probe daemon, so there is no "served stale" state
      to distinguish.
    * Scope DOES differ by branch. ``list_gpus()``'s entries are scope-tagged
      by :func:`_apply_device_global_free`, where Windows plus an AMD ROCm/HIP
      torch build reports free VRAM blind to every other process - so this
      branch REQUIRES every configured device's ``free_scope`` to be
      :data:`FREE_SCOPE_DEVICE` before trusting the proportion, unlike
      ``gpu_split_shortfall``'s refuse-only use of the identical reading.
      :func:`native_gpu_devices` carries no such tag. Nothing establishes
      that ggml-vulkan's or ggml-sycl's own ``ggml_backend_dev_memory`` query
      is cross-process blind, so the opaque-index-space branch (vulkan or
      sycl only - see :func:`_native_gpu_index_space_is_opaque`) is left
      UNGATED on scope. On Windows with an AMD ROCm/HIP build that same kind
      of query IS cross-process blind (see the module docstring of
      ``localm.gpu_usage``), which is exactly why a HIP backend must never
      join this branch without the same scope gate the ``list_gpus()``
      branch enforces.

    A device reporting 0 bytes free keeps a tiny positive share (1-byte
    floor) instead of a 0.0 ratio: ``resolve_gpu_split`` discards the WHOLE
    ratio list on any entry <= 0, which would silently hand a completely
    full card an EQUAL share.

    The successful distribution, and a fallback on a configured-but-
    unmeasurable split, are logged at INFO."""
    cfg = llama_settings(config, gpus)
    indices = cfg.get("gpu_split_indices")
    if not indices or cfg.get("gpu_split_ratios"):
        return None
    try:
        idx_list = [int(i) for i in indices]
    except (TypeError, ValueError):
        # resolve_gpu_split itself warns and drops the split for this case -
        # there will be no split to distribute, so stay silent here.
        return None
    if len(idx_list) < 2:
        return None

    def _fallback(reason: str) -> None:
        logger.info(
            "auto GPU split: cannot distribute by free VRAM (%s); "
            "falling back to the equal split", reason)
        return None

    frees: list = []
    if _native_gpu_index_space_is_opaque():
        # The configured indices live in the native backend's own index space
        # (ggml-vulkan or ggml-sycl), so only the native registry's reading
        # can be paired with them; a list_gpus() (torch-space) reading here
        # would compute shares for the WRONG cards.
        devices = native_gpu_devices()
        if devices is None:
            return _fallback("the native device registry did not answer")
        by_index = {d.get("index"): d for d in devices}
        for i in idx_list:
            d = by_index.get(i)
            if not isinstance(d, dict):
                # ABSENT, which is a different problem from UNMEASURABLE and
                # needs different words. These devices are llama.cpp's own
                # list (integrated GPUs and accelerators already removed, the
                # rest renumbered - see _llama_visible_devices), so a
                # configured index can legitimately point past the end.
                return _fallback(
                    f"device {i} is not one of the {len(devices)} device(s) "
                    "this load will actually use")
            free = d.get("free")
            if not isinstance(free, int):
                return _fallback(
                    f"device {i} reported no free-VRAM figure")
            frees.append(free)
    else:
        if gpus is None:
            # wait_for_inflight (load-path callers pass True): a concurrent
            # probe (the GUI's 2.5s stats heartbeat) holding the slot would
            # otherwise hand this an instant BUSY + stale reading, silently
            # degrading the load to the equal split on exactly the asymmetric
            # box auto exists for. Joining is safe: every probing caller here
            # is off the event loop (executor / CLI thread).
            gpus, status = _list_gpus_reading(wait_for_inflight=wait_for_inflight)
            if status != GPU_PROBE_OK:
                return _fallback(
                    f"no fresh per-device VRAM reading (probe status {status})")
        if any(_own_numbering(g) for g in gpus or []):
            return _fallback(f"torch did not answer, and {_own_numbering_text(gpus)}")
        by_index = {g.get("index"): g for g in gpus}
        for i in idx_list:
            g = by_index.get(i)
            free = g.get("free") if isinstance(g, dict) else None
            if not isinstance(free, int):
                return _fallback(
                    f"device {i} is not detected or reported no free VRAM")
            # Device-global or nothing: see the TRUSTWORTHINESS section of
            # this function's docstring for why a PROPORTIONAL split cannot
            # accept a PROCESS-scoped (or untagged) reading the way
            # gpu_split_shortfall's refuse-only gate does. Real list_gpus()
            # output always carries this tag (_apply_device_global_free sets
            # it on every entry, every platform) - a missing tag here means a
            # synthetic/test double, not a production reading, and is
            # rejected the same as an explicitly PROCESS-scoped one rather
            # than silently assumed safe.
            if g.get("free_scope") != FREE_SCOPE_DEVICE:
                return _fallback(
                    f"device {i}'s free-VRAM reading is not device-global "
                    f"(free_scope={g.get('free_scope')!r})")
            frees.append(free)

    floored = [max(f, 1) for f in frees]
    total = sum(floored)
    ratios = [f / total for f in floored]
    logger.info(
        "auto GPU split: distributing by free VRAM - %s",
        ", ".join(
            f"device {i}: {r * 100:.0f}% ({f / 1024 ** 3:.1f} GB free)"
            for i, r, f in zip(idx_list, ratios, frees, strict=True)))
    return ratios


def _tensor_split_capacity(min_len: int) -> int:
    """Float-slot count to allocate for ``tensor_split``: the native loader's
    own answer when available (authoritative - see the capacity comment
    above), else the documented fallback. Never smaller than *min_len* (the
    caller's highest configured device index + 1)."""
    try:
        from localm.inference.backends.llamacpp import _api
        if _api.has_max_devices():
            return max(_api.llama_max_devices(), min_len)
    except Exception as e:
        logger.debug(
            "llama_max_devices() probe failed (%s); using the fallback "
            "tensor_split capacity", type(e).__name__)
    return max(_TENSOR_SPLIT_FALLBACK_CAPACITY, min_len)


def apply_gpu_split(mp, *, config: Optional[dict] = None,
                    ratios_override: Optional[list] = None):
    """Set ``mp.split_mode``/``mp.tensor_split`` from the configured
    ``gpu_split_indices``/``gpu_split_ratios``, validated via
    :func:`resolve_gpu_split`. Shared by the llama.cpp chat backend and the
    embedder, same as ``apply_main_gpu``.

    Fewer than 2 valid configured devices leave ``split_mode``/
    ``tensor_split`` at their native defaults; a 1-entry ``gpu_split_indices``
    is applied only through the parent's 1-entry mapping (below), never from
    the config here.

    THOSE NATIVE DEFAULTS ARE NOT A SINGLE-GPU LOAD.
    ``llama_model_default_params()`` sets
    ``split_mode = LLAMA_SPLIT_MODE_LAYER`` with ``tensor_split = NULL``, and
    llama.cpp confines a load to ``main_gpu`` only under
    ``LLAMA_SPLIT_MODE_NONE``. So leaving the defaults alone yields an
    IMPLICIT layer split across every registered GPU, distributed by each
    device's free memory. Anything sizing or budgeting a load must account
    for that: see :func:`implicit_split_capacity`.

    ``ratios_override`` (when non-empty) replaces the config's
    ``gpu_split_ratios`` for THIS load: it carries the PARENT's already-
    resolved effective ratios (:func:`resolve_auto_split_ratios`) into the
    isolated worker, which must not probe for them itself (see that
    function's docstring). It takes precedence over a config value read
    here - the parent's admission gate checked THOSE shares, and a config
    edited between the parent's read and this one must not produce a split
    the gate never saw. Validated by the exact same
    :func:`resolve_gpu_split` path as a configured value (a malformed
    override degrades to the equal split with a WARNING, never a crash).
    ``None``/empty keeps the config-driven behavior byte-identical to before
    the kwarg existed.

    A ``{device_index: share}`` MAPPING as ``ratios_override`` names its own
    devices and applies without any configured ``gpu_split_indices``: the
    parent's per-device fit for the implicit split
    (``_sizing.VramSizingMixin._implicit_split_fit``) computed it from a fresh
    probe, so its indices are not re-probed here. An index absent from the
    mapping gets a zero share, which llama.cpp reads as "place no layers
    there". A 1-entry mapping loads on that device alone:
    ``split_mode = LLAMA_SPLIT_MODE_NONE`` and ``main_gpu`` = that device, in
    llama.cpp's own device numbering, with no ``tensor_split``.

    ``main_gpu`` is moved onto the device(s) the load uses when it is not one
    of them, with a WARNING when ``main_gpu_index`` was configured (or
    ``main_gpu`` is not the native default 0), else at debug.

    Returns the ctypes float array backing ``mp.tensor_split`` (or ``None``
    when no ``tensor_split`` was written) - the CALLER MUST keep this
    referenced until after the ``llama_model_load_from_file()`` call that
    consumes *mp*: llama.cpp copies ``tensor_split``'s contents at load time
    (it is not held as a live pointer afterward), so the buffer only needs to
    survive that one call, not the loaded model's lifetime."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    main_chosen = cfg.get("main_gpu_index") is not None or mp.main_gpu != 0
    if isinstance(ratios_override, dict):
        if len(ratios_override) == 1:
            idx = _single_mapping_index(ratios_override)
            if idx is not None:
                _apply_single_gpu(mp, idx, main_chosen)
            return None
        pairs = resolve_gpu_split(list(ratios_override.keys()),
                                  list(ratios_override.values()), gpus=[])
        split_label = "the devices this load is split over"
    else:
        ratios = ratios_override if ratios_override else cfg.get("gpu_split_ratios")
        pairs = resolve_gpu_split(cfg.get("gpu_split_indices"), ratios)
        split_label = "the configured gpu_split_indices"
    if len(pairs) < 2:
        return None

    capacity = _tensor_split_capacity(max(idx for idx, _ in pairs) + 1)
    arr = (ctypes.c_float * capacity)()
    for idx, ratio in pairs:
        arr[idx] = ratio

    mp.tensor_split = ctypes.cast(arr, ctypes.c_void_p)
    mp.split_mode = _LLAMA_SPLIT_MODE_LAYER

    split_indices = {idx for idx, _ in pairs}
    if mp.main_gpu not in split_indices:
        new_main = pairs[0][0]
        if main_chosen:
            logger.warning(
                "main_gpu_index=%d is not one of %s %s; using device %d (the "
                "first split device) as the primary instead", mp.main_gpu,
                split_label, sorted(split_indices), new_main)
        else:
            logger.debug("primary GPU: device %d, the first of %s %s",
                         new_main, split_label, sorted(split_indices))
        mp.main_gpu = new_main

    return arr


def _single_mapping_index(mapping: dict) -> Optional[int]:
    """The device a 1-entry ``{device_index: share}`` mapping names, or
    ``None`` (WARNED) when its index is not an integer in
    ``0.._MAX_GPU_SPLIT_INDEX`` or its share is not positive."""
    (key, share), = mapping.items()
    try:
        idx, value = int(key), float(share)
    except (TypeError, ValueError):
        idx, value = -1, 0.0
    if idx < 0 or idx > _MAX_GPU_SPLIT_INDEX or not value > 0:
        logger.warning("single-device placement %r is not usable; leaving "
                       "llama.cpp's default split", mapping)
        return None
    return idx


def apply_no_gpu(mp) -> Any:
    """Give *mp* an empty llama.cpp device list, so neither the model nor its
    contexts get a GPU backend and llama.cpp's op offload has no GPU to send
    work to, whatever the runtime (CUDA, HIP, Vulkan, SYCL, Metal).

    Returns the array ``mp.devices`` points to: the caller keeps it referenced
    until the ``llama_model_load_from_file`` call that reads *mp* has
    returned."""
    arr = (ctypes.c_void_p * 1)(None)
    mp.devices = ctypes.cast(arr, ctypes.c_void_p).value
    return arr


def apply_gpu_devices(mp, devices: list) -> tuple:
    """Point ``mp`` at exactly the GPUs of *devices*, in that order, with
    ``tensor_split`` set to their ``"units"`` (a layer count, or any
    non-negative weight).

    Each entry is ``{"slot", "device_id"?, "units"}`` as the parent planned it
    (:func:`gguf_split_devices`, ``_gpu_plan.Placement``). A device is the
    ``slot``-th GPU-type device of this process's native registry; when the
    entry carries a PCI ``device_id``, that device's own id must match it.
    Only the planned devices are asked for their id, so no other GPU is
    initialised in this process. ``mp.devices`` becomes the NULL-terminated
    list of those devices, so llama.cpp creates no backend on any other GPU;
    ``split_mode`` is LAYER and ``main_gpu`` 0.

    Returns ``(devices array, tensor_split array)``: the CALLER MUST keep it
    referenced until the ``llama_model_load_from_file`` call that reads *mp*
    has returned. Raises RuntimeError when a device cannot be found, so a load
    is never placed on a GPU other than the one planned."""
    from localm.inference.backends.llamacpp import _loader
    handles = _loader.gpu_device_handles()
    arr = (ctypes.c_void_p * (len(devices) + 1))()
    used = set()
    for k, d in enumerate(devices):
        pid = d.get("device_id")
        slot = d.get("slot")
        if (not isinstance(slot, int) or not 0 <= slot < len(handles)
                or handles[slot] in used):
            raise RuntimeError(
                f"GPU placement: llama.cpp device {slot} ({pid or 'no PCI id'}) "
                f"is not among this runtime's {len(handles)} GPU(s)")
        handle = handles[slot]
        if pid:
            actual = _loader.device_pci_id(handle)
            if actual != pid:
                raise RuntimeError(
                    f"GPU placement: llama.cpp device {slot} is PCI {actual}, "
                    f"not the planned {pid}")
        used.add(handle)
        arr[k] = handle
    arr[len(devices)] = None
    mp.devices = ctypes.cast(arr, ctypes.c_void_p).value
    split = (ctypes.c_float * _tensor_split_capacity(len(devices)))()
    for k, d in enumerate(devices):
        split[k] = float(max(0, d.get("units") or 0))
    mp.tensor_split = ctypes.cast(split, ctypes.c_void_p)
    mp.split_mode = _LLAMA_SPLIT_MODE_LAYER
    mp.main_gpu = 0
    logger.info("GPU placement: %s", ", ".join(
        f"llama.cpp device {d.get('slot')} {d.get('units')}" for d in devices))
    return arr, split


def _apply_single_gpu(mp, idx: int, main_chosen: bool) -> None:
    """Confine the load to llama.cpp device *idx* (``LLAMA_SPLIT_MODE_NONE``,
    ``main_gpu`` = *idx*)."""
    if mp.main_gpu != idx:
        if main_chosen:
            logger.warning("main_gpu_index=%d is not the device this load runs "
                           "on; loading on device %d", mp.main_gpu, idx)
        else:
            logger.debug("primary GPU: device %d, the one device this load "
                         "runs on", idx)
    mp.main_gpu = idx
    mp.split_mode = _LLAMA_SPLIT_MODE_NONE
    logger.info("GPU placement: loading on llama.cpp device %d only", idx)


def _list_gpus_kw(*, deadline: Optional[float] = None, return_status: bool = False,
                  wait_for_inflight: bool = False):
    """Call :func:`list_gpus` passing ONLY the kwargs the caller actually asked for.

    Test doubles patch list_gpus() with a zero-arg callable (``lambda: gpus``),
    which its documented bare-list contract permits.
    Forwarding ``deadline=None`` unconditionally would hand those doubles a kwarg
    they never agreed to accept and raise TypeError in tests with no stake in this
    change. Omitting it keeps the default call byte-identical, so only a caller
    that opts in pays for opting in. ``wait_for_inflight`` is forwarded the same
    way - only when True."""
    kw = {}
    if deadline is not None:
        kw["deadline"] = deadline
    if return_status:
        kw["return_status"] = True
    if wait_for_inflight:
        kw["wait_for_inflight"] = True
    return list_gpus(**kw)


def vram_info(*, return_status: bool = False, deadline: Optional[float] = None,
              wait_for_inflight: bool = False):
    """{"total": bytes, "free"?: bytes} for the device a GGUF load uses
    (:func:`resolve_load_gpu_index`: the one device a 1-entry
    gpu_split_indices names, the only discrete GPU beside integrated ones,
    else the configured main_gpu_index), or the largest GPU when no GPU list
    is available, or {} when not measurable. Tries torch (CUDA/ROCm) then
    nvidia-smi (both via list_gpus()), then the Windows display-adapter
    registry - the GGUF-only install has no torch, and the fit badges must
    still work there (total is all fit_label needs).

    When ``return_status`` is True, returns ``(info, status)`` where ``status``
    is list_gpus()'s own GPU_PROBE_OK/GPU_PROBE_TIMEOUT/GPU_PROBE_BUSY/
    GPU_PROBE_INCONCLUSIVE - a caller that will present a specific number as
    CURRENT FACT (not just a fit
    ceiling) must check this rather than trust a timed-out probe's stale
    last-known-good fallback (the vram_before/after bytes /v1/models/unload
    reports are exactly that case).
    ``return_status`` defaults to False, preserving the plain-dict contract
    (AND the plain, no-kwarg list_gpus() call) every existing caller and test
    double relies on - the status-aware call is made ONLY when a caller opts
    in, never unconditionally.

    ``deadline`` overrides list_gpus()'s default probe deadline (which is already
    cold-init-tolerant - see :data:`_GPU_PROBE_DEADLINE`). None keeps
    list_gpus()'s own default, and
    keeps the call byte-identical for every existing caller. Callers that pass
    :data:`_GPU_PROBE_CLI_DEADLINE` explicitly do so to PIN their cold-init
    tolerance against any future default change, not to get a different value.

    ``wait_for_inflight`` (opt-in): when a probe is already running (e.g. the
    GUI's 2.5s stats heartbeat holds it through a cold init), JOIN it and wait on its
    result up to ``deadline`` instead of being handed an instant last-known-good/BUSY.
    Only safe for a caller OFF the event loop. Forwarded, not defaulted, for the same
    byte-identical-call reason as ``deadline``."""
    if return_status:
        gpus, status = _list_gpus_kw(deadline=deadline, return_status=True,
                                     wait_for_inflight=wait_for_inflight)
    else:
        gpus = _list_gpus_kw(deadline=deadline, wait_for_inflight=wait_for_inflight)
        status = None   # unused: _vram_info_from() never reads it then
    gpus = list(gpus) if isinstance(gpus, list) else []
    _vram_info_reading.gpus = gpus
    info = _vram_info_from(gpus, status)
    return (info, status) if return_status else info


# The reading the calling thread's last vram_info() call answered from, for
# vram_capacity() to sum without a second probe.
_vram_info_reading = threading.local()


def _vram_info_from(gpus: list, status, config: Optional[dict] = None) -> dict:
    """:func:`vram_info`'s answer for the reading *gpus* taken with probe
    *status* (None when the caller did not ask for one), under *config* (the
    loaded config when None)."""
    from localm.config import load_config

    def _ret(info: dict):
        return info

    if gpus and _driver_numbered(gpus):
        cfg = config if config is not None else load_config()
        g = load_gpu_entry(gpus, cfg)
        if g is None:
            return _ret({})
        out = {"total": g["total"]}
        if g.get("free") is not None:
            out["free"] = g["free"]
            if g.get("free_scope") is not None:
                out["free_scope"] = g["free_scope"]
        return _ret(out)
    if gpus:
        idx = resolve_load_gpu_index(config if config is not None else load_config(),
                                     gpus=gpus, quiet=True, as_saved=True)
        # Look up by the "index" field, not list position (list_gpus() can
        # have a gap when one device fails to report - see
        # resolve_main_gpu_index); gpus[0] is a defensive fallback that should
        # not be reachable since resolve_load_gpu_index already validated idx.
        g = next((x for x in gpus if x.get("index") == idx), gpus[0])
        out = {"total": g["total"]}
        if g.get("free") is not None:
            out["free"] = g["free"]
            # Travels WITH the number it describes: a caller presenting free VRAM as
            # current fact must be able to tell a whole-board figure from a
            # process-local one (see _apply_device_global_free). Absent when free is.
            if g.get("free_scope") is not None:
                out["free_scope"] = g["free_scope"]
        return _ret(out)

    entry = _windows_largest_adapter_registry_entry()
    if entry is not None:
        best = entry["total"]
        out = {"total": int(best)}
        # The registry gives total but NO free. Torch-less builds land here
        # for EVERY VRAM query (list_gpus() is empty - no torch to enumerate,
        # and nvidia-smi is NVIDIA-only), so without this the meter and every
        # fit/admission gate see total-only forever on a GGUF-only install.
        # Recover a DEVICE-GLOBAL free from the ADL/PDH usage source, which
        # works torch-less and in-process (ADL for AMD, PDH's WDDM counter as
        # the vendor-neutral fallback - the same source _apply_device_global_free
        # uses). It maps ONLY when unambiguous (exactly one AMD adapter for an
        # AMD-named GPU, or exactly one WDDM instance); a non-AMD or multi-
        # adapter box declines and we keep total-only rather than guess a
        # pairing. The synthetic index 0 never feeds GPU SELECTION (this tier
        # is single-adapter by design, see the docstring) - it only carries the
        # name so the AMD pairing can be authorised.
        #
        # ONLY when the probe COMPLETED empty (torch-less: it returns [] fast,
        # status OK) - never when it TIMED OUT, was BUSY, or was INCONCLUSIVE.
        # A timeout means the driver is wedged/cold and the box is
        # unmeasurable; the pre-load gate treats that as "skip the VRAM
        # check", and surfacing an independent ADL number there
        # would silently turn a skipped gate into an enforcing one (and could
        # act on a reading taken while the driver is in a bad state).
        # INCONCLUSIVE (the isolated torch probe could not be asked and
        # nvidia-smi also found nothing) gets the same conservative treatment:
        # gpu_usage.device_global_used_bytes' ADL/PDH mapping itself partially
        # depends on torch's pci_bus_id as one of its strategies, so it is not
        # proven independent of the same trouble - the honest degrade is
        # total-only, exactly as for TIMEOUT/BUSY, not a fresh claim of
        # certainty this call has not earned. status is None only when the
        # caller did not ask for it (return_status=False fit-badges), which
        # never gates on any of these. (list_gpus()'s own AMD single-adapter
        # ADL fallback - _list_gpus_probe - already upgrades the genuinely
        # unambiguous single-adapter case to GPU_PROBE_OK before it ever
        # reaches here, via the "if gpus:" branch above; what is left
        # INCONCLUSIVE by the time this tier is reached is the remainder this
        # comment's reasoning still applies to.)
        if status not in (GPU_PROBE_TIMEOUT, GPU_PROBE_BUSY, GPU_PROBE_INCONCLUSIVE):
            try:
                from localm import gpu_usage
                u = gpu_usage.device_global_used_bytes([entry]).get(entry["index"])
                if u is not None:
                    out["free"] = max(0, min(int(best), int(best) - int(u)))
                    out["free_scope"] = FREE_SCOPE_DEVICE
            except Exception as e:
                # Best-effort enrichment: total-only is the honest fallback, so
                # a failed lookup degrades to it rather than losing the total.
                logger.debug("vram_info: device-global free lookup failed: %s", e)
        return _ret(out)
    return _ret({})


def vram_capacity(config: Optional[dict] = None, *, return_status: bool = False,
                  deadline: Optional[float] = None, wait_for_inflight: bool = False,
                  combined_only: bool = False, llama: bool = False, ask: bool = True):
    """{"total": bytes, "free"?: bytes} to weigh a model's fit against - the
    right ceiling for any "will this model fit" decision (a pre-load refusal
    gate, a fit badge, a VRAM-estimate readout).

    ``vram_info()`` alone is single-GPU by design (see its docstring) and is
    the wrong ceiling once a multi-GPU ``gpu_split_indices`` is configured: a
    model too big for the single main GPU but that fits COMBINED across the
    configured split devices must not be refused or badged "too-big" just
    because the capacity check only ever looked at one device (the bug this
    function fixes - a model refused/mis-badged despite a working split).

    With no ``gpu_split_indices`` and no ``main_gpu_index``, sums every
    discrete GPU of one reading when there are two or more
    (:func:`_discrete_gpus_sum`): a GGUF load and the HF backend's automatic
    device map both spread a model over all of them. On a vulkan or sycl
    build whose GPUs that reading cannot see, the runtime's own GPU-type
    devices are summed instead (:func:`_native_gpus_sum`). With ``main_gpu_index``
    set (the HF backend then loads on that GPU), or one GPU, it answers as
    :func:`vram_info` would.

    Sums ``total``/``free`` across every device in :func:`resolve_gpu_split`'s
    validated split (via :func:`list_gpus`) when 2+ valid devices are
    configured; ``free`` is included only when EVERY split device reports a
    measurable free value (mirrors vram_info()'s own all-or-nothing "free" key
    - a partially-measurable split must not silently under-count by treating a
    missing device's free as 0). Falls back to :func:`vram_info` untouched
    (single main-GPU number) whenever fewer than 2 valid split devices are
    configured or GPU detection is unmeasurable (registry-fallback tier) -
    resolve_gpu_split already warns and degrades a stale/invalid split to
    single-GPU; this reuses that same validation rather than duplicating it.

    ``return_status``: see :func:`vram_info` - propagated through both the
    single-GPU short-circuit and the split-summed path, so a caller weighing
    whether to trust a specific number as CURRENT fact (not just a fit
    ceiling) can tell a fresh reading from a timed-out/stale one. Made ONLY
    when a caller opts in (never unconditionally), so every existing caller
    and test double that patches vram_info()/list_gpus() with a plain, no-kwarg
    stand-in keeps working exactly as before.

    ``deadline`` / ``wait_for_inflight``: see :func:`vram_info` - forwarded through
    ALL paths below (the no-split short-circuit, the split-summed path, and the
    degrade-to-single-device fallback), so a blocking (non-event-loop) caller gets
    the same longer probe budget and join behaviour whether or not a split is
    configured. Defaults keep list_gpus()'s own cold-init-tolerant deadline and
    no-join.

    ``combined_only`` (opt-in): return the summed figure or NOTHING (``{}``) -
    never the single-device :func:`vram_info` fallback. For a caller budgeting a
    load that WILL be tensor-split across the configured devices (the GGUF
    backend's sizing preflight, ``llamacpp/_sizing.py``), the single main-GPU
    fallback is not a degraded answer but a wrong one: it would silently
    substitute one device's capacity for the split's, exactly the split-blind
    bug that layer exists to avoid, and the caller could not tell the two apart
    from the dict shape alone. With ``combined_only`` the summed dict also
    carries ``"devices"`` (how many detected split devices were summed), so the
    caller can require a genuine 2+-device sum; ``{}`` means "no honest combined
    figure this call" (no split configured, the split degraded to fewer than 2
    detected devices, or - visible via ``return_status`` - a non-OK probe served
    stale data). The classic (default) shape is unchanged; the ``"devices"``
    key is added ONLY under ``combined_only``.
    ``llama``: for a llama.cpp load, the same figures without :func:`left_out_cards`; without
    ``ask`` as they are known, no question is started.
    """
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    cfg = llama_settings(cfg, ask=ask) if llama or combined_only else cfg

    def _vi():
        # Forward ONLY the opt-in kwargs the caller supplied, so the call stays
        # byte-identical to a bare vram_info() for the no-kwarg vram_info() doubles
        # (~11 test modules patch it; same reason as _list_gpus_kw).
        kw = {}
        if return_status:
            kw["return_status"] = True
        if deadline is not None:
            kw["deadline"] = deadline
        if wait_for_inflight:
            kw["wait_for_inflight"] = True
        got = vram_info(**kw)
        if llama and left_out_cards(gpus := getattr(_vram_info_reading, "gpus", None) or []):
            info = _vram_info_from(_engine_devices(gpus), GPU_PROBE_OK, cfg)
            return (info, got[1]) if return_status else info
        return got

    # Cheap short-circuit for the common (no split configured) case, mirroring
    # resolve_gpu_split's own early return - skips a real hardware probe
    # (list_gpus() -> torch/nvidia-smi) on every request for the vast majority
    # of single-GPU installs that never configured a split. Under combined_only
    # this is a conclusive, probe-free "no combined figure exists" - reported
    # with GPU_PROBE_OK, same as gpu_split_shortfall's no-split return: a
    # deterministic routing answer, not an inconclusive reading.
    if not cfg.get("gpu_split_indices"):
        if combined_only:
            return ({}, GPU_PROBE_OK) if return_status else {}
        _vram_info_reading.gpus = None
        single = _vi()
        gpus = getattr(_vram_info_reading, "gpus", None)
        _vram_info_reading.gpus = None
        summed = None
        if cfg.get("main_gpu_index") is None and gpus is not None:
            summed = _discrete_gpus_sum(_engine_devices(gpus) if llama else gpus)
            if summed is None and _native_gpu_index_space_is_opaque():
                summed = _native_gpus_sum()
        if summed is None:
            return single
        summed.pop("devices", None)
        return (summed, single[1]) if return_status else summed

    if return_status:
        gpus, status = _list_gpus_kw(deadline=deadline, return_status=True,
                                     wait_for_inflight=wait_for_inflight)
    else:
        gpus = _list_gpus_kw(deadline=deadline, wait_for_inflight=wait_for_inflight)
        status = None

    def _ret(info: dict):
        return (info, status) if return_status else info

    if _driver_numbered(gpus):
        # A configured split names torch or llama.cpp devices; these cards carry
        # the drivers' own numbers, so no split can be summed from them.
        if combined_only:
            return _ret({})
        return _vi()
    pairs = resolve_gpu_split(
        cfg.get("gpu_split_indices"), cfg.get("gpu_split_ratios"), gpus=gpus)
    by_index = {g.get("index"): g for g in gpus}
    split_gpus = [by_index[idx] for idx, _ in pairs if idx in by_index]
    if len(split_gpus) < 2:
        # Split configured but degraded to a single detected device (the other
        # vanished / was never present). Same forwarding as the no-split path, so a
        # cold init on THIS path also completes / joins rather than timing out.
        # Under combined_only there is nothing honest to sum - return {} with the
        # probe's REAL status (a TIMEOUT/BUSY here may be why the split looks
        # degraded, and the caller must be able to tell).
        if combined_only:
            return _ret({})
        return _vi()

    out = {"total": sum(g["total"] for g in split_gpus)}
    if combined_only:
        # See the docstring: lets the caller require a genuine 2+-device sum
        # (a plain test double's dict, lacking this key, then reads honestly
        # as "not a combined figure"). Gated so the classic shape stays
        # byte-identical for every existing caller and test.
        out["devices"] = len(split_gpus)
    frees = [g.get("free") for g in split_gpus]
    if all(f is not None for f in frees):
        out["free"] = sum(frees)
        # All-or-nothing, mirroring the "free" key above: a sum is only a whole-board
        # figure if EVERY device in it is. One process-scoped device makes the whole
        # sum process-scoped, because that device's other-process VRAM is missing
        # from it. Absent entirely when NO device reported a scope: that means
        # UNKNOWN, and labelling it "process" would assert a blindness we have not
        # measured (as wrong as asserting the number is fact) while also breaking the
        # plain-dict contract every existing caller and test double relies on.
        scopes = [g.get("free_scope") for g in split_gpus if g.get("free_scope")]
        if scopes:
            out["free_scope"] = (FREE_SCOPE_DEVICE
                                 if all(s == FREE_SCOPE_DEVICE for s in scopes)
                                 else FREE_SCOPE_PROCESS)
    return _ret(out)


def _discrete_gpus_sum(gpus) -> Optional[dict]:
    """``{"total", "free"?, "free_scope"?, "devices"}`` summed over the
    discrete GPUs of reading *gpus* (integrated ones left out as llama.cpp
    does, :func:`_llama_visible_torch_devices`), or None when there are fewer
    than two or one lacks an integer total. ``free`` is present only when every
    one reports it; ``free_scope`` follows :func:`vram_capacity`'s rule."""
    if not isinstance(gpus, list) or len(gpus) < 2:
        return None
    kept = _llama_visible_torch_devices(gpus)
    if len(kept) < 2 or not all(isinstance(g, dict) and isinstance(g.get("total"), int)
                                for g in kept):
        return None
    out: dict = {"total": sum(g["total"] for g in kept), "devices": len(kept)}
    frees = [g.get("free") for g in kept]
    if all(isinstance(f, int) for f in frees):
        out["free"] = sum(frees)
        scopes = [g.get("free_scope") for g in kept if g.get("free_scope")]
        if scopes:
            out["free_scope"] = (FREE_SCOPE_DEVICE
                                 if len(scopes) == len(kept)
                                 and all(sc == FREE_SCOPE_DEVICE for sc in scopes)
                                 else FREE_SCOPE_PROCESS)
    return out


def _native_gpus_sum() -> Optional[dict]:
    """``{"total", "free"?}`` summed over the GPU-type devices of the native
    runtime's own list (:func:`native_gpu_devices`) when there are two or
    more and each reports a total, else None. ``free`` is present only when
    every one reports it."""
    from localm.inference.backends.llamacpp._loader import GGML_DEV_TYPE_GPU
    native = [d for d in (native_gpu_devices() or [])
              if d.get("type") == GGML_DEV_TYPE_GPU]
    if len(native) < 2 or not all(isinstance(d.get("total"), int) for d in native):
        return None
    out: dict = {"total": sum(d["total"] for d in native)}
    frees = [d.get("free") for d in native]
    if all(isinstance(f, int) for f in frees):
        out["free"] = sum(frees)
    return out


def implicit_split_capacity(config: Optional[dict] = None, *, wait_for_inflight: bool = False) -> dict:
    """``{"free", "total", "devices"}`` summed across every GPU device
    llama.cpp's DEFAULT layer split will spread a load over, or ``{}`` when no
    implicit split applies or it is not measurable.

    THE IMPLICIT SPLIT IS REAL, AND IT IS NOT WHAT THIS PROJECT ASSUMED. With
    no ``gpu_split_indices`` configured, :func:`apply_gpu_split` leaves
    ``split_mode``/``tensor_split`` at ``llama_model_default_params()``'s own
    values - and those are ``LLAMA_SPLIT_MODE_LAYER`` with ``tensor_split ==
    NULL``, NOT a single-GPU load. Read from upstream source (llama.cpp's
    ``llama_prepare_model_devices``): the "remove all except the main GPU"
    narrowing is gated on ``LLAMA_SPLIT_MODE_NONE`` alone, which localm never
    sets, so ``main_gpu`` does not confine the load. The device list is every
    registered discrete GPU (deduped by device id; integrated GPUs only when no
    discrete one exists). A ``NULL`` ``tensor_split`` then takes llama.cpp's
    "default split, by free memory": ``splits[i] = free_i``, normalized, with
    each layer assigned by ``upper_bound`` over the cumulative fractions - and
    the per-layer KV cache follows its layer's device.

    A PLAIN SUM IS THE CORRECT BUDGET: because the weighting is by FREE MEMORY,
    device *i* receives the fraction ``free_i / SUM(free)`` of the offloaded
    layers, so a budget of ``SUM(free)`` places exactly ``free_i`` on device
    *i*. Every card is filled to its own free memory and no further, which is
    what makes a HETEROGENEOUS set safe: a 24/24/8 GB board is not treated as
    56 GB of anything-goes, the 8 GB card is handed a proportionally smaller
    share. Under an EVEN split, summing would overcommit the smallest card, so
    this follows from llama.cpp's split policy rather than from summing.

    Callers must still charge overhead PER DEVICE (each one carries its own
    compute buffers) - see ``_sizing.VramSizingMixin._split_overhead_bytes``.

    Separate from :func:`vram_capacity`, which answers for a
    CONFIGURED split and feeds the admission gate: this is the sizing question
    ("how much can this load actually use") and must not silently move a
    refusal threshold. Answers ``{}``, i.e. "no implicit combined figure - use
    the single-device reading", in every case where a sum would be dishonest:

    - A ``gpu_split_indices`` of 2+ GPUs IS configured: an explicit ``tensor_split`` is
      written, the shares are the configured/auto ratios rather than the
      free-memory default, and :func:`vram_capacity` already owns that case.
    - Fewer than 2 devices are detected: the single-GPU majority, and the case
      where this must cost nothing and change nothing. Except: when a torch
      reading's integrated GPUs are dropped beside exactly one discrete GPU,
      the answer is that discrete GPU alone (``"devices": 1``), the device
      llama.cpp loads on.
    - Any device does not report BOTH ``free`` and ``total`` (all-or-nothing,
      mirroring :func:`vram_capacity`'s own "free" key): a partially-measurable
      board must not under-count by reading a missing device as 0, nor
      over-count by assuming a blind device is empty.
    - (``list_gpus()`` path only) the probe did not complete fresh this call: a
      load is never sized from a frozen last-known-good snapshot, matching
      :func:`gpu_split_shortfall`'s probe-freshness contract.

    With one chosen GPU (``main_gpu_index``, or one entry of ``gpu_split_indices`` that is present) the
    load is confined to it (:func:`chosen_cards`): the answer is that GPU alone (``"devices": 1``).

    On a build whose GPU index space is opaque to list_gpus() (vulkan or
    sycl - see :func:`_native_gpu_index_space_is_opaque`) the reading comes
    from :func:`native_gpu_devices` (the crash-isolated probe daemon's view
    of ggml's OWN registry), because that is the device space the layers are
    actually placed in; :func:`list_gpus` speaks torch's space and is
    structurally blind there. A sum needs the right device SET rather than
    an index correspondence, and the set is taken from the space that
    receives the layers. Same branch as :func:`resolve_auto_split_ratios`.

    Never raises."""
    from localm.config import load_config
    saved = config if config is not None else load_config()
    cfg = llama_settings(saved)
    if cfg.get("gpu_split_indices"):
        try:
            only = chosen_cards(cfg) or []
        except GpuSplitConfigError:
            return {}
        if len(only) != 1 or only[0].get("unmeasured"):
            return {}
        return {"free": only[0]["free"], "total": only[0]["total"], "devices": 1}
    devices = _implicit_split_readings(cfg, wait_for_inflight)
    if devices is None:
        return {}
    frees = [d["free"] for d in devices]
    totals = [d["total"] for d in devices]
    out = {"free": sum(frees), "total": sum(totals), "devices": len(devices)}
    if len(devices) == 1:
        logger.info(
            "GPU sizing: device %s is the only GPU llama.cpp uses beside the "
            "integrated GPU(s); sizing against its %.1f GB free / %.1f GB total",
            devices[0].get("index"), out["free"] / 1024 ** 3,
            out["total"] / 1024 ** 3)
        return out
    # Logged at INFO on the SUCCESS path only, matching resolve_auto_split_ratios'
    # own "auto GPU split: distributing by free VRAM" line: WHICH budget was used
    # and which per-device readings produced it. The decline paths above return
    # {} without logging.
    #
    # This runs per LOAD, not per poll: the callers are the backend's load-time
    # preflights (_check_vram, _auto_gpu_layers, _auto_ctx_max), and the GUI's
    # polling routes reach sysstats.estimate_vram instead, which borrows only
    # the pure _bytes_per_token helper and never this.
    logger.info(
        "implicit GPU split: sizing against %d devices by free VRAM - %s "
        "(combined %.1f GB free / %.1f GB total)",
        out["devices"],
        ", ".join(f"device {d.get('index')}: {f / 1024 ** 3:.1f} GB free"
                  for d, f in zip(devices, frees, strict=True)),
        out["free"] / 1024 ** 3, out["total"] / 1024 ** 3)
    return out


def implicit_split_gpus(config: Optional[dict] = None, *,
                        gpus: Optional[list] = None) -> Optional[list]:
    """The entries of a torch reading that llama.cpp's default layer split
    spreads a GGUF load over (integrated GPUs beside a discrete one left out,
    :func:`_llama_visible_torch_devices`), or ``None`` when a
    ``gpu_split_indices`` is configured, fewer than 2 such GPUs are read, any
    of them lacks an integer ``free``, or the index space is opaque (vulkan or
    sycl). A single discrete GPU left beside integrated ones is answered
    alone. The reading is *gpus*, else :func:`last_gpu_reading`, so this
    never probes."""
    cfg = llama_settings(config, gpus)
    if cfg.get("gpu_split_indices"):
        return None
    readings = gpus if gpus is not None else last_gpu_reading()
    if not isinstance(readings, list) or len(readings) < 2:
        return None
    kept = _engine_devices(readings)
    if len(kept) < 2 and not (len(kept) == 1 and len(readings) > 1):
        return None
    if not all(isinstance(d, dict) and isinstance(d.get("free"), int)
               and not isinstance(d.get("free"), bool) for d in kept):
        return None
    if _native_gpu_index_space_is_opaque():
        return None
    return kept


def implicit_split_free(config: Optional[dict] = None, *,
                        gpus: Optional[list] = None) -> Optional[dict]:
    """``{"free", "devices", "free_scope"?}`` summed over
    :func:`implicit_split_gpus`, or ``None`` when that answers ``None``.
    ``free_scope`` is :data:`FREE_SCOPE_DEVICE` when every summed GPU reports
    it, :data:`FREE_SCOPE_PROCESS` when any reports another scope, and absent
    when none reports one."""
    kept = implicit_split_gpus(config, gpus=gpus)
    if kept is None:
        return None
    out = {"free": sum(d["free"] for d in kept), "devices": len(kept)}
    scopes = [d.get("free_scope") for d in kept if d.get("free_scope")]
    if scopes:
        out["free_scope"] = (FREE_SCOPE_DEVICE
                             if len(scopes) == len(kept)
                             and all(s == FREE_SCOPE_DEVICE for s in scopes)
                             else FREE_SCOPE_PROCESS)
    return out


def _llama_visible_torch_devices(devices: list) -> list:
    """The entries of a torch reading that llama.cpp's device list keeps: the
    discrete GPUs, when every entry reports ``integrated`` and at least one is
    discrete. Any other reading is returned unchanged."""
    flags = [d.get("integrated") if isinstance(d, dict) else None for d in devices]
    if not flags or not all(isinstance(f, bool) for f in flags):
        return list(devices)
    discrete = [d for d, f in zip(devices, flags, strict=True) if not f]
    return discrete if discrete else list(devices)


def _engine_devices(devices: list) -> list:
    """The entries of a GPU reading a llama.cpp load uses: those of
    :func:`_llama_visible_torch_devices` without :func:`left_out_cards`."""
    out = left_out_cards(devices)
    kept = _llama_visible_torch_devices(devices)
    return [d for d in kept if d.get("index") not in out] or kept if out else kept


def _implicit_split_readings(cfg: dict, wait_for_inflight: bool, *,
                             with_every: bool = False):
    """The per-device readings behind :func:`implicit_split_capacity`: every
    device llama.cpp's default layer split spreads over, each carrying integer
    ``free`` and ``total``, or ``None`` in every case that function answers
    ``{}`` for. A torch reading drops integrated GPUs when a discrete GPU is
    present (:func:`_llama_visible_torch_devices`); when that leaves exactly
    one discrete GPU, the answer is that one device.

    With *with_every*, answers ``(devices, every)`` instead, where *every* is
    the whole torch reading before that filter, or ``None`` on a build whose
    index space is opaque."""
    if cfg.get("gpu_split_indices"):
        return None
    every = None
    if _native_gpu_index_space_is_opaque():
        devices = native_gpu_devices()
        if not devices:
            return None
        # DISCRETE GPUs ONLY. llama.cpp's device list SKIPS accelerators
        # outright and appends integrated GPUs only when no discrete GPU was
        # found, so a box with a discrete card AND an iGPU must not have the
        # iGPU's memory summed into a budget llama.cpp then places entirely on
        # the discrete card.
        #
        # :func:`native_gpu_devices` ALREADY APPLIES EXACTLY THIS FILTER (see
        # _llama_visible_devices), so on a real reading this pass is a no-op. A
        # caller that injects a device list by patching native_gpu_devices
        # directly bypasses that derivation entirely.
        #
        # Filters to GGML_DEV_TYPE_GPU rather than excluding the others by
        # value: the enum has GROWN (IGPU was inserted ahead of ACCEL, so the
        # numeric value of ACCEL differs between builds we may ship), and this
        # module cannot know which llama.cpp is provisioned, so an allowlist is
        # version-independent where a denylist is not. A device whose type the
        # probe did not report is not assumed to be discrete - it fails the
        # filter and, if that leaves fewer than 2, the single-device reading
        # stands.
        #
        # The iGPU-only box needs no special case: llama.cpp keeps at most ONE
        # integrated GPU, so it can never reach the 2+ devices this requires.
        from localm.inference.backends.llamacpp._loader import GGML_DEV_TYPE_GPU
        devices = [d for d in devices
                   if isinstance(d, dict) and d.get("type") == GGML_DEV_TYPE_GPU]
    else:
        devices, status = _list_gpus_kw(return_status=True,
                                        wait_for_inflight=wait_for_inflight)
        if status != GPU_PROBE_OK or not devices:
            return None
        every = list(devices)
        devices = _engine_devices(devices)
    lone_discrete = every is not None and len(devices) == 1 and len(every) > 1
    if len(devices) < 2 and not lone_discrete:
        return None
    for d in devices:
        free = d.get("free") if isinstance(d, dict) else None
        total = d.get("total") if isinstance(d, dict) else None
        if not isinstance(free, int) or not isinstance(total, int):
            return None
    return (list(devices), every) if with_every else list(devices)


# How far a torch device's total memory may differ from the runtime registry's
# reading for the same position and still count as the same device: the larger
# of this fraction of the torch total and _SPLIT_TOTAL_MATCH_MIN_BYTES.
_SPLIT_TOTAL_MATCH_FRACTION = 0.02
_SPLIT_TOTAL_MATCH_MIN_BYTES = 64 * 1024 ** 2


def _runtime_device_registry() -> Optional[list]:
    """The active native runtime's own non-CPU device inventory, in registry
    order (``_loader.gpu_devices_isolated``), or ``None`` when it cannot be
    read. Stops the probe daemon afterwards when this call started it, and
    when the inventory lists two or more GPUs: reading it opened a driver
    context on every GPU in the daemon. See
    test_the_registry_read_stops_a_probe_daemon_it_started and
    test_a_registry_read_of_several_gpus_stops_a_running_daemon."""
    from localm.inference.backends.llamacpp import _loader
    started = not _loader.probe_daemon_running()
    registry = None
    try:
        registry = _loader.gpu_devices_isolated()
        return registry
    finally:
        if started or len(_registry_gpus(registry or [])) >= 2:
            _loader.stop_probe_daemon()


def _registry_mismatch(devices: list) -> str:
    """``""`` when the runtime's registry (:func:`_runtime_device_registry`)
    lists exactly as many discrete GPUs as *devices*, with each one's total
    memory matching the same position in *devices*; otherwise the reason."""
    registry = _runtime_device_registry()
    if registry is None:
        return "the llama.cpp runtime's device list could not be read"
    return _totals_mismatch(devices, _registry_gpus(registry))


def _registry_gpus(registry: list) -> list:
    """The GPU-type (discrete) devices of a runtime registry, in order."""
    from localm.inference.backends.llamacpp._loader import GGML_DEV_TYPE_GPU
    return [d for d in registry
            if isinstance(d, dict) and d.get("type") == GGML_DEV_TYPE_GPU]


def _totals_mismatch(devices: list, native: list) -> str:
    """``""`` when *native* (registry GPUs) has as many entries as *devices*
    and each one's total memory matches the same position in *devices* within
    max(:data:`_SPLIT_TOTAL_MATCH_MIN_BYTES`, :data:`_SPLIT_TOTAL_MATCH_FRACTION`
    of the torch total); otherwise the reason."""
    if len(native) != len(devices):
        return (f"the llama.cpp runtime lists {len(native)} discrete GPU(s) where "
                f"torch reports {len(devices)}")
    for pos, (d, n) in enumerate(zip(devices, native, strict=True)):
        n_total = n.get("total")
        tolerance = max(_SPLIT_TOTAL_MATCH_MIN_BYTES,
                        int(d["total"] * _SPLIT_TOTAL_MATCH_FRACTION))
        if not isinstance(n_total, int) or abs(n_total - d["total"]) > tolerance:
            return (f"llama.cpp's device {pos} reports {n_total} bytes of memory "
                    f"where torch reports {d['total']} for it")
    return ""


def _torch_split_slots(kept: list, every: list, *, check_runtime: bool = True,
                       check_free_scope: bool = True) -> tuple[Optional[list], str]:
    """``(devices, "")`` with each torch device in *kept* renumbered to its
    position in llama.cpp's own device list, or ``(None, reason)`` when the
    torch reading cannot be proven to match that list. *every* is the whole
    torch reading *kept* was filtered from.

    Proven when no reading came from nvidia-smi, torch numbered its devices
    0..N-1 with none missing and reported whether each is integrated, and
    every kept device is discrete (with a device-global free reading, when
    *check_free_scope*); with *check_runtime*, also when
    :func:`_registry_mismatch` finds no mismatch."""
    if any(d.get("source") in (GPU_SOURCE_NVIDIA_SMI, GPU_SOURCE_LINUX_DRM) for d in every):
        return None, ("the GPU readings came from nvidia-smi or the Linux drivers' files, "
                      "whose numbering is their own")
    indices = sorted(d.get("index") for d in every if isinstance(d.get("index"), int))
    if indices != list(range(len(every))):
        return None, (f"torch did not report every GPU (indices "
                      f"{[d.get('index') for d in every]})")
    if not all(isinstance(d.get("integrated"), bool) for d in every):
        return None, "torch did not report which GPUs are integrated"
    if any(d["integrated"] for d in kept):
        return None, "the split would include an integrated GPU"
    if check_free_scope and any(d.get("free_scope") != FREE_SCOPE_DEVICE for d in kept):
        return None, "a GPU's free-memory reading does not count other processes"
    out = [{"index": pos, "free": t["free"], "total": t["total"]}
           for pos, t in enumerate(kept)]
    if check_runtime:
        reason = _registry_mismatch(out)
        if reason:
            return None, reason
    return out, ""


def runtime_split_devices_match(devices: list) -> bool:
    """True when *devices*, as :func:`implicit_split_devices` numbered them
    with ``check_runtime=False``, are the active runtime's own device list:
    always on a build whose index space is opaque, otherwise when
    :func:`_registry_mismatch` finds no mismatch. A mismatch is logged at INFO
    with its reason, unless :func:`runtime_identity_split_devices` answers
    (the runtime keeps the integrated GPUs). Never raises."""
    try:
        if _native_gpu_index_space_is_opaque():
            return True
        reason = _registry_mismatch(devices)
    except Exception as e:
        reason = f"the check failed ({type(e).__name__}: {e})"
    if reason:
        if runtime_identity_split_devices() is None:
            logger.info("implicit GPU split fit: not applied - %s; keeping "
                        "llama.cpp's default split", reason)
        return False
    return True


def runtime_identity_split_devices() -> Optional[list]:
    """``[{"index", "free", "total", "source_index"}, ...]`` for every GPU of
    :func:`last_gpu_reading`, each numbered by its own torch index, when that
    reading holds integrated GPUs :func:`_llama_visible_torch_devices` leaves
    out but the runtime is proven to keep them
    (:func:`_torch_llama_numbering` answers the identity numbering); ``None``
    otherwise. Never raises."""
    try:
        readings = last_gpu_reading() or []
        if len(readings) < 2 or \
                len(_llama_visible_torch_devices(readings)) == len(readings):
            return None
        if not all(isinstance(d.get("free"), int) and isinstance(d.get("total"), int)
                   for d in readings):
            return None
        slot_of, _reason = _torch_llama_numbering(readings)
        if slot_of is None or not _is_identity(slot_of, readings):
            return None
        return [{"index": d["index"], "free": d["free"], "total": d["total"],
                 "source_index": d["index"]}
                for d in sorted(readings, key=lambda d: d["index"])]
    except Exception as e:
        logger.debug("identity GPU numbering unavailable (%s: %s)",
                     type(e).__name__, e)
        return None


def implicit_split_devices(config: Optional[dict] = None, *,
                           wait_for_inflight: bool = False,
                           check_runtime: bool = True,
                           with_source_index: bool = False) -> Optional[list]:
    """``[{"index", "free", "total"}, ...]`` for every device llama.cpp's
    default layer split spreads over, each ``index`` being the device's
    position in llama.cpp's own device list (its ``tensor_split`` slot and its
    ``main_gpu`` number), or ``None`` when no implicit split applies, a reading
    is missing, or the readings cannot be matched to that list.

    On a build whose index space is opaque (vulkan or sycl) the readings come
    from the native registry and are already numbered that way. Otherwise they
    are torch's, used only when :func:`_torch_split_slots` proves the match; a
    failed proof is logged at INFO with its reason. ``check_runtime=False``
    skips the part of that proof that reads the runtime's registry, and the
    caller then runs :func:`runtime_split_devices_match` on the answer before
    acting on it. With *with_source_index*, each entry also carries
    ``"source_index"``: the device's index in the reading it came from (the
    torch index, or the native one on an opaque build). Same probe and
    freshness rules as :func:`implicit_split_capacity`. Never raises."""
    try:
        cfg = llama_settings(config)
        readings = _implicit_split_readings(cfg, wait_for_inflight, with_every=True)
        if readings is None:
            return None
        devices, every = readings
        if len(devices) < 2 or (every and left_out_cards(every)):
            return None
        if every is not None:
            out, reason = _torch_split_slots(devices, every,
                                             check_runtime=check_runtime)
            if out is None:
                logger.info("implicit GPU split fit: not applied - %s; keeping "
                            "llama.cpp's default split", reason)
            elif with_source_index:
                for entry, d in zip(out, devices, strict=True):
                    entry["source_index"] = d.get("index")
            return out
    except Exception as e:
        logger.debug("implicit split devices unavailable (%s: %s)",
                     type(e).__name__, e)
        return None
    out = []
    for d in devices:
        idx = d.get("index")
        if not isinstance(idx, int) or idx < 0 or idx > _MAX_GPU_SPLIT_INDEX:
            return None
        entry = {"index": idx, "free": d["free"], "total": d["total"]}
        if with_source_index:
            entry["source_index"] = idx
        out.append(entry)
    if len({d["index"] for d in out}) != len(out):
        return None
    return out


def _pci_bus_number(pci_id) -> Optional[int]:
    """The bus number of a PCI address (``"0000:2d:00.0"``,
    ``"00000000:2D:00.0"``), or None when *pci_id* is not one."""
    if not isinstance(pci_id, str):
        return None
    parts = pci_id.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[1], 16)
    except ValueError:
        return None


def _llama_slots(kept: list, every: list) -> tuple[Optional[dict], str]:
    """``({gpu index: (llama.cpp slot, device_id or None, registry total)}, "")``
    for each GPU reading in *kept* (the discrete GPUs of the whole reading
    *every*), or ``(None, reason)`` when they cannot be matched to the
    runtime's own device list.

    The runtime's GPU-type devices are read once (:func:`_runtime_device_registry`).
    When every reading and every runtime device report a PCI bus, each reading
    is matched to the device on its bus, so any difference in order is
    resolved. Otherwise the lists must match in count and, position by
    position, in total memory (:func:`_totals_mismatch`)."""
    if not kept:
        return None, "no discrete GPU was read"
    indices = [d.get("index") for d in every]
    if not all(isinstance(i, int) for i in indices) or len(set(indices)) != len(indices):
        return None, f"the GPU reading has unusable device numbers {indices}"
    key = (tuple(_native_backend_ggml_names()),
           tuple((d.get("index"), d.get("pci_bus_id"), d.get("total")) for d in kept))
    cached = _LLAMA_SLOTS_CACHE.get(key)
    if cached is not None:
        return dict(cached), ""
    out, reason = _llama_slots_uncached(kept)
    if out is not None:
        _LLAMA_SLOTS_CACHE.clear()
        _LLAMA_SLOTS_CACHE[key] = dict(out)
    return out, reason


# The last proven _llama_slots answer, keyed by the runtime's ggml libraries and
# each GPU's index, PCI bus and total memory, so a load reads the registry once.
_LLAMA_SLOTS_CACHE: dict = {}


def _llama_slots_uncached(kept: list) -> tuple[Optional[dict], str]:
    """:func:`_llama_slots` without its cache."""
    registry = _runtime_device_registry()
    if registry is None:
        return None, "the llama.cpp runtime's device list could not be read"
    native = _registry_gpus(registry)
    buses = [d.get("pci_bus_id") for d in kept]
    native_buses = [_pci_bus_number(n.get("device_id")) for n in native]
    if (buses and all(isinstance(b, int) for b in buses)
            and all(isinstance(b, int) for b in native_buses)
            and len(set(native_buses)) == len(native_buses)):
        slot_of_bus = {b: pos for pos, b in enumerate(native_buses)}
        out = {}
        for d, bus in zip(kept, buses, strict=True):
            pos = slot_of_bus.get(bus)
            if pos is None:
                return None, (f"GPU {d['index']} (PCI bus {bus:02x}) is not in the "
                              f"llama.cpp runtime's device list")
            out[d["index"]] = (pos, native[pos].get("device_id"), native[pos].get("total"))
        if len({v[0] for v in out.values()}) != len(out):
            return None, "two GPUs share a PCI bus"
        return out, ""
    reason = _totals_mismatch(kept, native)
    if reason:
        return None, reason
    return {d["index"]: (pos, native[pos].get("device_id"), native[pos].get("total"))
            for pos, d in enumerate(kept)}, ""


def _on_the_runtimes_list(chosen: list) -> Optional[list]:
    """The entries of :func:`gguf_split_devices` for the GPU numbers *chosen* where the reading has
    numbers of its own (:func:`_own_numbering`), from the runtime's list by the id ``gpu_choice`` keeps
    of each (``gpu_choice.on_the_list``). A GPU whose id is not in the list, or whose slot has another card
    than the one chosen there, is left out with a warning, [] when none is there; None when one has no such
    id, or its slot has a card of another name now and another slot one of its own."""
    from localm.card_code import nvidia_ids
    from localm.config import load_config
    from localm.runtime_choice import short_card
    kept = gpu_choice.on_the_list(load_config())
    if not all(str(n) in kept for n in chosen):
        return None
    gpus = _registry_gpus(_runtime_device_registry() or [])
    if not gpus:
        return None
    buses = [_bus_of(d) for d in gpus]
    slot_of: dict[int | str, int] = {b: s for s, b in enumerate(buses) if b is not None and buses.count(b) == 1}
    for bus, ident in nvidia_ids().items():
        if bus in slot_of:
            slot_of[ident] = slot_of[bus]
    there = [short_card(str(g.get("description") or g.get("name") or "")) for g in gpus]
    found = {}
    for n in dict.fromkeys(chosen):
        ident, name, listed = kept[str(n)]
        slot = slot_of.get(int(ident[4:], 16) if ident.startswith("pci:") else ident)
        other = slot is not None and ident.startswith("pci:") and there[slot] != name
        if slot is None or (other and listed):
            logger.warning("the chosen GPU %s (%s) is not on the runtime's list", n, ident)
        elif other and name in there:
            return None
        else:
            found[n] = slot
    return [{"slot": s, "index": n, "name": str(gpus[s].get("description") or gpus[s].get("name") or f"GPU {n}"),
             "free": gpus[s].get("free"), "total": gpus[s].get("total"), "device_id": gpus[s].get("device_id"),
             "own_number": True} for n, s in found.items()]


# Parts of the reasons of gguf_split_devices that leave no doubt which card a chosen number is.
_CHOICE_IS_CLEAR = ("fewer than two discrete GPUs", "is not present", "did not report its free memory")


def gguf_split_devices(config: Optional[dict] = None, *, gpus: Optional[list] = None,
                       wait_for_inflight: bool = False, least: int = 2) -> tuple[Optional[list], str]:
    """``(devices, "")`` for a GGUF load that spreads over two or more GPUs,
    else ``(None, reason)``. With *least* 1 also for one chosen GPU beside others, and with
    ``unmeasured`` and 0 as the free memory of a chosen one that does not report it.

    The GPUs are the ``gpu_split_indices`` ones when *least* or more are set
    (in GPU numbering, the one ``localm gpus`` and the GUI show), in that
    order, else every discrete GPU by number. Each entry is ``{"slot", "index", "name", "free", "total",
    "device_id", "ratio"}``: ``slot`` is the device's position in llama.cpp's
    own device list, ``device_id`` its PCI bus id when the runtime reports
    one, ``ratio`` the ``gpu_split_ratios`` entry paired with it (None when
    ratios are not set). ``own_number`` is True when ``index`` is not the
    device's number in CUDA or HIP (:func:`_own_numbering`).

    The reading is *gpus*, else a probe (*wait_for_inflight* joins one in
    flight). On a vulkan or sycl build the devices are the runtime's own
    (:func:`native_gpu_devices`), as they are for chosen GPUs when a probe that completed lists
    none: nothing else numbers them then. Otherwise the reading is matched to the
    runtime's device list (:func:`_llama_slots`); a reading in nvidia-smi's own
    numbering on a box where torch numbers the GPUs
    (:func:`_nvidia_smi_numbering`) or in the Linux drivers' answers None when ``gpu_split_indices`` or
    ``main_gpu_index`` is set and :func:`_on_the_runtimes_list` does not tell which GPUs they are. Raises
    :class:`GpuSplitConfigError` when a configured index names an integrated
    GPU the runtime leaves out. Never raises otherwise."""
    try:
        cfg = llama_settings(config, gpus)
        configured = cfg.get("gpu_split_indices")
        chosen = None
        if isinstance(configured, (list, tuple)) and configured:
            try:
                chosen = [int(i) for i in configured]
            except (TypeError, ValueError):
                return None, f"gpu_split_indices {configured!r} is not a list of GPU numbers"
            if len(chosen) < least:
                return None, "one GPU is chosen"
        ratios = cfg.get("gpu_split_ratios") if chosen else None
        own, readings, status = _native_gpu_index_space_is_opaque(), list(gpus or ()), GPU_PROBE_OK
        if not own and not readings:
            readings, status = _list_gpus_kw(return_status=True, wait_for_inflight=wait_for_inflight)
            own = bool(chosen) and status == GPU_PROBE_OK and not readings
        if own:
            native = native_gpu_devices()
            if native is None:
                return None, "no fresh GPU reading (the runtime's device list could not be read)"
            if not native:
                return None, "fewer than two discrete GPUs"
            from localm.inference.backends.llamacpp._loader import GGML_DEV_TYPE_GPU
            candidates = [
                {"slot": d["index"], "index": d["index"], "name": d.get("name", ""),
                 "free": d.get("free"), "total": d.get("total"),
                 "device_id": d.get("device_id")}
                for d in native if d.get("type") == GGML_DEV_TYPE_GPU]
            if len(candidates) < 2:
                return None, "fewer than two discrete GPUs"
        else:
            if status != GPU_PROBE_OK or not readings:
                return None, f"no fresh GPU reading (probe status {status})"
            unnumbered = any(_own_numbering(g) for g in readings)
            told = _on_the_runtimes_list(chosen) if chosen and unnumbered else None
            if unnumbered and not told and (chosen or cfg.get("main_gpu_index") is not None):
                return None, ("the GPU numbers in the settings cannot be matched to "
                              "the cards right now: torch did not answer, and "
                              + _own_numbering_text(readings))
            kept = _engine_devices(readings)
            if chosen and not told:
                by_index = {g.get("index"): g for g in readings}
                kept_ids = {g.get("index") for g in kept}
                for i in chosen:
                    if i in by_index and i not in kept_ids and i not in left_out_cards(readings):
                        raise _integrated_gpu_refusal(i, by_index[i])
            if len(kept) < 2 and not told:
                return None, "fewer than two discrete GPUs"
            if told:
                candidates = told
            else:
                slots, reason = _llama_slots(kept, readings)
                if slots is None:
                    return None, reason
                candidates = [
                    {"slot": slots[g["index"]][0], "index": g["index"],
                     "name": str(g.get("name") or f"GPU {g['index']}"),
                     "free": g.get("free"), "total": g.get("total"),
                     "device_id": slots[g["index"]][1], "own_number": _own_numbering(g)}
                    for g in kept]
        by_index = {c["index"]: c for c in candidates}
        picked: list[dict] = []
        if chosen:
            unknown = [i for i in chosen if i not in by_index]
            if unknown:
                from localm.gpu_choice import named
                logger.warning("the chosen GPU(s) %s are not present; "
                               "the others are used", named(unknown))
            seen = set()
            for pos, i in enumerate(chosen):
                if i in by_index and i not in seen:
                    seen.add(i)
                    entry = dict(by_index[i])
                    entry["ratio"] = None
                    if isinstance(ratios, (list, tuple)) and len(ratios) == len(chosen):
                        try:
                            r = float(ratios[pos])
                            entry["ratio"] = r if r > 0 else None
                        except (TypeError, ValueError):
                            entry["ratio"] = None
                    picked.append(entry)
            if ratios and picked and any(e["ratio"] is None for e in picked):
                logger.warning("gpu_split_ratios %r does not give a positive ratio "
                               "for each of gpu_split_indices %r; the shares are "
                               "chosen automatically", ratios, chosen)
            if picked and any(e["ratio"] is None for e in picked):
                for e in picked:
                    e["ratio"] = None
        else:
            picked = [dict(c, ratio=None) for c in sorted(candidates, key=lambda c: c["index"])]
        if len(picked) < least:
            return None, ("fewer than two of the chosen GPUs are present" if least == 2 else
                          "the chosen GPU is not present")
        for e in picked:
            if not (isinstance(e["free"], int) and isinstance(e["total"], int)):
                if not chosen or least > 1:
                    return None, f"GPU {e['index']} did not report its free memory"
                e.update(free=0, total=e["total"] if isinstance(e["total"], int) else 0, unmeasured=True)
        return picked, ""
    except GpuSplitConfigError:
        raise
    except Exception as e:
        logger.debug("GPU split devices unavailable (%s: %s)", type(e).__name__, e)
        return None, f"the GPU list could not be built ({type(e).__name__})"


def _visibility_of(devices: list) -> Optional[tuple]:
    """``(variable, the cards it shows now or [] for all, each device's place among them, a variable to
    remove or None)`` for the installed llama.cpp runtime, None when it reads none (Vulkan, SYCL, Metal) or
    a device's place is not known."""
    from localm.card_use import entries
    names = _native_backend_ggml_names()
    if any("cuda" in n for n in names):
        from localm.card_code import answer
        found = answer(_llama_engine(), ask=True)
        now = found["show"].split(",") if found.get("unfit") else entries("CUDA_VISIBLE_DEVICES")
        return "CUDA_VISIBLE_DEVICES", now, [d["slot"] for d in devices], None
    if any("hip" in n for n in names) and not any(d.get("own_number") for d in devices):
        source = "HIP_VISIBLE_DEVICES" if entries("HIP_VISIBLE_DEVICES") else "CUDA_VISIBLE_DEVICES"
        return ("HIP_VISIBLE_DEVICES", entries(source), [d["index"] for d in devices],
                None if source == "HIP_VISIBLE_DEVICES" else source)
    return None


def shown_cards(devices: list) -> tuple[list, Optional[dict]]:
    """*devices* (``gguf_split_devices`` entries, with their ``units``) as the engine process
    counts them, and the environment ``card_use.enter`` gives it: each card by its place in the value this
    process has, None as a value for a variable to remove. Where the cards cannot be named that way
    the devices come back as they are, with None."""
    found = _visibility_of(devices)
    if found is None:
        return devices, None
    variable, now, places, drop = found
    if now and max(places) >= len(now):
        logger.warning("%s=%s has no entry for each card of this load (%s); the engine sees every card",
                       variable, ",".join(now), places)
        return devices, None
    env: dict = {variable: ",".join(now[p] if now else str(p) for p in places)}
    if drop:
        env[drop] = None
    return [{**d, "slot": k} for k, d in enumerate(devices)], env


def by_share(devices: list) -> list:
    """*devices* (``gguf_split_devices`` entries) with their ``units``: the ratio of each, else its
    free memory in MiB."""
    return [{**d, "units": d.get("ratio") or max(1, d["free"] >> 20)} for d in devices]


def chosen_cards(config: Optional[dict] = None, *, gpus: Optional[list] = None) -> Optional[list]:
    """The cards the person chose for a llama.cpp load, as ``gguf_split_devices`` entries with their
    ``units`` (:func:`by_share`): those of gpu_split_indices that are present, in that order, or
    main_gpu_index where no others are chosen. None when nothing is chosen, on a computer
    with one card, when the cards cannot be matched and when the only choice is graphics inside the
    processor. Raises GpuSplitConfigError when such graphics are one of several gpu_split_indices.
    Blocks."""
    cfg = llama_settings(config, gpus)
    ticked = cfg.get("gpu_split_indices")
    if not ticked:
        return None
    try:
        devices, reason = gguf_split_devices(cfg, gpus=gpus, wait_for_inflight=True, least=1)
    except GpuSplitConfigError:
        if len(ticked) > 1:
            raise
        devices, reason = None, "it is graphics inside the processor"
    if not devices:
        logger.info("the chosen cards %r are not matched: %s", cfg.get("gpu_split_indices"), reason)
        return None
    return by_share(devices)


def leading_card(devices: list, config: Optional[dict] = None) -> dict:
    """The one of *devices* for what lies on a single card: main_gpu_index, else the one with the
    most free memory, with a warning when main_gpu_index names another one."""
    main = llama_settings(config).get("main_gpu_index")
    lead = max(devices, key=lambda d: (d["index"] == main, d["free"]))
    if main is not None and lead["index"] != main:
        logger.warning("main_gpu_index=%s is not one of the GPUs this load uses (%s); GPU %s is the "
                       "primary instead", main, ", ".join(str(d["index"]) for d in devices), lead["index"])
    return lead


def card_names(devices: list) -> str:
    """*devices* for a log line: ``GPU 1 (RTX A4000), GPU 3 (RTX A4000)``."""
    return ", ".join(f"GPU {d['index']} ({d['name']})" for d in devices)


def split_device_count(config: Optional[dict] = None) -> int:
    """How many DETECTED devices the configured gpu_split resolves to - the
    DETECTED/labelling signal, NOT a load-safety gate.

    This is the exact signal ``vram_capacity()`` uses to decide whether its total
    is COMBINED across a split (>= 2) or the single main GPU (< 2): the same
    ``resolve_gpu_split`` + detected-device re-filter. Callers that LABEL a VRAM
    number ("combined across N GPUs" vs "your main GPU's") must gate on this, not
    on the raw ``gpu_split_indices`` length - a stale/typo'd index or a GGUF-only
    box (no ``list_gpus``) leaves a 2-entry split resolving to one device, where
    the number is single-GPU and calling it "combined" would mislabel it.

    Do NOT use this to decide "will the loader ACTUALLY apply a multi-device
    split" (a VRAM preflight, a swap decision, a "your split spans N cards"
    notice): on a build whose GPU index space is opaque to list_gpus() (vulkan
    or sycl - see :func:`_native_gpu_index_space_is_opaque`) the real split
    devices live in the native backend's own index space, which
    ``list_gpus()`` (torch.cuda / nvidia-smi) is structurally blind to, so the
    detected re-filter here COLLAPSES a live, working 2-way split to < 2. That
    is the honest answer
    for a LABEL (``vram_capacity()`` itself cannot sum a split it cannot measure,
    so it too falls back to the single-GPU number, and calling that "combined"
    would lie), but the WRONG answer for a load-safety gate. Use
    :func:`applied_split_device_count` for the "will a split be applied at load
    time" question - it mirrors :func:`apply_gpu_split`'s own gate and does not
    apply the detected re-filter.

    Returns 0 when no split is configured (the common single-GPU path, with no
    hardware probe); otherwise the count of valid split devices (0/1 = effectively
    single, 2+ = combined)."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    split = cfg.get("gpu_split_indices")
    if not split:
        return 0
    gpus = list_gpus()
    pairs = resolve_gpu_split(split, cfg.get("gpu_split_ratios"), gpus=gpus)
    by_index = {g.get("index") for g in gpus}
    return len([idx for idx, _ in pairs if idx in by_index])


def applied_split_device_count(config: Optional[dict] = None) -> int:
    """How many devices the loader will ACTUALLY tensor_split across for a
    GGUF/llama.cpp load - the loader-truth counterpart to
    :func:`split_device_count`'s DETECTED/labelling count.

    Mirrors :func:`apply_gpu_split`'s own gate (``len(resolve_gpu_split(...)) < 2``
    -> no split), so it answers "will a multi-device split be applied at load
    time", NOT "can we MEASURE that split's combined VRAM". The two counts differ
    on exactly one axis: the detected-device re-filter that
    :func:`split_device_count` / :func:`vram_capacity` apply against
    :func:`list_gpus` AFTER ``resolve_gpu_split``. That filter is CORRECT for a
    VRAM LABEL (you cannot honestly call a number "combined across N GPUs" when
    ``list_gpus()`` only measured one device), but WRONG for a load-safety gate on
    a build whose GPU index space is opaque to list_gpus() (vulkan or sycl),
    where ``resolve_gpu_split`` passes the configured indices through
    UNVALIDATED in the native backend's own index space - a
    real 2-way split ``list_gpus()`` (torch.cuda / nvidia-smi) is structurally
    blind to. There this returns 2 while :func:`split_device_count` collapses to
    < 2. On a box whose index space is NOT opaque, with a detected device list,
    the two are IDENTICAL (``resolve_gpu_split`` already dropped unknown
    indices, so that later re-filter is a proven no-op).

    Deliberately does NOT pass ``gpus=`` (so ``resolve_gpu_split`` calls
    ``list_gpus()`` itself) and does NOT re-filter the result - exactly what
    :func:`apply_gpu_split` does, which is what makes this the loader truth rather
    than a measurability check.

    Returns 0 when no split is configured (the common path, no hardware probe);
    otherwise the count ``resolve_gpu_split`` yields. Domain is {0} U {2, 3, ...}:
    a single surviving index collapses to 0, same as ``apply_gpu_split`` leaving
    the native single-GPU default untouched."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    if not cfg.get("gpu_split_indices"):
        return 0
    return len(resolve_gpu_split(
        cfg.get("gpu_split_indices"), cfg.get("gpu_split_ratios")))


def _list_gpus_reading(deadline: Optional[float] = None, *,
                       wait_for_inflight: bool = False) -> tuple:
    """``(gpus, status)`` from :func:`list_gpus`, tolerant of a test double patched
    in as a plain no-kwarg callable - the bare-list contract that test modules
    stubbing ``list_gpus`` rely on. A double whose signature does
    not accept ``return_status`` is called bare and its reading treated as
    :data:`GPU_PROBE_OK`: it models a completed probe, exactly as a bare stub did
    before the status channel existed, so only a REAL status-capable probe can ever
    report itself stale/busy here. Signature-inspected rather than a blanket
    ``except TypeError`` so a genuine ``TypeError`` raised INSIDE ``list_gpus`` is
    never mistaken for a rejected kwarg and swallowed. In
    production ``list_gpus`` always accepts ``return_status``, so the bare branch is
    a test-only affordance, never taken by the real probe.

    *deadline* is forwarded to ``list_gpus`` only when given (None leaves its
    default cap untouched), so an OFF-event-loop caller can spend a longer budget on
    a cold driver init that overruns the short server cap - the only way to get a
    FRESH first-load reading (a timed-out probe cannot be retried: it is abandoned,
    not cancelled, and a retry short-circuits to the frozen last-known-good).

    *wait_for_inflight* (opt-in, off-loop callers only - see :func:`list_gpus`)
    JOINS a probe another caller already holds (e.g. the GUI's 2.5s stats
    heartbeat) instead of taking an instant BUSY + stale reading. Forwarded only
    when the callable's signature can accept it (a named parameter or
    ``**kwargs``), so a status-capable test double without it keeps working."""
    try:
        params = inspect.signature(list_gpus).parameters
        accepts = "return_status" in params
        accepts_wfi = ("wait_for_inflight" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()))
    except (TypeError, ValueError):
        accepts = False
        accepts_wfi = False
    if accepts:
        kw = {"return_status": True}
        if deadline is not None:
            kw["deadline"] = deadline
        if wait_for_inflight and accepts_wfi:
            kw["wait_for_inflight"] = True
        return list_gpus(**kw)
    return list_gpus(), GPU_PROBE_OK


def vram_capacity_joined(*, llama: bool = False, ask: bool = True) -> tuple:
    """``(info, status)`` from :func:`vram_capacity`, with its *llama* and *ask*, for a caller deciding a
    model's placement off the event loop. It joins a probe already in flight
    (``wait_for_inflight``) instead of answering :data:`GPU_PROBE_BUSY` with
    the last reading, so it can block up to :func:`list_gpus`' default
    deadline: never call it on the event loop.

    Tolerant of test doubles patched in for ``vram_capacity``, ``vram_info``
    or ``list_gpus``: ``return_status`` and ``wait_for_inflight`` are passed
    only when all three accept them, and an answer that is not an
    ``(info, status)`` pair is read as ``info`` with :data:`GPU_PROBE_OK`."""
    chain = (vram_capacity, vram_info, list_gpus)
    kw = {}
    if all(_takes_kwarg(f, "return_status") for f in chain):
        kw["return_status"] = True
        if all(_takes_kwarg(f, "wait_for_inflight") for f in chain):
            kw["wait_for_inflight"] = True
    if llama and _takes_kwarg(vram_capacity, "llama"):
        kw["llama"] = True
    if not ask and _takes_kwarg(vram_capacity, "ask"):
        kw["ask"] = False
    result = vram_capacity(**kw)
    if isinstance(result, tuple) and len(result) == 2:
        return result
    return result, GPU_PROBE_OK


def _takes_kwarg(fn, name: str) -> bool:
    """Whether callable *fn* accepts keyword argument *name* (by name or
    through ``**kwargs``); False when its signature cannot be read. A mock
    patched in with a callable ``side_effect`` is judged by that callable,
    which is what receives the arguments."""
    side_effect = getattr(fn, "side_effect", None)
    if callable(side_effect) and not inspect.isclass(side_effect):
        fn = side_effect
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def gpu_split_shortfall(vram_required: int, config: Optional[dict] = None,
                        *, return_status: bool = False,
                        deadline: Optional[float] = None,
                        return_shares_adaptive: bool = False):
    """``[{"index", "needed", "free"}, ...]`` for every configured split device
    whose free VRAM, read from a FRESH probe this call (:data:`GPU_PROBE_OK`),
    cannot cover its proportional share of *vram_required*. Empty when no split is
    configured, fewer than two split devices resolve, every device has live
    headroom, OR the live per-device check could not run this call (see the probe
    freshness contract below). A shortfall entry is emitted ONLY under a fresh
    ``GPU_PROBE_OK`` reading, so every ``free`` in the result is a current
    measurement a caller may quote to the user as fact.

    ``vram_capacity()`` is an AGGREGATE check: it proves total combined free VRAM
    across the split is enough, but with a PINNED ``gpu_split_ratios``,
    ``apply_gpu_split()`` (the GGUF/llama.cpp backend's tensor_split writer)
    divides a model by that static per-config ratio with NO live per-device
    capacity awareness of its own - unlike the HF/transformers backend, whose
    ``device_map="auto"`` is built from live per-device
    ``torch.cuda.mem_get_info()`` free VRAM instead (see ``backends/hf.py``'s
    ``_cuda_device_map``), so it already self-corrects. Without this check, a model
    too big for one device's actual share could still pass the aggregate check (e.g.
    another already-loaded model sits asymmetrically on one split device more than
    another) and reach llama.cpp's native loader with too little room on that device
    - not always a catchable Python exception, since the native loader can hard-abort
    the WORKER process rather than return NULL (that abort is contained to the
    isolated load worker, never the server - see
    ``backends/llamacpp/_runner.py``). Callers should treat a non-empty result on a
    pinned-ratio split as a hard refusal for a GGUF-backend load (see
    ``http_server.switch_engine``), not merely a warning.

    With ratios UNSET the loader itself now adapts: the parent pins
    :func:`resolve_auto_split_ratios`'s free-VRAM-proportional shares into the
    load, and this gate computes its per-device shares with the SAME auto
    ratios (from its own fresh reading, below). When those adaptive shares
    are in effect, the asymmetric-occupancy refusal is structurally
    impossible (a device's proportional share fits its free whenever the
    aggregate fits), so a non-empty result means the COMBINED estimate is
    short - which ``switch_engine`` defers to the backend's split-aware
    sizing instead of hard-refusing, the same posture as the single-GPU path.
    But auto can DECLINE (a configured index not currently
    detected, a device without a free reading) and fall back to the equal-
    share math, where that invariant does NOT hold and a non-empty result is
    exactly the pre-feature per-device hazard - so a caller deciding
    refuse-vs-defer MUST know which math produced the result, not infer it
    from the config shape. ``return_shares_adaptive=True`` appends that
    fact: ``True`` only when live auto ratios were actually used for the
    shares below; ``False`` for pinned ratios, the equal fallback, and every
    early return (no split, opaque-index-space skip, non-OK probe - where the
    list is empty anyway). Appended AFTER ``status`` when both opt-ins are set:
    ``(shortfall, status, shares_adaptive)``; alone:
    ``(shortfall, shares_adaptive)``. The bare-call shape is untouched.

    Probe freshness. ``list_gpus()`` is deadline-bounded: on a
    TIMEOUT/BUSY it serves a FROZEN last-known-good reading. The default deadline
    now waits out a legitimate cold driver init (see ``_GPU_PROBE_DEADLINE``), but
    a wedged/contended driver can still overrun it, and a caller passing a short
    deadline still times out a cold init, so a non-OK status here is possible and
    is handled, not treated as a fault. This gate
    therefore does NOT compute a shortfall from a stale reading and does NOT refuse
    on one (refusing would break every working box's first load); on a non-OK probe
    it returns ``[]`` (best-effort admit, logged at debug), relying on the isolated
    worker's contained abort above as the backstop. An empty bare-list result thus
    cannot, on its own, be told apart from "verified all-clear": a caller that must
    distinguish "checked, clear" from "could not check" MUST pass
    ``return_status=True`` to receive ``(shortfall, status)`` carrying the underlying
    :data:`GPU_PROBE_OK` / :data:`GPU_PROBE_TIMEOUT` / :data:`GPU_PROBE_BUSY`.

    Completeness (the blindness axis) is NOT gated on here, because the
    directions are asymmetric. ``list_gpus`` tags each device :data:`FREE_SCOPE_DEVICE`
    (the board's number) or :data:`FREE_SCOPE_PROCESS` (counts ONLY this process's own
    allocations - blind to every other process; Windows + AMD with no device-global
    source). A PROCESS-scoped reading OVER-states free (``total`` minus only OUR use,
    missing an out-of-process model's VRAM, or another app's), so in the REFUSE
    direction this gate governs, ignoring the tag is SOUND: if even the over-stated
    ``free`` is short, the real free is shorter still, and the refusal is correct. Only
    the quoted figure is imprecise, and it errs by over-stating what is available, so it
    never talks a user out of a load that would in fact fit.

    Omitting a PROCESS-scoped device from the check trades a SOUND refusal for a
    permit, and the load then reaches llama.cpp too small and dies in the worker
    instead of returning a clean 503.

    The blindness that DOES bite is the PERMIT direction - a blind ``free`` can read
    comfortable while the board is genuinely full - and it is not detectable from the
    reading itself, so no per-device tag check here can catch it. A permit-side caution
    (e.g. prefer single-resident on a PROCESS-scoped reading) belongs with the aggregate
    gate that owns eviction, not with this per-device fit check.

    Only meaningful for the GGUF/llama.cpp load path - callers should gate on that
    themselves (e.g. via ``inference.engine._is_gguf``); this function has no way to
    know which backend a given load will use.

    Takes no headroom margin of its own (a device with EXACTLY enough
    free for its proportional share passes) - if a caller wants the same safety
    margin the aggregate ``vram_capacity()`` check demands, add it to *vram_required*
    before calling (e.g. ``vram_required + headroom``), so a per-device share is not
    held to a thinner margin than the aggregate ceiling it composes with.

    With ``return_status=True`` returns ``(shortfall, status)``; otherwise the bare
    ``shortfall`` list (the historical shape every existing caller relies on).

    *deadline* is forwarded to the underlying ``list_gpus`` probe (None leaves its
    default). The default is cold-init-tolerant (see ``_GPU_PROBE_DEADLINE``), so a
    cold driver init completes and yields a FRESH per-device reading instead of
    timing out into the best-effort admit above; :data:`_GPU_PROBE_CLI_DEADLINE` is
    an alias of it kept for the callers that pass it explicitly. The knob remains
    for a caller that wants a shorter wait (it then falls into that admit on a
    cold first load). An on-loop caller must not probe inline at all - every
    server call site offloads via ``run_in_executor``.
    """
    from localm.config import load_config
    cfg = config if config is not None else load_config()

    def _ret(shortfall, status, shares_adaptive=False):
        out = [shortfall]
        if return_status:
            out.append(status)
        if return_shares_adaptive:
            out.append(shares_adaptive)
        return out[0] if len(out) == 1 else tuple(out)

    if not cfg.get("gpu_split_indices"):
        # No split configured: a conclusive answer that needs no hardware probe.
        return _ret([], GPU_PROBE_OK)
    if _native_gpu_index_space_is_opaque():
        # On a build whose GPU index space is opaque to list_gpus() (vulkan
        # or sycl) the configured split indices live in the native backend's
        # own index space at load time, which list_gpus() (torch.cuda /
        # nvidia-smi) cannot see or order - torch index N is NOT that
        # backend's index N (resolve_preferred_device documents exactly this
        # hazard). A per-device share check here would measure the WRONG
        # cards: a silent no-op when torch sees nothing, a wrong
        # refusal/pass on a mixed box. Per-device fit cannot be checked
        # honestly on such a backend, so it is not - and the skip is
        # SURFACED rather than presented as a check that passed. Logged at
        # INFO, not debug and not WARNING: the skip is benign whenever the
        # model fits. The GGUF load is subprocess-isolated, so an oversized
        # model still fails as a catchable error.
        logger.info(
            "gpu_split_shortfall: skipping the per-device split VRAM preflight on "
            "this backend - the configured split indices are in the native "
            "backend's own index space, which list_gpus() cannot map to a card, "
            "so no per-device check can name the right device (GPU-SPLIT-VKINDEX); "
            "relying on the subprocess-isolated loader to catch an oversized load "
            "instead.")
        # Conclusive skip with no probe, so it mirrors the no-split return above
        # and reports GPU_PROBE_OK - NOT a non-OK "stale probe" status: nothing
        # was probed, and (like the no-split branch) this is a deterministic
        # routing decision, not an inconclusive reading.
        return _ret([], GPU_PROBE_OK)

    gpus, status = _list_gpus_reading(deadline)
    if status != GPU_PROBE_OK:
        # No FRESH reading this call: list_gpus served a frozen last-known-good value
        # (or []) after a probe TIMEOUT/BUSY. This gate's whole contract is a LIVE
        # per-device check, so it neither quotes that stale "free" as a current
        # figure NOR refuses on it: a non-OK probe can be a healthy box
        # whose driver is merely busy/contended (or a caller-shortened deadline on a
        # cold init - see _GPU_PROBE_DEADLINE), so refusing would break working
        # setups on a routine slow probe. The check could not
        # run this call -> admit best-effort, surfaced via debug + the returned status,
        # never a silent success. The GGUF/embedder load runs in an isolated worker
        # whose native abort is contained to that child - the backstop a
        # best-effort admit relies on.
        logger.debug("gpu_split_shortfall: probe status=%s (no fresh per-device VRAM "
                     "reading); admitting split load best-effort, per-device fit "
                     "unverified this call", status)
        return _ret([], status)

    # Judge each device by the share the loader will ACTUALLY give it. With
    # ratios unset the loader gets the auto free-VRAM-proportional split
    # (resolve_auto_split_ratios, computed here from THIS SAME fresh reading,
    # so gate and shares come from one snapshot) - under which a device's
    # share is needed_i = R * free_i / total_free <= free_i whenever the
    # aggregate R fits, making the asymmetric-occupancy refusal structurally
    # impossible; a non-empty result then means the COMBINED estimate is
    # short. Pinned ratios keep the historical static-share math (the loader
    # will not adapt for them). Auto declining (a device's free unmeasurable,
    # a configured index not detected) falls back to the historical
    # equal-split math unchanged - and shares_adaptive stays False there, so
    # a refuse-vs-defer caller (switch_engine) can tell a genuine adaptive
    # all-short result from the pre-feature static-share hazard (see the
    # docstring: the invariant above holds ONLY for adaptive shares).
    cfg = llama_settings(cfg, gpus)
    cfg_ratios = cfg.get("gpu_split_ratios")
    shares_adaptive = False
    if not cfg_ratios:
        auto_ratios = resolve_auto_split_ratios(cfg, gpus=gpus)
        shares_adaptive = auto_ratios is not None
        cfg_ratios = auto_ratios
    pairs = resolve_gpu_split(
        cfg.get("gpu_split_indices"), cfg_ratios, gpus=gpus)
    if len(pairs) < 2:
        return _ret([], status)
    by_index = {g.get("index"): g for g in gpus}
    total_ratio = sum(ratio for _, ratio in pairs)
    if total_ratio <= 0:
        return _ret([], status)
    shortfall = []
    for idx, ratio in pairs:
        g = by_index.get(idx)
        if g is None or g.get("free") is None:
            # Structural guard for a malformed/absent device dict ONLY - NOT the
            # "probe could not run" handler (that is the status != OK branch above).
            # Under GPU_PROBE_OK, list_gpus emits an int "free" for every device and
            # DROPS a non-reporting one (see :493/:525), so this branch is dead in
            # production; it only stops a None-free entry (e.g. test-injected) from
            # crashing the loop.
            continue
        # NOTE: NOT gated on g["free_scope"] - see the blindness paragraph in
        # the docstring.
        needed = int(vram_required * (ratio / total_ratio))
        free = g["free"]
        if free < needed:
            shortfall.append({"index": idx, "needed": needed, "free": free})
    return _ret(shortfall, status, shares_adaptive)


def _device_choice_configured(cfg: dict) -> bool:
    """True when the user actually chose a device: a GPU split, or a Main GPU.

    ONE definition of "nothing configured", shared by :func:`resolve_preferred_device`
    and :func:`visible_device_order`. Both answer ``None`` in that case, and - this is
    the load-bearing part - neither may probe the driver to find that out: the answer
    comes from config alone. Keeping the gate in one place is what stops the two from
    drifting: a caller that reaches list_gpus() eagerly, BEFORE delegating to the
    gated resolve_preferred_device, makes an unconfigured box pay for a GPU probe
    (torch init, or the nvidia-smi fallback) to compute the same ``None`` the
    config could have answered for free.
    """
    return bool(cfg.get("gpu_split_indices")) or cfg.get("main_gpu_index") is not None


def resolve_preferred_device(config: Optional[dict] = None, *,
                            gpus: Optional[list] = None) -> Optional[int]:
    """The one card a media workload runs on: the only ``gpu_split_indices`` entry; of
    several, the one with the MOST live free VRAM; without a split, ``main_gpu_index``. ``None`` when
    nothing is configured, or when no torch-visible device can be named honestly. The
    cards a ComfyUI sees beside it: :func:`visible_device_order`.

    It is NOT :func:`resolve_main_gpu_index`, which resolves an unset value to
    device 0 - using that here would silently pick card 0 and ignore the split.

    INDEX SPACE (this is load-bearing): the answer is always a TORCH device index,
    because media runs on torch (ComfyUI), and :func:`list_gpus` enumerates via
    torch.cuda. It must never leak :func:`resolve_gpu_split`'s pass-through: on a
    build whose GPU index space is opaque to list_gpus() (vulkan or sycl - see
    :func:`_native_gpu_index_space_is_opaque`) that function returns indices
    UNVALIDATED, in the native backend's own index space, which torch does not
    share. Handing one of those to ComfyUI as a CUDA/HIP id would name the wrong card. So a
    device is returned only when it is genuinely torch-visible; otherwise ``None``, and
    ComfyUI keeps its own default.
    """
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    split = cfg.get("gpu_split_indices")
    main = cfg.get("main_gpu_index")
    if not _device_choice_configured(cfg):
        return None                 # nothing configured: do not invent a device
    devices = gpus if gpus is not None else listed_gpus()
    if _driver_numbered(devices):
        return None                 # the Linux driver files' numbers are not torch's
    cfg = in_torch_numbers(cfg, devices)
    split, main = cfg.get("gpu_split_indices"), cfg.get("main_gpu_index")
    by_index = {g.get("index"): g for g in devices}
    if not by_index:
        # No torch-visible device at all, so any index we named would be a guess in an
        # index space we cannot check. Let ComfyUI choose; do not pretend to know.
        return None
    if split:
        pairs = resolve_gpu_split(split, cfg.get("gpu_split_ratios"), gpus=devices)
        if len(pairs) >= 2:
            visible = [idx for idx, _ in pairs if idx in by_index]
            measured = [(idx, by_index[idx]["free"]) for idx in visible
                        if by_index[idx].get("free") is not None]
            if measured:
                return max(measured, key=lambda t: t[1])[0]
            if visible:
                # Split devices ARE torch-visible but none reports free VRAM, so the
                # capacity-informed choice cannot be made. Lead with the first visible
                # one and SAY SO: it may not be the emptiest card. Warned, not
                # raised - refusing would break a working setup over a probe that is
                # allowed to be unmeasurable.
                logger.warning(
                    "gpu_split is configured but no split device reports free VRAM, so "
                    "the best card cannot be chosen for media; defaulting to device %d, "
                    "which may have less free VRAM than its peers.", visible[0])
                return visible[0]
            # NOT ONE configured split device is torch-visible. resolve_gpu_split()
            # passes indices through UNVALIDATED on a build whose GPU index space
            # is opaque to list_gpus() (vulkan or sycl), so these are very likely
            # native-backend indices, which mean something else entirely to
            # torch. Naming one would point ComfyUI at the wrong card. Say so and
            # let ComfyUI default.
            logger.warning(
                "gpu_split %r resolves to no torch-visible device, so media cannot name "
                "one: those indices are not in torch's index space (a vulkan-only or "
                "sycl-only llama.cpp split does this). Leaving the device to ComfyUI's "
                "default.",
                split)
            return None
        # One chosen device, or one left of several (resolve_gpu_split() has already
        # WARNED about the dropped indices). With none left the main-index answer below
        # stands.
        left = [i for i in dict.fromkeys(split) if i in by_index]
        if len(left) == 1:
            return left[0]
    if main is None:
        return None
    idx = resolve_main_gpu_index(main, gpus=devices)
    return idx if idx in by_index else None


def listed_gpu_order(config: Optional[dict] = None) -> Optional[list]:
    """The ``gpu_split_indices`` GPU numbers, duplicates dropped, when two or
    more are listed in another order than by number; else None. Reads only
    the config. Never raises."""
    from localm.config import load_config
    try:
        cfg = config if config is not None else load_config()
        raw = cfg.get("gpu_split_indices")
        if not isinstance(raw, (list, tuple)):
            return None
        order = list(dict.fromkeys(int(i) for i in raw))
    except Exception:
        return None
    return order if len(order) >= 2 and order != sorted(order) else None


def torch_cards(maker: Optional[str] = None, config: Optional[dict] = None) -> tuple[list, Optional[dict]]:
    """The chosen cards for a chat model that runs on PyTorch, and the environment that shows its process
    these and no other one (:func:`cards_env`; *maker* as there): ``gpu_split_indices`` in their order,
    else ``main_gpu_index``, each ``{"index", "name", "share"}``, ``share`` its ``gpu_split_ratios``
    entry or None. ``([], None)`` when nothing is chosen, on a computer with one card, and, with a
    warning naming why, when the cards cannot be shown that way. Chosen cards that are not detected are
    left out. Blocks."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    if not _device_choice_configured(cfg):
        return [], None
    chosen = cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]

    def not_shown(reason: str) -> tuple[list, Optional[dict]]:
        logger.warning("the chosen cards %s are not shown to PyTorch alone: %s", chosen, reason)
        return [], None
    reading, status = list_gpus(return_status=True, wait_for_inflight=True)
    gpus: list = list(reading or [])
    if status != GPU_PROBE_OK:
        return not_shown(f"no fresh GPU reading, probe status {status}")
    if len(gpus) < 2:
        return [], None
    if any(_own_numbering(g) for g in gpus):
        return not_shown(f"torch did not answer, and {_own_numbering_text(gpus)}")
    cfg = in_torch_numbers(cfg, gpus)
    ticked: list = list(cfg.get("gpu_split_indices") or [])
    ratios: list = list(cfg.get("gpu_split_ratios") or []) if ticked else []
    if ratios and (len(ratios) != len(ticked) or not all(isinstance(r, (int, float)) and r > 0 for r in ratios)):
        logger.warning("gpu_split_ratios %s are not one share above 0 for each of the GPUs %s; each GPU "
                       "gets its part by what it has free", ratios, chosen)
        ratios = []
    share: dict = dict(zip(ticked, ratios, strict=True)) if ratios else {}
    by_index: dict = {g.get("index"): g for g in gpus}
    wanted: list = list(dict.fromkeys(ticked or [cfg.get("main_gpu_index")]))
    cards = [{"index": i, "name": by_index[i].get("name"), "share": share.get(i)} for i in wanted if i in by_index]
    if len(cards) < len(wanted):
        logger.warning("of the chosen cards %s only %s are detected", chosen, [c["index"] for c in cards])
    env = cards_env([c["index"] for c in cards], gpus, maker) if cards else None
    return (cards, env) if env else ([], None)


def visible_device_order(config: Optional[dict] = None, *,
                         gpus: Optional[list] = None) -> Optional[list]:
    """The cards a ComfyUI started by localm sees: the chosen ones
    (``gpu_split_indices``, else ``main_gpu_index``) with the PREFERRED one FIRST, or
    ``None`` when no device should be named. ComfyUI's ``Select*Device`` nodes place
    components on these and on no other card (:func:`comfy_env`).

    Every index is torch-visible by construction (:func:`resolve_preferred_device` and
    :func:`list_gpus` share torch's index space), so this never emits a native-backend
    (vulkan/sycl) index.

    NOTE the consequence, which callers must respect: after this reorder the preferred
    card becomes torch index 0, so a workflow's ``gpu:N`` refers to the REORDERED
    position, not to localm's own ``list_gpus`` index. Anything emitting ``gpu:N`` into
    a workflow has to map through this order, not around it.
    """
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    if not _device_choice_configured(cfg):
        # Nothing configured, so the answer is None either way - take it from config and
        # do NOT probe. This gate mirrors resolve_preferred_device's own (both call the
        # shared helper): without it, every ComfyUI spawn on an unconfigured box pays for
        # a driver probe to learn what config already knew. Callers put
        # this on the launch path (comfy_client.comfy_child_env), so the probe is not free.
        return None
    devices = gpus if gpus is not None else listed_gpus()
    chosen = resolve_preferred_device(cfg, gpus=devices)
    if chosen is None:
        return None
    listed = {g.get("index") for g in devices}
    ticked = [i for i in in_torch_numbers(cfg, devices).get("gpu_split_indices") or () if i in listed]
    return list(dict.fromkeys([chosen, *ticked]))


def cards_env(cards: list, gpus: list, maker: Optional[str] = None) -> Optional[dict]:
    """The environment that shows a program only *cards* (indices of the ``list_gpus``
    reading *gpus*), in that order; it counts them from 0. *maker* is ``"cuda"``, ``"rocm"``, or
    None for a program that may be either.

    NVIDIA cards are named by their UUID, which holds in every device order. Where the driver gives
    none, and for ROCm, each card is named by its place in the value this process has. A None value
    is a variable to remove. None when *gpus* is one card, and, with a warning, when that value has no
    such place."""
    if len(gpus) < 2:
        return None
    from localm.card_use import entries
    if maker != "rocm":
        from localm.card_code import nvidia_ids
        ids, bus_of = nvidia_ids(), {g.get("index"): g.get("pci_bus_id") for g in gpus}
        named = [i for i in (ids.get(bus_of.get(c)) for c in cards) if i]
        if named and len(named) == len(cards):
            return {"CUDA_VISIBLE_DEVICES": ",".join(named)}
    names = {"cuda": ["CUDA_VISIBLE_DEVICES"], "rocm": ["HIP_VISIBLE_DEVICES"]}.get(
        maker or "", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"])
    outside = [entries("CUDA_VISIBLE_DEVICES")] if maker == "cuda" else [
        entries("HIP_VISIBLE_DEVICES"), entries("CUDA_VISIBLE_DEVICES")]
    now = next((e for e in outside if e), [])
    if now and max(cards) >= len(now):
        logger.warning("the visible cards %s have no place for each of the cards %s; the program sees "
                       "every card", ",".join(now), cards)
        return None
    env: dict = dict.fromkeys(names, ",".join(now[c] if now else str(c) for c in cards))
    if maker == "rocm" and not outside[0] and outside[1]:
        env["CUDA_VISIBLE_DEVICES"] = None
    return env


def comfy_env(config: Optional[dict] = None, *, names: Optional[list] = None) -> Optional[dict]:
    """The environment that shows a ComfyUI only the cards of :func:`visible_device_order`, None
    when no device should be named. *names*, when given, receives what LocaLM calls each of them, in that order:
    ``GPU 2 (RTX A4000)``, the name alone where the card has no number in the settings."""
    from localm.config import load_config
    cfg = config if config is not None else load_config()
    if not _device_choice_configured(cfg):
        return None
    devices = listed_gpus()
    order = visible_device_order(cfg, gpus=devices)
    env = cards_env(order, devices) if order else None
    if env is not None and names is not None:
        names[:] = _in_the_settings([g for i in order or () for g in devices if g.get("index") == i])
    return env


def _in_the_settings(cards: list) -> list:
    """What LocaLM calls each of *cards*, entries of a ``list_gpus`` reading, by its number in the settings."""
    natives = native_gpu_devices() or [] if _native_gpu_index_space_is_opaque() else None
    shown = [card if natives is None else _same_card(card, natives) for card in cards]
    return [str(card.get("name")) if entry is None else card_names([{"index": entry["index"], "name": card.get("name")}])
            for card, entry in zip(cards, shown, strict=True)]


@dataclass(frozen=True)
class MediaCard:
    """The card of a media engine: its number *index* in the settings, None for the engine's own
    choice, and its PCI *bus*. ``env`` shows the engine that card alone (:func:`cards_env`), ``number``
    is its number in torch's order, ``listed`` what the choice was made among, ``vulkan_order``: that is
    in the order Vulkan gives the separate cards. ``shares_bus``: another of them has the same PCI bus
    number, in another PCI domain or as another device of that bus. ``kept``: the engine's process lies on the card already and nothing was
    read."""
    index: Optional[int] = None
    env: Optional[dict] = None
    listed: tuple = ()
    kept: bool = False
    bus: Optional[int] = None
    number: Optional[int] = None
    vulkan_order: bool = False
    shares_bus: bool = False

    def of(self, gpus: list) -> list:
        """The entries of the ``list_gpus`` reading *gpus* that are this card: by its bus, by its
        number when no entry has the bus."""
        return ([g for g in gpus if self.bus is not None and _bus_of(g) == self.bus]
                or [g for g in gpus if self.number is not None and g.get("index") == self.number])


def _bus_of(gpu: dict) -> Optional[int]:
    """The PCI bus number of a ``list_gpus`` or ``native_gpu_devices`` entry, or None."""
    bus = gpu.get("pci_bus_id")
    return bus if isinstance(bus, int) else _pci_bus_number(gpu.get("device_id"))


def _same_card(gpu: dict, gpus: list) -> Optional[dict]:
    """The entry of *gpus* that is the card *gpu* of another reading: by PCI bus, by its name when the
    bus is not known. None when none or several are."""
    bus = _bus_of(gpu)
    same = [g for g in gpus if (_bus_of(g) == bus if bus is not None else
                                gpu.get("name") and g.get("name") == gpu["name"])]
    return same[0] if len(same) == 1 else None


def in_torch_numbers(cfg: dict, gpus: list) -> dict:
    """*cfg* with its GPU numbers in those of the reading *gpus*. They differ where the llama.cpp
    runtime numbers the cards itself (Vulkan, SYCL); a number whose card is not in *gpus* is
    left out there."""
    if not _native_gpu_index_space_is_opaque():
        return cfg
    natives = {d["index"]: d for d in native_gpu_devices() or []}

    def number(i) -> Optional[int]:
        found = _same_card(natives[i], gpus) if i in natives else None
        if found is None and i is not None:
            logger.warning("GPU %s of the settings could not be told apart among the cards PyTorch lists; "
                           "it is left out", i)
        return None if found is None else found["index"]
    split, ratios = cfg.get("gpu_split_indices") or [], cfg.get("gpu_split_ratios") or []
    shares = ratios if len(ratios) == len(split) else [None] * len(split)
    ticked = [(n, s) for n, s in zip(map(number, split), shares, strict=True) if n is not None]
    return dict(cfg, gpu_split_indices=[n for n, _s in ticked] or None,
                gpu_split_ratios=[s for _n, s in ticked] if ratios and None not in shares else None,
                main_gpu_index=number(cfg.get("main_gpu_index")))


def card_is_among(card: object, numbers) -> bool:
    """``card_use.is_among``: whether *card*, a ``card_use.identity``, is one of those with *numbers*."""
    from localm import card_use
    return card_use.is_among(card, numbers)


def _chosen_numbers(cfg: dict) -> list:
    """The card numbers *cfg* chooses: gpu_split_indices, else main_gpu_index."""
    split = cfg.get("gpu_split_indices")
    if isinstance(split, (list, tuple)) and split:
        return list(split)
    main = cfg.get("main_gpu_index")
    return [] if main is None else [main]


def _numbers_there(cfg: dict) -> Optional[frozenset]:
    """The card numbers *cfg* chooses, None when work on the chosen cards cannot be told to stay on
    them: nothing is chosen, the runtime or the Linux drivers number the cards their own way, or the
    last reading does not list every chosen card (or there is none)."""
    numbers = _chosen_numbers(cfg)
    if not numbers or _native_gpu_index_space_is_opaque():
        return None
    listed = last_known_gpus()
    if _driver_numbered(listed) or not set(numbers) <= {g.get("index") for g in listed}:
        return None
    return frozenset(numbers)


def job_card_numbers() -> Optional[frozenset]:
    """The numbers of the cards a media job started now uses, None when that is not certain
    (:func:`_numbers_there`), so any card may be used."""
    from localm.config import load_config
    return _numbers_there(load_config())


def job_may_take_another_card(runtime_key: Optional[str], settings: dict) -> bool:
    """Whether a media job on the native runtime *runtime_key* with *settings* may compute on a card
    that is not chosen: its engine may be a Vulkan one and the chosen card cannot be shown to it alone
    (``vulkan_cards.environment``). Blocks."""
    if runtime_key == "sdcpp":
        from localm.media.sdcpp import runtime
        found = runtime.resolve((settings.get("native") or {}).get("runtime") or "auto")
        if found is None or found.backend != "vulkan":
            return False
    elif runtime_key != "koboldcpp":
        return False
    from localm.media.vulkan_cards import environment
    card = media_card("vulkan")
    return card.index is None or environment(card) is None


def load_card_numbers(device: Optional[str] = None, *, gguf: bool = True) -> Optional[frozenset]:
    """The numbers of the cards a chat load with the ``--device`` *device* goes on: none for a load on
    the CPU, the one "cuda:N" names (not for a GGUF, which does not take it), else the chosen cards.
    None when that is not certain (:func:`_numbers_there`, or a GGUF load that :func:`llama_settings`
    plans without one of them), so any card may be used. May ask the cards (blocks)."""
    text = str(device or "").strip().lower()
    if text == "cpu":
        return frozenset()
    if not gguf and text.startswith("cuda:"):
        # The N of "cuda:N" is PyTorch's number, the settings' only where the runtime has no own numbering.
        if not text[5:].isdigit() or _native_gpu_index_space_is_opaque():
            return None
        return frozenset({int(text[5:])})
    from localm.config import load_config
    cfg = load_config()
    if gguf and _chosen_numbers(cfg):
        if set(_chosen_numbers(llama_settings(cfg, ask=True))) != set(_chosen_numbers(cfg)):
            return None
    return _numbers_there(cfg)


def media_card(maker: str, keep: Optional[int] = None, *, engine=None) -> MediaCard:
    """The card the person chose for a media engine of *maker* (``"cuda"``, ``"rocm"``, ``"torch"`` for
    either, ``"vulkan"``): of several ticked ones the one with the most free memory, one *engine*
    (``card_code.Engine``) cannot compute on only when it can on none of them. *keep*: the card its running process lies on, which stays
    while it is one of the chosen cards. A Vulkan engine gets no ``env`` here
    (``media.vulkan_cards.environment``). Blocks."""
    from localm.config import load_config
    cfg = load_config()
    chosen = cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]
    if chosen == [None] or maker not in ("cuda", "rocm", "torch", "vulkan"):
        return MediaCard()
    if keep is not None and keep in chosen:
        return MediaCard(keep, kept=True)
    own_numbers = _native_gpu_index_space_is_opaque()
    listed = list(native_gpu_devices() or []) if own_numbers else listed_gpus()
    if maker != "vulkan" and _driver_numbered(listed):
        logger.warning("%s media engine: the chosen cards %r cannot be told apart, because PyTorch did not "
                       "answer; it takes a card of its own", maker, chosen)
        return MediaCard()
    found = [g for i in dict.fromkeys(chosen) for g in listed if g.get("index") == i]
    if engine is not None and found:
        from localm.card_code import unfit_cards
        out = {c.bus for c in unfit_cards(engine, ask=True)}
        found = [g for g in found if _bus_of(g) not in out] or found
    if not found:
        logger.warning("%s media engine: none of the chosen cards %r is there for it; it takes a card of "
                       "its own", maker, chosen)
        return MediaCard()
    card = max(found, key=lambda g: g.get("free") or 0)
    logger.info("%s media engine: GPU %s (%s)", maker, card["index"], card.get("name"))
    gpus = listed_gpus() if own_numbers else listed
    seen = _same_card(card, gpus) if own_numbers else card
    result = MediaCard(card["index"], listed=tuple(listed), bus=_bus_of(card),
                       number=None if seen is None else seen["index"],
                       vulkan_order=own_numbers and _native_backend_has_vulkan(),
                       shares_bus=[_bus_of(g) for g in listed].count(_bus_of(card)) > 1)
    if maker == "vulkan":
        return result
    if seen is None:
        logger.warning("GPU %s (%s) could not be told apart among the cards PyTorch lists; the media engine "
                       "takes a card of its own", card["index"], card.get("name"))
        return MediaCard()
    return replace(result, listed=tuple(gpus),
                   env=cards_env([seen["index"]], gpus, None if maker == "torch" else maker))


def comfy_gpu_option(device_index: int, config: Optional[dict] = None, *,
                     gpus: Optional[list] = None) -> Optional[str]:
    """The ``gpu:N`` string ComfyUI will understand for OUR *device_index*, or ``None``
    when it cannot be named honestly.

    THE INDEX-SPACE GATE. Three coordinate systems meet here and an off-by-one puts a
    component on the wrong card and STILL RENDERS - a silent wrong answer, not a crash:

    1. localm's own device index (``list_gpus()`` -> ``torch.cuda`` enumeration of the
       UNMASKED box). This is what ``gpu_split_indices`` and ``main_gpu_index`` mean.
    2. The VISIBLE ORDER we impose (:func:`visible_device_order`), written into
       ``CUDA_VISIBLE_DEVICES``/``HIP_VISIBLE_DEVICES`` (:func:`comfy_env`).
    3. ComfyUI's ``gpu:N`` widget value, which is a POSITION, not a device id:
       ``get_gpu_device_options`` (``model_management.py:246-257``) emits
       ``gpu:{i} for i in range(len(get_all_torch_devices()))``, and
       ``get_all_torch_devices`` enumerates torch AFTER the mask/reorder has applied.

    So ``gpu:N`` means "the Nth entry of the visible order", and the mapping is
    DERIVABLE rather than guessable precisely because localm is the one that imposes
    that order. With one chosen card the order has one entry and
    ``get_gpu_device_options`` emits no ``gpu:N`` at all (it gates on
    ``len(devices) > 1``), so everything stays on that card.

    Returns ``None`` when no order is established (nothing configured, or no
    torch-visible device) or when *device_index* is not in it, rather than guessing a
    position. Callers must treat None as "do not emit a device for this component".

    VERIFY, DO NOT TRUST, at runtime: this mapping is derived from source
    (``model_management.py:246-257`` read at ComfyUI git 867404b) and is UNPROVEN on a
    real multi-GPU box - this one has a single card, where the order is trivially
    ``[0]``. Before placement is enabled by default, confirm against the live server's
    ``/object_info`` (does ``SelectModelDevice`` actually offer this ``gpu:N``?) and
    ``/system_stats`` (does that position correspond to the card we meant?).
    """
    order = visible_device_order(config, gpus=gpus)
    if not order or device_index not in order:
        return None
    return f"gpu:{order.index(device_index)}"


def plan_media_placement(config: Optional[dict] = None, *,
                         gpu_options: Optional[list] = None) -> Optional[dict]:
    """Assign media components to cards for a box ComfyUI sees as 2+ GPUs, or ``None`` to
    keep the single-card floor. Pure: no I/O, no probe of its own.

    *gpu_options* is the LIVE ``gpu:N`` list read from the running ComfyUI's
    ``/object_info`` device combo (:func:`localm.media.comfy_client.probe_placement_capability`).
    It is authoritative about how many cards ComfyUI actually enumerates, and it is
    ComfyUI's OWN index space, so a POSITIONAL policy over it inherits NONE of the
    localm-index vs ``gpu:N`` translation hazard (:func:`comfy_gpu_option` exists for a
    future identity-based policy) and never consults ``split_device_count`` (whose
    opaque-index-space soundness hole - see
    :func:`_native_gpu_index_space_is_opaque` - it therefore does not inherit).

    v1 policy - no free-VRAM read (the live free number is not yet trustworthy, and
    per-component byte sizes do not exist): keep the big model on the preferred card (the
    first visible position, where :func:`comfy_env` already put the most-free card;
    ``"model": None`` means "no injection", so the GGUF UNet is never moved off its
    loader default and needs no factory patch), and offload the smaller CLIP text-encoder
    and VAE to the SECOND visible card. That is the concrete win (the FLUX T5-XXL encoder
    and the VAE off the compute card free real headroom on card 0) with zero dependency
    on the lying free-VRAM number or on the GGUF factory.

    Returns ``None`` when fewer than two ``gpu:N`` options exist (single-card floor,
    unchanged). Placement is capability-driven: it does not require a configured chat
    ``gpu_split`` - two visible cards is enough for the second one to carry weight. A
    size-aware spread across 3+ cards is a documented follow-up (SPEC-placement.md).
    """
    _ = config  # reserved for a future size/identity-aware policy; v1 is positional
    gpu = [o for o in (gpu_options or [])
           if isinstance(o, str) and o.startswith("gpu:")]
    if len(gpu) < 2:
        return None
    second = gpu[1]
    return {"model": None, "clip": second, "vae": second}


def fit_label(size_bytes: int, total_vram: Optional[int], moe: bool = False) -> str:
    """
    Capacity badge for one file, against a single-GPU (or combined-split) VRAM
    ceiling: "fits" / "tight" / "too-big" / "experts-in-ram", or "" when VRAM
    is unknown. *size_bytes* are the weights that go to the GPU (for a repo
    listing, ``vram_bytes``: tensors kept in system RAM left out). A model too
    big for VRAM is "experts-in-ram" when *moe* is True (a mixture-of-experts
    model, which loads with some experts in system RAM) and "too-big"
    otherwise. "tight"
    means it should load with little headroom (small context, nothing else on the
    GPU); "too-big" still runs, with some layers offloaded to system RAM (slower).
    That partial offload is delivered automatically: with n_gpu_layers_auto on
    (the default) the loader sizes how many layers fit from free VRAM at load
    (GgufBackend._auto_gpu_layers), so a "too-big" model loads instead of being
    refused, rather than only if the user manually lowers -g.

    The need estimate here (weights * safety factor + fixed overhead) is
    context-agnostic and a touch more conservative on weights than the loader's
    exact weights + real-KV + overhead math (GgufBackend._check_vram),
    so at a normal/default context a "fits" badge is not optimistic. It carries no
    explicit KV term, so it is a weights-fit signal, not a guarantee for an
    unusually large -c/n_ctx (whose KV can exceed the weight slack); the loader's
    own preflight remains the authority. A "tight"/"too-big" model may still load
    via partial offload.
    """
    if not total_vram or not size_bytes:
        return ""
    need = size_bytes * _WEIGHT_FACTOR + _OVERHEAD_BYTES
    if need <= total_vram * 0.85:
        return "fits"
    if need <= total_vram:
        return "tight"
    return "experts-in-ram" if moe else "too-big"
