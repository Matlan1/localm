# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model registry: selection/resolution, info + vision capabilities, aliases,
dedup, disk sync, add-local, and removal. Depends on the gguf helpers."""

import localm.model_manager as _mm  # read package-patchable names at call time

import json
import math
import os
import re
import secrets
import shutil
import stat as _stat
import sys
import time
import zipfile
import zlib
from contextlib import ExitStack
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath
from pathlib import PureWindowsPath
from typing import Any
from typing import Callable
from typing import Collection
from typing import NamedTuple
from typing import Optional
from typing import Sequence
from rich.table import Table
from .. import model_ids
from .. import models_folder
from ..config import REGISTRY_FILE
from ..config import ConfigUnreadable
from .. import config as localm_config
from ..config import update_config
from ..debuglog import logger
from . import placing
from ._shared import _emit_progress
from ._shared import _verify_digest
from ._shared import console
from ._transfer import format_size
from .gguf import _SPLIT_GGUF_RE
from .gguf import _find_model_units
from .gguf import _scan_model_units
from .gguf import _is_hf_model_dir
from .gguf import TRANSFER_TEMP_PREFIX
from .gguf import _gguf_declared_min_size
from .gguf import _has_gguf_magic
from .gguf import gguf_unusable_reason
from .unsupported import explain_unsupported_model, hf_folder_refusal
from .jan_store import find_jan_models_root, scan_jan_models
from .localm_home import RecordedDigests, find_localm_home, recorded_digests
from .gguf import gguf_n_embd
from .gguf import _gguf_recently_written
from .gguf import first_split_part
from .gguf import split_gguf_parts
from .gguf import GGUF_TEXT_ENCODER_ARCHITECTURES, gguf_non_chat_model_type
from .gguf import speech_route_available as _speech_route_available
from .ckpt_tensors import CAPPABLE_ZIP_METHODS, open_capped_zip
from .gguf import MEDIA_KIND_TYPES, gguf_media_component_type
from .media_parts import (ACE_STEP, companion_part_of, hf_media_part,
                          text_embedding_width)
from .gguf import gguf_embedding_signal
from .gguf import gguf_reranker_state
from .gguf import gguf_is_mmproj
from .gguf import gguf_decision_signal
from .gguf import gguf_mmproj_modalities
from .gguf import gguf_adapter_incompatibility, gguf_adapter_kind
from .gguf import gguf_capability_metadata, gguf_registry_metadata
from .gguf import _gguf_metadata_probe
from .gguf import HubCacheScan
from .gguf import is_hub_blob_link
from .gguf import hub_snapshot_repo_id
from .gguf import logical_model_path
from .gguf import scan_hub_cache

MODEL_TYPES = frozenset({'llm', 'mmproj', 'diffusion-unet', 'text-encoder', 'vae', 'lora', 'embedding', 'tts', 'upscaler', 'vocoder', 'planner', 'controlnet', 'textual-inversion', 'segmentation', 'decision', 'unknown'})

# HuggingFace architecture class-name suffixes that deterministically mark a text
# generation (chat) model: LlamaForCausalLM, T5ForConditionalGeneration,
# GPT2LMHeadModel, etc. This follows HF's own stable class-naming convention (a
# hard signal), NOT fuzzy substring tag matching. An architecture not matched here
# is left 'unknown' rather than silently assumed to be an LLM.
# Must name every suffix the HF worker loads as a generative model. See
# test_registry_types_every_architecture_the_hf_worker_generates_with.
_HF_LLM_ARCH_SUFFIXES = ("ForCausalLM", "ForConditionalGeneration", "LMHeadModel",
                         "ForSeq2SeqLM", "ForImageTextToText", "ForVision2Seq")

# Registry types whose entry records an mmproj: the vision projector of an 'llm',
# the speech generation stages of a 'tts' model.
_PROJECTOR_TYPES = ("llm", "tts")

# Set inside prompts_disabled(); read by can_prompt().
_PROMPTS_DISABLED = False


@contextmanager
def prompts_disabled():
    """Within this block no model-registration question is asked in this
    process: each one takes its non-interactive answer instead of waiting on
    (or aborting at) stdin. A server serves inside it, because its console is
    not a person. The previous state is restored on exit."""
    global _PROMPTS_DISABLED
    previous = _PROMPTS_DISABLED
    _PROMPTS_DISABLED = True
    try:
        yield
    finally:
        _PROMPTS_DISABLED = previous


def can_prompt() -> bool:
    """True when a registration question may be asked: stdin is a terminal a
    person can answer at (on Windows also a console, which the NUL device a
    child process gets from ``stdin=DEVNULL`` is not, although it reports
    ``isatty()``) and no :func:`prompts_disabled` block is active in this
    process."""
    if _PROMPTS_DISABLED:
        return False
    from localm.bugreport._common import stdin_is_interactive
    return stdin_is_interactive()


def _runs_as_gui_job() -> bool:
    """True when this process is a command the GUI runs for a click on Add: it
    has no terminal to ask at, but a person asked for the model by name, so a
    duplicate question takes the answer a terminal's prompt offers by default
    (alias) instead of the script answer (skip)."""
    return os.environ.get("LOCALM_PROGRESS_JSON") == "1"


def is_auto_chat_eligible(entry: dict) -> bool:
    """True when a registry *entry* may be auto-selected as the default chat model.

    A type='unknown' model (its type could not be determined) is never auto-loaded
    as chat, though it stays runnable when named explicitly (``localm run NAME``, an
    API request naming it) and its type can be corrected with ``localm set-type``. A
    legacy entry with no ``model_type`` key is treated as 'llm' (eligible).
    type='embedding' is also excluded: it is loaded via a dedicated
    embeddings-mode context (see ``inference/embedder.py``), not the causal chat
    path, so it is never auto-picked as the default chat model - and
    ``setup-embeddings`` can register one into the main registry, making an
    embedding-only registry a reachable first-run state. type='tts' (a
    text-to-speech model) runs through the speech path, never the chat path, and
    is excluded for the same reason. A GGUF LoRA adapter (see
    :func:`is_gguf_adapter_entry`) cannot load on its own and is excluded too, and
    so is every other type in ``NON_CHAT_TYPES`` (mmproj, diffusion-unet,
    text-encoder, vae, lora, upscaler, controlnet, textual-inversion, segmentation).
    """
    return (isinstance(entry, dict)
            and entry.get("model_type", "llm") not in NON_CHAT_TYPES | {"unknown", "embedding"}
            and not is_gguf_adapter_entry(entry))


_TRANSCRIPTION_NAME_RE = re.compile(r"(?<![a-z0-9])(?:asr|whisper|stt)(?![a-z0-9])", re.IGNORECASE)


def is_transcription_model(name: str, entry: dict) -> bool:
    """True when the registered *name*, or the file name of *entry*'s path, has
    a standalone ``asr``, ``whisper`` or ``stt`` word in it (``Qwen3-ASR-0.6B``,
    ``whisper-small``): a speech-to-text model that is registered as an
    ``llm`` because it loads through the chat path, not one to answer chat."""
    path = entry.get("path") if isinstance(entry, dict) else None
    stem = Path(path).stem if isinstance(path, str) and path else ""
    return any(_TRANSCRIPTION_NAME_RE.search(s) for s in (str(name), stem))


def auto_chat_candidates(registry: dict) -> list:
    """Names of the registry entries that may be auto-selected as the default
    chat model, in preference order: by name, with speech-to-text models
    (:func:`is_transcription_model`) after every other candidate."""
    names = [n for n in sorted(registry) if is_auto_chat_eligible(registry[n])]
    return sorted(names, key=lambda n: is_transcription_model(n, registry[n]))


def is_gguf_adapter_entry(entry) -> bool:
    """True when a registry *entry* is a GGUF LoRA adapter: type ``lora`` whose
    stored file is a ``.gguf``. ComfyUI LoRAs and HuggingFace adapter folders
    are ``lora`` too but are never a ``.gguf`` file."""
    if not isinstance(entry, dict) or entry.get("model_type") != "lora":
        return False
    path = entry.get("path")
    return isinstance(path, str) and path.lower().endswith(".gguf")


def is_llm(entry: dict) -> bool:
    """True when a registry *entry* is a text-generation (chat) LLM.

    'llm' (or a legacy entry with no ``model_type`` key, treated as 'llm') is an
    LLM; every other type - 'unknown' (unclassified) and the non-text component
    types 'mmproj' / 'diffusion-unet' / 'text-encoder' / 'vae' / 'lora' - is NOT.
    This is the same rule the GUI Models page uses (``isLlm`` in models.js); use it
    wherever a UI must offer ONLY chat-launchable models, e.g. the desktop
    launcher's model selector. Distinct from :func:`is_auto_chat_eligible`, which
    also admits a model of a type outside ``MODEL_TYPES`` (for auto-picking a default).
    """
    return isinstance(entry, dict) and entry.get("model_type", "llm") == "llm"


def is_projector_entry(entry) -> bool:
    """True when a registry *entry* records ``model_type`` 'mmproj': a vision
    projector, which is loaded alongside a chat model and is never a model a
    request can name."""
    return isinstance(entry, dict) and entry.get("model_type") == "mmproj"


def _same_file(a, b) -> bool:
    return (isinstance(a, str) and isinstance(b, str) and bool(a) and bool(b)
            and os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b)))


def projector_owners(name: str, registry: dict) -> list[str]:
    """Sorted names of the chat models in *registry* that use the projector
    registered as *name*.

    A model owns the projector when its recorded ``mmproj`` is the projector's
    file; failing that, when it is a chat model whose file sits in the
    projector's folder. Reads the registry only: no file is opened. Empty when
    *name* is not a projector entry or nothing claims it."""
    recorded, in_folder = _projector_claims(name, registry)
    return recorded or in_folder


def _projector_claims(name: str, registry: dict) -> "tuple[list[str], list[str]]":
    """``(recorded, in_folder)`` for the projector registered as *name*: the
    sorted chat models whose ``mmproj`` is its file, and the sorted chat models
    whose file sits in its folder (empty when *recorded* is not, as they are
    only the fallback). Both empty when *name* is not a projector entry."""
    entry = registry.get(name)
    if not is_projector_entry(entry):
        return [], []
    mmproj_path = _entry_path(entry)
    if mmproj_path is None:
        return [], []
    chat = {n: e for n, e in registry.items()
            if n != name and isinstance(e, dict) and e.get("model_type", "llm") == "llm"}
    recorded = sorted(n for n, e in chat.items() if _same_file(e.get("mmproj"), mmproj_path))
    if recorded:
        return recorded, []
    folder = os.path.dirname(os.path.normpath(mmproj_path))
    return [], sorted(n for n, e in chat.items()
                      if (p := _entry_path(e)) is not None
                      and _same_file(os.path.dirname(os.path.normpath(p)), folder))


def projector_refusal(name: str, registry: dict) -> Optional[str]:
    """The message refusing a request that names *name* as a model to load, or
    None when *name* is not a projector entry in *registry*. Names the chat
    models that use the projector when the registry identifies any."""
    if not is_projector_entry(registry.get(name)):
        return None
    recorded, in_folder = _projector_claims(name, registry)
    msg = f"'{name}' is a vision projector, not a model that can be loaded or chatted with."
    if recorded:
        msg += (" It belongs to " + ", ".join(f"'{o}'" for o in recorded)
                + "; name that model instead and the projector is attached automatically.")
    elif in_folder:
        msg += (" No model records it as its projector; the chat models in the same folder are "
                + ", ".join(f"'{o}'" for o in in_folder)
                + ". A projector is attached only to a model that records it.")
    return msg


# Registry types the chat Engine can never load: a request naming one is refused
# before any model is evicted.
NON_CHAT_TYPES = frozenset({"mmproj", "diffusion-unet", "text-encoder", "vae", "vocoder", "planner", "lora",
                            "upscaler", "controlnet", "textual-inversion", "segmentation", "tts", "decision"})

# Registry types GET /v1/models leaves out: nothing under /v1 accepts one by name,
# or (unknown) the type is not known to be a chat model. A 'tts' model stays
# listed because POST /v1/audio/speech takes it as ``model``.
UNLISTED_TYPES = frozenset({"mmproj", "diffusion-unet", "text-encoder", "vae", "vocoder", "planner", "lora",
                            "upscaler", "controlnet", "textual-inversion", "segmentation", "decision",
                            "unknown"})


def _no_backend_runs_file(path: str) -> bool:
    """True when *path* is a file or folder that no chat backend (built-in or
    plugin) loads, other than a Hugging Face folder, which the HF backend
    explains itself."""
    from localm.inference import backend_registry
    from localm.inference.engine import _is_hf_dir
    return (os.path.exists(path) and not _is_hf_dir(path)
            and backend_registry.builtin_refuses(path)
            and backend_registry.backend_for(path) is None)


def is_unlisted_entry(entry) -> bool:
    """True when a registry *entry* is one GET /v1/models omits: its
    ``model_type`` is in :data:`UNLISTED_TYPES`."""
    return (isinstance(entry, dict) and isinstance(entry.get("model_type"), str)
            and entry["model_type"] in UNLISTED_TYPES)


def _embedding_refusal(name: str, entry: dict) -> str:
    """The message refusing to load or chat with the ``embedding``-type entry
    *entry*: it names a reranker or an embedding model, the route that serves it,
    and the ``localm set-type`` command that makes it a chat model anyway. A
    reranker check reads the model file (see :func:`entry_is_reranker`)."""
    anyway = f" To chat with it anyway, run 'localm set-type {name} llm'."
    if entry_is_reranker(name, entry):
        return (f"'{name}' is a reranker, not a model that can be loaded or chatted with. "
                "It scores query and document pairs (POST /v1/rerank)." + anyway)
    return (f"'{name}' is an embedding model, not a model that can be loaded or chatted with. "
            "Use it with POST /v1/embeddings." + anyway)


def embedding_load_prompt(name: str, entry: dict) -> str:
    """The text of the GUI's "not a chat model" confirmation for the
    ``embedding``-type entry *entry*: what the model is, that chatting with it
    gives gibberish, and that loading it anyway marks it as a chat model. A
    reranker check reads the model file (see :func:`entry_is_reranker`)."""
    if entry_is_reranker(name, entry):
        what = "a reranker, which scores how well documents match a question"
    else:
        what = "an embedding model, which turns text into numbers for search and memory"
    return (f"\"{name}\" is {what}. It cannot write replies, so chatting with it would "
            "only produce gibberish. If you load it anyway, it is marked as a chat model; "
            "you can change its type again on the Models page.")


def _unregistered_gguf_refusal(name: str) -> Optional[str]:
    """The refusal for *name* when it is the path of a GGUF file that is not
    registered and whose header marks it as an embedding or reranker model, else
    None. Reads the file header; a registered model is judged by its recorded
    type instead, so ``localm set-type`` keeps working."""
    if not isinstance(name, str) or not name.lower().endswith(".gguf"):
        return None
    try:
        path = Path(name)
        if not path.is_file():
            return None
    except (OSError, ValueError):
        return None
    from .gguf import gguf_architecture, gguf_chat_refusal
    return gguf_chat_refusal(gguf_architecture(path), path=path)


def chat_load_refusal(name: str, registry: dict, *, allow_embedding: bool = False) -> Optional[str]:
    """The message refusing a request that names *name* as a model to load, or
    None when *name* may be loaded. Refuses an entry whose ``model_type`` is in
    :data:`NON_CHAT_TYPES`: a vision projector gets :func:`projector_refusal`'s
    message naming its chat model, every other type a message saying what the
    entry is (and, for 'tts', where it is used). An 'embedding' entry (an
    embedding model, a reranker or a media text encoder) is refused unless
    *allow_embedding*; the reranker check reads the model file. An 'unknown'
    entry is refused when its file is one no backend runs; that check reads the
    file system and the backend registry."""
    entry = registry.get(name)
    if entry is None and not allow_embedding:
        return _unregistered_gguf_refusal(name)
    kind = entry.get("model_type") if isinstance(entry, dict) else None
    if kind == "embedding" and isinstance(entry, dict):
        return None if allow_embedding else _embedding_refusal(name, entry)
    if kind == "unknown":
        path = _entry_path(entry)
        if path and _no_backend_runs_file(path):
            return (f"'{name}' is a model of unknown type that no chat backend can load. "
                    f"Set its type with 'localm set-type {name} <type>'.")
        return None
    if not isinstance(kind, str) or kind not in NON_CHAT_TYPES:
        return None
    if kind == "mmproj":
        return projector_refusal(name, registry)
    from localm.inference.reranker import _KIND_WORDS
    msg = f"'{name}' is {_KIND_WORDS.get(kind, f'a {kind} model')}, not a model that can be loaded or chatted with."
    if kind == "tts":
        return msg + (" Use it with 'localm speak' or POST /v1/audio/speech."
                      if _speech_route_available() else " Use it with 'localm speak'.")
    if kind == "decision":
        return msg + " It answers typed questions with option probabilities and cannot write replies."
    return msg + " It is a component of image, video or music generation."


async def chat_load_refusal_off_loop(name: str, registry: dict, *,
                                     allow_embedding: bool = False) -> Optional[str]:
    """:func:`chat_load_refusal`, run on a worker thread when the check reads
    the file system (an 'unknown' entry, or an 'embedding' entry that is
    refused), inline otherwise. For callers on the event loop."""
    entry = registry.get(name)
    kind = entry.get("model_type") if isinstance(entry, dict) else None
    unregistered_gguf = (entry is None and not allow_embedding and isinstance(name, str)
                         and name.lower().endswith(".gguf"))
    if kind == "unknown" or (kind == "embedding" and not allow_embedding) or unregistered_gguf:
        import asyncio
        return await asyncio.get_running_loop().run_in_executor(
            None, lambda: chat_load_refusal(name, registry, allow_embedding=allow_embedding))
    return chat_load_refusal(name, registry, allow_embedding=allow_embedding)


def models_of_type(model_type: str, registry: Optional[dict] = None) -> dict:
    """Every registry entry whose ``model_type`` is *model_type*, as
    ``{name: entry}``.

    The registry's own type slice, as DATA - ``list_models`` renders exactly this
    for the CLI, and the media plugins read it to answer "which UNet / text
    encoder / VAE / LoRA does this box already have registered" for a plugin's
    declared model roles. A legacy entry with no ``model_type`` key counts as
    'llm', the same default every other reader of the TYPE applies in this module,
    so the two can never disagree about one entry. (``has_recorded_model_type``
    below does not default: it answers whether a type was ever recorded, not what
    it is.)

    *registry* lets a caller that already loaded the registry pass it in rather
    than paying a second read; omitted, it is loaded here."""
    reg = _mm.load_registry() if registry is None else registry
    return {k: v for k, v in reg.items()
            if isinstance(v, dict) and v.get("model_type", "llm") == model_type}


def has_recorded_model_type(entry: dict) -> bool:
    """True when a registry *entry* actually CARRIES a model type.

    Both predicates above default a missing ``model_type`` to 'llm', and that
    default is load-bearing for RUNTIME CANDIDACY: a legacy entry from before the
    field existed stays auto-chat-eligible and stays in the chat picker's
    ``?type=llm`` list. Nothing here changes that.

    What it is NOT is a recorded fact. Presenting the guess as a Role reads as
    "somebody classified this as an LLM" when nobody ever did, so a DISPLAY
    surface asks this instead of the predicates and can say 'not set' rather than
    assert a type.

    An empty or non-string value counts as NOT recorded: a hand-edited or
    cross-version entry carrying ``null`` or ``""`` has no more classified this
    model than an absent key has.
    """
    if not isinstance(entry, dict):
        return False
    value = entry.get("model_type")
    return isinstance(value, str) and value.strip() != ""


def _entry_path(entry, field: str = "path") -> Optional[str]:
    """The stored file path of a registry *entry*, or None when the entry is
    malformed (not a dict; the named *field* missing / null / not a non-empty
    string; or that path carrying a ``..`` component).

    *field* selects WHICH stored path to validate. It defaults to ``path``, the
    model's own file. ``mmproj`` (the multimodal projector recorded beside a
    vision GGUF) is the other one, and it is a path in exactly the same sense:
    it is read from the same hand-editable file and handed to the same native
    loader, so it gets the same type check and ``..`` rejection.

    registry.json is a real, user-visible file (``localm info`` names it) that can
    be hand-edited, half-written, or left behind by an older/newer version. A
    single JSON-valid-but-wrong-shape entry must never crash a read / list /
    remove / dedup / sync operation and take the whole registry down with it -
    the same guarantee load_registry gives for whole-file corruption, extended
    from the file to the entry. Callers that only need the path skip an entry when
    this returns None; the user-facing lister marks it visibly corrupt so it can
    be dropped with ``localm rm <name>`` instead of forcing a hand-edit of the
    JSON.

    INVARIANT (grep ``_entry_path`` before adding a new registry consumer): EVERY
    site that iterates ``load_registry()`` (or looks an entry up by name) and then
    reads the entry's ``path`` / ``mmproj`` / ``source`` / ``model_type`` MUST route
    that access through this helper (or an explicit ``isinstance(entry, dict)``
    guard). A raw ``entry["path"]`` / ``entry.get("path")`` crashes on a non-dict
    or null/int path. The known consumers, all guarded, are: this module
    (list/info/vision/external/alias/dedup/sync), the MCP ``list_models``
    (plugins/mcpserver/tools/models.py), the GUI ``/api/models`` + ``/api/vram-estimate``
    (plugins/gui/routes/models/inventory.py), the API ``model_detail``
    (inference/routes/models.py), the pull dedup scan (model_manager/pull.py), and
    the ComfyUI scan (model_manager/scan.py). There is no blanket syntactic linter
    for this - ``["path"]`` / ``.get("source")`` occur all over unrelated code
    (coder sessions, RAG cells, HF listings), so a scan would be false-positive
    noise; the guard is enforced by the malformed-entry test matrix.
    """
    if not isinstance(entry, dict):
        return None
    p = entry.get(field)
    if not (isinstance(p, str) and p):
        return None
    # A '..' segment is malformed too, and this is the choke point where every
    # consumer agrees on that. localm never WRITES one - _register stores
    # str(path.resolve()) - so a stored '..' means the file was hand-edited,
    # merged from another machine, or planted, and it is the shape that defeats a
    # lexical containment test downstream (remove_model's gate sits in front of
    # shutil.rmtree). Rejecting it HERE means a foreign registry cannot smuggle
    # one into any consumer at all. Checked under both path flavours because a
    # registry travels between machines and its entries can carry either
    # separator, the same normalisation inference/routes/models.py applies before
    # taking a basename.
    if any(part == ".." for part in PureWindowsPath(p).parts) or \
       any(part == ".." for part in PurePosixPath(p).parts):
        return None
    return p


def _entry_is_folder(entry) -> bool:
    """Whether the registered path of *entry* is a directory. A malformed,
    missing, unreadable, network or device path reads as not a directory, and a
    network or device path is never touched."""
    from localm.pathsafe import is_unc_or_device_path
    raw = _entry_path(entry)
    if not raw or is_unc_or_device_path(raw):
        return False
    try:
        return Path(raw).is_dir()
    except OSError:
        return False


def _hf_folder_has_chat_template(folder: Path) -> bool:
    """Whether the Hugging Face model folder *folder* carries a chat template: a
    ``chat_template.jinja`` or ``chat_template.json`` file, or a non-empty
    ``chat_template`` in ``tokenizer_config.json``."""
    if (folder / "chat_template.jinja").is_file() or (folder / "chat_template.json").is_file():
        return True
    try:
        tok_cfg = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(tok_cfg, dict) and bool(tok_cfg.get("chat_template"))


def hf_reranker_state(folder: Path) -> Optional[bool]:
    """Whether the Hugging Face model folder *folder* is a cross-encoder reranker:
    its config.json declares a ``*ForSequenceClassification`` architecture with a
    single output label and its tokenizer carries no chat template, or its
    config.json carries a ``classifier_from_token`` yes/no token mapping (the
    Qwen3-Reranker sequence-classification conversion, which ships its prompt
    template with the tokenizer). None when config.json cannot be read.

    A head with several labels is a classifier (sentiment, NLI), not a reranker,
    and answers False. A single-label head whose tokenizer carries a chat
    template and whose config has no ``classifier_from_token`` scores a
    conversation (a reward model) and answers False."""
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(config, dict):
        return None
    archs = config.get("architectures")
    if not (isinstance(archs, list) and any(
            isinstance(a, str) and a.endswith("ForSequenceClassification") for a in archs)):
        return False
    id2label = config.get("id2label")
    num_labels = config.get("num_labels")
    single = len(id2label) == 1 if isinstance(id2label, dict) else num_labels == 1
    if not single:
        return False
    return (isinstance(config.get("classifier_from_token"), list)
            or not _hf_folder_has_chat_template(folder))


def _is_sentence_transformers_folder(path: Path) -> bool:
    """Whether *path* holds a sentence-transformers ``modules.json`` listing a
    Transformer module followed by a Pooling module."""
    try:
        modules = json.loads((path / "modules.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(modules, list):
        return False
    kinds = [str(m.get("type") or "").rsplit(".", 1)[-1] for m in modules if isinstance(m, dict)]
    return "Transformer" in kinds and "Pooling" in kinds


_MEDIA_KIND_TYPES = MEDIA_KIND_TYPES
_MEDIA_PART_TYPES = frozenset({"diffusion-unet", "text-encoder", "vae", "vocoder", "unknown"})
_MEDIA_COMPONENT_TYPES = frozenset({"diffusion-unet", "text-encoder", "vae", "lora",
                                    "controlnet", "textual-inversion", "upscaler"})
_MEDIA_FILE_SUFFIXES = (".safetensors", ".sft")
_CHECKPOINT_SUFFIXES = (".pth", ".pt")


def _media_component_type(path: Path, model_type: Optional[str]) -> Optional[str]:
    """The registry type a single ``.safetensors`` file registers as when it is
    an image/video model file (a diffusion model, text encoder, VAE, LoRA,
    ControlNet or textual-inversion embedding),
    or None when it is not one. An explicit media *model_type* is taken as
    given; otherwise the file's tensor layout decides
    (``localm.media.sdcpp.families``). A file inside a HuggingFace model or
    PEFT adapter directory, and an LLM LoRA, is never one unless *model_type*
    says so.

    A ``.pth`` / ``.pt`` checkpoint is only ever an ``upscaler``, and only when
    its tensors (read without unpickling) have an ESRGAN layout; *model_type*
    must be None or ``upscaler``."""
    if path.suffix.lower() in _CHECKPOINT_SUFFIXES:
        if model_type not in (None, "upscaler"):
            return None
        from localm.media.sdcpp.families import inspect_file
        return "upscaler" if inspect_file(path).kind == "upscaler" else None
    if model_type in _MEDIA_COMPONENT_TYPES:
        return model_type
    if model_type is not None:
        return None
    from localm.inference.engine import _is_hf_dir
    if _is_hf_dir(str(path.parent)) or (path.parent / "adapter_config.json").exists():
        return None
    from localm.media.sdcpp.families import inspect_file
    info = inspect_file(path)
    if info.kind == "lora" and info.family == "llm":
        return None
    return _MEDIA_KIND_TYPES.get(info.kind)


def _detect_local_model_type(path: Path, *, is_gguf: bool, is_hf: bool,
                             is_blob: bool = False) -> tuple[str, dict]:
    """Deterministically classify a LOCAL model's type from HARD metadata only.
    Returns ``(model_type, gguf_metadata)``.

    A .gguf file or Ollama blob (the same GGUF byte format under a renamed file)
    is first checked for an adapter signal in its OWN GGUF metadata
    (``gguf_adapter_kind`` - ``general.type == "adapter"``; an adapter carries
    its base's ``general.architecture``) -> 'lora'; then a vision-projector
    signal (``gguf_is_mmproj`` - ``general.architecture == "clip"``; see gguf.py) ->
    'mmproj'; then a decision-model signal (``gguf_decision_signal`` -
    ``pplx_decider.*`` or ``<architecture>.decision.*`` keys) -> 'decision'; then an embedding/pooling signal (``gguf_embedding_signal`` -
    architecture or a ``*.pooling_type`` key) -> 'embedding'; otherwise it is a
    llama.cpp text model -> 'llm'. An HF directory is classified from
    config.json: a LoRA/adapter dir -> 'lora'; a sentence-transformers folder
    (``modules.json`` with a Transformer and a Pooling module) or a single-score
    ``*ForSequenceClassification`` cross-encoder -> 'embedding'; a diffusers or encoder-only
    pipeline part (``localm.model_manager.media_parts``) -> its part type; an ``architectures`` class ending
    in ForCausalLM / LMHeadModel / ForConditionalGeneration -> 'llm'; anything we
    cannot resolve -> 'unknown' (never a silent 'llm').

    *gguf_metadata* is ``gguf_registry_metadata``'s ``{"architecture",
    "expert_count"}`` dict for a GGUF/blob path, and ``{}`` for an HF dir or an
    undetected type (nothing GGUF-shaped to read). The mmproj/embedding checks
    below already read this file's header once (``meta``, shared via the *meta*
    param both accept), so this adds only ``gguf_expert_count``'s own separate,
    equally-bounded read on top.
    """
    try:
        if is_gguf or is_blob:
            meta = _gguf_metadata_probe(path)
            gguf_metadata = gguf_registry_metadata(path, meta=meta)
            if gguf_adapter_kind(path, meta=meta) is not None:
                return "lora", gguf_metadata
            if gguf_is_mmproj(path, meta=meta):
                return "mmproj", gguf_metadata
            if gguf_decision_signal(path, meta=meta):
                return "decision", gguf_metadata
            if gguf_embedding_signal(path, meta=meta):
                return "embedding", gguf_metadata
            non_chat = gguf_non_chat_model_type(gguf_metadata.get("architecture"))
            if non_chat:
                return non_chat, gguf_metadata
            media_type = gguf_media_component_type(path, meta=meta)
            if media_type is not None:
                return media_type, gguf_metadata
            return "llm", gguf_metadata
        if is_hf:
            if (path / "adapter_config.json").exists():
                return "lora", {}
            if _is_sentence_transformers_folder(path) or hf_reranker_state(path):
                return "embedding", {}
            part = hf_media_part(path)
            if part is not None:
                return part.model_type, {"architecture": part.architecture}
            cfg_path = path / "config.json"
            if cfg_path.exists():
                conf = json.loads(cfg_path.read_text(encoding="utf-8"))
                archs = conf.get("architectures") or []
                if isinstance(archs, list) and any(
                    isinstance(a, str) and a.endswith(_HF_LLM_ARCH_SUFFIXES)
                    for a in archs
                ):
                    return "llm", {}
    except Exception as e:
        # Detection is best-effort metadata reading; an unreadable/odd config.json
        # means "no hard signal", which is exactly 'unknown' - surfaced, not muted.
        logger.debug("local model-type detection failed for %s: %s", path, e)
    return "unknown", {}


def gguf_file_model_type(path: Path) -> Optional[str]:
    """The model type ``localm add`` gives the GGUF file at *path*, read from
    the file's own header (see ``_detect_local_model_type``); None when its
    header cannot be read as GGUF metadata."""
    if not _gguf_metadata_probe(Path(path)):
        return None
    return _detect_local_model_type(Path(path), is_gguf=True, is_hf=False)[0]





# name -> "owner/repo:filename.gguf"
MODEL_SHORTCUTS: dict[str, str] = {
    "llama3.2-1b":    "bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "llama3.2-3b":    "bartowski/Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "phi4-mini":      "bartowski/microsoft_Phi-4-mini-instruct-GGUF:microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
    "mistral-7b":     "bartowski/Mistral-7B-Instruct-v0.3-GGUF:Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
    "qwen2.5-7b":     "bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "qwen2.5-14b":    "bartowski/Qwen2.5-14B-Instruct-GGUF:Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    "gemma3-4b":      "bartowski/google_gemma-3-4b-it-GGUF:google_gemma-3-4b-it-Q4_K_M.gguf",
    "gemma3-12b":     "bartowski/google_gemma-3-12b-it-GGUF:google_gemma-3-12b-it-Q4_K_M.gguf",
    "deepseek-r1-7b": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
    "deepseek-r1-14b":"bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
    "smollm2-1.7b":   "bartowski/SmolLM2-1.7B-Instruct-GGUF:SmolLM2-1.7B-Instruct-Q4_K_M.gguf",
}



# starter model spec (a MODEL_SHORTCUTS value) -> sha256 of the file a pull of it
# must produce. A pull that downloads anything else is refused.
_STARTER_SHA256: dict[str, str] = {
    "bartowski/Llama-3.2-1B-Instruct-GGUF:Llama-3.2-1B-Instruct-Q4_K_M.gguf":
        "6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83",
    "bartowski/Llama-3.2-3B-Instruct-GGUF:Llama-3.2-3B-Instruct-Q4_K_M.gguf":
        "6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff",
    "bartowski/microsoft_Phi-4-mini-instruct-GGUF:microsoft_Phi-4-mini-instruct-Q4_K_M.gguf":
        "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
    "bartowski/Mistral-7B-Instruct-v0.3-GGUF:Mistral-7B-Instruct-v0.3-Q4_K_M.gguf":
        "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
    "bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M.gguf":
        "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
    "bartowski/Qwen2.5-14B-Instruct-GGUF:Qwen2.5-14B-Instruct-Q4_K_M.gguf":
        "e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008",
    "bartowski/google_gemma-3-4b-it-GGUF:google_gemma-3-4b-it-Q4_K_M.gguf":
        "4996030242583a40aa151ff93f49ed787ac8c25e4120c3ae4588b2e2a7d1ae94",
    "bartowski/google_gemma-3-12b-it-GGUF:google_gemma-3-12b-it-Q4_K_M.gguf":
        "fc57f67efa46d711c346e587cbef7d049e95f3df8db2eb2271153343ef0acc7b",
    "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf":
        "731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b",
    "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf":
        "0b319bd0572f2730bfe11cc751defe82045fad5085b4e60591ac2cd2d9633181",
    "bartowski/SmolLM2-1.7B-Instruct-GGUF:SmolLM2-1.7B-Instruct-Q4_K_M.gguf":
        "77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7",
}


def starter_model_sha256(spec: str) -> Optional[str]:
    """The sha256 pinned for the starter model *spec* (``owner/repo:file``), or
    None when *spec* is not one of the starter models."""
    return _STARTER_SHA256.get(spec)


_SHORTCUT_SIZES: dict[str, str] = {
    "llama3.2-1b": "~0.7 GB", "llama3.2-3b": "~2 GB",
    "phi4-mini": "~2.5 GB",   "mistral-7b": "~4.1 GB",
    "qwen2.5-7b": "~4.7 GB",  "qwen2.5-14b": "~8.5 GB",
    "gemma3-4b": "~2.5 GB + vision projector",   "gemma3-12b": "~7.3 GB + vision projector",
    "deepseek-r1-7b": "~4.7 GB", "deepseek-r1-14b": "~8.5 GB",
    "smollm2-1.7b": "~1 GB",
}


@dataclass(frozen=True)
class ComfySource:
    """A known-good HuggingFace download source for one exact ComfyUI workflow
    model filename."""
    spec: str            # "owner/repo:path/in/repo" - fed straight to pull_model()
    model_type: str       # "diffusion-unet" | "text-encoder" | "vae" | "lora"
    comfy_subfolder: str  # ComfyUI models/<subfolder> this file belongs in
    size_bytes: int
    sha256: Optional[str] = None  # passed to the pull as --sha256 when set


# filename (exact, as ComfyUI's /object_info reports it) -> curated download source
# for a ComfyUI WORKFLOW model slot. This is a DIFFERENT keyspace from
# MODEL_SHORTCUTS above: MODEL_SHORTCUTS is keyed by a short alias a user TYPES
# for `localm pull <alias>`; this dict is keyed by an exact installed filename and
# is looked up automatically when ComfyUI preflight detects that filename missing
# from a workflow - never typed by a user directly. Curated only
# (exact-filename lookup, no fuzzy/heuristic matching) - see
# resolve_comfy_model_source().
#
# Every entry carries the sha256 the downloaded file must have; a pull whose
# bytes differ is deleted.
COMFY_MODEL_SOURCES: dict[str, ComfySource] = {
    "flux1-dev-Q8_0.gguf": ComfySource(
        "city96/FLUX.1-dev-gguf:flux1-dev-Q8_0.gguf",
        "diffusion-unet", "unet", 12_708_281_504,
        "129032f32224bf7138f16e18673d8008ba5f84c1ec74063bf4511a8bb4cf553d"),
    "clip_l.safetensors": ComfySource(
        "comfyanonymous/flux_text_encoders:clip_l.safetensors",
        "text-encoder", "clip", 246_144_152,
        "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"),
    "t5xxl_fp8_e4m3fn.safetensors": ComfySource(
        "comfyanonymous/flux_text_encoders:t5xxl_fp8_e4m3fn.safetensors",
        "text-encoder", "clip", 4_893_934_904,
        "7d330da4816157540d6bb7838bf63a0f02f573fc48ca4d8de34bb0cbfd514f09"),
    "ae.safetensors": ComfySource(
        "Comfy-Org/Z-Image-Turbo:split_files/vae/ae.safetensors",
        "vae", "vae", 335_304_388,
        "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"),
    "ace_step_v1_3.5b.safetensors": ComfySource(
        "Comfy-Org/ACE-Step:all_in_one/ace_step_v1_3.5b.safetensors",
        "diffusion-unet", "checkpoints", 7_699_743_341,
        "f07cad74c4adce52ca14ca1bdf74cf3c14cbafb0823b95eca4459467fa369f40"),
    "wan2.2_ti2v_5B_fp16.safetensors": ComfySource(
        "Comfy-Org/Wan-2.2:"
        "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        "diffusion-unet", "diffusion_models", 9_999_658_848,
        "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e"),
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors": ComfySource(
        "Comfy-Org/Wan-2.2:"
        "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "text-encoder", "text_encoders", 6_735_906_897,
        "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    "wan2.2_vae.safetensors": ComfySource(
        "Comfy-Org/Wan-2.2:split_files/vae/wan2.2_vae.safetensors",
        "vae", "vae", 1_409_400_960,
        "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
}


def resolve_comfy_model_source(filename: str) -> Optional[ComfySource]:
    """The curated download source for *filename*, or None when it isn't one of
    the known-good exact-filename matches above."""
    return COMFY_MODEL_SOURCES.get(filename)


def resolve_spec(spec: str) -> str:
    return MODEL_SHORTCUTS.get(spec, spec)




def get_model_path(name: str) -> Optional[Path]:
    """The file or directory of the registered model *name*, or None."""
    result = get_model_info(name)
    return result[0] if result else None




def unregistered_model_error(name, *, from_cli: bool = False) -> Optional[str]:
    """None when an UNTRUSTED caller may use *name* as a model name, else a
    ready-to-show message explaining the refusal.

    This is layer 2 of the model-name gate, and it exists for the error message.
    Layer 1 is get_model_info resolving registered names only, which is
    unconditional and is what actually stops a path from resolving. Layer 2
    replaces the bare "model not found" a caller naming a path would otherwise
    get, telling them the name must be registered and which command lists the
    names that exist.

    Returns None (allowed) in two non-name cases:

    * an empty/None *name*, which means "use the server default" and is not a
      name at all; and
    * an EMPTY registry, matching the convention the /v1 registration check in
      http_server uses ("only enforce ... if the registry is not empty"), so a
      fresh install or a test harness with no registry is not made unusable.
      That is safe because layer 1 is unconditional: with an empty registry a
      path still fails to resolve, so skipping this check cannot re-open the
      direct-path hole - it only changes which message is shown.

    Callers raise their own exception type from the returned string (HTTP 400 in
    the jobs routes, ValueError in the MCP server, RuntimeError in the runner) so
    this module stays free of any transport dependency.

    ``from_cli`` is for a command whose person typed *name* on the command line
    but whose job still runs later without them (``localm job add``): the
    closing sentence then tells them to register the path first instead of
    saying a command-line run may name one.
    """
    if not name:
        return None
    reg = _mm.load_registry()
    if not reg or name in reg:
        return None
    if from_cli:
        return (f"Model {name!r} is not registered, and a scheduled job names a "
                "registered model, not a file path. Register the file once "
                "with 'localm add <path>', then use its name ('localm list' "
                "shows the registered names).")
    # Does NOT list the registered models. This message is returned to callers
    # holding only `jobs` or an MCP scope, while ENUMERATING models requires
    # `models:read` (see inference/routes/models.py), so listing them here would
    # hand the full model inventory to any scoped key. It names only what the
    # caller already told us, and points at the command that lists models for
    # someone entitled to it.
    return (f"Model {name!r} is not registered. Run 'localm list' to see the "
            "registered models, add one with 'localm pull <spec>', or register a "
            "local file with 'localm add <path>'. A filesystem path is not "
            "accepted here: only a command-line run may name a model by path.")


def get_model_info(name: str, *, reg: Optional[dict] = None):
    """``(path, display_hint)`` for the REGISTERED model *name*, or None when it
    is not registered, its entry is malformed, or its file is gone.
    display_hint is always None here.

    Resolves registry names only; a filesystem path is never accepted. A name
    the operator typed on the command line, which may also be a path, goes
    through get_operator_model_info() instead.

    ``reg`` is a registry snapshot the caller already loaded; without it the
    registry is read here. A caller looking up several models passes one
    snapshot so every answer describes one state of registry.json.
    """
    reg = _mm.load_registry() if reg is None else reg
    if name in reg:
        epath = _entry_path(reg[name])   # None for a malformed entry -> fall through
        if epath is not None:
            p = Path(epath)
            if p.exists():
                return p, None
    return None


def operator_model_name(name: str, *, reg: Optional[dict] = None) -> str:
    """The registered name for a model the operator typed on the command line.

    *name* itself when it is registered, names a path on disk, or is not a
    ``localm pull`` shortcut (MODEL_SHORTCUTS). For a shortcut, the name of the
    registry entry its pull registered: the entry whose source is the
    shortcut's Hugging Face repo and whose file has the shortcut's file name.
    When several entries match, the one named after the file wins; when none
    does, *name* is returned unchanged.
    """
    reg = _mm.load_registry() if reg is None else reg
    if name in reg or name not in MODEL_SHORTCUTS:
        return name
    try:
        if Path(name).exists():
            return name
    except OSError:
        return name
    repo, _sep, filename = MODEL_SHORTCUTS[name].partition(":")
    matches = []
    for reg_name, entry in reg.items():
        if not isinstance(entry, dict) or entry.get("source") != f"hf:{repo}":
            continue
        epath = _entry_path(entry)
        if epath is not None and Path(epath).name == filename:
            matches.append(reg_name)
    if not matches:
        return name
    stem = Path(filename).stem
    return stem if stem in matches else matches[0]


def get_operator_model_info(name: str, *, reg: Optional[dict] = None):
    """get_model_info(), falling back to *name* as a PATH ON DISK when it is not
    registered: a HuggingFace model directory, a GGUF file (a split GGUF resolves
    to its first part), an Ollama blob, or an Ollama manifest directory.

    ``(path, display_hint)`` or None. display_hint is the suggested name when
    *name* is an Ollama manifest path; otherwise None (the engine derives its
    own name).

    Only for a name the operator typed on the command line (the ``localm`` CLI,
    the ``localm gui <model>`` startup model, the MCP server's own ``--model``
    default) or the ``coder_reviewer_model`` or ``spec_draft_model`` setting
    (both admin only). Every downstream sink then
    runs on that path, including
    create_backend importing an HF directory's own .py when
    ``hf_trust_remote_code`` is on. A name received over HTTP or MCP goes
    through get_model_info().
    """
    info = get_model_info(name, reg=reg)
    if info is not None:
        return info

    direct = Path(name)
    if not direct.exists():
        return None

    # HF model directory (config.json plus real weights/tokenizer, so the data
    # dir's own config.json is not mistaken for a model)
    from localm.inference.engine import _is_hf_dir
    if _is_hf_dir(str(direct)):
        return direct, None
    # GGUF file - for split GGUFs, normalise to the first part (llama.cpp
    # needs the *-00001-of-N part to load the whole set)
    if direct.is_file() and direct.suffix == ".gguf":
        first = first_split_part(direct.name)
        if first != direct.name:
            first_path = direct.parent / first
            if first_path.is_file():
                return first_path, None
        return direct, None
    # Ollama blob (no extension, sha256- prefix)
    if direct.is_file() and direct.name.startswith("sha256-"):
        return direct, None
    # Ollama manifest directory -> resolve on the fly
    ollama = _resolve_ollama_manifest(direct)
    if ollama is not None:
        blob_path, suggested = ollama
        return blob_path, suggested

    return None




# Name tokens that name no model: quantisation, precision, size, date and
# counter tags, and the words generically named projector and model files use.
_GENERIC_NAME_TOKEN_RE = re.compile(r"i?q\d+|b?f\d+|fp\d+|int\d+|[a-z]?\d+[bkm]?")
_GENERIC_NAME_WORDS = frozenset({
    "model", "main", "ggml", "gguf", "vision", "clip", "proj", "projector", "encoder",
    "image"})


# A quantisation or precision tag as a whole name segment, with an unsloth
# "ud-" or mradermacher "i1-" prefix and at most three "_" parts.
_QUANT_TAG_RE = re.compile(
    r"(?<![a-z0-9])(?:ud-|i1-)?"
    r"(?:t?i?q\d+(?:_[a-z0-9]+){0,3}|mxfp\d+(?:_[a-z0-9]+){0,3}|b?f\d+|fp\d+)"
    r"(?![a-z0-9])")


def _name_identity(name: str) -> str:
    """The first token of the GGUF file name *name* that can name a model, or
    ``""`` when it has none: ``"qwen3"`` for ``mmproj-Qwen3.8-27B-F16.gguf``,
    ``""`` for ``mmproj-F16.gguf``, ``mmproj-model-f16.gguf`` and
    ``q4_k_m.gguf``. Quantisation and precision tags (``_QUANT_TAG_RE``) are
    removed first; a token then counts when it is at least
    ``_MIN_SIBLING_TOKEN_LEN`` characters long, is not in
    ``_GENERIC_NAME_WORDS`` and does not fully match
    ``_GENERIC_NAME_TOKEN_RE``."""
    text = _QUANT_TAG_RE.sub(" ", name.lower().replace("mmproj", " "))
    for token in re.split(r"[^a-z0-9]+", text):
        if (len(token) >= _MIN_SIBLING_TOKEN_LEN and token not in _GENERIC_NAME_WORDS
                and not _GENERIC_NAME_TOKEN_RE.fullmatch(token)):
            return token
    return ""


def _model_key(name: str) -> str:
    """The GGUF file name *name* reduced to what names its model: lower-cased,
    without ``mmproj``, its ``.gguf`` suffix, its split-part suffix, its
    quantisation and precision tags (``_QUANT_TAG_RE``) and its separators:
    ``"qwen3asr06b"`` for both ``mmproj-Qwen3-ASR-0.6B-Q8_0.gguf`` and
    ``Qwen3-ASR-0.6B-Q8_0.gguf``, ``"gemma4e4bit"`` for
    ``gemma-4-E4B-it-Q4_K_M.gguf``."""
    text = name.lower()
    if text.endswith(".gguf"):
        text = text[:-5]
    text = _SPLIT_SUFFIX_RE.sub("", text.replace("mmproj", " "))
    return _squashed(_QUANT_TAG_RE.sub(" ", text))


def _squashed(name: str) -> str:
    """*name* lower-cased, keeping only the characters a-z and 0-9."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_SPLIT_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}")


def _name_residue(name: str) -> str:
    """*name* lower-cased without its split-part suffix, its quantisation and
    precision tags, its separators, and the tokens :func:`_name_identity` skips
    as naming no model, at any length: ``"yivl"`` for ``Yi-VL-6B-Q4_K_M.gguf``,
    ``""`` for ``q4_k_m.gguf`` and ``main.bf16.gguf``. Letters outside a-z are
    kept."""
    text = _QUANT_TAG_RE.sub(" ", _SPLIT_SUFFIX_RE.sub("", name.lower()))
    return "".join(token for token in re.split(r"[\W_]+", text)
                   if token and token not in _GENERIC_NAME_WORDS
                   and not _GENERIC_NAME_TOKEN_RE.fullmatch(token))


def _same_family(a: str, b: str) -> bool:
    """Whether the GGUF file names *a* and *b* can name the same model: the
    :func:`_name_identity` of one occurs in the other with separators removed
    (``mtp-Tiel-Coder-35B-A3B.gguf`` and ``Tiel-Coder-35B-A3B-UD-Q4_K_XL.gguf``),
    or neither name has one and their :func:`_name_residue` is equal
    (``q4_k_m.gguf`` and ``main.bf16.gguf``; ``Yi-VL-6B-Q4_K_M.gguf`` and
    ``Yi-VL-6B-Q8_0.gguf``, but not ``Yi-6B-Q4_K_M.gguf``)."""
    identity_a, identity_b = _name_identity(a), _name_identity(b)
    if identity_a and identity_b:
        return identity_a in _squashed(b) or identity_b in _squashed(a)
    return not identity_a and not identity_b and _name_residue(a) == _name_residue(b)


class _GgufFit(NamedTuple):
    """A GGUF file's ``general.architecture`` and :func:`gguf_n_embd` width,
    each None when its header does not say."""
    architecture: Optional[str] = None
    width: Optional[int] = None


def _gguf_fit(path: Path) -> _GgufFit:
    """The :class:`_GgufFit` read from *path*'s GGUF header."""
    return _GgufFit(_gguf_metadata_probe(path).get("architecture"), gguf_n_embd(path))


def _may_use(model: _GgufFit, proj: _GgufFit) -> bool:
    """False when the widths of *model* and the projector *proj* are both known
    and differ."""
    return not (model.width and proj.width and model.width != proj.width)


def _told_apart(a: _GgufFit, b: _GgufFit) -> bool:
    """True when the architectures, or the widths, of *a* and *b* are both known
    and differ."""
    return bool((a.architecture and b.architecture and a.architecture != b.architecture)
                or (a.width and b.width and a.width != b.width))


def _pick_mmproj_candidate(model_name: str, names: list[str], *,
                           others: Sequence[str] = (),
                           fit: Optional[Callable[[str], _GgufFit]] = None,
                           ) -> Optional[str]:
    """The mmproj (vision projector) file name among *names* that pairs with the
    model file *model_name* (a file name or stem), or None.

    *names* are the mmproj-looking GGUF file names beside the model, the model's
    own excluded. *others* are the file names of the other models there (the
    folder or the repo listing), the model's own split parts excluded. *fit*
    returns the :class:`_GgufFit` of a name from *names*, *others* or
    *model_name*; without it every header is unknown.

    A model file whose name contains "mmproj", or whose leading name token
    (:func:`_name_token`) is empty, never pairs. Among candidates containing
    that token, the only one is picked, and with two or more the only one
    whose :func:`_name_residue` is longer than the token and occurs in the
    model's own, else None. Otherwise a
    lone candidate is picked when its model name (:func:`_name_identity`) occurs
    in *model_name*, and refused when that name occurs in one of *others* whose
    width does not rule it out (:func:`_may_use`). A lone candidate still
    unpaired, one named for no model at hand or for none at all, is picked
    unless one of *others* could use it: a model with a readable architecture
    that its width does not rule out, and that is not the same model, meaning
    :func:`_same_family` by name and not :func:`_told_apart` by header. A known
    width mismatch between the lone candidate and *model_name* returns the
    candidate without that check; comparing those two widths is the caller's."""
    if not names or "mmproj" in model_name.lower():
        return None
    token = _name_token(model_name)
    if not token:
        return None
    matches = [n for n in names if token in n.lower()]
    if matches:
        if len(matches) != 1:
            own = _name_residue(model_name)
            named = [n for n in matches
                     if len(res := _name_residue(n.lower().replace("mmproj", " "))) > len(token)
                     and res in own]
            if len(named) != 1:
                return None
            matches = named
        key = _model_key(matches[0])
        # A projector named exactly for another model in the folder is that model's.
        if key and key != _model_key(model_name) and any(
                _model_key(other) == key for other in others):
            return None
        return matches[0]
    if len(names) != 1:
        return None
    lone = names[0]
    identity = _name_identity(lone)
    if identity and identity in _squashed(model_name):
        return lone
    fit = fit or (lambda _name: _GgufFit())
    proj, model = fit(lone), fit(model_name)
    named = [fit(other) for other in others if identity and identity in _squashed(other)]
    if any(_may_use(o, proj) for o in named):
        return None
    if not _may_use(model, proj):
        return lone
    for other in others:
        o = fit(other)
        if (not o.architecture or not _may_use(o, proj)
                or (_same_family(model_name, other) and not _told_apart(model, o))):
            continue
        return None
    return lone


class _FolderGgufs(NamedTuple):
    """One listing of a folder's GGUF files: the mmproj-named ``projectors``,
    the other ``models``, and ``fits``, the :class:`_GgufFit` read so far per
    file path."""
    projectors: list[Path]
    models: list[Path]
    fits: dict


def _folder_ggufs(parent: Path) -> _FolderGgufs:
    """List *parent*'s ``*.gguf`` files into a :class:`_FolderGgufs`; empty when
    *parent* is not a directory."""
    files = list(parent.glob("*.gguf")) if parent.is_dir() else []
    return _FolderGgufs([f for f in files if "mmproj" in f.name.lower()],
                        [f for f in files if "mmproj" not in f.name.lower()], {})


def find_sibling_mmproj(model_path, *, dir_cache: Optional[dict] = None) -> Optional[Path]:
    """Auto-detect a vision projector (mmproj) GGUF sitting next to a GGUF model.

    Vision GGUFs ship a separate 'mmproj' projector file in the same folder
    (e.g. 'gemma-3-4b-it-Q8_0.gguf' + 'mmproj-gemma-3-4b-it-f16.gguf', or a
    generically named 'mmproj-F16.gguf'), so picking it up lets a GUI/registry
    load get vision without a CLI --mmproj flag. Only a GGUF model qualifies and
    the model file itself is excluded. The candidate is chosen by
    :func:`_pick_mmproj_candidate` from the folder's mmproj files, with the
    folder's other models (split parts collapsed to their first part) and the
    GGUF headers of the files involved. Returns that candidate, or None when
    there is none, when the choice is ambiguous, or when the candidate's and the
    model's embedding widths are both known and differ - never silently load the
    wrong projector.

    ``dir_cache`` is a caller-owned dict memoising, per DIRECTORY, the GGUF
    listing and the headers read from it for the duration of ONE operation. A
    single load asks about one model and does not need it; /api/models asks
    about every registered model, and models overwhelmingly live in one folder,
    so without it each row globs a directory whose size grows with the number of
    rows, which is quadratic in the row count for an identical listing.

    Caller-owned and NOT a module-level cache: this reads a directory a user can
    add a projector to at any moment, and a process-lifetime cache would keep
    saying "no vision" until restart. Scoped to one request, the staleness window
    is the request."""
    p = Path(model_path)
    if p.suffix.lower() != ".gguf":
        return None
    parent = p.parent
    if dir_cache is None:
        if not parent.is_dir():
            return None
        folder = _folder_ggufs(parent)
    else:
        key = str(parent)
        if key not in dir_cache:
            dir_cache[key] = _folder_ggufs(parent)
        folder = dir_cache[key]
    # The model file itself is excluded HERE rather than in the listing above,
    # because the listing is shared by every model in the folder and only this
    # step is per-model. A standalone mmproj entry is its own row, and it must
    # not resolve itself as its own projector.
    cands = [f for f in folder.projectors if f.name != p.name]
    if not cands:
        return None
    by_name = {f.name: f for f in cands}
    others = sorted({first_split_part(f.name) for f in folder.models}
                    - {first_split_part(p.name)})

    def fit(name: str) -> _GgufFit:
        path = parent / name
        if path not in folder.fits:
            folder.fits[path] = _gguf_fit(path)
        return folder.fits[path]

    picked = _pick_mmproj_candidate(p.name, list(by_name.keys()), others=others, fit=fit)
    if not picked:
        return None
    candidate_path = by_name[picked]
    # Rejects candidate when embedding widths are known and mismatched. None from
    # gguf_n_embd() passes through unchanged.
    model_n_embd = gguf_n_embd(p)
    mmproj_n_embd = gguf_n_embd(candidate_path)
    if model_n_embd and mmproj_n_embd and model_n_embd != mmproj_n_embd:
        logger.debug(
            "find_sibling_mmproj: %r is the projector candidate for %r, but "
            "its embedding width (%d) does not match the model's (%d) - not "
            "auto-attaching it",
            candidate_path.name, p.name, mmproj_n_embd, model_n_embd)
        return None
    return candidate_path




def _recorded_mmproj(name: str, reg) -> Optional[str]:
    """The projector recorded on *name*'s registry entry when that file exists,
    else None. The recorded path goes through _entry_path like the model path."""
    entry = reg.get(name) if isinstance(reg, dict) else None
    recorded = _entry_path(entry, "mmproj")
    if recorded:
        mmp = Path(recorded)
        if mmp.exists():
            return str(mmp)
    return None


def _sibling_mmproj(info, dir_cache: Optional[dict]) -> Optional[str]:
    """The projector find_sibling_mmproj detects next to ``info[0]``, or None
    when *info* is None or there is no single candidate."""
    if info is None:
        return None
    sib = find_sibling_mmproj(info[0], dir_cache=dir_cache)
    return str(sib) if sib else None


def get_model_mmproj(name: str, *, reg: Optional[dict] = None,
                     dir_cache: Optional[dict] = None) -> Optional[str]:
    """The mmproj (vision projector) path for the registered model *name*, if
    one is known.

    Priority: an explicit 'mmproj' recorded in the registry entry, else a sibling
    mmproj GGUF auto-detected next to the model file (a recorded projector whose
    file is gone falls through to the auto-detect). Returns an absolute path
    string, or None when no projector is associated. This is what lets a GGUF
    keep vision after a GUI/registry model switch, the same way the CLI --mmproj
    flag does on a direct run.

    Resolves registry names only, like get_model_info();
    get_operator_model_mmproj() is the operator-typed counterpart.

    ``reg`` is the same caller-supplied registry snapshot get_model_info takes,
    and is used for BOTH lookups here. ``dir_cache`` is passed straight to
    find_sibling_mmproj - see its docstring for why it is caller-owned and
    per-operation."""
    reg = _mm.load_registry() if reg is None else reg
    recorded = _recorded_mmproj(name, reg)
    if recorded:
        return recorded
    return _sibling_mmproj(get_model_info(name, reg=reg), dir_cache)


def get_operator_model_mmproj(name: str, *, reg: Optional[dict] = None,
                              dir_cache: Optional[dict] = None) -> Optional[str]:
    """get_model_mmproj() for a name resolved by get_operator_model_info(): the
    recorded projector of a registered name, else a sibling projector next to
    the registered model or the path on disk *name* names. Same precondition as
    get_operator_model_info()."""
    reg = _mm.load_registry() if reg is None else reg
    recorded = _recorded_mmproj(name, reg)
    if recorded:
        return recorded
    return _sibling_mmproj(get_operator_model_info(name, reg=reg), dir_cache)


class AdapterError(ValueError):
    """A LoRA adapter cannot be attached, detached or resolved; the message
    names the adapter and says why."""


def _adapter_scale(value, name: str) -> float:
    """*value* as an adapter scale: a finite non-zero number. A zero scale
    applies nothing and a non-finite one corrupts the output, so both are
    refused. Raises :class:`AdapterError` naming adapter *name*."""
    try:
        scale = float(value)
    except (TypeError, ValueError):
        scale = float("nan")
    if not math.isfinite(scale) or scale == 0.0:
        raise AdapterError(
            f"adapter '{name}' has an invalid scale {value!r}; it must be a "
            "finite number other than 0")
    return scale


def attach_adapter(adapter: str, base: str, scale: float = 1.0) -> None:
    """Record that the registered GGUF LoRA adapter *adapter* is applied
    whenever the registered model *base* loads, with *scale*. Attaching an
    adapter that is already attached moves it to *base* (an adapter belongs to
    one base) and updates its scale.

    The adapter's own header decides what it is: a file whose ``general.type``
    is ``adapter`` is accepted and, when it was registered before adapters were
    recognised (as a chat model), is re-typed ``lora``. Raises
    :class:`AdapterError` when either name is unknown, the adapter file is
    missing or not a GGUF LoRA adapter, *base* is not a GGUF chat model, the
    two architectures differ (both are named), or *scale* is invalid."""
    scale = _adapter_scale(scale, adapter)
    reg = _mm.load_registry()
    a_entry, b_entry = reg.get(adapter), reg.get(base)
    if not isinstance(a_entry, dict):
        raise AdapterError(f"'{adapter}' is not a registered model")
    if not isinstance(b_entry, dict):
        raise AdapterError(f"'{base}' is not a registered model")
    if adapter == base:
        raise AdapterError("an adapter cannot be attached to itself")
    a_path, b_path = _entry_path(a_entry), _entry_path(b_entry)
    if a_path is None or not Path(a_path).is_file():
        raise AdapterError(f"the file of '{adapter}' is missing")
    if b_path is None or not Path(b_path).exists():
        raise AdapterError(f"the file of '{base}' is missing")
    if not is_llm(b_entry):
        raise AdapterError(
            f"'{base}' is not a chat model (its type is "
            f"{b_entry.get('model_type', 'llm')}); adapters attach to GGUF chat models")
    if gguf_adapter_kind(Path(b_path)) is not None:
        raise AdapterError(f"'{base}' is itself an adapter, not a base model")
    reason = gguf_adapter_incompatibility(Path(a_path), Path(b_path))
    if reason is not None:
        raise AdapterError(f"cannot attach '{adapter}' to '{base}': {reason}")

    def _apply(r: dict) -> None:
        entry = r.get(adapter)
        if isinstance(entry, dict):
            entry["model_type"] = "lora"
            entry["base"] = base
            entry["scale"] = scale

    _mm.update_registry(_apply)


def detach_adapter(adapter: str) -> bool:
    """Stop applying the registered adapter *adapter* to its base model.
    Returns False when it is not registered or was not attached."""
    changed = False

    def _apply(r: dict) -> None:
        nonlocal changed
        entry = r.get(adapter)
        if isinstance(entry, dict) and "base" in entry:
            entry.pop("base", None)
            entry.pop("scale", None)
            changed = True

    _mm.update_registry(_apply)
    return changed


def list_adapters(*, reg: Optional[dict] = None) -> list[dict]:
    """Every registered GGUF LoRA adapter as ``{"name", "path", "base",
    "scale"}``, sorted by name. ``base`` is None for an adapter attached to
    nothing; ``scale`` is the stored value or None when it is absent or
    invalid."""
    reg = _mm.load_registry() if reg is None else reg
    out = []
    for name in sorted(reg):
        entry = reg[name]
        if not is_gguf_adapter_entry(entry):
            continue
        base = entry.get("base")
        try:
            scale = _adapter_scale(entry.get("scale", 1.0), name) if base else None
        except AdapterError:
            scale = None
        out.append({"name": name, "path": _entry_path(entry),
                    "base": base if isinstance(base, str) and base else None,
                    "scale": scale})
    return out


def get_model_adapters(base: str, *, reg: Optional[dict] = None) -> list[tuple]:
    """The ``(path, scale)`` of every adapter attached to the registered model
    *base*, in adapter-name order, for the backend to apply when it loads.
    An adapter attached to any registered name of the same model file as *base*
    counts, and entries that point at the same adapter file count once. Empty
    when none is attached. Raises :class:`AdapterError` when an attached adapter's entry has
    no usable path or an invalid scale, because loading the base without an
    adapter its owner attached would answer with the wrong model."""
    reg = _mm.load_registry() if reg is None else reg
    out, seen = [], set()
    for name in sorted(reg):
        entry = reg[name]
        if not is_gguf_adapter_entry(entry):
            continue
        attached_to = entry.get("base")
        if not isinstance(attached_to, str) or not attached_to:
            continue
        if attached_to != base and not names_same_model(base, attached_to, reg):
            continue
        path = _entry_path(entry)
        if path is None:
            raise AdapterError(f"adapter '{name}' attached to '{base}' has no usable file path")
        if path in seen:
            continue
        seen.add(path)
        out.append((path, _adapter_scale(entry.get("scale", 1.0), name)))
    return out




# ------------------------------------------------------------------ #
#  Vision-input capability (kernel-level, setup-agnostic)              #
# ------------------------------------------------------------------ #

def _hf_is_vision(model_dir: Path) -> bool:
    """True if a HuggingFace model directory looks vision-capable, judged from
    its on-disk metadata (offline, no model load, no hardware assumption). The
    HF backend can then accept image input for it."""
    try:
        pre = model_dir / "preprocessor_config.json"
        if pre.is_file() and "image" in pre.read_text(
                encoding="utf-8", errors="replace").lower():
            return True
        cfg = model_dir / "config.json"
        if cfg.is_file():
            data = json.loads(cfg.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(data, dict):
                return False
            if any(k in data for k in
                   ("vision_config", "image_token_index", "image_token_id")):
                return True
            architectures = data.get("architectures") or []
            if not isinstance(architectures, list):
                return False
            arch = " ".join(a for a in architectures if isinstance(a, str)).lower()
            if any(k in arch for k in ("vision", "imagetext", "-vl",
                                       "qwen2vl", "qwen2_5_vl")):
                return True
    except (OSError, ValueError, RecursionError):
        pass
    return False




# Lower-cased substrings of a ``feature_extractor_type`` that name an audio
# feature extractor.
_HF_AUDIO_EXTRACTOR_TOKENS = ("audio", "whisper", "speech", "wav2vec", "seamless")


def _hf_is_audio(model_dir: Path) -> Optional[bool]:
    """True if a HuggingFace model directory looks able to take audio input,
    judged from its on-disk metadata: an ``audio_config`` block in config.json,
    or an audio feature extractor named in preprocessor_config.json. False when
    neither file says so, None when a file exists but cannot be read or
    parsed."""
    try:
        pre = model_dir / "preprocessor_config.json"
        if pre.is_file():
            data = json.loads(pre.read_text(encoding="utf-8", errors="replace"))
            kind = data.get("feature_extractor_type") if isinstance(data, dict) else None
            if isinstance(kind, str) and any(
                    t in kind.lower() for t in _HF_AUDIO_EXTRACTOR_TOKENS):
                return True
        cfg = model_dir / "config.json"
        if cfg.is_file():
            data = json.loads(cfg.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict) and "audio_config" in data:
                return True
    except (OSError, ValueError, RecursionError) as e:
        logger.debug("audio capability probe could not read %s (%s)",
                     model_dir, type(e).__name__)
        return None
    return False


# Filename/repo-id tokens that reliably signal a vision-language GGUF release,
# curated from real HuggingFace GGUF repo naming conventions (mradermacher,
# bartowski, ggml-org, unsloth). A NAME heuristic only - unlike gguf_is_mmproj
# (hard GGUF metadata baked into the file), the main LLM's own GGUF header
# carries no vision marker, so this is the only signal available before a
# companion projector is even known to exist. It is used SOLELY to decide
# whether pull.py prints an informational note when no mmproj sibling was
# found; it never changes what gets downloaded, verified, or how a model is
# typed.
_VISION_NAME_TOKENS = frozenset({
    "vl", "vlm", "vision", "llava", "idefics", "idefics2", "idefics3",
    "internvl", "moondream", "pixtral", "paligemma", "smolvlm", "cogvlm",
    "fuyu", "kosmos", "kosmos2",
})


def _looks_like_vision_gguf_name(repo_id: str, filename: str) -> bool:
    """Best-effort NAME-based signal that a GGUF pull spec names a
    vision-language model - see ``_VISION_NAME_TOKENS`` for what this checks.
    Used by pull.py to decide whether a missing mmproj projector is worth
    flagging at pull time; never used to type or refuse a pull."""
    ident = f"{repo_id}/{filename}".lower()
    tokens = re.split(r"[^a-z0-9]+", ident)
    if any(t in _VISION_NAME_TOKENS for t in tokens):
        return True
    return "minicpm-v" in ident or "minicpmv" in ident


def model_vision_capability(name: str, *, reg: Optional[dict] = None,
                            dir_cache: Optional[dict] = None) -> Optional[bool]:
    """Whether ONE registered model can accept image INPUT - as a TRI-STATE.
    See :func:`_model_input_capability`."""
    return _model_input_capability(name, "vision", reg=reg, dir_cache=dir_cache)


def model_audio_capability(name: str, *, reg: Optional[dict] = None,
                           dir_cache: Optional[dict] = None) -> Optional[bool]:
    """Whether ONE registered model can accept audio INPUT - as a TRI-STATE.
    See :func:`_model_input_capability`."""
    return _model_input_capability(name, "audio", reg=reg, dir_cache=dir_cache)


def _model_input_capability(name: str, modality: str, *,
                            reg: Optional[dict] = None,
                            dir_cache: Optional[dict] = None) -> Optional[bool]:
    """Whether ONE registered model can accept *modality* (``"vision"`` or
    ``"audio"``) INPUT - as a TRI-STATE.

    ``True``  the loader can genuinely put an image through this model.
    ``False`` we inspected the model's own files and it cannot.
    ``None``  we COULD NOT INSPECT them, so we do not know.

    Every answer here is read from the model's files at call time, so an entry
    whose path sits on an unmounted drive or an unreachable UNC share produces no
    evidence at all. The positive-membership list below cannot express that - a
    name simply does not appear, which is byte-identical to a genuine text-only
    model - so a caller that renders "not vision" from a bare absence is making a
    claim about a model nobody checked. Callers must render nothing for ``None``,
    and in particular no NEGATIVE text.

    Both qualifying paths are the SAME lookups the actual load path uses, not a
    static-metadata guess: a HuggingFace-format directory with vision (or audio)
    metadata, or a chat model whose mmproj (projector) ``get_model_mmproj()``
    resolves - an explicitly recorded projector, or one auto-detected sitting
    beside the model file. A standalone mmproj or an embedding entry is not
    itself a model to switch to, hence the model_type gate.

    A resolved projector answers from its own header
    (``gguf_mmproj_modalities``): True when it has an encoder for *modality*,
    False when it has none. A projector whose header cannot be read answers True
    for vision and None for audio.

    ORDERING IS LOAD-BEARING: a resolved projector answers BEFORE the
    reachability probe, because ``get_model_mmproj`` can succeed from a recorded
    projector alone. That keeps ``vision_capable_models()``'s True set intact -
    ``None`` only ever replaces a possibly-wrong False.

    Does disk I/O (stat, glob, a small JSON read), so callers on an event loop
    must run it in an executor.

    ``reg`` is a registry snapshot the caller has already loaded. It is threaded
    all the way down into get_model_mmproj/get_model_info rather than used only
    for the top-level lookup, so the whole call answers from ONE state of
    registry.json instead of mixing the caller's snapshot with a fresh read.
    """
    reg = _mm.load_registry() if reg is None else reg
    info = reg.get(name) if isinstance(reg, dict) else None
    epath = _entry_path(info)   # malformed entry (a str entry's .get would
    if epath is None:           # raise AttributeError, not caught below)
        return None             # -> nothing to inspect, so: unknown
    try:
        p = Path(epath)
        # ONE stat, answering both the is-it-a-directory and the is-it-reachable
        # questions. Path.is_dir() + Path.is_file() would be two, and a stat of a
        # dead UNC share costs seconds apiece in the Windows SMB redirector,
        # while /api/models runs this per row.
        try:
            st = os.stat(p)
        except (OSError, ValueError) as e:
            # A failed stat is the REACHABILITY ANSWER, not an error to hide,
            # so it is recorded and execution CONTINUES here rather than being
            # left to the outer handler, which would abandon the call and return
            # None - turning an entry with a RECORDED projector from True into
            # unknown and shrinking vision_capable_models()'s routing set.
            #
            # Traced because "unknown" alone does not say WHY, and a removed USB
            # drive and a permission denial want different user actions.
            logger.debug("%s capability probe failed for %r (%s): %s", modality,
                         name, type(e).__name__, e)
            st = None
        if st is not None and _stat.S_ISDIR(st.st_mode):
            return _hf_is_audio(p) if modality == "audio" else _hf_is_vision(p)
        if st is None and not _entry_path(info, "mmproj"):
            # Unreachable AND no projector recorded on the entry. get_model_mmproj
            # cannot answer anything but None in that state: its only two sources
            # are that recorded path (absent here) and a sibling scan, which needs
            # get_model_info to resolve the model, which needs p.exists(). So this
            # skips its probes rather than pre-empting its answer, and spares an
            # unreachable row two more multi-second timeouts.
            return None
        mmproj = (get_model_mmproj(name, reg=reg, dir_cache=dir_cache)
                  if _entry_path(info, "model_type") == "llm" else None)
        if mmproj:
            modalities = gguf_mmproj_modalities(Path(mmproj))
            if modalities is None:
                return True if modality == "vision" else None
            return modalities[modality]
        # Everything from here answers NO, and that is only honest if we could
        # actually look. An unmounted drive makes the stat fail (st is None),
        # and a path that is neither a directory nor a REGULAR FILE was never a
        # model to inspect - neither was read, so both are "unknown", NOT
        # "text-only". This is the one place the two are separated; collapse
        # them and every badge downstream becomes a claim about a model nobody
        # opened.
        if st is None or not _stat.S_ISREG(st.st_mode):
            return None
        return False
    except (OSError, ValueError, TypeError) as e:
        # The backstop for the probes the stat guard above does NOT cover:
        # _hf_is_vision reading config.json, and get_model_mmproj's exists()
        # and directory glob. Any of them can raise on a path that came out of
        # registry.json rather than from this process: pathlib swallows only the
        # SUBSET of OSErrors it deems "not found"-ish, and a dead UNC share can
        # surface WinError 64 out of a plain Path probe, so these raise rather
        # than merely return False. Unguarded, one such entry takes out the whole
        # caller - the /api/models row loop and vision_capable_models(), which
        # probes operator-supplied paths.
        #
        # An interrupted inspection is precisely "we do not know", so it returns
        # None rather than the False the try block would have reached - False
        # would be a claim about a model this call failed to read. Not silent:
        # the tri-state IS the surfaced signal, and this records the cause.
        logger.debug("%s capability probe failed for %r (%s): %s", modality,
                     name, type(e).__name__, e)
        return None


def audio_capable_models() -> list[str]:
    """Registered model names that can accept audio INPUT on THIS install,
    positive membership only, like :func:`vision_capable_models`."""
    reg = _mm.load_registry()
    if not isinstance(reg, dict):
        return []
    dir_cache: dict = {}
    return sorted(n for n in reg
                  if model_audio_capability(n, reg=reg,
                                            dir_cache=dir_cache) is True)


def vision_capable_models() -> list[str]:
    """Registered model names that can accept image INPUT on THIS install.

    A name listed here is one the loader can genuinely put an image through.
    Used to ROUTE an image to a model already known to be vision-capable
    instead of dead-ending, so it is POSITIVE-MEMBERSHIP ONLY: absence from this
    list means "not known to be vision-capable" and must never be read as
    "confirmed text-only". Use model_vision_capability() when you need to tell
    those two apart (a GUI badge does; routing does not).

    The registry is loaded ONCE and threaded into every per-name call rather
    than re-read per model."""
    reg = _mm.load_registry()
    if not isinstance(reg, dict):
        return []
    dir_cache: dict = {}   # one directory listing per folder, not per model
    return sorted(n for n in reg
                  if model_vision_capability(n, reg=reg,
                                             dir_cache=dir_cache) is True)




def _active_model_missing_mmproj(active_model_path: str) -> Optional[tuple]:
    """(name, repo_id) when *active_model_path* resolves to a registered LLM
    GGUF pulled from an HF repo with no mmproj recorded yet. None when the path
    is not registered, not a candidate, or already has one (including a
    resolved-but-failed one, which is ``mmproj_failed``'s case, not this one)."""
    reg = _mm.load_registry()
    try:
        names = find_aliases_by_path(Path(active_model_path), reg=reg)
    except OSError:
        return None
    if not names:
        return None
    entry = reg.get(names[0])
    if not isinstance(entry, dict):
        return None
    source = str(entry.get("source", ""))
    if (entry.get("model_type") == "llm" and source.startswith("hf:")
            and not entry.get("mmproj") and not entry.get("revision")):
        return names[0], source[len("hf:"):]
    return None


def persist_cli_mmproj(name: str, mmproj_path: str) -> Optional[str]:
    """Record a CLI ``--mmproj`` override onto *name*'s registry entry, once the
    caller has already confirmed it genuinely loaded for this run (the backend
    reported ``supports_images`` or ``supports_audio`` True).

    This function never checks that itself and must never be called on an
    unconfirmed load: a broken projector recorded as working makes
    vision_capable_models() list a model whose vision does not actually load.

    Returns a one-line status to print to the user, or None when there is
    nothing worth saying (already recorded with this exact path, or the entry is
    not a GGUF chat model this field means anything for).

    Never silently overwrites a DIFFERENT already-recorded mmproj - a differing
    recorded value returns an explanatory note instead of writing, since a
    one-off --mmproj may be an experiment the user does not want to make
    permanent."""
    reg = _mm.load_registry()
    entry = reg.get(name)
    if not isinstance(entry, dict):
        return None
    epath = _entry_path(entry)
    if epath is None:
        return None
    try:
        p = Path(epath)
    except (TypeError, ValueError):
        return None
    if p.is_dir() or entry.get("model_type") != "llm":
        return None   # mmproj means nothing on an HF dir / non-chat entry
    try:
        resolved = str(Path(mmproj_path).resolve())
    except (TypeError, ValueError, OSError):
        return None
    recorded = _entry_path(entry, "mmproj")
    if recorded == resolved:
        return None
    if recorded:
        return (f"Note: this run used a different vision projector than the "
                f"one already recorded for '{name}' ({recorded}) - not "
                f"overwriting it. Pass the same --mmproj again next time, or "
                f"`localm rm {name}` and re-add it to replace the recorded "
                f"projector.")

    def _mutator(r):
        e = r.get(name)
        if isinstance(e, dict):
            e["mmproj"] = resolved
    _mm.update_registry(_mutator)
    return (f"Recorded this {_projector_kind(resolved)} for '{name}' - future runs of "
            f"{name} will use it automatically, no --mmproj needed.")


def _projector_kind(mmproj_path: str) -> str:
    """Words for the projector at *mmproj_path*: 'vision projector', 'audio
    projector', 'vision and audio projector', or plain 'projector' when its
    modalities cannot be read."""
    from .gguf import gguf_mmproj_modalities
    modalities = gguf_mmproj_modalities(Path(mmproj_path)) or {}
    vision = bool(modalities.get("vision"))
    audio = bool(modalities.get("audio"))
    if vision and audio:
        return "vision and audio projector"
    if vision:
        return "vision projector"
    if audio:
        return "audio projector"
    return "projector"


def attach_mmproj_after_add(path: str, name: Optional[str],
                            mmproj_path: str) -> tuple[bool, str]:
    """:func:`attach_mmproj` for the model `localm add` / `localm pull` just
    registered from *path*: *name* when given, else the one name registered for
    that file. ``ok`` False when no single name can be told."""
    target = name
    if not target:
        try:
            names = find_aliases_by_path(Path(path).expanduser(), _mm.load_registry())
        except OSError:
            names = []
        if len(names) != 1:
            return False, (f"the registered name of {path} is not unambiguous. Run "
                           "`localm attach-mmproj NAME FILE` with the name from "
                           "`localm list`.")
        target = names[0]
    return attach_mmproj(target, mmproj_path)


def attach_mmproj(name: str, mmproj_path: str) -> tuple[bool, str]:
    """Record *mmproj_path* as the projector of the registered GGUF model *name*
    without loading anything, replacing any projector recorded before (the
    caller asked for this one explicitly).

    Returns ``(ok, message)``; on ``ok`` False nothing was written. Refused
    when *name* is not registered, is not a single GGUF chat or speech model, or when *mmproj_path* is not an existing local GGUF
    whose own metadata marks it as a projector."""
    from localm.pathsafe import is_unc_or_device_path

    from .gguf import gguf_is_mmproj
    reg = _mm.load_registry()
    entry = reg.get(name)
    if not isinstance(entry, dict):
        return False, f"'{name}' is not a registered model."
    epath = _entry_path(entry)
    if epath is None or Path(epath).is_dir() or Path(epath).suffix.lower() != ".gguf":
        return False, f"'{name}' is not a single GGUF file, so it takes no projector."
    if entry.get("model_type") not in ("llm", "tts"):
        return False, (f"'{name}' is registered as {entry.get('model_type')!r}; "
                       "a projector only applies to a GGUF chat or speech model.")
    raw = str(mmproj_path)
    if is_unc_or_device_path(raw):
        return False, "The projector must be a plain local file."
    try:
        projector = Path(raw).expanduser().resolve()
    except (OSError, ValueError):
        return False, f"Cannot read the projector path {raw!r}."
    if not projector.is_file():
        return False, f"Projector file not found: {projector}"
    if projector.suffix.lower() != ".gguf" or not gguf_is_mmproj(projector):
        return False, (f"{projector.name} is not a projector (mmproj) GGUF: its "
                       "metadata does not mark it as one.")
    resolved = str(projector)

    def _mutator(r):
        e = r.get(name)
        if isinstance(e, dict):
            e["mmproj"] = resolved
    _mm.update_registry(_mutator)
    return True, (f"Attached the {_projector_kind(resolved)} {projector.name} "
                  f"to '{name}'.")


def _suggested_first(names: list, suggested: Optional[str]) -> list:
    """*names* with *suggested* moved to the front when it is one of them."""
    if suggested and suggested in names:
        return [suggested] + [n for n in names if n != suggested]
    return names


def vision_input_guidance(mmproj_failed: bool = False,
                          active_model_path: Optional[str] = None,
                          audio_only: bool = False,
                          suggested: Optional[str] = None) -> str:
    """Capability-aware, install-specific message for when an image is attached
    to a model that cannot see it. Instead of a flat dead-end, point the user at
    a path that EXISTS on THIS install: a vision model already in their library,
    or how to obtain one. Setup-agnostic - it inspects the registry and the
    installed stack, never assuming a particular GPU or runtime. Begins with the
    legacy 'cannot accept image input' phrase so existing callers stay valid.

    *mmproj_failed* is True when the active GGUF model WAS given a vision projector
    (mmproj) but it did not load (supports_images is still False). GGUF vision IS
    implemented (the built-in mtmd path), so the message must not claim it is
    unimplemented: the cause is that this particular projector failed to load -
    likely incompatible with the model, or the mtmd vision runtime is
    unavailable.

    *active_model_path* (the loaded backend's own resolved model path, when the
    caller has one) covers the case where the ACTIVE model IS a vision-capable
    GGUF pulled from an HF repo but no mmproj was ever recorded for it (an
    install predating the auto-attach, or interrupted before sync_models_dir's
    backfill has run). Without this check the generic "no vision model is
    registered yet" branch below fires for exactly that user, telling them to
    pull a model they already have.

    *audio_only* is True when the active model's projector loaded and takes
    audio but has no vision encoder. *suggested* (the model capability routing
    suggests) is named first when it is one of the vision-capable models."""
    import importlib.util
    if audio_only:
        head = ("This model cannot accept image input: its projector (mmproj) "
                "reads audio only, so the attached image would be ignored.")
    elif mmproj_failed:
        head = ("This model cannot accept image input: a vision projector (mmproj) "
                "was provided but failed to load - it may be incompatible with this "
                "model, or the mtmd vision runtime is unavailable (see the server "
                "log for the mtmd error).")
    elif active_model_path and (missing := _active_model_missing_mmproj(active_model_path)):
        name, repo_id = missing
        from localm.config import NET_OFF_DOWNLOAD_REMEDY
        msg = (
            "This model cannot accept image input: "
            f"'{name}' has no vision projector (mmproj) recorded. If it is a "
            "vision model whose repository publishes one, localm fetches it "
            "automatically the next time it starts (subject to your network "
            "setting) - restart localm, or reload the Models page. If network "
            f"access off (net_mode=off): {NET_OFF_DOWNLOAD_REMEDY}; or pull "
            f"the projector explicitly: `localm pull {repo_id} --mmproj "
            "<repo>:<file>`."
        )
        others = _suggested_first([n for n in vision_capable_models() if n != name],
                                  suggested)
        if others:
            msg += (f" A vision-capable model is already in your library: "
                    f"{', '.join(others[:3])}.")
        return msg
    else:
        head = ("This model cannot accept image input (it is text-only), so the "
                "attached image would be ignored.")
    vlms = _suggested_first(vision_capable_models(), suggested)
    if vlms:
        return (f"{head} A vision-capable model is already in your library: "
                f"{', '.join(vlms[:3])}. Switch to it (e.g. "
                f"`localm run {vlms[0]}`, or pick it in the GUI) and attach the "
                f"image again.")
    if importlib.util.find_spec("transformers") is not None:
        return (f"{head} No vision-capable model could be confirmed in your "
                f"library - pull a vision-capable HuggingFace model such as "
                f"a Gemma 3 vision or Qwen2.5-VL checkpoint "
                f"(`localm pull <repo>`), then run it with --image.")
    return (f"{head} No vision-capable model could be confirmed in your "
            f"library. GGUF vision works too (the built-in mtmd path) - pull "
            f"a vision-capable GGUF model with its projector, e.g. "
            f"`localm pull <repo> --mmproj <repo>:<file>`. Or install the "
            f"HuggingFace stack (see docs/gpu-setup.md) and load a "
            f"vision-capable model (Gemma 3 vision / Qwen2.5-VL) instead.")




def audio_input_guidance(projector_failed: bool = False,
                         suggested: Optional[str] = None) -> str:
    """Install-specific message for when audio is attached to a model that
    cannot take it: names an audio-capable model already in the library when
    there is one, otherwise how to get one. *projector_failed* is True when the
    active GGUF model was given a projector (mmproj) that did not load.
    *suggested* (the model capability routing suggests) is named first when it
    is one of the audio-capable models."""
    if projector_failed:
        head = ("This model cannot accept audio input: a projector (mmproj) was "
                "provided but failed to load (see the server log for the mtmd "
                "error).")
    else:
        head = ("This model cannot accept audio input, so the attached audio "
                "would be ignored.")
    capable = _suggested_first(audio_capable_models(), suggested)
    if capable:
        return (f"{head} An audio-capable model is already in your library: "
                f"{', '.join(capable[:3])}. Switch to it (e.g. "
                f"`localm run {capable[0]} --audio clip.wav`, or pick it in the "
                f"GUI) and attach the audio again.")
    return (f"{head} No audio-capable model could be confirmed in your library. "
            f"Pull a GGUF model whose projector has an audio encoder, for "
            f"example `localm pull "
            f"ggml-org/Qwen3-ASR-0.6B-GGUF:Qwen3-ASR-0.6B-Q8_0.gguf`.")


def _file_format(path: Path) -> str:
    """The format name ``localm list`` shows for the model file *path*:
    ``safetensors`` for ``.safetensors`` and ``.sft``, ``gguf`` for ``.gguf`` and
    for any file that starts with the GGUF magic whatever its name (an Ollama
    blob has no extension), else the extension without its dot, or ``file``
    when there is none or the file cannot be read."""
    suffix = path.suffix.lower()
    if suffix in (".safetensors", ".sft"):
        return "safetensors"
    if suffix == ".gguf":
        return "gguf"
    try:
        with open(path, "rb") as fh:
            if fh.read(4) == b"GGUF":
                return "gguf"
    except OSError as e:
        logger.debug("cannot read the start of %s: %s", path, e)
    return suffix.lstrip(".") or "file"


_SCAN_TONE_STYLE = {"bad": "red", "warn": "yellow", "ok": "green", "dim": "dim"}


def _scan_cell(info: dict, path: Path) -> str:
    """The Scan column cell of a ``localm list`` row: the integrity-scan state of
    the model named in words, coloured by its tone, or ``-`` for a model the
    scan does not cover."""
    from . import model_scan
    try:
        words = model_scan.state_words(model_scan.integrity_summary(info, path))
    except Exception:  # noqa: BLE001 - a record that cannot be read lists as unreadable.
        logger.warning("could not read the integrity record of %s", path, exc_info=True)
        words = ("scan record unreadable", "warn")
    if words is None:
        return "-"
    label, tone = words
    style = _SCAN_TONE_STYLE[tone]
    return f"[{style}]{label}[/{style}]"


def list_models(type_filter: Optional[str] = None) -> None:
    from rich.markup import escape

    reg = _mm.load_registry()
    registered = len(reg)
    if type_filter:
        reg = models_of_type(type_filter, reg)
    if not reg and registered:
        console.print(f"[dim]No [bold]{escape(type_filter or '')}[/bold] models. "
                      f"{registered} model(s) of other types are registered: run "
                      "[bold]localm list[/bold] to see them.[/dim]")
        return
    if not reg:
        console.print("[dim]No models yet. Use [bold]localm pull <name>[/bold] to download one.[/dim]")
        console.print("[dim]Run [bold]localm models[/bold] to see what's available.[/dim]")
        return

    table = Table(header_style="bold cyan", show_lines=False, expand=False)
    table.add_column("Name", style="bold white", overflow="fold")
    table.add_column("Format", style="cyan")
    table.add_column("Role", style="magenta")
    table.add_column("Size", justify="right", style="green")
    table.add_column("Source", style="dim")
    table.add_column("Scan")
    table.add_column("Path", style="dim", overflow="fold")

    for name, info in sorted(reg.items()):
        epath = _entry_path(info)
        if epath is None:
            # A hand-corrupted / wrong-shape entry (not a dict, or no usable
            # path). Show it VISIBLY so the user sees which entry is broken and
            # can drop it with `localm rm <name>` - never crash the whole listing
            # on one bad entry (extends load_registry's damaged-file guarantee).
            # escape(name): a hand-edited registry.json's KEY is not restricted
            # to a safe charset - Table.add_row() parses "[...]" the same as
            # console.print().
            table.add_row(f"[red]{escape(name)}[/red]", "[red]corrupt[/red]", "-",
                          "[red]-[/red]", "-", "-",
                          "[red](malformed registry entry)[/red]")
            continue
        path = Path(epath)
        # source/role: read straight from the JSON entry, never re-validated at
        # display time (only `localm set-type` validates model_type against
        # MODEL_TYPES) - a hand-edited registry can put anything in either.
        source = escape(str(info.get("source", "local")))
        if info.get("revision"):
            source += escape(f"@{info['revision']}")
        role = escape(str(info.get("model_type", "llm")))

        if path.is_dir():
            kind = "hf"
            size = "[dim]dir[/dim]"
            name_cell = escape(name)
        elif path.exists():
            kind = _file_format(path)
            b = path.stat().st_size
            size = f"{b/1024**3:.2f} GB" if b >= 1024**3 else f"{b/1024**2:.0f} MB"
            name_cell = escape(name)
        else:
            # File is gone: flagged (kept) unless autoprune deleted it earlier.
            kind = "[red]missing[/red]"
            size = "[red]-[/red]"
            name_cell = f"[red]{escape(name)}[/red]"

        table.add_row(name_cell, kind, role, size, source, _scan_cell(info, path),
                      escape(str(path)))

    console.print(table)

    def _is_missing(i) -> bool:
        # A well-formed entry whose file is simply gone (the relocate/autoprune
        # case). Malformed entries are already shown as 'corrupt' above, so they
        # do not trigger the missing-file hint.
        p = _entry_path(i)
        return p is not None and not Path(p).exists()

    if any(_is_missing(i) for i in reg.values()):
        console.print(
            "[dim]Models marked [red]missing[/red] have no file on disk. "
            "Re-point one you MOVED with [bold]localm relocate <name> <new-path>[/bold], "
            "set [bold]autoprune_missing_models true[/bold] to drop them "
            "automatically, or re-add the file.[/dim]"
        )


def is_external_path(path) -> bool:
    """True if *path* points OUTSIDE the managed models dir - an external model the
    user referenced from elsewhere (e.g. a shared drive), vs one localm downloaded
    into MODELS_DIR. External models can go 'missing' when their real location
    moves, and are the case `localm relocate` re-points."""
    return library_path(path) is None


def library_path(path) -> Optional[Path]:
    """The path of *path* inside the models folder, or None when it lies outside.
    The folder is recognised by identity, so a path that reaches it another way
    (a ``\\\\?\\`` prefix, a bind mount, a second mount of one volume) is inside
    too and is returned as its path under MODELS_DIR. A link inside the models
    folder is kept as it is, not replaced by what it points to."""
    try:
        given = _under_models_dir(logical_model_path(Path(path)))
        return given if _under_models_dir(Path(path).resolve()) is not None else None
    except (OSError, ValueError):
        return None


def _under_models_dir(p: Path) -> Optional[Path]:
    root = _mm.MODELS_DIR.resolve()
    if p.is_relative_to(root):
        return p
    for folder in (p, *p.parents):
        if placing.same_file(folder, root):
            return root / p.relative_to(folder)
    return None


def model_is_external(name: str) -> bool:
    """Whether the registered model *name* lives outside the managed models dir."""
    epath = _entry_path(_mm.load_registry().get(name))   # None -> malformed/absent
    return epath is not None and is_external_path(epath)


def relocate_target(new_path: str) -> "tuple[Path | None, str | None]":
    """Validate *new_path* as a relocate destination: a real GGUF file or a
    HuggingFace model directory. Returns (resolved Path, None) when valid, or
    (None, reason) when not - the single source of truth `relocate_model` (CLI)
    and the GUI's POST /api/models/relocate route both call, so the two surfaces
    can never disagree about what counts as a valid target."""
    p = Path(new_path).expanduser()
    if not p.exists():
        return None, f"Path does not exist: {p}"
    if p.is_dir():
        from localm.inference.engine import _is_hf_dir
        if not _is_hf_dir(str(p)):
            return None, f"Not a HuggingFace model directory: {p}"
    elif p.suffix.lower() != ".gguf":
        return None, f"Not a GGUF model file: {p}"
    elif (unusable := gguf_unusable_reason(p)) is not None:
        return None, f"{p}: {unusable}"
    elif not _has_gguf_magic(p):
        unfinished = _unfinished_gguf_reason(p)
        if unfinished is not None:
            return None, f"{p} {unfinished}"
        return None, f"Not a GGUF model file: {p}"
    return p, None


def relocate_model(name: str, new_path: str) -> bool:
    """Re-point a registered model to *new_path* - for an EXTERNAL model whose file
    was MOVED (it shows 'missing' but is not gone, just relocated). Validates the new
    path is a real GGUF file or HF dir, updates the registry, and clears the missing
    flag. Returns True on success."""
    from rich.markup import escape

    reg = _mm.load_registry()
    if name not in reg:
        # name: the caller-supplied lookup key, not found - reachable directly
        # from the GUI's POST /api/models/relocate with a raw req.model, no
        # subprocess boundary.
        console.print(f"[red]No such registered model:[/red] {escape(name)}")
        return False
    p, reason = relocate_target(new_path)
    if p is None:
        # reason (from relocate_target) is built from the caller's raw new_path
        # (e.g. "Path does not exist: {p}") - also reachable via the GUI route
        # with req.new_path, though there it lands in an HTTPException detail,
        # never through Rich.
        console.print(f"[red]{escape(reason)}[/red]")
        return False
    entry = reg[name]
    if not isinstance(entry, dict):
        # name: confirmed a registry KEY here (name in reg above), but a
        # hand-edited registry.json is not restricted to a safe charset.
        console.print(f"[red]Corrupt registry entry for {escape(name)}[/red]")
        return False
    new_path = str(p.resolve())
    old_path = entry.get("path")

    def _same_file(other: object) -> bool:
        if not isinstance(old_path, str) or not old_path or not isinstance(other, str):
            return False
        if other == old_path:
            return True
        return os.path.normcase(os.path.abspath(other)) == os.path.normcase(os.path.abspath(old_path))

    # Atomic read-modify-write: the named entry and every alias on the same old
    # file are re-pointed together.
    def _apply(r: dict) -> None:
        for key, e in r.items():
            if not isinstance(e, dict):
                continue
            if key == name or _same_file(e.get("path")):
                e["path"] = new_path
                e.pop("missing", None)
    _mm.update_registry(_apply)
    # p: the caller-supplied, now-validated new_path, resolved - a real
    # filesystem path the caller named, not restricted to a safe charset.
    console.print(f"[green]Relocated[/green] [bold]{escape(name)}[/bold] -> {escape(str(p))}")
    return True


def set_model_type(name: str, new_type: str) -> bool:
    """Change a registered model's type (llm / mmproj / diffusion-unet / text-encoder
    / vae / lora / unknown). Type is MUTABLE at any time: a bulk import or a forgotten
    ``--type`` is corrected here, not frozen at registration. Returns True on success,
    False if the model is not registered or *new_type* is not a MODEL_TYPES value."""
    from rich.markup import escape

    reg = _mm.load_registry()
    if name not in reg:
        # name: reachable directly from the GUI's POST /api/models/set-type
        # with a raw req.model, no subprocess boundary.
        console.print(f"[red]No such registered model:[/red] {escape(name)}")
        return False
    if new_type not in MODEL_TYPES:
        # new_type: the caller's raw, invalid type - also reachable via the
        # GUI route's req.model_type. repr() does NOT protect against Rich
        # markup - it escapes quotes and backslashes only, and "[" / "]" pass
        # through untouched - so escape() is quoted by hand instead of using
        # {new_type!r}.
        console.print(f"[red]Invalid type '{escape(new_type)}'.[/red] "
                      f"Choose one of: {', '.join(sorted(MODEL_TYPES))}")
        return False

    def _apply(r: dict) -> None:
        e = r.get(name)
        if isinstance(e, dict):
            e["model_type"] = new_type
            e["type_user_set"] = True

    # Atomic read-modify-write so a concurrent registry writer is not clobbered.
    _mm.update_registry(_apply)
    # new_type is safe here (already checked against the fixed MODEL_TYPES set
    # above); name is a confirmed registry key, escaped anyway (see list_models).
    console.print(f"[green]Set[/green] [bold]{escape(name)}[/bold] type -> {new_type}")
    return True




def _prompt_predownload_dup(dup_names: list[str], model_name: str) -> str:
    """
    The exact file about to be downloaded already exists locally.
    Returns "alias", "download", or "skip". No TTY → "skip".
    """
    import click
    from rich.markup import escape

    # dup_names: registry keys - not guaranteed sanitized (a hand-edited
    # registry.json is not restricted to a safe charset). model_name is quoted
    # only inside click.prompt() below, which does not parse Rich markup.
    names = ", ".join(f"'{escape(n)}'" for n in dup_names)
    console.print(
        f"[yellow]You already have this exact file - registered as "
        f"{names}[/yellow] [dim](sha256 match via HF metadata)[/dim]"
    )
    if not can_prompt():
        if _runs_as_gui_job():
            console.print(f"[dim]Nothing is downloaded: adding it as "
                          f"'{escape(model_name)}'.[/dim]")
            return "alias"
        console.print("[dim]Non-interactive session - skipping download. "
                      "Use --redownload to force.[/dim]")
        return "skip"
    choice = click.prompt(
        f"  [a]lias as '{model_name}'  [d]ownload anyway  [s]kip",
        type=click.Choice(["a", "d", "s"], case_sensitive=False),
        default="a",
        show_choices=False,
    )
    return {"a": "alias", "d": "download", "s": "skip"}[choice.lower()]


def _must_alias_for_type(user_type: Optional[str]) -> bool:
    """True when a pull or add of a file that is already registered cannot ask the
    user and was given *user_type*, the type the user chose (None when they chose
    none): it takes an alias of that type instead of being skipped."""
    return user_type is not None and not can_prompt()


def _registered_with_another_type(path: Path, digest: Optional[str], model_type: str) -> bool:
    """True when an entry for the file at *path*, found by its path or by *digest*
    when given, has a type other than *model_type*."""
    reg = _mm.load_registry()
    names = set(find_aliases_by_path(path, reg))
    if digest:
        names.update(_mm.find_by_sha256(digest, reg))
    return any(reg[n].get("model_type") != model_type for n in names
               if isinstance(reg.get(n), dict))


def _alias_duplicate(dup_names: list[str], new_name: str, user_type: Optional[str]) -> bool:
    """Name the file already registered as *dup_names* also *new_name*, with the
    type *user_type* when not None. When *new_name* is one of *dup_names* no alias
    is needed and that entry only takes the type. Returns what ``alias_model`` or
    ``set_model_type`` returns."""
    if new_name in dup_names:
        return set_model_type(new_name, user_type) if user_type is not None else True
    return alias_model(dup_names[0], new_name, user_type=user_type)




# ------------------------------------------------------------------ #
#  Model identity - duplicate detection (two-tier: path, then sha256)  #
# ------------------------------------------------------------------ #

def names_same_model(a: str, b: str, reg: Optional[dict] = None) -> bool:
    """True when two registered names are names for the SAME model file.

    An alias is a second name for one file, so comparing the names alone
    reports two names for one model as two different models. Callers guarding
    "do not silently answer with a DIFFERENT model" need this, not ``==``.

    False when either name is unregistered or its entry is malformed: an
    unknown name is not evidence of sameness. See
    tests/test_alias_is_not_a_different_model.py."""
    if a and a == b:
        return True
    if not a or not b:
        return False
    reg = reg if reg is not None else _mm.load_registry()
    pa = _entry_path(reg.get(a))
    pb = _entry_path(reg.get(b))
    if pa is None or pb is None:
        return False
    try:
        return str(Path(pa).resolve()) == str(Path(pb).resolve())
    except (OSError, ValueError):
        return False


def find_aliases_by_path(path: Path, reg: Optional[dict] = None) -> list[str]:
    """Registered names whose path reaches the same file/dir as *path*."""
    reg = reg if reg is not None else _mm.load_registry()
    target = Path(path).resolve()
    out: list[str] = []
    for name, info in reg.items():
        epath = _entry_path(info)   # skip a malformed sibling entry, never crash
        if epath is None:
            continue
        try:
            if _reaches(Path(epath), target):
                out.append(name)
        except OSError:
            continue
    return sorted(out)


def forget_stored_digest(path: Path) -> None:
    """Drop the stored sha256 of every registered entry whose file is *path*,
    after the file's bytes changed. An entry without a digest is hashed when a
    duplicate check needs one."""
    def _drop(reg):
        for name in find_aliases_by_path(path, reg):
            entry = reg.get(name)
            if isinstance(entry, dict):
                entry.pop("sha256", None)
    _mm.update_registry(_drop)


def _reaches(path: Path, target: Path) -> bool:
    """True when *path* resolves to *target* (already resolved), or both are the
    same name in the same folder."""
    resolved = path.resolve()
    return str(resolved) == str(target) or placing.same_entry(resolved, target)


def names_using_projector(path: Path, reg: Optional[dict] = None) -> list[str]:
    """Registered names that record the file *path* as their projector."""
    reg = reg if reg is not None else _mm.load_registry()
    target = Path(path).resolve()
    out: list[str] = []
    for name, info in reg.items():
        epath = _entry_path(info, "mmproj")
        if epath is None:
            continue
        try:
            if _reaches(Path(epath), target):
                out.append(name)
        except OSError:
            continue
    return sorted(out)


def model_owners(path: Path, reg: Optional[dict] = None) -> list[str]:
    """Registered names whose model is the file *path*, or has it as one of the
    parts of its split GGUF."""
    reg = reg if reg is not None else _mm.load_registry()
    path = Path(path)
    first = path.with_name(first_split_part(path.name))
    return sorted({*find_aliases_by_path(path, reg), *find_aliases_by_path(first, reg)})




def find_by_sha256(digest: str, reg: Optional[dict] = None) -> list[str]:
    """Registered names whose stored sha256 matches *digest* (case-insensitive)."""
    if not digest:
        return []
    reg = reg if reg is not None else _mm.load_registry()
    d = digest.lower()
    return sorted(
        name for name, info in reg.items()
        # Guard a malformed sibling entry (not a dict, or a non-string sha256):
        # a corrupt entry must not crash the dedup scan run by add / pull.
        if isinstance(info, dict) and str(info.get("sha256", "") or "").lower() == d
    )




def find_by_size(size: int, reg: Optional[dict] = None) -> list[str]:
    """Registered names whose on-disk file is exactly *size* bytes.

    A cheap (stat-only) content heuristic used by ``--fast`` imports: it skips
    the full SHA-256 and dedups on size alone. Weaker than the hash tier (two
    different files can share a length), so it is opt-in. Entries whose
    path is missing or is a directory are skipped."""
    if not size or size <= 0:
        return []
    reg = reg if reg is not None else _mm.load_registry()
    out = []
    for name, info in reg.items():
        path = _entry_path(info)   # skip a malformed entry, never crash the scan
        if path is None:
            continue
        try:
            p = Path(path)
            if p.is_file() and p.stat().st_size == size:
                out.append(name)
        except OSError:
            continue
    return sorted(out)




def alias_model(existing: str, new_name: str, *, user_type: Optional[str] = None) -> bool:
    """
    Register *new_name* as an additional name for *existing* (same file,
    same source, same digest). *user_type*, when given, is the type the user
    chose for *new_name*: the new entry takes it and records it as
    ``type_user_set``, and *existing* keeps its own. Returns False when
    *existing* is unknown or *new_name* is already taken.
    """
    from rich.markup import escape

    reg = _mm.load_registry()
    if existing not in reg:
        # existing: reachable directly from the GUI's POST /api/models/alias
        # with a raw req.model, no subprocess boundary.
        console.print(f"[red]Not found:[/red] {escape(existing)}")
        return False
    # Sanitize the user-supplied new name through the SAME filter add_local /
    # pull / sync all use, so `localm alias real ../../evil`, an empty name, or
    # `a/b/c` can never become a raw registry key. Internal callers already pass
    # a sanitized name, so re-sanitizing is a no-op for them.
    safe_name = _sanitize_name(new_name)
    if safe_name in reg:
        # safe_name is post-_sanitize_name (A-Za-z0-9._- only) - escaped anyway
        # rather than relying on that charset holding across a future change.
        console.print(f"[red]Name already in use:[/red] {escape(safe_name)}")
        return False
    # Atomic RMW (re-read inside the lock) so a concurrent writer is not lost.
    def _apply(r: dict) -> None:
        if existing in r and safe_name not in r:
            r[safe_name] = dict(r[existing])
            for key in ("base", "scale", "id", model_ids.FORMER_KEY, model_ids.REFS_KEY):
                r[safe_name].pop(key, None)
            if user_type is not None:
                r[safe_name]["model_type"] = user_type
                r[safe_name]["type_user_set"] = True
    _mm.update_registry(_apply)
    # existing: a confirmed registry key here, but a hand-edited registry.json
    # is not restricted to a safe charset - escaped anyway.
    typed = "" if user_type is None else f", typed as {escape(user_type)}"
    console.print(
        f"[green]✓[/green] [bold]{escape(safe_name)}[/bold] is now an alias of "
        f"[bold]{escape(existing)}[/bold]{typed}"
    )
    return True




def rename_model(old_name: str, new_name: str) -> bool:
    """
    Rename a registered model from *old_name* to *new_name*. Thin bool-only
    wrapper over :func:`rename_model_with_notes`. See its docstring.
    """
    renamed, _notes = rename_model_with_notes(old_name, new_name)
    return renamed


def rename_model_with_notes(old_name: str, new_name: str) -> "tuple[bool, list[str]]":
    """
    Change the display name of entry *old_name* to *new_name*. One registry write
    moves the key and records the old name in the entry's ``former_names``. The
    entry's ID and its file stay as they are, and the entry is reached through
    its new name from then on; *old_name* stops being a name anyone can ask for.
    Stored references follow the entry: settings and knowledge collections
    through its ID, media workflow files and what plugins store (saved chats,
    scheduled jobs) through :func:`_migrate_model_references`.

    Other entries for the same file (aliases) are independent and untouched.

    Returns ``(False, [])`` when *old_name* is not registered, *new_name* has no
    usable character, or *new_name* (after the sanitizing every registered name
    gets) belongs to another entry. Renaming a name to itself is a no-op success.
    On a rename, returns ``(True, notes)``: what followed the new name and what
    could not be recorded or rewritten (see :func:`_migrate_model_references`).
    A failed step does not undo the rename; recording references for the first
    time is retried at the next rename.
    """
    from rich.markup import escape

    reg = _mm.load_registry()
    if old_name not in reg:
        console.print(f"[red]Not found:[/red] {escape(old_name)}")
        return False, []
    safe_name = _sanitized_or_empty(new_name)
    if not safe_name:
        console.print("[red]A model name needs at least one letter or digit.[/red]")
        return False, []
    if safe_name == old_name:
        console.print(f"[dim]'{escape(old_name)}' is already named '{escape(safe_name)}'[/dim]")
        return True, []
    if safe_name in reg:
        console.print(f"[red]Name already in use:[/red] {escape(safe_name)}")
        return False, []

    notes = record_stored_references()

    # Atomic RMW: re-reads inside the lock and reports whether the move happened,
    # since a concurrent writer can take either name after the precheck.
    moved = False

    def _apply(r: dict) -> None:
        nonlocal moved
        if old_name in r and safe_name not in r:
            model_ids.rename_entry(r, old_name, safe_name)
            moved = True

    _mm.update_registry(_apply)
    if not moved:
        reg_now = _mm.load_registry()
        if old_name not in reg_now:
            console.print(f"[red]Not found:[/red] {escape(old_name)}")
        else:
            console.print(f"[red]Name already in use:[/red] {escape(safe_name)}")
        return False, []

    notes = notes + _migrate_model_references(old_name, safe_name)

    # old_name: a confirmed registry key, escaped anyway - a hand-edited
    # registry.json is not restricted to a safe charset.
    console.print(
        f"[green]✓[/green] Renamed [bold]{escape(old_name)}[/bold] -> "
        f"[bold]{escape(safe_name)}[/bold]"
    )
    for note in notes:
        console.print(f"[dim]{escape(note)}[/dim]")
    return True, notes


def record_stored_references() -> list[str]:
    """Write ``model_refs`` beside every model name stored in the settings, the
    knowledge collections and the media workflows of the data dir, once (the
    marker is ``<data dir>/model_refs.migrated``). Records written later carry
    their own. Never raises: returns one note per place that could not be
    finished, and without the marker the next call tries again. Reading a record
    does not depend on this; it makes a reference hold when its old name is later
    given to another entry."""
    from localm.config import home_dir
    marker = home_dir() / "model_refs.migrated"
    if marker.exists():
        return []
    notes: list[str] = []

    def _step(what: str, fn) -> None:
        try:
            problems = fn() or ()
        except Exception as e:
            logger.warning("Recording the model IDs of %s failed: %s", what, e)
            notes.append(f"Could not yet record the model IDs of {what}: {e}")
            return
        if problems:
            logger.warning("Recording the model IDs of %s skipped: %s", what, problems)
            notes.append(f"Could not yet record the model IDs of {what}: "
                         f"{', '.join(problems)}")

    def _settings():
        update_config(lambda _cfg: None)

    def _rag():
        from localm.rag.store import record_embedding_model_refs
        return record_embedding_model_refs()

    def _workflows():
        from localm.media.native_workflows import record_model_refs
        record_model_refs()

    _step("settings", _settings)
    _step("knowledge collections", _rag)
    _step("media workflows", _workflows)
    if not notes:
        try:
            marker.write_text("1\n", encoding="utf-8")
        except OSError as e:
            logger.warning("Could not write %s: %s", marker.name, e)
    return notes


_RENAME_HOOKS: "dict[str, Callable[[str, str], list[str]]]" = {}


def register_rename_hook(name: str, hook: "Callable[[str, str], list[str]]") -> None:
    """Register *hook* to run on every model rename, after the registry entry
    has moved. *hook* is called as ``hook(old_name, new_name)`` and returns the
    human-readable notes to show the user (an empty list when nothing needed
    migrating). An exception it raises is reported as a note and never undoes
    the rename. *name* identifies the hook; registering a name again replaces
    the earlier hook."""
    _RENAME_HOOKS[name] = hook


def unregister_rename_hook(name: str) -> None:
    """Remove the hook registered as *name*; an unknown name is ignored."""
    _RENAME_HOOKS.pop(name, None)


def _migrate_model_references(old_name: str, new_name: str) -> list[str]:
    """Best-effort, after rename_model has moved the registry entry: names the
    settings that now read as *new_name*, rewrites *old_name* in the media
    workflow files, and runs every registered rename hook. Never raises - the
    registry rename has already succeeded and must not be undone because a
    secondary reference could not be updated; a site that fails is reported as a
    note. Returns human-readable notes: what changed, and what could not be
    reached."""
    notes: list[str] = []

    try:
        changed = model_ids.config_keys_naming(localm_config.load_config(), new_name)
        if changed:
            notes.append("Updated the settings that named it: " + ", ".join(changed))
    except Exception as e:
        logger.debug("rename_model: reading the settings failed for %s -> %s: %s",
                     old_name, new_name, e)
        notes.append(f"Could not read config.json to list the settings that name it: {e}")

    try:
        from localm.media.native_workflows import relabel_model
        migrated, failed = relabel_model(old_name, new_name)
        if migrated:
            notes.append(f"Updated {len(migrated)} media workflow(s) to the new name")
        if failed:
            notes.append(
                "Could not update the media workflow(s) "
                f"{', '.join(failed)}: they still name '{old_name}'")
    except Exception as e:
        logger.debug("rename_model: media workflow migration failed for %s -> %s: %s",
                     old_name, new_name, e)
        notes.append(f"Could not update media workflows: {e}")

    for hook_name, hook in list(_RENAME_HOOKS.items()):
        try:
            notes.extend(hook(old_name, new_name) or [])
        except Exception as e:
            logger.debug("rename_model: %s migration failed for %s -> %s: %s",
                         hook_name, old_name, new_name, e)
            notes.append(f"Could not update {hook_name}: {e}")
    return notes


def _prompt_duplicate_action(existing_names: list[str], reason: str) -> str:
    """
    Ask the user what to do about a duplicate model.

    Returns one of: "alias", "copy", "move", "register", "skip".
    Non-interactive sessions (no TTY) default to "skip" so scripts never
    silently create duplicate entries.
    """
    import click
    from rich.markup import escape

    # existing_names: registry keys - not guaranteed sanitized. reason is
    # always one of 3 hardcoded literals from _register_with_dedup's callers.
    names = ", ".join(f"'{escape(n)}'" for n in existing_names)
    console.print(
        f"[yellow]This model is already registered as {names}[/yellow] "
        f"[dim]({reason})[/dim]"
    )
    if not can_prompt():
        if _runs_as_gui_job():
            console.print("[dim]Adding it under the new name.[/dim]")
            return "alias"
        console.print("[dim]Non-interactive session - skipping. "
                      "Use 'localm alias' to add a name for it.[/dim]")
        return "skip"

    choice = click.prompt(
        "  [a]lias (new name, same file)  [c]opy into <data dir>/models  "
        "[m]ove into <data dir>/models  [r]egister anyway  [s]kip",
        type=click.Choice(["a", "c", "m", "r", "s"], case_sensitive=False),
        default="a",
        show_choices=False,
    )
    return {"a": "alias", "c": "copy", "m": "move",
            "r": "register", "s": "skip"}[choice.lower()]




def _register(
    name: str,
    path: Path,
    source: str = "local",
    sha256: Optional[str] = None,
    model_type: str = "llm",
    mmproj: Optional[Path] = None,
    architecture: Optional[str] = None,
    expert_count: Optional[int] = None,
    tool_use: Optional[bool] = None,
    context_length: Optional[int] = None,
    revision: Optional[str] = None,
    commit: Optional[str] = None,
    type_user_set: bool = False,
) -> None:
    """*type_user_set* records that *model_type* was chosen by the user (an
    explicit ``--type``), so the registry sync never re-types the entry.

    *mmproj*, when given, is a vision projector already verified and placed
    on disk (pull.py's job) and is recorded on the entry so get_model_mmproj
    finds it without depending on the directory-sibling fallback.

    *architecture* / *expert_count* are the GGUF header's own
    ``general.architecture`` and ``<arch>.expert_count``, read once at
    registration (gguf_registry_metadata) so the local model list can show the
    same real architecture/MoE badge HuggingFace search results do rather than a
    name-guess. Both use ``is not None`` throughout this module, NEVER a
    truthiness check: ``expert_count=0`` is a real, confirmed fact (a dense
    model's header WAS read and genuinely has no experts) and must stay written
    and distinct from an entry that was never checked at all (the key absent
    entirely) - collapsing the two would show a real MoE model as
    confirmed-dense the moment a caller defaults a missing field to 0.

    *revision* / *commit* are the Hugging Face branch, tag or commit the model
    was pulled at (``owner/repo@revision``) and the full commit that resolved
    to; they are written only for a pull at a named revision.

    ``tool_use`` / ``context_length`` are the routing capabilities read from the
    same header (gguf_capability_metadata). Unlike the two above they are read
    HERE rather than passed in, so every registration path captures them without
    each call site having to remember; a caller that already has them can pass
    them and skip the read. They obey the same ``is not None`` rule for the same
    reason: a stored ``tool_use=False`` is a real answer (the model's own chat
    template was read and renders no tool calls) and must stay distinct from a
    key never written, which means nobody has looked."""
    entry: dict[str, Any] = {"path": str(logical_model_path(path)), "source": source,
                             "model_type": model_type}
    if sha256:
        entry["sha256"] = sha256.lower()
    if revision:
        entry["revision"] = revision
        if commit:
            entry["commit"] = commit
    if type_user_set:
        entry["type_user_set"] = True
    if mmproj:
        entry["mmproj"] = str(logical_model_path(Path(mmproj)))
    if architecture is not None:
        entry["architecture"] = architecture
    if expert_count is not None:
        entry["expert_count"] = expert_count
    if (tool_use is None and context_length is None
            and path.suffix.lower() == ".gguf"):
        cmeta = gguf_capability_metadata(path)
        tool_use = cmeta.get("tool_use")
        context_length = cmeta.get("context_length")
    if tool_use is not None:
        entry["tool_use"] = tool_use
    if context_length is not None:
        entry["context_length"] = context_length
    if model_type == "embedding" and path.suffix.lower() == ".gguf":
        reranker = gguf_reranker_state(path)
        if reranker is not None:
            entry["reranker"] = reranker
    elif model_type == "embedding" and path.is_dir():
        reranker = hf_reranker_state(path)
        if reranker is not None:
            entry["reranker"] = reranker
    if model_type in _MEDIA_PART_TYPES and path.is_dir():
        part = hf_media_part(path)
        if part is not None:
            entry.setdefault("architecture", part.architecture)
            if part.part_of:
                entry["part_of"] = part.part_of
    # Atomic read-modify-write so a concurrent registry writer (GUI thread,
    # a parallel pull, sync_models_dir) can't clobber this entry.
    _mm.update_registry(lambda reg: reg.__setitem__(name, entry))
    models_folder.forget(_data_folder(), path)
    models_folder.note(_data_folder(), _model_files(path))


def _local_hf_folder(path: str) -> bool:
    """Whether *path* is a local directory: not a ``.gguf`` file name and not a
    UNC or device path, so no network share is touched."""
    from localm.pathsafe import is_unc_or_device_path
    if path.lower().endswith(".gguf") or is_unc_or_device_path(path):
        return False
    return Path(path).is_dir()


def _retype_stale_reranker(name: str, path: str) -> None:
    """Rewrite the stored entry *name*, a local Hugging Face folder stored as a
    reranker that no longer classifies as one, to the ``model_type`` and
    ``reranker`` fields a fresh registration of *path* produces: the detected
    type, with ``reranker`` False for an embedding model and absent otherwise.
    Stores nothing when the entry changed path or type meanwhile; a failed write
    is logged and retried by the next call."""
    detected = _detect_local_model_type(Path(path), is_gguf=False, is_hf=True)[0]

    def _store(reg: dict) -> None:
        stored = reg.get(name)
        if not (isinstance(stored, dict) and _entry_path(stored) == path
                and stored.get("model_type") == "embedding"
                and stored.get("reranker") is True):
            return
        stored["model_type"] = detected
        if detected == "embedding":
            stored["reranker"] = False
        else:
            stored.pop("reranker", None)

    try:
        _mm.update_registry(_store)
    except OSError as e:
        logger.debug("could not re-type the reranker entry %s: %s", name, e)


def entry_is_reranker(name: str, entry: dict) -> bool:
    """True when the registered model *name* is a reranker or classifier: an
    ``embedding``-type model whose GGUF header marks it so (see
    ``gguf_reranker_state``) or whose Hugging Face config declares a single-score
    sequence-classification head (see ``hf_reranker_state``).

    Reads the stored ``reranker`` flag. An entry registered before the flag
    existed has none, so the GGUF is classified once here and the answer is
    written back to the registry. A Hugging Face folder stored as a reranker is
    classified again on every call, and a False answer re-types the stored entry
    as a fresh registration of the folder would (see ``_retype_stale_reranker``).
    A file that cannot be read, or whose tensor list cannot be read in full,
    answers False and stores nothing, so the next call tries again."""
    if entry.get("model_type") != "embedding":
        return False
    flag = entry.get("reranker")
    path = _entry_path(entry)
    if isinstance(flag, bool):
        if not (flag and path is not None and _local_hf_folder(path)
                and hf_reranker_state(Path(path)) is False):
            return flag
        _retype_stale_reranker(name, path)
        return False
    elif path is None:
        return False
    elif Path(path).is_dir():
        flag = hf_reranker_state(Path(path))
    elif Path(path).is_file():
        flag = gguf_reranker_state(Path(path))
    else:
        return False
    if flag is None:
        return False

    def _store(reg: dict) -> None:
        stored = reg.get(name)
        if isinstance(stored, dict) and _entry_path(stored) == path:
            stored["reranker"] = flag

    try:
        _mm.update_registry(_store)
    except OSError as e:
        logger.debug("could not store the reranker flag for %s: %s", name, e)
    return flag




def _sanitize_name(base: str) -> str:
    """Reduce ``base`` to a registry-safe key.

    Strips anything that could turn a registry name into a filesystem path or a
    traversal sequence: only ``A-Za-z0-9._-`` survive, and any run of other
    characters (path separators, ``..`` sequences, spaces) collapses to a single
    hyphen. Leading/trailing hyphens are trimmed; an empty result falls back to
    ``"model"``. Consecutive dots (``..`` traversal) collapse to one and
    leading/trailing dots are trimmed, so the result is never ``.``/``..`` and
    cannot act as a relative path. This is the single sanitizer used for both
    auto-discovered names (sync_models_dir) and user-supplied ``-n`` names
    (add_local).
    """
    return _sanitized_or_empty(base) or "model"


def _sanitized_or_empty(base: str) -> str:
    """:func:`_sanitize_name` without its fallback: ``""`` when nothing usable is
    left of *base*."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base)
    base = re.sub(r"\.{2,}", ".", base)          # ..  ->  .  (no traversal)
    return base.strip("-.")




def _unique_registry_name(reg: dict, base: str) -> str:
    """Return a registry-safe name derived from ``base``, avoiding collisions."""
    base = _sanitize_name(base)
    if base not in reg:
        return base
    i = 2
    while f"{base}-{i}" in reg:
        i += 1
    return f"{base}-{i}"




def _media_retype(entry: dict, path: Path) -> Optional[str]:
    """The type the stored *entry* for *path* takes when a fresh registration of
    the same file gives a different media type, or None to leave it.

    Covers an ``embedding`` GGUF of a text-encoder architecture without pooling
    metadata (``text-encoder``), an ``unknown`` GGUF whose architecture names a
    non-chat role, and an ``unknown`` Hugging Face folder that is a pipeline
    part. An entry whose type the user set by hand (``type_user_set``) is left
    alone."""
    if entry.get("type_user_set"):
        return None
    mtype = entry.get("model_type")
    arch = entry.get("architecture")
    if path.suffix.lower() == ".gguf":
        if mtype == "embedding" and arch in GGUF_TEXT_ENCODER_ARCHITECTURES and path.is_file():
            # An unreadable header says nothing about pooling: leave the entry.
            meta = _gguf_metadata_probe(path)
            return "text-encoder" if meta and not gguf_embedding_signal(path, meta=meta) else None
        if mtype == "unknown":
            role = gguf_non_chat_model_type(arch)
            return role if role not in (None, "unknown") else None
        return None
    if mtype == "unknown" and path.is_dir():
        part = hf_media_part(path)
        return part.model_type if part is not None else None
    return None


def _fill_media_part(entry: dict, path: Path) -> None:
    """Record the config class as ``architecture`` and the model a pipeline part
    belongs to as ``part_of`` on the stored *entry* of a Hugging Face folder
    that is a pipeline part, when they are missing."""
    if entry.get("model_type") not in _MEDIA_PART_TYPES or not path.is_dir():
        return
    part = hf_media_part(path)
    if part is None:
        return
    if not entry.get("architecture"):
        entry["architecture"] = part.architecture
    if part.part_of and not entry.get("part_of"):
        entry["part_of"] = part.part_of


def _tag_companion_parts(reg: dict) -> None:
    """Set ``part_of`` on each text-encoder folder entry of *reg* whose hidden
    size matches the text-embedding width of a registered ACE-Step transformer
    folder (see ``media_parts.companion_part_of``)."""
    def _folder(entry) -> Optional[Path]:
        raw = _entry_path(entry)
        return Path(raw) if raw is not None and Path(raw).is_dir() else None

    widths = set()
    for entry in reg.values():
        if (isinstance(entry, dict) and entry.get("part_of") == ACE_STEP
                and entry.get("model_type") == "diffusion-unet"):
            folder = _folder(entry)
            width = text_embedding_width(folder) if folder is not None else None
            if width is not None:
                widths.add(width)
    if not widths:
        return
    for entry in reg.values():
        if (isinstance(entry, dict) and entry.get("model_type") == "text-encoder"
                and not entry.get("part_of")):
            folder = _folder(entry)
            part_of = companion_part_of(folder, frozenset(widths)) if folder is not None else None
            if part_of:
                entry["part_of"] = part_of


class ModelSyncResult(NamedTuple):
    """Outcome of :func:`sync_models_dir`."""

    added: int = 0          # new models discovered and registered
    flagged: int = 0        # entries newly marked missing (file gone)
    restored: int = 0       # entries whose file reappeared (flag cleared)
    pruned: int = 0         # entries deleted (only when autoprune is enabled)
    # entries backfilled with architecture/expert_count, bounded per call - see
    # sync_models_dir's _BACKFILL_CAP
    backfilled: int = 0
    # entries backfilled with a vision projector, bounded per call separately
    # from `backfilled` - see sync_models_dir's _MMPROJ_BACKFILL_CAP
    mmproj_backfilled: int = 0
    note: str = ""          # a warning to surface (e.g. autoprune guardrail tripped)
    retyped: int = 0        # entries re-typed to the type a fresh registration gives (tts, text encoder, pipeline part)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.flagged or self.restored or self.pruned
                    or self.backfilled or self.mmproj_backfilled or self.retyped)




def _backup_registry() -> Optional[Path]:
    """Snapshot the registry to ``registry.json.bak`` (one-step revert).

    Returns the backup path, or None if there was no registry file to copy.
    """
    if not REGISTRY_FILE.exists():
        return None
    backup = REGISTRY_FILE.with_name(REGISTRY_FILE.name + ".bak")
    try:
        shutil.copy2(REGISTRY_FILE, backup)
        return backup
    except OSError:
        return None


def _gguf_model_stem(path: Path) -> str:
    """The model name a GGUF registers under by default: its filename stem, with
    the ``-NNNNN-of-NNNNN`` suffix of a split set removed."""
    split = _SPLIT_GGUF_RE.match(path.name)
    if split and split_gguf_parts(path.name):
        return split.group("stem")
    return path.stem


def _import_max_depth() -> int:
    """The ``import_max_depth`` setting as an int >= 1; the default (3) when the
    stored value is not a number."""
    raw = localm_config.load_config().get("import_max_depth", 3)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        logger.warning("import_max_depth is %r, not a number; using 3", raw)
        return 3



# The marker a full-repo pull keeps in its folder until the folder is registered.
SNAPSHOT_CLAIM = ".localm-revision.json"


def _in_unfinished_pull(path: Path) -> bool:
    """True when *path* (a file or folder under the models folder) is, or lies in,
    a folder a full-repo pull has not finished: it still holds
    :data:`SNAPSHOT_CLAIM`, so its files may be missing or unverified."""
    root = _mm.MODELS_DIR
    for folder in (path, *path.parents):
        if folder == root:
            return False
        if (folder / SNAPSHOT_CLAIM).is_file():
            return True
    return False


def _put_back_replacements() -> None:
    """Put right what pulls that were killed while replacing files left in the models
    folder or in a model folder in it (:func:`placing.put_back`), unless a pull of
    these names is running. Never raises."""
    from .pull import PullInFlight
    for found in placing.unfinished(replacement_records()):
        try:
            with suppress(PullInFlight):
                _put_back_replacement(found)
        except OSError as e:
            logger.warning("could not check the replacement noted in %s: %s", found.record, e)


def _put_back_replacement(found: placing.Unfinished) -> bool:
    """:func:`placing.put_back` for what *found* places, under the locks of a pull of it.
    Raises PullInFlight when one is held."""
    from .pull import _part_lock, _snapshot_dest_lock
    if found.folder is None:
        return False
    with ExitStack() as locks:
        if found.folder:
            locks.enter_context(_snapshot_dest_lock(found.folder))
        else:
            for name in found.names:
                locks.enter_context(_part_lock(name))
        return placing.put_back(_mm.MODELS_DIR, replacement_records(), found.folder, found.names)


def _removal_refused(target: Path) -> Optional[str]:
    """Why the model *target*, a file or folder in the models folder, must not be deleted
    now, or None: what an interrupted pull was replacing there is put right first."""
    from .pull import _NOT_PUT_BACK, PullInFlight
    found = placing.unfinished(replacement_records())
    if any(u.folder is None for u in found):
        return _NOT_PUT_BACK
    parts = split_gguf_parts(target.name) or [target.name]
    for u in placing.matching(found, "", parts) + placing.matching(found, target.name):
        if target.parent != _mm.MODELS_DIR.resolve() or u.folder and not target.is_dir():
            continue
        try:
            if not _put_back_replacement(u):
                return _NOT_PUT_BACK
        except PullInFlight as e:
            return str(e)
    return None


def _being_replaced(path: Path) -> bool:
    """True when a pull is replacing the file *path* (or a file in the model folder
    *path*), or was stopped while it did and that could not be put right yet. Its name
    may be without a file for now."""
    here = os.path.normcase(str(path.parent.resolve() / path.name))
    return any(here in (p, os.path.dirname(p)) for p in placing.being_replaced(
        _mm.MODELS_DIR.resolve(), replacement_records()))


def sync_models_dir(prune: Optional[bool] = None, *,
                     backfill_mmproj: bool = True) -> ModelSyncResult:
    """Reconcile the registry with the models directory.

    Scans ``MODELS_DIR``, and the folders localm shares (``_scan_roots``), for models that
    aren't registered yet and were not taken off the list - GGUF files
    (split GGUFs are registered by their first part) and HuggingFace model
    directories (``config.json`` plus weights or a tokenizer) - and registers
    them. The scan descends ``import_max_depth`` folder levels (at least two),
    skips folders whose name starts with a dot, and treats a HuggingFace model
    directory as one model without looking inside it. A GGUF whose mtime is too
    fresh (may still be mid-copy) is skipped for this call and picked up on a
    later one, once it has been quiet for a bit - see ``_gguf_recently_written``.
    A folder a full-repo pull has not finished (``_in_unfinished_pull``) is left to
    that pull.

    Registry entries whose file has gone missing are, by default, **flagged**
    (``"missing": true``) rather than deleted, so a temporarily-unavailable model
    (moved file, unplugged drive, sync hiccup) is not silently forgotten. When a
    flagged file reappears, the flag is cleared. Deletion happens only when
    pruning is enabled - via ``prune=True`` or the ``autoprune_missing_models``
    config setting - and even then only for files under ``MODELS_DIR`` (external
    models are flagged, never deleted). Runs without prompting; safe to call on
    every launch.

    *backfill_mmproj*, default True: also look up (and, if found, fetch) a
    missing vision-projector file for a few already-registered entries per
    call - network-touching, bounded by ``_MMPROJ_BACKFILL_CAP``. Pass False
    to skip that part and its ``note`` entirely, doing only the local,
    no-network reconciliation above.
    """
    if prune is None:
        prune = bool(localm_config.load_config().get("autoprune_missing_models", False))
    prune = prune and not models_folder.not_connected(_data_folder())

    _mm.ensure_dirs()
    _put_back_replacements()
    reg = _mm.load_registry()

    known: set[str] = set()
    for entry in reg.values():
        p = _entry_path(entry)   # skip malformed entries; never crash the sync
        if p is None:
            continue
        try:
            known.add(str(Path(p).resolve()))
        except OSError:
            continue

    known |= models_folder.off_paths(_data_folder())
    before = set(reg)
    added = 0
    for root, left_out in _scan_roots():
        if not root.is_dir():
            continue
        # At least two levels, so HF dirs directly under the models folder are
        # always found.
        gguf_first_parts, hf_dirs = _find_model_units(
            root, max_depth=max(2, _import_max_depth()), skip_hidden=True,
            skip_dirs=known | left_out)

        for child in hf_dirs:
            try:
                resolved = str(child.resolve())
                if resolved in known or _in_unfinished_pull(child) or _being_replaced(child):
                    continue
                mtype, _gmeta = _detect_local_model_type(child, is_gguf=False, is_hf=True)
                _mm._register(_unique_registry_name(reg, child.name), child,
                              model_type=mtype)
                reg = _mm.load_registry()
                known.add(resolved)
                added += 1
            except OSError:
                continue

        for child in gguf_first_parts:
            try:
                resolved = str(child.resolve())
                if resolved in known or _in_unfinished_pull(child) or _being_replaced(child):
                    continue
                # Skip a file that is not actually a GGUF (foreign file renamed
                # .gguf, an empty/partial copy): registering it would pollute the
                # model list and could crash a later load. Note it so a
                # genuinely-broken file is not silently invisible.
                unusable = gguf_unusable_reason(child)
                if unusable is not None:
                    logger.debug("skipping %s: %s", child.name, unusable)
                    continue
                if not _has_gguf_magic(child):
                    logger.debug("skipping %s: not a GGUF (bad/missing magic)",
                                 child.name)
                    continue
                # A file can clear the magic+size floor above while still being
                # actively copied - that floor only needs about 1KiB to have
                # landed. Defer registration until its mtime has been quiet for
                # a bit; the next sync_models_dir call (every launch / `models
                # list`) picks it up once the copy has actually finished.
                if _gguf_recently_written(child):
                    logger.debug(
                        "skipping %s: modified within the last few seconds, "
                        "may still be mid-copy (will retry on the next sync)",
                        child.name)
                    continue
                mtype, gmeta = _detect_local_model_type(child, is_gguf=True, is_hf=False)
                _mm._register(_unique_registry_name(reg, _gguf_model_stem(child)), child,
                              model_type=mtype, architecture=gmeta.get("architecture"),
                              expert_count=gmeta.get("expert_count"))
                reg = _mm.load_registry()
                known.add(resolved)
                added += 1
            except OSError:
                continue

    if added:
        from .found_scan import mark
        mark(set(_mm.load_registry()) - before)

    # Reconcile missing / restored / pruned against the (possibly grown) registry.
    # The whole load-reconcile-save cycle runs inside a single update_registry()
    # call so it is atomic and cross-process-locked, like every other write path
    # in this file (_register() above, add_local, remove_model, alias, ...):
    # this loop does real per-entry filesystem stat calls (path.exists()), which
    # take actual wall-clock time, and a concurrent update_registry() write (a
    # `pull`/`rm`/`alias` in another thread or process) landing during that scan
    # must not be silently discarded by a blind save_registry() overwrite at the
    # end - which is exactly what a load-once/mutate/save-once shape allows.
    models_root = _mm.MODELS_DIR.resolve()

    def _under_models_dir(p: Path) -> bool:
        # Same predicate as everywhere else, with the root hoisted out of the
        # per-entry loop below (see is_owned_model_path), so there is one
        # definition rather than several that can disagree.
        return is_owned_model_path(p, models_root)

    flagged = restored = pruned = 0
    backfilled = 0
    header_reads = 0
    retyped = 0
    cap_backfilled = 0
    mmproj_wanted: list[tuple[str, dict, Path]] = []    # (name, entry, path)
    note = ""
    backed_up = False
    # Architecture/expert_count backfill: an entry registered before those
    # fields existed carries neither. Opportunistic, bounded and
    # self-correcting, and capped per sync call rather than "every missing
    # entry, every launch" - this scan would otherwise be unbounded, and a user
    # with many pre-existing models would pay the per-file metadata read for all
    # of them on the first post-upgrade launch (see gguf_registry_metadata's
    # docstring for that cost). A handful per call makes steady progress across
    # a few ordinary restarts instead.
    _BACKFILL_CAP = 5
    # Same shape and the same reasoning as _BACKFILL_CAP, for the routing
    # capabilities (tool_use / context_length). A separate budget so neither
    # set of keys can starve the other.
    _CAPABILITY_BACKFILL_CAP = 5
    # mmproj backfill: SAME shape (bounded, opportunistic, self-correcting
    # across ordinary restarts) but a much more expensive unit of work - an HF
    # repo listing plus, when found, a real file download, not a local read -
    # so it gets its OWN, smaller budget rather than sharing _BACKFILL_CAP.
    # Sharing one counter would let a run of architecture-only entries starve
    # the vision-projector backfill's budget, or vice versa: a handful of slow
    # network fetches would stall the cheap local metadata reads for the rest of
    # the call.
    _MMPROJ_BACKFILL_CAP = 3
    net_blocked_mmproj = []   # entry names skipped this call by net_mode=off

    def _reconcile(reg: dict) -> None:
        nonlocal flagged, restored, pruned, note, backed_up, backfilled, retyped
        nonlocal cap_backfilled, header_reads

        # Managed models = those whose file lives under the models folder.
        managed = [
            name
            for name, entry in reg.items()
            if _entry_path(entry) is not None
            and _under_models_dir(Path(_entry_path(entry)))
        ]
        managed_missing = [n for n in managed if not Path(_entry_path(reg[n])).exists()]

        # Guardrail: if pruning would delete *every* managed model at once, the
        # folder is almost certainly unavailable (unmounted drive, wrong path)
        # rather than the user having deleted everything - refuse to prune and
        # flag instead.
        suspicious = prune and len(managed) >= 2 and len(managed_missing) == len(managed)

        for name in list(reg.keys()):
            entry = reg[name]
            # Skip a malformed / non-dict entry: it has no valid path to
            # reconcile, and (crucially) `entry` may not be a dict, so
            # entry.get/pop below would raise. It stays in the registry and is
            # shown 'corrupt' by list_models.
            path_str = _entry_path(entry)
            if path_str is None:
                continue
            path = Path(path_str)

            if path.exists():
                # The model file is back - clear the missing flag.
                if entry.pop("missing", None):
                    restored += 1
                # Opportunistic architecture/expert_count backfill (see
                # _BACKFILL_CAP above) - only a GGUF file (the format this
                # metadata comes from), only when BOTH keys are genuinely
                # absent (an entry with either key, even a stored 0/false, was
                # already resolved and must never be re-read or overwritten),
                # and only up to the per-call cap. A header that was read and
                # names no architecture leaves both keys absent and stores
                # "no_architecture", the file's placing.stamp; while that stamp
                # holds the file is not read again and takes nothing of the cap.
                if (header_reads < _BACKFILL_CAP and path.suffix.lower() == ".gguf"
                        and "architecture" not in entry and "expert_count" not in entry):
                    stamp = list(placing.stamp(path) or ())
                    if entry.get("no_architecture") != stamp:
                        header_reads += 1
                        meta = _gguf_metadata_probe(path)
                        gmeta = gguf_registry_metadata(path, meta=meta)
                        if gmeta["architecture"] is not None:
                            entry["architecture"] = gmeta["architecture"]
                            entry["expert_count"] = gmeta["expert_count"]
                            entry.pop("no_architecture", None)
                            backfilled += 1
                        elif meta:
                            entry["no_architecture"] = stamp
                # An 'llm' entry whose GGUF declares a text-to-speech
                # architecture takes the type a fresh registration of it gets.
                if (entry.get("model_type") == "llm" and path.suffix.lower() == ".gguf"
                        and gguf_non_chat_model_type(entry.get("architecture")) == "tts"):
                    entry["model_type"] = "tts"
                    retyped += 1
                new_type = _media_retype(entry, path)
                if new_type is not None:
                    entry["model_type"] = new_type
                    retyped += 1
                _fill_media_part(entry, path)
                # Routing-capability backfill (tool_use / context_length), on
                # the same bounded, opportunistic, self-correcting shape. Its
                # OWN counter and cap rather than sharing _BACKFILL_CAP: the two
                # sets of keys were added at different times, so a registry full
                # of entries that already carry architecture but not these would
                # never reach this block if the architecture branch owned the
                # budget, and vice versa.
                if (cap_backfilled < _CAPABILITY_BACKFILL_CAP
                        and path.suffix.lower() == ".gguf"
                        and "tool_use" not in entry
                        and "context_length" not in entry):
                    cmeta = gguf_capability_metadata(path)
                    if cmeta.get("tool_use") is not None:
                        entry["tool_use"] = cmeta["tool_use"]
                    if cmeta.get("context_length") is not None:
                        entry["context_length"] = cmeta["context_length"]
                    cap_backfilled += 1
                # mmproj backfill (see _MMPROJ_BACKFILL_CAP above): an
                # already-registered LLM pulled from an hf: source, with no
                # mmproj recorded, gets the same same-repo auto-attach a fresh
                # pull does, retroactively, using the source this entry already
                # carries. Cheap candidacy check first (mmproj_backfill_candidate,
                # no I/O) so the cap is spent only on entries that could
                # possibly qualify.
                if backfill_mmproj and len(mmproj_wanted) < _MMPROJ_BACKFILL_CAP:
                    from localm.model_manager.pull import mmproj_backfill_candidate
                    if mmproj_backfill_candidate(entry, path):
                        from localm.netpolicy import (
                            downloads_allowed_when_off, network_mode)
                        if network_mode() == "off" and not downloads_allowed_when_off():
                            # Recorded for the caller to surface via `note`,
                            # not printed: sync_models_dir runs silently on
                            # every launch (see its own docstring), and the
                            # chat-time surface is vision_input_guidance, which
                            # names net_mode when the user tries to use the
                            # feature and finds it still missing. Not counted
                            # against the cap: it costs no network round-trip.
                            net_blocked_mmproj.append(name)
                        else:
                            mmproj_wanted.append((name, dict(entry), path))
                continue

            # File is gone.
            if _being_replaced(path) or path.exists():
                continue
            if prune and not suspicious and _under_models_dir(path):
                if not backed_up:
                    # Snapshot the registry before the first deletion so the
                    # sync can be reverted one step if it goes wrong.
                    _mm._backup_registry()
                    backed_up = True
                _pop_model_entry(reg, name)
                pruned += 1
            elif not entry.get("missing"):
                entry["missing"] = True
                flagged += 1

        _tag_companion_parts(reg)

        if suspicious:
            note = (
                f"Skipped autoprune: all {len(managed)} models under the models "
                "folder appear missing - is the folder/drive available? Left "
                "them flagged rather than deleting the registry."
            )

    _mm.update_registry(_reconcile)
    mmproj_backfilled = sum(_backfill_projector(*wanted) for wanted in mmproj_wanted)

    if net_blocked_mmproj:
        # Precise per constraint: which model(s), that the projector is
        # missing, and that net_mode is why - never collapsed with "no
        # projector found", which is a different, silent outcome; see
        # _hf_repo_files/_maybe_fetch_repo_mmproj's own distinction between
        # "could not look" and "looked and found nothing".
        from localm.config import net_off_refusal
        blocked_note = (
            f"{len(net_blocked_mmproj)} model(s) may be missing a vision "
            f"projector ({', '.join(net_blocked_mmproj)}). "
            f"{net_off_refusal('localm did not check')} Or pull the projector "
            "explicitly with --mmproj."
        )
        note = f"{note} {blocked_note}".strip() if note else blocked_note

    listed = [Path(p) for e in _mm.load_registry().values() if (p := _entry_path(e))]
    models_folder.note(_data_folder(), [f for p in listed if p.exists() for f in _model_files(p)])
    from rich.markup import escape
    away = escape(models_folder.not_connected_text(_data_folder()))
    rest = [f"Left from removing a model: {escape(str(p))}"
            for p in _mm.MODELS_DIR.glob(".????????.rm")]
    note = " ".join(filter(None, [away, *rest, note]))

    return ModelSyncResult(
        added=added, flagged=flagged, restored=restored, pruned=pruned,
        backfilled=backfilled, mmproj_backfilled=mmproj_backfilled, note=note,
        retyped=retyped
    )




def _backfill_projector(name: str, entry: dict, path: Path) -> bool:
    """Fetch the projector *entry* (registered as *name*, its file *path*) lacks
    and record it, also on the copies made of that file that have none. True only when
    one was attached. Runs without the registry lock; the registry is updated only once
    the file is there."""
    from localm.model_manager.pull import backfill_mmproj_for_entry, repo_folder_dir
    found = backfill_mmproj_for_entry(entry, path)
    if found is None:
        return False
    # Re-verified where the HF-repo-derived path is written into the registry:
    # resolve-then-compare, as in is_owned_model_path.
    resolved = found.resolve()
    repo_id = str(entry.get("source", ""))[len("hf:"):]
    if resolved.parent not in (path.resolve().parent,
                               repo_folder_dir(_mm.MODELS_DIR, repo_id, "").resolve()):
        return False
    attached = False

    def _attach(reg: dict) -> None:
        nonlocal attached
        current = reg.get(name)
        if (isinstance(current, dict) and current.get("path") == entry.get("path")
                and not current.get("mmproj")):
            current["mmproj"] = str(resolved)
            attached = True
            made_from = str(logical_model_path(path))
            for copy in reg.values():
                if (isinstance(copy, dict) and copy.get("copy_of") == made_from
                        and not copy.get("mmproj")
                        and copy.get("model_type") in _PROJECTOR_TYPES):
                    copy["mmproj"] = str(resolved)
    _mm.update_registry(_attach)
    return attached


def _same_volume(a: Path, b: Path) -> bool:
    """True when *a* and *b* live on the same volume, so a move between them is a
    rename rather than a copy+delete. ``st_dev`` is the device id on POSIX and the
    volume serial on Windows, so this is correct for junctions, mount points and
    UNC paths, unlike comparing drive letters.

    Fails SAFE: if the volume cannot be read, return False so the caller keeps its
    full free-space check. A wrong "same volume" would skip a check that is real
    and let a cross-volume move fill the disk; a wrong "different volume" only
    asks for space we may not need.
    """
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def _space_needed(sources_on: Path, action: str, total: int) -> int:
    """Bytes that must be free in MODELS_DIR to perform *action*.

    A same-volume move is an os.rename (shutil.move's fast path): it needs about
    0 extra bytes, so demanding the whole model size would refuse
    `localm add --on-duplicate move` whenever free < model size. A copy, or a
    cross-volume move (copy+delete under the hood), really does need the bytes.
    """
    if action == "move" and _same_volume(sources_on, _mm.MODELS_DIR):
        return 0
    return total


class StoredModel(NamedTuple):
    """Where :func:`_store_with_projector` put a model.

    ``path`` is the primary file or directory to register (the first part, for
    a split GGUF). ``mmproj`` is the vision projector to record on that
    registry entry, at its new location, or None when there is none to record
    - including when a file travelled attached to *path* but
    :func:`gguf_is_mmproj` disagreed it is really a projector, in which case
    ``attached_dest`` still names where that file actually landed.
    ``attached_dest`` is the placed path of the file ``find_sibling_mmproj``
    attached to *path*, independent of ``gguf_is_mmproj``, or None when
    nothing was attached - the answer a caller tracking every transferred
    file's real location needs, as opposed to ``mmproj``'s narrower "is this
    fit to record as the vision projector" question.
    """
    path: Path
    mmproj: Optional[Path]
    attached_dest: Optional[Path] = None


@dataclass(frozen=True)
class _ProjectorTransfer:
    """One mmproj file travelling with a model: ``mode`` is ``"copy"`` or
    ``"move"``, ``shared_with`` names the other models in the source folder
    that may also use it (non-empty only when a move was downgraded to a copy)."""
    src: Path
    mode: str
    shared_with: tuple = ()


# Shortest leading name token that counts as evidence a projector is named for
# a DIFFERENT model in the same folder.
_MIN_SIBLING_TOKEN_LEN = 3


def _name_token(stem: str) -> str:
    """Leading lower-case token of a GGUF file stem, e.g. ``"gemma"`` for
    ``"gemma-3-4b-it-Q4_K_M"``. Empty for a stem that starts with ``mmproj``."""
    return stem.lower().replace("mmproj", "").split("-")[0].split(".")[0]


def _projector_relation(model: Path, proj: Path, others: list[Path], width) -> Optional[bool]:
    """Whether the mmproj file *proj* can be *model*'s vision projector.

    Returns False when it cannot: both embedding widths are known and differ,
    or *proj*'s name carries the leading token of a model in *others*, not
    *model*'s own, and that other model's width does not rule it out. Returns
    True when it plausibly is: the widths are known and equal, or its name
    carries *model*'s leading token. Returns None when neither applies.
    *model* and every path in *others* are first split parts; *width* maps a
    path to its :func:`gguf_n_embd` value.
    """
    model_width, proj_width = width(model), width(proj)
    if model_width and proj_width and model_width != proj_width:
        return False
    name = proj.name.lower()
    token = _name_token(model.stem)
    own = bool(token) and token in name
    if not own:
        for other in others:
            other_token = _name_token(other.stem)
            if len(other_token) < _MIN_SIBLING_TOKEN_LEN or other_token not in name:
                continue
            other_width = width(other)
            if not (other_width and proj_width and other_width != proj_width):
                return False
    if own or (model_width and proj_width):
        return True
    return None


def _plan_projectors(path: Path, parts: list[str], action: str,
                     attached_only: bool) -> tuple:
    """The mmproj files that travel with the GGUF model *path* (whose split
    parts are *parts*, all in ``path.parent``) on a copy or move into
    MODELS_DIR, and the one the attach policy picks for it.

    Returns ``(transfers, attached)``: a list of :class:`_ProjectorTransfer`
    and ``find_sibling_mmproj(path)`` evaluated in the SOURCE folder (None when
    it picks nothing). The attached projector always travels.

    With *attached_only*, nothing else travels. Otherwise every mmproj file in
    the folder whose :func:`_projector_relation` to the model is not False
    travels too, unless *path* is itself mmproj-named or already lives in
    MODELS_DIR. For a ``"move"``, a travelling projector that another model in
    the folder could also use (its relation to that model is not False) is
    copied instead, and that model is named in ``shared_with``.
    """
    attached = find_sibling_mmproj(path)
    transfers: list[_ProjectorTransfer] = []
    if attached is not None:
        transfers.append(_ProjectorTransfer(attached, action))
    folder = path.parent
    if (attached_only or "mmproj" in path.name.lower()
            or folder.resolve() == _mm.MODELS_DIR.resolve()):
        return transfers, attached

    own = set(parts)
    projectors: list[Path] = []
    models: dict = {}
    for f in sorted(folder.glob("*.gguf")):
        if f.name in own:
            continue
        if "mmproj" in f.name.lower():
            projectors.append(f)
        else:
            first = first_split_part(f.name)
            models.setdefault(first, folder / first)
    model = folder / parts[0]
    others = list(models.values())

    widths: dict = {}

    def width(p: Path) -> Optional[int]:
        if p not in widths:
            widths[p] = gguf_n_embd(p)
        return widths[p]

    for proj in projectors:
        if proj == attached:
            if action == "move":
                shared = _projector_sharers(proj, model, others, width)
                if shared:
                    transfers[0] = _ProjectorTransfer(attached, "copy", shared)
            continue
        if _projector_relation(model, proj, others, width) is False:
            logger.debug("_store_into_models_dir: %s is not %s's projector, "
                         "leaving it in place", proj.name, path.name)
            continue
        shared = _projector_sharers(proj, model, others, width) if action == "move" else ()
        transfers.append(_ProjectorTransfer(proj, "copy" if shared else action, shared))
    return transfers, attached


def _projector_sharers(proj: Path, model: Path, others: list[Path], width) -> tuple:
    """Names of the models in *others* that *proj* could also belong to
    (:func:`_projector_relation` is not False), each judged against every
    other model in the folder including *model*."""
    everyone = [model, *others]
    return tuple(
        other.name for other in others
        if _projector_relation(other, proj, [m for m in everyone if m != other], width)
        is not False
    )


# Highest ``-<n>`` suffix _projector_dest tries before giving up.
_MAX_PROJECTOR_NAME_SUFFIX = 999


def _projector_dest(src: Path, taken: set) -> tuple:
    """Where the mmproj file *src* goes in MODELS_DIR: its own name, or when a
    different file already holds that, the first free ``<src stem>-<n>.gguf``
    for n from 2. Names in *taken* (lower-cased) are treated as occupied. A
    file counts as identical when its size and sha256 match *src*'s.

    Returns ``(dest, reuse)``; ``reuse`` is True when *dest* already holds a
    byte-identical copy, so nothing needs transferring. Raises RuntimeError
    when every name up to ``-<_MAX_PROJECTOR_NAME_SUFFIX>`` holds a different
    file.
    """
    purpose = "to compare it with the file already in the models folder"
    try:
        src_size: Optional[int] = src.stat().st_size
    except OSError:
        src_size = None
    src_digest: Optional[str] = None
    for n in range(1, _MAX_PROJECTOR_NAME_SUFFIX + 1):
        name = src.name if n == 1 else f"{src.stem}-{n}{src.suffix}"
        if name.lower() in taken:
            continue
        dest = _mm.MODELS_DIR / name
        if not dest.exists() or dest.resolve() == src.resolve():
            return dest, False
        try:
            same_size = src_size is not None and dest.stat().st_size == src_size
        except OSError:
            same_size = False
        if same_size:
            if src_digest is None:
                src_digest = _verify_digest(src, purpose=purpose)
            if _verify_digest(dest, purpose=purpose) == src_digest:
                return dest, True
    raise RuntimeError(f"Cannot store {src.name}: every name for it in "
                       f"{_mm.MODELS_DIR} is taken by a different file")


def _repoint_references(moved: dict) -> None:
    """Point every registry entry whose ``path`` or ``mmproj`` resolves to a file
    or folder that was brought into the models folder at its new location, in one
    atomic registry update. An entry that loses its place this way keeps every
    other key.

    *moved* maps an old resolved path to the new resolved path. Prints the names
    of the entries it changed."""
    from rich.markup import escape

    paths: list[str] = []
    projectors: list[str] = []

    def _repoint(reg: dict) -> None:
        paths.clear()
        projectors.clear()
        for entry_name, entry in reg.items():
            if not isinstance(entry, dict):
                continue
            for field, changed in (("path", paths), ("mmproj", projectors)):
                value = _entry_path(entry, field)
                if value is None:
                    continue
                try:
                    new = next((n for old, n in moved.items() if _reaches(Path(value), old)),
                               None)
                except OSError:
                    continue
                if new is not None and value != new:
                    entry[field] = new
                    changed.append(entry_name)

    _mm.update_registry(_repoint)
    # entry names: not restricted to a safe charset.
    for changed, what in ((paths, "path"), (projectors, "projector path")):
        if changed:
            names = ", ".join(escape(n) for n in dict.fromkeys(changed))
            console.print(f"[dim]Updated the {what} recorded for {names}.[/dim]")


def _remove_partial(dest: Path) -> str:
    """Remove *dest*, a file or directory a failed transfer left behind. Returns
    ``""`` when it is gone, else a sentence saying it could not be removed (also
    logged)."""
    what = "folder" if dest.is_dir() else "file"
    try:
        if dest.is_dir():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    except FileNotFoundError:
        return ""
    except OSError as e:
        logger.warning("could not remove the partial %s %s: %s", what, dest, e)
        return f" The partial {what} {dest} could not be removed ({e}); delete it by hand."
    return ""


def _verify_dir_copy(src: Path, dest: Path,
                     left_out: "Callable[[str], bool]" = lambda rel: False) -> Optional[str]:
    """Compare the file tree under *src*, without the files *left_out* names, with the
    copy under *dest*: the same relative paths, the same sizes and the same SHA-256 per
    file. None when they match, else a sentence naming the first difference."""
    src_files = sorted(f.relative_to(src) for f in src.rglob("*") if f.is_file()
                       and not left_out(f.relative_to(src).as_posix()))
    dest_files = sorted(f.relative_to(dest) for f in dest.rglob("*") if f.is_file())
    if src_files != dest_files:
        missing = sorted(set(src_files) - set(dest_files))
        extra = sorted(set(dest_files) - set(src_files))
        return f"the copy's file list differs (missing {missing[:3]}, unexpected {extra[:3]})"
    for rel in src_files:
        if (src / rel).stat().st_size != (dest / rel).stat().st_size:
            return f"{rel} has a different size after the copy"
    for rel in src_files:
        a = _verify_digest(src / rel, purpose="to compare it with the copy")
        b = _verify_digest(dest / rel, purpose="to confirm the copy")
        if a != b:
            return f"sha256 mismatch for {rel} after the copy"
    return None


_TRANSFER_TEMP_RE = re.compile(
    re.escape(TRANSFER_TEMP_PREFIX) + r".+\.(?P<pid>\d+)\.[0-9a-f]{8}")
_RENAME_ATTEMPTS = 5
_RENAME_RETRY_SECONDS = 0.25


def _remove_stale_transfer_folders() -> None:
    """Remove the temporary folders and files (``TRANSFER_TEMP_PREFIX`` names
    directly under ``MODELS_DIR``) that an import left behind when its process
    ended before finishing. One whose process is alive, or that a registry entry
    names, is left alone. Never raises."""
    from localm.instances import pid_alive
    from rich.markup import escape

    try:
        candidates = [d for d in _mm.MODELS_DIR.iterdir()
                      if (d.is_dir() or d.is_file()) and not d.is_symlink()
                      and (m := _TRANSFER_TEMP_RE.fullmatch(d.name)) is not None
                      and not pid_alive(int(m.group("pid")))]
    except (OSError, OverflowError) as e:
        logger.debug("_remove_stale_transfer_folders: cannot list %s: %s", _mm.MODELS_DIR, e)
        return
    if not candidates:
        return
    known: set[str] = set()
    for entry in _mm.load_registry().values():
        value = _entry_path(entry)
        if value is None:
            continue
        try:
            known.add(os.path.normcase(str(Path(value).resolve())))
        except OSError:
            continue
    for folder in candidates:
        try:
            if os.path.normcase(str(folder.resolve())) in known:
                continue
        except OSError:
            continue
        what = "folder" if folder.is_dir() else "file"
        if not _remove_partial(folder):
            console.print(f"[dim]Removed a half-copied {what} an interrupted import left "
                          f"behind: {escape(folder.name)}[/dim]")


def _rename_into_place(temp: Path, dest: Path, action: str, source: Path) -> Optional[str]:
    """Rename the finished *temp* folder to *dest*, which must still not exist.
    Returns None when done, else a sentence saying why not. A *dest* that appeared
    in the meantime is never replaced or removed. Retries a few times when the
    rename is refused while *dest* is still free (Windows refuses to rename a
    folder whose files a scanner has open)."""
    last: Optional[OSError] = None
    for attempt in range(_RENAME_ATTEMPTS):
        if dest.exists():
            break
        try:
            placing.put_new(temp, dest)
            return None
        except PermissionError as e:
            last = e
            if dest.exists() or attempt == _RENAME_ATTEMPTS - 1:
                break
            time.sleep(_RENAME_RETRY_SECONDS)
        except OSError as e:
            last = e
            break
    if dest.exists():
        return (f"Cannot {action} {source}: {dest} already exists (another import "
                f"created it first). Nothing was replaced and {source} is untouched.")
    return f"Cannot {action} {source} into {_mm.MODELS_DIR}: {last}."


class _Placed(NamedTuple):
    """One file or folder an add brought into the models folder, or found there.

    ``how`` is ``"link"`` (a second name for the same file, made by this add),
    ``"rename"``, ``"copy"``, or ``"present"`` (the file was there before).
    ``removes_source`` is True when finishing a move has to delete ``src``.
    ``unit`` is the model the file belongs to, as its path in the models folder.
    ``stamp`` identifies what this add put at ``dest``."""
    src: Path
    dest: Path
    how: str
    removes_source: bool
    unit: Path
    stamp: "tuple | None"


def replacement_records() -> Path:
    """Where :func:`placing.place_files` keeps its records."""
    return models_folder.data_folder(_mm.MODELS_DIR) / "locks" / "replacing"


class _Placement:
    """What one add or import brings into the models folder, until it is settled.

    :meth:`place_file` and :meth:`place_dir` put a file or folder at its
    destination without taking anything away from the source while that can be
    avoided: a move inside one volume makes a second name (a hard link) for the
    file and the old name is removed only when the move is finished. Where links
    do not work the file is renamed, and a move to another volume copies it. A
    copy is written under a ``TRANSFER_TEMP_PREFIX`` name, hashed against the
    source and only then renamed, so a half-written file never has a model's name.

    A file that is already at its destination is used when it is the same file or
    has the same content, and is never counted as placed: an undo leaves it, and
    only a second name of the same file is taken away from the source. Every name
    is locked (the pull lock of that file name) from the moment it is looked at
    until the placement is settled, so two adds, or an add and a pull, of one name
    do not see each other's unfinished work.

    A name is deleted only through :func:`placing.drop_name`, which proves first that the
    file is kept.

    :meth:`repoint` makes registry entries that named a moved file name its new
    place. :meth:`commit` finishes the moves and :meth:`rollback` puts everything
    back; :meth:`settle` does one or the other per model, by what the registry
    records: a model that is registered at its new place is kept, any other is put
    back where it was (a copy is removed). Put the settle call in a ``finally``,
    so an interrupt or an error settles too."""

    def __init__(self) -> None:
        self._placed: list[_Placed] = []
        self._moved: dict = {}
        self._locks = ExitStack()
        self._locked: set = set()
        self._held: dict = {}

    def lock(self, name: str) -> None:
        """Lock the file name *name* in the models folder until this placement is
        settled. Raises RuntimeError when another add or pull holds it."""
        from .pull import PullInFlight, _holds_part_lock, _part_lock
        _refuse_reserved(name)
        if name.casefold() in self._locked or _holds_part_lock(name):
            return
        try:
            self._locks.enter_context(_part_lock(name))
        except PullInFlight as e:
            raise RuntimeError(f"Cannot bring in {name}: another localm is downloading or "
                               f"importing a file of that name. {e}") from e
        self._locked.add(name.casefold())

    def held(self, src: Path, dest: Path) -> Optional[str]:
        """What is at *dest* for the file *src*: None (nothing), ``"here"`` (the same
        name in the same folder), ``"link"`` (a second name of the same file),
        ``"same"`` (a byte-identical file), else ``"other"``."""
        key = (str(src), str(dest))
        if not os.path.lexists(dest):
            self._held.pop(key, None)
            return None
        if key not in self._held:
            self._held[key] = _what_is_at(src, dest)
        return self._held[key]

    def place_file(self, src: Path, dest: Path, mode: str, unit: Path,
                   follow: bool = False) -> None:
        """Bring the file *src* to *dest* (*mode* ``"copy"`` or ``"move"``).
        *follow* makes :meth:`repoint` follow a copy too; a move is always
        followed. Raises RuntimeError, with nothing changed, when it cannot."""
        self.lock(dest.name)
        old = src.resolve()
        state = self.held(src, dest)
        if state in ("here", "other"):
            raise RuntimeError(f"Cannot {mode}: {dest} already exists")
        if state is not None:
            how, removes = "present", mode == "move" and state == "link"
        else:
            how = self._transfer(src, dest, mode)
            removes = mode == "move" and how != "rename"
        if mode == "move" or follow:
            self._moved[old] = str(dest.resolve())
        self._placed.append(_Placed(src, dest, how, removes, unit, placing.stamp(dest)))

    def _transfer(self, src: Path, dest: Path, mode: str) -> str:
        if mode == "move":
            if not src.is_symlink():
                try:
                    placing.second_name(src, dest)
                    return "link"
                except FileExistsError:
                    raise RuntimeError(f"Cannot move: {dest} already exists") from None
                except OSError as e:
                    logger.debug("cannot link %s to %s (%s); renaming it", src, dest, e)
            try:
                placing.put_new(src, dest)
                return "rename"
            except FileExistsError:
                raise RuntimeError(f"Cannot move: {dest} already exists") from None
            except OSError as e:
                logger.debug("cannot rename %s to %s (%s); copying it", src, dest, e)
        _copy_verified(src, dest, mode)
        return "copy"

    def place_dir(self, src: Path, dest: Path, action: str, follow: bool = False) -> None:
        """Bring the directory *src* to *dest*; see :func:`_transfer_model_dir`."""
        _refuse_reserved(dest.name)
        old = src.resolve()
        renamed = _transfer_model_dir(src, dest, action)
        if action == "move" or follow:
            self._moved[old] = str(dest.resolve())
        self._placed.append(_Placed(src, dest, "rename" if renamed else "copy",
                                    action == "move" and not renamed, dest, placing.stamp(dest)))

    def repoint(self) -> None:
        """Point the registry entries that named a moved file or folder at its new
        place. Raises when the registry cannot be updated."""
        if self._moved:
            _repoint_references(self._moved)

    def _take(self, keep: "Callable[[_Placed], bool]") -> "tuple[list, list]":
        kept = [p for p in self._placed if keep(p)]
        dropped = [p for p in self._placed if not keep(p)]
        self._placed = []
        return kept, dropped

    def _release(self) -> None:
        self._locks.close()
        self._locked.clear()
        self._held.clear()

    def commit(self) -> None:
        """Finish every move: delete the source of each file that was linked or
        copied. A source that cannot be deleted is reported and left."""
        try:
            self._finish(self._take(lambda p: True)[0])
        finally:
            self._release()

    def rollback(self) -> None:
        """Put everything back where it was; see :meth:`settle`."""
        try:
            self._undo(self._take(lambda p: False)[1])
        finally:
            self._release()

    def settle(self) -> None:
        """Finish the models the registry records at their new place and put the
        others back. A projector that travelled with a model is kept with it, or
        when an entry records it."""
        try:
            if self._placed:
                self._settle()
        finally:
            self._release()

    def _settle(self) -> None:
        from .. import config
        if config._read_json_state(config.REGISTRY_FILE, {})[1] == config.READ_UNREADABLE:
            from rich.markup import escape
            logger.warning("the model registry could not be read; %s stay where they are",
                           ", ".join(str(p.dest) for p in self._placed))
            console.print("[yellow]The model registry could not be read, so nothing was put "
                          "back. In the models folder now: "
                          f"{escape(', '.join(p.dest.name for p in self._placed))}[/yellow]")
            self._placed = []
            return
        used: set = set()
        for entry in _mm.load_registry().values():
            for field in ("path", "mmproj"):
                value = _entry_path(entry, field)
                if value is None:
                    continue
                try:
                    used.add(os.path.normcase(str(Path(value).resolve())))
                except OSError:
                    continue

        def _used(p: Path) -> bool:
            return os.path.normcase(str(p.resolve())) in used

        kept, dropped = self._take(lambda p: _used(p.unit) or _used(p.dest))
        self._finish(kept)
        self._undo(dropped, some_kept=bool(kept))

    def _finish(self, placed: "list[_Placed]") -> None:
        from rich.markup import escape
        for p in placed:
            if not p.removes_source or not os.path.lexists(p.src):
                continue
            try:
                _remove_moved_source(p)
            except OSError as e:
                logger.warning("could not remove %s after moving it to %s: %s",
                               p.src, p.dest, e)
                console.print(
                    f"[yellow]{escape(str(p.src))} is now in the models folder as "
                    f"{escape(str(p.dest))}, but the original could not be fully "
                    f"removed: {escape(str(e))}[/yellow]")

    def _undo(self, placed: "list[_Placed]", some_kept: bool = False) -> None:
        from rich.markup import escape
        moved_back = False
        failed = some_kept
        for p in reversed(placed):
            if p.how == "present":
                continue
            try:
                _take_back(p)
            except OSError as e:
                logger.warning("could not put %s back to %s: %s", p.dest, p.src, e)
                if os.path.lexists(p.src):
                    console.print(f"[yellow]{escape(str(p.src))} is where it was, but "
                                  f"{escape(str(p.dest))} could not be removed: "
                                  f"{escape(str(e))}[/yellow]")
                else:
                    console.print(f"[yellow]{escape(str(p.src))} could not be put back "
                                  f"({escape(str(e))}); it is at {escape(str(p.dest))}."
                                  "[/yellow]")
                failed = True
                continue
            moved_back = moved_back or p.how == "rename" or p.removes_source
        if moved_back and not failed:
            console.print("[dim]Nothing was moved: every file is where it was.[/dim]")


def _refuse_reserved(name: str) -> None:
    if placing.reserved_in_models(name):
        raise RuntimeError(f"Cannot bring in {name}: localm keeps its own data under such a "
                           "name in the models folder. Rename it first.")


def _what_is_at(src: Path, dest: Path) -> str:
    """See :meth:`_Placement.held`, for a *dest* that exists."""
    if placing.same_entry(src, dest):
        return "here"
    if not src.is_file() or not dest.is_file():
        return "other"
    if placing.same_file(src, dest):
        return "link"
    purpose = "to compare it with the file already in the models folder"
    try:
        if (src.stat().st_size == dest.stat().st_size
                and _verify_digest(dest, purpose=purpose) == _verify_digest(src, purpose=purpose)):
            return "same"
    except OSError as e:
        logger.debug("cannot compare %s with %s: %s", src, dest, e)
    return "other"


def _remove_moved_source(p: _Placed) -> None:
    """Delete the source of the finished move *p*, once its destination is proven
    to hold the file. Raises OSError, with the source left, when it does not."""
    if p.src.is_dir() and not p.src.is_symlink():
        if (not p.dest.is_dir() or placing.stamp(p.dest) != p.stamp
                or placing.same_file(p.src, p.dest)):
            raise OSError(f"{p.dest} does not hold the folder")
        from .found_scan import in_use_by_the_check
        in_use_by_the_check(p.src, shutil.rmtree, p.src)
    elif p.how == "copy":
        if placing.stamp(p.dest) != p.stamp:
            raise OSError(f"{p.dest} is not the file that was put there")
        placing.drop_name(p.src, p.dest, copy=True)
    else:
        placing.drop_name(p.src, p.dest)


def _take_back(p: _Placed) -> None:
    """Undo what *p* put in the models folder. Raises OSError, with both places
    left as they are, when the destination is not what was put there, or the
    source would not hold the file afterwards."""
    if not os.path.lexists(p.dest) and os.path.lexists(p.src):
        return
    if placing.stamp(p.dest) != p.stamp:
        raise OSError(f"{p.dest} is not the file that was put there")
    if p.how == "rename":
        placing.put_new(p.dest, p.src)
    elif p.dest.is_dir() and not p.dest.is_symlink():
        if not p.src.is_dir() or placing.same_file(p.src, p.dest):
            raise FileNotFoundError(f"{p.src} is gone")
        shutil.rmtree(p.dest)
    else:
        placing.drop_name(p.dest, p.src, copy=p.how != "link")


def _copy_verified(src: Path, dest: Path, mode: str) -> None:
    """Copy the file *src* to *dest*, which must not exist, through a temporary
    name beside it, and compare the two by SHA-256 before it gets its own name.
    Raises RuntimeError, with nothing left behind and *src* untouched, when the
    copy fails or differs. See
    test_an_interrupted_copy_leaves_no_file_a_scan_would_register."""
    _remove_stale_transfer_folders()
    temp = dest.with_name(
        f"{TRANSFER_TEMP_PREFIX}{dest.name}.{os.getpid()}.{secrets.token_hex(4)}")
    failure: Optional[str] = None
    try:
        before = _verify_digest(src, purpose="to check the source before copying")
        shutil.copy2(src, temp)
        after = _verify_digest(temp, purpose="to confirm the copy")
        if after != before:
            failure = (f"Copy verification failed for {src.name}: sha256 mismatch "
                       f"after copy to {dest} (source left untouched, bad copy removed)")
        else:
            failure = _rename_into_place(temp, dest, mode, src)
    except OSError as e:
        failure = f"Cannot {mode} {src} into {_mm.MODELS_DIR}: {e}."
    except BaseException:
        _remove_partial(temp)
        raise
    if failure is not None:
        raise RuntimeError(failure + _remove_partial(temp))


def _transfer_model_dir(path: Path, dest: Path, action: str) -> bool:
    """Copy or move the directory *path* to *dest*, which must not exist. A copy leaves
    out what has a :func:`placing.reserved` name; a move takes every file along.

    A move renames when it can. Otherwise the tree is copied into a temporary
    folder this call creates beside *dest* (``TRANSFER_TEMP_PREFIX`` name), checked
    against the source (:func:`_verify_dir_copy`), and only then renamed to *dest*,
    so *dest* never holds a partial model and a *dest* created by another import
    meanwhile is never replaced or removed. Temporary folders left by an import
    whose process is gone are removed first.

    Returns True when *path* was renamed, False when it was copied and is still
    there. Raises RuntimeError, after removing the temporary folder it created,
    when the transfer, its verification or the rename into place fails; the source
    is untouched in that case. An interrupt (KeyboardInterrupt) removes the
    temporary folder too and propagates."""
    _remove_stale_transfer_folders()
    if action == "move":
        try:
            placing.put_new(path, dest)
        except OSError:
            if dest.exists():
                raise RuntimeError(f"Cannot {action}: {dest} already exists") from None
        else:
            return True
    temp = dest.with_name(
        f"{TRANSFER_TEMP_PREFIX}{dest.name}.{os.getpid()}.{secrets.token_hex(4)}")
    try:
        os.mkdir(temp)
    except OSError as e:
        raise RuntimeError(f"Cannot {action} {path} into {_mm.MODELS_DIR}: {e}.") from e
    try:
        left_out = placing.reserved if action == "copy" else (lambda rel: False)
        shutil.copytree(path, temp, dirs_exist_ok=True, ignore=lambda folder, names: [
            n for n in names if left_out((Path(folder).relative_to(path) / n).as_posix())])
        problem = _verify_dir_copy(path, temp, left_out)
        if problem is not None:
            failure: Optional[str] = (
                f"Copy verification failed for {path.name}: {problem} (source left "
                "untouched, bad copy removed).")
        else:
            failure = _rename_into_place(temp, dest, action, path)
    except OSError as e:
        failure = f"Cannot {action} {path} into {_mm.MODELS_DIR}: {e}."
    except BaseException:
        _remove_partial(temp)
        raise
    if failure is not None:
        raise RuntimeError(failure + _remove_partial(temp))
    return False


def _store_into_models_dir(path: Path, action: str, *,
                           attached_projector_only: bool = False) -> Path:
    """:func:`_store_with_projector`, returning only the new primary path."""
    return _store_with_projector(
        path, action, attached_projector_only=attached_projector_only).path


def _store_with_projector(path: Path, action: str, *,
                          attached_projector_only: bool = False,
                          placement: Optional[_Placement] = None,
                          follow: bool = False) -> StoredModel:
    """:func:`_place_with_projector`, finished here unless the caller passes the
    *placement* it settles itself: the registry entries that named a moved file
    are pointed at its new place and the moves are completed. A failure of any
    step puts every file back."""
    if placement is not None:
        return _place_with_projector(path, action, attached_projector_only, placement, follow)
    own = _Placement()
    try:
        stored = _place_with_projector(path, action, attached_projector_only, own, follow)
        own.repoint()
    except BaseException:
        own.rollback()
        raise
    own.commit()
    return stored


def _place_with_projector(path: Path, action: str, attached_projector_only: bool,
                          placement: _Placement, follow: bool) -> StoredModel:
    """Copy or move an external model (file or directory) INTO ``MODELS_DIR``, so
    it can be registered from there and treated exactly like a pulled model
    afterward. ``action`` is ``"copy"`` or ``"move"``.

    Handles every on-disk shape a registered model can take:
      - a single-file GGUF
      - a split GGUF - every ``-NNNNN-of-NNNNN.gguf`` part (split_gguf_parts),
        not just the part *path* happens to point at
      - the mmproj vision-projector files beside a GGUF, chosen by
        :func:`_plan_projectors`: the one ``find_sibling_mmproj`` attaches,
        plus every other one that may belong to this model. On a move, a
        projector another model in the source folder may also use is copied,
        not moved, and a console note names that model. With
        *attached_projector_only* only the attached one travels.
      - an HF-style model directory - the whole tree (:func:`_transfer_model_dir`)

    Every file and folder goes through *placement*, which the caller commits or
    rolls back; *follow* makes the registry follow a copy of the model as it
    follows a move (see :class:`_Placement`).

    A directory transfer that fails raises RuntimeError after removing the
    temporary folder it copied into; the source is left as it was, and a
    destination another import created meanwhile is never replaced or removed.
    A directory copy is verified like a file copy (every file's size and sha256).

    Refuses (raises RuntimeError, does not touch anything) when a name inside
    MODELS_DIR is already occupied by a genuinely different file - the same
    path-identity guard the duplicate-content prompt applies inline. A
    projector is exempt, whether or not *attached_projector_only* is set: a
    byte-identical file already under its name is reused as is, and a
    different one makes it land as ``<projector stem>-<n>.gguf`` instead (see
    :func:`_projector_dest`). *attached_projector_only* only ever narrows
    WHICH projectors travel, never how a name collision for one is resolved.
    Preflights free disk space before copying (a copy needs room for both the
    original and the new copy at once); a same-name/no-op destination (already
    in place) contributes nothing to that check. After each copy, and each move
    to another volume, the new file is hashed against a digest of the source and
    the whole operation fails loudly on any mismatch, so a copy that landed
    corrupted is never registered as if it worked. A move on the same volume is
    not re-verified: no data is written twice.

    Returns a :class:`StoredModel`: the new path of the primary file/directory
    (the first part, for a split GGUF), which the caller registers instead of
    the original, and the attached projector's new path when it passes
    :func:`gguf_is_mmproj`, which the caller records on the entry. When
    projectors travelled but none is attached, a console note says so.
    """
    from rich.markup import escape

    _mm.ensure_dirs()
    path = logical_model_path(path)

    if path.is_dir():
        verb = "Copying" if action == "copy" else "Moving"
        hub_repo = hub_snapshot_repo_id(path)
        if hub_repo and action == "move":
            raise RuntimeError(_HUB_MOVE_REFUSAL.format(path))
        dest = _mm.MODELS_DIR / (_sanitize_name(hub_repo) if hub_repo else path.name)
        if _reaches(dest, path):
            return StoredModel(dest, None)                 # already in place
        if dest.exists():
            raise RuntimeError(f"Cannot {action}: {dest} already exists")
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        if not _mm._check_disk_space(_mm.MODELS_DIR, _space_needed(path, action, total)):
            raise RuntimeError(
                f"Not enough disk space to {action} {path} into {_mm.MODELS_DIR}"
            )
        # path/dest: a caller-named filesystem path (add_local's path_str) -
        # not restricted to a safe charset.
        console.print(f"[dim]{verb} {escape(str(path))} to {escape(str(dest))}…[/dim]")
        placement.place_dir(path, dest, action, follow)
        return StoredModel(dest, None)

    # Single GGUF: every split part, plus the projector files _plan_projectors
    # picks.
    parts = split_gguf_parts(path.name) or [path.name]
    transfers: list[_ProjectorTransfer] = []
    attached: Optional[Path] = None
    if path.suffix.lower() == ".gguf":
        transfers, attached = _plan_projectors(path, parts, action, attached_projector_only)

    # (src, dest, mode, note printed after the transfer)
    items: list[tuple] = []
    for part in parts:
        src = path.parent / part
        dest = _mm.MODELS_DIR / part
        placement.lock(part)
        if placement.held(src, dest) == "other":
            raise RuntimeError(f"Cannot {action}: {dest} already exists")
        items.append((src, dest, action, None))

    taken = {part.lower() for part in parts}
    placed: dict = {}          # projector src -> its path under MODELS_DIR
    arrived: set = set()       # projector srcs now present at their placed path
    reused: list[Path] = []
    for t in transfers:
        dest, reuse = _projector_dest(t.src, taken)
        placement.lock(dest.name)
        taken.add(dest.name.lower())
        placed[t.src] = dest
        if reuse:
            reused.append(dest)
            arrived.add(t.src)
            continue
        notes = []
        if dest.name != t.src.name:
            notes.append(f"Stored {escape(t.src.name)} as {escape(dest.name)}: a "
                         f"different {escape(t.src.name)} is already in the models folder.")
        if t.shared_with:
            more = len(t.shared_with) - 1
            who = escape(t.shared_with[0]) + (f" and {more} more" if more else "")
            notes.append(f"Copied {escape(t.src.name)} instead of moving it: {who} "
                         "in the same folder may also use it.")
        items.append((t.src, dest, t.mode, " ".join(notes) or None))

    for src, _dest, mode, _note in items:
        if mode == "move" and _is_hub_cache_link(src):
            raise RuntimeError(_HUB_MOVE_REFUSAL.format(src))

    to_transfer = []
    for item in items:
        if not _reaches(item[0], item[1].resolve()):
            to_transfer.append(item)
        elif item[0] in placed:
            arrived.add(item[0])
    absent = [item for item in to_transfer
              if item[0].exists() and placement.held(item[0], item[1]) is None]
    copy_bytes = sum(s.stat().st_size for s, _, mode, _ in absent if mode == "copy")
    move_bytes = sum(s.stat().st_size for s, _, mode, _ in absent if mode == "move")
    # Every source is a sibling of *path*, so one volume check covers them all.
    if not _mm._check_disk_space(
            _mm.MODELS_DIR, copy_bytes + _space_needed(path.parent, "move", move_bytes)):
        raise RuntimeError(
            f"Not enough disk space to {action} {path.name} into {_mm.MODELS_DIR}"
        )

    for dest in reused:
        # dest: a projector filename from the caller's own filesystem - not
        # restricted to a safe charset.
        console.print(f"[dim]{escape(dest.name)} is already in the models folder "
                      "with the same content; using that copy and leaving the "
                      "original where it is.[/dim]")

    unit = _mm.MODELS_DIR / path.name
    for src, dest, mode, note in to_transfer:
        if not src.exists():
            # A split part or mmproj sibling that vanished between discovery and
            # transfer (pre-existing incomplete/broken model on disk) - not this
            # operation's problem to fix; note it and continue with the rest.
            logger.debug("_store_into_models_dir: %s no longer exists, skipping", src)
            continue
        verb = "Copying" if mode == "copy" else "Moving"
        # src.name/dest: a split-GGUF part or mmproj sibling filename, sourced
        # from the caller's own filesystem - not restricted to a safe charset.
        if placement.held(src, dest) is None:
            console.print(f"[dim]{verb} {escape(src.name)} to {escape(str(dest))}…[/dim]")
        elif placement.held(src, dest) == "same":
            console.print(f"[dim]{escape(dest.name)} is already in the models folder with "
                          "the same content; using that copy and leaving the original "
                          "where it is.[/dim]")
        placement.place_file(src, dest, mode, unit, follow and src not in placed)
        if src in placed:
            arrived.add(src)
        if note:
            console.print(f"[yellow]{note}[/yellow]")

    mmproj: Optional[Path] = None
    attached_dest: Optional[Path] = None
    if attached is not None and attached in arrived:
        attached_dest = placed[attached]
        if gguf_is_mmproj(placed[attached]):
            mmproj = placed[attached]
    unattached = [placed[t.src] for t in transfers
                  if t.src != attached and t.src in arrived]
    if attached is None and unattached:
        names = ", ".join(escape(p.name) for p in unattached)
        if len(unattached) == 1:
            console.print(
                f"[yellow]Note:[/yellow] {names} came along but is not attached: "
                f"localm could not tell whether it is {escape(path.name)}'s vision "
                f"projector. To use it, pass --mmproj {escape(str(unattached[0]))} "
                "when you run the model.")
        else:
            console.print(
                f"[yellow]Note:[/yellow] {names} came along but none is attached: "
                f"localm could not tell which one is {escape(path.name)}'s vision "
                "projector. To use one, pass its path with --mmproj when you run "
                "the model.")

    return StoredModel(_mm.MODELS_DIR / path.name, mmproj, attached_dest)


def _name_collision(model_name: str, p: Path, reg: dict) -> Optional[str]:
    """The conflicting path, if *model_name* is already registered pointing at
    a genuinely different file than *p* - the one case a non-interactive
    caller can never resolve (no terminal to confirm an overwrite) and must
    refuse up front, BEFORE moving or copying anything into place. None when
    there is no conflict: the name is free, or already correctly points at *p*
    itself (same path-identity aliasing _register_with_dedup uses for its own
    no-op case)."""
    if model_name not in reg:
        return None
    if model_name in find_aliases_by_path(p, reg):
        return None
    return _entry_path(reg[model_name]) or "?"


class _TransferRefused(RuntimeError):
    """A file could not be brought into the models folder; nothing was changed."""


def _register_with_dedup(
    model_name: str,
    p: Path,
    source: str,
    *,
    on_duplicate: str = "ask",
    digest: Optional[str] = None,
    size: Optional[int] = None,
    model_type: str = "llm",
    mmproj: Optional[Path] = None,
    architecture: Optional[str] = None,
    expert_count: Optional[int] = None,
    attached_projector_only: bool = False,
    refresh: bool = False,
    revision: Optional[str] = None,
    commit: Optional[str] = None,
    type_user_set: bool = False,
    store: Optional[str] = None,
    placement: Optional[_Placement] = None,
) -> bool:
    """
    Register a model, detecting duplicates first.

    Identity tiers: resolved path (instant), then stored sha256 when a *digest*
    for the new file is known, then file *size* alone (the ``--fast`` heuristic,
    used only when no digest was computed). ``on_duplicate`` is one of
    "ask" / "alias" / "copy" / "move" / "register" / "skip" - "ask" prompts
    interactively and degrades to "skip" without a TTY.

    *mmproj*, when given, is a verified vision projector to record on the
    entry (see ``_register``); backfilled onto an already-registered same-file
    entry the same way a fresh ``digest`` is. *architecture* / *expert_count*
    backfill the same way - see ``_register``'s docstring for why
    ``expert_count=0`` must still backfill (a confirmed fact, not "nothing to
    write") while an entry that already HAS either key, even a falsy one, is
    never overwritten.

    A "copy" / "move" answer stores *p* with :func:`_store_with_projector`,
    passing *attached_projector_only* through; the projector it attaches is
    recorded on the new entry when no *mmproj* was given, and on a move also on
    every other name that pointed at *p* and has none.

    *store* (``"copy"`` / ``"move"``) asks for *p*, when it lies outside the
    models folder, to be brought into it. Every question and refusal comes first:
    the file is transferred only when it is then registered, so a duplicate that
    is skipped or aliased, and a name that is taken, leave *p* untouched. A file
    already registered where it is follows into the models folder under its
    names, without a duplicate question. Whatever fails after the transfer, an
    interrupt included, puts every file back (:class:`_Placement`). With
    *placement* the caller settles it.

    *refresh* is for a caller that has just written *p*'s bytes (a pull): an
    entry of the same name already holding *p* then takes *source* and *digest*
    from this call, and drops its stored sha256 when no *digest* is given. Every
    other key on the entry is kept. Without it that same-file case only
    backfills what is missing and never rewrites an entry's provenance.

    *revision* / *commit* record the Hugging Face revision the file was pulled
    at (see ``_register``); *refresh* rewrites them with the source.

    *type_user_set* records *model_type* as the user's own choice (see
    ``_register``), also on an entry of the same name already holding *p*, which
    then takes *model_type*.

    Returns True when *model_name* ends up correctly registered for *p*
    (freshly registered, aliased, deduped, or already correct) - False for
    every path where nothing was written: a real name/content conflict
    declined interactively, or skipped because there was no terminal to ask. A
    caller that already moved or copied *p* into place before calling this MUST
    check the result rather than assume success.
    """
    import click
    from rich.markup import escape

    # model_name: not guaranteed sanitized here - add_local passes _sanitize_name()'s
    # output when -n is given, but otherwise a filesystem stem (p.stem, an Ollama
    # manifest dir/tag name) that can itself carry brackets.
    if placement is None:
        own = _Placement()
        try:
            return _register_with_dedup(
                model_name, p, source, on_duplicate=on_duplicate, digest=digest, size=size,
                model_type=model_type, mmproj=mmproj, architecture=architecture,
                expert_count=expert_count, attached_projector_only=attached_projector_only,
                refresh=refresh, revision=revision, commit=commit,
                type_user_set=type_user_set, store=store, placement=own)
        except RuntimeError as e:
            if not isinstance(e, _TransferRefused):
                raise
            # e: built from Path objects derived from the caller's own filesystem
            # paths - not restricted to a safe charset.
            console.print(f"[red]{escape(str(e))}[/red]")
            return False
        finally:
            own.settle()

    inside = library_path(p)
    if inside is not None:
        p, store = inside, None
    reg = _mm.load_registry()
    aliases = find_aliases_by_path(p, reg)
    followed: list[str] = []

    def _bring_in(action: str, follow: bool) -> StoredModel:
        try:
            stored = _mm._store_with_projector(
                p, action, attached_projector_only=attached_projector_only,
                placement=placement, follow=follow)
            placement.repoint()
        except (RuntimeError, OSError, TimeoutError) as e:
            raise _TransferRefused(str(e)) from e
        return stored

    if store and (aliases or (store == "move" and p.is_file()
                              and placing.same_file(p, _mm.MODELS_DIR / p.name))):
        taken = _name_collision(model_name, p, reg)
        if taken is None or placing.same_file(Path(taken), p):
            stored = _bring_in(store, True)
            followed = aliases
            p, store = stored.path, None
            if mmproj is None and model_type in _PROJECTOR_TYPES:
                mmproj = stored.mmproj
            reg = _mm.load_registry()
            aliases = find_aliases_by_path(p, reg)

    # Same name, same file - true no-op (but backfill a fresh digest / mmproj /
    # architecture / expert_count)
    if model_name in aliases:
        entry = reg[model_name]
        need_refresh = refresh and (
            entry.get("source") != source
            or (entry.get("revision") or None) != (revision or None)
            or (entry.get("commit") or None) != (commit or None)
            or (entry.get("sha256") or None) != (digest.lower() if digest else None))
        if need_refresh:
            def _refresh(r: dict) -> None:       # atomic RMW
                e = r.get(model_name)
                if not isinstance(e, dict):
                    return
                e["source"] = source
                for key, value in (("revision", revision), ("commit", commit)):
                    if value:
                        e[key] = value
                    else:
                        e.pop(key, None)
                if digest:
                    e["sha256"] = digest.lower()
                else:
                    e.pop("sha256", None)
            _mm.update_registry(_refresh)
            reg = _mm.load_registry()
            console.print(
                f"[green]✓[/green] Updated [bold]{escape(model_name)}[/bold] "
                f"to {escape(source)}")
        else:
            console.print(
                f"[yellow]'{escape(model_name)}' is already registered for this exact "
                f"file[/yellow] [dim]({escape(str(p))})[/dim]"
            )
        need_sha_backfill = bool(digest) and not reg[model_name].get("sha256")
        need_mmproj_backfill = bool(mmproj) and not reg[model_name].get("mmproj")
        # "key" not in e (not a truthiness check): expert_count=0 is a real,
        # confirmed value that must still overwrite a genuinely absent key, and
        # an entry that already has EITHER key (even 0/falsy) must never be
        # clobbered by a later call that could not itself determine them.
        need_arch_backfill = architecture is not None and "architecture" not in reg[model_name]
        need_expert_backfill = expert_count is not None and "expert_count" not in reg[model_name]
        need_type_backfill = (reg[model_name].get("model_type") == "unknown"
                              and model_type in MODEL_TYPES - {"llm", "unknown"})
        need_user_type = type_user_set and (reg[model_name].get("model_type") != model_type
                                            or not reg[model_name].get("type_user_set"))
        if (need_sha_backfill or need_mmproj_backfill or need_arch_backfill
                or need_expert_backfill or need_type_backfill or need_user_type):
            def _backfill(r: dict) -> None:      # atomic RMW
                e = r.get(model_name)
                if not isinstance(e, dict):
                    return
                if need_sha_backfill and not e.get("sha256"):
                    e["sha256"] = digest.lower()
                if need_mmproj_backfill and not e.get("mmproj"):
                    e["mmproj"] = str(logical_model_path(Path(mmproj)))
                if need_arch_backfill and "architecture" not in e:
                    e["architecture"] = architecture
                if need_expert_backfill and "expert_count" not in e:
                    e["expert_count"] = expert_count
                if need_type_backfill and e.get("model_type") == "unknown":
                    e["model_type"] = model_type
                if need_user_type:
                    e["model_type"] = model_type
                    e["type_user_set"] = True
            _mm.update_registry(_backfill)
            if need_type_backfill or need_user_type:
                console.print(f"[green]✓[/green] Typed [bold]{escape(model_name)}[/bold] "
                              f"as {escape(model_type)}")
        others = [a for a in aliases if a != model_name]
        if others:
            console.print(f"[dim]Also registered as: "
                          f"{', '.join(escape(a) for a in others)}[/dim]")
        return True

    # Same name, DIFFERENT file - real conflict, never overwrite silently
    old_path = _name_collision(model_name, p, reg)
    if (old_path is not None and digest and Path(old_path).exists()
            and on_duplicate in ("ask", "skip", "alias")
            and model_name in _mm.find_by_sha256(digest, reg)):
        if type_user_set:
            def _type(r: dict) -> None:
                if isinstance(r.get(model_name), dict):
                    r[model_name]["model_type"] = model_type
                    r[model_name]["type_user_set"] = True
            _mm.update_registry(_type)
        console.print(
            f"[yellow]'{escape(model_name)}' is already registered with the same content"
            f"[/yellow] [dim]({escape(str(old_path))})[/dim]\n"
            f"[dim]{escape(str(p))} was left where it is.[/dim]")
        return True
    if old_path is not None:
        console.print(
            f"[yellow]'{escape(model_name)}' already points to a different file:"
            f"[/yellow] {escape(str(old_path))}"
        )
        if can_prompt():
            if not click.confirm(f"  Overwrite '{model_name}' with {p}?"):
                console.print("[dim]Skipped.[/dim]")
                return False
        else:
            console.print("[dim]Non-interactive session - skipped. "
                          "Pick another name with -n.[/dim]")
            return False

    # Duplicate content under other names? (path tier, then hash tier, then the
    # fast size-only tier when no digest was computed)
    dup_names, reason = aliases, "same file"
    if not dup_names and digest:
        dup_names = _mm.find_by_sha256(digest, reg)
        reason = "byte-identical content"
    elif not dup_names and not digest and size:
        dup_names = find_by_size(size, reg)
        reason = "same size (--fast: content not hashed)"

    if dup_names:
        user_type = model_type if type_user_set else None
        if on_duplicate != "ask":
            action = on_duplicate
        elif _must_alias_for_type(user_type):
            action = "alias"
        elif followed and not can_prompt():
            action = "skip"
        else:
            action = _prompt_duplicate_action(dup_names, reason)
        if action == "skip" and followed:
            console.print(f"[dim]Already registered as {escape(followed[0])}; it now "
                          "points at the new location.[/dim]")
            return True
        if action == "skip":
            console.print(f"[dim]Skipped {escape(model_name)}: {reason}, already "
                          f"registered as {escape(dup_names[0])}.[/dim]")
            if store:
                console.print(f"[dim]{escape(str(p))} was left where it is.[/dim]")
            return False
        if action == "alias":
            if store:
                console.print(f"[dim]{escape(str(p))} was left where it is: the models "
                              "folder needs no second copy of it.[/dim]")
            return alias_model(dup_names[0], model_name, user_type=user_type)
        if action == "register" and store:
            action = store
        if action in ("copy", "move"):
            stored = _bring_in(action, False)
            store = None
            dest = stored.path
            if mmproj is None and model_type in _PROJECTOR_TYPES:
                mmproj = stored.mmproj
            if action == "move" and mmproj is not None:
                new_mmproj = str(logical_model_path(Path(mmproj)))
                at_dest = set(find_aliases_by_path(dest, _mm.load_registry()))

                def _attach(r: dict) -> None:
                    for alias_name in at_dest:
                        e = r.get(alias_name)
                        if (isinstance(e, dict) and e.get("model_type") in _PROJECTOR_TYPES
                                and not e.get("mmproj")):
                            e["mmproj"] = new_mmproj
                if at_dest:
                    _mm.update_registry(_attach)
            p = dest
        # action == "register" falls through unchanged

    if store:
        stored = _bring_in(store, True)
        p = stored.path
        if mmproj is None and model_type in _PROJECTOR_TYPES:
            mmproj = stored.mmproj

    _mm._register(model_name, p, source, sha256=digest, model_type=model_type,
                  mmproj=mmproj, architecture=architecture, expert_count=expert_count,
                  revision=revision, commit=commit, type_user_set=type_user_set)
    console.print(f"[green]✓[/green] Registered [bold]{escape(model_name)}[/bold]")
    return True




def _in_own_comfy_models(resolved: Path) -> bool:
    """Whether the resolved path *resolved* lies in the models folder of localm's ComfyUI,
    with no link or mounted folder from that folder down to it, itself included."""
    comfy = _data_folder() / models_folder.COMFY_MODELS
    if not comfy.is_dir() or models_folder.is_link(comfy):
        return False
    root = comfy.resolve()
    return root in resolved.parents and not any(
        models_folder.is_link(folder) for folder in resolved.parents if root in folder.parents)


def is_owned_model_path(path, models_root: Optional[Path] = None) -> bool:
    """THE definition of "this file is localm's to delete": it lives strictly
    inside ``<data dir>/models``, or inside ``<data dir>/comfyui-models``, the models
    folder of localm's ComfyUI, with no link or mounted folder on the way
    (:func:`_in_own_comfy_models`).

    Every caller that decides whether a registered file is managed MUST route
    through this. Today that is the deletion in :func:`remove_model`, the
    managed/external split in :func:`sync_models_dir`, and the "PERMANENTLY
    deletes" wording in the ``localm rm`` confirmation prompt
    (``cli/models.py``).

    Including the prompt is what stops the text a user confirms from describing
    something the deletion will not do: a prompt with its own weaker test can
    announce a permanent delete for a sibling like ``<data dir>/models-old``
    that this gate then correctly declines to delete.

    Two hand-rolled shapes are wrong in a way that reaches ``shutil.rmtree``,
    and neither may be used here:

    * ``path.is_relative_to(MODELS_DIR)`` is purely LEXICAL:
      ``<models>/../models-old/x.gguf`` tests True while resolving to a file
      OUTSIDE the models folder entirely.
    * ``str(path).startswith(str(MODELS_DIR))`` is a raw string prefix, so the
      sibling directory ``<data dir>/models-old`` matches ``<data dir>/models``.

    Both are answered by resolving first. Using ``.parents`` rather than an
    ``is_relative_to`` on the resolved path also excludes the models root
    ITSELF, so a registry row pointing at the models folder can never become an
    rmtree of the whole library.

    *models_root* lets a caller hoist an already-resolved root out of a loop
    (sync_models_dir walks the whole registry); it must be a RESOLVED path, and
    only what lies inside it counts then.
    An unresolvable path is not one we are willing to delete under, so it is
    reported as not owned rather than raising at the call site."""
    try:
        resolved = Path(path).resolve()
        if models_root is not None:
            return models_root in resolved.parents
        return _mm.MODELS_DIR.resolve() in resolved.parents or _in_own_comfy_models(resolved)
    except (OSError, ValueError):
        # ValueError, not just OSError: a stored path containing an embedded NUL
        # makes resolve() raise ValueError, and this gate is reached from the
        # CORRUPT-REGISTRY RECOVERY path (`localm rm <name>` on a hand-edited or
        # planted registry). An unhandled exception here would break the one
        # command that can clear the bad entry, which is the opposite of what a
        # recovery path is for. Either way an unresolvable path is not one we are
        # willing to delete under, so it is reported as not owned.
        return False


def resolve_deletion_target(path, delete_file: Optional[bool] = None) -> Optional[Path]:
    """The RESOLVED file (or directory) that removing a registry entry pointing
    at *path* would actually DELETE, or None when the removal drops the name
    only and leaves the bytes alone. *delete_file* as in :func:`remove_models`.

    Split out of :func:`remove_model`'s own gate below so that a caller which
    has to decide, BEFORE the removal runs, whether a file is about to be
    destroyed asks exactly the question the deletion will answer. The server's
    remove-model route is such a caller: it spawns ``localm rm`` in a CHILD
    PROCESS, so once the removal starts there is nothing left for it to
    consult, and a guard that re-derived this predicate by hand could drift
    away from it - the same reason the ``localm rm`` confirmation prompt shares
    :func:`is_owned_model_path`.

    Alias-awareness is NOT part of this. Whether another registered name still
    references the file is a registry question, answered by
    :func:`find_aliases_by_path` before this is consulted (remove_model does
    exactly that, and returns early).

    Returns None for a path outside localm's own folder (unless *delete_file* reaches it),
    for one that is already gone, and for one that cannot be resolved at all -
    in every case there is no deletion for a caller to guard against.
    """
    try:
        target = Path(path).resolve()
    except (OSError, ValueError):
        # Same reasoning as is_owned_model_path's guard: an unresolvable stored
        # path (an embedded NUL from a hand-edited registry, a dead drive) is
        # not one anything is willing to delete under, so it is not a deletion
        # target either.
        return None
    if _may_go(target, delete_file) and target.exists():
        return target
    return None


class ModelFileHold(NamedTuple):
    """Why removing a model must be refused, and which loaded engine is the reason.

    *reason* is None when that engine is PROVEN to hold the file (both paths
    resolved and named the same file). Otherwise it says why holding could not
    be ruled out. Reads as a sentence fragment after "'<key>' is loaded and ".
    """
    key: str
    reason: str | None = None


def engine_holding_model_file(
        model: str, registry: dict, candidates,
        going: Collection[str] = (),
        delete_file: Optional[bool] = None) -> Optional["ModelFileHold"]:
    """Whether removing registry entry *model* would delete a file one of
    *candidates* is holding. Returns None only when that is POSITIVELY RULED
    OUT; otherwise a :class:`ModelFileHold` naming the candidate responsible.

    *going* are the names removed together with *model*, *delete_file* is
    :func:`remove_models`'s.

    *candidates* is an iterable of ``(key, model_path)`` pairs describing what
    is resident RIGHT NOW - already filtered to loaded engines by the caller.
    Taking pairs rather than engine objects is what lets one policy serve
    processes that keep their residents in different places: the HTTP server's
    ``_engines`` map and the MCP server's own ``EngineCache`` are different
    containers answering the same question, and a second implementation of the
    comparison would be free to disagree with the first about a deletion.

    IDENTITY BY FILE PATH, NOT BY NAME. A name-keyed check answers the same
    question only for as long as every renamer re-keys the resident map, and
    ``localm rename`` runs in a SEPARATE PROCESS and cannot reach into another
    one's memory. After a CLI rename the engine is still keyed on the old name,
    a name-keyed guard misses, and the removal deletes the GGUF out from under
    a live engine. That is not recoverable.

    IT FAILS CLOSED. The question is not "do these two paths compare equal" but
    "can I establish that nothing live is using this file", and those differ on
    every input where the comparison cannot be made at all: a candidate with no
    recorded path, or a path whose resolution raises (a UNC share momentarily
    unreachable, a permission error, an embedded NUL). Each is "I could not
    tell", and each REFUSES. A refused delete costs the user one command; a
    deleted model file is gone.

    The refusal is scoped rather than blanket: with nothing resident, nothing
    can be holding the file, so the answer is a certain None however
    unresolvable the paths are.

    Alias-aware, mirroring :func:`remove_model`: while another registered name
    still points at the file, the removal keeps the bytes and only drops the
    name, so there is nothing to refuse.

    Does filesystem I/O (``Path.resolve`` on registry paths, which can block on
    a UNC entry), so a caller on an event loop runs it in an executor.
    """
    entry = registry.get(model)
    if not isinstance(entry, dict):
        return None
    epath = _entry_path(entry)
    if epath is None:
        # A corrupt entry has no usable path, and remove_model's corrupt-entry
        # branch drops the NAME without touching any file. No deletion means
        # nothing to guard - certain, not unknown.
        return None
    path = Path(epath)

    resident = [(k, p) for k, p in candidates]
    if not resident:
        # Answered FIRST, with certainty, before any filesystem work below can
        # fail and force a cautious refusal - so a flaky network share never
        # blocks tidying the library on a box with nothing loaded.
        return None

    # Stands ahead of both filesystem users below: find_aliases_by_path
    # resolves too and does not catch for the path it was handed, so calling it
    # first turns an unresolvable path into a crash out of a guard whose whole
    # job is to answer a question calmly.
    try:
        path.resolve()
    except (OSError, ValueError):
        # resolve_deletion_target answers None for THREE situations -
        # unresolvable, not under <data dir>/models, already gone - and only
        # this one is an unknown. That collapse is correct for remove_model,
        # which does not delete in any of them, and wrong here, where None
        # means "go ahead". So the unknown is separated out first.
        return ModelFileHold(
            resident[0][0],
            "this model's registered file path could not be resolved")
    if any(a != model and a not in going for a in find_aliases_by_path(path, registry)):
        return None
    target = resolve_deletion_target(path, delete_file)
    if target is None:
        # Reached only for the two CERTAIN cases now: the file is outside
        # <data dir>/models, or it is already gone. Either way the removal
        # drops the name and deletes nothing.
        return None

    want = os.path.normcase(str(target))
    unknown: Optional[ModelFileHold] = None
    for key, mpath in resident:
        if not mpath:
            unknown = unknown or ModelFileHold(
                key, "it has no recorded model file path")
            continue
        try:
            held = Path(mpath).resolve()
        except (OSError, ValueError):
            unknown = unknown or ModelFileHold(
                key, "its model file path could not be resolved")
            continue
        # normcase because the two paths reach here by different routes (one
        # from the registry, one from whatever the engine was constructed with)
        # and on Windows those can differ in case or separator.
        if os.path.normcase(str(held)) == want:
            return ModelFileHold(key)
    # A proven holder outranks an unknown one: both refuse, but only the first
    # can say truthfully which engine has the file. Hence the full pass rather
    # than returning the first unknown as soon as it is seen.
    return unknown


def _pop_model_entry(reg: dict, name: str) -> None:
    """Remove *name* from registry dict *reg* and detach every adapter attached
    to it, so a model later registered under the same name does not silently
    inherit them."""
    reg.pop(name, None)
    for entry in reg.values():
        if isinstance(entry, dict) and entry.get("base") == name:
            entry.pop("base", None)
            entry.pop("scale", None)


def _rmtree_writable(path: Path) -> None:
    """``shutil.rmtree`` that also removes read-only files (a git checkout's
    object files on Windows). Links inside are removed, never followed."""
    def _retry(func, p, _exc):
        try:
            os.chmod(p, _stat.S_IWRITE | _stat.S_IREAD)
        except OSError:
            pass
        func(p)
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_retry)
    else:  # pragma: no cover - older interpreters
        shutil.rmtree(path, onerror=lambda f, p, e: _retry(f, p, e[1]))


class Removal(NamedTuple):
    """What removing one name from the list does, or did. *path* is the real place of its
    file or folder, None for an entry without a usable path; *error* says why nothing was
    done."""
    name: str
    path: Optional[Path] = None
    size: int = 0
    exists: bool = False
    deletes: bool = False       # its files go
    choice: bool = False        # in a shared models folder: *delete_file* decides
    error: str = ""

    def text(self) -> str:
        """The one line that says what happens to the file."""
        if self.deletes:
            return f"Deleted from your disk: {self.path} ({format_size(self.size)})"
        if self.exists:
            return ("Only taken off the list, the file stays: "
                    f"{self.path} ({format_size(self.size)})")
        return f"Only taken off the list, there is no file: {self.path}"

    def result(self) -> str:
        """The one line that says what was done."""
        if self.error:
            return self.error
        kept = f" The file stays: {self.path}" if self.exists else ""
        return f"Removed '{self.name}'." + (f" Deleted: {self.path}" if self.deletes else kept)


def is_shared_model_path(path) -> bool:
    """Whether the model at *path* lies in a models folder localm shares and is not
    localm's: outside localm's own part, or, when the folder became a link later, not as
    localm noted it."""
    own = _mm.MODELS_DIR
    if models_folder.is_shared(own):
        return not is_owned_model_path(path) and is_owned_model_path(path, own.parent.resolve())
    home = _data_folder()
    return (is_owned_model_path(path, own.resolve()) and models_folder.became_link(home)
            and not models_folder.noted(home, _model_files(Path(path))))


def may_delete(path) -> bool:
    """Whether localm may delete, rewrite or replace the model at *path* unasked."""
    return is_owned_model_path(path) and not is_shared_model_path(path)


def writable_folder(path) -> Path:
    """The folder localm writes a file of its own for the model at *path* into: the model's
    folder when the model is localm's (:func:`may_delete`), else localm's models folder."""
    return Path(path).parent if may_delete(path) else _mm.MODELS_DIR


def _may_go(path, delete_file: Optional[bool]) -> bool:
    """Whether removing the last name of the model at *path* deletes its files."""
    if delete_file is None:
        return may_delete(path)
    return delete_file and (is_owned_model_path(path) or is_shared_model_path(path))


def _model_files(target: Path) -> list[Path]:
    """The folder *target*, or every part of the GGUF *target* that is there."""
    if target.is_dir():
        return [target]
    parts = split_gguf_parts(target.name) or [target.name]
    return [p for p in (target.parent / part for part in parts) if p.exists()]


def _size_on_disk(files: list[Path]) -> int:
    total = 0
    for p in files:
        with suppress(OSError):
            inside = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
            total += sum(f.stat().st_size for f in inside)
    return total


def plan_removal(names: Sequence[str], delete_file: Optional[bool] = None,
                 reg: Optional[dict] = None) -> list[Removal]:
    """What :func:`remove_models` would do for *names*, in order; changes nothing. Names
    that are not on the list are left out."""
    reg = _mm.load_registry() if reg is None else reg
    names = [n for n in dict.fromkeys(names) if n in reg]
    plan = []
    for name in names:
        epath = _entry_path(reg[name])
        try:
            real = logical_model_path(Path(epath)) if epath else None
            last = real is not None and set(find_aliases_by_path(real, reg)) <= set(names)
        except (OSError, ValueError):
            real, last = None, False
        if real is None:
            plan.append(Removal(name))
            continue
        exists = real.exists() or _being_replaced(real)
        plan.append(Removal(
            name, real, _size_on_disk(_model_files(real)), exists,
            deletes=exists and last and _may_go(real, delete_file),
            choice=exists and last and is_shared_model_path(real)))
    return plan


def _delete_files(target: Path) -> Optional[Path]:
    """Delete the model at *target* with all its files, or none of them: each gets
    another name first. Raises OSError, with every name put back, when one is in use; one
    without an errno names a file that could not get its name back. Returns a file that could not be deleted after others were, else None."""
    aside: list[tuple[Path, Path]] = []
    left: Optional[Path] = None
    try:
        for p in _model_files(target):
            q = p.with_name(f".{secrets.token_hex(4)}.rm")
            placing.move_new(p, q)
            aside.append((q, p))
    except OSError as in_use:
        for q, p in reversed(aside):
            try:
                placing.move_new(q, p)
            except OSError:
                left = q
        if left is not None:
            raise OSError(f"A file could not get its name back: {left}") from in_use
        raise
    for q, p in aside:
        try:
            if q.is_dir():
                _rmtree_writable(q)
                continue
            try:
                q.unlink()
            except PermissionError:
                q.chmod(_stat.S_IWRITE | _stat.S_IREAD)
                q.unlink()
        except OSError as e:
            logger.warning("could not delete %s, once %s: %s", q, p, e)
            left = q
    return left


def remove_models(names: Sequence[str], delete_file: Optional[bool] = None) -> list[Removal]:
    """Take *names* off the list and return what was done for each.

    The files of a model go with its last name when they lie in localm's own folder; in a
    models folder localm shares only when *delete_file* is True; never when it is False.
    A model whose files stay in a folder the scan looks through is kept off the list."""
    from .exl_tokenizer import forget as forget_built_tokenizer
    from .gguf_scale_repair import remove_repaired_copy
    done: list[Removal] = []
    gone: set[Path] = set()
    for item in plan_removal(names, delete_file):
        real = item.path
        if item.deletes and real is not None and real not in gone:
            refused = _removal_refused(real) if is_owned_model_path(real) else None
            if refused is None and (is_owned_model_path(real) or is_shared_model_path(real)):
                try:
                    left = _delete_files(real.resolve())
                    gone.add(real)
                    if left is not None:
                        item = item._replace(error=f"Not all files could be deleted: {left}")
                except OSError as e:
                    logger.warning("could not delete %s: %s", real, e)
                    refused = (f"Nothing deleted, the file is in use: {e.filename or real}"
                               + ("" if e.errno else f". {e}"))
            if refused is not None:
                done.append(item._replace(deletes=False, error=refused))
                continue
        entry: dict = {}

        def _drop(reg: dict, name: str = item.name, entry: dict = entry) -> None:
            stored = reg.get(name)
            entry.update(stored if isinstance(stored, dict) else {})
            _pop_model_entry(reg, name)
        try:
            _mm.update_registry(_drop)
        except (OSError, ConfigUnreadable) as e:
            done.append(item._replace(error=f"'{item.name}' is still on the list: {e}"))
            continue
        if real is not None and not find_aliases_by_path(real):
            remove_repaired_copy(real)
            forget_built_tokenizer(real)
            if not item.deletes and item.exists and _scanned(real):
                try:
                    models_folder.take_off(_data_folder(), real, item.name, entry)
                except OSError as e:
                    logger.warning("%s will be listed again: %s", item.name, e)
                    item = item._replace(error=(
                        f"'{item.name}' will be listed again: {_data_folder() / models_folder.FILE}"
                        " cannot be changed. Restart LocaLM, then remove it again."))
        done.append(item)
    return done


def remove_model(name: str) -> bool:
    """Remove the one model *name* as :func:`remove_models` does and print the result.
    False when it is not on the list or nothing could be done."""
    from rich.markup import escape
    done = remove_models([name])
    if not done:
        console.print(f"[red]Not found:[/red] {escape(name)}")
        return False
    console.print(escape(done[0].result()), style="red" if done[0].error else None)
    return not done[0].error


def _data_folder() -> Path:
    return models_folder.data_folder(_mm.MODELS_DIR)


def _scan_roots() -> list[tuple[Path, set[str]]]:
    """The folders :func:`sync_models_dir` looks through, each with the folders it leaves
    out there: localm's own, and in a shared install the shared models folder and the data
    folder too."""
    own = _mm.MODELS_DIR
    if not models_folder.is_shared(own):
        return [(own, set())]
    data = _data_folder()
    return [(own, set()), (own.parent, {str(own.resolve())}),
            (data, {str((data / n).resolve()) for n in models_folder.DATA_DIRS})]


def _scanned(path: Path) -> bool:
    """Whether the scan would list the model at *path* again."""
    return any(is_owned_model_path(path, root.resolve()) for root, _skip in _scan_roots())


def put_back_on_list(key: str) -> Optional[str]:
    """Put the model *key* of :func:`models_folder.off_list` back on the list under its
    name, or a free one, and return that name; None when it is not there."""
    row = models_folder.off_list(_data_folder()).get(key)
    if row is None:
        return None
    path = _data_folder() / key
    names: list[str] = []

    def _add(reg: dict) -> None:
        names.append(_unique_registry_name(reg, str(row.get("name") or path.stem)))
        reg[names[0]] = row["entry"]
    _mm.update_registry(_add)
    models_folder.forget(_data_folder(), path)
    return names[0]


# The only legal shape of an Ollama blob filename, after ':' -> '-' normalisation.
# Used to confine a remote-authored manifest digest before it becomes a path
# component (see _resolve_ollama_manifest).
_OLLAMA_BLOB_RE = re.compile(r"sha256-[0-9a-f]{64}")

_OLLAMA_MANIFEST_MAX_BYTES = 1 << 20


def _could_be_manifest(f: Path) -> bool:
    """True for a regular file small enough to be an Ollama manifest (a few KB of
    JSON); a model file in the folder is never read as one."""
    try:
        return f.is_file() and f.stat().st_size <= _OLLAMA_MANIFEST_MAX_BYTES
    except OSError:
        return False


def _resolve_ollama_manifest(p: Path):
    """
    If p is an Ollama manifest directory, return (blob_path, suggested_name).
    Ollama layout: <root>/manifests/<registry>/<owner>/<model>/<tag>
                   <root>/blobs/sha256-<digest>
    Returns None if p doesn't look like an Ollama manifest.
    """
    import json as _json
    from rich.markup import escape

    try:
        if not p.is_dir():
            return None
        tag_files = [f for f in p.iterdir() if _could_be_manifest(f)]
    except OSError:
        # A pathological name must resolve to "not an Ollama manifest", not crash
        # the caller. On Windows, Path('....').is_dir() succeeds (trailing dots
        # are stripped when the path is stat'd) but iterdir() then does
        # os.scandir on the RAW '....' and raises FileNotFoundError, which would
        # otherwise escape as an uncaught traceback out of get_model_info.
        return None
    if not tag_files:
        return None

    for tag_file in tag_files:
        try:
            manifest = _json.loads(tag_file.read_text())
        except Exception:
            continue
        # A manifest is REMOTE-AUTHORED content that Ollama downloaded and wrote to
        # disk, so nothing about its shape may be assumed: `layers` can be absent,
        # a string (iterating one yields characters, and `"c".get` is an
        # AttributeError), or a list of non-dicts, and `digest` can be missing or a
        # non-string. Validate each step instead of indexing straight into it - a
        # malformed manifest must read as "not an Ollama manifest", never as a
        # traceback out of get_model_info.
        if not isinstance(manifest, dict):
            continue
        layers = manifest.get("layers")
        if layers is None:
            # The ORDINARY "this JSON file is not an Ollama manifest" case - any
            # directory can hold a config.json. Silent: warning here would fire
            # on every `localm add <some dir>`. Distinguished from the ANOMALOUS
            # shapes below, which mean the file IS manifest-shaped but malformed
            # and are surfaced instead - "absent" and "corrupt" are not collapsed
            # into one silent path.
            continue
        if not isinstance(layers, list):
            logger.debug("ollama manifest %s has a non-list 'layers' (%s); "
                         "treating as not-a-manifest", tag_file, type(layers).__name__)
            continue

        for layer in layers:
            if not isinstance(layer, dict):
                logger.debug("ollama manifest %s has a non-dict layer (%s); skipping",
                             tag_file, type(layer).__name__)
                continue
            if layer.get("mediaType") != "application/vnd.ollama.image.model":
                continue

            digest = layer.get("digest")
            if not isinstance(digest, str):
                logger.debug("ollama manifest %s has a model layer whose digest is "
                             "%s, not a string; skipping", tag_file, type(digest).__name__)
                continue
            blob_name = digest.replace(":", "-")  # sha256:abc -> sha256-abc

            # The digest becomes a PATH COMPONENT below, so it has to be confined
            # before the join, not after: a value like "../../../../etc/passwd"
            # walks straight out of <root>/blobs, and because the loop below
            # reports its find only when maybe.exists(), an unconfined name is
            # also a file-existence oracle - and any file it does hit is handed to
            # the GGUF parser as a model. An Ollama blob name has exactly one legal
            # shape, so require it rather than blocklisting bad ones.
            if not _OLLAMA_BLOB_RE.fullmatch(blob_name):
                # Surfaced: a silent `continue` here would report "not an
                # Ollama manifest" for a manifest that IS one but carries a
                # malformed or hostile digest, hiding the real reason.
                # digest: REMOTE-authored (this branch is reached because it
                # failed the safe-charset check above), so it is escaped. Quoted
                # by hand rather than via !r/repr(): repr() does not protect
                # against Rich markup and interacts badly with escape() in
                # either order (see set_model_type above).
                console.print(
                    f"[yellow]Ignoring an Ollama manifest layer with a malformed "
                    f"digest:[/yellow] '{escape(digest)}' (expected sha256:<64 hex>)")
                logger.debug("rejected non-conforming ollama digest %r in %s",
                             digest, tag_file)
                continue

            # Walk up from manifest dir to find <root>/blobs/
            candidate = p
            blob_path = None
            for _ in range(6):
                candidate = candidate.parent
                maybe = candidate / "blobs" / blob_name
                if maybe.exists():
                    blob_path = maybe
                    break

            if blob_path is None:
                # blob_name is already confirmed to match _OLLAMA_BLOB_RE (hex
                # digest only) above, so it is safe on its own merits - escaped
                # anyway rather than relying on that guard holding. p is the
                # caller-supplied manifest directory path.
                console.print(
                    f"[yellow]Ollama manifest found but blob missing:[/yellow] "
                    f"{escape(blob_name)}\n"
                    f"Expected a 'blobs' sibling directory near {escape(str(p))}"
                )
                return None

            tag        = tag_file.name               # e.g. "Q8_0"
            model_dir  = p.name                      # e.g. "Gemma-4-12B-it-AEON-..."
            suggested  = f"{model_dir}-{tag}".lower().replace(" ", "-")
            return blob_path, suggested

    return None




_HUB_MOVE_REFUSAL = (
    "Cannot move {} out of the Hugging Face cache: the cache would be left with "
    "broken links. Use copy, or register it in place.")


def _is_hub_cache_link(path: Path) -> bool:
    """True when *path* is a symlink into a Hugging Face hub cache blob."""
    return is_hub_blob_link(path)


def _primary_name_collision(gguf: Path, claimed: dict, placement: _Placement) -> Optional[str]:
    """The conflicting path in MODELS_DIR, if *gguf*'s own name (or any split
    part) is already occupied there by a genuinely different file, or by a
    different entry already checked earlier in this same *claimed* batch;
    None when every part's destination is free, already *gguf* itself, or
    not yet claimed by anyone else - in which case *gguf*'s parts are added
    to *claimed* for the rest of the batch.

    Read-only on disk (stats and path comparisons, no transfer): mirrors the
    check ``_store_with_projector``'s own primary-item construction makes
    for the same file, so a caller can preflight a whole batch of
    independent transfers - including against EACH OTHER, not just against
    what MODELS_DIR already holds - before starting any of them.
    """
    parts = split_gguf_parts(gguf.name) or [gguf.name]
    for part in parts:
        src = gguf.parent / part
        dest = _mm.MODELS_DIR / part
        if placement.held(src, dest) == "other":
            return str(dest)
        prior = claimed.get(part.lower())
        if prior is not None and prior.resolve() != src.resolve():
            return str(dest)
    for part in parts:
        claimed[part.lower()] = gguf.parent / part
    return None


def _models_dir_twin(gguf: Path, placement: _Placement):
    """What MODELS_DIR already holds under *gguf*'s name: None when nothing, or only
    some parts, or second names of the same files (an import that was stopped, which
    placing them finishes); the first part's path there when every part is a
    byte-identical copy; False when any part's name is held by a different file.
    Locks the names.
    """
    parts = split_gguf_parts(gguf.name) or [gguf.name]
    states = []
    for part in parts:
        placement.lock(part)
        states.append(placement.held(gguf.parent / part, _mm.MODELS_DIR / part))
    if "here" in states:
        return None
    if "other" in states:
        return False
    if None in states or "link" in states:
        return None
    return _mm.MODELS_DIR / parts[0]


def _store_standalone_projector(src: Path, action: str, placement: _Placement) -> Path:
    """Bring a projector-shaped GGUF that is its own ``first_parts`` entry -
    nobody else in the folder claims it as their attached sibling - into
    MODELS_DIR, with the same collision leniency ``_projector_dest`` already
    gives an attached projector: reuse a byte-identical file already under
    its name, or land under the first free ``<stem>-<n>.gguf``. Unlike an
    owner or an independent model, this never raises on a same-name
    collision, so it can never be the reason an earlier transfer in the same
    folder is left stranded.
    """
    from rich.markup import escape

    _mm.ensure_dirs()
    src = src.resolve()
    dest, reuse = _projector_dest(src, set())
    if reuse:
        console.print(f"[dim]{escape(dest.name)} is already in the models folder "
                      "with the same content; using that copy and leaving the "
                      "original where it is.[/dim]")
        return dest
    size = src.stat().st_size
    if not _mm._check_disk_space(_mm.MODELS_DIR, _space_needed(src.parent, action, size)):
        raise RuntimeError(f"Not enough disk space to {action} {src.name} into {_mm.MODELS_DIR}")
    verb = "Copying" if action == "copy" else "Moving"
    # src.name/dest: a filename from the caller's own filesystem - not
    # restricted to a safe charset.
    console.print(f"[dim]{verb} {escape(src.name)} to {escape(str(dest))}…[/dim]")
    placement.place_file(src, dest, action, dest)
    return dest


def _registered_twins(first_parts: list[Path], on_duplicate: str, no_hash: bool,
                      fast: bool) -> dict:
    """The files of *first_parts* an import with ``--store`` leaves where they are,
    because a byte-identical model is already registered and the answer to the
    duplicate is not to copy, move or register it again: a resolved source path
    maps to ``(registered name, its path, answer)``, the answer being ``"skip"``
    or ``"alias"``. A file that is itself registered where it is has no twin."""
    out: dict = {}
    if on_duplicate in ("copy", "move", "register"):
        return out
    for k, gguf in enumerate(first_parts, 1):
        if not _mm.is_external_path(gguf) or "mmproj" in gguf.name.lower():
            continue
        reg = _mm.load_registry()
        if find_aliases_by_path(gguf, reg):
            continue
        label = f"{k} of {len(first_parts)}"
        digest, size = _digest_for_add(gguf, reg, no_hash, fast, label=label)
        if digest:
            names, reason = _mm.find_by_sha256(digest, _mm.load_registry()), "byte-identical content"
        elif size:
            names, reason = find_by_size(size, reg), "same size (--fast: content not hashed)"
        else:
            continue
        for name in names:
            held = _entry_path(_mm.load_registry().get(name))
            if held is None or not Path(held).exists() or placing.same_file(Path(held), gguf):
                continue
            action = (on_duplicate if on_duplicate != "ask"
                      else _prompt_duplicate_action([name], f"{gguf.name}: {reason}"))
            if action in ("skip", "alias"):
                out[gguf.resolve()] = (name, Path(held), action)
            break
    return out


def _store_loose_gguf_dir(first_parts: list[Path], store: str,
                          mmprojs: Optional[dict] = None,
                          skipped: Optional[list] = None,
                          placement: Optional[_Placement] = None,
                          twins: Optional[dict] = None) -> Optional[list[Path]]:
    """:func:`_place_loose_gguf_dir`, finished here unless the caller passes the
    *placement* it settles itself. A refusal or an error puts every file back."""
    if placement is not None:
        return _place_loose_gguf_dir(first_parts, store, mmprojs, skipped, placement, twins or {})
    own = _Placement()
    stored: Optional[list[Path]] = None
    try:
        stored = _place_loose_gguf_dir(first_parts, store, mmprojs, skipped, own, twins or {})
        if stored is not None:
            own.repoint()
    except BaseException:
        own.rollback()
        raise
    if stored is None:
        own.rollback()
    else:
        own.commit()
    return stored


def _place_loose_gguf_dir(first_parts: list[Path], store: str, mmprojs: Optional[dict],
                          skipped: Optional[list], placement: _Placement,
                          twins: dict) -> Optional[list[Path]]:
    """Bring every model in a directory-of-loose-ggufs import into MODELS_DIR
    before ``_add_local_gguf_dir`` registers them (mirrors its per-file loop).

    ``first_parts`` is one entry per independent model in the folder - but that
    list also includes any mmproj vision-projector file sitting in the same
    folder (``_find_model_units`` does not filter those out, since they are
    registered as their own model too). A projector is auto-attached to its
    model by _store_with_projector (find_sibling_mmproj), so calling the helper
    again on the projector's OWN entry would either re-move a file that is
    already gone (crash) or hit a false "already exists" collision against the
    copy that just landed next to its model (same name, different source
    directory). So: precompute, from the ORIGINAL on-disk layout, which entries
    are an unambiguous sibling of some OTHER entry in this same folder, and only
    "claim" a final path for those (they ride along with their model, at
    wherever their owner's call actually placed them) instead of transferring
    them a second time.

    Every OTHER entry falls into one of two buckets, resolved before any of
    them transfer:

      - An owner model, or an independent model nobody claims as anyone's
        projector: refuses (returns None) on a genuine name collision - a
        different file already using that name - exactly as before. That
        refusal is now checked for the WHOLE folder up front, so it can never
        strand an earlier entry already moved into MODELS_DIR and left
        unregistered.
      - A projector-shaped file (``"mmproj"`` in its own name) that nobody in
        the folder claims as their attached sibling: never refuses at all,
        via :func:`_store_standalone_projector` - the same reuse-or-rename
        leniency an attached projector gets from :func:`_projector_dest`.

    A claimed projector resolves to wherever an owner's call actually placed
    it, never to a path derived from its name. When no owner's call carried it
    it is stored on its own like an unclaimed one, and when it is gone from the
    folder without any owner having carried it, its entry keeps its old path
    (``_add_local_gguf_dir`` then reports it as no longer there).

    When *mmprojs* is given, it is filled with each model's new path mapped to
    the vision projector to record on its entry: the projector its own
    transfer attached, or, for a model that pairs with a projector another
    model's move already carried, that projector at its new location. Only a
    projector :func:`gguf_is_mmproj` accepts is recorded.

    A model whose name is held by a DIFFERENT file already in MODELS_DIR is
    left out of the result (it is reported on the console and its source stays
    where it is); when *skipped* is given, those entries of *first_parts* are
    appended to it, so the result pairs one-to-one with *first_parts* minus
    *skipped*, in order. A model whose identical copy is already in MODELS_DIR
    is kept in the result, pointing at that copy; so is a model in *twins*
    (:func:`_registered_twins`), pointing at its registered path. Both stay
    where they are.

    Returns the new first_parts list (paths now under MODELS_DIR), or None if
    a genuine collision, a disk-space shortfall, or a copy that verified
    corrupt means some transfer failed - the caller rolls *placement* back and
    aborts the whole import.
    """
    from rich.markup import escape

    present: dict = {}   # resolved source path -> its identical copy already in MODELS_DIR
    conflicting: set = set()
    projectors = {s.resolve() for s in map(find_sibling_mmproj, first_parts) if s is not None}
    for gguf in first_parts:
        if (not _mm.is_external_path(gguf) or gguf.resolve() in projectors
                or "mmproj" in gguf.name.lower()):
            continue
        twin = twins.get(gguf.resolve())
        if twin is not None:
            present[gguf.resolve()] = twin[1]
            console.print(f"[dim]{escape(gguf.name)} is already registered as "
                          f"{escape(twin[0])} with the same content; leaving the original "
                          "where it is.[/dim]")
            continue
        try:
            state = _models_dir_twin(gguf, placement)
        except RuntimeError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return None
        if state is None:
            continue
        if isinstance(state, Path):
            present[gguf.resolve()] = state
            console.print(f"[dim]{escape(gguf.name)} is already in the models folder "
                          "with the same content; using that copy and leaving the "
                          "original where it is.[/dim]")
        else:
            conflicting.add(gguf.resolve())
            console.print(f"[yellow]Skipping {escape(str(gguf))}: a different file "
                          f"named {escape(gguf.name)} is already in the models "
                          "folder.[/yellow]")
    if present or conflicting:
        rest = [g for g in first_parts
                if g.resolve() not in present and g.resolve() not in conflicting]
        moved = (_place_loose_gguf_dir(rest, store, mmprojs, None, placement, {})
                 if rest else [])
        if moved is None:
            return None
        landed_rest = iter(moved)
        out: list[Path] = []
        for g in first_parts:
            if g.resolve() in conflicting:
                if skipped is not None:
                    skipped.append(g)
                continue
            out.append(present[g.resolve()] if g.resolve() in present else next(landed_rest))
        return out

    claimed_sibling_of: dict = {}   # resolved mmproj path -> its first owning model
    paired_with: dict = {}          # resolved model path -> resolved mmproj path
    for owner in first_parts:
        sib = find_sibling_mmproj(owner)
        if sib is None:
            continue
        sib_r = sib.resolve()
        paired_with[owner.resolve()] = sib_r
        if any(sib_r == g.resolve() for g in first_parts):
            claimed_sibling_of.setdefault(sib_r, owner)

    def is_unclaimed_projector(gguf: Path) -> bool:
        return gguf.resolve() not in claimed_sibling_of and "mmproj" in gguf.name.lower()

    # Preflight every owner/independent-model entry before transferring any of
    # them, against MODELS_DIR AND against each other (claimed_names).
    claimed_names: dict = {}
    for gguf in first_parts:
        if gguf.resolve() in claimed_sibling_of or not _mm.is_external_path(gguf):
            continue
        if is_unclaimed_projector(gguf):
            continue
        conflict = _primary_name_collision(gguf, claimed_names, placement)
        if conflict is not None:
            console.print(f"[red]Cannot {store}: {escape(conflict)} already exists[/red]")
            return None

    new_parts: list[Optional[Path]] = [None] * len(first_parts)
    stored_of: dict = {}      # model's resolved source path -> its StoredModel
    carried_to: dict = {}     # projector's resolved source path -> where it landed
    recordable: dict = {}     # projector's resolved source path -> its verified mmproj

    for i, gguf in enumerate(first_parts):
        if gguf.resolve() in claimed_sibling_of:
            continue   # resolved below, once every owner in the folder has run
        if not _mm.is_external_path(gguf):
            new_parts[i] = gguf
            continue
        try:
            if is_unclaimed_projector(gguf):
                landed = carried_to.get(gguf.resolve())
                new_parts[i] = (landed if landed is not None
                                else _store_standalone_projector(gguf, store, placement))
            else:
                sib = find_sibling_mmproj(gguf)
                stored = _mm._store_with_projector(gguf, store, attached_projector_only=True,
                                                   placement=placement, follow=True)
                new_parts[i] = stored.path
                stored_of[gguf.resolve()] = stored
                if sib is not None and stored.attached_dest is not None:
                    carried_to.setdefault(sib.resolve(), stored.attached_dest)
                    if stored.mmproj is not None:
                        recordable.setdefault(sib.resolve(), stored.mmproj)
        except RuntimeError as e:
            # e: built from Path objects derived from the caller's own
            # filesystem paths - not restricted to a safe charset.
            console.print(f"[red]{escape(str(e))}[/red]")
            return None

    for i, gguf in enumerate(first_parts):
        if gguf.resolve() not in claimed_sibling_of:
            continue
        if not _mm.is_external_path(gguf):
            new_parts[i] = gguf
            continue
        landed = carried_to.get(gguf.resolve())
        if landed is not None:
            new_parts[i] = landed
        elif gguf.exists():
            try:
                placed = _store_standalone_projector(gguf, store, placement)
            except RuntimeError as e:
                console.print(f"[red]{escape(str(e))}[/red]")
                return None
            new_parts[i] = placed
            if gguf_is_mmproj(placed):
                recordable.setdefault(gguf.resolve(), placed)
        else:
            new_parts[i] = gguf

    if mmprojs is not None:
        for gguf, new in zip(first_parts, new_parts, strict=True):
            stored = stored_of.get(gguf.resolve())
            if stored is None:
                continue
            own = stored.mmproj
            if own is None:
                sib_r = paired_with.get(gguf.resolve())
                own = recordable.get(sib_r) if sib_r is not None else None
            if own is not None:
                mmprojs[new] = own

    return new_parts




_UNFINISHED_DOWNLOAD_PREFIX = "incomplete"


def _unfinished_gguf_reason(path: Path) -> Optional[str]:
    """A sentence saying *path* is a GGUF file that has not finished copying or
    downloading, or None when it is not evidently so.

    Evident means its header declares tensor data starting beyond the end of the
    file. A file cut inside its last tensor's data is not detected."""
    declared_min = _gguf_declared_min_size(path)
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if declared_min is not None and size < declared_min:
        return (f"looks like a GGUF file that has not finished copying "
                f"(only {size} of at least {declared_min} bytes present) - "
                "if it is still being copied or downloaded, wait for it to "
                "finish and try again.")
    return None


def _loose_media_files(candidates: list[Path], model_type: Optional[str]) -> list[Path]:
    """The files among *candidates* that ``add_local`` registers as image or video
    models for *model_type* (see ``_media_component_type``); none when
    *model_type* is a type that is not an image or video one. Each candidate that
    is not one is reported as skipped."""
    from rich.markup import escape

    media: list[Path] = []
    if model_type is not None and model_type not in _MEDIA_COMPONENT_TYPES:
        return media
    for k, candidate in enumerate(candidates, 1):
        _mm._import_status(f"Checking {candidate.name} ({k} of {len(candidates)})", log=False)
        if _media_component_type(candidate, model_type) is not None:
            media.append(candidate)
        else:
            console.print(f"[yellow]Skipped {escape(candidate.name)}:[/yellow] not an image or "
                          "video model localm recognises.")
    return media


def _skip_unusable_ggufs(first_parts: list[Path]) -> list[Path]:
    """*first_parts* without the GGUF files that cannot be registered
    (unsupported version, byte-swapped, importance matrix, unfinished copy or
    download); each skipped file is reported with its reason."""
    from rich.markup import escape

    usable: list[Path] = []
    for k, gguf in enumerate(first_parts, 1):
        _mm._import_status(f"Checking {gguf.name} ({k} of {len(first_parts)})", log=False)
        reason = gguf_unusable_reason(gguf) or _unfinished_gguf_reason(gguf)
        if reason is None and gguf.name.startswith(_UNFINISHED_DOWNLOAD_PREFIX):
            reason = ("its name starts with 'incomplete', which GPT4All gives a "
                      "download in progress. Add the file by its own path to "
                      "register it anyway.")
        if reason is None:
            usable.append(gguf)
        else:
            console.print(f"[yellow]Skipped {escape(gguf.name)}:[/yellow] {escape(reason)}")
    return usable


def _digest_for_add(gguf: Path, reg: dict, no_hash: bool,
                    fast: bool, label: Optional[str] = None,
                    recorded: Optional[RecordedDigests] = None
                    ) -> "tuple[Optional[str], Optional[int]]":
    """``(sha256, size)`` to register *gguf* with: neither under *no_hash*; only
    the size under *fast* (dedup on size alone); otherwise the hash, computed only
    when it can change the outcome: a path already registered needs none, and a
    file whose size no registered file has cannot be a copy of one, so it is
    registered without being read. When a registered file has the same size, the
    two are compared by hash (:func:`_backfill_same_size_digests` hashes the
    registered one when it has none).

    *recorded* holds the sha256 digests another localm install stored. When it
    holds a usable digest for *gguf* (``RecordedDigests.lookup``), that digest is
    returned without reading the file; the recorded value is trusted as the
    file's hash."""
    if no_hash:
        return None, None
    if fast:
        try:
            return None, gguf.stat().st_size
        except OSError:
            return None, None
    if find_aliases_by_path(gguf, reg):
        return None, None
    stored = recorded.lookup(gguf) if recorded is not None else None
    if stored is not None:
        _mm._import_status(
            f"Using the hash recorded by the other install for {gguf.name}"
            + (f" ({label})" if label else ""))
        return stored, None
    try:
        size = gguf.stat().st_size
    except OSError:
        return None, None
    twins = find_by_size(size, reg)
    if not twins:
        return None, None
    _backfill_same_size_digests(twins, reg, label, gguf.name)
    return _mm._hash_with_progress(gguf, label=label), None


def _backfill_same_size_digests(names: list[str], reg: dict,
                                label: Optional[str], against: str) -> None:
    """Hash the file of each registered entry in *names* that records no sha256
    and store the digest on every entry that names that file, so a content
    comparison with the file *against* can match."""
    by_path: dict = {}
    for n in names:
        entry = reg.get(n)
        path = _entry_path(entry) if isinstance(entry, dict) else None
        if isinstance(entry, dict) and path is not None and not entry.get("sha256"):
            by_path.setdefault(str(Path(path).resolve()), []).append((n, Path(path)))
    for owners in by_path.values():
        file = owners[0][1]
        digest = _mm._hash_with_progress(
            file, purpose=f"to compare with {against}", label=label)
        if not digest:
            continue

        def _store(r: dict, owners=owners, digest=digest) -> None:
            for n, _file in owners:
                e = r.get(n)
                if isinstance(e, dict) and not e.get("sha256"):
                    e["sha256"] = digest.lower()
        _mm.update_registry(_store)


def _add_local_gguf_dir(
    first_parts: list[Path],
    name: Optional[str],
    on_duplicate: str,
    no_hash: bool,
    fast: bool = False,
    model_type: Optional[str] = None,
    names: Optional[dict] = None,
    mmprojs: Optional[dict] = None,
    stats: Optional[dict] = None,
    total: Optional[int] = None,
    first_index: int = 1,
    recorded: Optional[RecordedDigests] = None,
    decided: Optional[dict] = None,
) -> bool:
    """Register every loose .gguf model in a folder (the *first_parts* list).

    Names each model after its filename stem (split GGUFs strip the
    ``-NNNNN-of-NNNNN`` suffix), de-duplicating collisions via
    ``_unique_registry_name``. A user-supplied ``-n`` name is only honoured for
    a single-model folder, since it cannot apply to many. Each file's type
    (llm / mmproj / embedding), architecture and expert count come from its own
    GGUF header; an explicit *model_type* overrides the type only. Returns
    True - the caller has already checked *first_parts* is non-empty.

    A duplicate answered with "copy" / "move" carries only the projector
    ``find_sibling_mmproj`` attaches (``attached_projector_only``). *names* maps
    a GGUF path to the name it registers under instead of its filename stem.
    *mmprojs* maps a GGUF path to the vision projector recorded on its entry
    when its type is one that takes a projector. An entry whose file an
    earlier model's move carried into MODELS_DIR (the projector that model
    attached, seen leaving the folder and appearing in MODELS_DIR during that
    model's registration) is registered where it landed; one whose new
    location was not seen is skipped with a message.

    Each model is announced as ``k of total`` (*first_index* is the first k,
    *total* defaults to the list length). *stats*, when given, counts the
    models left unregistered under ``declined``. *recorded* is passed to
    :func:`_digest_for_add`. *decided* maps a GGUF path to the answer already
    given for it when it is a duplicate, used instead of *on_duplicate*.
    """
    from rich.markup import escape

    use_given_name = bool(name) and len(first_parts) == 1
    carried_to: dict = {}   # resolved source path -> where an earlier move put it
    total = total if total is not None else len(first_parts)
    for k, gguf in enumerate(first_parts, first_index):
        if not gguf.exists():
            carried = carried_to.get(gguf.resolve())
            if carried is None or not carried.is_file():
                # gguf: a filename from the caller's own folder - not restricted
                # to a safe charset.
                console.print(f"[yellow]Skipped {escape(gguf.name)}: it is no "
                              f"longer in {escape(str(gguf.parent))}.[/yellow]")
                continue
            gguf = carried
        base = _gguf_model_stem(gguf)
        reg = _mm.load_registry()
        wanted = _sanitize_name(name) if use_given_name else (
            (names or {}).get(gguf) or base)
        answer = (decided or {}).get(gguf, on_duplicate)
        would_skip = answer == "skip" or (answer == "ask" and not can_prompt())
        model_name = ((_registered_name_for_file(reg, gguf, wanted) if would_skip else None)
                      or _unique_registry_name(reg, wanted))

        position = f"{k} of {total}"
        _mm._import_status(f"Registering {gguf.name} ({position})", log=False)
        digest, size = _digest_for_add(gguf, reg, no_hash, fast, label=position,
                                       recorded=recorded)

        detected_type, gmeta = _detect_local_model_type(gguf, is_gguf=True, is_hf=False)
        final_type = model_type if model_type is not None else detected_type
        sib = (find_sibling_mmproj(gguf)
               if answer in ("ask", "move") and _mm.is_external_path(gguf) else None)
        before = _gguf_names_in(_mm.MODELS_DIR) if sib is not None else set()
        done = _mm._register_with_dedup(
            model_name, gguf, "local", on_duplicate=answer,
            digest=digest, size=size,
            model_type=final_type,
            mmproj=((mmprojs or {}).get(gguf) if final_type in _PROJECTOR_TYPES else None),
            architecture=gmeta.get("architecture"),
            expert_count=gmeta.get("expert_count"),
            attached_projector_only=True,
        )
        if not done and stats is not None:
            stats["declined"] = stats.get("declined", 0) + 1
        if sib is not None and not sib.exists():
            stem = sib.stem.lower()
            landed = [n for n in _gguf_names_in(_mm.MODELS_DIR) - before
                      if n.lower() == sib.name.lower()
                      or re.fullmatch(re.escape(stem) + r"-\d+\.gguf", n.lower())]
            if len(landed) == 1:
                carried_to[sib.resolve()] = _mm.MODELS_DIR / landed[0]
    return True


def _store_and_add_gguf_dir(first_parts: list[Path], store: str, name: Optional[str],
                            on_duplicate: str, no_hash: bool, fast: bool,
                            model_type: Optional[str], *, names: Optional[dict] = None,
                            stats: Optional[dict] = None,
                            total: Optional[Callable[[int], int]] = None,
                            conflicts: Optional[list] = None) -> Optional[int]:
    """Bring the GGUF models *first_parts* into the models folder and register
    them; a model that does not end up registered is put back where it was.

    Returns how many of them there are to register (those left out because a
    different file holds their name, appended to *conflicts*, do not count), or
    None when a transfer failed and nothing was registered. *total* maps that
    count to the batch total shown while registering."""
    from rich.markup import escape

    conflicts = conflicts if conflicts is not None else []
    mmprojs: dict = {}
    twins = _registered_twins(first_parts, on_duplicate, no_hash, fast)
    placement = _Placement()
    try:
        stored = _mm._store_loose_gguf_dir(first_parts, store, mmprojs=mmprojs,
                                           skipped=conflicts, placement=placement, twins=twins)
        if stored is None:
            placement.rollback()
            return None
        try:
            placement.repoint()
        except (OSError, RuntimeError) as e:
            console.print(f"[red]The model registry could not be updated: {escape(str(e))}[/red]")
            placement.rollback()
            return None
        kept = [g for g in first_parts if g not in conflicts]
        landed = list(zip(kept, stored, strict=True))
        new_names = {new: names[old] for old, new in landed if names and old in names}
        decided: dict = {}
        for old, new in landed:
            twin = twins.get(old.resolve())
            if twin is not None:
                decided[new] = twin[2]
                if twin[2] == "alias":
                    new_names.setdefault(new, (names or {}).get(old) or _gguf_model_stem(old))
        if stored:
            _add_local_gguf_dir(
                stored, name, on_duplicate, no_hash, fast, model_type=model_type,
                names=new_names, mmprojs=mmprojs, stats=stats,
                total=total(len(stored)) if total else None, decided=decided)
        return len(stored)
    finally:
        placement.settle()


def _registered_name_for_file(reg: dict, gguf: Path, wanted: str) -> Optional[str]:
    """The name *gguf* is already registered under. Prefers the name an import
    of it would have chosen: *wanted* itself, or *wanted* with the ``-N``
    suffix :func:`_unique_registry_name` adds; otherwise any other name
    registered for the same path (a model the user renamed). None when the path
    is not registered. Used when a duplicate would only be skipped, so the file
    is reported as already registered instead of declined."""
    base = _sanitize_name(wanted)
    aliases = find_aliases_by_path(gguf, reg)
    for alias in aliases:
        if alias == base or re.fullmatch(re.escape(base) + r"-\d+", alias):
            return alias
    return aliases[0] if aliases else None


def _gguf_names_in(folder: Path) -> set:
    """Names of the ``.gguf`` files directly in *folder*; empty when it cannot
    be listed."""
    try:
        with os.scandir(folder) as entries:
            return {e.name for e in entries
                    if e.name.lower().endswith(".gguf") and e.is_file()}
    except OSError:
        return set()




_LLAMAFILE_SUFFIXES = frozenset({".llamafile", ".exe", ""})
_EXTRACT_CHUNK_BYTES = 1 << 20
_EXTRACT_EMIT_INTERVAL_S = 0.7


def _llamafile_ggufs(path: Path) -> list[str]:
    """Names of the ``.gguf`` members of *path* when it is a llamafile (a file
    named ``*.llamafile`` / ``*.exe`` / without extension that is also a ZIP
    archive); an empty list for any other file, including an unreadable one."""
    if path.suffix.lower() not in _LLAMAFILE_SUFFIXES:
        return []
    try:
        if not zipfile.is_zipfile(path):
            return []
        with open_capped_zip(path) as archive:
            return [i.filename for i in archive.infolist()
                    if not i.is_dir() and i.filename.lower().endswith(".gguf")]
    except (OSError, zipfile.BadZipFile, ValueError, NotImplementedError, RuntimeError):
        return []


class _ExtractProgress:
    """Progress for one unpacking: a Rich bar on the console, or sentinel frames
    when the GUI runs the command (LOCALM_PROGRESS_JSON=1)."""

    def __init__(self, label: str, total: int) -> None:
        self.label = label
        self.total = total
        self.done = 0
        self._last = 0.0
        self._gui = os.environ.get("LOCALM_PROGRESS_JSON") == "1"
        self._progress = None
        self._task = None

    def __enter__(self) -> "_ExtractProgress":
        if self._gui:
            _emit_progress(0, self.total, phase="extract", zero_is_unknown=True)
            return self
        from rich.markup import escape
        from rich.progress import (BarColumn, DownloadColumn, Progress, SpinnerColumn,
                                   TextColumn, TimeRemainingColumn)
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[dim]Extracting {task.description}[/dim]"),
            BarColumn(), DownloadColumn(), TimeRemainingColumn(),
            transient=True, console=console,
        )
        self._progress.__enter__()
        self._task = self._progress.add_task(escape(self.label), total=self.total or None)
        return self

    def advance(self, n: int) -> None:
        self.done += n
        if self._gui:
            now = time.monotonic()
            if now - self._last >= _EXTRACT_EMIT_INTERVAL_S:
                self._last = now
                _emit_progress(self.done, self.total, phase="extract")
        elif self._progress is not None:
            self._progress.update(self._task, advance=n)

    def __exit__(self, *exc) -> None:
        if self._gui:
            _emit_progress(self.done, self.total, phase="extract")
        elif self._progress is not None:
            self._progress.__exit__(*exc)


def _crc32_file(path: Path) -> int:
    crc = 0
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_EXTRACT_CHUNK_BYTES), b""):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _free_models_name(filename: str) -> Path:
    """``MODELS_DIR/filename``, or the first free ``<stem>-<n><suffix>`` beside it."""
    dest = _mm.MODELS_DIR / filename
    stem, suffix = Path(filename).stem, Path(filename).suffix
    n = 2
    while dest.exists():
        dest = _mm.MODELS_DIR / f"{stem}-{n}{suffix}"
        n += 1
    return dest


def _extract_gguf_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo,
                         source_name: str) -> "tuple[Path, Optional[str]]":
    """Unpack the GGUF member *info* of *archive* into the models folder under its
    base name; returns ``(path, sha256)``.

    The bytes go to a hidden ``.part`` file first and move into place only once
    the member read to its end (the ZIP checks its CRC) and starts with the GGUF
    magic. A file already at that name with the same bytes is reused (the sha256
    is None when the size and CRC alone matched); one with different bytes leaves
    the new copy under ``<stem>-<n>.gguf``. Raises RuntimeError, leaving no
    partial file, when the member name is unsafe, it is packed with anything but
    stored or deflate, the disk is too full, or the member is unreadable, short or
    not a GGUF."""
    import hashlib

    filename = _mm._safe_models_filename(PurePosixPath(info.filename).name)
    if filename is None:
        raise RuntimeError(f"{info.filename!r} in {source_name} is not a safe file name")
    if info.compress_type not in CAPPABLE_ZIP_METHODS:
        raise RuntimeError(f"{filename} in {source_name} is packed with a method localm "
                           "does not unpack")
    _mm.ensure_dirs()
    existing = _mm.MODELS_DIR / filename
    if (existing.is_file() and existing.stat().st_size == info.file_size
            and _crc32_file(existing) == info.CRC):
        return existing, None
    if not _mm._check_disk_space(_mm.MODELS_DIR, info.file_size):
        raise RuntimeError(
            f"Not enough disk space to extract {filename} into {_mm.MODELS_DIR}")
    part = _mm.MODELS_DIR / f".{filename}.part"
    digest = hashlib.sha256()
    written = 0
    try:
        part.unlink(missing_ok=True)
        with _ExtractProgress(filename, info.file_size) as progress, \
                archive.open(info) as src, open(part, "xb") as out:
            while True:
                chunk = src.read(_EXTRACT_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                progress.advance(len(chunk))
        if written != info.file_size:
            raise RuntimeError(f"{filename} came out {written} bytes, expected "
                               f"{info.file_size}")
        unusable = gguf_unusable_reason(part)
        if unusable is not None:
            raise RuntimeError(f"{filename} in {source_name} cannot be used: {unusable}")
        if not _has_gguf_magic(part):
            raise RuntimeError(f"{filename} in {source_name} is not a GGUF file")
        sha = digest.hexdigest()
        dest = existing
        while True:
            if dest.exists():
                if _mm._sha256_file(dest) == sha:
                    part.unlink()
                    return dest, sha
                dest = _free_models_name(filename)
            try:
                placing.put_new(part, dest)
                return dest, sha
            except FileExistsError:
                continue
    except (zipfile.BadZipFile, zlib.error, EOFError, OSError, NotImplementedError) as e:
        raise RuntimeError(f"Could not extract {filename} from {source_name}: {e}") from e
    finally:
        try:
            part.unlink()
        except OSError:
            pass


def _add_local_llamafile(path: Path, name: Optional[str], on_duplicate: str,
                         model_type: Optional[str]) -> bool:
    """Unpack the GGUF model of a llamafile into the models folder and register it.

    Members whose name contains ``mmproj`` are projectors: a verified one is
    attached to the model when the llamafile holds a single model. *name* applies
    only to a single model. Returns False, registering nothing, when a member
    cannot be extracted."""
    from rich.markup import escape

    with open_capped_zip(path) as archive:
        members = [i for i in archive.infolist()
                   if not i.is_dir() and i.filename.lower().endswith(".gguf")]
        models = [i for i in members if "mmproj" not in i.filename.lower()]
        projectors = [i for i in members if "mmproj" in i.filename.lower()]
        if not models:
            console.print(f"[red]Not a model:[/red] {escape(path.name)} holds a projector "
                          "but no model.")
            return False
        console.print(f"[dim]{escape(path.name)} is a llamafile; extracting its model "
                      f"into {escape(str(_mm.MODELS_DIR))}...[/dim]")
        try:
            model_files = [_extract_gguf_member(archive, i, path.name) for i in models]
            projector_files = [_extract_gguf_member(archive, i, path.name)
                               for i in projectors] if len(models) == 1 else []
            if projectors and len(models) > 1:
                console.print(f"[yellow]{escape(path.name)} holds several models; its "
                              "projector is not attached to any of them.[/yellow]")
        except RuntimeError as e:
            console.print(f"[red]{escape(str(e))}[/red]")
            return False
    mmproj = next((f for f, _ in projector_files if gguf_is_mmproj(f)), None)
    if projector_files and mmproj is None:
        console.print(f"[yellow]The projector in {escape(path.name)} is not a GGUF "
                      "vision projector; not attached.[/yellow]")
    registered_any = False
    for file, digest in model_files:
        model_name = _sanitize_name(name) if (name and len(model_files) == 1) \
            else _gguf_model_stem(file)
        detected, meta = _detect_local_model_type(file, is_gguf=True, is_hf=False)
        effective = model_type if model_type is not None else detected
        registered_any = _mm._register_with_dedup(
            model_name, file, "local", on_duplicate=on_duplicate,
            digest=digest or _mm._hash_with_progress(file), model_type=effective,
            mmproj=mmproj if effective in _PROJECTOR_TYPES else None,
            architecture=meta.get("architecture"),
            expert_count=meta.get("expert_count"),
        ) or registered_any
    return registered_any


def _register_ollama_blob(
    blob_path: Path,
    model_name: str,
    *,
    on_duplicate: str,
    model_type: str,
    store: Optional[str],
    projector: Optional[Path] = None,
    architecture: Optional[str] = None,
    expert_count: Optional[int] = None,
    stored_projectors: Optional[dict] = None,
) -> bool:
    """Register one Ollama model blob (and its *projector* blob, when given) under
    *model_name*, first copying or moving them into the models folder when *store*
    is set. *stored_projectors* maps a projector's source path to its path in the
    models folder: a projector already stored for an earlier model is reused, and
    a newly stored one is added. Returns False when nothing was registered; see
    ``add_local``."""
    from rich.markup import escape

    blob_unusable = gguf_unusable_reason(blob_path)
    if blob_unusable is not None:
        console.print(f"[red]Not a usable model:[/red] {escape(str(blob_path))}\n"
                      f"{escape(blob_unusable)}")
        return False
    digest = blob_path.name.removeprefix("sha256-") \
        if blob_path.name.startswith("sha256-") else None
    placement = _Placement()
    source = projector
    stored_here = False
    try:
        if store and projector is not None and _mm.is_external_path(projector):
            known = (stored_projectors or {}).get(projector)
            if known is not None:
                projector = known
            else:
                projector = _mm._store_with_projector(
                    projector, store, placement=placement, follow=True).path
                placement.repoint()
                stored_here = True
        return _mm._register_with_dedup(
            model_name, blob_path, "ollama",
            on_duplicate=on_duplicate, digest=digest, model_type=model_type,
            mmproj=projector, architecture=architecture, expert_count=expert_count,
            store=store, placement=placement,
        )
    except _TransferRefused as e:
        console.print(f"[red]{escape(str(e))}[/red]")
        return False
    except (RuntimeError, OSError) as e:
        if not store:
            raise
        console.print(f"[red]{escape(str(e))}[/red]")
        return False
    finally:
        placement.settle()
        if (stored_here and projector is not None and stored_projectors is not None
                and projector.exists()):
            stored_projectors[source] = projector


_OLLAMA_MODEL_LAYER = "application/vnd.ollama.image.model"
_OLLAMA_PROJECTOR_LAYER = "application/vnd.ollama.image.projector"


class _OllamaModel(NamedTuple):
    name: str
    blob: Path
    projector: Optional[Path]


def _ollama_root(p: Path) -> Optional[Path]:
    """The Ollama model store *p* denotes: *p* when it holds ``manifests`` and
    ``blobs`` folders, ``p/models`` when that does (the ``~/.ollama`` folder);
    else None."""
    for cand in (p, p / "models"):
        try:
            if (cand / "manifests").is_dir() and (cand / "blobs").is_dir():
                return cand
        except OSError:
            continue
    return None


def _ollama_layer_blob(blobs: Path, layers: list, media_type: str):
    """``(blob_path, problem)`` for the first *layers* entry of *media_type*:
    the blob in *blobs* when its digest is well formed and the file exists,
    else None and the reason. ``(None, None)`` when there is no such layer."""
    for layer in layers:
        if not isinstance(layer, dict) or layer.get("mediaType") != media_type:
            continue
        digest = layer.get("digest")
        blob_name = digest.replace(":", "-") if isinstance(digest, str) else ""
        if not _OLLAMA_BLOB_RE.fullmatch(blob_name):
            return None, "a layer has a malformed digest"
        blob = blobs / blob_name
        if not blob.is_file():
            return None, f"the blob {blob_name[:19]}... is missing"
        return blob, None
    return None, None


def _scan_ollama_root(root: Path):
    """``(models, problems)`` for an Ollama model store.

    One model per manifest (``manifests/<registry>/<owner>/<model>/<tag>``) whose
    model layer is a GGUF file in ``blobs``, named ``<model>-<tag>`` (``<owner>-``
    in front for any owner other than ``library``), lowercased. The projector
    layer is attached only when its blob is a GGUF vision projector. *problems*
    lists one sentence per manifest that could not be registered."""
    import json as _json

    manifests = root / "manifests"
    blobs = root / "blobs"
    models: list[_OllamaModel] = []
    problems: list[str] = []
    try:
        tag_files = sorted(f for f in manifests.rglob("*") if f.is_file())
    except OSError:
        return models, problems
    for tag_file in tag_files:
        parts = tag_file.relative_to(manifests).parts
        if len(parts) < 3:
            continue
        try:
            manifest = _json.loads(tag_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        layers = manifest.get("layers") if isinstance(manifest, dict) else None
        if not isinstance(layers, list):
            continue
        owner = [] if parts[1] == "library" or len(parts) == 3 else list(parts[1:-2])
        label = "-".join(owner + [parts[-2], parts[-1]]).lower().replace(" ", "-")
        blob, problem = _ollama_layer_blob(blobs, layers, _OLLAMA_MODEL_LAYER)
        if blob is None:
            if problem:
                problems.append(f"{label}: {problem}")
            continue
        blob_unusable = gguf_unusable_reason(blob)
        if blob_unusable is not None:
            problems.append(f"{label}: {blob_unusable}")
            continue
        if not _has_gguf_magic(blob):
            problems.append(f"{label}: the model is not a GGUF file")
            continue
        projector, proj_problem = _ollama_checked_projector(blobs, layers)
        if proj_problem:
            problems.append(f"{label}: no vision projector attached, {proj_problem}")
        models.append(_OllamaModel(label, blob, projector))
    return models, problems


def _ollama_checked_projector(blobs: Path, layers: list):
    """``(projector_blob, problem)`` for the projector layer in *layers*: the blob
    when it is a GGUF vision projector, else None and the reason. ``(None, None)``
    when there is no projector layer."""
    projector, problem = _ollama_layer_blob(blobs, layers, _OLLAMA_PROJECTOR_LAYER)
    if problem:
        return None, problem
    if projector is not None and not (_has_gguf_magic(projector) and gguf_is_mmproj(projector)):
        return None, "its projector layer is not a GGUF projector"
    return projector, None


def _ollama_manifest_projector(manifest_dir: Path, blob: Path) -> Optional[Path]:
    """The vision projector blob of the tag in *manifest_dir* whose model layer is
    *blob* (a file in the store's ``blobs`` folder), or None when that tag has no
    usable projector. A projector that is present but unusable is reported."""
    import json as _json
    from rich.markup import escape

    try:
        tag_files = sorted(f for f in manifest_dir.iterdir() if f.is_file())
    except OSError:
        return None
    for tag_file in tag_files:
        try:
            manifest = _json.loads(tag_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        layers = manifest.get("layers") if isinstance(manifest, dict) else None
        if not isinstance(layers, list):
            continue
        model_blob, _problem = _ollama_layer_blob(blob.parent, layers, _OLLAMA_MODEL_LAYER)
        if model_blob != blob:
            continue
        projector, problem = _ollama_checked_projector(blob.parent, layers)
        if problem:
            console.print(f"[yellow]No vision projector attached:[/yellow] {escape(problem)}")
        return projector
    return None


def _add_local_ollama_root(
    root: Path,
    name: Optional[str],
    on_duplicate: str,
    model_type: Optional[str],
    store: Optional[str],
) -> Optional[bool]:
    """Register every GGUF model in an Ollama model store (see
    ``_scan_ollama_root``). A manifest sharing a blob with one registered earlier
    in the same scan becomes an alias of it; manifests with a projector go first. *name* applies only when the store
    holds one model. Returns True when anything was registered, False when
    nothing could be, and None when the folder holds no Ollama manifest at all
    (so the caller treats it as an ordinary folder)."""
    from rich.markup import escape

    models, problems = _scan_ollama_root(root)
    if not models and not problems:
        return None
    for problem in problems:
        console.print(f"[yellow]Skipped part of the Ollama store:[/yellow] {escape(problem)}")
    if not models:
        console.print(f"[red]Not a model:[/red] no GGUF model found in the Ollama "
                      f"store {escape(str(root))}")
        return False
    models.sort(key=lambda m: m.projector is None)
    registered_any = False
    first_name_for_blob: dict = {}
    stored_projectors: dict = {}
    for model in models:
        wanted = _sanitize_name(name) if (name and len(models) == 1) else model.name
        model_name = _unique_registry_name(_mm.load_registry(), wanted)
        earlier = first_name_for_blob.get(model.blob)
        if earlier is not None:
            registered_any = alias_model(earlier, model_name) or registered_any
            continue
        detected, meta = _detect_local_model_type(
            model.blob, is_gguf=False, is_hf=False, is_blob=True)
        effective = model_type if model_type is not None else detected
        ok = _register_ollama_blob(
            model.blob, model_name, on_duplicate=on_duplicate,
            model_type=effective, store=store,
            projector=model.projector if effective == "llm" else None,
            architecture=meta.get("architecture"),
            expert_count=meta.get("expert_count"),
            stored_projectors=stored_projectors,
        )
        if ok:
            first_name_for_blob[model.blob] = model_name
        registered_any = ok or registered_any
    return registered_any


def _add_local_jan(
    root: Path,
    name: Optional[str],
    on_duplicate: str,
    no_hash: bool,
    fast: bool,
    model_type: Optional[str],
    store: Optional[str],
) -> Optional[bool]:
    """Register every model in a Jan model store (see ``scan_jan_models``), each
    in place under its Jan id (the author and file stem, joined with ``-``), with
    its projector recorded on the entry. *name* applies only to a store holding
    one model. Returns True when anything was registered, False when nothing
    could be, and None when the folder holds no Jan model at all (so the caller
    treats it as an ordinary folder). A copy or move, requested with ``store`` or
    as the answer to a duplicate, is refused: Jan names every weights file
    ``model.gguf``. A duplicate under ``ask`` is skipped."""
    from rich.markup import escape

    models, problems = scan_jan_models(root)
    if not models and not problems:
        return None
    if store or on_duplicate in ("copy", "move"):
        console.print(
            f"[red]Cannot {store or on_duplicate} models out of the Jan model store[/red] "
            f"({escape(str(root))}): every file in it is named model.gguf and the "
            "names would collide in the models folder. Register them in place "
            "(leave out --store, and do not answer a duplicate with copy or move).")
        return False
    if on_duplicate == "ask":
        console.print("[dim]Jan models are registered in place, so a duplicate is skipped "
                      "(pass --on-duplicate alias or register to change that).[/dim]")
        on_duplicate = "skip"
    for problem in problems:
        console.print(f"[yellow]Skipped part of the Jan model store:[/yellow] {escape(problem)}")
    if not models:
        console.print(f"[red]Not a model:[/red] no usable model in the Jan model store "
                      f"{escape(str(root))}")
        return False
    registered_any = False
    for k, model in enumerate(models, 1):
        reg = _mm.load_registry()
        wanted = _sanitize_name(name) if (name and len(models) == 1) else model.model_id
        model_name = _unique_registry_name(reg, wanted)
        position = f"{k} of {len(models)}"
        _mm._import_status(f"Registering {model.model_id} ({position})", log=False)
        digest, size = _digest_for_add(model.weights, reg, no_hash, fast, label=position)
        detected, meta = _detect_local_model_type(model.weights, is_gguf=True, is_hf=False)
        effective = model_type if model_type is not None else detected
        registered_any = _mm._register_with_dedup(
            model_name, model.weights, "local", on_duplicate=on_duplicate,
            digest=digest, size=size, model_type=effective,
            mmproj=model.projector if effective in _PROJECTOR_TYPES else None,
            architecture=meta.get("architecture"),
            expert_count=meta.get("expert_count"),
        ) or registered_any
    return registered_any


def _add_local_hub_cache(
    root: Path,
    hub: HubCacheScan,
    name: Optional[str],
    on_duplicate: str,
    no_hash: bool,
    fast: bool,
    model_type: Optional[str],
    store: Optional[str],
) -> bool:
    """Register the models of a Hugging Face hub cache (see ``scan_hub_cache``).

    Each repository registers from the snapshot folder, never from ``blobs``:
    as one HF model when the snapshot is a HuggingFace model directory, else its
    GGUF files, a repo with a single non-projector GGUF taking the repo id as its
    name (a repo with several keeps each file's stem). *name* applies only when
    the cache holds one repository. A move into the models folder is refused
    because it would break the cache's links. Returns True when anything was
    registered or was already registered."""
    from rich.markup import escape

    if store == "move":
        console.print(
            f"[red]Cannot move models out of the Hugging Face cache[/red] "
            f"({escape(str(root))}): the cache would be left with broken links. "
            "Use copy, or register them in place.")
        return False
    only_repo = len(hub.units) == 1
    registered_any = False
    unusable = hub.empty_repos
    found = 0
    for unit in hub.units:
        repo_name = _sanitize_name(name) if (name and only_repo) else _sanitize_name(unit.repo_id)
        if _is_hf_model_dir(unit.snapshot):
            found += 1
            registered_any = add_local(
                str(unit.snapshot), _unique_registry_name(_mm.load_registry(), repo_name),
                on_duplicate=on_duplicate, no_hash=no_hash, fast=fast,
                model_type=model_type, store=store,
            ) or registered_any
            continue
        first_parts, _hf = _find_model_units(unit.snapshot, max_depth=_import_max_depth())
        first_parts = _skip_unusable_ggufs(first_parts)
        if not first_parts:
            why = explain_unsupported_model(unit.snapshot)
            if why is None:
                unusable += 1
            else:
                console.print(f"[yellow]Skipped {escape(unit.repo_id)}:[/yellow] {escape(why)}")
            continue
        found += 1
        models = [g for g in first_parts if "mmproj" not in g.name.lower()]
        names = {models[0]: repo_name} if len(models) == 1 else None
        if store:
            landed = _store_and_add_gguf_dir(
                first_parts, store, None, on_duplicate, no_hash, fast, model_type, names=names)
            if landed is None:
                return False
            registered_any = landed > 0 or registered_any
            continue
        registered_any = _add_local_gguf_dir(
            first_parts, None, on_duplicate, no_hash, fast,
            model_type=model_type, names=names,
        ) or registered_any
    if unusable:
        console.print(f"[dim]Skipped {unusable} Hugging Face cache repo(s) with no "
                      "downloaded model files.[/dim]")
    if not found:
        console.print(f"[red]Not a model:[/red] no usable model in the Hugging Face "
                      f"cache {escape(str(root))}")
        return False
    return registered_any


def add_local(
    path_str: str,
    name: Optional[str] = None,
    on_duplicate: str = "ask",
    no_hash: bool = False,
    fast: bool = False,
    model_type: Optional[str] = None,
    store: Optional[str] = None,
) -> bool:
    """Register a local .gguf / HF dir / Ollama blob. Returns True on a successful
    registration or a benign no-op (alias / interactively-skipped duplicate), False
    when the path is not a usable model OR when nothing was actually registered -
    a real name/content conflict declined interactively, or refused because there
    was no terminal to ask - so `localm pull <path>`/`localm add` can set their
    exit code accurately.

    *model_type* None (the default) means "detect it": the type is resolved
    deterministically from hard metadata (GGUF -> llm, HF config.json architectures)
    and falls back to the 'unknown' sentinel rather than a silent 'llm'. Pass an
    explicit MODEL_TYPES value to force it. A lone .safetensors file is not a model
    on its own: if it sits inside an HF model dir that directory is registered
    instead, otherwise it is rejected with a precise, actionable reason.

    *store* is ``"copy"``, ``"move"``, or ``None`` (default: register in place).
    When set and the path is OUTSIDE <data dir>/models, the file/dir is brought
    into managed storage and registered there, so the model is treated exactly
    like a pulled model afterward. A failure (name collision, no disk space,
    copy corrupted, an interrupt) is a hard failure of the whole call: a
    requested --store never falls back to registering the ORIGINAL external
    path, and the file is left, or put back, where it was. The same holds for a
    duplicate that is skipped or aliased: it is asked about before anything is
    transferred (see ``_register_with_dedup``).
    """
    from rich.markup import escape

    p = logical_model_path(Path(path_str))
    if not p.exists():
        console.print(f"[red]Not found:[/red] {escape(path_str)}")
        return False

    away = models_folder.not_connected_text(_data_folder()) if store else ""
    if away:
        console.print(f"[red]{escape(away)}[/red]")
        return False

    # Ollama model store (holds manifests/ and blobs/) -> every GGUF model in it
    ollama_root = _ollama_root(p)
    if ollama_root is not None:
        outcome = _add_local_ollama_root(ollama_root, name, on_duplicate, model_type, store)
        if outcome is not None:
            return outcome

    # Ollama manifest directory -> resolve to actual GGUF blob
    ollama = _resolve_ollama_manifest(p)
    if ollama is not None:
        blob_path, suggested = ollama
        # Sanitize the user-supplied -n name through the same filter
        # sync_models_dir uses, so a '../evil' or 'a/b' name can never become a
        # raw registry key.
        model_name = _sanitize_name(name) if name else suggested
        effective = model_type if model_type is not None else "llm"
        return _register_ollama_blob(
            blob_path, model_name, on_duplicate=on_duplicate,
            model_type=effective, store=store,
            projector=(_ollama_manifest_projector(p, blob_path)
                       if effective == "llm" else None),
        )

    # A llamafile (an executable with a ZIP of its weights appended) is unpacked
    # into the models folder; the model inside cannot be registered in place.
    if p.is_file() and _llamafile_ggufs(p):
        return _add_local_llamafile(p, name, on_duplicate, model_type)

    # Refuse the localm data directory (and its models root): its config.json is
    # the app's settings file, not a model config, so registering it would poison
    # the registry and make the loader choke on a non-model directory.
    if p in {_mm.HOME_DIR.resolve(), _mm.MODELS_DIR.resolve()}:
        console.print(
            f"[red]That is the localm data folder, not a model:[/red] {escape(str(p))}\n"
            "Point at a .gguf file or a specific model directory."
        )
        return False

    from localm.inference.engine import _is_hf_dir
    is_gguf = p.is_file() and p.suffix.lower() == ".gguf"
    is_hf   = _is_hf_model_dir(p)  # config.json AND real weights/tokenizer, not a GGUF repo
    is_blob = p.is_file() and p.name.startswith("sha256-")  # raw Ollama blob by path

    # A lone .safetensors file is not loadable on its own: llama.cpp loads .gguf,
    # and the HF backend loads a DIRECTORY (config.json + weights/tokenizer). If
    # the file sits inside a real HF model dir, register that DIRECTORY
    # (deterministic type detection below then classifies it); otherwise reject
    # with a precise, actionable reason instead of the bare "Not a model".
    media_type = None
    if (p.is_file() and p.suffix.lower() in _MEDIA_FILE_SUFFIXES + _CHECKPOINT_SUFFIXES
            and not (is_gguf or is_hf or is_blob)):
        media_type = _media_component_type(p, model_type)
    if media_type is not None:
        if model_type is None:
            model_type = media_type
    elif p.is_file() and p.suffix.lower() == ".safetensors" and not (is_gguf or is_hf or is_blob):
        parent = p.parent
        if _is_hf_dir(str(parent)):
            p = parent
            is_hf = True
        else:
            explanation = explain_unsupported_model(parent)
            if explanation is not None:
                console.print(f"[red]Not a model:[/red] {escape(str(p))}\n{escape(explanation)}")
                return False
            console.print(
                f"[red]Incomplete model:[/red] {escape(str(p))}\n"
                "A .safetensors weight file loads only as part of a HuggingFace model "
                "directory. Point at the model's folder (the one holding config.json "
                "plus a tokenizer), or use a single-file .gguf."
            )
            return False

    # A folder of models (not itself an HF model dir or an Ollama manifest):
    # register every GGUF and every HF model dir found up to import_max_depth
    # levels down, the way sync_models_dir does for the models folder. An HF dir
    # goes through this function again as a single model, so store, dedup and
    # type detection are the same as for `localm add <hf dir>`. An HF dir (is_hf)
    # falls through to the dir-as-one-model path below; a folder holding no
    # model falls through to the "Not a model" message.
    if p.is_file() and (is_gguf or is_blob):
        unusable = gguf_unusable_reason(p) or _unfinished_gguf_reason(p)
        if unusable is not None:
            console.print(f"[red]Not a usable model:[/red] {escape(str(p))}\n{escape(unusable)}")
            return False
    if p.is_dir() and not is_hf:
        _mm._import_status(f"Scanning {p} for models")
        hub = scan_hub_cache(p)
        if hub is not None:
            return _add_local_hub_cache(
                p, hub, name, on_duplicate, no_hash, fast, model_type, store)
        jan_root = find_jan_models_root(p)
        if jan_root is not None:
            outcome = _add_local_jan(
                jan_root, name, on_duplicate, no_hash, fast, model_type, store)
            if outcome is not None:
                return outcome

    recorded: Optional[RecordedDigests] = None
    if p.is_dir() and not is_hf and not store and not no_hash and not fast:
        other_home = find_localm_home(p)
        if other_home is not None:
            recorded, problem = recorded_digests(other_home, _entry_path)
            if problem is not None:
                console.print(f"[yellow]Found another localm install in {escape(str(other_home))} "
                              f"but {escape(problem)}; hashing its files instead.[/yellow]")
            else:
                _mm._import_status(
                    f"Found another localm install in {other_home}: reusing the hashes "
                    f"it recorded for {len(recorded)} file(s)")

    max_depth = _import_max_depth()
    if p.is_dir() and not is_hf:
        first_parts, hf_dirs, media_candidates = _scan_model_units(p, max_depth=max_depth)
        found = len(first_parts)
        media_files = _loose_media_files(media_candidates, model_type)
        media_note = f", {len(media_files)} image or video model file(s)" if media_files else ""
        _mm._import_status(
            f"Found {found} GGUF file(s), {len(hf_dirs)} Hugging Face folder(s){media_note} in {p}")
        first_parts = _skip_unusable_ggufs(first_parts)
        refused = found - len(first_parts) + len(media_candidates) - len(media_files)
        if first_parts or hf_dirs or media_files:
            only_one = len(first_parts) + len(hf_dirs) + len(media_files) == 1
            registered_any = False
            names_before = set(_mm.load_registry())
            stats: dict = {}
            conflicts: list = []
            n_gguf = len(first_parts)
            if first_parts and store:
                verb = "Moving" if store == "move" else "Copying"
                _mm._import_status(
                    f"{verb} {len(first_parts)} GGUF file(s) into the models folder")
                landed = _store_and_add_gguf_dir(
                    first_parts, store, name if only_one else None, on_duplicate, no_hash,
                    fast, model_type, stats=stats, conflicts=conflicts,
                    total=lambda n: n + len(hf_dirs) + len(media_files))
                if landed is None:
                    return False
                n_gguf, registered_any = landed, landed > 0
            elif first_parts:
                registered_any = _add_local_gguf_dir(
                    first_parts, name if only_one else None, on_duplicate, no_hash,
                    fast, model_type=model_type, stats=stats,
                    total=n_gguf + len(hf_dirs) + len(media_files), recorded=recorded,
                )
            units = n_gguf + len(hf_dirs) + len(media_files)
            for k, unit in enumerate(hf_dirs + media_files, n_gguf + 1):
                _mm._import_status(f"Registering {unit.name} ({k} of {units})")
                wanted = (_sanitize_name(name) if (name and only_one)
                          else unit.name if unit.is_dir() else unit.stem)
                reg = _mm.load_registry()
                would_skip = on_duplicate == "skip" or (on_duplicate == "ask" and not can_prompt())
                external_store = bool(store) and _mm.is_external_path(unit)
                reuse = (would_skip and not external_store) or (
                    store == "move" and external_store)
                hf_name = ((_registered_name_for_file(reg, unit, wanted) if reuse else None)
                           or _unique_registry_name(reg, wanted))
                done = add_local(
                    str(unit), hf_name,
                    on_duplicate=on_duplicate, no_hash=no_hash, fast=fast,
                    model_type=model_type, store=store,
                )
                if not done:
                    stats["declined"] = stats.get("declined", 0) + 1
                registered_any = done or registered_any
            added = len(set(_mm.load_registry()) - names_before)
            declined = stats.get("declined", 0)
            already = max(units - added - declined, 0)
            declined += len(conflicts)
            because = (f" ({len(conflicts)} because a different file with the same name "
                       "is already in the models folder)" if conflicts else "")
            _mm._import_status(
                f"Done: {added} registered, {already} already registered, "
                f"{declined} skipped or refused{because}, {refused} not usable",
                summary=True)
            return registered_any

    if not (is_gguf or is_hf or is_blob or media_type):
        detail = explain_unsupported_model(p)
        if detail is None:
            detail = ("Expected a .gguf file or a HuggingFace model directory "
                      "(config.json plus weights or a tokenizer).")
            if p.is_dir():
                detail += (f" Looked {max_depth} folder level(s) deep; point at a "
                           "folder closer to the model, or raise 'import_max_depth'.")
        detail = escape(detail)
        console.print(f"[red]Not a model:[/red] {escape(str(p))}\n{detail}")
        return False

    # A directly-supplied split-GGUF part (e.g. `localm add big-00002-of-00002.gguf`)
    # must be normalised: llama.cpp needs *-00001-of-N to load the whole set, so the
    # registry key drops the -NNNNN-of-NNNNN suffix (-> "big") and the stored path
    # points at the first part. Mirrors the folder branch (_add_local_gguf_dir) and
    # the read-time normalisation in get_model_info.
    split_base: Optional[str] = None
    if is_gguf:
        split = _SPLIT_GGUF_RE.match(p.name)
        if split and split_gguf_parts(p.name):
            split_base = split.group("stem")
            first = first_split_part(p.name)
            if first != p.name:
                first_path = p.parent / first
                if first_path.is_file():
                    p = first_path

    # Sanitize the user-supplied -n name: never let '../evil' or 'a/b' become a
    # raw registry key. p.stem is already path-component-safe. Computed BEFORE
    # any store/move (the move preserves the filename, so the value is identical
    # either way) so the collision check below and the eventual registration
    # agree on the exact same name.
    hub_repo = hub_snapshot_repo_id(p) if p.is_dir() else None
    model_name = _sanitize_name(name) if name else (
        split_base or (_sanitize_name(hub_repo) if hub_repo
                       else p.name if p.is_dir() else p.stem))
    kind = "hf" if is_hf else "local"

    size: Optional[int] = None
    if is_blob:
        digest = p.name.removeprefix("sha256-")
    elif no_hash or p.is_dir():
        digest = None   # HF dirs are identified by path only
    elif fast:
        # --fast: skip the full-file SHA, dedup on size alone (cheap stat).
        digest = None
        try:
            size = p.stat().st_size
        except OSError:
            size = None
    else:
        digest, size = _digest_for_add(p, _mm.load_registry(), False, False)

    # Resolve an unspecified type deterministically (GGUF -> llm, HF config.json ->
    # architectures, else 'unknown') instead of silently defaulting to 'llm'.
    # gguf_metadata is captured regardless of whether model_type needed detecting -
    # an explicit --type override changes what label the model gets, not whether
    # its own header is worth reading.
    detected_type, gguf_metadata = _detect_local_model_type(
        p, is_gguf=is_gguf, is_hf=is_hf, is_blob=is_blob)
    type_user_set = model_type is not None and (
        model_type != detected_type or _registered_with_another_type(p, digest, model_type))
    if model_type is None:
        model_type = detected_type

    registered = _mm._register_with_dedup(
        model_name, p, kind, on_duplicate=on_duplicate, digest=digest, size=size, model_type=model_type,
        architecture=gguf_metadata.get("architecture"), expert_count=gguf_metadata.get("expert_count"),
        type_user_set=type_user_set, store=store,
    )
    if registered and not p.exists():
        entry_path = _entry_path(_mm.load_registry().get(model_name))
        p = Path(entry_path) if entry_path is not None else p
    if registered and is_hf:
        cannot_load = hf_folder_refusal(p)
        if cannot_load is not None:
            from localm.inference import backend_registry
            descriptor = backend_registry.backend_for(str(p))
            if descriptor is not None:
                cannot_load = backend_registry.refusal_for(descriptor, str(p))
        if cannot_load is not None:
            console.print("[yellow]Registered, but localm cannot load it:[/yellow] "
                          f"{escape(cannot_load)}")
    return registered




def show_shortcuts() -> None:
    table = Table(title="Popular Models", header_style="bold cyan")
    table.add_column("Shortcut", style="bold")
    table.add_column("HuggingFace repo")
    table.add_column("Approx. size", justify="right", style="dim")

    for shortcut, spec in MODEL_SHORTCUTS.items():
        repo = spec.split(":")[0]
        table.add_row(shortcut, repo, _SHORTCUT_SIZES.get(shortcut, "?"))

    console.print(table)
    console.print("\n[dim]Download with:[/dim] [bold]localm pull <shortcut>[/bold]")

