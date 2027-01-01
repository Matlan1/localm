# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Settings schema: typed metadata for every configurable value.

Attaches per-field metadata (widget, label, help, group, allowed values, secret
flag, when-it-applies, owner) so the settings page can render the right control
- a dropdown for a fixed set of choices, free text for URLs, a folder picker for
directories, a masked input for secrets - and so each plugin can contribute its
own section.

`owner` records which surface a setting belongs to ("core" or a plugin scope).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Optional

from localm import sampler_values

# Sanity ceiling for a gpu_split_indices entry: an index above it is a config
# error (typo or malicious PATCH), never a legitimate one. It bounds the ctypes
# tensor_split allocation this value eventually drives in
# discover.apply_gpu_split - uncapped, [0, 500000] would attempt a
# 500,001-element allocation before the native loader is ever invoked.
# discover.resolve_gpu_split re-applies the same ceiling at read time, since a
# hand-edited config.json bypasses this write-time check entirely.
#
# Also the ceiling for main_gpu_index: both values land in the same
# ctypes.c_int32 main_gpu field (llamacpp/_structs.py) before
# llama_model_load_from_file, and discover.resolve_main_gpu_index re-applies
# this ceiling at read time too.
MAX_GPU_SPLIT_INDEX = 127

# Sanity ceiling for cors_origins: a longer browser-origin allowlist is a config
# error (garbage input or a malformed import), not a real deployment. Without
# a cap the raw list is handed straight to starlette's CORSMiddleware
# (allow_origins) and to the membership-tested _cors_allowlist in
# localm/inference/http_server.py, both scanned on relevant requests.
MAX_CORS_ORIGINS = 500

# Sanity ceiling for allowed_hosts, the same as for cors_origins.
MAX_ALLOWED_HOSTS = 500


class Widget:
    TEXT     = "text"       # free-form single line (urls, names)
    TEXTAREA = "textarea"   # free-form multi line
    NUMBER   = "number"
    TOGGLE   = "toggle"     # boolean
    SELECT   = "select"     # fixed set of choices (see .options)
    PATH     = "path"       # a file path (free text + file picker)
    FOLDER   = "folder"     # a directory (free text + folder picker)
    SECRET   = "secret"     # masked; never returned in plaintext
    LIST     = "list"       # list of strings (e.g. domains)
    PATHLIST = "pathlist"   # list of folder paths (row editor + folder picker)
    HIDDEN   = "hidden"     # a config value managed elsewhere (e.g. the Plugins
                            # page), NOT rendered as a settings control


class Applies:
    LIVE      = "live"        # takes effect immediately
    NEXT_LOAD = "next_load"   # on the next model load
    RESTART   = "restart"     # needs a server restart


_PRIVACY = ["privacy", "log", "full"]
_PRIVACY_INHERIT = ["", "privacy", "log", "full"]   # "" = inherit the global mode
# Embedding pooling choices, default first (see config.py embedding_pooling).
# Spelled out here rather than imported so this module stays free of the
# inference stack. Pinned to embedder.POOLING_CHOICES by
# test_embedding_pooling_options_match_the_embedder.
_EMBEDDING_POOLING = ["mean", "auto", "cls", "last", "none"]
# Sidebar wordmark treatments (see config.py logo_style). Shared by the web GUI
# logo picker and the desktop launcher; kept here so PATCH /v1/config validates.
LOGO_STYLE_IDS = ["local-m", "loca-lm", "localm"]
# Interface languages the web GUI ships. "en" is built into the app; every
# other id must have a static/i18n/<id>.json catalog. Pinned to the GUI's own
# LANGUAGES registry by test_language_ids_match_the_gui_registry.
LANGUAGE_IDS = ["en", "de", "es", "fr"]
# The views of the Settings page (see config.py settings_view).
SETTINGS_VIEW_IDS = ["basic", "advanced", "custom"]
# How much explanation the Settings page shows (see config.py settings_help).
SETTINGS_HELP_IDS = ["off", "short", "full"]
GPU_CHOICE_FOLLOWS = ["card", "number"]
# One name in settings_custom: a letter for the kind (f field, m media field,
# t speech field, p field of an added plugin, r hand-built setting, c card), ":" and
# its name. An added plugin names its settings freely.
_SETTINGS_ITEM_RE = re.compile(r"[a-z]:[^\x00-\x1f\x7f]{1,200}")
_SETTINGS_CUSTOM_MAX = 1000
# Chat avatars (user_avatar / model_avatar_default / model_avatar_overrides, see
# config.py). A value is "", a short emoji/text glyph, or a raster data URI -
# never a URL or path. See test_avatar_value_rejects_url_or_path.
_AVATAR_DATA_URI_RE = re.compile(r"^data:image/(png|jpeg|gif|webp);base64,", re.IGNORECASE)
_AVATAR_MAX_DATA_URI_LEN = 200_000
_AVATAR_MAX_GLYPH_LEN = 16
# chat_background (see config.py): "" or a raster data URI, same mime set as an
# avatar but a much larger cap - a wallpaper is downscaled client-side to a
# bigger edge than an avatar (see helpers.js fileToBackgroundDataUri) and
# encoded as JPEG, not PNG. See test_background_value_rejects_oversized_data_uri.
_BACKGROUND_MAX_DATA_URI_LEN = 3_000_000
# How much of a REJECTED chat_background value to echo back in its error
# message. See test_background_value_rejects_a_huge_garbage_string_without_reflecting_it.
_BACKGROUND_ERROR_PREVIEW_LEN = 200
# user_name (see config.py): a plain display string, never rendered as markup
# (chat.js's el() sets it via textContent). Capped so it cannot overflow the
# message-row layout.
_USER_NAME_MAX_LEN = 64


class Tier:
    """Who may write a setting: OWNER = an ADMIN caller only; CONFIG_WRITE = any
    key holding the config:write scope."""
    OWNER = "owner"
    CONFIG_WRITE = "config-write"
    ALL = frozenset({OWNER, CONFIG_WRITE})


@dataclass
class SettingField:
    key: str
    widget: str
    label: str
    help: str = ""
    group: str = "General"
    owner: str = "core"                  # "core" or a plugin scope (see scopes.py)
    options: Optional[list] = None       # for SELECT
    # For a SELECT that also accepts a boolean, as ``(false_option,
    # true_option)``. A boolean (or its 1/0 and "true"/"false" spellings) is
    # mapped to that pair, so a config.json holding `true`, a `localm config
    # <key> true`, and an API client sending JSON true are all accepted. An
    # exact option always wins first, so "on"/"off" are read as modes rather
    # than as booleans. Pairs with config.py's own read-side normalisation -
    # see REMOTE_IMAGE_LEGACY_BOOL, the single definition of the mapping.
    legacy_bool: Optional[tuple] = None
    applies: str = Applies.LIVE
    secret: bool = False
    # Privilege tier, required on every field (Tier.OWNER or Tier.CONFIG_WRITE).
    # Tier.OWNER: a non-ADMIN caller may neither SEE this field in the schema nor
    # WRITE it via PATCH /v1/config. Distinct from `owner` above, which only
    # records the plugin section a setting belongs to.
    tier: str = field(kw_only=True)
    # Engine/plugin STATE, not a setting: validate_update has no schema for what
    # is INSIDE it and stores what it is given VERBATIM (the container tail of
    # the HIDDEN branch in _validate_one). Its real write surface lives elsewhere
    # and enforces a STRONGER gate, so a non-ADMIN config:write caller must not
    # reach it through the generic PATCH /v1/config. WRITE-gated only: unlike
    # admin_only the value stays readable (see engine_managed_keys).
    engine_managed: bool = False
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    # An external link shown under the field's help text, as (url, label). Opens
    # in the caller's own browser tab (target=_blank), never embedded in-app.
    link: Optional[tuple] = None
    # A GET route answering {"models": [...], "problem": str}: the GUI offers
    # the ids in the text box, which still takes anything typed.
    suggest: str = ""

    @property
    def admin_only(self) -> bool:
        """True when only an owner (ADMIN) caller may see or set this field."""
        return self.tier == Tier.OWNER

    def __post_init__(self):
        if self.tier not in Tier.ALL:
            raise ValueError(f"{self.key}: tier must be one of {sorted(Tier.ALL)}, "
                             f"got {self.tier!r}")

    def to_json(self) -> dict:
        d = {
            "key": self.key, "widget": self.widget, "label": self.label,
            "help": self.help, "group": self.group, "owner": self.owner,
            "applies": self.applies, "secret": self.secret,
        }
        if self.admin_only:
            d["admin_only"] = True
        if self.engine_managed:
            d["engine_managed"] = True
        if self.options is not None:
            d["options"] = self.options
        if self.link is not None:
            d["link"] = {"url": self.link[0], "label": self.link[1]}
        if self.suggest:
            d["suggest"] = self.suggest
        for attr in ("min", "max", "step"):
            v = getattr(self, attr)
            if v is not None:
                d[attr] = v
        return d


# Full schema for the current core config (see localm/config.py DEFAULT_CONFIG).
# Order = display order. `owner != "core"` flags keys that migrate to a plugin.
CORE_FIELDS: list = [
    # ---- Engine ----
    # admin_only: this key names WHICH NATIVE CODE THE SERVER LOADS INTO ITSELF.
    # _loader.py reads it and hands the resolved dir to ctypes.CDLL(), ahead of
    # the bundled localm-llama-runtime wheel, so a file placed there WINS. Unlike
    # comfy_launch_cmd (which spawns a subprocess) this is arbitrary native code
    # IN-PROCESS, with no subprocess boundary: compute_devices() /
    # has_max_devices() in discover.py reach it before any worker spawns.
    SettingField("binary_dir", Widget.FOLDER, "llama.cpp binary folder",
                 "Folder of your own llama.cpp build, with llama.dll and the ggml libraries. "
                 "Blank uses the installed one, and its path is shown.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.OWNER),
    # HIDDEN: both are written by `localm setup-llama` (--tag / --rollback) and
    # read back by doctor and the bug reporter. There is no settings-form widget
    # for them because setting one WITHOUT re-provisioning leaves the config and
    # the installed binaries disagreeing; the CLI moves the pin and installs in
    # one step.
    #
    # admin_only: the pin selects WHICH NATIVE BUILD is downloaded and then
    # loaded in-process. It cannot name an arbitrary path or host (the repo is
    # fixed, and the asset is checksum-verified), but it can hold an install on
    # a specific older upstream build.
    SettingField("llama_runtime_pin", Widget.HIDDEN, "Pinned llama.cpp build",
                 "Release tag setup-llama installs (e.g. 'b10355'). Blank uses "
                 "the build localm confirmed; 'latest' tracks upstream's newest, "
                 "untested. Set with `localm setup-llama --tag`, not here.",
                 group="Engine", applies=Applies.LIVE, tier=Tier.OWNER),
    # NOT engine_managed: that flag means PLUGIN STATE specifically (`plugins`,
    # `plugins_enabled`). The two flags are DISJOINT gates - admin_only also
    # hides a value from a non-owner, engine_managed only refuses the write - so
    # carrying both would narrow reads. admin_only is the gate for this key.
    SettingField("llama_runtime_history", Widget.HIDDEN, "Runtime build history",
                 "Builds provisioned on this machine, newest last. Recorded by "
                 "setup-llama so `--rollback` knows what to return to.",
                 group="Engine", tier=Tier.OWNER),
    SettingField("start_model", Widget.TEXT, "Model at start",
                 "The model that loads when you start LocaLM without naming one. \"The last one "
                 "loaded\" is the chat model loaded last, by you or by a program. \"None, I pick "
                 "one myself\" starts without a model.",
                 group="Engine", tier=Tier.CONFIG_WRITE),
    SettingField("last_model", Widget.HIDDEN, "Model loaded last",
                 "The chat model loaded last, kept while \"Model at start\" is \"The last one "
                 "loaded\".",
                 group="Engine", engine_managed=True, tier=Tier.CONFIG_WRITE),
    # Help text in this schema names another setting rather than placing it
    # ("below", "above"): .settings-fields is a TWO-COLUMN grid (style.css), so
    # the next field renders to the RIGHT, not below.
    # max is a sanity bound, not a capability claim: large enough for any real
    # long-context model, small enough to keep an absurd value from reaching the
    # native ctypes layer unbounded.
    SettingField("n_ctx", Widget.NUMBER, "Context window (initial)",
                 "Tokens of history a model starts with. The window grows when a chat needs more, "
                 "up to \"Context window (max)\", or as memory allows while \"Auto-size context "
                 "from VRAM\" is on.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=512, max=1048576,
                 step=512, tier=Tier.CONFIG_WRITE),
    SettingField("n_ctx_max", Widget.NUMBER, "Context window (max)",
                 "The most the window may grow to. 0 is no limit. Used only while \"Auto-size "
                 "context from VRAM\" is off; with it on, free graphics memory and RAM set the "
                 "limit.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=1048576,
                 step=512, tier=Tier.CONFIG_WRITE),
    SettingField("n_ctx_grow", Widget.NUMBER, "Context growth step",
                 "When the window fills, it expands by this many tokens at a time.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=256, max=1048576,
                 step=256, tier=Tier.CONFIG_WRITE),
    SettingField("ctx_auto", Widget.TOGGLE, "Auto-size context from VRAM",
                 "Sets the largest window from the free graphics memory and RAM, and checks again "
                 "as a chat grows. Off uses \"Context window (max)\".",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    # Label carries "(next load)" because the Live tuning card in the SAME nav
    # group has its own "GPU layers (running model)" (index.html) - two controls
    # of the same name, one persisted and one immediate, and the settings search
    # box indexes both under the same words.
    SettingField("n_gpu_layers", Widget.NUMBER, "GPU layers (next load)",
                 "How many layers of a model run on the graphics card. 999 is all. 99 is as many "
                 "as fit while \"Auto-size GPU layers from VRAM\" is on, else all. Lower it if "
                 "memory runs out.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=999, tier=Tier.CONFIG_WRITE),
    SettingField("n_cpu_moe", Widget.NUMBER, "MoE expert layers on CPU",
                 "Mixture-of-Experts models: how many layers keep their expert weights in RAM. "
                 "With 0, LocaLM moves only as many as needed when it sizes GPU layers itself, "
                 "else none.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=999, tier=Tier.CONFIG_WRITE),
    SettingField("ctx_reserve", Widget.NUMBER, "Context window (minimum)",
                 "Every model keeps at least this many tokens of context usable, if the model and "
                 "\"Context window (max)\" allow. MoE models keep more experts in RAM for it. The "
                 "coder asks for 32768.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=1048576,
                 step=1024, tier=Tier.CONFIG_WRITE),
    SettingField("unload_for_room", Widget.SELECT, "Unload other models to make room",
                 "For idle models whose memory a new one needs. \"Always\" unloads them. \"Ask "
                 "me\" and \"Never\" keep them, so the new one is slower. A manual switch then "
                 "asks. Another LocaLM's model always asks first.",
                 group="Engine", applies=Applies.LIVE,
                 options=["always", "ask", "never"], tier=Tier.CONFIG_WRITE),
    SettingField("moe_cache_mib", Widget.NUMBER, "MoE expert GPU cache (MB)",
                 "Mixture-of-Experts models: graphics memory for the most used experts kept in "
                 "RAM. 0 is off. No effect while the model is read from disk (\"Memory-map model "
                 "files\"), but the memory stays reserved.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=262144, tier=Tier.CONFIG_WRITE),
    SettingField("cpu_threads", Widget.NUMBER, "Processor cores for models",
                 "Processor cores a model uses for the part computed there. 0 is automatic: the "
                 "fast cores of this PC. Fewer leave more of the PC free, too many make it "
                 "slower.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0, max=512, tier=Tier.CONFIG_WRITE),
    SettingField("use_mmap", Widget.SELECT, "Memory-map model files",
                 "\"Automatic\" reads from disk if part of the model runs on the processor or it "
                 "may not fit in RAM, and warns if that is slow. \"On\" always reads from disk, "
                 "\"Off\" loads it all into memory first.",
                 group="Engine", applies=Applies.NEXT_LOAD,
                 options=["auto", "on", "off"], tier=Tier.CONFIG_WRITE),
    SettingField("kv_cache_type", Widget.SELECT, "KV cache type",
                 "q8_0 stores the context in about half the memory of f16, so nearly twice as "
                 "much fits. Replies are slightly slower. It needs flash attention. f16 is the "
                 "default.",
                 group="Engine", applies=Applies.NEXT_LOAD,
                 options=["f16", "q8_0"], tier=Tier.CONFIG_WRITE),
    SettingField("n_gpu_layers_auto", Widget.TOGGLE, "Auto-size GPU layers from VRAM",
                 "With \"GPU layers (next load)\" at 99, puts as many layers on the graphics card "
                 "as fit and runs the rest on the processor. So a model that is too large still "
                 "loads.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("gguf_unpin_host_weights", Widget.TOGGLE,
                 "Prevent freezing while large models load",
                 "Turn it on if the desktop freezes while a large model loads. Reading the prompt "
                 "is then several times slower. Replies stay as fast.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("mtp_enabled", Widget.TOGGLE, "Multi-Token Prediction (MTP)",
                 "Some models can guess several tokens ahead. This makes some faster and others "
                 "slower, and LocaLM pauses it where it is slower. Used only while \"Drafts\" is "
                 "\"Like the MTP switch\".",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("mtp_draft_tokens", Widget.NUMBER, "MTP draft tokens",
                 "How many tokens MTP guesses per step when it is on. More pays off when most "
                 "guesses are accepted.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=1, max=3, tier=Tier.CONFIG_WRITE),
    SettingField("spec_source", Widget.SELECT, "Drafts",
                 "What guesses the next words, which the model then checks. A smaller model is "
                 "the one set as \"Draft model\".",
                 group="Engine", applies=Applies.NEXT_LOAD,
                 options=["", "off", "mtp", "ngram", "draft"], tier=Tier.CONFIG_WRITE),
    SettingField("spec_draft_tokens", Widget.NUMBER, "Draft tokens per step",
                 "The most tokens guessed per step by \"Repeats of earlier text\" or \"A smaller "
                 "model\". Blank uses 8; a smaller model takes fewer if faster. Models with "
                 "recurrent layers use at most 4.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=1, max=16, tier=Tier.CONFIG_WRITE),
    SettingField("spec_draft_model", Widget.TEXT, "Draft model",
                 "The smaller model for \"A smaller model\" under \"Drafts\", by name or GGUF "
                 "path. It needs the same vocabulary.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.OWNER),
    SettingField("parallel_slots", Widget.SELECT, "Parallel requests",
                 "How many requests one GGUF model answers at once. They share its context "
                 "window. \"Automatic\" is 4 or fewer. While drafting is switched on, it is "
                 "always 1.",
                 group="Engine", applies=Applies.NEXT_LOAD,
                 options=["auto"] + [str(n) for n in range(1, 17)], tier=Tier.CONFIG_WRITE),
    SettingField("diffusion_steps", Widget.NUMBER, "Diffusion steps",
                 "Steps per reply for diffusion language models such as Dream and LLaDA. More "
                 "steps give better text and a slower reply. Blank uses 128, or the reply length "
                 "if shorter.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=1, max=4096, tier=Tier.CONFIG_WRITE),
    SettingField("diffusion_max_tokens", Widget.NUMBER, "Diffusion reply length",
                 "Length of a reply from a diffusion language model, in tokens. It is always "
                 "filled, so longer is slower. Limited to 2048, by \"Max tokens per reply\" and "
                 "by the room the prompt leaves.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=16, max=4096, tier=Tier.CONFIG_WRITE),
    # VRAM reserved beyond model weights for the KV cache's compute buffers and
    # llama.cpp's graph/scratch allocations, deducted before GPU layers or
    # context are auto-sized.
    SettingField("vram_overhead_mb", Widget.NUMBER, "VRAM kept free (MB)",
                 "Graphics memory kept free for the context and working buffers a model needs "
                 "while it runs. A value too low can crash LocaLM or freeze the graphics driver.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=256, step=128, tier=Tier.CONFIG_WRITE),
    # HIDDEN: rendered by a dedicated Main GPU selector in the Live Tuning card
    # (populated from GET /api/gpus), not the generic settings form - a plain
    # number box would not show device names/VRAM. Still accepted by PATCH
    # /v1/config (and `localm config main_gpu_index N`) like any other field.
    SettingField("main_gpu_index", Widget.HIDDEN, "Main GPU",
                 "The only GPU used for models, pictures, video and music, unless "
                 "Split across GPUs names some. Blank spreads models over every GPU.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=0,
                 max=MAX_GPU_SPLIT_INDEX, tier=Tier.CONFIG_WRITE),
    # HIDDEN: rendered by a "Split across GPUs" checkbox row next to the Main
    # GPU selector (populated from GET /api/gpus), not the generic settings
    # form - same reasoning as main_gpu_index above. Still accepted by PATCH
    # /v1/config and `localm config gpu_split_indices 0,1` like any other field.
    # The help-length cap is enforced over the WHOLE schema, HIDDEN fields
    # included. Each card's share follows its free VRAM at load time unless GPU
    # split ratios pins exact weights.
    SettingField("gpu_split_indices", Widget.HIDDEN, "Split across GPUs",
                 "Device indices a model may use: 2+ split it across them, 1 keeps "
                 "a GGUF chat model on that card only. Blank still spreads a model "
                 "over every GPU by free VRAM.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("gpu_choice_follows", Widget.HIDDEN, "When graphics cards change places",
                 "What stays when your graphics cards get other numbers: card or number.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("gpu_choice", Widget.HIDDEN, "Names of the chosen graphics cards",
                 "Written by localm to notice when a GPU number stands for another card.",
                 group="Engine", engine_managed=True, tier=Tier.CONFIG_WRITE),
    # HIDDEN: rendered by a ratio-weight input beside each checked device in
    # the "Split across GPUs" row (settings-perf.js renderGpuSplitRatioRow),
    # not the generic settings form - same reasoning as gpu_split_indices
    # above. Still accepted by PATCH /v1/config and `localm config
    # gpu_split_ratios 3,1` like any other field.
    SettingField("gpu_split_ratios", Widget.HIDDEN, "GPU split ratios",
                 "Optional relative weight per device in Split across GPUs "
                 "(same order/length). Blank sizes each card's share from its "
                 "free VRAM at load time, or equally when free VRAM cannot be read.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    # HIDDEN, like the GPU knobs above: rendered by a dedicated "Max resident
    # models" number input in the Live Tuning card (settings-perf.js
    # setupResidencyControls), not the generic settings form. Still accepted
    # by PATCH /v1/config and `localm config max_resident_models 2` like any
    # other field. HIDDEN also routes it to the explicit branch in
    # _validate_one - a Widget.NUMBER field whose default is None derives
    # want_int=False and would store a cap of 2 as 2.0.
    SettingField("max_resident_models", Widget.HIDDEN, "Max resident models",
                 "How many models stay loaded at once. Blank lets free VRAM decide (a model "
                 "loads alongside others only when it provably fits). 1 keeps one "
                 "model only when Unload other models to make room is always.",
                 group="Engine", applies=Applies.NEXT_LOAD, min=1, tier=Tier.CONFIG_WRITE),
    # HIDDEN: rendered by a "Pinned models" text input beside the one above
    # (same Live Tuning card, same setupResidencyControls), not the generic
    # settings form - a plain comma-separated field, no picker, since a pin
    # protects a model by name whether or not it happens to be resident right
    # now. Still accepted by PATCH /v1/config and `localm config pinned_models
    # a,b` like any other field.
    SettingField("pinned_models", Widget.HIDDEN, "Pinned models",
                 "Model names that are never evicted to make room for another. "
                 "Pinning only protects an already-loaded model; it never loads "
                 "one. Blank pins nothing.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.CONFIG_WRITE),
    SettingField("model_autoswitch", Widget.SELECT, "Model autoswitch",
                 "When LocaLM may switch to another of your models by itself. A chat that always "
                 "uses the same model never switches.",
                 group="Models",
                 options=["off", "image", "ask", "loaded", "auto", "eager"], tier=Tier.CONFIG_WRITE),
    SettingField("idle_unload_seconds", Widget.NUMBER, "Idle model unload (s)",
                 "Unloads a model after this many seconds without a request, which frees its "
                 "memory. 0 is never. The next message loads it again.",
                 group="Engine", min=0, step=30, tier=Tier.CONFIG_WRITE),
    # The five timeout fields below share one sentence shape, so the panel reads
    # as one family and a difference between two of them stays visible.
    SettingField("gguf_load_timeout_s", Widget.NUMBER, "GGUF load timeout (s)",
                 "Seconds a GGUF model may take to load before it counts as hung and is "
                 "cancelled. Raise it only for a huge model on a slow drive.",
                 group="Timeouts", min=10, step=60, tier=Tier.CONFIG_WRITE),
    # The label names the format, like the other load/first-token timeouts: a
    # bare "First-token timeout" reads on screen as the global one. The timer
    # covers reading the whole prompt rather than emitting one token, so on CPU,
    # with most layers off the GPU, or with a very long prompt, a legitimate
    # first token can take minutes.
    SettingField("gguf_first_token_timeout_s", Widget.NUMBER,
                 "GGUF first-token timeout (s)",
                 "Seconds without progress before the first word of a reply until the model "
                 "counts as hung. Reading a long prompt is progress. 0 is no limit. The coder has "
                 "none.",
                 group="Timeouts", min=0, step=60, tier=Tier.CONFIG_WRITE),
    SettingField("gguf_token_timeout_s", Widget.NUMBER,
                 "GGUF between-token timeout (s)",
                 "Seconds without a new word in a reply that has started, until the model counts "
                 "as hung. 0 is no limit. The coder has none.",
                 group="Timeouts", min=0, step=30, tier=Tier.CONFIG_WRITE),
    SettingField("hf_load_timeout_s", Widget.NUMBER,
                 "HuggingFace load timeout (s)",
                 "Seconds a Hugging Face model may take to load before it counts as hung and is "
                 "cancelled. Raise it only for a huge model on a slow drive.",
                 group="Timeouts", min=10, step=60, tier=Tier.CONFIG_WRITE),
    SettingField("hf_first_token_timeout_s", Widget.NUMBER,
                 "HuggingFace first-token timeout (s)",
                 "Hugging Face models: seconds without progress before the first word until the "
                 "model counts as hung. Each layer the prompt passes counts. 0 is no limit. The "
                 "coder has none.",
                 group="Timeouts", min=0, step=60, tier=Tier.CONFIG_WRITE),
    SettingField("hf_embed_timeout_s", Widget.NUMBER,
                 "HuggingFace embed timeout (s)",
                 "Hugging Face models: seconds one request for embeddings or reranking may take "
                 "before it counts as hung. Raise it if you often embed large batches.",
                 group="Timeouts", min=10, step=60, tier=Tier.CONFIG_WRITE),
    # The cap is low because a HuggingFace embed runs one text at a time with no
    # batching, so request cost is linear in the batch size.
    SettingField("hf_embed_max_texts", Widget.NUMBER,
                 "HuggingFace embed batch cap (texts)",
                 "Hugging Face models: the most texts in one embeddings request. Most of them do "
                 "one text at a time, so a large request is slow.",
                 group="Timeouts", min=1, step=1, tier=Tier.CONFIG_WRITE),
    SettingField("hf_embed_max_chars", Widget.NUMBER,
                 "HuggingFace embed batch cap (characters)",
                 "Hugging Face models: the most characters in one embeddings request, all texts "
                 "together.",
                 group="Timeouts", min=1, step=1000, tier=Tier.CONFIG_WRITE),
    SettingField("import_max_depth", Widget.NUMBER, "Folder import depth",
                 "How many folder levels are searched when you add a folder or the models folder "
                 "is scanned. 1 is the folder itself, 2 adds subfolders. The models folder scan "
                 "always searches at least 2.",
                 group="Models", min=1, max=10, step=1, tier=Tier.CONFIG_WRITE),
    # ---- Chat (the DEFAULTS every chat starts from) ----
    # The GUI's per-chat "parameters" drawer OVERRIDES any of these for a single
    # conversation; a blank field there inherits the value here. So this section is
    # "set your chat defaults", the drawer is "fine-tune this one chat".
    SettingField("chat_system_prompt", Widget.TEXTAREA, "Default system prompt",
                 "Instructions every new chat starts with. The \"System prompt\" of a chat "
                 "replaces them; leave that blank to use these. Empty means none.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("chat_system_prompt_for_keys", Widget.TOGGLE, "System prompt also for other keys",
                 "On: chats on the page with a key that cannot open Settings start with this "
                 "prompt too, and whoever has the key can read it. Other programs send their own.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    SettingField("thinking", Widget.SELECT, "Thinking",
                 "Whether a model thinks before it answers. Off is faster, on helps with hard "
                 "questions. Only for models that can do it. Counts in chats, not in the coder.",
                 group="Chat", owner="chat", options=["auto", "on", "off"],
                 tier=Tier.CONFIG_WRITE),
    SettingField("temperature", Widget.NUMBER, "Temperature",
                 "Randomness of replies. Lower is more focused; higher is more "
                 "varied and creative.",
                 group="Chat", owner="chat", min=0, max=2, step=0.05, tier=Tier.CONFIG_WRITE),
    SettingField("top_p", Widget.NUMBER, "Top-p (nucleus sampling)",
                 "Picks only from the most likely tokens whose probabilities add up to this "
                 "share. 1 turns it off.",
                 group="Chat", owner="chat", min=0, max=1, step=0.05, tier=Tier.CONFIG_WRITE),
    SettingField("top_k", Widget.NUMBER, "Top-k",
                 "Picks only from this many of the most likely tokens at each step. 0 turns it "
                 "off.",
                 group="Chat", owner="chat", min=0, step=1, tier=Tier.CONFIG_WRITE),
    SettingField("repeat_penalty", Widget.NUMBER, "Repeat penalty",
                 "Higher values mean less repetition. 1 turns it off. Requests that write code "
                 "use \"Coding repeat penalty\".",
                 group="Chat", owner="chat", min=0, step=0.05, tier=Tier.CONFIG_WRITE),
    SettingField("coding_repeat_penalty", Widget.NUMBER, "Coding repeat penalty",
                 "Like \"Repeat penalty\", for the coder, requests with tools and code models, "
                 "unless they send their own. 1 is off. More than 1 can damage code, like the dot "
                 "in self.name.",
                 group="Chat", owner="chat", min=0, step=0.05, tier=Tier.CONFIG_WRITE),
    # The optional samplers: no field of their own on the settings page.
    SettingField("dry_multiplier", Widget.HIDDEN, "DRY strength",
                 "Stops the model from repeating phrases. 0 is off; 0.8 is a "
                 "good start. Counts in this app's chat, localm run and chat "
                 "jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dry_base", Widget.HIDDEN, "DRY growth",
                 "How fast the penalty grows with the length of the repeat.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dry_allowed_length", Widget.HIDDEN, "DRY repeats allowed",
                 "Repeats of up to this many tokens are free.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dry_penalty_last_n", Widget.HIDDEN, "DRY looks back (tokens)",
                 "How far back DRY looks. -1 is the whole context window.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dry_sequence_breakers", Widget.HIDDEN, "DRY starts counting anew after",
                 "Texts a repeat is never counted across, as a JSON list.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("xtc_probability", Widget.HIDDEN, "XTC chance",
                 "Now and then skips the most likely words, for less predictable "
                 "text. 0 is off. Counts in this app's chat, localm run and chat "
                 "jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("xtc_threshold", Widget.HIDDEN, "XTC threshold",
                 "Skips only words at least this likely. With more than 0.5 XTC is off.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("min_p", Widget.HIDDEN, "Min-p",
                 "Drops words less likely than this share of the best one. Not "
                 "set, GGUF models use 0.05; 0 is no cut. Counts in this app's "
                 "chat, localm run and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("typical_p", Widget.HIDDEN, "Typical-p",
                 "Keeps words of ordinary likelihood. 1 is off. Counts in this "
                 "app's chat, localm run and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("top_n_sigma", Widget.HIDDEN, "Top-n-sigma",
                 "Keeps words within this many standard deviations of the best "
                 "one. 0 or less is off. Counts in this app's chat, localm run "
                 "and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dynatemp_range", Widget.HIDDEN, "Dynamic temperature range",
                 "Varies the temperature by up to this much, higher where the "
                 "model is unsure. 0 is off. Counts in this app's chat, localm "
                 "run and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("dynatemp_exponent", Widget.HIDDEN, "Dynamic temperature curve",
                 "How the temperature follows the model's uncertainty.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("adaptive_target", Widget.HIDDEN, "Adaptive-p target",
                 "Prefers words of this likelihood. A negative value is off. Counts in "
                 "this app's chat, localm run and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("adaptive_decay", Widget.HIDDEN, "Adaptive-p decay",
                 "How slowly Adaptive-p reacts to the words before.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("mirostat", Widget.HIDDEN, "Mirostat",
                 "Holds the surprise level steady: 1 or 2 is the version, 0 is "
                 "off. Counts in this app's chat, localm run and chat jobs.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("mirostat_tau", Widget.HIDDEN, "Mirostat target",
                 "The surprise level Mirostat aims at.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("mirostat_eta", Widget.HIDDEN, "Mirostat rate",
                 "How quickly Mirostat corrects itself.",
                 group="Chat", owner="chat", tier=Tier.CONFIG_WRITE),
    SettingField("max_tokens", Widget.NUMBER, "Max tokens per reply",
                 "The longest reply, in tokens. Thinking counts too, so models that think need "
                 "plenty of room. It stops runaway replies and is not a target. 0 is no limit. "
                 "Programs that use tools: only when changed.",
                 group="Chat", owner="chat", min=0, step=1, tier=Tier.CONFIG_WRITE),
    SettingField("chat_tool_grammar", Widget.TOGGLE,
                 "Keep tool calls in the chat correctly formatted",
                 "Makes sure the web requests of a model in the chat have the right format. Other "
                 "text and thinking are not affected. Only for local models that can do this.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    SettingField("chat_web_max_lookups", Widget.NUMBER,
                 "Web lookups per message",
                 "The most web searches and page reads for one message or one run of a job. They "
                 "also stop on repeats or two rounds with nothing new. 0 is no limit, but a job "
                 "ends after 100 rounds.",
                 group="Chat", owner="chat", min=0, max=100, step=1,
                 applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    SettingField("chat_style_note", Widget.TOGGLE,
                 "Add the chat style note",
                 "Asks the model to answer directly and to call itself \"I\", in LocaLM's chat "
                 "and the terminal chat. Requests from other programs are not changed.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    # HIDDEN: the Settings > Model > Avatars panel renders these with its own
    # upload/emoji picker, not a generic text box - see settings.js.
    SettingField("user_avatar", Widget.HIDDEN, "My icon",
                 "An emoji or a small uploaded image shown next to your own "
                 "messages. Blank shows nothing.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    # HIDDEN: rendered beside user_avatar in the same Avatars panel, not a
    # generic text box - see settings.js buildAvatarsSection. A general display
    # name (not avatar-specific): it also doubles as the future per-user name
    # once multi-user support lands.
    SettingField("user_name", Widget.HIDDEN, "My name",
                 "Shown next to your messages instead of \"You\". Blank keeps "
                 "the default.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    SettingField("model_avatar_default", Widget.HIDDEN, "Model icon",
                 "An emoji or a small uploaded image shown next to every "
                 "model's replies. Blank falls back to a generated monogram.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    SettingField("model_avatar_overrides", Widget.HIDDEN, "Per-model icons",
                 "Override the model icon for one specific model. Falls back "
                 "to the Model icon default, then the monogram, when unset.",
                 group="Chat", owner="chat", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    # ---- Server ----
    SettingField("port", Widget.NUMBER, "Server port",
                 "The port of the page and the API (default 8642). If it is busy, LocaLM takes a "
                 "free one, trying 8642 to 8741 first. Applies after a full stop and start; "
                 "\"Restart server\" keeps the port.",
                 group="Server", applies=Applies.RESTART, min=1, max=65535, step=1, tier=Tier.CONFIG_WRITE),
    # admin_only: this decides WHICH NETWORK can reach the server at all - the
    # widest reach-widening key in the Server group, same trust boundary class
    # as cors_origins (browser origins) and net_allow_private (outbound reach).
    # A non-owner config:write key must not be able to expose the server to the
    # LAN. Note what this key CANNOT do: bind past loopback without a strong API
    # key. The startup guard (plugins/gui/cli.py) ignores a config-driven
    # network bind when no strong key is set and stays on loopback, loudly -
    # only the CLI's --insecure flag, which has NO config form, can override
    # that, so an unauthenticated network bind always requires a terminal.
    # Applies.RESTART: an in-place restart re-execs the same argv,
    # and the fresh process re-reads this key (cli._resolve_bind_host) when no
    # explicit -H was typed - that read is what makes the Settings > Server &
    # network > Restart server flow work for a browser-only user.
    SettingField("bind_host", Widget.TEXT, "Bind address",
                 "Who can reach the server. Blank = this computer only. 0.0.0.0 = every device on "
                 "your network. This needs an owner key of at least 8 characters; without one, "
                 "LocaLM stays on this computer.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    # admin_only, all three: turning TLS off sends the API key over the network
    # in cleartext, and the cert/key pair decides what the server presents to
    # every client - transport-trust decisions are the owner's, never a
    # delegated config:write key's. CLI flags (--no-tls / --tls-cert/--tls-key)
    # win over all three for that process; see cli._resolve_tls.
    SettingField("tls_enabled", Widget.TOGGLE, "Encrypt network traffic (TLS)",
                 "On: HTTPS while the server is open to the network, also on this computer "
                 "(built-in or own certificate). Off: others on the network can read your API "
                 "key. On this computer alone it is always HTTP.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    SettingField("tls_cert", Widget.PATH, "Custom TLS certificate (PEM)",
                 "Your own certificate instead of the built-in one. It needs its private key too. "
                 "If the pair cannot load, the built-in one is used, and the console and debug "
                 "log say so.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    SettingField("tls_key", Widget.PATH, "Custom TLS private key (PEM)",
                 "The private key of your own certificate.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    # admin_only: this names WHICH BROWSER ORIGINS may call the authenticated
    # API - it widens a trust boundary exactly like net_allow_private (network
    # reach) and the rag_* keys (filesystem reach) do. "*" additionally opts the
    # sensitive GETs in _CROSS_ORIGIN_GET_REFUSED (/whoami, /debug/stacks - see
    # http_server.py) out of their cross-origin refusal, so a non-owner
    # config:write key setting this could disclose root_dir (the OS username) to
    # any website. /whoami is unauthenticated; /debug/stacks additionally
    # requires the shell token in open mode, so for it this waives only the
    # cross-origin half. See routes/config.py admin_only gate.
    SettingField("cors_origins", Widget.TEXT, "CORS origins",
                 "Websites that may use the API from a browser, such as https://example.com, "
                 "separated by commas. They replace the default. Blank = only pages from this "
                 "computer. \"*\" = every site, unprotected.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    SettingField("allowed_hosts", Widget.TEXT, "Allowed host names",
                 "More names this server answers to, such as your own domain, separated by "
                 "commas. \"*.example.com\" covers one level. \"*\" allows every name and turns "
                 "off a protection against hostile websites.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    # A rename needs a restart: the name is also written into the HTTPS
    # certificate's SANs, so it is not display-only.
    SettingField("mdns_name", Widget.TEXT, "Network name (mDNS)",
                 "The name of the server in your network. Other devices use it with .local at the "
                 "end, so no IP address is needed. Letters, digits and hyphens only.",
                 group="Server", applies=Applies.RESTART, tier=Tier.CONFIG_WRITE),
    SettingField("metrics_enabled", Widget.TOGGLE, "Prometheus metrics",
                 "Serves counts of requests, tokens and graphics memory at /metrics for "
                 "Prometheus, no texts or model names. Once an API key exists, it needs one with "
                 "the \"admin\" right. Takes effect at the next start.",
                 group="Server", applies=Applies.RESTART, tier=Tier.OWNER),
    SettingField("mdns_enabled", Widget.TOGGLE, "Advertise on the network (mDNS)",
                 "While the server is open to the network, devices can find it as <name>.local. "
                 "If off, use the IP address or a Tailscale name. Takes effect at the next start.",
                 group="Server", applies=Applies.RESTART, tier=Tier.CONFIG_WRITE),
    # ---- Security ----
    # admin_only: defense in depth on a LATENT fail-closed control, not an active
    # bypass. Both readers sit behind an any_key_configured() check in
    # http_server.py, so while any key exists the flag is INERT and clearing it
    # cannot disable auth. What the gate stops is deferred: an owner who set it
    # true, whose non-owner key cleared it, and who later removes every key,
    # would otherwise get an OPEN server instead of the fail-closed one they
    # asked for. The effective state stays readable without config:read via GET
    # /api/session, and the CLI/launcher write config directly rather than
    # through this route.
    SettingField("require_auth", Widget.TOGGLE, "Require an API key",
                 "On: if every API key is removed, the server refuses everybody instead of "
                 "letting everybody in. Can be turned on only while a key exists.",
                 group="Security", tier=Tier.OWNER),
    # admin_only: turning this ON lets a downloaded model directory run its own
    # bundled Python inside the localm process, which is arbitrary code execution
    # as the server user. Only an owner may make that call, never a config:write
    # key. See routes/config.py admin_only gate and hf.py's refusal path. The
    # mechanism is the model directory's 'auto_map' custom code; a model needing
    # it is refused WITH AN EXPLANATION rather than failing opaquely.
    SettingField("hf_trust_remote_code", Widget.TOGGLE,
                 "Allow model-bundled custom code",
                 "Lets a Hugging Face model run the Python code in its folder, with your rights. "
                 "Turn it on only for sources you trust. Off: only what the transformers library "
                 "supports.",
                 group="Engine", applies=Applies.NEXT_LOAD, tier=Tier.OWNER),
    # admin_only: matches rag_allowed_roots/rag_denied_roots (same "which host
    # locations may localm touch" trust boundary). ON by default, so a mapped
    # network drive keeps working exactly like a local folder; turning it off is
    # opt-in extra confinement. See config.py's DEFAULT_CONFIG comment for
    # allow_network_drives: pathsafe.is_unc_or_device_path does not flag a mapped
    # drive letter.
    SettingField("allow_network_drives", Widget.TOGGLE,
                 "Allow network drives as filesystem locations",
                 "Lets you use mapped network drives on Windows (e.g. Z:\\) in the folder picker, "
                 "when moving models and in Knowledge. Off: they are refused there.",
                 group="Security", tier=Tier.OWNER),
    SettingField("credential_redirects", Widget.SELECT, "Credentials on redirects",
                 "Whether your key or password goes along when a server you named forwards LocaLM "
                 "elsewhere. The same server means the same name and port. Not for updates and "
                 "bug reports.",
                 group="Security", tier=Tier.OWNER,
                 options=["same_origin", "same_host", "any"]),
    # ---- Interface ----
    # HIDDEN: chosen with the logo picker in the GUI (Settings > System > Logo
    # style), not a form control. Accepted by PATCH /v1/config so the launcher
    # stays in sync.
    SettingField("logo_style", Widget.HIDDEN, "Logo style",
                 "Sidebar wordmark, chosen with the logo picker and shared with "
                 "the desktop launcher.",
                 group="General", tier=Tier.CONFIG_WRITE),
    # HIDDEN: chosen with the language picker in the GUI (Settings > System >
    # Interface language), which names each language in its own language, not a form control whose
    # own label would be in a language the reader may not have.
    SettingField("language", Widget.HIDDEN, "Interface language",
                 "Language the web GUI is shown in. Anything not translated "
                 "yet stays in English.",
                 group="General", tier=Tier.CONFIG_WRITE),
    # HIDDEN: chosen with the Basic | Advanced | Custom control above the settings,
    # not a form control.
    SettingField("settings_view", Widget.HIDDEN, "Settings view",
                 "Which settings the Settings page shows: basic, advanced (all of them) "
                 "or custom (the ones you ticked).",
                 group="General", tier=Tier.OWNER),
    # HIDDEN: chosen with the Explanations list above the settings.
    SettingField("settings_help", Widget.HIDDEN, "Explanations in Settings",
                 "How much explanation the Settings page shows: off (labels only), short "
                 "(one line) or full.",
                 group="General", tier=Tier.OWNER),
    # HIDDEN: "Not now" in the memory window.
    SettingField("memory_search_offer", Widget.HIDDEN, "Offer search by meaning",
                 "Whether the memory window offers the search by meaning.",
                 group="General", tier=Tier.CONFIG_WRITE),
    # HIDDEN: ticked on the Settings page itself while Custom is being edited.
    SettingField("settings_custom", Widget.HIDDEN, "Settings in the Custom view",
                 "The settings and cards the Custom view shows, by their name on the page.",
                 group="General", tier=Tier.OWNER),
    # HIDDEN: rendered by the Settings -> System -> Appearance card's own
    # upload/preview/clear controls, not a generic form control - same reasoning
    # as logo_style right above.
    SettingField("chat_background", Widget.HIDDEN, "Chat background",
                 "A background image shown behind your chat messages. Blank "
                 "shows none.",
                 group="General", applies=Applies.LIVE, tier=Tier.CONFIG_WRITE),
    # OFF means the project list is NOT WRITTEN, never "written but hidden" -
    # see plugins/coder/projects.py, whose privacy-mode refusal is NOT covered
    # by this setting and is not configurable at all.
    SettingField("coder_remember_projects", Widget.TOGGLE,
                 "Remember projects you have coded in",
                 "Keeps a list of the project folders where you used the coder on this page. "
                 "Never in privacy mode. Off: folders already listed stay.",
                 group="Coder", tier=Tier.CONFIG_WRITE),
    # Capped: an unbounded list is both a scrolling wall and a growing
    # disclosure surface.
    SettingField("coder_projects_remembered", Widget.NUMBER,
                 "Projects to remember",
                 "How many recent project folders that list shows and keeps. A lower "
                 "number shortens the list at once; 0 shows none and stops adding "
                 "folders.",
                 group="Coder", min=0, step=5, tier=Tier.CONFIG_WRITE),
    SettingField("coder_rail_side", Widget.SELECT, "Coder session list side",
                 "Where the list of coder sessions is: \"Right\" or \"Left\".",
                 group="Coder", options=["right", "left"], tier=Tier.CONFIG_WRITE),
    SettingField("desktop_window_mode", Widget.SELECT, "Default window mode",
                 "\"Own window if available\" opens LocaLM's window if it is installed, else a "
                 "browser tab. \"Browser tab\" always opens a browser tab.",
                 group="Desktop", options=["auto", "browser"], tier=Tier.CONFIG_WRITE),
    SettingField("temp_location", Widget.TEXT, "Temporary files",
                 "Where temporary files go: auto, data (the data folder), system (the system temp "
                 "folder) or a full path. auto, the default, is the data folder if it lies in the "
                 "LocaLM folder, else system.",
                 group="General", applies=Applies.RESTART, tier=Tier.OWNER),
    SettingField("desktop_window_quit_on_close", Widget.TOGGLE,
                 "Quit when the app window is closed",
                 "Only if LocaLM was started with its own window. On: closing it stops LocaLM. "
                 "Off (default): closing only hides it and LocaLM keeps running; quit with \"Stop "
                 "LocaLM\".",
                 group="Desktop", tier=Tier.CONFIG_WRITE),
    # ---- Privacy ----
    # admin_only, all three: they decide WHETHER LOCALM WRITES THE USER'S
    # CONTENT TO DISK, so only an owner may turn privacy off and start
    # persisting transcripts and an audit trail. Gating the READ costs the GUI
    # nothing: it reads the injected cfg["effective_mode"] /
    # cfg["effective_chat_mode"] / cfg["effective_coder_mode"], which
    # routes/config.py adds AFTER the admin_only strip, never cfg["mode"].
    SettingField("mode", Widget.SELECT, "What is kept",
                 "\"Keep nothing\" is privacy mode. \"Keep a log\" saves chats and an activity "
                 "log; \"Keep everything\" adds transcripts, the coder's in the project folder. "
                 "Until you choose, the coder keeps everything.",
                 group="Privacy", options=_PRIVACY, tier=Tier.OWNER),
    # Both children name the parent setting rather than pointing at a position:
    # in the two-column grid the parent sits to the LEFT, not above.
    SettingField("chat_mode", Widget.SELECT, "Saved from chats",
                 "A choice of its own for chat, in either direction: chats can be kept on disk "
                 "even if \"What is kept\" keeps nothing. Memory follows it too. The server's own "
                 "record only gets more private.",
                 group="Privacy", owner="chat", options=_PRIVACY_INHERIT,
                 tier=Tier.OWNER),
    SettingField("coder_mode", Widget.SELECT, "Saved from the coder",
                 "The same choice for the coder alone. .localcoder/config.toml in the project "
                 "comes first. With no choice here or in \"What is kept\", the coder keeps "
                 "everything. Open sessions do not change.",
                 group="Privacy", owner="coder", options=_PRIVACY_INHERIT,
                 tier=Tier.OWNER),
    SettingField("privacy_keep", Widget.LIST, "Keep in privacy mode",
                 "\"Generated images, music and video\" keeps them in their History in privacy "
                 "mode. Without it (default) you can see and save them while LocaLM runs, then "
                 "they are removed.",
                 group="Privacy", options=["media"], tier=Tier.OWNER),
    SettingField("memory_enabled", Widget.TOGGLE, "Memory recall",
                 "Gives the model what LocaLM has learned about you that fits your message. Off: "
                 "the memories are kept, but not used, and chats add no new ones, except with "
                 "/remember.",
                 group="Memory", owner="memory", tier=Tier.CONFIG_WRITE),
    # No privacy exception here: consolidation WRITES, and privacy mode's
    # contract is that nothing is written automatically, so unlike recall it can
    # never be opted back in.
    SettingField("memory_auto_consolidate", Widget.TOGGLE, "Grow memory automatically",
                 "Learns facts about you from your chats by itself, at most about every 15 "
                 "minutes, but not from chats before 0.3.7. Needs \"Memory recall\". Never in "
                 "privacy mode. Off: only when you ask.",
                 group="Memory", owner="memory", tier=Tier.CONFIG_WRITE),
    SettingField("memory_recall_in_privacy", Widget.TOGGLE,
                 "Allow memory recall in privacy mode",
                 "Memory is otherwise fully off in privacy mode. On: LocaLM uses what it already "
                 "remembers and saves nothing new; in chats, only when \"Memory recall\" is on "
                 "too.",
                 group="Memory", owner="memory", tier=Tier.OWNER),
    # These two labels must read on their own: a settings SEARCH match renders
    # outside its section, with no parent label to complete the sentence.
    SettingField("memory_recall_in_privacy_chat", Widget.TOGGLE,
                 "Privacy-mode recall: chat",
                 "With \"Allow memory recall in privacy mode\" on: use memories in privacy-mode "
                 "chats. Nothing new is saved.",
                 group="Memory", owner="memory", tier=Tier.OWNER),
    SettingField("memory_recall_in_privacy_coder", Widget.TOGGLE,
                 "Privacy-mode recall: coder",
                 "With \"Allow memory recall in privacy mode\" on: the coder uses lessons from "
                 "earlier sessions in privacy mode. Nothing new is saved.",
                 group="Memory", owner="memory", tier=Tier.OWNER),
    # Privacy mode's contract is that nothing is written automatically, and the
    # crash/hang diagnostics a bug report needs are part of what it suppresses.
    # This toggle is the opt-in that writes them anyway.
    SettingField("keep_diagnostics", Widget.TOGGLE,
                 "Keep diagnostics for bug reports",
                 "Writes crash and freeze records and a debug log in privacy mode too, there "
                 "without the text of your chats. The log and the crash and freeze watch change "
                 "at the next server start, the rest at once.",
                 group="Diagnostics", tier=Tier.OWNER, applies=Applies.RESTART),
    # ---- Models ----
    # A small on-device model, loaded separately from the chat model. The known
    # keys are bge-small-en-v1.5 and nomic-embed-text-v1.5.
    SettingField("embedding_model", Widget.TEXT, "Embedding model",
                 "A built-in name, a model from your list or a GGUF path. After a change, index "
                 "documents again. A missing built-in one is downloaded if \"Network access\" is "
                 "\"Allow\", else get it under \"Knowledge\".",
                 # Owner-only because branch 1 of resolve_embedding_model_path()
                 # returns a CALLER-CHOSEN filesystem path with no confined_*
                 # check, and that path is then handed to llama.cpp's native GGUF
                 # parser; on Windows a UNC path also makes the is_file() probe an
                 # outbound SMB/NTLM authentication. The download branch resolves
                 # repo+filename from the fixed KNOWN_EMBEDDING_MODELS dict and
                 # returns None otherwise.
                 # Gating PATCH does NOT break ordinary embedder selection: the CLI
                 # (setup-embeddings) and the RAG picker (POST /api/rag/embedding,
                 # gated by the rag plugin scope, not config:write) both bypass this
                 # route entirely.
                 # This flag closes the config:write path ONLY. The plugin route
                 # POST /api/rag/embedding writes the SAME key under the
                 # non-privileged `rag` scope (rag/plug.py, rag_embedding_set, via
                 # update_config) and carries its own owner check; without that
                 # check, this flag alone does not close the rag path. The re-embed
                 # endpoint only READS this value to label a job.
                 group="Embeddings", applies=Applies.NEXT_LOAD, tier=Tier.OWNER),
    # Changing this makes existing collections and memory vectors stop matching.
    # mean suits bge/nomic and matches everything already indexed; a
    # decoder-based embedder (Qwen3-Embedding, gte-Qwen2) is trained for
    # last-token pooling and is DEGRADED by mean - last for those, or auto to
    # follow whatever the model declares.
    SettingField("embedding_pooling", Widget.SELECT, "Embedding pooling",
                 "How the model output becomes one vector. \"mean\" suits bge and nomic; "
                 "decoder-based models need \"last\" or \"Automatic\". Applies at the next load. "
                 "After a change, index documents and memory again.",
                 group="Embeddings", applies=Applies.NEXT_LOAD,
                 options=_EMBEDDING_POOLING, tier=Tier.CONFIG_WRITE),
    # Blank is not simply "use the GPU": a large embedder sharing one card with a
    # loaded chat model oversubscribes VRAM and slows the chat model down, so
    # automatic falls back to CPU rather than competing.
    SettingField("embedding_gpu_layers", Widget.NUMBER, "Embedder GPU layers",
                 "Layers of the embedding model on the graphics card. 0 is processor only, 99 is "
                 "all. Empty follows \"GPU layers (next load)\" unless that is 99; then all if it "
                 "fits, else none.",
                 group="Embeddings", applies=Applies.NEXT_LOAD,
                 min=0, max=999, step=1, tier=Tier.CONFIG_WRITE),
    SettingField("confirm_remove", Widget.TOGGLE,
                 "Confirm before deleting models",
                 "Ask for confirmation before the terminal deletes a model's "
                 "files on disk. The Remove button on the Models page always "
                 "asks.",
                 group="Models", tier=Tier.CONFIG_WRITE),
    SettingField("models_show_scan_marks", Widget.TOGGLE,
                 "Show model scan marks",
                 "Shows the result of the file check in the model lists. Off marks only unsafe "
                 "files. Files are still checked, and warnings or refusals at loading stay.",
                 group="Models", tier=Tier.CONFIG_WRITE),
    SettingField("models_show_unsafe_flag", Widget.TOGGLE,
                 "Always mark unsafe files",
                 "Marks unsafe files in the model lists, also while \"Show model scan marks\" is "
                 "off. With both off, the lists show nothing about the check. Warnings and "
                 "refusals at loading stay.",
                 group="Models", tier=Tier.CONFIG_WRITE),
    SettingField("autoprune_missing_models", Widget.TOGGLE,
                 "Auto-remove entries for missing files",
                 "Removes a model from the list when its file in the models folder is gone. Off "
                 "marks it as missing. Models added from other folders are only ever marked.",
                 group="Models", tier=Tier.CONFIG_WRITE),
    # Neither key is in DEFAULT_CONFIG: validate_update() rejects any key not
    # there, so a caller that ever skips the interception below gets a loud 400
    # instead of a silent write into config.json. PATCH /v1/config and `localm
    # config` both intercept these two keys before validate_update runs, routing
    # them to model_source_credentials.py's owner-only file instead. admin_only
    # for the same "where does an outbound credential go" boundary as
    # net_search_url/bugreport_upload_url above.
    SettingField("hf_token", Widget.SECRET, "Hugging Face API token",
                 "Needed for models with restricted access, and raises the download limits. Empty "
                 "uses HF_TOKEN; a saved Hugging Face login then only covers downloads, not "
                 "search.",
                 group="Models", tier=Tier.OWNER, secret=True,
                 link=("https://huggingface.co/settings/tokens", "Get a token")),
    SettingField("civitai_api_key", Widget.SECRET, "CivitAI API key",
                 "Needed for some models on CivitAI, and raises the download limits. Empty uses "
                 "CIVITAI_API_KEY, or no account.",
                 group="Models", tier=Tier.OWNER, secret=True,
                 link=("https://civitai.com/user/account",
                       "Get a key (Account, then API Keys)")),
    SettingField("anthropic_api_key", Widget.SECRET, "Anthropic API key",
                 "Your key for Claude in the coder and its reviewer. Blank uses the "
                 "ANTHROPIC_API_KEY environment variable. Other keys use it only when "
                 "you allowed that.",
                 group="Coder", owner="coder", tier=Tier.OWNER, secret=True,
                 link=("https://platform.claude.com/keys/api-keys", "Get a key")),
    SettingField("openai_api_key", Widget.SECRET, "OpenAI API key",
                 "Your key for OpenAI models in the coder and its reviewer. Blank uses "
                 "the OPENAI_API_KEY environment variable. Other keys use it only "
                 "when you allowed that.",
                 group="Coder", owner="coder", tier=Tier.OWNER, secret=True,
                 link=("https://platform.openai.com/api-keys", "Get a key")),
    # ---- Plugins ----
    SettingField("suggest_plugins", Widget.TOGGLE,
                 "Suggest installing a plugin for its command",
                 "If you type a command in chat whose plugin is not on, LocaLM says which plugin "
                 "is missing instead of calling the command unknown.",
                 group="Plugins", tier=Tier.CONFIG_WRITE),
    # On a network bind the install routes need the owner key (deps_task.may_install_packages).
    SettingField("auto_install_plugin_deps", Widget.TOGGLE,
                 "Auto-install plugin dependencies",
                 "Installs the Python packages a plugin needs when you install or turn it on. While "
                 "other devices can reach LocaLM, this page asks first and needs the owner key. Not "
                 "for a plugin from your own folder.",
                 group="Plugins", tier=Tier.CONFIG_WRITE),
    SettingField("plugins_enabled", Widget.HIDDEN, "Enabled plugins",
                 "Names of enabled engine plugins. Managed by the Plugins page "
                 "and `localm plugin enable/disable`, not edited here.",
                 group="Plugins", engine_managed=True, tier=Tier.CONFIG_WRITE),
    # ---- Bug-report upload (deployment config) ----
    # HIDDEN: the maintainer sets these in config.json when preparing a tester
    # build (see tools/bugreport-proxy/). Not rendered in the form, so a tester on
    # a shared build does not see or change the proxy URL / shared secret.
    #
    # admin_only, all four: these name an OUTBOUND network target, so they widen
    # trust reach exactly like net_allow_private does. bugreport_upload_url is
    # where "Send to maintainer" POSTs the report (diagnostics plus whatever the
    # user typed) and it ships with a real default, so re-pointing it redirects a
    # live channel, not a dormant one; update_url is the updater's base and falls
    # back to it. HIDDEN is not itself a gate - PATCH /v1/config stores these
    # verbatim (no coercion branch, so _validate_one's tail returns them as given),
    # which without this flag let a non-owner config:write key set them.
    SettingField("bugreport_upload_url", Widget.HIDDEN, "Bug-report upload URL",
                 "Endpoint the in-app 'Send to maintainer' button POSTs the report "
                 "to (the bug-report proxy). Blank = no upload channel.",
                 group="Bug reports", tier=Tier.OWNER),
    SettingField("bugreport_upload_token", Widget.HIDDEN, "Bug-report upload token",
                 "Optional shared secret the proxy may require, sent as a header. "
                 "Set in config.json, not here.",
                 group="Bug reports", tier=Tier.OWNER),
    SettingField("update_url", Widget.HIDDEN, "Update endpoint URL",
                 "Override for the updater's Worker base (defaults to the bug-report "
                 "URL when blank). Set in config.json, not here.",
                 group="Updates", tier=Tier.OWNER),
    SettingField("update_token", Widget.HIDDEN, "Update endpoint token",
                 "Override shared secret for the updater (defaults to the bug-report "
                 "token when blank). Set in config.json, not here.",
                 group="Updates", tier=Tier.OWNER),
    # admin_only: this decides WHICH BUILDS the updater will suggest installing on
    # this machine - the same "widens trust reach" reasoning as update_url/
    # update_token/bugreport_upload_url right above (all admin_only in this same
    # group). A prerelease is signed and anti-rollback-checked exactly like a
    # stable release, so this is not about authenticity - it is about a non-admin
    # config:write caller being able to make the GUI start suggesting
    # release-candidate builds to whoever actually clicks "Update now". The
    # default MUST be False: this is an OPT-IN channel.
    SettingField("update_allow_prerelease", Widget.TOGGLE,
                 "Offer prerelease updates",
                 "Also offers test versions. They are signed and checked like other versions, but "
                 "less tested. Turn it on only to help test them.",
                 group="Updates", tier=Tier.OWNER),
    # admin_only: this EXEMPTS the update channel from net_mode - the same
    # "widens network reach" reasoning as update_url/update_token/
    # bugreport_upload_url and update_allow_prerelease right above (all
    # admin_only in this same group). Default MUST be False: net_mode=off is
    # meant to be a real kill switch (netpolicy.py's module docstring - explicit
    # user actions "still respect net_mode = off"), so the update channel obeys
    # it like every other network capability unless an admin opts it out here.
    SettingField("update_ignore_net_policy", Widget.TOGGLE,
                 "Check for updates even when network access is off",
                 # Network access sits in a different NAV GROUP (Server &
                 # network), so the help names it rather than placing it.
                 "Lets updates through even when \"Network access\" is \"Off\". Otherwise \"Off\" "
                 "also stops update checks.",
                 group="Updates", tier=Tier.OWNER),
    SettingField("integrity_check_at_start", Widget.TOGGLE,
                 "Check integrity at startup",
                 "Compares LocaLM's files with the list of the installed release at every start. "
                 "Off: nothing is read at start, but you can still run the check yourself.",
                 group="Updates", tier=Tier.CONFIG_WRITE),
    SettingField("integrity_notice", Widget.TOGGLE,
                 "Show a notice when files differ",
                 "Shows a notice when the check at startup finds files that differ from the "
                 "release. Off: the check still runs and its result is listed under \"Updates\".",
                 group="Updates", tier=Tier.CONFIG_WRITE),
    SettingField("plugins", Widget.HIDDEN, "Per-plugin config",
                 "Per-plugin settings (e.g. media output dirs). Managed by the "
                 "Plugins/Settings pages and plugin backends, not edited here.",
                 group="Plugins", engine_managed=True, tier=Tier.CONFIG_WRITE),
    SettingField("key_presets", Widget.HIDDEN, "Key presets",
                 "Quick-select scope bundles for the Keys & devices manager. "
                 "Edited there, not in this form.",
                 group="Security", tier=Tier.CONFIG_WRITE),
    # ---- Coder (plugin) ----
    SettingField("coder_confirm_timeout", Widget.NUMBER,
                 "Coder approval timeout (s)",
                 "Seconds an approval waits for your answer. After that it is refused and the "
                 "coder goes on. 0 (default) waits until you answer or stop the session. Not in "
                 "the terminal.",
                 group="Coder", owner="coder", min=0, step=10, tier=Tier.CONFIG_WRITE),
    SettingField("coder_index_timeout", Widget.NUMBER,
                 "Coder project-scan timeout (s)",
                 "Seconds the coder may spend listing a project's files at the start. 0 = no "
                 "limit. It also stops after 20,000 files, so more time only helps on a slow disk.",
                 group="Coder", owner="coder", min=0, step=5, tier=Tier.CONFIG_WRITE),
    SettingField("coder_grep_max_per_file", Widget.NUMBER,
                 "Coder grep matches per file",
                 "How many matches per file the coder's search shows; the rest are only counted. "
                 "0 = all. The model can change it for one search.",
                 group="Coder", owner="coder", min=0, step=5, tier=Tier.CONFIG_WRITE),
    SettingField("coder_grep_max_output_lines", Widget.NUMBER,
                 "Coder grep output lines",
                 "About how many lines one search of the coder may return; it then says how many "
                 "files it did not search. 0 = no limit. The model can change it for one search.",
                 group="Coder", owner="coder", min=0, step=50, tier=Tier.CONFIG_WRITE),
    SettingField("coder_grep_max_file_bytes", Widget.NUMBER,
                 "Coder grep file size cap (bytes)",
                 "The coder's search and replace skip larger files and say so. 0 = no limit. The "
                 "model can raise it for one search.",
                 group="Coder", owner="coder", min=0, step=1048576, tier=Tier.CONFIG_WRITE),
    SettingField("coder_tool_grammar", Widget.TOGGLE,
                 "Keep the coder's tool calls correctly formatted",
                 "Makes sure the coder's tool calls have the right format. If a needed call does "
                 "not come, the model is asked again. Only for local models that support this.",
                 group="Coder", owner="coder", tier=Tier.CONFIG_WRITE),
    SettingField("coder_tool_format", Widget.SELECT,
                 "Coder tool-call format",
                 "\"The model's own\" lets a model call tools in its own format if LocaLM knows "
                 "it, else in JSON. \"JSON\" is always JSON.",
                 group="Coder", owner="coder", options=["auto", "json"],
                 tier=Tier.CONFIG_WRITE),
    # Recall is free; the write half is skipped in privacy mode and for shared
    # keys. Episodes are stored under the localm data dir, never inside the
    # project, and are managed with `localcoder --episodes` /
    # `--forget-episodes`.
    SettingField("coder_episodic_memory", Widget.TOGGLE,
                 "Coder learns from earlier sessions",
                 "Records a lesson after a session that changed files or failed, and uses it "
                 "later in the same project. Costs one request. Never in privacy mode. For new "
                 "sessions.",
                 group="Coder", owner="coder", tier=Tier.CONFIG_WRITE),
    # admin_only: an INJECTION-HARDENING control, so a non-owner turning it off
    # would re-open the indirect-prompt-injection boundary for the OWNER's coder.
    # The mechanism is marking tool results as DATA rather than instructions; it
    # is defense in depth and blocks no legitimate use.
    SettingField("coder_untrusted_provenance", Widget.TOGGLE,
                 "Tag untrusted external content",
                 "Marks text from the web, the browser, Knowledge and MCP servers as untrusted "
                 "and tells the model not to obey it. It blocks nothing. Leave it on. Applies to "
                 "new sessions.",
                 group="Coder", owner="coder", tier=Tier.OWNER),
    SettingField("coder_unattended_network", Widget.SELECT,
                 "Network tools in unattended coder runs",
                 "Whether the coder may use the web, the browser and git_push in unattended runs "
                 "while \"Network access\" is on \"Ask first\". After it has read outside "
                 "content, only in runs that may do everything unasked.",
                 group="Coder", owner="coder", options=["deny", "allow"],
                 tier=Tier.OWNER),
    # Owner-only: these decide which of the coder's processes keep running on
    # the machine, and how many.
    SettingField("coder_background_servers", Widget.SELECT,
                 "Coder background servers",
                 "What happens to programs the coder started when its run ends: \"Ask me\" (only "
                 "those with a port, others stop), \"Keep running until LocaLM stops\" or \"Stop "
                 "when the run ends\". A project's answer wins.",
                 group="Coder", owner="coder", options=["ask", "keep", "stop"],
                 tier=Tier.OWNER),
    SettingField("coder_schedules", Widget.SELECT,
                 "When the coder schedules work",
                 "Whether a job the coder sets up waits until you turn it on. Risky ones can "
                 "run programs or cost money. A folder can have its own answer. Jobs you add "
                 "yourself are not affected.",
                 group="Coder", owner="coder", options=["ask", "risky", "start"],
                 tier=Tier.OWNER),
    SettingField("coder_tests_while_working", Widget.SELECT,
                 "Tests while the coder works",
                 "What runs when the coder starts the tests after a change. If a project has no more than "
                 "30 test files, all of them run in place of the tests of the changed files. A project "
                 "can have its own choice.",
                 group="Coder", owner="coder", options=["changed", "all"], tier=Tier.OWNER),
    SettingField("coder_tests_at_end", Widget.SELECT,
                 "Tests at the end of a task",
                 "What LocaLM runs itself before a task ends. With up to 30 test files, all of them run in place "
                 "of those of the changed files. A command you set yourself always runs. A project can have "
                 "its own choice.",
                 group="Coder", owner="coder", options=["changed", "all", "none"],
                 tier=Tier.OWNER),
    SettingField("coder_background_jobs_per_run", Widget.NUMBER,
                 "Coder background jobs per run",
                 "How many programs one coder run or session may keep running in the background "
                 "at the same time. The limit for all sessions together applies too.",
                 group="Coder", owner="coder", min=1, step=1, tier=Tier.OWNER),
    SettingField("coder_background_jobs_per_server", Widget.NUMBER,
                 "Coder background jobs per server",
                 "How many programs all coder runs and sessions together may keep running in the "
                 "background at the same time.",
                 group="Coder", owner="coder", min=1, step=1, tier=Tier.OWNER),
    SettingField("coder_review", Widget.TOGGLE,
                 "Review changes before finishing",
                 "Before the coder finishes after changing files, a model reads the changes and "
                 "sends serious problems back once. Costs at least one more request. For new "
                 "sessions.",
                 # NOT admin_only, unlike the coder_reviewer* fields: this is the
                 # on/off switch for an extra review pass and crosses no trust
                 # boundary. coder_reviewer / coder_reviewer_model ARE owner-only,
                 # because they choose WHICH backend or model file reviews (a URL
                 # or a path).
                 group="Coder", owner="coder", tier=Tier.CONFIG_WRITE),
    # 'local' is heterogeneous and private but adds CPU latency (the model is
    # set via coder_reviewer_model); an http(s) URL is a second
    # OpenAI-compatible endpoint, e.g. a second local server. A network reviewer
    # is skipped in privacy mode and for shared keys, which review with the
    # local model instead.
    SettingField("coder_reviewer", Widget.TEXT,
                 "Reviewer model target",
                 "Who reviews. Blank: the coder's model. local: \"Reviewer model name\", on the "
                 "processor. openai, anthropic or an outside URL get your changes, but never in "
                 "privacy mode. For new sessions.",
                 group="Coder", owner="coder", tier=Tier.OWNER),
    # Gated together with coder_reviewer: gating the SELECTOR while leaving its
    # ARGUMENT writable would be a half-fix. registry.py falls through to
    # Path(name), accepting any existing GGUF / HF dir, so this is not
    # registry-only - it names a file the coder process loads into a llama.cpp
    # backend.
    SettingField("coder_reviewer_model", Widget.TEXT,
                 "Reviewer model name",
                 "The reviewer's model, used when \"Reviewer model target\" is set. local needs a "
                 "name from your list or a GGUF path. Otherwise blank = the provider's default or "
                 "the coder's model.",
                 group="Coder", owner="coder", tier=Tier.OWNER,
                 suggest="/api/coder/model-suggestions/coder_reviewer_model"),
    SettingField("coder_anthropic_model", Widget.TEXT,
                 "Claude model",
                 "The Claude model the coder starts on when you name none. Blank: the built-in "
                 "default.",
                 group="Coder", owner="coder", tier=Tier.OWNER,
                 suggest="/api/coder/model-suggestions/coder_anthropic_model"),
    SettingField("coder_openai_model", Widget.TEXT,
                 "OpenAI model",
                 "The OpenAI model the coder starts on when you name none. Blank: the built-in "
                 "default.",
                 group="Coder", owner="coder", tier=Tier.OWNER,
                 suggest="/api/coder/model-suggestions/coder_openai_model"),
    # ---- Knowledge (RAG plugin) ----
    # All three are OWNER-ONLY: they define which host folders document indexing
    # may read (a filesystem-read boundary). Credential folders (.ssh, .aws, ...)
    # are refused in BOTH modes regardless - a hard floor.
    SettingField("rag_indexing_mode", Widget.SELECT, "Indexing folder rule",
                 "\"Home, working folder and allowed folders\" or \"All but denied folders\". "
                 "Their folder lists do not apply in the terminal. Folders with credentials "
                 "(.ssh) are never indexed, not even there.",
                 group="Knowledge", owner="rag", tier=Tier.OWNER,
                 options=["whitelist", "blacklist"]),
    SettingField("rag_allowed_roots", Widget.PATHLIST, "Allowed folders",
                 "More folders for \"Home, working folder and allowed folders\", besides your "
                 "home folder and the one LocaLM started in. Picking another one in Knowledge "
                 "offers to add it here.",
                 group="Knowledge", owner="rag", tier=Tier.OWNER),
    SettingField("rag_denied_roots", Widget.PATHLIST, "Denied folders",
                 "Folders that are not indexed with \"All but denied folders\"; otherwise this "
                 "list is ignored. It does not apply in the terminal.",
                 group="Knowledge", owner="rag", tier=Tier.OWNER),
    # Narrow by construction: format tagging from the extension and content is
    # already free, so the LLM is asked only about an unknown extension it cannot
    # tell structurally, and only while a chat model happens to be loaded.
    SettingField("rag_classify_unknown_files", Widget.TOGGLE, "Classify unknown files with AI",
                 "Lets the chat model guess the format of files LocaLM does not recognise by name "
                 "or content. Off, or with no model loaded, they count as plain text.",
                 group="Knowledge", owner="rag", tier=Tier.CONFIG_WRITE),
    SettingField("rag_rerank", Widget.TOGGLE, "Rerank Knowledge results",
                 "Sorts the best matches again with a reranker model before they go into the "
                 "chat, and leaves out poor ones. Does nothing without a reranker model.",
                 group="Knowledge", owner="rag", tier=Tier.CONFIG_WRITE),
    SettingField("rag_rerank_model", Widget.TEXT, "Reranker model",
                 "Which reranker to use. Blank uses the only installed one. If you have several, "
                 "none is used until you name one.",
                 group="Knowledge", owner="rag", tier=Tier.CONFIG_WRITE),
    SettingField("rag_rerank_candidates", Widget.NUMBER, "Reranker candidates",
                 "How many matches the reranker looks at. More can find better ones that were "
                 "ranked lower, and takes longer for each question.",
                 group="Knowledge", owner="rag", min=5, max=100, step=5, tier=Tier.CONFIG_WRITE),
    SettingField("rag_rerank_min_score", Widget.NUMBER, "Reranker minimum score",
                 "The score a passage needs to reach the chat, on that reranker's own scale "
                 "(Qwen3: 0 to 1). Blank = automatic.",
                 group="Knowledge", owner="rag", step=0.05, tier=Tier.CONFIG_WRITE),
    # ---- Media (ComfyUI: image / music / video plugins) ----
    # These three are the CORE twins of the admin_only MediaFields (see
    # MEDIA_PLUGIN_FIELDS below). The write gate reads CORE_FIELDS only -
    # admin_only_keys() is built from this list - so they must carry admin_only
    # here; gating the mirror alone leaves PATCH /v1/config as a back door around
    # the stronger per-plugin gate in routes/config.py.
    #
    # workdir is not merely a folder: it selects where the launcher is
    # AUTO-DISCOVERED (comfy_client.discover_launch_cmd -> shlex.split -> Popen)
    # AND what the model scanner walks into registry.json, and POST
    # /api/comfy/setup (CONFIG_WRITE-only) executes
    # <comfy_workdir>/venv/Scripts/python.exe. So a blank launch_cmd plus an
    # attacker-chosen workdir still reaches execution.
    SettingField("comfy_workdir", Widget.FOLDER, "ComfyUI folder",
                 "Your ComfyUI install folder. LocaLM runs it from here and auto-detects a "
                 "launcher inside. While LocaLM's own ComfyUI is installed and in use, it is not "
                 "started from here.",
                 group="Media", owner="image", tier=Tier.OWNER),
    SettingField("comfy_launch_cmd", Widget.TEXT, "ComfyUI launch command",
                 "Launcher script (.bat/.sh) that starts ComfyUI. Blank auto-detects one inside "
                 "the ComfyUI folder. Not used while LocaLM's own ComfyUI is installed and in use.",
                 group="Media", owner="image", tier=Tier.OWNER),
    SettingField("comfy_api_url", Widget.TEXT, "ComfyUI API URL",
                 "Where ComfyUI listens. Blank uses FLUX_API_URL, else http://127.0.0.1:8188. Not "
                 "used while LocaLM's own ComfyUI is installed and in use.",
                 group="Media", owner="image", tier=Tier.OWNER),
    SettingField("comfy_launch_timeout", Widget.NUMBER,
                 "ComfyUI launch timeout (s)",
                 "Seconds ComfyUI may take to start before LocaLM gives up. The first start with "
                 "an AMD card can take minutes.",
                 group="Media", owner="image", min=30, step=30, tier=Tier.CONFIG_WRITE),
    SettingField("comfy_output_dir", Widget.FOLDER, "ComfyUI output folder",
                 "Your ComfyUI's output folder, for removing its copy (the toggle, or privacy "
                 "mode). Blank uses the output folder inside the ComfyUI folder. LocaLM's own "
                 "ComfyUI always uses its own.",
                 # admin_only: names a host folder this process deletes from when
                 # comfy_delete_outputs is on, and a scoped key never receives a
                 # host path.
                 group="Media", owner="image", tier=Tier.OWNER),
    SettingField("comfy_delete_outputs", Widget.TOGGLE,
                 "Remove ComfyUI's copy after generating",
                 "Delete ComfyUI's own copy and history entry once LocaLM has saved its own. Off "
                 "by default (keep them); privacy mode forces it on.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    SettingField("comfy_fast_dequant", Widget.TOGGLE,
                 "Fast GGUF dequant (fp16)",
                 "Rewrite a slow float32 Flux GGUF dequant to fp16/bf16 on submit. "
                 "float32 is the usual cause of very slow gen on smaller cards.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    # The flag is passed by appending --disable-auto-launch to the launcher, so
    # it needs a launcher that FORWARDS args to main.py. The stock run_*.bat and
    # a plain `python main.py` do; a launcher that drops its args ignores the
    # setting.
    SettingField("comfy_disable_auto_launch", Widget.TOGGLE,
                 "Suppress ComfyUI's web page on launch",
                 "Starts ComfyUI without opening its web page, when LocaLM starts it. Your own "
                 "launch script must pass its arguments on. Off by default.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    # Reactive fix for an upstream ComfyUI core regression that crashes native
    # ACE-Step audio with "'function' object has no attribute
    # '__func__'". When on, a ComfyUI that localm STARTS gets an in-memory
    # compatibility patch via a PYTHONPATH env var - localm writes NOTHING into
    # your ComfyUI install and never patches a ComfyUI it did not start. The patch
    # self-expires once ComfyUI ships its own fix.
    SettingField("comfy_func_shim", Widget.TOGGLE,
                 "Fix ComfyUI ACE-Step __func__ crash (in-memory)",
                 "Turn it on if ACE-Step music in ComfyUI stops with a __func__ error. Only for a "
                 "ComfyUI that LocaLM starts. Your files are not changed. Off by default.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    # Per-component placement needs a ComfyUI that offers the multigpu
    # Select*Device nodes - localm's own managed ComfyUI has them, and an older
    # ComfyUI of your own declines cleanly and says why. It does NOT split one
    # model across cards (no ComfyUI feature does). Off by default; with it off,
    # or on a single-GPU box, media generation is unchanged.
    SettingField("comfy_gpu_placement", Widget.TOGGLE,
                 "Split media across GPUs (experimental)",
                 # The help must keep BOTH halves: that placement is not promised
                 # everywhere, and that single-GPU setups are unaffected. See
                 # test_placement_help_still_states_the_two_gpu_precondition.
                 "Experimental, off by default. Puts the text encoder and the VAE on a second "
                 "graphics card, if you chose two or more under \"Split across GPUs\". Needs a "
                 "recent ComfyUI. Single-GPU setups are unaffected.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    SettingField("reload_llm_after_imagine", Widget.TOGGLE,
                 "Reload chat model after generating",
                 "Loads the chat model again as soon as the generation is finished. Off: only "
                 "with your next message. Turn it off if you generate several in a row.",
                 group="Media", owner="image", tier=Tier.CONFIG_WRITE),
    SettingField("model_swap_policy", Widget.SELECT, "Unload the chat model for pictures, music "
                                                     "and video",
                 "Whether the chat model is unloaded while pictures, music or video are made. "
                 "Automatic keeps it if both fit. Also used when the embedding or speech model "
                 "needs room.",
                 group="Media", owner="image",
                 options=["auto", "always", "never"], tier=Tier.CONFIG_WRITE),
    # 'own' is INERT until `localm comfy setup` has been run. The user's own
    # ComfyUI is never modified either way, and neither install's settings are
    # lost by switching back and forth.
    SettingField("comfy_target", Widget.SELECT, "ComfyUI to use",
                 "LocaLM's own is installed under the LocaLM data folder with the button \"Set up "
                 "LocaLM's own ComfyUI\". Mine always uses your own ComfyUI, even when LocaLM has "
                 "one.",
                 group="Media", owner="image", options=["own", "user"], tier=Tier.CONFIG_WRITE),
    # Owner tier: it decides whether localm writes into the folder of the user's own
    # ComfyUI. "link" writes custom_nodes/localm_model_paths there (comfy_own.sync_link).
    SettingField("comfy_downloads", Widget.SELECT, "Downloaded models for your ComfyUI",
                 "Keep: ComfyUI finds them when LocaLM starts it and its start command takes the folder. "
                 "Link: at every start with custom nodes on. Save: they lie in your ComfyUI and stay "
                 "there when LocaLM is removed.",
                 group="Media", owner="image", options=["localm", "link", "comfyui"],
                 tier=Tier.OWNER),
    # The GLOBAL fallback behind the per-plugin "Model weight dtype" Media
    # field (MEDIA_PLUGIN_FIELDS "float_type"): the music/video backends read
    # the plugin block's value, else this key. Options must stay identical to
    # the per-plugin field's (pinned by a test). Not rendered anywhere itself:
    # like every
    # per-plugin-mapped comfy_* global, the GUI edits the per-plugin values
    # (schema_json's media_per_plugin annotation routes it away from the
    # Media section's shared box).
    SettingField("comfy_float_type", Widget.SELECT, "Media weight dtype (shared)",
                 "Shared fallback for the per-plugin 'Model weight dtype' Media setting (ComfyUI "
                 "only). No effect on a workflow that loads a full checkpoint or a GGUF model.",
                 group="Media", owner="image",
                 options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"], tier=Tier.CONFIG_WRITE),
    # ---- Network (web plugin) ----
    # "ask" prompts only a BROWSER-initiated request. A non-browser API or MCP
    # client holding the web scope is NOT prompted and its requests proceed. The
    # private-address SSRF guard and the domain lists apply in every mode, "off"
    # included.
    SettingField("net_mode", Widget.SELECT, "Network access",
                 "\"Off\": no web, and no model downloads unless allowed. \"Ask first\": chat and "
                 "coder ask; jobs and other programs do not; an unwatched coder stays offline "
                 "unless you allow it. \"Allow\": no question first.",
                 group="Network", owner="web", options=["off", "ask", "allow"], tier=Tier.OWNER),
    SettingField("net_allow", Widget.LIST, "Allowed domains",
                 "Only these domains for the model and model downloads; also list the sites your "
                 "models come from. example.com includes its subdomains. Empty = any. Not for "
                 "updates or the runtime download.",
                 group="Network", owner="web", tier=Tier.OWNER),
    # Owner-only: net_deny is the suppressive half of the domain policy and is
    # stored verbatim, so a non-owner could clear it and un-block every host
    # the owner blocked.
    SettingField("net_deny", Widget.LIST, "Denied domains",
                 "Domains the model and model downloads never reach, also when they are in "
                 "\"Allowed domains\". Empty = none. Not for updates or the runtime download.",
                 group="Network", owner="web", tier=Tier.OWNER),
    SettingField("net_allow_private", Widget.TOGGLE,
                 "Open my network to the model",
                 "Lets the model reach this computer (loopback) and your own network (private "
                 "addresses), but not link-local or cloud metadata. A web page could exploit "
                 "that. Off by default; turn it on only if needed.",
                 # admin_only: flipping this relaxes the server-wide SSRF guard, so
                 # it widens a network trust boundary exactly like the rag_* folder
                 # keys widen a filesystem one - a non-owner config:write key must not
                 # be able to set it (else it could reach loopback/private services
                 # via any model-initiated fetch). See routes/config.py admin_only gate.
                 group="Network", owner="web", tier=Tier.OWNER),
    SettingField("net_allow_model_downloads", Widget.TOGGLE,
                 "Allow model downloads while network access is off",
                 "Lets you download models, voices, engines and Python packages and search for "
                 "models while \"Network access\" is \"Off\". The model itself stays offline.",
                 # admin_only: same reasoning as net_allow_private - this loosens a
                 # network-policy floor, so a non-owner config:write key must not be
                 # able to set it.
                 group="Network", owner="web", tier=Tier.OWNER),
    # admin_only: this names WHERE every web search is sent, so without the gate
    # a non-owner could re-point the search channel at a host it controls and
    # receive the owner's queries - the same "where does data go" boundary that
    # makes bugreport_upload_url and update_url admin_only.
    SettingField("net_search_url", Widget.TEXT, "Search backend URL",
                 "Address of your own SearXNG server. Searches then go only there. Blank uses the "
                 "search services you switched on, or Wikipedia until you choose.",
                 group="Network", owner="web", tier=Tier.OWNER),
    # Also chosen in the chat's "Allow web access?" window. Owner-only like
    # net_search_url: it names who gets the search words. Its value keeps the
    # order it is given in (_validate_search_services).
    SettingField("web_search_services", Widget.LIST, "Search services",
                 "Who gets your search words. LocaLM asks the ticked ones from top "
                 "to bottom, until one answers. Most keep the words and may use them "
                 "to train AI. None ticked = only Wikipedia, and the chat asks you.",
                 group="Network", owner="web", tier=Tier.OWNER,
                 options=["parallel", "keenable", "exa", "you", "tavily", "brave",
                          "wikipedia"]),
    SettingField("tavily_api_key", Widget.HIDDEN, "Tavily API key",
                 "Your own key for web search with Tavily.",
                 group="Network", owner="web", tier=Tier.OWNER, secret=True),
    SettingField("exa_api_key", Widget.HIDDEN, "Exa API key",
                 "Your own key for web search with Exa.",
                 group="Network", owner="web", tier=Tier.OWNER, secret=True),
    SettingField("keenable_api_key", Widget.HIDDEN, "Keenable API key",
                 "Your own key for web search with Keenable.",
                 group="Network", owner="web", tier=Tier.OWNER, secret=True),
    SettingField("brave_search_api_key", Widget.HIDDEN, "Brave Search API key",
                 "Your own key for web search with Brave.",
                 group="Network", owner="web", tier=Tier.OWNER, secret=True),
    # owner="core", not "web": this is the GUI's own renderer, so it must stay
    # visible on an install with no web plugin. admin_only for the same reason
    # net_search_url is - it decides whether rendering a reply causes an outbound
    # request at all, which is a "where does data go" boundary, and a non-owner
    # config:write key must not be able to switch it on.
    # A remote image a model links is an exfiltration channel: the ADDRESS
    # ITSELF carries the data, and the fetch happens the moment the reply
    # renders.
    #
    # "on" does not close that channel. It moves the request from the user's
    # browser to this server, so the remote site never learns their IP, their
    # browser, or which page they were on, and the fetch obeys the same SSRF
    # guard and allow/deny domain lists as every other outbound request localm
    # makes. It ships OFF.
    #
    # "ask" closes the channel for an ARBITRARY host: the route refuses with 428
    # until the request carries the reader's consent for that ORIGIN, so no
    # fetch happens for a host they have not seen. Consent is per-ORIGIN, not
    # per-image, since the payload is in the URL.
    SettingField("gui_proxy_remote_images", Widget.SELECT,
                 "Show remote images in replies (fetched by this machine)",
                 "Loads pictures from the web in replies: \"Off\" (default), \"Ask first\" (once "
                 "per site and conversation) or \"On\". This computer fetches them, not your "
                 "browser, and the site sees its address.",
                 # Spelled out rather than imported from config: every
                 # localm.config import in this module is LAZY (inside a
                 # function), because importing config runs its data-directory
                 # detection, and a module-level import here would drag that into
                 # merely importing the schema.
                 # test_the_modes_match_config_s_own_constants pins these two
                 # to config.REMOTE_IMAGE_MODES / REMOTE_IMAGE_LEGACY_BOOL so
                 # the copy cannot drift.
                 options=["off", "ask", "on"],
                 legacy_bool=("off", "on"),
                 # Reachable in the default keyless install regardless: the schema
                 # route treats open mode as operator
                 # (caller_is_operator), so admin_only hides this from a SCOPED key, not
                 # from the ordinary single-user GUI.
                 group="Network", tier=Tier.OWNER),
    # ---- Browser automation (plugin) ----
    SettingField("browser_enabled", Widget.TOGGLE,
                 "Let the model drive a web browser",
                 "Lets a model open and use web pages, within your network rules. Off by default. "
                 "A key needs \"browser\", and in the coder also \"coder:full\". An open coder "
                 "session keeps the old value.",
                 group="Network", owner="browser", tier=Tier.OWNER),
    SettingField("browser_engine", Widget.SELECT, "Browser to drive",
                 "\"The one LocaLM downloads\", or \"One installed here\": Chrome, Chromium, Edge "
                 "or Brave. Both start with an empty profile, without your logins.",
                 group="Network", owner="browser", tier=Tier.OWNER,
                 options=["bundled", "system"]),
    SettingField("browser_headless", Widget.TOGGLE, "Run the browser hidden",
                 "On by default. Off opens a window you can watch on the computer that runs "
                 "LocaLM. The \"Browser\" page shows what the browser does either way.",
                 group="Network", owner="browser", tier=Tier.CONFIG_WRITE),
    SettingField("browser_custom_domain_rules", Widget.TOGGLE,
                 "Use browser-specific domain rules",
                 "Off by default. On adds the two domain lists for the browser. They can only "
                 "narrow what the rules for all web access allow, never widen it. An open browser "
                 "keeps the rules it started with.",
                 group="Network", owner="browser", tier=Tier.OWNER),
    SettingField("browser_allow", Widget.LIST, "Browser allowed domains",
                 "The only domains the browser may open, with \"Use browser-specific domain "
                 "rules\" on. Empty = all that the general rules allow.",
                 group="Network", owner="browser", tier=Tier.OWNER),
    SettingField("browser_deny", Widget.LIST, "Browser denied domains",
                 "Domains the browser never opens, with \"Use browser-specific domain rules\" on. "
                 "They add to \"Denied domains\".",
                 group="Network", owner="browser", tier=Tier.OWNER),
    SettingField("browser_inline_live_view", Widget.TOGGLE,
                 "Show the agent's browser inline in the coder session",
                 "Shows the coder's browser inside the coder session too, not only on the "
                 "\"Browser\" page. Off by default. Each session checks this once, when it first "
                 "uses the browser.",
                 group="Coder", owner="browser", tier=Tier.CONFIG_WRITE),
    # ---- Preview (GUI renderer, core) ----
    # owner="core": the artifact canvas is the GUI's own renderer and stays
    # visible on an install with no plugin beyond chat.
    SettingField("gui_preview_enabled", Widget.TOGGLE,
                 "Preview of generated pages",
                 "Adds a preview button to a reply with a complete HTML page or SVG picture. The "
                 "preview has no access to the internet or to LocaLM. On by default.",
                 group="Chat", tier=Tier.OWNER),
    SettingField("gui_preview_owner_only", Widget.TOGGLE,
                 "Preview only for the owner",
                 "Shows the preview button to the owner only, not to other API keys. The reply "
                 "text stays the same.",
                 group="Chat", tier=Tier.OWNER),
    SettingField("canvas_allow_navigation", Widget.TOGGLE,
                 "Let the preview open other pages",
                 "Lets a page in the preview open other web pages. The address it opens can carry "
                 "data out. Off, the default, closes the preview instead.",
                 group="Chat", tier=Tier.OWNER),
    # ---- Voice (plugin) ----
    SettingField("voice_stt_model", Widget.SELECT, "Speech-to-text model",
                 "Size of the Whisper model used for transcription. Larger models are more "
                 "accurate, but slower and use more memory.",
                 group="Voice", owner="voice",
                 options=["tiny", "base", "small", "medium"], tier=Tier.CONFIG_WRITE),
    SettingField("voice_stt_language", Widget.TEXT, "Speech-to-text language",
                 "The language you speak, such as en or de. Blank = LocaLM detects it from the "
                 "audio.",
                 group="Voice", owner="voice", tier=Tier.CONFIG_WRITE),
]


# --------------------------------------------------------------------------- #
#  Validation: coerce + check a dict of config updates against the schema.    #
#  Single source of truth for PATCH /v1/config and `localm config`, so        #
#  neither can persist an unknown key, a wrong-typed value, a SELECT value    #
#  outside its options, or an out-of-range number. The GUI form submits       #
#  strings; raw API clients submit native JSON types - both are coerced here. #
# --------------------------------------------------------------------------- #

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _field_map() -> dict:
    return {f.key: f for f in CORE_FIELDS}


def _to_bool(key: str, val):
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):   # JSON clients that send 1/0
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
    raise ValueError(f"{key}: expected a boolean, got {val!r}")


def _to_number(key: str, val, *, want_int: bool, lo, hi):
    if isinstance(val, bool):       # bool is an int subclass - reject as a number
        raise ValueError(f"{key}: expected a number, not a boolean")
    # A float with a fractional part is refused for an integer field, the same
    # as the string "1.5" is; a whole float such as 2.0 is accepted.
    if want_int and isinstance(val, float) and math.isfinite(val) and not val.is_integer():
        raise ValueError(f"{key}: expected an integer, got {val!r}")
    try:
        # OverflowError: int(float("inf")) raises it, and it is neither a
        # TypeError nor a ValueError - without this an inf into an int field
        # would leak an uncaught OverflowError out of validate_update.
        num = int(val) if want_int else float(val)
    except (TypeError, ValueError, OverflowError) as e:
        kind = "an integer" if want_int else "a number"
        raise ValueError(f"{key}: expected {kind}, got {val!r}") from e
    # NaN/inf pass every < / > bounds check below (NaN compares False to all, inf
    # only trips a finite upper bound), so a non-finite float would otherwise be
    # persisted and then 500 every GET/PATCH /v1/config (FastAPI renders with
    # allow_nan=False). int coercion can never produce a non-finite value, so this
    # only guards the float path. Mirrors the gpu_split_ratios guard below.
    if not want_int and not math.isfinite(num):
        raise ValueError(f"{key}: expected a finite number, got {val!r}")
    if lo is not None and num < lo:
        raise ValueError(f"{key}: {num} is below the minimum {lo}")
    if hi is not None and num > hi:
        raise ValueError(f"{key}: {num} is above the maximum {hi}")
    return num


def _to_str_list(key: str, val):
    if isinstance(val, str):
        listed = _json_list(val)
        if listed is not None:
            val = listed
        else:
            return [s.strip() for s in val.split(",") if s.strip()]
    if isinstance(val, (list, tuple)):
        return [str(s).strip() for s in val if str(s).strip()]
    raise ValueError(f"{key}: expected a list of strings, got {val!r}")


def _json_list(text: str):
    """The list *text* spells as a JSON array (``["a", "b"]``), else None.

    A bracketed string that is not valid JSON (an IPv6 literal such as
    ``[::1]``) is None, so it stays a comma-separated entry."""
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        parsed = json.loads(s)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, list) else None


def _validate_key_presets(val):
    """Validate the key_presets config: a list of {name, scopes} bundles. Each
    name is a non-empty string and each scopes is a list of KNOWN scope strings
    (an unknown/typo'd scope is rejected so a preset can never carry a capability
    that does not exist). Returns the normalized list."""
    from localm import scopes as S
    if not isinstance(val, list):
        raise ValueError("key_presets: expected a list of {name, scopes} objects")
    out = []
    for i, item in enumerate(val):
        if not isinstance(item, dict):
            raise ValueError(f"key_presets[{i}]: expected an object")
        name = str(item.get("name", "")).strip()
        if not name:
            raise ValueError(f"key_presets[{i}]: a name is required")
        raw = item.get("scopes", [])
        if not isinstance(raw, list):
            raise ValueError(f"key_presets[{i}].scopes: expected a list")
        clean = S.normalize(raw)
        bad = [s for s in clean if not S.is_valid_scope(s)]
        if bad:
            raise ValueError(f"key_presets[{i}]: unknown scope(s): {', '.join(bad)}")
        out.append({"name": name, "scopes": clean})
    return out


def _validate_avatar_value(key: str, val) -> str:
    """Validate one avatar value: "", a short emoji/text glyph, or a raster
    data URI. See _AVATAR_DATA_URI_RE / test_avatar_value_rejects_url_or_path."""
    if val is None:
        return ""
    s = str(val)
    if not s:
        return ""
    if _AVATAR_DATA_URI_RE.match(s):
        if len(s) > _AVATAR_MAX_DATA_URI_LEN:
            raise ValueError(
                f"{key}: image is too large ({len(s)} bytes encoded, max "
                f"{_AVATAR_MAX_DATA_URI_LEN})")
        return s
    if "://" in s or s.startswith("data:") or "\\" in s or "/" in s:
        raise ValueError(
            f"{key}: must be a short glyph or an uploaded png/jpeg/gif/webp "
            f"image, never a URL or a path, got {s!r}")
    if len(s) > _AVATAR_MAX_GLYPH_LEN:
        raise ValueError(
            f"{key}: glyph is too long ({len(s)} characters, max "
            f"{_AVATAR_MAX_GLYPH_LEN})")
    return s


def _validate_avatar_overrides(key: str, val) -> dict:
    """Validate model_avatar_overrides: {model_id: avatar_value}, each value
    checked with _validate_avatar_value. An empty value clears that entry."""
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise ValueError(f"{key}: expected an object of {{model_id: icon}}")
    out: dict = {}
    for model_id, icon in val.items():
        mid = str(model_id).strip()
        if not mid:
            raise ValueError(f"{key}: a model id is required")
        checked = _validate_avatar_value(f"{key}[{mid}]", icon)
        if checked:
            out[mid] = checked
    return out


def _validate_background_value(key: str, val) -> str:
    """Validate chat_background: "" or a raster data URI. See
    _AVATAR_DATA_URI_RE / _BACKGROUND_MAX_DATA_URI_LEN."""
    s = str(val)
    if not s:
        return ""
    if _AVATAR_DATA_URI_RE.match(s):
        if len(s) > _BACKGROUND_MAX_DATA_URI_LEN:
            raise ValueError(
                f"{key}: image is too large ({len(s)} bytes encoded, max "
                f"{_BACKGROUND_MAX_DATA_URI_LEN})")
        return s
    shown = s if len(s) <= _BACKGROUND_ERROR_PREVIEW_LEN else (
        s[:_BACKGROUND_ERROR_PREVIEW_LEN] + "...")
    raise ValueError(
        f"{key}: must be an uploaded png/jpeg/gif/webp image, never a URL or "
        f"a path, got {shown!r}")


def _validate_user_name(key: str, val) -> str:
    """Validate user_name: a plain, length-capped display string. Blank clears
    it (the client falls back to "You")."""
    s = str(val).strip()
    if len(s) > _USER_NAME_MAX_LEN:
        raise ValueError(
            f"{key}: name is too long ({len(s)} characters, max "
            f"{_USER_NAME_MAX_LEN})")
    return s


def _validate_settings_custom(key: str, val) -> list:
    """Validate settings_custom: the names of settings and cards, without
    duplicates and in the given order. A name no setting carries any more is kept, so
    a tick survives while its plugin is off. An empty list clears it."""
    names = list(dict.fromkeys(_to_str_list(key, val)))
    for name in names:
        if not _SETTINGS_ITEM_RE.fullmatch(name):
            raise ValueError(f"{key}: {name[:80]!r} is not the name of a setting")
    if len(names) > _SETTINGS_CUSTOM_MAX:
        raise ValueError(f"{key}: {len(names)} names, max {_SETTINGS_CUSTOM_MAX}")
    return names


# NUMBER fields whose default is None (unset) and whose value is an integer;
# a blank value clears them.
_NULLABLE_INT_NUMBERS = frozenset({"spec_draft_tokens", "diffusion_steps", "embedding_gpu_layers"})
_NULLABLE_FLOAT_NUMBERS = frozenset({"rag_rerank_min_score"})


#: The short form ``localm config web_search_services`` takes for every service
#: that needs no account, followed by Wikipedia.
NO_ACCOUNT_SERVICES = "no-account"
#: The ids ``web_search_services`` may hold. Equal to
#: ``web_retrieval.services.SERVICE_IDS``; see
#: test_the_setting_knows_exactly_the_services_of_the_table.
WEB_SEARCH_SERVICE_IDS = ("parallel", "keenable", "exa", "you", "tavily", "brave",
                          "wikipedia")
_NO_ACCOUNT_IDS = ("parallel", "keenable", "exa", "you", "wikipedia")


def _validate_search_services(key: str, val) -> Optional[list]:
    """The service ids in *val* (a list or a comma-separated string) in order,
    without repeats, or None for none. Raises ValueError on an unknown id."""
    out: list = []
    for item in _to_str_list(key, val):
        name = item.strip().lower()
        for one in (_NO_ACCOUNT_IDS if name == NO_ACCOUNT_SERVICES else (name,)):
            if one not in WEB_SEARCH_SERVICE_IDS:
                raise ValueError(
                    f"{key}: {item!r} is not one of "
                    f"{', '.join((*WEB_SEARCH_SERVICE_IDS, NO_ACCOUNT_SERVICES))}")
            if one not in out:
                out.append(one)
    return out or None


def _validate_sampler(key: str, val):
    """A value of an optional sampler (``sampler_values.checked``); a blank ``min_p`` is None."""
    if key == sampler_values.MIN_P and (val is None or (isinstance(val, str) and not val.strip())):
        return None
    try:
        return sampler_values.checked(key, val)
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from e


def _validate_one(key: str, val, field: SettingField, default):
    if key in sampler_values.SAVED_DEFAULTS:
        return _validate_sampler(key, val)
    nullable = default is None
    widget = field.widget

    if val is None:
        if nullable or widget in (Widget.TEXT, Widget.FOLDER, Widget.PATH, Widget.SECRET):
            return None
        raise ValueError(f"{key}: a value is required (got null)")

    if widget == Widget.TOGGLE:
        return _to_bool(key, val)

    if widget == Widget.NUMBER:
        if key in _NULLABLE_INT_NUMBERS:
            if isinstance(val, str) and not val.strip():
                return None
            return _to_number(key, val, want_int=True, lo=field.min, hi=field.max)
        if key in _NULLABLE_FLOAT_NUMBERS:
            if isinstance(val, str) and not val.strip():
                return None
            return _to_number(key, val, want_int=False, lo=field.min, hi=field.max)
        want_int = isinstance(default, int) and not isinstance(default, bool)
        return _to_number(key, val, want_int=want_int, lo=field.min, hi=field.max)

    if widget == Widget.SELECT:
        s = "" if val == "" else str(val)
        if s == "" and nullable:
            return None
        if field.options and s in field.options:
            return s
        if field.legacy_bool:
            try:
                b = _to_bool(key, val)
            except ValueError:
                pass
            else:
                return field.legacy_bool[1] if b else field.legacy_bool[0]
        raise ValueError(f"{key}: {val!r} is not one of {field.options}")

    if widget == Widget.LIST:
        if key == "web_search_services":
            return _validate_search_services(key, val)
        items = _to_str_list(key, val)
        if field.options:
            unknown = [i for i in items if i not in field.options]
            if unknown:
                raise ValueError(f"{key}: {unknown[0]!r} is not one of {field.options}")
            items = [o for o in field.options if o in items]
        return items

    if widget == Widget.PATHLIST:
        # A list of folder paths. Run each through the RAG indexer's hard floor
        # (confine_index_path with policy=None = only the always-denied checks: the
        # localm data dir and credential folders), so a root that could never be
        # indexed is rejected at SAVE time with a clear error instead of being
        # silently useless. Store the resolved absolute path (what indexing_policy
        # compares against) and drop duplicates, preserving order.
        from localm.rag.store import confine_index_path
        out: list = []
        seen: set = set()
        for item in _to_str_list(key, val):
            try:
                rp = str(confine_index_path(item))
            except ValueError as e:
                raise ValueError(f"{key}: {e}") from e
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
        return out

    if widget == Widget.HIDDEN:
        if key == "logo_style":
            s = str(val)
            if s in LOGO_STYLE_IDS:
                return s
            raise ValueError(f"{key}: {val!r} is not one of {LOGO_STYLE_IDS}")
        if key == "language":
            s = str(val)
            if s in LANGUAGE_IDS:
                return s
            raise ValueError(f"{key}: {val!r} is not one of {LANGUAGE_IDS}")
        if key == "settings_view":
            s = str(val)
            if s in SETTINGS_VIEW_IDS:
                return s
            raise ValueError(f"{key}: {val!r} is not one of {SETTINGS_VIEW_IDS}")
        if key == "settings_help":
            s = str(val)
            if s in SETTINGS_HELP_IDS:
                return s
            raise ValueError(f"{key}: {val!r} is not one of {SETTINGS_HELP_IDS}")
        if key == "settings_custom":
            return _validate_settings_custom(key, val)
        if key == "key_presets":
            return _validate_key_presets(val)
        if key == "memory_search_offer":
            return _to_bool(key, val)
        if key == "gpu_choice_follows":
            if str(val) in GPU_CHOICE_FOLLOWS:
                return str(val)
            raise ValueError(f"{key}: {val!r} is not one of {GPU_CHOICE_FOLLOWS}")
        if key == "main_gpu_index":
            # A HIDDEN NUMBER-shaped field (the dedicated GPU selector renders it,
            # not the generic number box - see its schema comment). val may arrive
            # as a JSON int (GUI) or a CLI string (`localm config main_gpu_index
            # 1`); route it through the shared _to_number helper so config.json
            # stores a real int and this field inherits the SAME coercion guards
            # as every other number (bool/NaN/inf/overflow rejection). A separate
            # hand-rolled int(val) here would leak an uncaught OverflowError on
            # inf (int(float("inf"))). Blank clears the choice: every card.
            if isinstance(val, str) and not val.strip():
                return None
            return _to_number(key, val, want_int=True, lo=field.min, hi=field.max)
        if key == "gpu_split_indices":
            # A HIDDEN list-of-ints field (the checkbox row renders it, not a
            # generic list box). Accepts a CLI CSV string ("0,1") or a GUI JSON
            # list of ints - _to_str_list normalizes either shape to string
            # tokens first (same convention Widget.LIST fields use), then each
            # token is coerced/bounded via the shared _to_number helper (also
            # rejects booleans). Empty/null clears the split (single-GPU).
            if val is None:
                return None
            tokens = _to_str_list(key, val)
            if not tokens:
                return None
            return [_to_number(key, t, want_int=True, lo=0, hi=MAX_GPU_SPLIT_INDEX)
                    for t in tokens]
        if key == "gpu_split_ratios":
            # Same shape as gpu_split_indices, but positive floats (a ratio of
            # 0 or below is meaningless - llama.cpp would give that device no
            # share at all, silently dropping it from the split). _to_number now
            # rejects non-finite floats itself; the explicit isfinite check below
            # stays as defense-in-depth right at the native tensor_split ctypes
            # boundary, alongside the >0 check that _to_number does not do.
            if val is None:
                return None
            tokens = _to_str_list(key, val)
            if not tokens:
                return None
            out: list = []
            for t in tokens:
                r = _to_number(key, t, want_int=False, lo=None, hi=None)
                if not math.isfinite(r):
                    raise ValueError(f"{key}: {r} must be a finite number")
                if r <= 0:
                    raise ValueError(f"{key}: {r} must be greater than 0")
                out.append(r)
            return out
        if key == "max_resident_models":
            # A HIDDEN nullable INT (see its schema comment). Blank clears the
            # cap back to "no cap", so "" is accepted here rather than falling
            # into _to_number, where int("") is a hard error.
            if isinstance(val, str) and not val.strip():
                return None
            return _to_number(key, val, want_int=True, lo=field.min, hi=field.max)
        if key == "pinned_models":
            # A HIDDEN list-of-strings field: HIDDEN skips the Widget.LIST
            # branch above, so normalize here. Accepts a CLI CSV string
            # ("a,b") or a JSON list; empty clears every pin.
            tokens = _to_str_list(key, val)
            return tokens or None
        if key in ("user_avatar", "model_avatar_default"):
            return _validate_avatar_value(key, val)
        if key == "model_avatar_overrides":
            return _validate_avatar_overrides(key, val)
        if key == "chat_background":
            return _validate_background_value(key, val)
        if key == "user_name":
            return _validate_user_name(key, val)
        if key == "llama_runtime_history":
            if not isinstance(val, list) or not all(isinstance(entry, dict) for entry in val):
                raise ValueError(f"{key}: expected a list of objects")
            return val
        # plugins_enabled (list) / plugins (dict): managed by the engine, not the
        # settings form, but accepted with the right container type for the
        # GET->PATCH round-trip the GUI does.
        if isinstance(default, list):
            if not isinstance(val, list):
                raise ValueError(f"{key}: expected a list")
            return [str(s) for s in val]
        if isinstance(default, dict):
            if not isinstance(val, dict):
                raise ValueError(f"{key}: expected an object")
            return val
        return val

    # TEXT / FOLDER / PATH / SECRET
    if key == "bind_host":
        # Store "" (loopback default) or a value the server can actually bind:
        # 'localhost' or an IP literal. Rejecting everything else AT WRITE TIME
        # is what keeps the Settings > Server & network > Restart server flow
        # safe: an unbindable value would only surface as a startup failure, and the user who set
        # it from the GUI may have no terminal to recover from one. The read
        # site (cli._resolve_bind_host) re-checks with the same predicate as
        # defense in depth against a hand-edited config.json.
        from localm.bindhost import is_valid_bind_host
        s = "" if val is None else str(val).strip()
        if not s:
            return ""
        if not is_valid_bind_host(s):
            raise ValueError(
                f"bind_host: {val!r} is not a bindable address - use an IP "
                f"literal (0.0.0.0 or :: for every interface, or one "
                f"interface's IP like 192.168.1.20 or 2001:db8::5) or "
                f"localhost; blank = this computer only. Hostnames, host:port "
                f"values and zone-scoped addresses like fe80::1%eth0 are not "
                f"accepted (the port has its own setting, and a zone index "
                f"only means anything on the machine that wrote it).")
        return s
    if key in ("tls_cert", "tls_key"):
        # A non-empty value must point at an existing file NOW, so a typo is a
        # clear save-time error instead of a silent fallback at the next
        # restart (the startup read falls back to the built-in cert when the
        # pair is unusable - see cli._resolve_tls - which keeps the server
        # alive but is not what the user asked for; catch it here first).
        from pathlib import Path
        s = "" if val is None else str(val).strip()
        if not s:
            return ""
        _refuse_unsafe_path(key, s)
        try:
            is_file = Path(s).is_file()
        except OSError:
            is_file = False
        if not is_file:
            raise ValueError(f"{key}: file not found: {s}")
        return s
    if key == "mdns_name":
        # Store the sanitized DNS label, not the raw input, so config.json always
        # holds a valid mDNS name (ASCII letters/digits/hyphens) whatever was typed.
        # Gate on what actually SANITIZES to a usable label - not str.isalnum(),
        # which is Unicode-aware and would let a non-ASCII name (e.g. Greek/CJK)
        # pass the guard and then silently strip to the "localm" default. A name
        # that reduces to nothing raises here rather than falling back to the
        # default.
        from localm.netname import normalize_label
        s = "" if val is None else str(val).strip()
        if not s:
            raise ValueError("mdns_name: a name is required (letters, digits, hyphens)")
        label = normalize_label(s)
        if not label:
            raise ValueError(
                f"mdns_name: {val!r} has no usable characters "
                f"(need ASCII letters, digits, or hyphens)")
        return label
    if key == "allowed_hosts":
        return _coerce_allowed_hosts(val)
    if key == "cors_origins":
        # None | "*" | list of origins; a comma string becomes a list so the
        # server's CORS handling (which only honours "*"/list) actually applies.
        # A list is validated here rather than via _to_str_list (which str()-
        # coerces non-strings and has no length cap) because this allowlist is
        # security-relevant and _to_str_list's coercion is depended on by other
        # callers (gpu_split_indices/gpu_split_ratios feed it numeric tokens).
        if isinstance(val, (list, tuple)):
            if len(val) > MAX_CORS_ORIGINS:
                raise ValueError(
                    f"{key}: too many origins ({len(val)}), max {MAX_CORS_ORIGINS}")
            if not all(isinstance(s, str) for s in val):
                raise ValueError(f"{key}: expected a list of strings, got {val!r}")
            return [s.strip() for s in val if s.strip()]
        s = str(val).strip()
        if not s:
            return None
        if s == "*":
            return "*"
        return _to_str_list(key, s)
    if isinstance(val, str):
        s = val.strip()
        if s and (widget in (Widget.FOLDER, Widget.PATH) or key in HOST_PATH_KEYS):
            _refuse_unsafe_path(key, s)
        return s or (None if nullable else "")
    raise ValueError(f"{key}: expected a string, got {val!r}")


def _coerce_allowed_hosts(val):
    """None (blank), "*", or a list of normalised host names (see
    bindhost.normalize_host_name) from a list or a comma-separated string. An
    entry that is not a host name raises ValueError naming it."""
    from localm.bindhost import normalize_host_name
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        if not all(isinstance(s, str) for s in val):
            raise ValueError(f"allowed_hosts: expected a list of strings, got {val!r}")
        entries = [s.strip() for s in val if s.strip()]
    else:
        s = str(val).strip()
        if not s:
            return None
        if s == "*":
            return "*"
        entries = [p.strip() for p in s.split(",") if p.strip()]
    if len(entries) > MAX_ALLOWED_HOSTS:
        raise ValueError(
            f"allowed_hosts: too many names ({len(entries)}), max {MAX_ALLOWED_HOSTS}")
    out: list[str] = []
    for entry in entries:
        if entry == "*":
            raise ValueError('allowed_hosts: "*" must be the whole value, not a list entry')
        norm = normalize_host_name(entry)
        if norm is None:
            raise ValueError(f"allowed_hosts: {entry!r} is not a host name or address")
        if norm not in out:
            out.append(norm)
    return out or None


# Text-widget settings whose value is a host folder path (or a keyword).
HOST_PATH_KEYS = frozenset({"temp_location"})

# Text settings that take the name of a model or a file.
NAME_OR_PATH_KEYS = frozenset({
    "coder_reviewer_model", "comfy_launch_cmd", "embedding_model", "launch_cmd",
    "native_clip_g", "native_clip_l", "native_clip_vision", "native_dit",
    "native_high_noise_model", "native_llm", "native_lm", "native_model", "native_t5xxl",
    "native_text_encoder", "native_vae", "native_vocoder", "spec_draft_model"})


def is_path_setting(key: str) -> bool:
    """True when the setting *key*, or a media plugin's own setting of that name,
    may hold a file, a folder or a list of them."""
    return key in HOST_PATH_KEYS or key in NAME_OR_PATH_KEYS or any(
        f.key == key and f.widget in (Widget.PATH, Widget.FOLDER, Widget.PATHLIST)
        for f in (*CORE_FIELDS, *MEDIA_PLUGIN_FIELDS))


def _refuse_unsafe_path(key: str, path: str) -> None:
    """Raise ValueError naming *key* when *path* is a UNC or device path, by the
    same rule the job folder and model relocate apply
    (``pathsafe.reject_unsafe_path_string``)."""
    from localm.pathsafe import reject_unsafe_path_string
    try:
        reject_unsafe_path_string(path)
    except ValueError as e:
        raise ValueError(f"{key}: {e}: {path!r}") from e


_save_checks: list = []


def add_save_check(check) -> None:
    """Have *check(changed)* asked before a settings save over the API.
    *changed* holds the changed settings and the tokens and keys being saved;
    the check returns ``(refusal, warnings)``, and a non-empty refusal stops the
    save. Adding the same function again has no effect."""
    if check not in _save_checks:
        _save_checks.append(check)


def remove_save_check(check) -> None:
    """Stop asking *check*."""
    if check in _save_checks:
        _save_checks.remove(check)


def run_save_checks(changed: dict) -> tuple:
    """``(refusal, warnings)`` of every save check for the *changed* settings:
    the first refusal, and all warnings. A check that raises is logged and adds
    a warning."""
    warnings: list = []
    for check in list(_save_checks):
        try:
            refusal, said = check(changed)
        except Exception as e:
            logging.getLogger("localm").warning(
                "A settings save check failed: %s", type(e).__name__)
            warnings.append("A setting was saved without its check "
                            f"({type(e).__name__}).")
            continue
        warnings.extend(said)
        if refusal:
            return refusal, warnings
    return "", warnings


def validate_update(updates: dict) -> dict:
    """Coerce + validate a dict of config updates against CORE_FIELDS.

    Returns a new dict of normalized, correctly-typed values. Raises ValueError
    on an unknown key, a value that cannot be coerced to the field's type, a
    SELECT value outside its options, or a number outside its min/max."""
    from localm.config import DEFAULT_CONFIG
    fields = _field_map()
    out: dict = {}
    for key, val in updates.items():
        if key not in DEFAULT_CONFIG:
            raise ValueError(f"unknown config key: {key!r}")
        field = fields.get(key)
        if field is None:                  # schema/config drift (a test guards this)
            out[key] = val
            continue
        out[key] = _validate_one(key, val, field, DEFAULT_CONFIG[key])
    return out


def all_widgets() -> set:
    """Every defined widget string."""
    return {v for k, v in vars(Widget).items()
            if not k.startswith("_") and isinstance(v, str)}


def fields_by_owner(owner: str) -> list:
    return [f for f in CORE_FIELDS if f.owner == owner]


def admin_only_keys() -> set:
    """Config keys flagged owner-only (``admin_only``). A non-ADMIN caller may
    neither see them in the schema nor write them via PATCH /v1/config, because
    they widen a trust boundary (e.g. the rag_* indexing settings define which
    host folders the indexer may read). The single source of truth for both gates."""
    return {f.key for f in CORE_FIELDS if f.admin_only}


def engine_managed_keys() -> set:
    """Config keys that hold engine/plugin STATE rather than a setting, and that
    PATCH /v1/config must therefore refuse to a non-ADMIN caller.

    validate_update has no schema for what lives INSIDE these keys, so the HIDDEN
    branch stores them verbatim (``plugins``) or with only a per-element str()
    (``plugins_enabled``). Their real write surfaces DO validate, and each guards
    a boundary the generic settings route knows nothing about:

      - ``plugins``         -> POST /v1/tts/config requires an owner for
                               library/wasm_paths (a script every browser
                               imports), and POST /v1/media/config/<name>
                               requires one for launch_cmd/api_url (a shell
                               command / a render target).
      - ``plugins_enabled`` -> POST /api/plugins/<name>/enable requires the
                               PLUGINS_ADMIN scope, which a config:write key
                               need not hold.

    Without this gate the generic route outranks the specific one: a non-owner
    config:write key could write the same state and skip both the value check
    and the stronger scope.

    Unlike admin_only_keys these are WRITE-gated only - the values stay
    readable. Keep this derived from the flag, not a literal set."""
    return {f.key for f in CORE_FIELDS if f.engine_managed}


def schema_json(values: Optional[dict] = None, *, is_owner: bool = True) -> list:
    """Serialize the core schema, injecting each non-secret field's current
    default from DEFAULT_CONFIG (or *values* if given). The GUI renders this.

    When *is_owner* is False, owner-only fields (``admin_only``) are OMITTED, so a
    non-owner never receives the control (the write is also refused server-side;
    hiding it here just avoids rendering a field they cannot use). Callers that
    are not request-scoped (the CLI, tests) default to owner (see everything).

    Auto-detect fields also carry an ``auto`` value: the path localm would
    resolve when the field is left blank, so the GUI can SHOW it (filled, greyed)
    instead of an empty box that hides what is actually in use. Today only
    ``binary_dir`` resolves one (the bundled llama.cpp runtime).

    A model-source credential field (``CREDENTIAL_KEYS``) also carries
    ``status_unknown``: True when its store file exists but could not be read,
    in which case ``is_set`` and ``env_set`` are both False.

    A field of ``keys_kept_when_set`` also carries ``chosen``: whether somebody set
    it, at whatever value; a null or blank value sent for it unsets it."""
    from localm.config import DEFAULT_CONFIG, config_key_stored, keys_kept_when_set
    base = DEFAULT_CONFIG if values is None else values
    # The GUI's Media section skips group="Media" fields in the flat form and
    # shows per-plugin-mapped globals ONLY inside the per-plugin boxes, so it
    # must be able to tell which those are FROM THE SCHEMA rather than from a
    # client-side name allowlist, which renders any field missing from it
    # nowhere. MEDIA_PLUGIN_FIELDS is the single source of truth; every OTHER
    # Media field renders in the section's shared box by default, so a future
    # field cannot silently vanish.
    media_mapped = {m.global_key for m in MEDIA_PLUGIN_FIELDS}
    out = []
    for f in CORE_FIELDS:
        if f.admin_only and not is_owner:
            continue
        d = f.to_json()
        if f.group == "Media":
            d["media_per_plugin"] = f.key in media_mapped
        if f.secret:
            from localm.model_source_credentials import (CREDENTIAL_KEYS,
                                                         get_credential_source)
            if f.key in CREDENTIAL_KEYS:
                src = get_credential_source(f.key)
                d["status_unknown"] = (src == "unreadable")
                d["is_set"] = src in ("stored", "env")
                d["env_set"] = (src == "env")
            elif values is not None and f.key in values:
                val = values[f.key]
                d["is_set"] = bool(val)
                d["env_set"] = False
            elif f.key in base:
                d["is_set"] = bool(base[f.key])
                d["env_set"] = False
            else:
                d["is_set"] = False
                d["env_set"] = False
        else:
            if f.key in base:
                d["default"] = base[f.key]
            # The SHIPPED default, independent of `base` above: `base` is the CURRENT
            # value (load_config(), which after a save is the user's own override), so
            # `default` alone cannot tell the GUI "is this still factory-fresh" from
            # "the user set it to this exact number". Always sourced from
            # DEFAULT_CONFIG regardless of *values*, so the GUI can grey a field that
            # still matches what shipped rather than rendering every value - default
            # or override alike - as solid, indistinguishable text.
            if f.key in DEFAULT_CONFIG:
                d["shipped_default"] = DEFAULT_CONFIG[f.key]
            if f.key in keys_kept_when_set():
                d["chosen"] = values is not None and config_key_stored(f.key)
        if f.key == "binary_dir":
            try:
                from localm.config import find_binary_dir
                resolved = find_binary_dir()
                d["auto"] = str(resolved) if resolved else ""
            except Exception:
                d["auto"] = ""
        out.append(d)
    return out


# --------------------------------------------------------------------------- #
#  Per-plugin media config (image / music / video).                           #
#                                                                              #
#  Each media plugin keeps its OWN settings block under config["plugins"][name]#
#  so the three are configured INDEPENDENTLY. The backends already read it     #
#  (block value, else the global comfy_* fallback - see media_config.py and    #
#  the media backends). This is what the GUI "Media" section edits, one        #
#  subsection per plugin. The global comfy_* keys remain the shared fallback   #
#  (and the CLI / PATCH /v1/config path) for back-compat.                      #
# --------------------------------------------------------------------------- #

MEDIA_PLUGINS = ("image", "music", "video")
# The heading of each plugin's box on the Settings > Media page.
MEDIA_PLUGIN_LABELS = {"image": "Image", "music": "Music", "video": "Video"}


@dataclass
class MediaField:
    key: str                       # API field name, e.g. "workdir"
    block_path: tuple              # where it lives in the plugin block
    global_key: str                # global DEFAULT_CONFIG fallback key
    widget: str
    label: str
    help: str = ""
    options: Optional[list] = None
    image_only: bool = False       # fast_dequant only applies to the Flux image backend
    plugins: Optional[list] = None # restrict to these plugins only (e.g. ["music", "video"])
    admin_only: bool = field(kw_only=True)  # requires an owner (ADMIN) principal to see or set
    default: Optional[str] = None  # value shown when neither the block nor a global key sets one


_IMAGE_ONLY = ["image"]
_VIDEO_ONLY = ["video"]
_NATIVE = ["image", "video"]
_MUSIC_ONLY = ["music"]

# Order = display order within each plugin subsection.
MEDIA_PLUGIN_FIELDS: list = [
    MediaField("backend", ("backend",), "", Widget.SELECT, "Generation backend",
               "\"Built in\" is the engine inside LocaLM (stable-diffusion.cpp), \"ComfyUI\" is "
               "ComfyUI. \"Automatic\" uses ComfyUI if it is set up, else the built-in one.",
               options=["auto", "native", "comfy"], plugins=_NATIVE, default="auto",
               admin_only=False),
    MediaField("native_model", ("native", "model"), "", Widget.TEXT,
               "Native model",
               "A complete checkpoint or a diffusion model: a name from your list or a file path. "
               "Missing parts come from the settings here or your list. Blank uses the "
               "recommended model once downloaded.",
               plugins=_NATIVE, admin_only=True),
    MediaField("native_runtime", ("native", "runtime"), "", Widget.SELECT,
               "Native runtime",
               "Which build of the engine (stable-diffusion.cpp) runs. \"Automatic\" picks one "
               "for your graphics card and uses the CPU only if no build works on the card.",
               options=["auto", "cpu", "vulkan", "cuda", "rocm", "metal"],
               plugins=_NATIVE, default="auto",
               admin_only=False),
    MediaField("native_steps", ("native", "steps"), "", Widget.TEXT, "Native sampling steps",
               "How many steps one image or video takes. More steps take longer. Blank uses what "
               "is recommended for the model.",
               plugins=_NATIVE,
               admin_only=False),
    MediaField("native_cfg_scale", ("native", "cfg_scale"), "", Widget.TEXT,
               "Native CFG scale",
               "How closely the result follows the prompt. At 1.0 the negative prompt has no "
               "effect. Blank uses what is recommended for the model.",
               plugins=_NATIVE,
               admin_only=False),
    MediaField("native_flow_shift", ("native", "flow_shift"), "", Widget.TEXT,
               "Native flow shift",
               "Flow shift of the model, a fine adjustment for video models such as Wan or "
               "Hunyuan Video. Blank uses the recommended value if LocaLM knows the model.", plugins=_VIDEO_ONLY,
               admin_only=False),
    MediaField("native_sample_method", ("native", "sample_method"), "", Widget.TEXT,
               "Native sampler",
               "The sampler, which turns noise into the image or video, such as euler, euler_a, "
               "dpm++2m or lcm. Blank uses the model's default.",
               plugins=_NATIVE,
               admin_only=False),
    MediaField("native_embed_params", ("native", "embed_params"), "", Widget.TOGGLE,
               "Embed generation parameters in the PNG",
               "Writes the prompt, seed and settings into each PNG from the built-in generator, "
               "so you can load them again. Anyone who gets the image can read them. Never in "
               "privacy mode, the default.",
               plugins=_IMAGE_ONLY,
               admin_only=False),
    MediaField("native_vae", ("native", "vae"), "", Widget.TEXT, "Native VAE",
               "VAE file: it turns the model's result into visible pixels. A name from your list "
               "or a file path. Blank uses the one that fits.", plugins=_NATIVE,
               admin_only=True),
    MediaField("native_clip_l", ("native", "clip_l"), "", Widget.TEXT,
               "Native CLIP-L text encoder", "CLIP-L file for SD1, SDXL, FLUX and SD3. For SD2, "
                                             "its OpenCLIP-H file. Blank uses the one inside the "
                                             "model, else a fitting one from your list.", plugins=_IMAGE_ONLY,
               admin_only=True),
    MediaField("native_clip_g", ("native", "clip_g"), "", Widget.TEXT,
               "Native CLIP-G text encoder", "CLIP-G file for SDXL and SD3. Blank uses the one "
                                             "inside the model, else a fitting one from your list.", plugins=_IMAGE_ONLY,
               admin_only=True),
    MediaField("native_t5xxl", ("native", "t5xxl"), "", Widget.TEXT,
               "Native T5-XXL text encoder",
               "T5-XXL file for FLUX, SD3, Chroma and Hunyuan Video. For Wan, the umt5-xxl file. "
               "Blank uses the one inside the model, else a fitting one from your list.",
               plugins=_NATIVE, admin_only=True),
    MediaField("native_llm", ("native", "llm"), "", Widget.TEXT,
               "Native LLM text encoder", "Language model that Z-Image, Qwen Image, FLUX.2, Ovis, "
                                          "Anima, ERNIE and Hunyuan Video use as text encoder. "
                                          "Blank looks for a fitting one in your list.",
               plugins=_NATIVE, admin_only=True),
    MediaField("native_clip_vision", ("native", "clip_vision"), "", Widget.TEXT,
               "Native CLIP vision encoder", "CLIP vision file for Wan 2.1 models that start from "
                                             "a picture: a name from your list or a file path. "
                                             "Blank picks one from your list; if there is none, "
                                             "the job fails.",
               plugins=_VIDEO_ONLY, admin_only=True),
    MediaField("native_high_noise_model", ("native", "high_noise_model"), "", Widget.TEXT,
               "Native high-noise model",
               "The high-noise file of Wan 2.2 A14B, used for the first steps. \"Native model\" "
               "is then the low-noise file.",
               plugins=_VIDEO_ONLY, admin_only=True),
    MediaField("native_moe_boundary", ("native", "moe_boundary"), "", Widget.TEXT,
               "Native high-noise boundary",
               "From 0 to 1: when the noise drops under this value, the \"Native model\" "
               "(low-noise) file takes over. Blank uses 0.875. No effect if High Noise steps are "
               "entered on the \"Video\" page.",
               plugins=_VIDEO_ONLY,
               admin_only=False),
    MediaField("backend", ("backend",), "", Widget.SELECT, "Music backend",
               "\"Built in\" is the engine inside LocaLM (ACE-Step), \"ComfyUI\" is ComfyUI. "
               "\"Automatic\" uses ComfyUI if it is set up, else the built-in one.",
               options=["auto", "native", "comfy"], plugins=_MUSIC_ONLY, default="auto",
               admin_only=False),
    MediaField("native_runtime", ("native", "runtime"), "", Widget.SELECT,
               "Native runtime",
               "What the built-in music engine runs on. \"Automatic\" picks the best for this "
               "computer and, if that fails, tries Vulkan, then the CPU. Only for ACE-Step 1.5.",
               options=["auto", "cuda", "vulkan", "cpu", "metal"],
               plugins=_MUSIC_ONLY, default="auto",
               admin_only=False),
    MediaField("native_dit", ("native", "dit"), "", Widget.TEXT,
               "Native diffusion model",
               "The ACE-Step diffusion model: a name from your list or a file path. Blank uses "
               "the default, which you can download on the \"Music\" page.",
               plugins=_MUSIC_ONLY, admin_only=True),
    MediaField("native_text_encoder", ("native", "text_encoder"), "", Widget.TEXT,
               "Native text encoder",
               "The ACE-Step text encoder, which reads the music description: a name from your "
               "list or a file path. Blank uses the default; for ACE-Step v1, the one found for "
               "the model.",
               plugins=_MUSIC_ONLY, admin_only=True),
    MediaField("native_vae", ("native", "vae"), "", Widget.TEXT, "Native VAE",
               "The ACE-Step VAE, which turns the model's result into sound: a name from your "
               "list or a file path. Blank uses the default.",
               plugins=_MUSIC_ONLY, admin_only=True),
    MediaField("native_lm", ("native", "lm"), "", Widget.TEXT, "Native planner",
               "The small language model that plans the song: a name from your list or a file "
               "path. Blank uses the default. Not used by ACE-Step v1.",
               plugins=_MUSIC_ONLY, admin_only=True),
    MediaField("native_variant", ("native", "variant"), "", Widget.SELECT, "Native 1.5 variant",
               "For an ACE-Step 1.5 .safetensors model without its config.json: turbo, or base "
               "(also for SFT models). \"As the model file says\" takes it from the config.json.",
               options=["config", "turbo", "base"], plugins=_MUSIC_ONLY, default="config",
               admin_only=False),
    MediaField("native_vocoder", ("native", "vocoder"), "", Widget.TEXT, "Native vocoder",
               "Vocoder file for ACE-Step v1: a name from your list or a file path. Blank looks "
               "for a fitting one. Must be blank for ACE-Step 1.5.",
               plugins=_MUSIC_ONLY, admin_only=True),
    # The per-plugin workdir WINS over the global comfy_workdir (scan.py returns
    # the per-plugin value first; image/backend.py and its music/video twins
    # pass it into ensure_comfy()), so gating only the CORE field would leave
    # this as the live surface. It reaches execution the same way: a blank
    # launch_cmd makes the launcher AUTO-DISCOVERED inside this folder
    # (comfy_client.discover_launch_cmd) and run via Popen. admin_only here
    # hides the resolved value; the WRITE gate is set_media_config in
    # routes/config.py, which covers workdir alongside launch_cmd/api_url.
    MediaField("workdir", ("comfy", "workdir"), "comfy_workdir", Widget.FOLDER,
               "ComfyUI folder",
               "The folder of your ComfyUI, from which LocaLM starts it. Blank uses the shared "
               "one. Not used while LocaLM's own ComfyUI is installed and in use.",
               admin_only=True),
    # launch_cmd is a shell command and api_url is a render target, so both
    # widen a trust boundary the same way the tts library/wasm_paths script-URL
    # fields do. admin_only=True hides their RESOLVED value from a non-owner
    # config:read caller (see media_schema_json), on top of the write-side owner
    # gate in set_media_config.
    MediaField("launch_cmd", ("comfy", "launch_cmd"), "comfy_launch_cmd", Widget.TEXT,
               "ComfyUI launch command",
               "The script or command that starts your ComfyUI. Blank uses the shared one, else "
               "one found in the ComfyUI folder. Not used while LocaLM's own ComfyUI is installed "
               "and in use.", admin_only=True),
    MediaField("api_url", ("comfy", "api_url"), "comfy_api_url", Widget.TEXT,
               "ComfyUI API URL",
               "The address of your ComfyUI. Blank uses the shared one, else FLUX_API_URL, else "
               "http://127.0.0.1:8188. Not used while LocaLM's own ComfyUI is installed and in "
               "use.",
               admin_only=True),
    MediaField("output_dir", ("comfy", "output_dir"), "comfy_output_dir", Widget.FOLDER,
               "ComfyUI output folder",
               "Where your ComfyUI saves its results. LocaLM needs it only to remove ComfyUI's "
               "copy. Blank uses the shared value, else the output folder in ComfyUI.",
               admin_only=True),
    # The swap_policy SELECT sits ahead of the toggle fields so all dropdowns
    # render before all checkboxes in each subsection.
    MediaField("swap_policy", ("model_swap_policy",), "model_swap_policy",
               Widget.SELECT, "Unload the chat model for pictures, music and video",
               "Whether the chat model is unloaded to make room on the graphics card: "
               "\"Automatic\" (only if both do not fit), \"Always\" or \"Never\". With \"Never\" "
               "it can be slow or fail.",
               options=["auto", "always", "never"],
               admin_only=False),
    MediaField("delete_outputs", ("comfy", "delete_outputs"), "comfy_delete_outputs",
               Widget.TOGGLE, "Remove ComfyUI's copy after generating",
               "Removes ComfyUI's own copy and its history entry after LocaLM has saved its own. "
               "Off by default; privacy mode always does it.",
               admin_only=False),
    MediaField("fast_dequant", ("comfy", "fast_dequant"), "comfy_fast_dequant",
               Widget.TOGGLE, "Fast GGUF dequant (fp16)",
               "If a workflow asks for the slow float32 setting for a GGUF model, LocaLM changes "
               "it to the model's fast one (fp16/bf16). On small cards this is often much faster.",
               image_only=True,
               admin_only=False),
    MediaField("float_type", ("comfy", "float_type"), "comfy_float_type",
               Widget.SELECT, "Model weight dtype",
               "ComfyUI only: the precision the music or video model is loaded with. fp8 needs "
               "less memory. No effect on workflows with a complete checkpoint or a GGUF model.",
               options=["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],
               plugins=["music", "video"],
               admin_only=False),
    MediaField("reload_after", ("reload_llm_after_generate",), "reload_llm_after_imagine",
               Widget.TOGGLE, "Reload chat model after generating",
               "Loads the chat model again as soon as the generation is finished. Off: only with "
               "your next message. Turn it off if you generate several in a row.",
               admin_only=False),
]


def _block_get(block: dict, path: tuple):
    """Read a (possibly nested) value out of a plugin block, or None."""
    cur = block
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


def media_fields_for(name: str) -> list:
    """The MediaFields that apply to plugin *name* (drops image-only ones else)."""
    return [
        f for f in MEDIA_PLUGIN_FIELDS
        if not (f.image_only and name != "image")
        and not (f.plugins is not None and name not in f.plugins)
    ]


def media_admin_only_fields() -> set:
    """Field keys (across all media plugins) flagged owner-only (launch_cmd,
    api_url, workdir and the native model files). A non-owner config:write key must not set them
    (set_media_config's owner gate) and must not see their resolved value
    either (media_schema_json). The single source of truth for both."""
    return {f.key for f in MEDIA_PLUGIN_FIELDS if f.admin_only}


def media_schema_json(name: str, block: Optional[dict], full_config: dict, *,
                       is_owner: bool = True) -> list:
    """Serialize one media plugin's editable fields with their RESOLVED values.

    ``value`` is the per-plugin block value when set, else the global comfy_*
    fallback, so the GUI shows what is actually in effect. ``is_override`` flags
    whether this plugin has its own value (vs inheriting the shared default). A
    stored value a field with a "default" option no longer offers is returned as
    a string and added to that field's ``options``, so the page shows it and
    choosing "default" is a change that Save writes.

    When *is_owner* is False, admin_only fields (launch_cmd, api_url) are
    OMITTED entirely, mirroring schema_json's admin_only handling for the core
    schema: a non-owner config:read caller must not learn a shell command or a
    render target it is not allowed to set either. Callers that are not
    request-scoped (the CLI, tests) default to owner (see everything)."""
    block = block if isinstance(block, dict) else {}
    out = []
    for f in media_fields_for(name):
        if f.admin_only and not is_owner:
            continue
        block_val = _block_get(block, f.block_path)
        has_own = block_val not in (None, "")
        global_val = full_config.get(f.global_key) if f.global_key else None
        value = block_val if has_own else (global_val if global_val is not None else f.default)
        options = f.options
        if f.options and "default" in f.options and value not in f.options and value not in (None, ""):
            value = str(value)
            options = [*f.options, value]
        d = {"key": f.key, "widget": f.widget, "label": f.label, "help": f.help,
             "value": value, "is_override": has_own, "global": global_val}
        if options:
            d["options"] = options
            
        if f.key == "launch_cmd":
            try:
                from localm.media.managed_comfy import managed_comfy_active
                from localm.pathsafe import is_unc_or_device_path
                workdir = _block_get(block, ("comfy", "workdir")) or full_config.get("comfy_workdir")
                if (workdir and not is_unc_or_device_path(str(workdir))
                        and not managed_comfy_active(full_config)):
                    from localm.image_gen.comfy import discover_launch_cmd
                    from pathlib import Path
                    found = discover_launch_cmd(Path(workdir))
                    d["auto"] = found if found else ""
                    if not found and Path(workdir).is_dir():
                        import urllib.parse
                        d["action"] = {
                            "label": "Create launch script",
                            "endpoint": f"/api/comfyui/create-launcher?workdir={urllib.parse.quote(str(workdir))}",
                            "success_msg": "Launcher script created!"
                        }
            except Exception as e:
                from localm.debuglog import logger
                logger.debug("could not look for a ComfyUI launcher for %s: %s", name, e)

        out.append(d)
    return out


def _coerce_media_value(f: MediaField, val):
    """Coerce one media-field value to its widget type (mirrors validate_update)."""
    if f.widget == Widget.TOGGLE:
        return _to_bool(f.key, val)
    if f.widget == Widget.SELECT:
        s = "" if val is None else str(val)
        if f.options and s in f.options:
            return s
        raise ValueError(f"{f.key}: {val!r} is not one of {f.options}")
    # TEXT / FOLDER: empty string clears the override (back to the shared default)
    if val is None:
        return None
    s = str(val).strip()
    if s and f.widget in (Widget.FOLDER, Widget.PATH):
        _refuse_unsafe_path(f.key, s)
    return s or None


def _is_http_url(value: str) -> bool:
    """True if *value* is a well-formed absolute http(s) URL with a host.

    Shape-only: scheme in http/https plus a non-empty host. A scheme-less or
    hostless value never works as a ComfyUI endpoint (urllib.request.urlopen
    needs a scheme). SSRF / link-local screening is NOT done here - that stays
    with sanitize_comfy_url at request time."""
    import urllib.parse
    try:
        parsed = urllib.parse.urlparse(value)
    except (ValueError, TypeError):
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


NATIVE_STEPS_MAX = 200
NATIVE_CFG_MAX = 30.0
NATIVE_FLOW_SHIFT_MAX = 100.0

_MEDIA_NUMBER_RANGES = {"native_steps": (int, 1, NATIVE_STEPS_MAX),
                        "native_cfg_scale": (float, 0.0, NATIVE_CFG_MAX),
                        "native_flow_shift": (float, 0.0, NATIVE_FLOW_SHIFT_MAX),
                        "native_moe_boundary": (float, 0.0, 1.0)}


def _media_number(key: str, value):
    """*value* parsed as the number type of *key* and checked against its range."""
    import math
    kind, lo, hi = _MEDIA_NUMBER_RANGES[key]
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: {value!r} is not a number") from None
    if not math.isfinite(num) or not (lo <= num <= hi):
        raise ValueError(f"{key}: {value!r} is outside {lo}..{hi}")
    if kind is int:
        if num != int(num):
            raise ValueError(f"{key}: {value!r} is not a whole number")
        return int(num)
    return num


def validate_media_block(name: str, updates: dict) -> dict:
    """Coerce + validate a per-plugin media update into a block-merge dict.

    Returns a nested dict shaped like the stored plugin block (e.g.
    ``{"comfy": {"workdir": ...}, "model_swap_policy": ...}``) ready to DEEP-MERGE
    into config["plugins"][name]. Raises ValueError on an unknown plugin/field or
    a bad value. A field set to "" (blank) is written as None, clearing the
    per-plugin override so the plugin falls back to the shared default."""
    if name not in MEDIA_PLUGINS:
        raise ValueError(f"unknown media plugin: {name!r}")
    by_key = {f.key: f for f in media_fields_for(name)}
    merge: dict = {}
    for key, val in updates.items():
        f = by_key.get(key)
        if f is None:
            raise ValueError(f"unknown media field for {name!r}: {key!r}")
        coerced = _coerce_media_value(f, val)
        # api_url shape check: a malformed URL is rejected at SET time with a
        # clear error, rather than stored and dropped back to the loopback
        # default by sanitize_comfy_url at READ time. launch_cmd is NOT
        # shape-checked: it is a free-form shell command, so there is no "valid
        # path" invariant to assert without rejecting real commands.
        if f.key == "api_url" and coerced is not None and not _is_http_url(coerced):
            raise ValueError(
                f"api_url: must be a valid http(s) URL "
                f"(e.g. http://127.0.0.1:8188), got {coerced!r}")
        if f.key in _MEDIA_NUMBER_RANGES and coerced is not None:
            coerced = _media_number(f.key, coerced)
        cur = merge
        for p in f.block_path[:-1]:
            cur = cur.setdefault(p, {})
        cur[f.block_path[-1]] = coerced
    return merge


# --------------------------------------------------------------------------- #
#  The tts plugin's own config block (config["plugins"]["tts"]).               #
#                                                                              #
#  Same idea as the media blocks above, one plugin instead of three: the       #
#  shipped defaults live in the plugin's tracked tts.example.json template and #
#  the user's overrides win over them (see the plugin's plug.py). GET/POST     #
#  /v1/tts/config (localm/inference/routes/config.py) is the write surface for #
#  these keys; the GUI voice picker's browser localStorage is a separate store #
#  and does not reach them.                                                    #
#                                                                              #
#  The block is FLAT (no nesting), so a validated update is merged key by key. #
# --------------------------------------------------------------------------- #

TTS_PLUGIN = "tts"

# The engines the plugin actually implements. tts.js speaks Kokoro only, so a
# one-option dropdown would be dead UI (hence gui=False below) - but the key is
# stored, so it still gets a validated write path instead of silently accepting
# an engine that does not exist. Adding an engine is a one-line change here.
TTS_ENGINES = ("kokoro",)
TTS_DEVICES = ("auto", "webgpu", "wasm")
# Only the dtypes the template documents as tried: fp32 is the clean default,
# q8/fp16 are smaller/faster but lower quality (q8 produces audible cracks on
# the WASM path - see the template's _dtype_note).
TTS_DTYPES = ("auto", "fp32", "fp16", "q8")
TTS_SPEED_MIN, TTS_SPEED_MAX = 0.5, 2.0

# A Hugging Face repo id ("owner/name"), which is what the BROWSER downloads the
# voice model from. Anything else (a URL, a path, a bare name) is not a repo id
# and would fail opaquely inside transformers.js at load time.
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")

# Every entry must ship every voice id in voices.json, and be a repo the
# vendored runtime can actually phonemize (English only).
TTS_MODEL_OPTIONS = [
    ("onnx-community/Kokoro-82M-v1.0-ONNX",
     "Kokoro 82M v1.0 (default)"),
    ("onnx-community/Kokoro-82M-v1.0-ONNX-timestamped",
     "Kokoro 82M v1.0, with word timestamps"),
]


@dataclass
class TtsField:
    key: str                        # API field name == the config block key
    widget: str
    label: str
    help: str = ""
    options: Optional[list] = None  # static choices (voice's are loaded live)
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    gui: bool = True                # rendered in the GUI settings section
    advanced: bool = False          # secondary ("Advanced") box in the GUI
    admin_only: bool = field(kw_only=True)  # requires an owner (ADMIN) principal to set


# Order = display order in the GUI section.
TTS_FIELDS: list = [
    TtsField("voice", Widget.SELECT, "Default voice",
             "The voice that reads replies. Each browser can choose its own in the chat, which "
             "wins. The grade A to F rates its training data; A is best.",
             admin_only=False),
    TtsField("speed", Widget.NUMBER, "Speaking speed",
             "How fast the voice speaks in the page, in every browser. 1.0 is normal. The speech "
             "route of the API always uses 1.0.",
             min=TTS_SPEED_MIN, max=TTS_SPEED_MAX, step=0.05,
             admin_only=False),
    TtsField("model", Widget.SELECT, "Voice model",
             "The Kokoro model on Hugging Face that the browser downloads once and keeps. Blank = "
             "the default. For another, pick \"Custom (type your own)...\" and give its "
             "OWNER/NAME.",
             options=[repo for repo, _ in TTS_MODEL_OPTIONS],
             admin_only=False),
    TtsField("device", Widget.SELECT, "Compute device",
             "What the voice runs on. \"Automatic\" is the processor. webgpu (graphics card) "
             "gives distorted sound on many cards; pick it only to test whether it works for you.",
             options=list(TTS_DEVICES), advanced=True,
             admin_only=False),
    TtsField("dtype", Widget.SELECT, "Model precision",
             "\"Automatic\" is fp32, which sounds best. fp16 and q8 are smaller downloads and "
             "sound worse; q8 can crackle.",
             options=list(TTS_DTYPES), advanced=True,
             admin_only=False),
    # Not in the GUI: exactly one engine is implemented (see TTS_ENGINES).
    TtsField("engine", Widget.SELECT, "Engine",
             "Speech engine the plugin uses.",
             options=list(TTS_ENGINES), gui=False,
             admin_only=False),
    # These two become a SCRIPT url and a WASM base url that every browser
    # client loads from, so setting them is code injection into every user's
    # page. admin_only, confined to the plugin's own asset folder by the
    # validator, and not rendered in the GUI - an install-level escape hatch,
    # not a user setting.
    TtsField("library", Widget.TEXT, "Kokoro library path",
             "Path to the vendored kokoro-js bundle, relative to the tts "
             "plugin's static folder.",
             gui=False, admin_only=True),
    TtsField("wasm_paths", Widget.TEXT, "ONNX runtime WASM path",
             "Folder holding the onnxruntime WASM runtime, relative to the tts "
             "plugin's static folder; keep the trailing slash. Blank falls "
             "back to the vendored copy that ships with the plugin.",
             gui=False, admin_only=True),
]


def _tts_data():
    """The tts plugin's shipped settings data module, read whether or not the
    plugin is enabled."""
    from localm.plugins.lookup import shipped_data
    return shipped_data("tts", "settings")


def tts_defaults() -> dict:
    """The tts plugin's shipped template defaults (documentation keys stripped).

    Read through the plugin's own settings module so the template has exactly
    one reader, shared with the plugin's /api/tts/config.
    """
    return _tts_data().defaults()


def known_tts_voices() -> list:
    """The shipped voice ids, or [] when the vendored list cannot be read."""
    return _tts_data().voice_ids()


def tts_admin_only_fields() -> set:
    """Block keys a non-owner ``config:write`` key must not set, and must not
    see the resolved value of either (see tts_schema_json's *is_owner*)."""
    return {f.key for f in TTS_FIELDS if f.admin_only}


def _without_paths(block: dict, paths: list, withheld: Optional[str]) -> dict:
    """A copy of *block* without the values at *paths*, each a tuple of nested
    keys, or with *withheld* in their place."""
    out = dict(block)
    for *parents, leaf in paths:
        node = out
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                break
            node[part] = node = dict(child)
        else:
            if leaf in node:
                if withheld is None:
                    del node[leaf]
                else:
                    node[leaf] = withheld
    return out


def shown_plugin_blocks(plugins: dict, loaded_secrets: dict, *,
                        withheld: Optional[str] = None) -> dict:
    """*plugins* (``config["plugins"]``) as a settings answer may hold it for any
    caller: the block of each plugin whose setting fields are known, without the
    values of its SECRET fields, or with *withheld* in their place. Fields are
    known from localm's own lists (picture, music, video and speech, switched
    off or not) and, for a loaded plugin, from *loaded_secrets*
    (``PluginManager.secret_setting_keys``). No other plugin's block is in the
    result."""
    out: dict = {}
    for name, block in plugins.items():
        paths = [(key,) for key in loaded_secrets.get(name, ())]
        if name == TTS_PLUGIN:
            paths += [(f.key,) for f in TTS_FIELDS if f.widget == Widget.SECRET]
        elif name in MEDIA_PLUGINS:
            paths += [f.block_path for f in media_fields_for(name) if f.widget == Widget.SECRET]
        elif name not in loaded_secrets:
            continue
        if isinstance(block, dict):
            out[name] = _without_paths(block, paths, withheld)
    return out


def _tts_options(f: TtsField) -> Optional[list]:
    """The choices for *f*: static, except voice's, which come from the shipped
    voice list (empty list -> None, so the validator falls back to a shape
    check rather than rejecting every voice)."""
    if f.key == "voice":
        return known_tts_voices() or None
    return f.options


def tts_schema_json(block: Optional[dict], *, is_owner: bool = True) -> list:
    """Serialize the tts block's editable fields with their RESOLVED values.

    ``value`` is the block value when the user set one, else the shipped
    template default, so the GUI shows what is actually in effect;
    ``is_override`` says which. ``gui``/``advanced``/``admin_only`` tell the GUI
    what to render and where.

    When *is_owner* is False, admin_only fields (library, wasm_paths) are
    OMITTED entirely (mirrors schema_json's core-schema handling): a non-owner
    config:read caller must not learn the script/wasm path it is not allowed
    to set either. Callers that are not request-scoped (the CLI, tests)
    default to owner (see everything)."""
    block = block if isinstance(block, dict) else {}
    defaults = tts_defaults()
    out = []
    for f in TTS_FIELDS:
        if f.admin_only and not is_owner:
            continue
        own = block.get(f.key)
        has_own = own not in (None, "")
        d = {"key": f.key, "widget": f.widget, "label": f.label, "help": f.help,
             "value": own if has_own else defaults.get(f.key),
             "is_override": has_own, "default": defaults.get(f.key),
             "gui": f.gui, "advanced": f.advanced, "admin_only": f.admin_only}
        options = _tts_options(f)
        if options:
            d["options"] = options
            if f.key == "voice":
                d["option_labels"] = [v["label"] for v in _tts_data().voices()]
            elif f.key == "model":
                by_repo = dict(TTS_MODEL_OPTIONS)
                d["option_labels"] = [by_repo[o] for o in options]
        for attr in ("min", "max", "step"):
            if getattr(f, attr) is not None:
                d[attr] = getattr(f, attr)
        out.append(d)
    return out


def _tts_relative_asset(key: str, value: str) -> str:
    """Validate a library/wasm_paths value: a real path INSIDE the tts plugin's
    static folder, expressed relatively.

    The browser resolves these against /plugins/tts/, so an absolute, remote, or
    traversing value would make every client load code from somewhere else. The
    target must also EXIST, so a typo raises here instead of silently breaking
    text-to-speech for every client later.
    """
    if ":" in value:
        raise ValueError(
            f"{key}: must be a path relative to the tts plugin's static folder "
            f"(no URL, scheme, or drive letter), got {value!r}")
    if value.startswith("/") or value.startswith("\\") or "\\" in value:
        raise ValueError(
            f"{key}: must be a relative path using forward slashes, got {value!r}")
    parts = value.split("/")
    if ".." in parts:
        raise ValueError(f"{key}: must not step outside the plugin folder, got {value!r}")
    if any(p == "" for p in parts[:-1]):        # a trailing "/" is fine, "a//b" is not
        raise ValueError(f"{key}: has an empty path segment, got {value!r}")
    root = _tts_data().asset_root().resolve()
    target = (root / value).resolve()
    if root != target and root not in target.parents:
        raise ValueError(f"{key}: resolves outside the tts plugin's static folder")
    if not target.exists():
        raise ValueError(
            f"{key}: no such file or folder under the tts plugin's static folder "
            f"({value!r}); text-to-speech would fail to load for every browser")
    if key == "library" and not target.is_file():
        raise ValueError(f"{key}: must point at a file, not a folder ({value!r})")
    # The browser requests this path over HTTP, where it is case-SENSITIVE, but
    # Windows and macOS filesystems are not - so an existing-but-differently-spelled
    # path passes the check above and then 404s for every client. Path.resolve()
    # yields the on-disk spelling on those platforms, so comparing tells the user
    # the exact string to use instead of letting text-to-speech quietly break.
    canonical = "." if target == root else target.relative_to(root).as_posix()
    if canonical != value.rstrip("/"):
        raise ValueError(
            f"{key}: write it exactly as it is on disk, {canonical!r} (the browser "
            f"loads this over HTTP, where the path is case-sensitive)")
    return value


def _coerce_tts_value(f: TtsField, val):
    """Coerce + check one tts field value. Blank/None clears the override (the
    plugin falls back to the shipped template default)."""
    if val is None:
        return None
    if f.widget == Widget.NUMBER:
        if isinstance(val, str) and not val.strip():
            return None
        try:
            num = float(val)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{f.key}: {val!r} is not a number") from e
        if f.min is not None and num < f.min:
            raise ValueError(f"{f.key}: must be at least {f.min}, got {num}")
        if f.max is not None and num > f.max:
            raise ValueError(f"{f.key}: must be at most {f.max}, got {num}")
        return num
    s = str(val).strip()
    if not s:
        return None
    options = _tts_options(f)
    if f.widget == Widget.SELECT:
        if options and s not in options:
            if f.key == "model":
                if _HF_REPO_ID.match(s):
                    return s
                raise ValueError(
                    f"model: must be a Hugging Face repo id like "
                    f"'onnx-community/Kokoro-82M-v1.0-ONNX', got {val!r}")
            shown = ", ".join(options[:12]) + ("..." if len(options) > 12 else "")
            raise ValueError(f"{f.key}: {val!r} is not one of: {shown}")
        if not options:
            # Only reachable for `voice` when the vendored list is unreadable
            # (already logged): fall back to the id SHAPE so the setting stays
            # usable instead of silently accepting anything.
            if not re.fullmatch(r"[a-z]{2}_[a-z0-9]+", s):
                raise ValueError(f"{f.key}: {val!r} is not a Kokoro voice id")
        return s
    if f.key in ("library", "wasm_paths"):
        return _tts_relative_asset(f.key, s)
    return s


def validate_tts_block(updates: dict) -> dict:
    """Coerce + validate a tts settings update into a flat block-merge dict.

    Raises ValueError on an unknown field or a bad value. A field set to ""
    (blank) is written as None, clearing the override so the plugin falls back
    to the shipped template default.
    """
    by_key = {f.key: f for f in TTS_FIELDS}
    merge: dict = {}
    for key, val in (updates or {}).items():
        f = by_key.get(key)
        if f is None:
            raise ValueError(f"unknown tts setting: {key!r}")
        merge[key] = _coerce_tts_value(f, val)
    return merge


# --------------------------------------------------------------------------- #
#  Generic plugin-contributed settings (host.add_settings()).                 #
#                                                                              #
#  Unlike the media/tts blocks above, this field LIST is not a static module  #
#  constant here - it is supplied at runtime by whichever plugin (built-in or #
#  third-party) called host.add_settings() at register() time (see            #
#  localm/plugins/contract.py's PluginSettingField and                        #
#  PluginManager.get_all_plugin_settings). Every field still lives at         #
#  config["plugins"][<plugin>][key], exactly like the tts block - this is     #
#  just the generic version of tts_schema_json/validate_tts_block, taking the #
#  field list as a parameter instead of a hardcoded TTS_FIELDS.               #
# --------------------------------------------------------------------------- #

def plugin_settings_admin_only_fields(fields) -> set:
    """Field keys (within ONE plugin's add_settings() fields) flagged
    owner-only. Mirrors tts_admin_only_fields/media_admin_only_fields - the
    single source of truth for both the read-side hide (plugin_settings_
    schema_json) and the write-side gate (POST /v1/plugins/<name>/settings)."""
    return {f.key for f in fields if f.admin_only}


def plugin_settings_schema_json(fields, block: Optional[dict], *,
                                is_owner: bool = True) -> list:
    """Serialize one plugin's add_settings() fields with their RESOLVED values
    (the block's own value when set, else the field's own declared default) -
    the generic counterpart to tts_schema_json/media_schema_json.

    When *is_owner* is False, admin_only fields are OMITTED entirely (never
    merely masked), mirroring the tts/media/core schema's owner-only handling:
    a non-owner config:read caller must not learn a value it is not allowed to
    set either. A widget=SECRET field's value/default are never included (the
    widget itself is masked client-side; the value must not round-trip in
    plaintext at all) - derived from the widget alone, so there is no separate
    flag a field could forget to set consistently with it."""
    block = block if isinstance(block, dict) else {}
    out = []
    for f in fields:
        if f.admin_only and not is_owner:
            continue
        own = block.get(f.key)
        has_own = own not in (None, "")
        d = {"key": f.key, "widget": f.widget, "label": f.label, "help": f.help,
             "is_override": has_own, "is_set": has_own, "admin_only": f.admin_only}
        if f.widget != Widget.SECRET:
            d["value"] = own if has_own else f.default
            d["default"] = f.default
        if f.options:
            d["options"] = f.options
        for attr in ("min", "max", "step"):
            v = getattr(f, attr)
            if v is not None:
                d[attr] = v
        out.append(d)
    return out


def _coerce_plugin_field_value(f, val):
    """Coerce + check one plugin-contributed field value against its widget.
    Mirrors _coerce_tts_value/_coerce_media_value's shape, generic over the
    field's `widget` instead of a fixed key list - a third-party plugin's
    keys are not known ahead of time, only the widget vocabulary is."""
    if f.widget == Widget.TOGGLE:
        return _to_bool(f.key, val)
    if val is None:
        return None
    if f.widget == Widget.NUMBER:
        if isinstance(val, str) and not val.strip():
            return None
        return _to_number(f.key, val, want_int=False, lo=f.min, hi=f.max)
    if f.widget == Widget.SELECT:
        s = "" if val is None else str(val).strip()
        if not s:
            return None
        if f.options and s not in f.options:
            shown = ", ".join(f.options[:12]) + ("..." if len(f.options) > 12 else "")
            raise ValueError(f"{f.key}: {val!r} is not one of: {shown}")
        return s
    if f.widget == Widget.LIST:
        return _to_str_list(f.key, val) or None
    # TEXT / TEXTAREA / PATH / FOLDER / SECRET / HIDDEN / PATHLIST: free text.
    # A plugin that needs stronger validation (a path confined to its own
    # asset folder, a shape check) does that itself before calling
    # save_plugin_config with the RESOLVED value, or the plugin author reads
    # this block back through plugin_config() and validates there - this
    # generic layer only guarantees the value round-trips as the widget's
    # basic type, the same floor tts/media give TEXT/FOLDER fields. A PATH or
    # FOLDER value is also refused when it is a UNC or device path.
    s = str(val).strip()
    if s and f.widget in (Widget.FOLDER, Widget.PATH):
        _refuse_unsafe_path(f.key, s)
    return s or None


def validate_plugin_settings_update(fields, updates: dict) -> dict:
    """Coerce + validate a settings update against ONE plugin's add_settings()
    fields. Raises ValueError on an unknown key or a bad value. Mirrors
    validate_tts_block: a field set to "" (blank) is written as None, clearing
    the override so the plugin falls back to its own declared default."""
    by_key = {f.key: f for f in fields}
    merge: dict = {}
    for key, val in (updates or {}).items():
        f = by_key.get(key)
        if f is None:
            raise ValueError(f"unknown setting: {key!r}")
        merge[key] = _coerce_plugin_field_value(f, val)
    return merge


# --------------------------------------------------------------------------- #
#  CLI-facing view of ONE plugin's own settings block                          #
#  (`localm plugin config <name> [<key> [<value>]]`)                           #
#                                                                              #
#  The GUI reaches these blocks through three routes (POST /v1/media/config/   #
#  <name>, POST /v1/tts/config, POST /v1/plugins/<name>/settings). A CLI needs #
#  the same reach, and the awkward part is that those three do NOT share a     #
#  source for their field list:                                                #
#                                                                              #
#    image/music/video  MEDIA_PLUGIN_FIELDS   a module constant, always known  #
#    tts                TTS_FIELDS            a module constant, always known  #
#    anything else      host.add_settings()   supplied at register() time, so  #
#                                             it exists ONLY inside a process  #
#                                             that has LOADED that plugin      #
#                                                                              #
#  A CLI process never loads a plugin: the app-free set_enabled_state /        #
#  set_installed_state / set_installed_from_dir exist so CLI plugin management #
#  never runs a plugin's register() (see their docstrings in                   #
#  plugins/engine.py, and every command in cli/plugins.py uses them). Loading  #
#  one to read its field list is not a free probe either: PluginManager._load  #
#  calls _maybe_fire_first_use, which invokes the on_first_use lifecycle hook  #
#  and writes config for it, so a READ would have a side effect. A no-app load #
#  also fails outright for any plugin that mounts routes (app is None).        #
#                                                                              #
#  So the CLI answers the static two itself, offline, the way `localm config`  #
#  answers the core schema - and for a runtime-declared block it asks a        #
#  RUNNING localm over the existing routes. plugin_config_kind() is the        #
#  discriminator, and its "runtime" answer is a real answer the caller must    #
#  report as such: "this plugin has to be running for its settings to be       #
#  listed" is a different state from "this plugin has no settings", and the    #
#  two are never collapsed into an empty result.                               #
# --------------------------------------------------------------------------- #

#: The two per-plugin media keys that are NOT MediaFields. Both live in the same
#: config["plugins"][<media>] block and both are per-plugin (no global comfy_*
#: fallback), so neither is reachable through `localm config`. Each already has
#: its own rule owned elsewhere, so they are DESCRIBED here for the field
#: listing and DISPATCHED to those owners on write rather than folded into
#: validate_media_block.
#:
#: NOT in MEDIA_PLUGIN_FIELDS: that list is what the GUI's media settings
#: section renders, and `workflow` already has its own GUI affordance (the
#: workflow manager).
MEDIA_EXTRA_KEYS = ("workflow", "use_config_from")


def plugin_config_kind(name: str) -> str:
    """Which source can describe plugin *name*'s settable settings block.

    ``"media"`` / ``"tts"`` - a static schema in this module, readable offline.
    ``"runtime"`` - a host.add_settings() block, known only to a process that
    has actually loaded the plugin, so the caller must ask a running server.
    Note "runtime" is also the answer for a name that is not a plugin at all;
    telling those two apart needs the installed-plugin list, which the caller
    has and this function does not.
    """
    if name in MEDIA_PLUGINS:
        return "media"
    if name == TTS_PLUGIN:
        return "tts"
    return "runtime"


def _media_extra_fields(name: str, block: dict) -> list:
    """Descriptors for MEDIA_EXTRA_KEYS, in media_schema_json's shape."""
    from localm import media_workflows
    others = [p for p in MEDIA_PLUGINS if p != name]
    try:
        choices = [w["name"] for w in media_workflows.list_workflows(name, active=None)]
    except Exception:
        # A listing that could not be MADE is not an empty listing, so omit the
        # options key entirely rather than render "no workflows available". The
        # key stays settable; select_workflow does the real existence check.
        choices = None
    selected = block.get("workflow")
    share = block.get("use_config_from")
    fields = [
        {"key": "workflow", "widget": Widget.SELECT,
         "label": "ComfyUI workflow",
         "help": "Uploaded workflow this plugin generates with. Blank falls back "
                 "to the shipped example template.",
         "value": selected if isinstance(selected, str) and selected else None,
         "is_override": bool(isinstance(selected, str) and selected),
         "global": None},
        {"key": "use_config_from", "widget": Widget.SELECT,
         "label": "Use config from",
         "help": "Reuse another media plugin's backend settings live instead of "
                 "this plugin's own. Blank uses its own.",
         "value": share if isinstance(share, str) and share else None,
         "is_override": bool(isinstance(share, str) and share),
         "global": None, "options": others},
    ]
    if choices is not None:
        fields[0]["options"] = choices
    return fields


def local_plugin_config_fields(name: str, cfg: dict) -> list:
    """Every field ``localm plugin config <name>`` can address, with its
    RESOLVED value, for a plugin whose schema is static.

    Owner view throughout: a CLI caller on this machine IS the owner, which is
    the default media_schema_json / tts_schema_json already document for
    callers that are not request-scoped. Raises ValueError for a
    runtime-declared plugin, which this function structurally cannot describe.
    """
    kind = plugin_config_kind(name)
    plugins = cfg.get("plugins") if isinstance(cfg.get("plugins"), dict) else {}
    block = plugins.get(name) if isinstance(plugins.get(name), dict) else {}
    if kind == "media":
        return media_schema_json(name, block, cfg) + _media_extra_fields(name, block)
    if kind == "tts":
        return tts_schema_json(block)
    raise ValueError(f"{name!r} has no static settings schema")


def local_plugin_config_keys(name: str) -> list:
    """The settable key names for a static-schema plugin, in display order."""
    kind = plugin_config_kind(name)
    if kind == "media":
        return [f.key for f in media_fields_for(name)] + list(MEDIA_EXTRA_KEYS)
    if kind == "tts":
        return [f.key for f in TTS_FIELDS]
    raise ValueError(f"{name!r} has no static settings schema")


def _validate_use_config_from(name: str, value, cfg: dict):
    """Coerce + check a media plugin's share-config pointer. Blank clears it."""
    from localm.plugins import media_config
    if value is None:
        return None
    src = str(value).strip()
    if not src:
        return None
    others = ", ".join(p for p in MEDIA_PLUGINS if p != name)
    if src not in MEDIA_PLUGINS or src == name:
        raise ValueError(f"use_config_from: {value!r} is not one of: {others}")
    # Cycle prevention is the whole reason this key needs a validator rather
    # than being free text: image<-video while video<-image makes resolve_config
    # fall back with a warning on EVERY read instead of failing here, once.
    if media_config.would_cycle(name, src, cfg):
        raise ValueError(
            f"use_config_from: {src!r} already takes its config from {name!r} "
            f"(directly or through another plugin), which would be a cycle")
    return src


def _deep_merge_block(dst: dict, src: dict) -> None:
    """Merge a validated media block into the stored one, nested keys included -
    the same shape POST /v1/media/config/<name> uses, so a CLI write leaves this
    plugin's other fields (and the other plugins) exactly as the GUI would."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge_block(dst[k], v)
        else:
            dst[k] = v


def _own_plugin_block(cfg: dict, name: str) -> dict:
    """This plugin's own block inside *cfg*, created if it is not there yet."""
    plugins = cfg.get("plugins")
    if not isinstance(plugins, dict):
        plugins = cfg["plugins"] = {}
    block = plugins.get(name)
    if not isinstance(block, dict):
        block = plugins[name] = {}
    return block


def _own_block_mutator(name: str, apply):
    """update_config callback that hands *apply* this plugin's own block."""
    def _mutate(cfg: dict) -> None:
        apply(_own_plugin_block(cfg, name))
    return _mutate


def apply_local_plugin_config(name: str, key: str, value) -> tuple:
    """Validate and PERSIST one field of a static-schema plugin's block.

    Returns ``(key, stored_value)``, where a stored None means the override was
    CLEARED - back to the shared global comfy_* default for a media field, or to
    the shipped template default for a tts one. Raises ValueError with a usable
    message on an unknown key or a bad value; the caller reports it and exits
    non-zero.

    Each key is dispatched to whichever writer already owns its rule, so there
    stays exactly one definition of each: validate_media_block /
    validate_tts_block for the schema fields (the same validators the HTTP
    routes call), and media_workflows.select_workflow for `workflow` (which owns
    both the does-this-file-exist check and the pop-on-clear that the GUI's own
    selection route relies on).
    """
    from localm.config import update_config
    kind = plugin_config_kind(name)
    if kind == "runtime":
        raise ValueError(f"{name!r} has no static settings schema")
    known = local_plugin_config_keys(name)
    if key not in known:
        raise ValueError(f"unknown setting for {name!r}: {key!r}. "
                         f"Settable keys: {', '.join(known)}")

    if kind == "media" and key == "workflow":
        from localm import media_workflows
        chosen = media_workflows.select_workflow(
            name, str(value).strip() if value is not None else None)
        return key, chosen

    if kind == "media" and key == "use_config_from":
        # The cycle check runs INSIDE the mutator, not against a load_config()
        # read taken before it. update_config holds a cross-process lock across
        # the whole read-modify-write and hands the mutator the config it is
        # about to persist, so checking there is atomic: a concurrent writer
        # cannot slip the other half of a cycle into the window between the
        # look and the write. Raising here also aborts the write, since
        # update_config only reaches its atomic write once the mutator returns.
        seen = {}

        def _share(cfg: dict) -> None:
            block = _own_plugin_block(cfg, name)
            src = _validate_use_config_from(name, value, cfg)
            seen["src"] = src
            if src is None:
                block.pop("use_config_from", None)
            else:
                block["use_config_from"] = src

        update_config(_share)
        return key, seen.get("src")

    if kind == "media":
        merge = validate_media_block(name, {key: value})
        field = {f.key: f for f in media_fields_for(name)}[key]
        stored = _block_get(merge, field.block_path)
        update_config(_own_block_mutator(
            name, lambda block: _deep_merge_block(block, merge)))
        return key, stored

    merge = validate_tts_block({key: value})
    update_config(_own_block_mutator(
        TTS_PLUGIN, lambda block: block.update(merge)))
    return key, merge[key]
