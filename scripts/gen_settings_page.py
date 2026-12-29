#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write docs/settings.md, the list of every setting and environment variable, from the settings schema.

    python scripts/gen_settings_page.py           # rewrite docs/settings.md
    python scripts/gen_settings_page.py --check   # exit 1 when docs/settings.md is out of date

A setting is described by its ``help`` in localm/settings_schema.py, the text the Settings page shows.
``problems()`` names a default without words and a group without an introduction.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from localm import settings_schema as schema  # noqa: E402
from localm.config import DEFAULT_CONFIG  # noqa: E402

PAGE = REPO / "docs" / "settings.md"
STATIC = REPO / "localm" / "plugins" / "gui" / "static"

START = """\
You change settings on the **Settings** page or with `localm config`. This page lists the settings and the
[environment variables](#environment-variables).

## Change a setting

On the page, open **Settings**, change the value and press the save button of that card.

In a terminal, give the name in code font and the value:

```bash
localm config temperature 0.7
localm config memory_enabled off
localm config net_allow example.com,huggingface.co
localm config hf_token
```

- Something you can turn on or off takes `on` or `off`.
- Separate the entries of a list with commas.
- Leave the value out for a token or an API key. LocaLM then asks for it and does not show what you type.

[Images, music, video](#media) and [text-to-speech](#text-to-speech) have settings of their own. Put `plugin` and the name of the
plugin in front:

```bash
localm plugin config image
localm plugin config image native_steps 20
localm plugin config tts voice af_heart
```

The first line shows the settings of a plugin with their values.

### Go back to the default

- **On the page:** empty the field and save. For a list of choices or a tick box, choose the default from the tables here.
- **In a terminal:** give the default from the tables. If they describe it in words, give an empty value:

```bash
localm config temperature 0.8
localm config start_model ""
```

Two cases are different:

- **A saved token or API key:** press **Clear** next to it and save, or run `localm config hf_token ""`.
- **What is kept:** once you set it, it applies to the coding agent too, even with the default `privacy`. To keep full
  transcripts of the agent, run `localm config coder_mode full`.

### If you do not see a setting on the page

New installs show the **Basic** view. It has the settings most people need, and some of them stand for several settings here. For
example, **Context size** sets the context window. At the top of the page, choose:

- **Advanced** to see everything.
- **Custom** to see your own selection. Press **Edit**, tick the settings, and press **Done**.

A setting marked *admin* is shown to and changed by the owner and people whose key has `admin`. For all others, a key needs
`config:write`. If no key is set, whoever uses LocaLM on this computer can change everything.

### When a change applies

| In the tables | Meaning |
|---|---|
| at once | From the next message, request or page |
| next load | When a model loads the next time. **Reload model** under **Model > Live tuning** (Advanced view) loads it again. |
| next session | In the next session of the coding agent |
| next start | When you start LocaLM the next time |
| restart | After **Restart server** under **Settings > Server & network**, or `localm stop` and a new start |"""

INTRO = {
    "Engine": "How models use memory and the graphics card. [Model tuning](model-tuning.md) explains when to change what.",
    "Models": "See [managing models](managing-models.md).",
    "Timeouts": "When LocaLM treats a model as hung and stops it, and how large a request for embeddings may be. Replies in the coding agent "
                "have no time limit.",
    "Chat": "Values for every new chat. You can change most of them for a single chat in its parameters.",
    "Embeddings": "The model that finds matching text for [Knowledge](rag.md) and [memory](memory.md).",
    "Server": "See [use it on your phone](phone.md), [reach it by name](naming.md) and [HTTPS](tls.md).",
    "Network": "What may go online. [Internet access and web search](network.md) explains it.",
    "Security": "See [security](security.md).",
    "Plugins": "See [plugins](using-plugins.md).",
    "Coder": "See [the coding agent](coder.md).",
    "Knowledge": "See [Knowledge](rag.md).",
    "Voice": "The microphone button in the chat.",
    "Privacy": "What is saved. [Privacy](privacy.md) says what each mode writes.",
    "Memory": "See [memory](memory.md).",
    "Diagnostics": "See [privacy](privacy.md) for what these files contain.",
    "Updates": "See [update, roll back, uninstall](updating.md).",
    "General": "",
    "Desktop": "For the [app window](native-app.md#app-window-not-a-browser-tab).",
}

# Setting -> the words for a default that is empty.
EMPTY_DEFAULTS = {
    "binary_dir": "the built-in one",
    "start_model": "the first chat model in your list",
    "spec_source": "as **Multi-Token Prediction (MTP)** says",
    "spec_draft_tokens": "8, or fewer if that is faster with a draft model",
    "spec_draft_model": "none",
    "diffusion_steps": "128, or the reply length if that is shorter",
    "chat_system_prompt": "none",
    "bind_host": "this computer only",
    "tls_cert": "the built-in one",
    "tls_key": "the built-in one",
    "cors_origins": "pages on this computer",
    "allowed_hosts": "its own names only",
    "chat_mode": "as **What is kept**",
    "coder_mode": "as **What is kept** if you set it, else `full`",
    "privacy_keep": "nothing",
    "embedding_pooling": "`mean`, or `last` if the model asks for it",
    "embedding_gpu_layers": "automatic",
    "coder_reviewer": "the agent's model",
    "coder_reviewer_model": "the provider's default, or the agent's model",
    "coder_anthropic_model": "built in",
    "coder_openai_model": "built in",
    "rag_allowed_roots": "none",
    "rag_denied_roots": "none",
    "rag_rerank_model": "the only one installed",
    "rag_rerank_min_score": "automatic",
    "comfy_workdir": "none",
    "comfy_launch_cmd": "found in the ComfyUI folder",
    "comfy_api_url": "port 8188 on this computer",
    "comfy_output_dir": "`output` in the ComfyUI folder",
    "comfy_float_type": "as in the workflow",
    "net_allow": "any",
    "net_deny": "none",
    "net_search_url": "none",
    "web_search_services": "only Wikipedia, until you choose",
    "browser_allow": "any",
    "browser_deny": "none",
    "voice_stt_language": "detected",
}
MEDIA_EMPTY_DEFAULTS = {
    "native_model": "the recommended one, once downloaded",
    "native_steps": "fits the model",
    "native_cfg_scale": "fits the model",
    "native_flow_shift": "fits the model",
    "native_sample_method": "fits the model",
    "native_embed_params": "`off`",
    "native_moe_boundary": "`0.875`",
    "native_dit": "the downloaded one",
    "native_text_encoder": "the downloaded one",
    "native_lm": "the downloaded one",
    "native_vae": "found in your list, if the model needs one",
    "native_clip_l": "found in your list, if the model needs one",
    "native_clip_g": "found in your list, if the model needs one",
    "native_t5xxl": "found in your list, if the model needs one",
    "native_llm": "found in your list, if the model needs one",
    "native_clip_vision": "found in your list, if the model needs one",
    "native_high_noise_model": "none",
    "native_vocoder": "found beside the model or in your list",
    "music:native_vae": "the downloaded one",
    "workflow": "the one that comes with LocaLM",
    "use_config_from": "its own settings",
}

MEDIA_KEYS_WITHOUT_BOX = {
    "workflow": "The ComfyUI workflow this plugin uses, by name. On the page you choose it on the plugin's own page.",
    "use_config_from": "Takes over the settings of another of the three plugins: `image`, `music` or `video`.",
}

OTHER_CONTROLS = """\
These have their own controls on the Settings page and are not in the tables:

- **Model > Live tuning:** the main graphics card, a split over several cards, how many models stay loaded, and pinned models. See
  [model tuning](model-tuning.md).
- **Model > Repetition and style:** DRY, XTC, min-p and other [optional samplers](server-api.md#optional-samplers).
- **Model > Avatars:** names and pictures in the chat.
- **Server & network > Search services:** the [keys of the search services](network.md#use-your-own-key).
- **Security:** the owner key and [keys for other people and devices](security.md).
- **System > Appearance:** language, theme, logo style and chat background.

**Live tuning** and **Repetition and style** are in the Advanced view. You can also change their settings with `localm config`. The
linked pages have the names.

The [servers for updates and reports](privacy.md#4-update-checks-network-policy-not-a-persistence-mode) can be changed only in a
terminal.

A plugin from somebody else can add its own settings. They are under **Settings > Plugins**, and `localm plugin config NAME` shows them
while LocaLM is running."""

ENV_START = """\
An environment variable applies to programs you start from the same terminal window. Set it before you start LocaLM.

Linux and macOS:

```bash
export LOCALM_DEBUG=1
localm gui
```

Windows (PowerShell):

```powershell
$env:LOCALM_DEBUG = "1"
localm gui
```"""

# Heading -> (introduction, [(variable, what it does, default)]).
ENVIRONMENT = {
    "General": ("", [
        ("LOCALM_HOME", "The [data folder](data.md).", "chosen by setup"),
        ("LOCALM_MODEL", "Model that `localm.bat` starts on Windows when you give it no command, and that `localm mcp` uses for "
                         "calls that name none.",
         "`localm.bat`: **Model at start**, or the first chat model if you have chosen none; no chat starts if that one cannot be loaded or you chose to start without a model. `localm mcp`: the first chat model"),
        ("LOCALM_MODE", "`privacy`, `log` or `full` for chat, server and coding agent. Wins over the settings.", "the settings"),
        ("LOCALM_NET_MODE", "`off`, `ask` or `allow`. Wins over **Network access**.", "the setting"),
        ("LOCALM_URL", "Address of another LocaLM server for `localm unload`, `cancel`, `rename`, `comfy` and `plugin config`. "
                       "`localm image`, `music` and `video` may unload the chat model of that server to make room.",
         "the server of the current folder; none for `image`, `music` and `video`"),
        ("LOCALM_TMPDIR", "Folder for temporary files, as a full path. Wins over **Temporary files**.", "the setting"),
        ("TERMINAL", "Linux: the terminal program the start menu opens.", "the first one found"),
    ]),
    "Keys": (
        "A saved token wins over the variable, except for `LOCALM_API_KEY`. The key of a search service, such as "
        "`TAVILY_API_KEY`, is used only after you press **Use this key** under **Settings > Server & network > Search "
        "services**.", [
            ("LOCALM_API_KEY", "The owner key. Wins over the saved one. Commands also send it to a server they talk to.", "none"),
            ("LOCALM_REQUIRE_AUTH", "`1` refuses every request while no key is set.", "the setting"),
            ("LOCALM_ALLOWED_HOSTS", "More names the server answers to, separated by commas. They are added to **Allowed host "
                                     "names**.", "none"),
            ("HF_TOKEN", "Hugging Face token.", "none"),
            ("CIVITAI_API_KEY", "CivitAI key.", "none"),
            ("ANTHROPIC_API_KEY", "Anthropic key for the coding agent.", "none"),
            ("OPENAI_API_KEY", "OpenAI key for the coding agent.", "none"),
        ]),
    "Coding agent": ("For `localm coder`. See [the coding agent](coder.md).", [
        ("LOCALCODER_MODEL", "Model to use, as with `--model`.", "the project's"),
        ("LOCALCODER_URL", "Address of an OpenAI-compatible server to use, as with `--url`.", "LocaLM"),
    ]),
    "Logs, freezes and crashes": ("See [troubleshooting](troubleshooting.md).", [
        ("LOCALM_DEBUG", "`1` writes a debug log, like `--debug`. Any value turns it on, also `0`. Remove the variable to "
                         "turn it off.", "off"),
        ("LOCALM_KEEP_DIAGNOSTICS", "`1` keeps crash and freeze records in privacy mode too.", "the setting"),
        ("LOCALM_METRICS", "`1` serves counters at `/metrics`.", "the setting"),
        ("LOCALM_HANG_RECOVERY", "What happens when the server freezes: `restart`, `surface` (only report it) or `off`.", "`restart`"),
        ("LOCALM_HANG_RESTART_SECS", "Seconds a freeze lasts before the restart, at least 15.", "`60`"),
        ("LOCALM_HANG_STARVATION_SECS", "Logs requests that are stuck for this many seconds. `0` turns it off.", "`600`"),
        ("LOCALM_HANG_WATCHDOG", "`0` turns off the record of a freeze. `1` also logs slow steps.", "on"),
        ("LOCALM_HANG_WATCHDOG_SECS", "Seconds without an answer that count as a freeze in that record, at least 2.", "`10`"),
        ("LOCALM_CRASH_WATCHDOG", "`off` leaves a crashed server stopped.", "on"),
    ]),
    "Graphics card and engines": ("", [
        ("CUDA_VISIBLE_DEVICES", "NVIDIA cards that CUDA programs may use, by number, such as `0,1`.", "all"),
        ("HIP_VISIBLE_DEVICES", "The same for AMD cards with ROCm.", "all"),
        ("LLAMA_CPP_LIB", "Your own llama.cpp library or its folder. Wins over **llama.cpp binary folder**.", "none"),
        ("LOCALM_SKIP_ABI_CHECK", "`1` loads a llama.cpp build even if it does not match LocaLM. It can crash.", "off"),
        ("LOCALM_MTMD_CPU", "`1` reads images and sound on the processor, which is slower.", "off"),
        ("LOCALM_PEER_DETECTION", "`off` stops LocaLM from looking for other LocaLM servers that use the same graphics card.", "on"),
        ("FLUX_API_URL", "Address of your ComfyUI, used when no address is set in the settings. It replaces LocaLM's "
                         "own ComfyUI too.", "none"),
    ]),
    "Caches and background work": ("", [
        ("HF_HOME", "Folder of the Hugging Face cache.", "`cache/huggingface` in the data folder"),
        ("HF_HUB_CACHE", "Only the downloaded files of that cache.", "in `HF_HOME`"),
        ("HF_XET_CACHE", "Only the transfer cache.", "in `HF_HOME`"),
        ("LOCALM_MEMORY_AUTO_INTERVAL", "Shortest time between two automatic updates of the memory, in seconds.", "`900`"),
        ("LOCALM_MEMORY_BACKFILL_INTERVAL", "Shortest time between two runs that prepare older memories for search by meaning, in seconds.", "`3600`"),
        ("LOCALM_RAG_LOCK_WAIT", "Seconds to wait while another program writes to the same Knowledge collection.", "`30`"),
    ]),
    "Docker": ("See [Docker](docker.md).", [
        ("LOCALM_CONTAINER_PORT", "Port inside the container.", "`8642`"),
        ("LOCALM_ALLOW_NO_GPU", "`1` lets a CUDA image start without an NVIDIA card.", "off"),
    ]),
}

APPLIES = {"live": "at once", "next_load": "next load", "restart": "restart"}
# Settings that are read when LocaLM or a coder session starts.
APPLIES_LATER = {
    "start_model": "next start", "port": "next start", "desktop_window_mode": "next start",
    "integrity_check_at_start": "next start", "integrity_notice": "next start",
    "coder_episodic_memory": "next session", "coder_untrusted_provenance": "next session",
    "coder_review": "next session", "coder_reviewer": "next session", "coder_reviewer_model": "next session",
    "coder_mode": "next session", "coder_index_timeout": "next session", "coder_anthropic_model": "next session",
    "coder_openai_model": "next session", "memory_recall_in_privacy_coder": "next session",
    "browser_inline_live_view": "next session",
}
# Fields whose options are not all there is, or too many to list.
OPEN_CHOICES = ("voice", "model")
MEDIA_GROUPS = (
    (("image", "music", "video"), "Images, music and video"),
    (("image", "video"), "Images and video"),
    (("image",), "Images"),
    (("music", "video"), "Music and video"),
    (("video",), "Video"),
    (("music",), "Music"),
)


def _js(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


@functools.cache
def catalog() -> dict:
    """The English texts of the page whose keys start with ``settings.``."""
    return {k: json.loads(v) for k, v in re.findall(
        r'^\s*"(settings\.[\w.-]+)":\s*("(?:[^"\\]|\\.)*")', _js("app/i18n-en.js"), re.M)}


def page_groups() -> list:
    """``[(tab heading, [(schema group, card heading)])]`` in the order of the Settings page."""
    js, text = _js("pages/settings.js"), catalog()
    tabs = re.findall(r'\{ id: "(\w+)",\s+label:', js.split("SETTINGS_GROUPS = [", 1)[1].split("];", 1)[0])
    block = js.split("CORE_GROUP_TO_TOP = {", 1)[1].split("};", 1)[0]
    top = {(a or b): c for a, b, c in re.findall(r'(?:"([^"]+)"|(\w+)): "(\w+)"', block)}
    block = js.split("CORE_SECTION_HEADING_KEY = {", 1)[1].split("};", 1)[0]
    heading = {(a or b): text[c] for a, b, c in re.findall(r'(?:"([^"]+)"|(\w+)): "([\w.]+)"', block)}
    order = list(dict.fromkeys(f.group for f in visible_fields()))
    return [(text[f"settings.group.{tab}"], [(g, heading.get(g, g)) for g in order if top[g] == tab]) for tab in tabs]


def visible_fields() -> list:
    """The settings of the schema that have a control of their own on the page."""
    return [f for f in schema.CORE_FIELDS if f.widget != schema.Widget.HIDDEN]


def media_rows() -> list:
    """``[(plugins, field)]``: every media field once for the plugins that share it."""
    seen: dict = {}
    for name in schema.MEDIA_PLUGINS:
        for f in schema.media_fields_for(name):
            seen.setdefault(id(f), (f, []))[1].append(name)
    return [(tuple(names), f) for f, names in seen.values()]


def shared_media_keys() -> set:
    return {f.global_key for f in schema.MEDIA_PLUGIN_FIELDS if f.global_key}


def _plain(help_text: str, options) -> str:
    """*help_text* as Markdown, with the options it explains in code font."""
    out = []
    for i, part in enumerate(re.split(r"(`[^`]*`)", help_text)):
        if i % 2:
            out.append(part)
            continue
        part = part.replace("<", "&lt;").replace("*", r"\*").replace("__", r"\_\_")
        for opt in sorted((o for o in options or [] if o), key=len, reverse=True):
            part = re.sub(rf"(?<![\w`'.-]){re.escape(opt)}(?=:| = )", f"`{opt}`", part)
        out.append(part)
    return "".join(out)


def _words(field, option: str, scopes: tuple) -> str:
    """What the page writes for *option* of *field*, "" where it shows the option itself."""
    key = re.sub(r"_(\w)", lambda m: m.group(1).upper(), field.key)
    for name in [f"settings.field.{s}.{key}.option.{option}" for s in scopes or ()] or [f"settings.field.{key}.option.{option}"]:
        if name in catalog():
            return catalog()[name]
    return catalog().get(f"settings.option.{option}", "")


def _describe(field, scopes: tuple = ()) -> str:
    text = _plain(field.help, field.options)
    options = [o for o in field.options or [] if not o.isdigit()]
    numbers = [o for o in field.options or [] if o.isdigit()]
    if options and field.key not in OPEN_CHOICES:
        said = [(o, _words(field, o, scopes)) for o in options]
        text += " Choices: " + ", ".join(
            (f"{words} (" + (f"`{o}`" if o else "an empty value") + ")") if words else f"`{o}`" for o, words in said)
        text += f", `{numbers[0]}` to `{numbers[-1]}`." if numbers else "."
    return text


def _value(value) -> str:
    if isinstance(value, bool):
        return "`on`" if value else "`off`"
    if isinstance(value, float) and value.is_integer() and abs(value) >= 10:
        value = int(value)
    return f"`{value}`"


def _empty(value) -> bool:
    return value is None or value == "" or value == []


def _range(field) -> str:
    lo, hi = (f"{v:g}" if v is not None and v < 1e5 else v for v in (getattr(field, "min", None), getattr(field, "max", None)))
    if lo is not None and hi is not None:
        return f" ({lo} to {hi})"
    return f" (at least {lo})" if lo is not None and float(lo) > 1 else ""


def _default(field) -> str:
    if field.secret:
        return "none"
    value = DEFAULT_CONFIG[field.key]
    if _empty(value):
        return EMPTY_DEFAULTS[field.key] + _range(field)
    return _value(value) + _range(field)


def _media_default(names: tuple, field) -> str:
    if field.global_key:
        value = DEFAULT_CONFIG[field.global_key]
        return f"`{field.global_key}`: " + (EMPTY_DEFAULTS[field.global_key] if _empty(value) else _value(value))
    if field.default:
        return _value(field.default)
    return MEDIA_EMPTY_DEFAULTS.get(f"{','.join(names)}:{field.key}") or MEDIA_EMPTY_DEFAULTS[field.key]


def _name(field, key=None) -> str:
    label = field.label.replace("__", r"\_\_")
    return f"**{label}**<br>`{key or field.key}`" + ("<br>*admin*" if field.admin_only else "")


def _table(head: tuple, rows: list) -> list:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return lines + ["| " + " | ".join(c.replace("|", r"\|") for c in row) + " |" for row in rows] + [""]


def _core_table(fields: list) -> list:
    return _table(("Setting", "What it does", "Default", "Applies"), [
        (_name(f), _describe(f), _default(f), APPLIES_LATER.get(f.key) or APPLIES[f.applies]) for f in fields])


def _media_section(heading: str) -> list:
    shared = shared_media_keys()
    out = [f"## {heading}", "",
           "Settings for making [images](native-image.md), [music](native-music.md) and [video](video.md). A change applies from the "
           "next one you make.", "",
           "### ComfyUI and all three", "",
           "Change these with `localm config`. Most are for [LocaLM's own ComfyUI](managed-comfyui.md) or [yours](flux-setup.md).", ""]
    out += _table(("Setting", "What it does", "Default"), [
        (_name(f), _describe(f), _default(f)) for f in visible_fields() if f.group == "Media" and f.key not in shared])
    for names, title in MEDIA_GROUPS:
        rows = [(_name(f), _describe(f, (*names, "media")), _media_default(names, f)) for n, f in media_rows() if n == names]
        out += [f"### {title}", ""]
        if len(names) == 3:
            out += ["Each of the three has its own value: `localm plugin config image workdir PATH` is for images alone. If the default "
                    "names another setting, that one applies to all three, for example `localm config comfy_workdir PATH`.", "",
                    "The folders, the launch command and the address of a ComfyUI are for your own one. While LocaLM's own ComfyUI is "
                    "installed, they are not used, unless you run `localm config comfy_target user`.", ""]
            rows += [(f"`{k}`", t, MEDIA_EMPTY_DEFAULTS[k]) for k, t in MEDIA_KEYS_WITHOUT_BOX.items()]
        elif names == ("image", "video"):
            out += ["\"Native\" is the engine built into LocaLM. A model file is given by its name in your list or by its path.", ""]
        out += _table(("Setting", "What it does", "Default"), rows)
    return out


def _tts_section() -> list:
    defaults = schema.tts_defaults()
    rows = [(_name(f), _describe(f, ("tts",)), _value(defaults[f.key]) + _range(f)) for f in schema.TTS_FIELDS if f.gui]
    return ["### Text-to-speech", "",
            "Reads replies aloud. In a terminal, use `localm plugin config tts`.", "",
            "Voice and speed apply at once when you save them on the page. The other settings, and changes from a terminal, apply "
            "when the page is loaded again.", "",
            *_table(("Setting", "What it does", "Default"), rows)]


def render() -> str:
    fields = visible_fields()
    out = ["# Settings", "",
           "<!-- Generated by scripts/gen_settings_page.py from the settings schema. Do not edit by hand. -->", "",
           *START.splitlines(), ""]
    for tab, groups in page_groups():
        if [g for g, _ in groups] == ["Media"]:
            out += _media_section(tab)
            continue
        out += [f"## {tab}", ""]
        for group, heading in groups:
            out += [f"### {heading}", ""] + ([INTRO[group], ""] if INTRO[group] else [])
            out += _core_table([f for f in fields if f.group == group])
        if "Voice" in [g for g, _ in groups]:
            out += _tts_section()
    out += ["## Settings with their own controls", "", *OTHER_CONTROLS.splitlines(), "",
            "## Environment variables", "", *ENV_START.splitlines(), ""]
    for heading, (intro, rows) in ENVIRONMENT.items():
        out += [f"### {heading}", ""] + ([intro, ""] if intro else [])
        out += _table(("Variable", "What it does", "Default"), [(f"`{n}`", t, d) for n, t, d in rows])
    return "\n".join(out).rstrip() + "\n"


def problems() -> list:
    """What has to be corrected in this file before the page is right again."""
    bad = []
    keys = {f.key for f in visible_fields()}
    for f in visible_fields():
        if not f.secret and _empty(DEFAULT_CONFIG[f.key]) and f.key not in EMPTY_DEFAULTS:
            bad.append(f"EMPTY_DEFAULTS: say in words what an empty {f.key} means")
        if f.group != "Media" and f.group not in INTRO:
            bad.append(f"INTRO: no entry for the group {f.group!r}")
    bad += [f"APPLIES_LATER[{key!r}]: no such setting, remove it" for key in APPLIES_LATER if key not in keys]
    groups = {names for names, _ in MEDIA_GROUPS}
    for names, f in media_rows():
        if names not in groups:
            bad.append(f"MEDIA_GROUPS: no heading for {names}")
        if not f.global_key and not f.default and f.key not in MEDIA_EMPTY_DEFAULTS:
            bad.append(f"MEDIA_EMPTY_DEFAULTS: say in words what an empty {f.key} means")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    bad = problems()
    if bad:
        print("scripts/gen_settings_page.py needs a correction:")
        print("\n".join(f"  {line}" for line in bad))
        return 1
    if args.check:
        if not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != render():
            print("docs/settings.md is out of date: run python scripts/gen_settings_page.py")
            return 1
        return 0
    PAGE.write_text(render(), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
