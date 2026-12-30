# SPDX-License-Identifier: AGPL-3.0-or-later
"""One capability-signal system for every registered model.

Answers "can this model do X" for the capabilities routing consumes:
vision, audio input, tool use, reasoning, and context length. Every answer is a TRI-STATE -
``True`` / ``False`` / ``None`` for the booleans, an ``int`` / ``None`` for
context length - where ``None`` means NOT INSPECTED, never "no".

Callers must not render a negative for ``None`` and must not route on it: an
entry on an unmounted drive, a header that truncated, and a model nobody has
looked at yet all produce ``None``, and none of them is evidence that the model
lacks the capability.

The four signals come from three different places, and the difference is
load-bearing rather than incidental:

vision           LIVE per call, delegated to registry.model_vision_capability.
                 It depends on a SIBLING FILE (the mmproj projector) that can
                 appear, move or vanish independently of the model, so a stored
                 answer goes stale without the model itself changing.
audio            LIVE per call, delegated to registry.model_audio_capability,
                 for the same reason as vision.
tool_use         PERSISTED on the registry entry at registration, read from the
                 model's own chat template. model_capabilities reads it from the
                 file when the entry has none.
context_length   PERSISTED likewise, from the model's own header.
reasoning        LIVE per call from the model's own chat template (a GGUF header
                 or a HuggingFace directory's template files), kept per GGUF file
                 in memory; never from the model's name.
tool_format      LIVE per call from the same template read as reasoning: the
                 tool-call dialect the template teaches (``TOOL_FORMATS``), not a
                 boolean.

tool_use and context_length are cached precisely because they are baked into the
model file's own immutable bytes: the same file at the same path answers the
same way forever, so the staleness argument that forbids caching vision does not
apply to them. They follow the architecture/expert_count precedent in
registry.py exactly, key presence and all: a key ABSENT means never checked, a
key PRESENT means confirmed, and every read tests ``is not None`` rather than
truthiness so a confirmed ``False``/``0`` stays distinct from an absence.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from . import registry as _registry
from .gguf import (
    _gguf_capability_probe, chat_template_tool_signal, gguf_tool_use_signal,
)

logger = logging.getLogger(__name__)

# Substrings that mark a chat template as built for a model that reasons before
# it answers: the thinking switch the template reads (``enable_thinking``,
# ``reasoning_effort``, a ``thinking`` condition), the reasoning block it writes,
# strips or asks for (``<think>``, ``<thought>``, Mistral's ``[THINK]``), the
# reasoning field it renders (``reasoning_content``), and the harmony analysis
# channel. Each is a template construct, never prose. Compared lower-case.
_REASONING_TEMPLATE_MARKERS = (
    "enable_thinking", "reasoning_effort", "if thinking %}", "if thinking is ",
    "<think>", "</think>", "<thought>", "</thought>", "[think]",
    "reasoning_content", "<|channel|>analysis",
)

VISION = "vision"
AUDIO = "audio_input"
TOOL_USE = "tool_use"
REASONING = "reasoning"

# The boolean capabilities, in the order a report lists them. Context length is
# deliberately NOT here: it is an integer whose routing question is "at least how
# many tokens", not a yes/no, and folding it in would force every caller to
# special-case one member of its own enumeration.
BOOLEAN_CAPABILITIES = (VISION, AUDIO, TOOL_USE, REASONING)

CONTEXT_LENGTH = "context_length"

# The tool-call dialect a chat template teaches, reported beside the booleans.
TOOL_FORMAT = "tool_format"

# Calls as a JSON object inside <tool_call> tags (Hermes style, localm's own).
TOOL_FORMAT_JSON = "json"
# Calls as <tool_call>\n<function=NAME>\n<parameter=KEY>\nraw value\n</parameter>\n...
TOOL_FORMAT_QWEN3_CODER_XML = "qwen3_coder_xml"
# Calls as harmony messages (gpt-oss): <|start|>assistant<|channel|>commentary
# to=functions.NAME <|constrain|>json<|message|>{...}<|call|>.
TOOL_FORMAT_HARMONY = "harmony"
# Calls as the whole assistant message, one JSON object (Llama 3.1, 3.2, 3.3):
# {"name": NAME, "parameters": {...}}<|eot_id|>.
TOOL_FORMAT_LLAMA3_JSON = "llama3_json"
# Calls in a tool-call section (Kimi K2, Kimi-Linear):
# <|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0
# <|tool_call_argument_begin|>{...}<|tool_call_end|>...<|tool_calls_section_end|>.
TOOL_FORMAT_KIMI_K2 = "kimi_k2"
# Calls as <|tool_call>call:NAME{key:<|"|>text<|"|>,...}<tool_call|> (Gemma 4):
# bare keys, a string between two <|"|> tokens with no escaping.
TOOL_FORMAT_GEMMA4 = "gemma4"
TOOL_FORMATS = (TOOL_FORMAT_JSON, TOOL_FORMAT_QWEN3_CODER_XML, TOOL_FORMAT_HARMONY,
                TOOL_FORMAT_LLAMA3_JSON, TOOL_FORMAT_KIMI_K2, TOOL_FORMAT_GEMMA4)

# A template carrying all three teaches the Qwen3-Coder XML calls, unless it also
# carries the no-newline spelling below. The same rule as llama.cpp's chat
# template detection, compared case-sensitively as llama.cpp does.
_QWEN3_CODER_XML_MARKERS = ("<tool_call>", "<function=", "<parameter=")
_QWEN3_CODER_XML_NO_NEWLINE = "'<tool_call><function=' ~ tool_call.name ~ '>'"
# A template carrying both renders a tool call as a harmony message addressed to
# its recipient on the commentary channel.
_HARMONY_MARKERS = ("<|start|>assistant to=", "<|channel|>commentary")
# A template carrying both renders a tool call as a JSON object with
# "parameters" for the whole assistant message, and a tool result under the
# ipython role (the Llama 3.1, 3.2 and 3.3 templates).
_LLAMA3_JSON_MARKERS = ("<|start_header_id|>ipython<|end_header_id|>", '"parameters": ')
# A template carrying all three renders the calls of a message in a Kimi
# tool-call section.
_KIMI_K2_MARKERS = ("<|tool_calls_section_begin|>", "<|tool_call_begin|>",
                    "<|tool_call_argument_begin|>")

# A template carrying all three renders a call as call:NAME{...} between the
# model's own call tokens, with its strings between <|"|> tokens (Gemma 4).
_GEMMA4_MARKERS = ("<|tool_call>call:", "<tool_call|>", '<|"|>')

# Registry-entry keys holding a capability read once at registration.
_ENTRY_TOOL_USE_KEY = TOOL_USE
_ENTRY_CONTEXT_LENGTH_KEY = CONTEXT_LENGTH


def _entry_for(name: str, reg: Optional[dict]) -> Optional[dict]:
    """The registry entry dict for *name*, or None when absent or malformed.

    A registry value that is not a dict (a bare path string from a hand-edited
    registry.json) has no capability keys to read and would raise on ``.get``,
    so it resolves to "nothing to inspect" rather than crashing the caller."""
    reg = _registry._mm.load_registry() if reg is None else reg
    if not isinstance(reg, dict):
        return None
    entry = reg.get(name)
    return entry if isinstance(entry, dict) else None


def _hf_dir_chat_template(model_dir: Path) -> Optional[str]:
    """The chat template declared by a HuggingFace model directory: its
    ``chat_template.jinja``, else ``chat_template`` in ``tokenizer_config.json``,
    else in ``chat_template.json``. None when none of them is readable and
    declares one.

    A JSON file may state a LIST of named templates (``[{"name": ...,
    "template": ...}]``) instead of one string; the entry named "default" wins,
    else the first, matching how transformers itself picks one."""
    try:
        jinja = model_dir / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        logger.debug("chat template read failed for %s (%s): %s",
                     model_dir, type(e).__name__, e)
    for name in ("tokenizer_config.json", "chat_template.json"):
        tmpl = _json_chat_template(model_dir / name)
        if tmpl is not None:
            return tmpl
    return None


def _json_chat_template(path: Path) -> Optional[str]:
    """The ``chat_template`` a HuggingFace JSON file declares, or None."""
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, ValueError, RecursionError) as e:
        logger.debug("chat template read failed for %s (%s): %s",
                     path, type(e).__name__, e)
        return None
    tmpl = data.get("chat_template") if isinstance(data, dict) else None
    if isinstance(tmpl, str):
        return tmpl
    if isinstance(tmpl, list):
        named = [t for t in tmpl if isinstance(t, dict) and "template" in t]
        for t in named:
            if t.get("name") == "default" and isinstance(t["template"], str):
                return t["template"]
        for t in named:
            if isinstance(t["template"], str):
                return t["template"]
    return None


def _hf_dir_context_length(model_dir: Path) -> Optional[int]:
    """The trained context window a HuggingFace model directory declares, from
    ``config.json``'s ``max_position_embeddings``. None when absent, unreadable,
    or not a positive integer."""
    try:
        cfg = model_dir / "config.json"
        if not cfg.is_file():
            return None
        data = json.loads(cfg.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, RecursionError) as e:
        logger.debug("context length read failed for %s (%s): %s",
                     model_dir, type(e).__name__, e)
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("max_position_embeddings")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


def model_tool_use_capability(name: str, *,
                              reg: Optional[dict] = None) -> Optional[bool]:
    """Whether ONE registered model is known to emit STRUCTURED tool calls - a
    TRI-STATE.

    ``True``  its chat template renders tool calls.
    ``False`` its template was read and renders none.
    ``None``  nobody has read it: the entry is missing or malformed, the file is
              a format with no template to read, or it was registered before this
              capability existed and the opportunistic backfill has not reached
              it yet.

    Answers from the value stored on the registry entry at registration
    (``gguf_capability_metadata``), falling back to a live read of a
    HuggingFace-format directory's ``tokenizer_config.json``, which has no
    registration-time capture. Does NOT probe a GGUF file live: that read costs
    real time per model and routing evaluates every candidate, which is the whole
    reason the value is captured once at registration instead.

    A ``False`` is a FITNESS signal, never a refusal - localm's coder drives
    tools by prompting for ``<tool_call>`` XML and parsing the reply, which works
    against any instruction-following model."""
    entry = _entry_for(name, reg)
    if entry is None:
        return None
    stored = entry.get(_ENTRY_TOOL_USE_KEY)
    if isinstance(stored, bool):
        return stored
    epath = _registry._entry_path(entry)
    if epath is None:
        return None
    try:
        p = Path(epath)
        if p.is_dir():
            return chat_template_tool_signal(_hf_dir_chat_template(p))
    except (OSError, ValueError) as e:
        logger.debug("tool-use capability probe failed for %r (%s): %s",
                     name, type(e).__name__, e)
    return None


def model_context_length(name: str, *,
                         reg: Optional[dict] = None) -> Optional[int]:
    """The trained context window of ONE registered model, or ``None`` when
    unknown.

    Stored on the entry at registration for a GGUF (from its
    ``<architecture>.context_length`` header key), read live from ``config.json``
    for a HuggingFace-format directory. ``None`` is "not inspected", never
    "small": a caller comparing a prompt size against this must treat None as
    "cannot say", not as a model too small to use.

    This is the model's TRAINED window, which is an upper bound on what a load
    can configure - not the ``n_ctx`` a currently-loaded engine happens to run
    with (Engine.context_capacity)."""
    entry = _entry_for(name, reg)
    if entry is None:
        return None
    stored = entry.get(_ENTRY_CONTEXT_LENGTH_KEY)
    if isinstance(stored, int) and not isinstance(stored, bool) and stored > 0:
        return stored
    epath = _registry._entry_path(entry)
    if epath is None:
        return None
    try:
        p = Path(epath)
        if p.is_dir():
            return _hf_dir_context_length(p)
    except (OSError, ValueError) as e:
        logger.debug("context length probe failed for %r (%s): %s",
                     name, type(e).__name__, e)
    return None


def chat_template_reasoning_signal(template: Optional[str]) -> Optional[bool]:
    """Whether a chat template is built for a reasoning model - a TRI-STATE.

    ``True``  the template carries a reasoning construct (see
              ``_REASONING_TEMPLATE_MARKERS``).
    ``False`` the template was read and carries none.
    ``None``  no template was read, so there is nothing to judge."""
    if template is None:
        return None
    low = template.lower()
    return any(m in low for m in _REASONING_TEMPLATE_MARKERS)


def chat_template_tool_format(template: Optional[str]) -> Optional[str]:
    """The tool-call dialect a chat template teaches.

    ``TOOL_FORMAT_QWEN3_CODER_XML``  the template carries ``<tool_call>``,
              ``<function=`` and ``<parameter=``, and not the no-newline spelling
              ``'<tool_call><function=' ~ tool_call.name ~ '>'``.
    ``TOOL_FORMAT_HARMONY``  the template renders a call as a harmony message
              (``<|start|>assistant to=`` and ``<|channel|>commentary``).
    ``TOOL_FORMAT_LLAMA3_JSON``  the template renders structured tool calls, a
              tool result under the ipython role
              (``<|start_header_id|>ipython<|end_header_id|>``) and a call with
              ``"parameters": `` (Llama 3.1, 3.2, 3.3).
    ``TOOL_FORMAT_KIMI_K2``  the template renders a call in a Kimi tool-call
              section (``<|tool_calls_section_begin|>``,
              ``<|tool_call_begin|>`` and ``<|tool_call_argument_begin|>``).
    ``TOOL_FORMAT_GEMMA4``  the template renders a call as
              ``<|tool_call>call:NAME{...}<tool_call|>`` with its strings
              between ``<|"|>`` tokens.
    ``TOOL_FORMAT_JSON``  any other template that renders structured tool calls
              (``chat_template_tool_signal`` is True).
    ``None``  no template was read, or the template renders no tool calls."""
    if template is None:
        return None
    if all(m in template for m in _HARMONY_MARKERS):
        return TOOL_FORMAT_HARMONY
    if (all(m in template for m in _QWEN3_CODER_XML_MARKERS)
            and _QWEN3_CODER_XML_NO_NEWLINE not in template):
        return TOOL_FORMAT_QWEN3_CODER_XML
    if all(m in template for m in _KIMI_K2_MARKERS):
        return TOOL_FORMAT_KIMI_K2
    if all(m in template for m in _GEMMA4_MARKERS):
        return TOOL_FORMAT_GEMMA4
    if chat_template_tool_signal(template):
        if all(m in template for m in _LLAMA3_JSON_MARKERS):
            return TOOL_FORMAT_LLAMA3_JSON
        return TOOL_FORMAT_JSON
    return None


_Signals = tuple[Optional[bool], Optional[bool], Optional[str]]
_NO_SIGNALS: _Signals = (None, None, None)

_gguf_signals: dict[tuple[str, int, int], _Signals] = {}


def _gguf_template_signals(path: Path) -> _Signals:
    """``(tool_use, reasoning, tool_format)`` of the chat template inside a GGUF
    file. The header read is bounded (``gguf._GGUF_CAPABILITY_PROBE_BYTES``) and
    the answer is kept per file, size and modification time, so a model file is
    read once. The answer of a header that could not be walked in full is not
    kept."""
    try:
        st = path.stat()
    except OSError:
        return _NO_SIGNALS
    key = (str(path), st.st_mtime_ns, st.st_size)
    kept = _gguf_signals.get(key)
    if kept is not None:
        return kept
    meta = _gguf_capability_probe(path)
    template = meta.get("chat_template")
    signals = (gguf_tool_use_signal(path, meta=meta),
               chat_template_reasoning_signal(template),
               chat_template_tool_format(template))
    if meta.get("complete"):
        if len(_gguf_signals) > 512:
            _gguf_signals.clear()
        _gguf_signals[key] = signals
    return signals


def path_template_signals(path: Path) -> _Signals:
    """``(tool_use, reasoning, tool_format)`` read from the chat template of the
    model at *path*: a GGUF file's header, or a HuggingFace directory's template
    files. ``(None, None, None)`` when *path* is neither or declares no template.

    Does disk I/O (a bounded header read, kept per GGUF file), so a caller on an
    event loop runs it in an executor. Raises OSError or ValueError from the
    filesystem checks of *path*."""
    if path.is_dir():
        template = _hf_dir_chat_template(path)
        return (chat_template_tool_signal(template),
                chat_template_reasoning_signal(template),
                chat_template_tool_format(template))
    if path.suffix.lower() == ".gguf" and path.is_file():
        return _gguf_template_signals(path)
    return _NO_SIGNALS


def engine_tool_format(engine) -> tuple[Optional[str], Optional[bool]]:
    """``(tool_format, reasoning)`` of the loaded *engine*'s model, read from its
    chat template: the format is one of ``TOOL_FORMATS``, json when
    the template names none or cannot be read; reasoning is the template's
    tri-state reasoning signal. ``(None, None)`` when no model is loaded. Reads
    the model file's header (kept per file), so it runs off the event loop."""
    if engine is None:
        return None, None
    model_path = getattr(engine, "model_path", None)
    if not isinstance(model_path, str) or not model_path:
        return TOOL_FORMAT_JSON, None
    try:
        _tool_use, reasoning, tool_format = path_template_signals(Path(model_path))
    except (OSError, ValueError) as e:
        from localm.debuglog import logger
        logger.debug("tool format: the chat template of %s could not be read (%s: %s); "
                     "json is reported", model_path, type(e).__name__, e)
        return TOOL_FORMAT_JSON, None
    return tool_format or TOOL_FORMAT_JSON, reasoning


# The opening of a call in localm's own json format, which its grammar already
# takes; never reported as a model's own opener.
_JSON_CALL_OPENER = "<tool_call>"
# Words in a special token's text that make it the end, the result or a part
# of a call rather than its opening.
_NOT_AN_OPENER = ("/", "end", "response", "result", "argument", "sep", "output")


def _marker_words(text: str) -> str:
    return text.lower().replace("▁", "_")


def _is_call_opener(token: str) -> bool:
    """Whether the special token *token* reads as the opening of a tool call:
    it names a tool call and is not a closing, result or argument marker. A
    token spelled ``<X|>`` closes what ``<|X>`` opens."""
    words = _marker_words(token)
    if "tool_call" not in words or any(w in words for w in _NOT_AN_OPENER):
        return False
    if token.startswith("<") and not token.startswith("<|") and token.endswith("|>"):
        return False
    return token != _JSON_CALL_OPENER


def _closers_of(opener: str) -> tuple[str, ...]:
    """The spellings that close what *opener* opens, by the conventions special
    tokens follow: ``<|X>`` and ``<X|>``, ``[X]`` and ``[/X]``, ``<X>`` and
    ``</X>``, a ``begin`` and an ``end``."""
    out = []
    if opener.startswith("<|") and opener.endswith(">") and not opener.endswith("|>"):
        out.append("<" + opener[2:-1] + "|>")
    if opener.startswith("[") and opener.endswith("]"):
        out.append("[/" + opener[1:])
    if opener.startswith("<") and not opener.startswith("<|") and opener.endswith(">"):
        out.append("</" + opener[1:])
    if "begin" in opener:
        out.append(opener.replace("begin", "end"))
    return tuple(out)


def chat_template_call_markers(template: Optional[str],
                               special_tokens) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(openers, closers)``: the model's own tool-call openings and their
    closings, each a special token of *special_tokens* (the texts of the
    model's special tokens) that its chat *template* writes. An opening names a
    tool call (``tool_call`` in its text, a ``▁`` read as ``_``) and is no
    closing, result or argument marker; localm's own ``<tool_call>`` is left
    out. A closing is the special token that mirrors an opening (``<|X>`` and
    ``<X|>``, ``[X]`` and ``[/X]``, ``<X>`` and ``</X>``, ``begin`` and
    ``end``). ``((), ())`` when either input is missing. Sorted, so one model
    answers the same way every time."""
    if not template or not special_tokens:
        return (), ()
    written = [t for t in special_tokens if isinstance(t, str) and t and t in template]
    openers = sorted(t for t in written if _is_call_opener(t))
    closers = sorted({c for o in openers for c in _closers_of(o) if c in written})
    return tuple(openers), tuple(closers)


def _names_a_tool_call(text: str) -> bool:
    return "tool_call" in _marker_words(text)


def _hf_dir_special_tokens(model_dir: Path) -> Optional[frozenset]:
    """The texts of the special tokens a HuggingFace model directory's
    ``tokenizer_config.json`` declares (``added_tokens_decoder`` entries marked
    special), or None when there is none to read."""
    path = model_dir / "tokenizer_config.json"
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError, RecursionError) as e:
        logger.debug("special tokens read failed for %s (%s): %s",
                     path, type(e).__name__, e)
        return None
    added = data.get("added_tokens_decoder") if isinstance(data, dict) else None
    if not isinstance(added, dict):
        return None
    return frozenset(v["content"] for v in added.values()
                     if isinstance(v, dict) and v.get("special") is True
                     and isinstance(v.get("content"), str))


_call_markers: dict[tuple[str, int, int], tuple[tuple[str, ...], tuple[str, ...]]] = {}


def path_call_markers(path: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(openers, closers)`` of the model at *path*
    (:func:`chat_template_call_markers`): a GGUF file's template and the
    special tokens of its vocabulary, or a HuggingFace directory's template and
    the special tokens its ``tokenizer_config.json`` declares. ``((), ())``
    when either cannot be read. Kept per GGUF file, size and modification time.

    Does disk I/O (a bounded header read), so a caller on an event loop runs it
    in an executor. Raises OSError or ValueError from the filesystem checks of
    *path*."""
    if path.is_dir():
        return chat_template_call_markers(_hf_dir_chat_template(path),
                                          _hf_dir_special_tokens(path))
    if not (path.suffix.lower() == ".gguf" and path.is_file()):
        return (), ()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    kept = _call_markers.get(key)
    if kept is not None:
        return kept
    from .gguf import gguf_special_tokens
    meta = _gguf_capability_probe(path)
    specials = gguf_special_tokens(path, _names_a_tool_call)
    markers = chat_template_call_markers(meta.get("chat_template"), specials)
    if meta.get("complete") and specials is not None:
        if len(_call_markers) > 512:
            _call_markers.clear()
        _call_markers[key] = markers
    return markers


def _template_signals(name: str, reg: Optional[dict], what: str) -> _Signals:
    """``(tool_use, reasoning, tool_format)`` read from the chat template in the
    model's own file or HuggingFace directory; ``(None, None, None)`` when there
    is none to read."""
    entry = _entry_for(name, reg)
    epath = None if entry is None else _registry._entry_path(entry)
    if epath is None:
        return _NO_SIGNALS
    try:
        return path_template_signals(Path(epath))
    except (OSError, ValueError) as e:
        logger.debug("%s capability probe failed for %r (%s): %s",
                     what, name, type(e).__name__, e)
    return _NO_SIGNALS


def model_reasoning_capability(name: str, *,
                               reg: Optional[dict] = None) -> Optional[bool]:
    """Whether ONE registered model reasons before it answers - a TRI-STATE.

    ``True``  its chat template carries a reasoning construct (a thinking
              switch, a ``<think>`` block, a reasoning field or the harmony
              analysis channel).
    ``False`` its template was read and carries none.
    ``None``  nobody could read a template: the entry is missing or malformed,
              the file is neither a GGUF nor a HuggingFace directory, or it
              declares no template.

    The answer comes from the model's own template, the same source as
    ``model_tool_use_capability``, never from the model's name. The name-marker
    heuristic in ``inference.model_family`` stays what it is, a prompt-tuning
    hint for the coder and the chat ``<think>`` nudge, and is not a capability."""
    return _template_signals(name, reg, REASONING)[1]


def model_tool_format(name: str, *, reg: Optional[dict] = None) -> Optional[str]:
    """The tool-call dialect ONE registered model's chat template teaches: one of
    ``TOOL_FORMATS``, or ``None`` when no template could be read or the template
    renders no tool calls (see ``chat_template_tool_format``). Read from the same
    template as ``model_reasoning_capability``, never from the model's name."""
    return _template_signals(name, reg, TOOL_FORMAT)[2]


def model_call_markers(name: str, *, reg: Optional[dict] = None
                       ) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(openers, closers)`` of ONE registered model (:func:`path_call_markers`),
    ``((), ())`` when its file cannot be read."""
    entry = _entry_for(name, reg)
    epath = None if entry is None else _registry._entry_path(entry)
    if epath is None:
        return (), ()
    try:
        return path_call_markers(Path(epath))
    except (OSError, ValueError) as e:
        logger.debug("call markers probe failed for %r (%s): %s",
                     name, type(e).__name__, e)
    return (), ()


def model_capability(name: str, capability: str, *, reg: Optional[dict] = None,
                     dir_cache: Optional[dict] = None) -> Optional[bool]:
    """One BOOLEAN capability of one registered model, as a tri-state.

    *capability* is one of ``BOOLEAN_CAPABILITIES``. An unrecognised name raises
    ValueError rather than answering None, which would be indistinguishable from
    a real "not inspected" and would let a typo silently mean "no model
    qualifies" forever.

    Does disk I/O, so callers on an event loop must run it in an executor."""
    if capability == VISION:
        return _registry.model_vision_capability(name, reg=reg,
                                                 dir_cache=dir_cache)
    if capability == AUDIO:
        return _registry.model_audio_capability(name, reg=reg,
                                                dir_cache=dir_cache)
    if capability == TOOL_USE:
        return model_tool_use_capability(name, reg=reg)
    if capability == REASONING:
        return model_reasoning_capability(name, reg=reg)
    raise ValueError(f"unknown capability {capability!r}; "
                     f"expected one of {BOOLEAN_CAPABILITIES}")


def model_capabilities(name: str, *, reg: Optional[dict] = None,
                       dir_cache: Optional[dict] = None) -> dict:
    """Every capability of one registered model, as
    ``{"vision": ..., "audio_input": ..., "tool_use": ..., "reasoning": ...,
    "context_length": ..., "tool_format": ...}``.

    Each value keeps its own tri-state; a key is always present, so a caller
    reads ``None`` explicitly rather than inferring it from a missing key.
    A ``tool_use`` the entry does not carry is read from the model file."""
    reg = _registry._mm.load_registry() if reg is None else reg
    out = {c: model_capability(name, c, reg=reg, dir_cache=dir_cache)
           for c in BOOLEAN_CAPABILITIES}
    if out[TOOL_USE] is None:
        out[TOOL_USE] = _template_signals(name, reg, TOOL_USE)[0]
    out[CONTEXT_LENGTH] = model_context_length(name, reg=reg)
    return {**out, TOOL_FORMAT: model_tool_format(name, reg=reg)}


def models_with_capability(capability: str, *, reg: Optional[dict] = None,
                           dir_cache: Optional[dict] = None) -> list[str]:
    """Registered model names CONFIRMED to have *capability*, sorted.

    POSITIVE MEMBERSHIP ONLY, exactly like ``vision_capable_models``: a name is
    listed only when its capability probe returned ``True``. Absence means "not
    confirmed to have it" and must never be read as "confirmed to lack it" -
    ``model_capability`` is what tells those apart.

    That is the right set for ROUTING, which needs somewhere it can send a
    request and must not send one to a model nobody has inspected. It is the
    wrong set for a badge, which has to show unknown as unknown.

    The registry is loaded ONCE and threaded into every per-name call, and one
    directory listing is shared across models in the same folder."""
    reg = _registry._mm.load_registry() if reg is None else reg
    if not isinstance(reg, dict):
        return []
    dir_cache = {} if dir_cache is None else dir_cache
    return sorted(n for n in reg
                  if model_capability(n, capability, reg=reg,
                                      dir_cache=dir_cache) is True)


def models_with_context_at_least(tokens: int, *,
                                 reg: Optional[dict] = None) -> list[str]:
    """Registered model names whose CONFIRMED trained context window is at least
    *tokens*, sorted by that window descending so the roomiest comes first.

    Positive membership only, on the same reasoning as
    ``models_with_capability``: a model whose window is unknown is not listed,
    because routing a request to it would be a guess that it fits."""
    reg = _registry._mm.load_registry() if reg is None else reg
    if not isinstance(reg, dict):
        return []
    sized = []
    for n in reg:
        ctx = model_context_length(n, reg=reg)
        if ctx is not None and ctx >= tokens:
            sized.append((ctx, n))
    return [n for _, n in sorted(sized, key=lambda t: (-t[0], t[1]))]
