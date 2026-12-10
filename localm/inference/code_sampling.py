# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repeat penalty of a coding request on localm's API and of the coder.

A request that sets no ``repeat_penalty`` and is a coding request is sampled
with the ``coding_repeat_penalty`` setting (``coding_repeat_penalty()``, 1.0 by
default) in place of the general ``repeat_penalty`` setting, which every other
request keeps. A coding request is one that carries tool definitions (with a
``tool_choice`` other than ``"none"``), one answered by a model whose name
marks it as a code model (``is_code_model``), or one the client marked with the
``X-Localm-Coding`` header (``header_marks_coding``). A value the client sends is
always used as sent. A client whose requests carry neither tools nor a code
model's name can mark them with the ``X-Localm-Coding`` header."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


# Code model family names in a lower-cased model name: "coder" except in
# "decoder", "encoder" and "transcoder", the named code families (opencoder
# among them), and "code" standing between separators.
_CODE_MODEL_RE = re.compile(
    r"(?<!de)(?<!en)(?<!trans)coder|opencoder|codellama|code-llama|codestral"
    r"|devstral|codegemma|codeqwen|codegeex|codeshell|mellum|[-_]code(?:[-_.]|$)")


# A client that edits code through a general model and sends neither tools nor a
# repeat_penalty (Aider's edit formats, Continue chat or edit, Cline) adds this
# header (value 1, true, yes or on) to mark its requests as coding requests.
CODING_HEADER = "X-Localm-Coding"
_TRUE_HEADER_VALUES = frozenset({"1", "true", "yes", "on"})


def header_marks_coding(headers) -> bool:
    """True when *headers* (a mapping with case-insensitive ``get``) carry
    ``CODING_HEADER`` with a true value."""
    value = headers.get(CODING_HEADER) if headers is not None else None
    return str(value or "").strip().lower() in _TRUE_HEADER_VALUES


def is_code_model(model_id: str) -> bool:
    """True when *model_id* names a code model family (``_CODE_MODEL_RE``).
    *model_id* may be a bare name or a name followed by a space and more text
    (its source, its file name); a renamed model is matched by its first name
    as well (``model_family.family_text``)."""
    from localm.inference.model_family import family_text
    text = f"{family_text(model_id)} {model_id or ''}".lower()
    return _CODE_MODEL_RE.search(text) is not None


def engine_model_id(engine) -> str:
    """The text a code model is recognised by for *engine*: its display name
    followed by the file or folder name of its weights, when it has one."""
    name = str(getattr(engine, "display_name", "") or "")
    path = getattr(engine, "model_path", None)
    if isinstance(path, (str, Path)) and str(path):
        return f"{name} {Path(path).name}"
    return name


def coding_repeat_penalty() -> float:
    """The ``coding_repeat_penalty`` setting. Its shipped default when
    config.json cannot be read in time on the server's event loop
    (``ConfigReadSlow``, logged at DEBUG) or the stored value is not a finite
    number of 0 or more (logged at WARNING)."""
    import math

    from localm.config import DEFAULT_CONFIG, ConfigReadSlow, load_config
    from localm.debuglog import logger
    default = DEFAULT_CONFIG["coding_repeat_penalty"]
    try:
        value = load_config().get("coding_repeat_penalty", default)
    except ConfigReadSlow as exc:
        logger.debug("coding_repeat_penalty: config.json could not be read in time "
                     "(%s); the default %s applies", exc, default)
        return default
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        logger.warning("coding_repeat_penalty %r in config.json is not a number of 0 "
                       "or more; the default %s applies", value, default)
        return default
    return float(value)


def request_repeat_penalty(requested: Optional[float], engine, *,
                           tools: bool, coding_header: bool = False) -> Optional[float]:
    """The ``repeat_penalty`` a request is generated with, or None for the
    general ``repeat_penalty`` setting. *requested* is the client's value and is
    returned as sent when not None. Otherwise ``coding_repeat_penalty()`` when
    the request is a coding request (*tools*, the request carries tool
    definitions that may be called; *coding_header*, the client marked the
    request as coding with ``CODING_HEADER`` (``header_marks_coding``); or
    *engine*'s model is a code model, ``is_code_model``); None in every other
    case."""
    if requested is not None:
        return requested
    if not tools and not coding_header and not is_code_model(engine_model_id(engine)):
        return None
    value = coding_repeat_penalty()
    from localm.debuglog import logger
    why = ("it carries tools" if tools
           else f"it sent the {CODING_HEADER} header" if coding_header
           else f"code model {getattr(engine, 'display_name', '')!r}")
    logger.debug("repeat_penalty %s for a coding request (%s)", value, why)
    return value


def coding_default_source(requested: Optional[float],
                          applied: Optional[float]) -> Optional[str]:
    """``"coding default"`` when ``request_repeat_penalty`` gave *applied* for a
    request that sent no repeat penalty (*requested* None), else None, for
    ``Engine.chat_stream``'s ``repeat_penalty_source``."""
    return "coding default" if requested is None and applied is not None else None
