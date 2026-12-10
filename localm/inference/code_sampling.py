# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repeat penalty of a coding request on localm's API and of the coder.

A request that sets no ``repeat_penalty`` and is a coding request is sampled
with the ``coding_repeat_penalty`` setting (``coding_repeat_penalty()``, 1.0 by
default) in place of the general ``repeat_penalty`` setting, which every other
request keeps. A coding request is one that carries tool definitions (with a
``tool_choice`` other than ``"none"``), or one answered by a model whose name
marks it as a code model (``is_code_model``). A value the client sends is
always used as sent."""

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
                           tools: bool) -> Optional[float]:
    """The ``repeat_penalty`` a request is generated with, or None for the
    general ``repeat_penalty`` setting. *requested* is the client's value and is
    returned as sent when not None. Otherwise ``coding_repeat_penalty()`` when
    the request is a coding request (*tools*, the request carries tool
    definitions that may be called; or *engine*'s model is a code model,
    ``is_code_model``); None in every other case."""
    if requested is not None:
        return requested
    if not tools and not is_code_model(engine_model_id(engine)):
        return None
    value = coding_repeat_penalty()
    from localm.debuglog import logger
    logger.debug("repeat_penalty %s for a coding request (%s)", value,
                 "it carries tools" if tools
                 else f"code model {getattr(engine, 'display_name', '')!r}")
    return value


def coding_default_source(requested: Optional[float],
                          applied: Optional[float]) -> Optional[str]:
    """``"coding default"`` when ``request_repeat_penalty`` gave *applied* for a
    request that sent no repeat penalty (*requested* None), else None, for
    ``Engine.chat_stream``'s ``repeat_penalty_source``."""
    return "coding default" if requested is None and applied is not None else None
