# SPDX-License-Identifier: AGPL-3.0-or-later
"""The repeat penalty of a coding request on localm's API.

A request that sets no ``repeat_penalty`` and is a coding request is sampled
with ``CODE_REPEAT_PENALTY`` (no penalty) in place of the configured chat
default, while that setting is still at its shipped value. A coding request is
one that carries tool definitions (with a ``tool_choice`` other than
``"none"``), or one answered by a model whose name marks it as a code model
(``is_code_model``). A value the client sends is always used as sent, and a
repeat penalty the user set in the settings applies to every request."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

# The repeat_penalty of a coding request: no penalty.
CODE_REPEAT_PENALTY = 1.0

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


def request_repeat_penalty(requested: Optional[float], engine, *,
                           tools: bool) -> Optional[float]:
    """The ``repeat_penalty`` a request is generated with, or None for the
    configured default. *requested* is the client's value and is returned as
    sent when not None. Otherwise ``CODE_REPEAT_PENALTY`` when the request is a
    coding request (*tools*, the request carries tool definitions that may be
    called; or *engine*'s model is a code model, ``is_code_model``) and the
    configured ``repeat_penalty`` is the shipped default; None in every other
    case, and when the configuration cannot be read in time on the server's
    event loop (``ConfigReadSlow``)."""
    if requested is not None:
        return requested
    model_id = engine_model_id(engine)
    if not tools and not is_code_model(model_id):
        return None
    from localm.config import DEFAULT_CONFIG, ConfigReadSlow, load_config
    from localm.debuglog import logger
    try:
        configured = load_config().get("repeat_penalty")
    except ConfigReadSlow as exc:
        logger.debug("repeat_penalty: config.json could not be read in time (%s); "
                     "the configured repeat_penalty applies", exc)
        return None
    if configured != DEFAULT_CONFIG["repeat_penalty"]:
        return None
    logger.debug("repeat_penalty %s for a coding request (%s)", CODE_REPEAT_PENALTY,
                 "it carries tools" if tools else f"code model {model_id!r}")
    return CODE_REPEAT_PENALTY


def coding_default_source(requested: Optional[float],
                          applied: Optional[float]) -> Optional[str]:
    """``"coding default"`` when ``request_repeat_penalty`` gave *applied* for a
    request that sent no repeat penalty (*requested* None), else None, for
    ``Engine.chat_stream``'s ``repeat_penalty_source``."""
    return "coding default" if requested is None and applied is not None else None
