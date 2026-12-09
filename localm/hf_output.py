# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm's own wording for what the Hugging Face Hub server tells a download.

huggingface_hub logs each ``X-HF-Warning`` response header once per topic as a
WARNING on its ``huggingface_hub.utils._http`` logger, whose handler prints the
bare message on stderr. :func:`use_localm_hub_notices` puts a filter on that
logger: the warning about a download without a token becomes
:data:`TOKEN_NOTE`, and any other server warning is printed with a
``Hugging Face:`` prefix. Every Hugging Face download path calls it before it
downloads.
"""

from __future__ import annotations

import logging
import threading

HUB_HTTP_LOGGER = "huggingface_hub.utils._http"
_SERVER_WARNING_FUNC = "_warn_on_warning_headers"

TOKEN_NOTE = (
    "Downloading from Hugging Face without a token. That works; a free Hugging Face "
    "token gives faster downloads and higher rate limits. Add one in Settings > Models "
    "> Hugging Face API token, or with:  localm config hf_token <token>")

_LOCK = threading.Lock()


def _is_token_warning(message: str) -> bool:
    lowered = message.lower()
    return "unauthenticated" in lowered or "hf_token" in lowered


class _HubNoticeFilter(logging.Filter):
    """Rewrites the server warnings huggingface_hub logs; passes every other
    record unchanged. Never drops a record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.funcName != _SERVER_WARNING_FUNC:
            return True
        message = record.getMessage()
        if _is_token_warning(message):
            record.msg, record.args = TOKEN_NOTE, ()
        else:
            record.msg, record.args = "Hugging Face: %s", (message,)
        return True


def use_localm_hub_notices() -> None:
    """Install the filter on huggingface_hub's HTTP logger, once per process.
    Imports nothing from huggingface_hub and never raises."""
    log = logging.getLogger(HUB_HTTP_LOGGER)
    with _LOCK:
        if not any(isinstance(f, _HubNoticeFilter) for f in log.filters):
            log.addFilter(_HubNoticeFilter())
