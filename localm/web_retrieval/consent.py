# SPDX-License-Identifier: AGPL-3.0-or-later
"""The first-time choice of web search services, for a surface that asks in
plain text (the coder). The chat window builds its own from
``GET /api/web/services``."""

from __future__ import annotations

from typing import Optional

from localm import netpolicy

from .providers import chosen_services
from .services import NO_ACCOUNT, WIKIPEDIA

#: What "allow" switches on, in order.
ALL_NO_ACCOUNT = (*NO_ACCOUNT, WIKIPEDIA)

#: What a person reads before they choose.
OFFER_LINES = (
    "Your search words leave this computer and go to Parallel. If it does not "
    "answer: Keenable, Exa or You.com, last Wikipedia.",
    "These companies keep your search words and may use them to train AI. Keenable is for "
    "personal use only. To leave one out: localm config "
    "web_search_services parallel,exa,you,wikipedia",
    "Your choice is kept, also for scheduled jobs and connected apps. Change it "
    "any time in Settings.",
)


def choice_needed(config: Optional[dict] = None) -> bool:
    """True when a search would ask a search service only after a choice: no
    SearXNG address is set and no choice of services was made."""
    cfg = config if config is not None else netpolicy._config()
    return not cfg.get("net_search_url") and not chosen_services(cfg)


def keep_choice(*, wikipedia_only: bool = False) -> None:
    """Save the choice: every service that needs no account, unless a choice
    was saved meanwhile, or Wikipedia alone, which replaces any other choice.
    Raises ``storekit.ConfigUnreadable`` when the config cannot be read."""
    from localm.config import update_config

    def put(cfg: dict) -> None:
        if wikipedia_only:
            cfg["web_search_services"] = [WIKIPEDIA]
        elif choice_needed(cfg):
            cfg["web_search_services"] = list(ALL_NO_ACCOUNT)
    update_config(put)
