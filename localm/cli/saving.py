# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm stop` while the app window of the server is still writing a file.

The server answers which files (`GET /v1/server/saving`) and cancels them
(`POST /v1/server/saving/cancel`).
"""

from __future__ import annotations

import sys
import time
from typing import Any, Callable, Optional

import click
from rich.markup import escape

from ..debuglog import logger
from ..loopback_http import local_request

#: Seconds between two looks while waiting for a save.
_POLL_S = 0.5


def _state(url: str, headers: dict, verify: Any) -> Optional[dict]:
    """The server's answer about files being saved; None when it cannot be
    asked."""
    import requests

    try:
        resp = local_request("GET", f"{url}/v1/server/saving", headers=headers,
                             timeout=5, verify=verify)
        if resp.status_code == 200:
            data = resp.json()
            return {"count": int(data.get("count") or 0),
                    "failed": int(data.get("failed") or 0),
                    "files": data.get("files")}
        logger.debug("stop: %s answered %s about files being saved", url, resp.status_code)
    except (requests.RequestException, ValueError, TypeError, AttributeError,
            RecursionError):
        logger.debug("stop: %s could not be asked about files being saved", url,
                     exc_info=True)
    return None


def _cancel(url: str, headers: dict, verify: Any) -> None:
    """Ask the server to cancel every file it is saving."""
    import requests

    try:
        local_request("POST", f"{url}/v1/server/saving/cancel", headers=headers,
                      timeout=10, verify=verify)
    except requests.RequestException:
        logger.debug("stop: %s could not be asked to cancel its saves", url,
                     exc_info=True)


def _sentence(state: dict) -> str:
    names = state.get("files") or []
    if state["count"] == 1:
        return f"{names[0] if names else 'A file'} is still being saved."
    if names:
        return f"{', '.join(names)} are still being saved."
    return f"{state['count']} files are still being saved."


def may_stop(url: str, headers: dict, verify: Any, timeout: Optional[float],
             default_timeout: float, console: Any,
             gone: Callable[[], bool]) -> bool:
    """Whether `localm stop` may go on to stop the server at *url*.

    Nothing being saved, or a server that cannot be asked at the first look:
    True at once. A look that fails during the wait is repeated; the wait ends
    for it only when *gone* says the server's process has ended. At a terminal
    the user chooses to wait,
    for as long as the save takes, or to quit anyway, which cancels the files.
    Without a terminal the save is waited for up to *timeout* seconds
    (*default_timeout* when None), then the files are cancelled. False, with the
    reason printed, when a save fails while waiting."""
    state = _state(url, headers, verify)
    if state is None or not state["count"]:
        return True
    failed_before = state["failed"]
    deadline = None
    if sys.stdin is not None and sys.stdin.isatty():
        choice = click.prompt(f"{_sentence(state)} Wait or quit anyway?",
                              type=click.Choice(["wait", "quit"]), default="wait")
        if choice == "quit":
            _cancel(url, headers, verify)
            return True
    else:
        console.print(f"[dim]{escape(_sentence(state))} Waiting for it.[/dim]")
        deadline = time.monotonic() + (default_timeout if timeout is None else timeout)
    while True:
        time.sleep(_POLL_S)
        look = _state(url, headers, verify)
        if look is None:
            if gone():
                return True
        else:
            state = look
            if state["failed"] > failed_before:
                console.print("[red]A file could not be saved, so localm keeps running.[/red]")
                return False
            if not state["count"]:
                return True
        if deadline is not None and time.monotonic() >= deadline:
            console.print(f"[yellow]{escape(_sentence(state))} Stopping anyway.[/yellow]")
            _cancel(url, headers, verify)
            return True
