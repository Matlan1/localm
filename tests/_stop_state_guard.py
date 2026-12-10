# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-wide stop state a test can leave behind: coder sessions still live in
this process (a stop then waits to distil their lessons) and a set
``localm.vram.MEDIA_CLOSING`` (media jobs then act as if localm were stopping).
Read without importing either module: a test that never loaded them left
nothing."""

from __future__ import annotations

import sys


def live_coder_sessions() -> dict:
    """``{(manager id, session id): description}`` for every coder session a
    ``SessionManager`` of this process still holds, collected or not."""
    sessions = sys.modules.get("localm.plugins.coder.sessions")
    if sessions is None:
        return {}
    with sessions._live_managers_lock:
        managers = list(sessions._live_managers)
    out = {}
    for m in managers:
        for s in m.snapshot():
            out[(id(m), s.id)] = (f"coder session {s.id} "
                                  f"(project {getattr(s, 'project', '?')})")
    return out


def media_closing() -> bool:
    """Whether ``localm.vram.MEDIA_CLOSING`` is set."""
    vram = sys.modules.get("localm.vram")
    return bool(vram is not None and vram.MEDIA_CLOSING.is_set())


def clear_media_closing() -> None:
    """Clear ``localm.vram.MEDIA_CLOSING``."""
    vram = sys.modules.get("localm.vram")
    if vram is not None:
        vram.MEDIA_CLOSING.clear()


def close_coder_sessions_except(keep: set) -> None:
    """Close every coder session of this process whose ``(manager id, session
    id)`` is not in *keep*, through its manager's ``remove``, which closes it
    before returning."""
    sessions = sys.modules.get("localm.plugins.coder.sessions")
    if sessions is None:
        return
    with sessions._live_managers_lock:
        managers = list(sessions._live_managers)
    for m in managers:
        for s in m.snapshot():
            if (id(m), s.id) not in keep:
                m.remove(s.id)
