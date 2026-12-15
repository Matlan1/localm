# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model loads that failed or were refused, kept for the GUI.

``Engine.load`` and ``Engine.preflight`` record here, so a failure reaches the GUI
whichever path started the load (the launcher's background preload, a sidebar
switch, ``/v1/models/load``, a request that names an unloaded model). A notice
lives in memory only and is never written to disk. It stops applying when the
model loads, or when the load settings or the model's files changed since it
was recorded (the fingerprint of ``routing_latch.load_fingerprint``): a notice
that names a ``fix`` is then kept and marked ``stale`` so the person who applied
the fix can still retry from the card; any other notice is dropped.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, Optional

from localm.debuglog import logger
from localm.inference.backends.base import CustomCodeRefusedError, ModelRefusedError


@dataclass(frozen=True)
class Notice:
    """One failed or refused load: the model, a ``code`` ("custom_code", "refused" or
    "load_failed"), the full ``reason`` text, the ``fix`` the GUI offers (``{"kind":
    "setting", "key": ...}`` or None), when it happened (``at``, epoch seconds) and the
    ``fingerprint`` the load was made under. ``stale`` is set by :func:`snapshot` on a
    notice whose fingerprint no longer matches."""

    model: str
    code: str
    reason: str
    fix: Optional[dict]
    at: float
    fingerprint: str
    stale: bool = False

    def as_dict(self) -> dict:
        out = asdict(self)
        out.pop("fingerprint")
        return out


_LOCK = threading.Lock()
_NOTICES: dict[str, Notice] = {}


def classify(exc: BaseException) -> tuple[str, Optional[dict]]:
    """``(code, fix)`` for *exc*: a custom-code refusal names the setting that
    allows it, any other model refusal is "refused", anything else "load_failed"."""
    if isinstance(exc, CustomCodeRefusedError):
        return exc.code, {"kind": "setting", "key": exc.setting}
    if isinstance(exc, ModelRefusedError):
        return "refused", None
    return "load_failed", None


def record(model: str, exc: BaseException, *, fingerprint: str) -> Notice:
    """Keep *exc* as the failed load of *model*, replacing an earlier notice for it."""
    code, fix = classify(exc)
    notice = Notice(model=model, code=code, reason=str(exc), fix=fix, at=time.time(),
                    fingerprint=fingerprint)
    with _LOCK:
        _NOTICES[model] = notice
    return notice


def record_now(model: str, exc: BaseException) -> Notice:
    """:func:`record` for a load that is not an ``Engine`` load (the embedder, the
    reranker): the fingerprint is taken now."""
    from localm.inference.routing_latch import load_fingerprint
    return record(model, exc, fingerprint=load_fingerprint(model))


def clear(model: str) -> None:
    """Forget the notice of *model*, if any."""
    with _LOCK:
        _NOTICES.pop(model, None)


def has_any() -> bool:
    """True when at least one notice is held (it may be stale until ``snapshot``)."""
    with _LOCK:
        return bool(_NOTICES)


def reset() -> None:
    """Forget every notice."""
    with _LOCK:
        _NOTICES.clear()


def snapshot(fingerprint_of: Callable[[str], str]) -> list[Notice]:
    """The notices to show, newest first. A notice whose model now has a different
    ``fingerprint_of(model)`` than the one it was recorded under is returned with
    ``stale`` set when it names a ``fix``, and dropped and forgotten when it does not."""
    with _LOCK:
        held = list(_NOTICES.values())
    shown, dropped = [], []
    for notice in held:
        try:
            changed = fingerprint_of(notice.model) != notice.fingerprint
        except Exception as exc:
            logger.debug("load notice for %s kept, its fingerprint could not be read: %s",
                         notice.model, exc)
            changed = False
        if not changed:
            shown.append(notice)
        elif notice.fix is not None:
            shown.append(replace(notice, stale=True))
        else:
            dropped.append(notice)
    if dropped:
        with _LOCK:
            for notice in dropped:
                if _NOTICES.get(notice.model) is notice:
                    del _NOTICES[notice.model]
    return sorted(shown, key=lambda n: n.at, reverse=True)
