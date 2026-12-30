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

import contextlib
import threading
import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, Optional

from localm import livefeed
from localm.debuglog import logger
from localm.inference.backends.base import CustomCodeRefusedError, ModelRefusedError
from localm.inference.backends.llamacpp._loader import runtime_failure_kind, vc_runtime_line


@dataclass(frozen=True)
class Notice:
    """One failed or refused load: the model, a ``code`` naming the reason
    ("custom_code", "damaged", "unreadable", "files_missing", "unsupported",
    "reconvert", "needs_conversion", "newer_runtime", "runtime_missing", "runtime_broken", "no_memory",
    "crash", "again" for a load that is being made once more (:func:`loading_again`), "start_gone" for a :class:`StartModelGone`, "refused"
    for any other refusal or "load_failed" for any other failure), the full ``reason`` text, the short technical ``detail`` shown with
    the reason ("" for none), the ``fix`` the GUI offers (``{"kind":
    "setting", "key": ...}`` or None), when it happened (``at``, epoch seconds) and the
    ``fingerprint`` the load was made under. ``stale`` is set by :func:`snapshot` on a
    notice whose fingerprint no longer matches. ``kind`` is "chat" for a model the
    sidebar can switch to, "embedder" for the configured embedding model (recorded under its
    spec), "reranker" for a reranker or named embedding model loaded for one request
    (recorded under its file name), "start" for the model of the ``start_model`` setting.
    ``problem`` is its start_model.start_problem ("" for every other kind). ``momentary`` marks a notice whose cause depends on
    the moment (free VRAM, a probe without an answer, a runtime error): it is forgotten
    when any model loads."""

    model: str
    code: str
    reason: str
    fix: Optional[dict]
    at: float
    fingerprint: str
    stale: bool = False
    kind: str = "chat"
    momentary: bool = False
    detail: str = ""
    problem: str = ""

    def as_dict(self) -> dict:
        out = asdict(self)
        out.pop("fingerprint")
        return out


class StartModelGone(FileNotFoundError):
    """The model set to load at the start is gone, or is not one chat can load.
    *problem* is its start_model.start_problem."""

    notice_code = "start_gone"

    def __init__(self, model: str, problem: str) -> None:
        from localm.model_manager.start_model import set_at_start
        self.notice_problem = problem
        super().__init__(set_at_start(model, problem) + " LocaLM starts without a model. "
                         "You can choose another one in Settings > Model > Model at start.")


_LOCK = threading.Lock()
_NOTICES: dict[str, Notice] = {}
# What :func:`loading_again` stands in place of, by model.
_SET_ASIDE: dict[str, Notice] = {}


def classify(exc: BaseException) -> tuple[str, Optional[dict]]:
    """``(code, fix)`` for *exc*: its ``notice_code`` (a custom-code refusal also
    names the setting that allows it), else "runtime_missing" or "runtime_broken"
    for a runtime error text of ``load_lib``, else "no_memory" for an out of memory
    error, else "load_failed"."""
    if isinstance(exc, CustomCodeRefusedError):
        return exc.code, {"kind": "setting", "key": exc.setting}
    code = getattr(exc, "notice_code", None)
    if code:
        return code, None
    text = str(exc)
    kind = runtime_failure_kind(text)
    if kind:
        return f"runtime_{kind}", None
    if "out of memory" in text.lower():
        return "no_memory", None
    return "load_failed", None


_SCOPE = threading.local()


@contextlib.contextmanager
def routed_scope(routed: bool):
    """Within the block, on this thread, a failed load is not kept as a notice when
    *routed* (capability routing chose the model, not the person). Other threads are
    not affected."""
    before = getattr(_SCOPE, "routed", False)
    _SCOPE.routed = bool(routed)
    try:
        yield
    finally:
        _SCOPE.routed = before


def routed_now() -> bool:
    """True inside a :func:`routed_scope` of *routed* on this thread."""
    return bool(getattr(_SCOPE, "routed", False))


def record(model: str, exc: BaseException, *, fingerprint: str, kind: str = "chat",
           momentary: Optional[bool] = None) -> Notice:
    """Keep *exc* as the failed load of *model*, replacing an earlier notice for it,
    and wake the live feed so an open GUI shows it at once. *momentary* defaults to
    True for a failure that is not a model refusal."""
    code, fix = classify(exc)
    if momentary is None:
        momentary = not isinstance(exc, (ModelRefusedError, FileNotFoundError))
    notice = Notice(model=model, code=code, reason=str(exc), fix=fix, at=time.time(),
                    fingerprint=fingerprint, kind=kind, momentary=momentary,
                    detail=str(getattr(exc, "notice_detail", "") or "")
                    or (vc_runtime_line(str(exc)) if code == "runtime_broken" else ""),
                    problem=str(getattr(exc, "notice_problem", "") or ""))
    with _LOCK:
        _SET_ASIDE.pop(model, None)
        _NOTICES[model] = notice
    livefeed.kick("load notice")
    return notice


def record_now(model: str, exc: BaseException, *, kind: str = "chat",
               momentary: Optional[bool] = None) -> Notice:
    """:func:`record` for a load that is not an ``Engine`` load (the embedder, the
    reranker, a refusal ``switch_engine`` decides): the fingerprint is taken now."""
    from localm.inference.routing_latch import load_fingerprint
    return record(model, exc, fingerprint=load_fingerprint(model), kind=kind,
                  momentary=momentary)


def loading_again(model: str, text: str, *, fingerprint: str) -> None:
    """Keep *text*, that *model* is being loaded once more, until that load ends, and wake the live feed."""
    with _LOCK:
        earlier = _NOTICES.get(model)
        if earlier is None:
            _SET_ASIDE.pop(model, None)
        elif earlier.code != "again":
            _SET_ASIDE[model] = earlier
        _NOTICES[model] = Notice(model=model, code="again", reason=text, fix=None, at=time.time(),
                                 fingerprint=fingerprint, momentary=True)
    livefeed.kick("load notice")


def loading_again_ended(model: str) -> None:
    """Forget the notice of :func:`loading_again`, when *model* has it; an earlier failure of the
    model that it stood in place of is shown again."""
    with _LOCK:
        earlier = _SET_ASIDE.pop(model, None)
        notice = _NOTICES.get(model)
        if notice is None or notice.code != "again":
            return
        del _NOTICES[model]
        if earlier is not None:
            _NOTICES[model] = earlier
    livefeed.kick("load notice cleared")


def clear(model: str) -> bool:
    """Forget the notice of *model*. Returns True, and wakes the live feed, when there
    was one."""
    with _LOCK:
        _SET_ASIDE.pop(model, None)
        had = _NOTICES.pop(model, None) is not None
    if had:
        livefeed.kick("load notice cleared")
    return had


def loaded(model: str) -> None:
    """A load of *model* succeeded: forget its notice and every momentary notice."""
    with _LOCK:
        _SET_ASIDE.pop(model, None)
        gone = [m for m, n in _NOTICES.items() if m == model or n.momentary]
        for m in gone:
            del _NOTICES[m]
    if gone:
        livefeed.kick("load notice cleared")


def models() -> list[str]:
    """The model name of every notice held."""
    with _LOCK:
        return list(_NOTICES)


def has_any() -> bool:
    """True when at least one notice is held (it may be stale until ``snapshot``)."""
    with _LOCK:
        return bool(_NOTICES)


def reset() -> None:
    """Forget every notice."""
    with _LOCK:
        _NOTICES.clear()
        _SET_ASIDE.clear()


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
