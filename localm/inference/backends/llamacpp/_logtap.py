"""llama.cpp log tap: one ``llama_log_set`` callback that writes every line to
stderr, as llama.cpp's own default callback does, and records the
``<device> compute buffer size = N MiB`` lines a context creation logs.

Callers bracket a context creation with :func:`mark` and :func:`compute_since`.
A lazy-grammar trace message, which carries generated text, reaches stderr as
the same line without it. When the debug log may keep that text, the whole
message follows in the same write, every line marked as chat content.

The line wording is a contract with the pinned runtime: see
:func:`parse_compute_line` and ``scripts/check_llama_log_contract.py``.
"""
from __future__ import annotations

import ctypes
import os
import re
import threading
from typing import Optional

# "sched_reserve:      ROCm0 compute buffer size =  1693.09 MiB". The device
# name is alphanumeric/underscore, so the pattern cannot backtrack across the
# text. The destructor's "compute buffer size is N MiB, matches expectation"
# has no "=" and does not match.
_COMPUTE_RE = re.compile(r"([A-Za-z0-9_]+) compute buffer size\s*=\s*([\d.]+)\s*MiB")

# A lazy-grammar trace message that carries generated text; group 1 is the part
# that holds none.
_TRACE_RE = re.compile(
    rb"Grammar (still awaiting trigger after token -?\d+|triggered on token \d+"
    rb"|triggered on regex)(?: \(`|: ')")

_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

_lock = threading.Lock()
_installed_lib: object = None
_callback = None
_events: list[tuple[str, int]] = []
_EVENTS_KEPT = 64
_counter = [0]
_listeners: list = []


def add_listener(fn) -> None:
    """Call *fn(text: str)* with every line the tap receives, on the thread
    that logs it, until :func:`remove_listener`. An exception from *fn* is
    logged at DEBUG and does not stop the line."""
    with _lock:
        _listeners.append(fn)


def remove_listener(fn) -> None:
    """Stop calling *fn*; nothing when it is not listening."""
    with _lock:
        if fn in _listeners:
            _listeners.remove(fn)


def installed() -> bool:
    """True when the tap receives the loaded runtime's log."""
    return _installed_lib is not None


def parse_compute_line(text: str) -> list[tuple[str, int]]:
    """``[(device, bytes), ...]`` for every compute-buffer line in *text*; an
    empty list when none matches."""
    out = []
    for m in _COMPUTE_RE.finditer(text):
        out.append((m.group(1), int(float(m.group(2)) * 1024 * 1024)))
    return out


def is_host_device(name: str) -> bool:
    """True for a host-memory buffer name (``CPU``, ``CPU_*``, ``*_Host``)."""
    return name == "CPU" or name.startswith("CPU_") or name.endswith("_Host")


def _without_generated_text(text: bytes) -> bytes:
    """What reaches stderr for the message *text*: itself, or for a trace
    message the line without the generated text, followed by the message's
    lines marked as chat content when the debug log may keep them."""
    trace = _TRACE_RE.match(text)
    if trace is None:
        return text
    out = b"Grammar " + trace[1] + b"\n"
    from localm._log_digest import CONTENT_LINE_PREFIX
    from localm.debuglog import native_content_allowed
    if native_content_allowed():
        out += "".join(f"{CONTENT_LINE_PREFIX}{line}\n"
                       for line in text.decode("utf-8", "replace").splitlines()).encode()
    return out


def record(text: bytes) -> None:
    """Record the compute-buffer lines of *text* (what the callback does
    after it writes the text to stderr)."""
    found = parse_compute_line(text.decode("utf-8", "replace"))
    with _lock:
        _events.extend(found)
        del _events[:-_EVENTS_KEPT]
        _counter[0] += len(found)


def _on_log(level: int, text: Optional[bytes], user_data) -> None:
    """The log callback. Never raises."""
    try:
        if not text:
            return
        try:
            os.write(2, _without_generated_text(text))
        except OSError:
            pass
        record(text)
        with _lock:
            listeners = list(_listeners)
        if listeners:
            line = text.decode("utf-8", "replace")
            for fn in listeners:
                try:
                    fn(line)
                except Exception as exc:
                    from localm.debuglog import logger
                    logger.debug("llama.cpp log tap: a listener failed (%s: %s)",
                                 type(exc).__name__, exc)
    except Exception as exc:
        from localm.debuglog import logger
        logger.debug("llama.cpp log tap: a line was not recorded (%s)", type(exc).__name__)


def install() -> bool:
    """Route the loaded runtime's log through the tap; True when installed (or
    already for that library). False when the runtime cannot be loaded (the
    load that follows raises the loader's own error) or does not export
    ``llama_log_set``."""
    global _installed_lib, _callback
    from . import _api as api
    with _lock:
        try:
            lib = api.load_lib()
        except (RuntimeError, OSError):
            return False
        if _installed_lib is not None and _installed_lib is lib:
            return True
        fn = getattr(lib, "llama_log_set", None)
        if fn is None:
            return False
        fn.restype = None
        fn.argtypes = [_LOG_CALLBACK, ctypes.c_void_p]
        _callback = _LOG_CALLBACK(_on_log)
        fn(_callback, None)
        _installed_lib = lib
        return True


def mark() -> int:
    """A position in the record of compute-buffer lines."""
    with _lock:
        return _counter[0]


def compute_since(position: int) -> Optional[int]:
    """The summed bytes of the device (not host) compute-buffer lines logged
    since *position*; None when none was logged (the tap is not installed, or
    the runtime's wording changed)."""
    with _lock:
        new = _counter[0] - position
        if new <= 0:
            return None
        recent = _events[-min(new, len(_events)):]
    total = sum(b for name, b in recent if not is_host_device(name))
    return total if total > 0 else None


def lines_since(position: int) -> list[tuple[str, int]]:
    """Every ``(device, bytes)`` compute-buffer line logged since *position*,
    host devices included, oldest first (at most the last 64)."""
    with _lock:
        new = _counter[0] - position
        if new <= 0:
            return []
        return list(_events[-min(new, len(_events)):])
