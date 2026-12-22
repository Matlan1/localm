# SPDX-License-Identifier: AGPL-3.0-or-later
"""What Windows recorded about a crashed process: the faulting module and offset
from the Application log (event 1000 of "Application Error")."""

from __future__ import annotations

import calendar
import sys
import time
from typing import Optional

#: Places of the values in the event's data, the same with and without names.
_MODULE, _VERSION, _CODE, _OFFSET, _PID = 3, 4, 6, 7, 8

_NS = "{http://schemas.microsoft.com/win/2004/08/events/event}"


def parse_event(xml: str) -> Optional[dict]:
    """``{"pid", "at" (epoch seconds), "module" (file name), "version", "code",
    "offset"}`` of an "Application Error" event, None when it is not one."""
    from xml.etree import ElementTree
    try:
        root = ElementTree.fromstring(xml)
        stamp = root.find(f"{_NS}System/{_NS}TimeCreated")
        data = [d.text or "" for d in root.iterfind(f"{_NS}EventData/{_NS}Data")]
        if stamp is None:
            return None
        at = calendar.timegm(time.strptime(stamp.attrib["SystemTime"][:19],
                                           "%Y-%m-%dT%H:%M:%S"))
        return {"pid": int(data[_PID], 16), "at": float(at),
                "module": data[_MODULE].replace("\\", "/").rsplit("/", 1)[-1],
                "version": data[_VERSION], "code": f"0x{int(data[_CODE], 16):08x}",
                "offset": f"{int(data[_OFFSET], 16):#x}"}
    except (ElementTree.ParseError, KeyError, IndexError, ValueError):
        return None


def _events(max_age_s: float, limit: int = 50) -> list:
    """The XML of the newest "Application Error" events, newest first. Raises
    OSError when the log cannot be read."""
    import ctypes
    from ctypes import wintypes
    api = ctypes.WinDLL("wevtapi", use_last_error=True)  # type: ignore[attr-defined]
    handle = wintypes.HANDLE
    api.EvtQuery.restype = handle
    api.EvtQuery.argtypes = [handle, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD]
    api.EvtNext.argtypes = [handle, wintypes.DWORD, ctypes.POINTER(handle), wintypes.DWORD,
                            wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    api.EvtRender.argtypes = [handle, handle, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                              ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD)]
    api.EvtClose.argtypes = [handle]
    query = ("*[System[Provider[@Name='Application Error'] and (EventID=1000) and "
             f"TimeCreated[timediff(@SystemTime) <= {int(max_age_s * 1000)}]]]")
    # EvtQueryChannelPath | EvtQueryReverseDirection
    results = api.EvtQuery(None, "Application", query, 0x1 | 0x200)
    if not results:
        raise OSError(f"error {ctypes.get_last_error()}")  # type: ignore[attr-defined]
    out: list = []
    try:
        event, got = handle(), wintypes.DWORD()
        while len(out) < limit and api.EvtNext(results, 1, ctypes.byref(event), 1000, 0,
                                               ctypes.byref(got)):
            try:
                used, count = wintypes.DWORD(), wintypes.DWORD()
                api.EvtRender(None, event, 1, 0, None, ctypes.byref(used), ctypes.byref(count))
                buf = ctypes.create_string_buffer(used.value + 2)
                if api.EvtRender(None, event, 1, used.value, buf, ctypes.byref(used),
                                 ctypes.byref(count)):
                    out.append(buf.raw[:used.value].decode("utf-16-le", "replace").rstrip("\0"))
            finally:
                api.EvtClose(event)
    finally:
        api.EvtClose(results)
    return out


def faulting_module(pid: int, since: float, *, wait_s: float = 3.0) -> tuple:
    """``(event, "")`` for the crash of process *pid* that Windows recorded after
    epoch second *since* (see ``parse_event``), waiting up to *wait_s* for it to
    be written; ``(None, reason)`` when there is none or the log cannot be read,
    ``(None, "")`` off Windows. Never raises."""
    if sys.platform != "win32":
        return None, ""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            for xml in _events(max(60.0, time.time() - since + 60.0)):
                event = parse_event(xml)
                if event and event["pid"] == pid and event["at"] >= since - 5:
                    return event, ""
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("bugreport: the Windows event log could not be read", exc_info=True)
            return None, f"the Windows event log could not be read ({type(e).__name__})"
        if time.monotonic() >= deadline:
            return None, "Windows has not recorded the faulting module"
        time.sleep(0.5)
