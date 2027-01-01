# SPDX-License-Identifier: AGPL-3.0-or-later
"""The proxy settings of the system, and what its proxy script answers for an address.

Windows: WinHTTP. macOS: CFNetwork. Linux: libproxy (GNOME, KDE). All three through
ctypes; the system fetches and evaluates the script. A script gets the scheme and the
host, never the path of an address.
"""

from __future__ import annotations

import fnmatch
import functools
import itertools
import queue
import re
import sys
import threading
import time
from dataclasses import replace
from typing import Any, Hashable, Optional

from localm.debuglog import logger
from localm.wayout.routes import DIRECT, Way, WayUnknown, own_address, parse_proxy

#: The longest wait for a proxy script.
LIMIT_S = 10.0


#: How long a script that could not be used is not asked again on the same network.
SCRIPT_AGAIN_S = 120.0


class ScriptOut(WayUnknown):
    """The proxy script gave no answer at all: it cannot be reached, or it is broken.
    *everywhere* is True when that cannot depend on the address it was asked about."""

    everywhere = False


def shown(script: str) -> str:
    """The address of a script without a name, a password or a query in it."""
    return re.sub(r"[?#].*", "", re.sub(r"(?<=//)[^/@]*@", "", script))


def script_silent(address: str, how: str = "") -> ScriptOut:
    """The fault of the script at *address*; *how* says what is wrong, "" that it cannot be
    reached."""
    return ScriptOut(f"The proxy script {shown(address)} that is set on this computer "
                     f"{how or 'cannot be reached'}.")


#: The address a script is asked about to learn whether it fails for every address.
_ANY_ADDRESS = "https://github.com/"


#: (script, own address) -> (until when it is not asked again, what was wrong with it)
_out: dict = {}


def _ask_script(script: str, ask, url: str) -> list:
    """What ``ask(url)``, the call that evaluates *script*, returns. A script that fails for
    every address raises ScriptOut, for ``SCRIPT_AGAIN_S`` on this network without asking,
    and is logged once. One that fails for *url* alone raises WayUnknown."""
    key = (script, own_address())
    until, fault = _out.get(key, (0.0, None))
    if fault is not None and until > time.monotonic():
        raise ScriptOut(str(fault))
    try:
        found = ask(url)
    except ScriptOut as exc:
        if not exc.everywhere and _answers(ask):
            raise WayUnknown(f"The proxy script {shown(script)} that is set on this computer gives no "
                             f"answer for {url}.") from exc
        if fault is None:
            logger.info("way out: %s Until it can be used LocaLM takes the fixed proxy of this "
                        "computer, or goes out directly without one.", exc)
        _out[key] = (time.monotonic() + SCRIPT_AGAIN_S, exc)
        raise
    _out.pop(key, None)
    return found


def _answers(ask) -> bool:
    try:
        ask(_ANY_ADDRESS)
        return True
    except ScriptOut:
        return False


def _url_for(scheme: str, host: str, port: int) -> str:
    name = f"[{host}]" if ":" in host else host
    usual = {"http": 80, "https": 443}.get(scheme)
    return f"{scheme}://{name}{'' if port == usual else f':{port}'}/"


def _within_limit(call, script: str):
    """What *call* returns, run in a thread of its own; ScriptOut when that takes longer
    than two questions to a script may."""
    answer: queue.Queue = queue.Queue()

    def run():
        try:
            answer.put((call(), None))
        except Exception as exc:                               # noqa: BLE001
            answer.put((None, exc))

    threading.Thread(target=run, name="proxy-script", daemon=True).start()
    try:
        found, failed = answer.get(timeout=2 * LIMIT_S + 2)
    except queue.Empty:
        raise script_silent(script) from None
    if failed is not None:
        raise failed
    return found


# --------------------------------------------------------------------------- #
#  Windows                                                                    #
# --------------------------------------------------------------------------- #

def bypassed(host: str, port: int, scheme: str, entries: str) -> bool:
    """True when *entries*, the exceptions of the Windows settings, name *host*:
    ``<local>`` (a name without a dot), a pattern with ``*``, each also with a scheme in
    front or a port behind."""
    host = host.lower()
    for entry in re.split(r"[;\s]+", entries.lower()):
        if not entry:
            continue
        if entry == "<local>":
            if "." not in host and ":" not in host:
                return True
            continue
        wanted, _, rest = entry.rpartition("://")
        if wanted and wanted != scheme:
            continue
        with_port = re.fullmatch(r"(\[[0-9a-f:.]+\]|[^:]+):(\d{1,5})", rest)
        if with_port:
            if int(with_port.group(2)) != port:
                continue
            rest = with_port.group(1)
        if fnmatch.fnmatchcase(host, rest.strip("[]")):
            return True
    return False


def fixed_proxy(text: str, scheme: str) -> Optional[Way]:
    """The proxy the Windows settings name for *scheme*: ``host:port`` for all of them, or
    ``http=host:port;https=host:port;socks=host:port``."""
    named = dict(part.split("=", 1) for part in re.split(r"[;\s]+", text.strip()) if "=" in part)
    if not named:
        return parse_proxy(re.split(r"[;\s]+", text.strip())[0], "system")
    if named.get(scheme):
        return parse_proxy(named[scheme], "system")
    if named.get("socks"):
        value = named["socks"]
        return parse_proxy(value if "://" in value else f"socks4://{value}", "system")
    return None


_loading = threading.Lock()


def _winhttp() -> Any:
    """winhttp.dll with its types. One for the whole process, as its callback has to live as
    long as WinHTTP may use it."""
    with _loading:
        return _load_winhttp()


@functools.lru_cache(maxsize=1)
def _load_winhttp() -> Any:
    if sys.platform != "win32":
        raise OSError("this computer does not run Windows")
    import ctypes as c
    from ctypes import wintypes as w

    class Settings(c.Structure):
        _fields_ = [("detect", w.BOOL), ("script", c.c_void_p), ("proxy", c.c_void_p),
                    ("bypass", c.c_void_p)]

    class Options(c.Structure):
        _fields_ = [("flags", w.DWORD), ("detect", w.DWORD), ("script", w.LPCWSTR),
                    ("reserved", c.c_void_p), ("reserved2", w.DWORD), ("logon", w.BOOL)]

    class Entry(c.Structure):
        _fields_ = [("proxy", w.BOOL), ("bypass", w.BOOL), ("scheme", c.c_int),
                    ("name", w.LPWSTR), ("port", w.WORD)]

    class Result(c.Structure):
        _fields_ = [("count", w.DWORD), ("entries", c.POINTER(Entry))]

    lib = c.WinDLL("winhttp", use_last_error=True)
    lib.Settings, lib.Options, lib.Result = Settings, Options, Result
    lib.Callback = c.WINFUNCTYPE(None, c.c_void_p, c.c_void_p, w.DWORD, c.c_void_p, w.DWORD)
    lib.WinHttpGetIEProxyConfigForCurrentUser.argtypes = [c.POINTER(Settings)]
    lib.WinHttpDetectAutoProxyConfigUrl.argtypes = [w.DWORD, c.POINTER(c.c_void_p)]
    lib.WinHttpOpen.restype = c.c_void_p
    lib.WinHttpOpen.argtypes = [w.LPCWSTR, w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD]
    lib.WinHttpSetTimeouts.argtypes = [c.c_void_p] + [c.c_int] * 4
    lib.WinHttpSetStatusCallback.restype = c.c_void_p
    lib.WinHttpSetStatusCallback.argtypes = [c.c_void_p, lib.Callback, w.DWORD, c.c_void_p]
    lib.WinHttpCreateProxyResolver.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    lib.WinHttpGetProxyForUrlEx.argtypes = [c.c_void_p, w.LPCWSTR, c.POINTER(Options), c.c_void_p]
    lib.WinHttpGetProxyResult.argtypes = [c.c_void_p, c.POINTER(Result)]
    lib.WinHttpFreeProxyResult.argtypes = [c.POINTER(Result)]
    lib.WinHttpFreeProxyResult.restype = None
    lib.WinHttpCloseHandle.argtypes = [c.c_void_p]

    def answered(_handle, question, status, info, _length):
        asked = _questions.get(question)
        if asked is None:
            return
        if status == _ERROR:
            asked[1].append(c.cast(info, c.POINTER(c.c_size_t * 2)).contents[1] & 0xFFFFFFFF)
        asked[0].set()

    lib.answered = lib.Callback(answered)
    return lib


#: The running questions to a script: number -> (event that it is done, codes of errors).
#: WinHTTP calls back with the number, also after nobody waits any more.
_questions: dict = {}
_numbers = itertools.count(1)


def _global_free(pointer: Any) -> None:
    if sys.platform == "win32":
        import ctypes as c
        free = c.WinDLL("kernel32").GlobalFree
        free.argtypes, free.restype = [c.c_void_p], c.c_void_p
        free(pointer)


def _windows_settings() -> Optional[tuple]:
    if sys.platform != "win32":
        raise OSError("this computer does not run Windows")
    import ctypes as c
    lib = _winhttp()
    found = lib.Settings()
    if not lib.WinHttpGetIEProxyConfigForCurrentUser(c.byref(found)):
        return None

    def text(pointer):
        if not pointer:
            return ""
        try:
            return c.wstring_at(pointer)
        finally:
            _global_free(pointer)

    script, proxy, bypass = (text(p) for p in (found.script, found.proxy, found.bypass))
    return ("windows", script, proxy, bypass) if script or proxy else None


_ERROR, _DONE = 0x00200000, 0x01000000
_ASYNC, _NO_PROXY, _SCRIPT = 0x10000000, 1, 2
_NOT_FETCHED = 12167
#: What WinHTTP says of a script it fetched and cannot use.
_BROKEN = {87: "is empty", 12166: "is broken", 12176: "is a web page and no script", 12177: "is broken"}
#: Where to look for a script on the network: DHCP and DNS.
_DETECT_BOTH = 3
_PENDING = 997
#: WinHTTP's number for the scheme of a proxy -> its kind and usual port.
_SCHEMES = {1: ("http", 80), 2: ("https", 443), 4: ("socks4", 1080)}


def _windows_script(name: str, url: str) -> list:
    """The ways the script at the address *name* gives for *url*."""
    import ctypes as c
    lib = _winhttp()
    done, failed = threading.Event(), []
    number = next(_numbers)
    session = lib.WinHttpOpen("LocaLM", _NO_PROXY, None, None, _ASYNC)
    if not session:
        raise script_silent(name)
    resolver = c.c_void_p()
    _questions[number] = (done, failed)
    try:
        lib.WinHttpSetTimeouts(session, *[int(LIMIT_S * 1000)] * 4)
        lib.WinHttpSetStatusCallback(session, lib.answered, _ERROR | _DONE, None)
        if lib.WinHttpCreateProxyResolver(session, c.byref(resolver)):
            raise script_silent(name)
        options = lib.Options(_SCRIPT, 0, name, None, 0, False)
        code = lib.WinHttpGetProxyForUrlEx(resolver, url, c.byref(options), number)
        if code not in (0, _PENDING) or not done.wait(LIMIT_S) or failed:
            fault = script_silent(name, _BROKEN.get(failed[0], "") if failed else "")
            fault.everywhere = failed[:1] == [_NOT_FETCHED]
            raise fault
        result = lib.Result()
        if lib.WinHttpGetProxyResult(resolver, c.byref(result)):
            raise script_silent(name)
        try:
            found = []
            for entry in result.entries[:result.count]:
                if entry.proxy and entry.name and entry.scheme in _SCHEMES:
                    kind, usual = _SCHEMES[entry.scheme]
                    found.append(Way(kind, entry.name, entry.port or usual, source="script"))
                elif not entry.proxy:
                    found.append(DIRECT)
            return found
        finally:
            lib.WinHttpFreeProxyResult(c.byref(result))
    finally:
        _questions.pop(number, None)
        if resolver:
            lib.WinHttpCloseHandle(resolver)
        lib.WinHttpCloseHandle(session)


def _windows_ways(settings: tuple, scheme: str, host: str, port: int) -> list:
    _, script, proxy, bypass = settings
    note = ""
    if script:
        try:
            return _usable(_ask_script(script, lambda url: _windows_script(script, url),
                                       _url_for(scheme, host, port)), script)
        except ScriptOut as exc:
            note = str(exc)
    if bypassed(host, port, scheme, bypass):
        return [DIRECT]
    way = fixed_proxy(proxy, scheme)
    return [way or replace(DIRECT, note=note)]


def _windows_network_script() -> str:
    """The address of the proxy script the network offers, "" when there is none."""
    import ctypes as c
    lib, found = _winhttp(), c.c_void_p()
    if not lib.WinHttpDetectAutoProxyConfigUrl(_DETECT_BOTH, c.byref(found)) or not found:
        return ""
    try:
        return c.wstring_at(found)
    finally:
        _global_free(found)


def _usable(found: list, script: str) -> list:
    """*found*, the answer of *script*; WayUnknown when nothing in it can be used."""
    if not found:
        raise WayUnknown(f"The proxy script {shown(script)} names a way for this address that this "
                         "computer does not hand on to LocaLM, for example a SOCKS5 proxy.")
    return found


# --------------------------------------------------------------------------- #
#  macOS                                                                      #
# --------------------------------------------------------------------------- #

_UTF8 = 0x08000100
#: What CFNetwork says when the address of a script answered, but not with one it can run.
_PAC_FAULT = 308
_CF_INT = 9


@functools.lru_cache(maxsize=1)
def _cfnetwork() -> Any:
    import ctypes as c
    import types
    mac = types.SimpleNamespace()
    p = c.c_void_p
    root = "/System/Library/Frameworks/"
    core = c.CDLL(root + "CoreFoundation.framework/CoreFoundation")
    net = c.CDLL(root + "CFNetwork.framework/CFNetwork")

    class Context(c.Structure):
        _fields_ = [("version", c.c_long), ("info", p), ("retain", p), ("release", p), ("describe", p)]

    mac.Context, mac.Callback = Context, c.CFUNCTYPE(None, p, p, p)
    for lib, name, result, *arguments in (
            (core, "CFStringCreateWithCString", p, p, c.c_char_p, c.c_uint32),
            (core, "CFStringGetCString", c.c_bool, p, c.c_char_p, c.c_long, c.c_uint32),
            (core, "CFURLCreateWithString", p, p, p, p), (core, "CFURLGetString", p, p),
            (core, "CFNumberGetValue", c.c_bool, p, c.c_int, p), (core, "CFRelease", None, p),
            (core, "CFArrayGetCount", c.c_long, p), (core, "CFArrayGetValueAtIndex", p, p, c.c_long),
            (core, "CFDictionaryGetValue", p, p, p), (core, "CFRunLoopGetCurrent", p),
            (core, "CFErrorGetCode", c.c_long, p),
            (core, "CFRunLoopAddSource", None, p, p, p), (core, "CFRunLoopStop", None, p),
            (core, "CFRunLoopRunInMode", c.c_int32, p, c.c_double, c.c_bool),
            (net, "CFNetworkCopySystemProxySettings", p),
            (net, "CFNetworkCopyProxiesForURL", p, p, p),
            (net, "CFNetworkExecuteProxyAutoConfigurationURL", p, p, p, mac.Callback,
             c.POINTER(Context))):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
        setattr(mac, name, function)
    mac.key = lambda name: p.in_dll(net, name).value
    return mac


def _mac_text(mac: Any, string) -> str:
    import ctypes as c
    if not string:
        return ""
    buffer = c.create_string_buffer(4096)
    return buffer.value.decode("utf-8", "replace") if mac.CFStringGetCString(
        string, buffer, 4096, _UTF8) else ""


_MAC_KINDS = {"kCFProxyTypeHTTP": "http", "kCFProxyTypeHTTPS": "http", "kCFProxyTypeSOCKS": "socks5"}


def _mac_entries(mac: Any, array) -> list:
    """``(type, host, port, script)`` of each entry of the CFArray *array*."""
    import ctypes as c
    entries = []
    for index in range(mac.CFArrayGetCount(array)):
        entry = mac.CFArrayGetValueAtIndex(array, index)
        kind = _mac_text(mac, mac.CFDictionaryGetValue(entry, mac.key("kCFProxyTypeKey")))
        number = mac.CFDictionaryGetValue(entry, mac.key("kCFProxyPortNumberKey"))
        port = c.c_int(0)
        if number:
            mac.CFNumberGetValue(number, _CF_INT, c.byref(port))
        script = (mac.CFDictionaryGetValue(entry, mac.key("kCFProxyAutoConfigurationURLKey"))
                  if kind == "kCFProxyTypeAutoConfigurationURL" else None)
        entries.append((kind, _mac_text(mac, mac.CFDictionaryGetValue(
            entry, mac.key("kCFProxyHostNameKey"))), port.value, script))
    return entries


_MAC_OTHERS = ("HTTPEnable", "HTTPSEnable", "SOCKSEnable")
#: Where a network offers its proxy script by name. macOS puts this address into its own
#: settings when it is set to look for a script on the network.
_ON_THE_NETWORK = "http://wpad/wpad.dat"


def _mac_detects() -> bool:
    import ctypes as c
    mac = _cfnetwork()
    settings = mac.CFNetworkCopySystemProxySettings()
    if not settings:
        return False

    def entry(name):
        key = mac.CFStringCreateWithCString(None, name.encode(), _UTF8)
        found = mac.CFDictionaryGetValue(settings, key)
        mac.CFRelease(key)
        return found

    def on(name):
        number, value = entry(name), c.c_int(0)
        if number:
            mac.CFNumberGetValue(number, _CF_INT, c.byref(value))
        return bool(value.value)

    try:
        script = _mac_text(mac, entry("ProxyAutoConfigURLString")) if on("ProxyAutoConfigEnable") else ""
        return (on("ProxyAutoDiscoveryEnable") and script in ("", _ON_THE_NETWORK)
                and not any(on(name) for name in _MAC_OTHERS))
    finally:
        mac.CFRelease(settings)


def _mac_ways(url: str, script_at: str = "") -> list:
    """The ways the settings give for *url*, or those of the script at *script_at*. For a
    script that the network may offer the settings give the direct way: see ``detects``."""
    import ctypes as c
    mac = _cfnetwork()
    owned, entries = [], []

    def own(reference):
        if reference:
            owned.append(reference)
        return reference

    def as_ways(entries, source):
        found = []
        for kind, host, port, _script in entries:
            if kind in _MAC_KINDS and host:
                found.append(Way(_MAC_KINDS[kind], host, port or 80, source=source))
            elif kind == "kCFProxyTypeNone":
                found.append(DIRECT)
        return found

    try:
        text = own(mac.CFStringCreateWithCString(None, url.encode(), _UTF8))
        address = own(mac.CFURLCreateWithString(None, text, None))
        if script_at:
            script = own(mac.CFURLCreateWithString(
                None, own(mac.CFStringCreateWithCString(None, script_at.encode(), _UTF8)), None))
        else:
            settings = own(mac.CFNetworkCopySystemProxySettings())
            listed = own(mac.CFNetworkCopyProxiesForURL(address, settings)) if address and settings else None
            if not listed:
                return [DIRECT]
            entries = _mac_entries(mac, listed)
            script = next((entry[3] for entry in entries if entry[3]), None)
            if script is None:
                found = as_ways(entries, "system")
                return [way for way in found if not way.direct] or [DIRECT]
        name = _mac_text(mac, mac.CFURLGetString(script))
        if name == _ON_THE_NETWORK and not script_at:
            return [DIRECT]
        fixed = [way for way in as_ways(entries, "system") if not way.direct]
        answers: list = []
        failed: list = []

        def called(_info, array, error):
            if error:
                failed.append(mac.CFErrorGetCode(error))
            answers.append(as_ways(_mac_entries(mac, array), "script") if array else None)
            mac.CFRunLoopStop(mac.CFRunLoopGetCurrent())

        keep, context = mac.Callback(called), mac.Context()

        def ask(about):
            del answers[:], failed[:]
            asked = own(mac.CFURLCreateWithString(
                None, own(mac.CFStringCreateWithCString(None, about.encode(), _UTF8)), None))
            source = own(mac.CFNetworkExecuteProxyAutoConfigurationURL(script, asked, keep, c.byref(context)))
            mode = own(mac.CFStringCreateWithCString(None, b"localm.proxy-script", _UTF8))
            if not source:
                raise script_silent(name)
            mac.CFRunLoopAddSource(mac.CFRunLoopGetCurrent(), source, mode)
            mac.CFRunLoopRunInMode(mode, LIMIT_S, False)
            if not answers or answers[0] is None:
                fault = script_silent(name, "gives no script that can be used" if _PAC_FAULT in failed else "")
                fault.everywhere = bool(failed) and _PAC_FAULT not in failed
                raise fault
            return answers[0]

        if script_at:
            return _usable(_ask_script(name, ask, url), name)
        try:
            return _usable(_ask_script(name, ask, url), name)
        except ScriptOut as exc:
            return fixed or [replace(DIRECT, note=str(exc))]
    finally:
        for reference in reversed(owned):
            mac.CFRelease(reference)


# --------------------------------------------------------------------------- #
#  Linux                                                                      #
# --------------------------------------------------------------------------- #

@functools.lru_cache(maxsize=1)
def _libproxy() -> Any:
    """``(library, factory)`` of libproxy, None where it is not installed."""
    import ctypes as c
    try:
        lib = c.CDLL("libproxy.so.1")
    except OSError:
        return None
    lib.px_proxy_factory_new.restype = c.c_void_p
    lib.px_proxy_factory_get_proxies.restype = c.POINTER(c.c_char_p)
    lib.px_proxy_factory_get_proxies.argtypes = [c.c_void_p, c.c_char_p]
    factory = lib.px_proxy_factory_new()
    return (lib, factory) if factory else None


_libproxy_lock = threading.Lock()


def _linux_ways(url: str) -> list:
    with _libproxy_lock:
        loaded = _libproxy()
        if loaded is None:
            return [DIRECT]
        lib, factory = loaded
        answer = lib.px_proxy_factory_get_proxies(factory, url.encode())
        texts, index = [], 0
        while answer and answer[index]:
            texts.append(answer[index].decode("utf-8", "replace"))
            index += 1
        if answer and hasattr(lib, "px_proxy_factory_free_proxies"):
            lib.px_proxy_factory_free_proxies.argtypes = [type(answer)]
            lib.px_proxy_factory_free_proxies.restype = None
            lib.px_proxy_factory_free_proxies(answer)
    found = [DIRECT if text.startswith("direct://") else parse_proxy(text, "system") for text in texts]
    return [way for way in found if way] or [DIRECT]


# --------------------------------------------------------------------------- #

def detects() -> bool:
    """True when the system is set to look for a proxy script on the network by itself and
    names no other proxy. A Linux desktop does that through libproxy already."""
    if sys.platform == "win32":
        import ctypes as c
        lib = _winhttp()
        found = lib.Settings()
        if not lib.WinHttpGetIEProxyConfigForCurrentUser(c.byref(found)):
            return False
        for pointer in (found.script, found.proxy, found.bypass):
            if pointer:
                _global_free(pointer)
        return bool(found.detect) and not (found.script or found.proxy)
    return sys.platform == "darwin" and _within_limit(_mac_detects, _ON_THE_NETWORK)


def detected_ways(scheme: str, host: str, port: int) -> list:
    """The ways a script found on the network gives for an address, each with the source
    ``detected``. Raises WayUnknown when the network offers none."""
    url = _url_for(scheme, host, port)
    if sys.platform == "win32":
        script = _within_limit(_windows_network_script, "of this network")
        if not script:
            raise script_silent("of this network", "is not there")
        found = _ask_script(script, lambda url: _windows_script(script, url), url)
    else:
        found = _within_limit(lambda: _mac_ways(url, _ON_THE_NETWORK), _ON_THE_NETWORK)
    return [way if way.direct else replace(way, source="detected") for way in found]


def settings() -> Optional[Hashable]:
    """What the system has set, as a value that changes with it; None when nothing is set
    that names a proxy. On macOS and Linux only the answer for an address tells."""
    if sys.platform == "win32":
        return _windows_settings()
    if sys.platform == "darwin":
        return ("macos",)
    return ("linux",) if _libproxy() is not None else None


def ways(found: Any, scheme: str, host: str, port: int) -> list:
    """The ways the *found* settings (:func:`settings`) give for an address. A script that
    gives no answer at all is passed by: the fixed proxy set beside it, else the direct way
    with a *note*. Raises WayUnknown when a script names a way that cannot be used."""
    if found[0] == "windows":
        return _windows_ways(found, scheme, host, port)
    url = _url_for(scheme, host, port)
    ask = _mac_ways if found[0] == "macos" else _linux_ways
    try:
        return _within_limit(lambda: ask(url), "of the settings")
    except ScriptOut as exc:
        return [replace(DIRECT, note=str(exc))]


#: (own address, until when it holds, the domain of this computer's full name)
_full_name: list = ["", 0.0, ""]


def _domain_of_the_name() -> str:
    """The domain of this computer's full name on the network it uses now; looking it up
    can ask a name server, so an answer holds for a minute on the same network."""
    import socket
    here, now = own_address(), time.monotonic()
    if _full_name[0] != here or _full_name[1] < now:
        _full_name[:] = [here, now + 60.0, socket.getfqdn().partition(".")[2]]
    return _full_name[2]


def own_domains() -> tuple:
    """The domains this computer belongs to now: its Windows domain, the domain of its full
    name and the DNS suffixes of its network. Lower case, without the leading dot."""
    import os
    found = [os.environ.get("USERDNSDOMAIN", ""), _domain_of_the_name()]
    found += _windows_domains() if sys.platform == "win32" else _resolver_domains()
    names = (name.strip().strip(".").lower() for name in found)
    return tuple(dict.fromkeys(n for n in names if "." in n and not n.endswith(".arpa")))


def _resolver_domains() -> list:
    """The domains the resolver of macOS or Linux completes a name with."""
    found: list = []
    try:
        with open("/etc/resolv.conf", encoding="utf-8", errors="replace") as text:
            for line in text:
                words = line.split()
                if words and words[0] in ("search", "domain"):
                    found += words[1:]
    except OSError:
        pass                                   # no such file: the other sources stand
    return found


def _windows_domains() -> list:
    if sys.platform != "win32":
        raise OSError("this computer does not run Windows")
    import winreg
    root = r"SYSTEM\CurrentControlSet\Services\Tcpip\Parameters"
    found = []

    def read(path, names):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                for name in names:
                    try:
                        found.extend(str(winreg.QueryValueEx(key, name)[0]).split(","))
                    except OSError:
                        pass                   # not set
        except OSError:
            pass                               # no such key

    read(root, ("Domain", "DhcpDomain", "SearchList"))
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root + r"\Interfaces") as cards:
            for index in range(winreg.QueryInfoKey(cards)[0]):
                read(root + "\\Interfaces\\" + winreg.EnumKey(cards, index), ("Domain", "DhcpDomain"))
    except OSError:
        pass                                   # no list of network cards
    return found
