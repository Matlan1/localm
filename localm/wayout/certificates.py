# SPDX-License-Identifier: AGPL-3.0-or-later
"""The certificate authorities this computer trusts that Python does not find by itself.

``ssl.create_default_context`` reads the certificate store of Windows, and on Linux one
folder that some distributions leave empty. The settings of a Mac's keychain it does not
read at all.
"""

from __future__ import annotations

import ssl
import sys
from typing import Any

from localm.debuglog import logger

#: Where Linux distributions keep the list of trusted authorities as one file.
_LINUX_LISTS = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
                "/etc/ssl/ca-bundle.pem")
_USER, _ADMIN = 0, 1
_TRUSTED, _DENY = (1, 2), 3
_INT, _UTF8 = 9, 0x08000100


def add_trusted_here(context: ssl.SSLContext) -> ssl.SSLContext:
    """*context* with the authorities a person or an administrator set this computer to
    trust for websites. What cannot be read is logged and left out."""
    try:
        if sys.platform == "darwin":
            for der in _mac_trusted():
                context.load_verify_locations(cadata=der)
        elif sys.platform != "win32":
            for path in _LINUX_LISTS:
                try:
                    context.load_verify_locations(cafile=path)
                    break
                except FileNotFoundError:
                    continue
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("The certificates this computer trusts could not be read (%s: %s).",
                       type(exc).__name__, exc)
    return context


def _security() -> Any:
    import ctypes as c
    import types
    mac, p = types.SimpleNamespace(), c.c_void_p
    root = "/System/Library/Frameworks/"
    core = c.CDLL(root + "CoreFoundation.framework/CoreFoundation")
    security = c.CDLL(root + "Security.framework/Security")
    for lib, name, result, *arguments in (
            (core, "CFRelease", None, p), (core, "CFArrayGetCount", c.c_long, p),
            (core, "CFArrayGetValueAtIndex", p, p, c.c_long), (core, "CFDictionaryGetValue", p, p, p),
            (core, "CFNumberGetValue", c.c_bool, p, c.c_int, p), (core, "CFEqual", c.c_bool, p, p),
            (core, "CFStringCreateWithCString", p, p, c.c_char_p, c.c_uint32),
            (core, "CFDataGetLength", c.c_long, p), (core, "CFDataGetBytePtr", p, p),
            (security, "SecTrustSettingsCopyCertificates", c.c_int32, c.c_int, c.POINTER(p)),
            (security, "SecTrustSettingsCopyTrustSettings", c.c_int32, p, c.c_int, c.POINTER(p)),
            (security, "SecPolicyCopyProperties", p, p), (security, "SecCertificateCopyData", p, p)):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
        setattr(mac, name, function)
    mac.oid, mac.websites = (p.in_dll(security, name) for name in ("kSecPolicyOid", "kSecPolicyAppleSSL"))
    mac.result, mac.policy = (mac.CFStringCreateWithCString(None, name, _UTF8) for name in (
        b"kSecTrustSettingsResult", b"kSecTrustSettingsPolicy"))
    return mac


def _verdict(mac: Any, settings: Any) -> int:
    """What *settings*, the trust settings of one certificate, say about websites: a value
    of ``_TRUSTED``, ``_DENY``, or 0 for nothing. An empty list means trusted."""
    import ctypes as c
    count = mac.CFArrayGetCount(settings)
    verdict = 0 if count else 1
    for index in range(count):
        entry = mac.CFArrayGetValueAtIndex(settings, index)
        policy = mac.CFDictionaryGetValue(entry, mac.policy)
        if policy:
            properties = mac.SecPolicyCopyProperties(policy)
            named = mac.CFDictionaryGetValue(properties, mac.oid) if properties else None
            websites = bool(named and mac.CFEqual(named, mac.websites))
            if properties:
                mac.CFRelease(properties)
            if not websites:
                continue
        number, value = mac.CFDictionaryGetValue(entry, mac.result), c.c_int(1)
        if number:
            mac.CFNumberGetValue(number, _INT, c.byref(value))
        if value.value == _DENY:
            return _DENY
        if value.value in _TRUSTED:
            verdict = value.value
    return verdict


def _mac_trusted() -> list:
    """The certificates, DER, that the person or an administrator set to be trusted for
    websites and nobody set to be denied."""
    import ctypes as c
    mac = _security()
    trusted: dict = {}
    for domain in (_ADMIN, _USER):
        listed = c.c_void_p()
        if mac.SecTrustSettingsCopyCertificates(domain, c.byref(listed)) or not listed:
            continue                           # no certificate has settings there
        for index in range(mac.CFArrayGetCount(listed)):
            certificate = mac.CFArrayGetValueAtIndex(listed, index)
            settings = c.c_void_p()
            if mac.SecTrustSettingsCopyTrustSettings(certificate, domain, c.byref(settings)):
                continue
            verdict = _verdict(mac, settings) if settings else 1
            if settings:
                mac.CFRelease(settings)
            data = mac.SecCertificateCopyData(certificate)
            if not data:
                continue
            der = c.string_at(mac.CFDataGetBytePtr(data), mac.CFDataGetLength(data))
            mac.CFRelease(data)
            trusted[der] = trusted.get(der, 0) if not verdict or trusted.get(der) == _DENY else verdict
        mac.CFRelease(listed)
    return [der for der, verdict in trusted.items() if verdict in _TRUSTED]
