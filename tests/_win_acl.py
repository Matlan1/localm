# SPDX-License-Identifier: AGPL-3.0-or-later
"""The account a Windows ACL check expects: the user of this process's token,
from :func:`localm.storekit.current_user_sid`, never the USERNAME variable."""

from __future__ import annotations


def token_user_name() -> str:
    """The account name (without the domain) of the process token's user, as
    ``icacls`` prints it before ``:(F)``. Windows only; raises OSError when the
    SID cannot be read or looked up."""
    import ctypes
    from ctypes import wintypes

    from localm.storekit import current_user_sid

    sid_text = current_user_sid()
    if not sid_text:
        raise OSError("the process token's user SID could not be read")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.ConvertStringSidToSidW.argtypes = [
        wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.LookupAccountSidW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_void_p, wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(ctypes.c_int)]
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    psid = ctypes.c_void_p()
    if not advapi32.ConvertStringSidToSidW(sid_text, ctypes.byref(psid)):
        raise OSError(ctypes.get_last_error(), "ConvertStringSidToSidW failed")
    try:
        name = ctypes.create_unicode_buffer(256)
        domain = ctypes.create_unicode_buffer(256)
        n, d, use = wintypes.DWORD(256), wintypes.DWORD(256), ctypes.c_int()
        if not advapi32.LookupAccountSidW(None, psid, name, ctypes.byref(n), domain,
                                          ctypes.byref(d), ctypes.byref(use)):
            raise OSError(ctypes.get_last_error(), "LookupAccountSidW failed")
        return name.value
    finally:
        kernel32.LocalFree(psid)


def aces(path) -> list:
    """The access entries ``icacls`` lists for *path*, each as
    ``DOMAIN\\name:(flags)``. Windows only."""
    import subprocess

    out = subprocess.run(["icacls", str(path)], capture_output=True, check=False,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    import ctypes

    k32 = ctypes.windll.kernel32
    oem = f"cp{k32.GetConsoleOutputCP() or k32.GetOEMCP()}"
    text = out.stdout.decode(oem, "replace").replace(str(path), "")
    return [ln.strip() for ln in text.splitlines()
            if ln.strip() and ":" in ln and "processed" not in ln]


def only_token_user(path) -> bool:
    """True when *path* has at least one access entry and every entry names the
    process token's user. Windows only."""
    user = token_user_name().lower()
    entries = aces(path)
    return bool(entries) and all(
        e.split(":", 1)[0].rsplit("\\", 1)[-1].lower() == user for e in entries)
