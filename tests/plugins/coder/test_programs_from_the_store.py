"""Which programs of a ``WindowsApps`` folder on PATH the coder starts."""
import sys
from pathlib import Path

import pytest

from localm.plugins.coder import toolchains

WINDOWS = sys.platform == "win32"
_APPS = "C:\\Program Files\\WindowsApps\\"
PWSH = ("Microsoft.PowerShell_8wekyb3d8bbwe", "Microsoft.PowerShell_8wekyb3d8bbwe!App",
        _APPS + "Microsoft.PowerShell_7.7.1.0_x64__8wekyb3d8bbwe\\pwsh.exe", "0")
STAND_IN = ("Microsoft.DesktopAppInstaller_8wekyb3d8bbwe", "Microsoft.DesktopAppInstaller_8wekyb3d8bbwe!PythonRedirector",
            _APPS + "Microsoft.DesktopAppInstaller_1.30.320.0_x64__8wekyb3d8bbwe\\AppInstallerPythonRedirector.exe", "0")
WINGET = ("Microsoft.DesktopAppInstaller_8wekyb3d8bbwe", "Microsoft.DesktopAppInstaller_8wekyb3d8bbwe!winget",
          _APPS + "Microsoft.DesktopAppInstaller_1.30.320.0_x64__8wekyb3d8bbwe\\winget.exe", "0")


def _link_data(texts: tuple) -> bytes:
    body = (3).to_bytes(4, "little") + "".join(text + "\0" for text in texts).encode("utf-16-le")
    return (0x8000001B).to_bytes(4, "little") + len(body).to_bytes(2, "little") + bytes(2) + body


def _make_alias(path: Path, texts: tuple) -> None:
    """A real Windows app execution alias at *path*."""
    import ctypes
    from ctypes import wintypes
    path.write_bytes(b"")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                   wintypes.DWORD, wintypes.HANDLE]
    kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                       wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x40000000, 0, None, 3, 0x02200000, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    try:
        data, size = _link_data(texts), wintypes.DWORD()
        assert kernel.DeviceIoControl(handle, 0x000900A4, data, len(data), None, 0, ctypes.byref(size), None), ctypes.get_last_error()
    finally:
        kernel.CloseHandle(handle)


def test_the_texts_of_an_alias_are_read():
    assert toolchains._app_link(_link_data(PWSH)) == list(PWSH)
    assert toolchains._app_link((0xA0000003).to_bytes(4, "little") + bytes(40)) == []
    assert toolchains._app_link(b"") == []


@pytest.mark.skipif(not WINDOWS, reason="app execution aliases are a Windows thing")
def test_a_program_from_the_store_is_found_and_its_stand_in_is_not(tmp_path, monkeypatch):
    apps = tmp_path / "Microsoft" / "WindowsApps"
    apps.mkdir(parents=True)
    for name, texts in (("pwsh.exe", PWSH), ("python.exe", STAND_IN), ("python3.exe", STAND_IN), ("winget.exe", WINGET)):
        _make_alias(apps / name, texts)
    (apps / "node.exe").write_bytes(b"MZ")      # a program that lies there as a file
    monkeypatch.setenv("PATH", str(apps))
    monkeypatch.setenv("PATHEXT", ".EXE")
    found = {name: toolchains.find_tool(name, tmp_path / "project") for name in ("pwsh", "python", "python3", "winget", "node")}
    assert {name: path and Path(path).name.lower() for name, path in found.items()} == {
        "pwsh": "pwsh.exe", "python": None, "python3": None, "winget": "winget.exe", "node": "node.exe"}
    probed = []
    monkeypatch.setattr(toolchains, "probe_version", lambda language, path: probed.append(path) or "3.12.0")
    assert toolchains._path_pythons() == [] and not probed        # the stand-in is never run


@pytest.mark.skipif(not WINDOWS, reason="app execution aliases are a Windows thing")
def test_an_alias_that_cannot_be_read_is_left_out(tmp_path, monkeypatch):
    apps = tmp_path / "WindowsApps"
    apps.mkdir()
    (apps / "pwsh.exe").write_bytes(b"")

    def refused(path):
        raise OSError("refused")

    monkeypatch.setattr(toolchains, "_reparse_data", refused)
    assert toolchains._store_alias(str(apps / "pwsh.exe"))
    assert not toolchains._store_alias(str(tmp_path / "bin" / "pwsh.exe"))


def test_elsewhere_nothing_of_a_windows_apps_folder_is_taken(monkeypatch):
    monkeypatch.setattr(toolchains.sys, "platform", "linux")
    assert toolchains._store_alias("/mnt/c/Users/x/AppData/Local/Microsoft/WindowsApps/python.exe")


def test_a_version_probe_lets_no_python_install_manager_install(monkeypatch):
    monkeypatch.setenv("PYTHON_MANAGER_AUTOMATIC_INSTALL", "true")
    code, said = toolchains._run([sys.executable, "-c", "import os; print(os.environ['PYTHON_MANAGER_AUTOMATIC_INSTALL'])"])
    assert (code, said.split()) == (0, ["false"])
