# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Windows desktop shortcut of an install, made the same way for the setup window and
for ``setup.bat`` (``python -m localm.winshortcut launcher|gui --root <folder>``). No path
passes through a console's code page. Standard library only at import."""
from __future__ import annotations

import argparse
import base64
import os
import subprocess
import sys
from pathlib import Path

#: The Desktop folder, as a PowerShell expression.
DESKTOP = "[Environment]::GetFolderPath('Desktop')"
# Prints $p as base64 of its UTF-8 bytes, the same under every console code page.
_PRINT_P = "Write-Output ([Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($p)))"


class NotMade(RuntimeError):
    """The shortcut was not made; the message says why."""


def printed_text(stdout: str) -> str:
    """The text a PowerShell program printed with _PRINT_P, or "" when its last line
    is no such text."""
    lines = (stdout or "").strip().splitlines()
    try:
        return base64.b64decode(lines[-1].strip(), validate=True).decode("utf-8") if lines else ""
    except ValueError:
        return ""


def link_path() -> str:
    """Where :func:`make` writes the shortcut, or "" when that cannot be worked out."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"$p = {DESKTOP};{_PRINT_P}"],
                             capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    desktop = printed_text(out.stdout)
    return str(Path(desktop) / "LocaLM.lnk") if desktop else ""


def make(root: Path, kind: str) -> tuple:
    """Make the desktop shortcut of the install at *root*: *kind* "gui" opens the web
    GUI, "launcher" the launcher menu. An existing shortcut keeps its other settings.
    Returns ``(path, opens)``: the file written ("" when its place could not be read)
    and words for what it opens. Raises :class:`NotMade`, leaving an existing shortcut
    as it was."""
    from localm import selfcmd
    root = Path(root)
    exe = root / ".venv" / "localm-app" / "LocaLM.exe"
    if kind == "gui" and exe.exists():
        args = " ".join(selfcmd.argv("gui")[1:])
        target, opens = str(exe), "opens the GUI as LocaLM.exe"
    elif kind == "gui":
        target, args, opens = str(root / ".venv" / "Scripts" / "localm.exe"), "gui", "opens the GUI"
    else:
        target, args, opens = str(root / "localm-launcher.bat"), "", "opens the launcher"
    icon = root / "assets" / "localm.ico"
    # The values reach PowerShell in environment variables, never as program text: a
    # folder name may hold any quote character.
    values = {"Path": target, "Arguments": args, "WorkingDirectory": str(root),
              "Description": "LocaLM - open the web GUI" if kind == "gui" else "LocaLM - open the launcher"}
    fields = "".join(f"$l.{name} = [string]$env:LOCALM_SHORTCUT_{name.upper()};" for name in values)
    if icon.exists():
        values["Icon"] = str(icon)
        fields += "$l.SetIconLocation($env:LOCALM_SHORTCUT_ICON, 0);"
    # Shell.Application writes a link under any folder name; WScript.Shell cannot under
    # one outside the code page. A copy of the old link is filled, so its own settings
    # (hotkey, window) stay, and the old link stays when a step fails. An old link that
    # cannot be read is made anew.
    script = (
        "$ErrorActionPreference = 'Stop';"
        f"$d = {DESKTOP};"
        "$p = $d + '\\LocaLM.lnk'; $t = $d + '\\LocaLM.new.lnk';"
        "function Open-Link { (New-Object -ComObject Shell.Application).NameSpace($d)"
        ".ParseName('LocaLM.new.lnk').GetLink };"
        "try {"
        "$l = $null;"
        "if (Test-Path -LiteralPath $p) { Copy-Item -LiteralPath $p -Destination $t -Force;"
        "try { $l = Open-Link } catch { $l = $null } };"
        "if (-not $l) { [IO.File]::WriteAllBytes($t, [byte[]]@()); $l = Open-Link };"
        f"{fields}$l.Save();"
        "Move-Item -LiteralPath $t -Destination $p -Force"
        f"}} catch {{ $p = $_.Exception.Message; {_PRINT_P}; throw }}"
        " finally { if (Test-Path -LiteralPath $t) { Remove-Item -LiteralPath $t -Force } };"
        f"{_PRINT_P}"
    )
    env = {**os.environ, **{f"LOCALM_SHORTCUT_{name.upper()}": value for name, value in values.items()}}
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], env=env,
                             check=True, capture_output=True, text=True, errors="replace")
    except subprocess.CalledProcessError as e:
        why = printed_text(e.stdout) or f"PowerShell ended with status {e.returncode}"
        raise NotMade(f"the desktop shortcut was not made: {why}") from e
    except OSError as e:
        raise NotMade(f"the desktop shortcut was not made: PowerShell did not start ({e})") from e
    return printed_text(out.stdout), opens


def main(argv=None) -> int:
    """Make the shortcut for ``setup.bat``: note it in the setup journal first, record it
    for uninstall after, and print what happened. Exit status 1 when none was made."""
    parser = argparse.ArgumentParser(prog="python -m localm.winshortcut")
    parser.add_argument("kind", choices=("launcher", "gui"))
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    # As typed: a mapped drive keeps its letter, which the launcher needs.
    root = Path(os.path.abspath(args.root))
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="backslashreplace")

    from localm import install_manifest
    intended = link_path()
    if intended:
        try:
            install_manifest.journal_event(root, "intend", "shortcut", intended)
        except Exception as e:  # noqa: BLE001 - said, and the shortcut is still made
            print(f"  [!] The shortcut could not be noted in the setup journal: {e}")
    try:
        written, opens = make(root, args.kind)
    except NotMade as e:
        print(f"  [!] {e}")
        return 1
    print(f"  Shortcut created: Desktop\\LocaLM.lnk  ({opens})")
    if written:
        try:
            install_manifest.record(root, shortcut=written)
        except Exception as e:  # noqa: BLE001 - said; the shortcut exists
            print(f"  [!] The shortcut could not be recorded, so uninstall will not remove it: {e}")
    elif not intended:
        print("  [!] Where the shortcut is could not be read: uninstall will not remove it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
