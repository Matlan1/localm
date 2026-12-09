# SPDX-License-Identifier: AGPL-3.0-or-later
"""A plugin step that does not finish is reported by every console setup.

setup.bat and setup.sh run ``localm plugin setup``; when it exits non-zero
(a dependency install failed, or the step was interrupted) each says so right
away and again under its closing summary. The real blocks of both scripts run
here against a stub ``localm`` that exits with a chosen code. The graphical
installer reports a failed optional step as a partial install by itself.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

from tests._bash import bash_env, find_bash

ROOT = Path(__file__).resolve().parents[1]
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_UNFINISHED = "The optional features did not finish installing."


def _between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i)]


def _bat_script() -> str:
    src = (ROOT / "setup.bat").read_text(encoding="utf-8")
    step = _between(src, "rem ---- choose which plugins to enable",
                    "rem ---- record what we installed")
    done = _between(src, "echo  Done. Setup complete.", "if \"%RUNTIME_OK%\"")
    # Starts the stub localm.cmd with call, the form a batch file returns from.
    step, n = re.subn(r"^\.venv\\Scripts\\localm plugin setup$",
                      r"call .venv\\Scripts\\localm.cmd plugin setup", step, flags=re.M)
    assert n == 1, step
    return "@echo off\nsetlocal EnableDelayedExpansion\n" + step + done


@pytest.mark.skipif(os.name != "nt", reason="setup.bat runs only on Windows")
@pytest.mark.parametrize("rc, reported", [(0, False), (1, True), (3, True)])
def test_setup_bat_reports_an_unfinished_plugin_step(tmp_path, rc, reported):
    scripts = tmp_path / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    (scripts / "localm.cmd").write_text(f"@echo stub plugin setup %*\n@exit /b {rc}\n",
                                        encoding="ascii", newline="\r\n")
    bat = tmp_path / "step.bat"
    bat.write_text(_bat_script(), encoding="utf-8", newline="\r\n")
    proc = subprocess.run(["cmd", "/d", "/c", str(bat)], cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=60,
                          creationflags=_NO_WINDOW)
    out = proc.stdout
    assert "stub plugin setup" in out, out + proc.stderr
    assert "Done. Setup complete." in out
    assert out.count(_UNFINISHED) == (2 if reported else 0), out
    if reported:
        assert out.rindex(_UNFINISHED) > out.index("Done. Setup complete.")
        assert "[!]" in out


_BASH = find_bash()


@pytest.mark.skipif(_BASH is None, reason="needs bash (on Windows, Git for Windows' bash)")
@pytest.mark.parametrize("yes", ["0", "1"])
@pytest.mark.parametrize("rc, reported", [(0, False), (3, True)])
def test_setup_sh_reports_an_unfinished_plugin_step(tmp_path, yes, rc, reported):
    src = (ROOT / "setup.sh").read_text(encoding="utf-8")
    step = _between(src, 'say "  Optional features (plugins):"',
                    "# ---- record what we installed")
    done = _between(src, 'if [ "$PLUGINS_OK" != 1 ]; then', "  # The backend setup-llama")
    stub = tmp_path / ".venv" / "bin" / "localm"
    stub.parent.mkdir(parents=True)
    stub.write_text(f'#!/bin/sh\necho "stub plugin setup $*"\nexit {rc}\n',
                    encoding="utf-8", newline="\n")
    script = tmp_path / "step.sh"
    script.write_text("set -euo pipefail\nsay() { printf '%s\\n' \"$*\"; }\n"
                      "chmod +x .venv/bin/localm\n"
                      f"LOCALM_BIN_OK=1\nYES={yes}\n" + step + 'say "  Done."\n' + done,
                      encoding="utf-8", newline="\n")
    proc = subprocess.run([_BASH, str(script)], cwd=str(tmp_path), capture_output=True,
                          text=True, timeout=60, creationflags=_NO_WINDOW, env=bash_env())
    out = proc.stdout
    assert "stub plugin setup" in out, out + proc.stderr
    assert out.count(_UNFINISHED) == (2 if reported else 0), out
    if reported:
        assert out.rindex(_UNFINISHED) > out.index("Done.")
