# SPDX-License-Identifier: AGPL-3.0-or-later
"""setup.bat's `EnableDelayedExpansion` (active for nearly the whole script) drops
a lone, unpaired `!` on any line it scans - including a hand-typed literal `!`
inside an echo statement's own source text, with no install-path bang required
to trigger it at all. Every `[!]` warning/error marker in the file was affected:
`echo  [!] uv ... is not installed.` printed as ` [] uv ... is not installed.`,
on every install, regardless of the clone's directory name.

A single `^` before the bang (`[^!]`) does NOT fix this - confirmed directly, it
produces the identical broken output, and on a line that also carries a real
`!VAR!` reference it is worse: the escaped-but-still-scanned bang pairs with the
variable's own opening `!`, eating everything in between (including unrelated
text like "Provisioning failed - run later:") and leaving the variable
unsubstituted. `setlocal DisableDelayedExpansion` / `endlocal` (the fix already
used for the two plain %CD% banners) does not work at these sites either: several
of them need a REAL `!VAR!` reference on the SAME line to still expand, which
disabling delayed expansion for the line would break.

The fix that survives every shape actually present in this file - flat, inside
1-3 levels of nested parens, a single-line `if errorlevel 1 echo`, a `||` fallback,
immediately after an unrelated setlocal/endlocal wrap - is a DOUBLE caret,
`[^^!]`. Confirmed empirically against a real cmd.exe for every one of those
shapes before this fix was written; see TestBangSurvivesEveryStructuralShape.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

from tests._setup_bat import ask_routine

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "setup.bat"


@pytest.fixture(scope="module")
def bat():
    return BAT.read_text(encoding="utf-8", errors="replace")


def test_no_unescaped_bang_marker_remains(bat):
    """Regression guard: `[!]` (no carets) must never reappear. A future site
    added the naive way reproduces the exact bug this file exists to catch."""
    assert not re.search(r"\[!\]", bat), (
        "found an unescaped [!] warning marker - it will silently print as "
        "[] under this file's EnableDelayedExpansion; escape it as [^^!]")


def test_every_known_site_uses_the_double_caret_escape(bat):
    sites = [
        'echo  [^^!] uv (the Python package manager localm builds on) is not installed.',
        'echo  [^^!] uv still is not callable after the install attempt.',
        'echo  [^^!] .venv in this folder is a file, not a folder. Setup stops so that the',
        'echo  [^^!] Could not create the environment.',
        'echo  [^^!] Install failed - see the error above.',
        'if not defined INSARGS echo  [^^!] Installing the newest versions the project allows instead of the locked set.',
        'uv pip install -p .venv -e ".[gpu,audio]" || echo  [^^!] ROCm torch install failed.',
        'uv pip install -p .venv %TORCHSPEC% || echo  [^^!] torch install failed.',
        'uv pip install -p .venv -e ".[hf,audio]" -c ".venv\\localm-torch-pins.txt" || echo  [^^!] transformers install failed.',
        'uv pip install -p .venv -r ".venv\\localm-torch-coupled.txt" -c ".venv\\localm-torch-pins.txt" || echo  [^^!] timm / open_clip install failed.',
        'echo  [^^!] !PFDETAIL!',
        'if "%RUNTIME_OK%"=="0" if not defined VCMISSING echo  [^^!] No model can load yet - the native llama.cpp runtime did not finish',
        'if "%RUNTIME_OK%"=="0" if defined VCMISSING echo  [^^!] No model can load yet - Windows lacks the Microsoft Visual C++ Redistributable.',
        'if "%BKSWAP%"=="1" echo  [^^!] The %BACKEND% runtime did not load here;',
        'echo  [^^!] Could not list the llama.cpp backends for this machine; using !REC!.',
        'echo  [^^!] Could not read the list of features to install ^(python -m localm.setup_spec extras^).',
        "if errorlevel 1 echo  [^^!] Could not build LocaLM.exe",
        "if errorlevel 1 echo  [^^!] Could not record the install manifest",
        'echo  [^^!] Uninstall stopped - see the messages above. Close any LocaLM window',
        "echo  [^^!] No Python was found to run the uninstaller, so only LocaLM's own",
        'echo  [^^!] Could not remove .\\%DNAME% - close any LocaLM window and delete it by hand.',
        'echo  [^^!] No path given - using the portable .\\home instead.',
        'echo  [^^!] Could not record the data folder; created .\\home anyway.',
        "echo  [^^!] LocaLM's data for this folder is set to:",
        'echo  [^^!] Could not write .localm-setup-journal - if this setup is interrupted',
        'echo  [^^!] Could not set up the setup journal - if this setup is interrupted',
        'if "%UVRC%"=="61" echo  [^^!] Could not download the uv %UV_INSTALLER_VERSION% installer.',
        'if "%UVRC%"=="62" echo  [^^!] The downloaded uv installer did not match its expected checksum, or could not be read to check it, and was not run.',
        'echo  [^^!] These programs could not be stopped:',
        'if "%UVRC%"=="63" echo  [^^!] Could not create a temporary folder in %STMP% for the uv installer.',
        'echo  [^^!] Type a number from 1 to %~2.',
        'echo  [^^!] uv was not installed under .\\.uv, so Portable cannot go on (another uv on',
        'setup-done . || echo  [^^!] Setup goes on. Run it again to end the interrupted update.',
        'if "%PLUGINS_OK%"=="0" echo  [^^!] The optional features did not finish installing. Finish them later with:',
        'if "%PLUGINS_OK%"=="0" echo  [^^!] The optional features did not finish installing. Finish them any time with:',
    ]
    for site in sites:
        assert site in bat, site
    assert bat.count("[^^!]") == len(sites), (
        "site count changed - update this list (and the executing coverage "
        "below) rather than just this assertion")


def test_setup_sh_warns_when_the_transformers_install_fails():
    text = (ROOT / "setup.sh").read_text(encoding="utf-8", errors="replace")
    _, sep, tail = text.partition('uv pip install -p .venv -e ".[hf,audio]"')
    assert sep, "setup.sh no longer installs the transformers stack"
    handler = "\n".join(tail.splitlines()[:2])
    assert "|| say" in handler and "transformers install failed" in handler
    assert "|| true" not in handler


def _line_containing(bat_text, needle):
    for line in bat_text.splitlines():
        if needle in line:
            return line
    raise AssertionError(f"no line contains: {needle!r}")


def _own_backend_block(bat_text):
    """The `if /i "%BACKEND%"=="own" ( ... ) else ( ... )` block that provisions
    llama.cpp, sliced from the real setup.bat text by its own boundaries -
    3 levels of nested parens deep at the site under test, the highest-risk
    shape in the file."""
    start = bat_text.index('if /i "%BACKEND%"=="own" (')
    end = bat_text.index("rem ---- build the native LocaLM.exe launcher", start)
    return bat_text[start:end]


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe only")
class TestBangSurvivesEveryStructuralShape:
    """Drives the REAL lines/blocks (sliced out of setup.bat, never hand-
    retyped) through a real cmd.exe under active EnableDelayedExpansion,
    asserting the actual printed text contains a literal `[!]` - not `[]`
    (the pre-fix bug) and not a stray caret (an over-escaped attempt)."""

    def _run(self, tmp_path, preamble, body, stdin_input=None):
        probe = tmp_path / "probe.bat"
        probe.write_text(
            "@echo off\r\nsetlocal EnableDelayedExpansion\r\n"
            + preamble + body +
            "\r\nexit /b 0\r\n",
            encoding="utf-8")
        if stdin_input is None:
            return subprocess.run(["cmd", "/c", str(probe)], capture_output=True, text=True,
                                  stdin=subprocess.DEVNULL, timeout=15, cwd=str(tmp_path))
        return subprocess.run(["cmd", "/c", str(probe)], capture_output=True, text=True,
                              input=stdin_input, timeout=15, cwd=str(tmp_path))

    def test_flat_toplevel_line_no_other_bang(self, bat, tmp_path):
        line = _line_containing(
            bat, "uv (the Python package manager localm builds on) is not installed.")
        out = self._run(tmp_path, "", line)
        assert "[!] uv (the Python package manager localm builds on) is not installed." \
            in out.stdout, (out.stdout, out.stderr)

    def test_marker_line_carrying_a_subroutine_argument(self, bat, tmp_path):
        line = _line_containing(bat, "Type a number from 1 to %~2.")
        out = self._run(tmp_path, "call :sub pick 3\r\nexit /b 0\r\n:sub\r\n", line)
        assert "[!] Type a number from 1 to 3." in out.stdout, (out.stdout, out.stderr)

    def test_single_line_if_errorlevel_no_parens(self, bat, tmp_path):
        line = _line_containing(bat, "Could not build LocaLM.exe")
        out = self._run(tmp_path, "cmd /c exit /b 1\r\n", line)
        assert "[!] Could not build LocaLM.exe" in out.stdout, (out.stdout, out.stderr)

    def test_marker_line_carrying_a_percent_variable(self, bat, tmp_path):
        line = _line_containing(bat, "Could not remove .\\%DNAME%")
        out = self._run(tmp_path, 'set "DNAME=.python"\r\n', line)
        assert "[!] Could not remove .\\.python - close any LocaLM window" \
            in out.stdout, (out.stdout, out.stderr)

    def test_three_level_nested_paren_with_a_real_bang_variable_on_the_same_line(
            self, bat, tmp_path):
        """The single highest-risk site in the file: 3 levels of nested `if (
        ... )` blocks, and the echo line itself ALSO carries a real
        `!LLAMABUILD!` delayed-expansion variable reference that must keep
        substituting correctly on the exact same line as the literal `[!]`.

        LLAMABUILD is fed to the block's own real `set /p` prompt via stdin
        (matching how a real user's typed path reaches it) rather than
        pre-set with a plain `set "LLAMABUILD=...!..."` - that assignment
        shape drops the bang from its OWN value under active delayed
        expansion (a different, already-known defect - see
        `dev-notes/installer-b1-b2-fix-2026-09-11.md`), which would corrupt
        the test's input before the site under test ever ran."""
        block = _own_backend_block(bat)
        real_call = '.venv\\Scripts\\localm setup-llama --from "!LLAMABUILD!"'
        assert block.count(real_call) == 2, (
            "expected the real call once and the retry command kept for the "
            "failure message once; the block shape moved - update this test")
        stubbed = block.replace(real_call, "cmd /c exit /b 1", 1)
        text = bat.replace("\r\n", "\n")
        sub_start = text.index("\n:provision_failed\n")
        subroutine = text[sub_start:text.index("\nrem ====", sub_start + 1)]
        stubbed += ("\r\ngoto :after_flush_stub\r\n:flush\r\nexit /b 0\r\n"
                    ":offer_report\r\nexit /b 0\r\n:step_done\r\nexit /b 0\r\n"
                    + ask_routine(text).replace("\n", "\r\n") + "\r\n"
                    + subroutine.replace("\n", "\r\n") + "\r\n:after_flush_stub\r\n")
        out = self._run(tmp_path, 'set "BACKEND=own"\r\n', stubbed,
                        stdin_input="C:\\some\\bang!path\r\nn\r\n")
        assert ("[!] Provisioning the native llama.cpp runtime with --from failed during setup."
                in out.stdout), (out.stdout, out.stderr)
        assert ('.venv\\Scripts\\localm setup-llama --from "C:\\some\\bang!path"'
                in out.stdout), (out.stdout, out.stderr)

    @pytest.mark.parametrize("rc, text", [
        ("61", "[!] Could not download the uv 0.13.0 installer."),
        ("62", "[!] The downloaded uv installer did not match its expected checksum, or could not be read to check it, and was not run."),
        ("63", "[!] Could not create a temporary folder in .localm-setup-tmp for the uv installer."),
    ])
    def test_the_uv_installer_refusal_reasons(self, bat, tmp_path, rc, text):
        line = _line_containing(bat, f'if "%UVRC%"=="{rc}" echo')
        preamble = (f'set "UV_INSTALLER_VERSION=0.13.0"\r\nset "UVRC={rc}"\r\n'
                    'set "STMP=.localm-setup-tmp"\r\n')
        out = self._run(tmp_path, preamble, line)
        assert text in out.stdout, (out.stdout, out.stderr)

    def test_the_unavailable_data_folder_warning(self, bat, tmp_path):
        line = _line_containing(bat, "LocaLM's data for this folder is set to:")
        out = self._run(tmp_path, "", line)
        assert "[!] LocaLM's data for this folder is set to:" in out.stdout, (
            out.stdout, out.stderr)

    def test_double_or_fallback_after_a_failed_pip_install(self, bat, tmp_path):
        """The `cmd || echo [^^!] ...` shape - distinct from `if errorlevel 1`,
        since the marker fires from a short-circuited command, not a separate
        conditional line."""
        line = _line_containing(bat, "ROCm torch install failed")
        stubbed = line.replace(
            'uv pip install -p .venv -e ".[gpu,audio]"', "cmd /c exit /b 1", 1)
        out = self._run(tmp_path, "", stubbed)
        assert "[!] ROCm torch install failed." in out.stdout, (out.stdout, out.stderr)
