"""shellcheck, shfmt and PSScriptAnalyzer as the check before "done" runs them, with the real programs."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from localm.plugins.coder import predone_checks

ANALYZER = shutil.which("pwsh") or (shutil.which("powershell") if sys.platform == "win32" else None)


def _write(root: Path, files: dict) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8", newline="\n")


@pytest.mark.parametrize("files, linters", [
    ({".shellcheckrc": ""}, ["shellcheck"]),
    ({".editorconfig": "root = true\n[*.{sh,bash}]\nindent_style = space\n"}, ["shfmt"]),
    ({".editorconfig": "root = true\n[*]\nindent_style = space\n[*.sh]\nend_of_line = lf\n"}, []),
    ({"PSScriptAnalyzerSettings.psd1": "@{}"}, ["PSScriptAnalyzer"]),
])
def test_a_script_linter_counts_only_when_the_project_set_it_up(tmp_path, files, linters):
    _write(tmp_path, files)
    assert predone_checks.configured_linters(tmp_path) == linters


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck is not installed")
def test_shellcheck_names_what_it_finds(tmp_path):
    _write(tmp_path, {".shellcheckrc": "", "run.sh": "#!/bin/sh\necho $1\n"})
    run = predone_checks.run_lint(tmp_path, ["run.sh"])
    assert run.state == "failed" and any("SC2086" in found for found in run.findings), (run.state, run.notes, run.output)


@pytest.mark.skipif(not ANALYZER, reason="PowerShell is not installed")
def test_the_analyzer_checks_files_with_the_settings_of_the_project(tmp_path):
    have = subprocess.run([ANALYZER, "-NoProfile", "-NonInteractive", "-Command",
                           "[bool](Get-Module -ListAvailable PSScriptAnalyzer)"], capture_output=True, text=True, timeout=120)
    if "True" not in have.stdout:
        pytest.skip("PSScriptAnalyzer is not installed")
    _write(tmp_path, {"PSScriptAnalyzerSettings.psd1": "@{ IncludeRules = @('PSAvoidUsingCmdletAliases') }\n",
                      "sub/a b's [1].ps1": "gci .\nWrite-Host x\n", "ok.ps1": "Get-ChildItem .\n"})
    run = predone_checks.run_lint(tmp_path, ["sub/a b's [1].ps1", "ok.ps1"])
    assert run.state == "failed" and [found.split(":")[0] for found in run.findings] == ["sub/a b's [1].ps1"], (run.state, run.notes, run.output)
    assert "ok.ps1" not in run.output and "PSAvoidUsingWriteHost" not in run.output     # the project's settings, also below it
