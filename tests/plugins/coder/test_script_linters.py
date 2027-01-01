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
    ({".editorconfig": "[[shell]]\nindent_style = space\n"}, ["shfmt"]),
    ({".editorconfig": "[*]\nswitch_case_indent = true\n"}, ["shfmt"]),
    ({".editorconfig": "[*.py]\nindent_style = space\n"}, []),
])
def test_a_script_linter_counts_only_when_the_project_set_it_up(tmp_path, files, linters):
    _write(tmp_path, files)
    assert predone_checks.configured_linters(tmp_path) == linters


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck is not installed")
def test_shellcheck_names_what_it_finds(tmp_path):
    _write(tmp_path, {".shellcheckrc": "", "run.sh": "#!/bin/sh\necho $1\n"})
    run = predone_checks.run_lint(tmp_path, ["run.sh"])
    assert run.state == "failed" and any("SC2086" in found for found in run.findings), (run.state, run.notes, run.output)


def test_a_file_name_is_never_read_as_a_word_of_the_command(tmp_path):
    name = "';ni INJECTED;'{file}.ps1"
    text = predone_checks._filled(tmp_path, ["-Command", "{analyze}"], [name])[1]
    assert "@('./'';ni INJECTED;''{file}.ps1')" in text
    assert predone_checks._filled(tmp_path, ["--filename={file}"], ["{analyze}.sh"]) == ["--filename={analyze}.sh"]


def test_shfmt_is_told_to_ignore_only_where_the_project_ignores(tmp_path):
    _write(tmp_path, {".editorconfig": "[*.sh]\nindent_style = space\n"})
    assert predone_checks._filled(tmp_path, ["{ignored}", "-"], ["a.sh"]) == ["-"]
    _write(tmp_path, {".editorconfig": "[*.sh]\nindent_style = space\n[gen/**]\nignore = true\n"})
    assert predone_checks._filled(tmp_path, ["{ignored}", "-"], ["a.sh"]) == ["--apply-ignore", "-"]


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck is not installed")
def test_a_script_of_another_shell_is_not_checked_and_that_is_said(tmp_path):
    _write(tmp_path, {".shellcheckrc": "", "run.sh": "#!/usr/bin/env zsh\necho ${(U)x}\n"})
    run = predone_checks.run_lint(tmp_path, ["run.sh"], before=lambda rel: "#!/usr/bin/env zsh\necho\n")
    assert not run.findings and run.state != "clean" and any("leaves this file out" in str(note) for note in run.notes), run.notes


def _analyzer_or_skip() -> None:
    have = subprocess.run([ANALYZER, "-NoProfile", "-NonInteractive", "-Command",
                           "[bool](Get-Module -ListAvailable PSScriptAnalyzer)"], capture_output=True, text=True, timeout=120)
    if "True" not in have.stdout:
        pytest.skip("PSScriptAnalyzer is not installed")


@pytest.mark.skipif(not ANALYZER, reason="PowerShell is not installed")
def test_a_script_that_does_not_parse_is_found_whatever_severities_the_settings_name(tmp_path):
    _analyzer_or_skip()
    _write(tmp_path, {"PSScriptAnalyzerSettings.psd1": "@{ Severity = @('Error','Warning') }\n",
                      "bad \u044f.ps1": "function F {\n", "ok.ps1": "class Dog : Animal {}\n"})
    run = predone_checks.run_lint(tmp_path, ["bad \u044f.ps1", "ok.ps1"])
    assert run.state == "failed" and {found.split(":")[0] for found in run.findings} == {"bad \u044f.ps1"}, (run.state, run.notes, run.output)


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


def test_the_analyzer_leaves_the_encoding_of_the_console_alone():
    assert "Encoding =" not in predone_checks._analysis(["a.ps1"])


@pytest.mark.skipif(not ANALYZER, reason="PowerShell is not installed")
def test_a_module_that_is_not_here_is_no_finding(tmp_path):
    _analyzer_or_skip()
    _write(tmp_path, {"PSScriptAnalyzerSettings.psd1": "@{ Severity = @('Error','Warning') }\n",
                      "a.ps1": "using module NotThereModule\nfunction Get-A { }\n"})
    run = predone_checks.run_lint(tmp_path, ["a.ps1"])
    assert not run.findings, (run.state, run.notes, run.output)
