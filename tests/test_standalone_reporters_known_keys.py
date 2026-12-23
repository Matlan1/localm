# SPDX-License-Identifier: AGPL-3.0-or-later
"""The three standalone reporters (Python, PowerShell, shell) remove the saved
and the environment Anthropic, OpenAI and web search keys, whatever their
shape."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests._bash import bash_env, bash_has, find_bash

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO / "scripts"

# One with a quote and a backslash, which the store file holds escaped.
SAVED = {"openai_api_key": 'PLAINCANARY"saved\\openai',
         "anthropic_api_key": "PLAINCANARY-saved-anthropic",
         "tavily_api_key": "PLAINCANARY-saved-tavily",
         "exa_api_key": "PLAINCANARY-saved-exa",
         "keenable_api_key": "PLAINCANARY-saved-keenable",
         "brave_search_api_key": "PLAINCANARY-saved-brave"}
ENV = {"OPENAI_API_KEY": "PLAINCANARY-env-openai",
       "ANTHROPIC_API_KEY": "PLAINCANARY-env-anthropic",
       "TAVILY_API_KEY": "PLAINCANARY-env-tavily",
       "EXA_API_KEY": "PLAINCANARY-env-exa",
       "KEENABLE_API_KEY": "PLAINCANARY-env-keenable",
       "BRAVE_API_KEY": "PLAINCANARY-env-brave"}
LINE = " | ".join([*SAVED.values(), *ENV.values(), "short", "kept words"])
WANT = " | ".join(["<redacted>"] * (len(SAVED) + len(ENV)) + ["short", "kept words"])


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    (folder / "model_source_credentials.json").write_text(
        json.dumps({**SAVED, "hf_token": "short"}), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", folder.as_posix())
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    return folder


def test_the_python_reporter_removes_the_keys():
    spec = importlib.util.spec_from_file_location(
        "standalone_reporter_keys", _SCRIPTS / "report_issue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.scrub(LINE) == WANT


@pytest.mark.skipif(os.name != "nt",
                    reason="the PowerShell fallback reporter only runs on Windows")
def test_the_powershell_reporter_removes_the_keys(tmp_path):
    pwsh = shutil.which("powershell") or shutil.which("pwsh")
    if not pwsh:
        pytest.skip("no PowerShell interpreter on PATH")
    driver = tmp_path / "drive.ps1"
    driver.write_text(
        "param([string]$Target, [string]$InFile)\n"
        "$ast = [System.Management.Automation.Language.Parser]::ParseFile("
        "$Target, [ref]$null, [ref]$null)\n"
        "$email = ''\n"
        "foreach ($fn in $ast.FindAll({ param($n) $n -is "
        "[System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) "
        "{ Invoke-Expression $fn.Extent.Text }\n"
        "$keys = $ast.FindAll({ param($n) $n -is "
        "[System.Management.Automation.Language.AssignmentStatementAst] -and "
        "$n.Left.Extent.Text -eq '$savedKeys' }, $false)\n"
        "if ($keys.Count -ne 1) { Write-Output 'KEYS-NOT-FOUND'; exit 1 }\n"
        "Invoke-Expression $keys[0].Extent.Text\n"
        "$text = [System.IO.File]::ReadAllText($InFile, [System.Text.Encoding]::UTF8)\n"
        "[System.IO.File]::WriteAllText($InFile + '.out', (Scrub $text), "
        "(New-Object System.Text.UTF8Encoding($false)))\n",
        encoding="utf-8")
    infile = tmp_path / "in.txt"
    infile.write_text(LINE, encoding="utf-8")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(driver), "-Target", str(_SCRIPTS / "report_issue.ps1"),
         "-InFile", str(infile)],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (tmp_path / "in.txt.out").read_text(encoding="utf-8") == WANT


def _function(text: str, name: str) -> str:
    start = text.index(f"\n{name}() {{\n") + 1
    return text[start:text.index("\n}\n", start) + 3]


def test_the_shell_reporter_removes_the_keys(tmp_path):
    bash = find_bash()
    if not bash or not bash_has("perl"):
        pytest.skip("needs bash with perl (on Windows, Git for Windows' bash)")
    text = (_REPO / "report-issue.sh").read_text(encoding="utf-8")
    lookup = [line for line in text.splitlines() if line.startswith("ri_keyfile=")]
    assert lookup, "the script must name the store file before it scrubs"
    assert (text.index("\nri_home_cfg() {") < text.index("\nri_keyfile=")
            < text.index("| RI_EMAIL=")), \
        "the store file must be named before the first scrub call"
    driver = tmp_path / "drive.sh"
    driver.write_text(_function(text, "ri_home_cfg") + _function(text, "scrub")
                      + "\n".join(lookup) + '\nscrub < "$1" > "$2"\n',
                      encoding="utf-8", newline="\n")
    infile = tmp_path / "in.txt"
    infile.write_text(LINE + "\n", encoding="utf-8", newline="\n")
    outfile = tmp_path / "out.txt"
    env = dict(os.environ, HOME=(tmp_path / "nohome").as_posix(), RI_EMAIL="")
    proc = subprocess.run(
        [bash, driver.as_posix(), infile.as_posix(), outfile.as_posix()],
        capture_output=True, text=True, timeout=120, env=bash_env(env))
    assert proc.returncode == 0, proc.stderr
    assert outfile.read_text(encoding="utf-8") == WANT + "\n"
