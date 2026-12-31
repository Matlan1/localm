# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell and PowerShell scripts make a project of their own, or join one that has enough of them."""

from __future__ import annotations

from pathlib import Path

import pytest

from localm.plugins.coder import indexer, langdetect, left_behind, outline
from localm.plugins.coder.outline import outline_source
from localm.plugins.coder.session_tests import files_state
from localm.plugins.coder.tools import cutoff
from localm.plugins.coder.tools.outline import tool_outline_file

MODULE = "function Get-Thing {\n  param($Name)\n}\nfilter global:ConvertTo-Thing { $_ }\nclass Thing {\n}\n"
BATS = '#!/usr/bin/env bats\n@test "adds two numbers" {\n  [ 1 = 1 ]\n}\n'


def _written(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def _labels(root: Path) -> list[str]:
    return [lang.label() for lang in langdetect.detect_languages(root)]


def _scripts(count: int, ending: str = ".sh") -> dict[str, str]:
    return {f"scripts/s{n}{ending}": "echo hi\n" for n in range(count)}


@pytest.mark.parametrize("files, expected", [
    ({"run.sh": "echo\n", "tests/run.bats": BATS}, ["Shell"]),
    ({"install.ps1": "Write-Output 1\n"}, ["PowerShell"]),
    ({"Makefile": "all:\n\techo\n", "run.sh": "echo\n"}, ["Shell"]),
    ({"main.py": "x = 1\n", **_scripts(4)}, ["Python"]),
    ({"main.py": "x = 1\n", **_scripts(5)}, ["Python", "Shell"]),
    ({"app.rb": "1\n", **_scripts(7)}, ["Ruby", "Shell"]),
    ({"Makefile": "all:\n", "main.py": "x = 1\n", "build.sh": "echo\n"}, []),
    ({"Makefile": "all:\n", "main.py": "x = 1\n", **_scripts(6)}, []),
    ({"Makefile": "all:\n", "src/Makefile": "all:\n", "src/a.c": "int a;\n", "build.sh": "echo\n"}, []),
    ({"Makefile": "all:\n", "init.lua": "x = 1\n", "build.sh": "echo\n"}, []),
    ({"pyproject.toml": "[project]\n", "main.py": "x = 1\n", **_scripts(4)}, ["Python"]),
    ({"pyproject.toml": "[project]\n", "main.py": "x = 1\n", **_scripts(9)}, ["Python", "Shell"]),
    ({"pyproject.toml": "[project]\n", **_scripts(6, ".psm1")}, ["Python", "PowerShell"]),
])
def test_scripts_are_a_language_of_the_project(tmp_path, files, expected):
    assert _labels(_written(tmp_path, files)) == expected


@pytest.mark.parametrize("files, expected", [
    ({"a.ps1": "#Requires -Version 5.1\n", "b.ps1": "#requires -RunAsAdministrator -Version 7.2\n"}, ("PowerShell 7.2 or newer", "b.ps1")),
    ({"m.psd1": "@{\n  PowerShellVersion = '7.0'\n}\n", "m.psm1": "1\n"}, ("PowerShell 7.0 or newer", "m.psd1")),
    ({"a.ps1": "# the version is 2.0\nWrite-Output 1\n"}, ("PowerShell", "1 source file")),
])
def test_the_version_a_script_asks_for_is_named(tmp_path, files, expected):
    [found] = langdetect.detect_languages(_written(tmp_path, files))
    assert (found.label(), found.source) == expected


def test_a_script_beside_a_makefile_leaves_the_source_files_to_name_the_language(tmp_path):
    _written(tmp_path, {"Makefile": "all:\n", "a.py": "1\n", "b.py": "2\n", "build.sh": "echo\n"})
    assert [lang.name for lang in langdetect.languages_by_files(tmp_path)] == ["python"]


def test_the_home_folder_gets_no_script_language(tmp_path, monkeypatch):
    _written(tmp_path, {"package.json": "{}\n", "requirements.txt": "x\n", "a.js": "1\n", **_scripts(9)})
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert sorted(_labels(tmp_path)) == ["JavaScript", "Python"]


@pytest.mark.parametrize("data, label", [
    (b"\xef\xbb\xbf#Requires -Version 7.2\r\n", "PowerShell 7.2 or newer"),
    ("#Requires -Version 5.1\r\n".encode("utf-16"), "PowerShell 5.1 or newer"),
    (b"#Requires -Version " + b"9" * 5000 + b"\n", "PowerShell"),
])
def test_a_version_is_read_from_the_files_powershell_writes(tmp_path, data, label):
    (tmp_path / "a.ps1").write_bytes(data)
    assert _labels(tmp_path) == [label]


@pytest.mark.parametrize("spoken, name", [("shell", "shell"), ("bash", "shell"), ("sh", "shell"), ("pwsh", "powershell"), ("PowerShell", "powershell")])
def test_a_script_language_can_be_chosen(spoken, name):
    assert langdetect.parse_language_spec(spoken)[0] == name


def test_a_change_of_a_script_is_seen(tmp_path):
    names = ["a.sh", "b.bats", "c.ps1", "d.psm1", "e.psd1"]
    assert sorted(files_state(_written(tmp_path, dict.fromkeys(names, "1\n")))) == names


def test_the_map_and_the_outline_name_what_scripts_declare(tmp_path):
    _written(tmp_path, {"Thing.psm1": MODULE, "tests/add.bats": BATS, "lib.sh": "log-line() {\n  echo\n}\n"})
    mapped = {f.path.as_posix(): f for f in indexer.ProjectMap.build(tmp_path).files}
    assert mapped["Thing.psm1"].lang == "powershell"
    assert {"Get-Thing", "ConvertTo-Thing", "Thing"} <= set(mapped["Thing.psm1"].symbols)
    assert mapped["lib.sh"].symbols == ["log-line"]
    assert "Get-Thing" in tool_outline_file(tmp_path, "Thing.psm1").output
    assert "adds two numbers" in tool_outline_file(tmp_path, "tests/add.bats").output


def test_a_method_of_a_powershell_class_is_no_class():
    found = outline_source("class Cart {\n  [int] Sum() { return 1 }\n}\n", ".ps1").entries
    assert [(entry.kind, bool(outline._TYPE.search(entry.kind))) for entry in found] == [("class_statement", True), ("class_method_definition", False)]


@pytest.mark.parametrize("ending, before, after", [
    (".sh", "total() {\n  echo 1\n}\nmain() {\n  total\n}\n", "main() {\n  total\n}\n"),
    (".ps1", "function Get-Total { 1 }\nGet-Total\n", "Get-Total\n"),
])
def test_nothing_is_said_about_what_an_edit_of_a_script_left_behind(ending, before, after):
    assert left_behind.gone("run" + ending, before, after, lambda: False) is None


@pytest.mark.parametrize("text, open_at_the_end", [(BATS, False), (BATS.rstrip("}\n") + "\n", True)])
def test_a_bats_file_that_stops_in_the_middle_is_seen(tmp_path, text, open_at_the_end):
    assert bool(cutoff.unclosed_end(tmp_path / "add.bats", text)) is open_at_the_end
