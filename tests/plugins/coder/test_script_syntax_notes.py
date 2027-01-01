"""The note after an edit for shell and PowerShell scripts, read by the real shells."""
import shutil
import sys
import time
from pathlib import Path

import pytest

from localm.plugins.coder import syntaxcheck
from localm.plugins.coder.toolchains import LanguageContext, LanguageSettings
from localm.plugins.coder.tools import files

BROKEN_SH = "#!/usr/bin/env bash\nif true; then\n  echo a\n"
BROKEN_PS = "function F {\n  if ($x) {\n"
POWERSHELL = shutil.which("pwsh") or (shutil.which("powershell") if sys.platform == "win32" else None)


@pytest.fixture
def ctx(tmp_path):
    return LanguageContext(cwd=tmp_path, settings=LanguageSettings())


def _note(ctx, name, text, before=None):
    return syntaxcheck.other_syntax_note(Path(ctx.cwd) / name, text, ctx=ctx, before=before)


def test_a_broken_script_is_told_and_a_good_one_is_not(ctx):
    assert "bash -n reports an error in a.sh" in _note(ctx, "a.sh", BROKEN_SH)
    assert _note(ctx, "a.sh", "#!/usr/bin/env bash\necho \"$1\"\n") is None
    assert "sh -n reports" in _note(ctx, "a.sh", "#!/bin/sh\nfor x in a; do\n")
    assert _note(ctx, "run", BROKEN_SH) is not None


def test_a_here_document_that_does_not_end_is_told(ctx):
    assert "here-document" in _note(ctx, "a.sh", "cat <<EOF\nabc\n")


def test_an_error_the_script_already_had_is_not_told_again(ctx):
    assert _note(ctx, "a.sh", BROKEN_SH + "echo more\n", before=BROKEN_SH) is None


@pytest.mark.parametrize("name, text", [
    ("glob.sh", "shopt -s extglob\nls !(a)\ncase x in +([0-9])) :;; esac\n"),
    ("glob.bats", "@test 'a' {\n  shopt -s extglob\n  ls !(a)\n}\n"),
    ("a.sh", "#!/usr/bin/env zsh\nif true; then\n"),
    ("ok.bats", "@test 'a b' {\n  run ./x.sh\n  [ \"$status\" -eq 0 ]\n}\n"),
])
def test_valid_scripts_that_the_check_cannot_judge_or_reads_well_get_no_note(ctx, name, text):
    assert _note(ctx, name, text) is None


def test_a_broken_bats_file_is_told_by_the_grammar(ctx):
    assert "tree-sitter bash" in _note(ctx, "a.bats", "@test 'a' {\n  if true; then\n}\n")


def test_the_shell_gets_no_variable_that_makes_it_read_or_change_something_first(ctx, monkeypatch):
    for name in ("BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS"):
        monkeypatch.setenv(name, "x")
    real, given = syntaxcheck.subprocess.run, []

    def run(argv, **options):
        if "-n" in argv:
            given.append({name.upper() for name in options["env"]})
        return real(argv, **options)

    monkeypatch.setattr(syntaxcheck.subprocess, "run", run)
    assert _note(ctx, "a.sh", "echo a\n") is None
    assert given and not given[0] & {"BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS"}


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")
def test_powershell_is_read_by_its_parser(ctx):
    assert "PowerShell reports an error in a.ps1" in _note(ctx, "a.ps1", BROKEN_PS)
    assert _note(ctx, "a.ps1", "function F { param($a) \"\u2013 $a\" }\n") is None


@pytest.mark.parametrize("text", ["using module ./x.psm1\nfunction {\n", "using `\nassembly x\n{\n",
                                  "using <##> module ./x.psm1\n{\n", "# <#\nusing module ./x.psm1\n{\n#>\n",
                                  "<# x #> configuration C {\n",
                                  "# <#\nusing <##> module ./x.psm1\n{\n", "# <#\nconfiguration C {\n",
                                  "configuration C {\n", "Import-DscResource -ModuleName x\n{\n"])
def test_powershell_text_that_names_modules_is_not_read(ctx, monkeypatch, text):
    monkeypatch.setattr(syntaxcheck, "_powershell_errors", lambda *args: pytest.fail("PowerShell was started"))
    assert _note(ctx, "a.ps1", text) is None


def test_a_restricted_session_starts_no_shell(tmp_path, monkeypatch):
    monkeypatch.setattr(syntaxcheck.subprocess, "run", lambda *a, **k: pytest.fail("a program was started"))
    closed = LanguageContext(cwd=tmp_path, settings=LanguageSettings(), restricted=True)
    for name, text in (("a.sh", BROKEN_SH), ("a.ps1", BROKEN_PS)):
        assert syntaxcheck.other_syntax_note(tmp_path / name, text, ctx=closed) is None


def test_the_write_tools_give_the_note(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr(syntaxcheck, "active_context", lambda: ctx)
    (tmp_path / "a.sh").write_text(BROKEN_SH, encoding="utf-8", newline="\n")
    assert any("bash -n" in note for note in files._syntax_notes({tmp_path / "a.sh": None}))


@pytest.mark.parametrize("text", [
    "#!/usr/bin/env bash\nif !(grep -q x f); then\n",
    "grep -E '[0-9]+(\\.[0-9]+)*' f\nfor x in a; do\n",
    "echo $((2*(3+1))) 'sure?(y/n)'  # extglob\nif true; then\n",
])
def test_a_broken_script_with_text_like_an_extended_pattern_is_told(ctx, text):
    assert "bash -n" in _note(ctx, "a.sh", text)


@pytest.mark.parametrize("broken", ["#!/bin/bash\nif true; then\n  echo a\n", "#!/bin/bash\ncat <<EOF\nabc\n",
                                    "#!/bin/bash\nf() {\n  echo a\n"])
def test_an_old_error_that_a_new_line_moved_is_not_told_again(ctx, broken):
    assert _note(ctx, "a.sh", broken) is not None
    moved = broken.replace("\n", "\n# a comment\n", 1)
    assert _note(ctx, "a.sh", moved, before=broken) is None


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")
def test_a_type_that_another_file_declares_is_not_told(ctx):
    assert _note(ctx, "Dog.ps1", "class Dog : Animal { [Bone] $toy }\n") is None
    assert _note(ctx, "a.ps1", "<# configuration for\nthe tool #>\nfunction F {\n") is not None
    assert _note(ctx, "a.ps1", 'Write-Output "a && b ?? c"\nfunction F {\n') is not None


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell"), reason="needs Windows PowerShell 5.1")
@pytest.mark.parametrize("text", ["$a = $b ?? 1\n", "dir && dir\n", "$c = $d ? 1 : 2\n", "dir\n  | Select-Object Name\n",
                                  "Start-Sleep 1 &\n",
                                  "${b}?.Name\n", "${b}?[0]\n", "if (${b}?.Count) { 1 }\n"])
def test_windows_powershell_says_nothing_about_syntax_of_powershell_7(ctx, monkeypatch, text):
    real = LanguageContext.tool
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None:
                        None if name == "pwsh" else real(self, language, name, path))
    assert _note(ctx, "a.ps1", text) is None
    assert "Windows PowerShell reports" in _note(ctx, "a.ps1", "function F {\n")


def test_the_line_named_is_the_broken_one_and_not_an_extended_pattern(ctx):
    note = _note(ctx, "a.sh", "#!/usr/bin/env bash\nshopt -s extglob\nls !(a)\nif true; then\n")
    assert note is not None and "line 3:" not in note


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")
def test_an_attribute_that_another_file_declares_is_not_told(ctx):
    assert _note(ctx, "A.ps1", "class A { [MyCheckAttribute()] [string]$x }\n") is None


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell"), reason="needs Windows PowerShell 5.1")
def test_windows_powershell_tells_a_pipe_after_an_empty_line(ctx, monkeypatch):
    real = LanguageContext.tool
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None:
                        None if name == "pwsh" else real(self, language, name, path))
    assert _note(ctx, "a.ps1", "dir\n\n| Select-Object Name\n") is not None


@pytest.mark.skipif(not POWERSHELL, reason="PowerShell is not installed")
def test_powershell_gets_time_to_start(ctx, monkeypatch):
    given = []

    def run(argv, **options):
        given.append(options["timeout"])
        raise syntaxcheck.subprocess.TimeoutExpired(argv, options["timeout"])

    monkeypatch.setattr(syntaxcheck.subprocess, "run", run)
    assert _note(ctx, "a.ps1", BROKEN_PS) is None and given == [60.0]


@pytest.mark.parametrize("unit", ['"`', "\n", "\n ", "'", "<#", "using `"])
def test_the_powershell_patterns_take_hostile_text_quickly(unit):
    text = unit * 20_000 + "x"
    began = time.process_time()
    syntaxcheck._PS_COMMENT_RE.sub(lambda found: found[1] or " ", text)
    syntaxcheck._PS_CONFIGURATION_RE.search(text)
    syntaxcheck._PS_MODULES_RE.search(text)
    assert time.process_time() - began < 1.0
