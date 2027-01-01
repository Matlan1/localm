# SPDX-License-Identifier: AGPL-3.0-or-later
"""bats and Pester: which files of a project are their tests, and how a run of them is started.

Pester is always given files, as it runs every test file below a folder it is given. bats is given the folders that hold
test files when all of them are meant, since it takes those of the folder itself."""
from __future__ import annotations

import re
import sys
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from . import languages
from .data_guard import walk_near
from .languages.getting import comes_from
from .testrunners import NotRunnable, TestPlan, _which
from .toolchains import LanguageContext

_TEST_FILE = {"bats": r"\.bats$", "pester": r"(?i)\.tests\.ps1$"}
# Where a project keeps a bats of its own.
_OWN_BATS = ("node_modules/bats/bin/bats", "test/bats/bin/bats", "tests/bats/bin/bats", "bats/bin/bats")
# The line that runs Pester: it sets exit code and filters, and says in its own words when no Pester 5 is there.
# It holds no double quote, which Windows PowerShell would lose on the way.
_PESTER = ("& { [CmdletBinding()] param([string[]]$Path, [Alias('TestName')][string[]]$FullNameFilter, "
           "[Alias('TagFilter')][string[]]$Tag, [Alias('ExcludeTagFilter')][string[]]$ExcludeTag, [string]$Output) "
           "try { Import-Module Pester -MinimumVersion 5.0 -ErrorAction Stop } catch { $why = $_.Exception.Message; "
           "if (Get-Module -ListAvailable Pester | Where-Object { $_.Version -ge '5.0' }) { 'PowerShell could not load Pester: ' + $why } "
           "else { $old = Get-Module -ListAvailable Pester | Sort-Object Version -Descending | Select-Object -First 1; "
           "if ($old) { 'Pester ' + $old.Version + ' is too old for LocaLM to start; Pester 5 or newer is needed' } "
           "else { 'Pester was not found' } }; exit 1 }; "
           "$c = New-PesterConfiguration; $c.Run.Exit = $true; $c.Run.Path = $Path; "
           "if ($FullNameFilter) { $c.Filter.FullName = $FullNameFilter }; if ($Tag) { $c.Filter.Tag = $Tag }; "
           "if ($ExcludeTag) { $c.Filter.ExcludeTag = $ExcludeTag }; if ($Output) { $c.Output.Verbosity = $Output }; "
           "Invoke-Pester -Configuration $c }")
# The options of Invoke-Pester the line takes, in lower case; those of tags take several values with commas.
_PESTER_OPTIONS = ("-fullnamefilter", "-testname", "-tag", "-tagfilter", "-excludetag", "-excludetagfilter", "-output")
_SAME_OPTION = {"-testname": "-fullnamefilter", "-tagfilter": "-tag", "-excludetagfilter": "-excludetag"}
_VERBOSITY = (["none"], ["normal"], ["detailed"], ["diagnostic"])
# The characters PowerShell reads as a single quote.
_QUOTES = re.compile("(['\u2018\u2019\u201a\u201b])")
_FOLDERS_LOOKED_AT = 2000
# Windows takes about 32,000 characters for a whole command.
_COMMAND_ROOM = 24_000


def vendored(cwd: Path, rel: str) -> bool:
    """Whether the file *rel* lies in a repository inside the project, or in a bats that the project holds."""
    folders = (cwd / part for part in PurePosixPath(rel).parents)
    return any((folder / ".git").exists() or (folder / "bin" / "bats").is_file() for folder in folders if folder != cwd)


def test_files(cwd: Path, kind: str, under: str = "") -> list[str]:
    """The test files of *kind* (``bats``, ``pester``) in *cwd*, or in its folder *under*, relative to *cwd*. Those of
    packages and of what :func:`vendored` names are left out."""
    from .session_tests import _test_files
    inside = f"{under.rstrip('/')}/" if under else ""
    return [rel for rel in _test_files(cwd)
            if re.search(_TEST_FILE[kind], rel) and rel.startswith(inside) and not vendored(cwd, rel)]


def present(kind: str, cwd: Path) -> bool:
    """Whether the project in *cwd* has tests of bats or Pester, as *kind* says."""
    from .session_tests import _SKIPPED_DIRS
    named = re.compile(_TEST_FILE[kind])
    for seen, (top, folders, files) in enumerate(walk_near(cwd)):
        if seen >= _FOLDERS_LOOKED_AT:
            return False
        folders[:] = [d for d in folders if d not in _SKIPPED_DIRS and not languages.holds_packages(Path(top, d))]
        if any(named.search(name) and not vendored(cwd, Path(top, name).relative_to(cwd).as_posix()) for name in files):
            return True
    return False


def _bats(cwd: Path) -> list[str]:
    """The command that starts bats: the one the project holds, else the one on PATH, on Windows run by the bash of Git
    for Windows. Raises :class:`NotRunnable` without them."""
    missing = NotRunnable("bats was not found." + comes_from("bats"))
    own = next((str(cwd / place) for place in _OWN_BATS if (cwd / place).is_file()), None)
    found = own or _which("bats", cwd)
    if not found:
        raise missing
    if not own and found.lower().endswith(".exe"):
        return [found]
    if sys.platform != "win32":
        if not own:
            return [found]
        if not (bash := _which("bash", cwd)):
            raise missing
        return [bash, found]
    if not own and Path(found).suffix:       # the starter npm puts on PATH
        found = str(Path(found).parent / "node_modules" / "bats" / "bin" / "bats")
        if not Path(found).is_file():
            raise missing
    git = _which("git", cwd)
    bash = next((folder / "bin" / "bash.exe" for folder in (Path(git).parents[:3] if git else ())
                 if (folder / "bin" / "bash.exe").is_file()), None)
    if bash is None:
        raise NotRunnable("Git for Windows was not found." + comes_from("git"))
    return [str(bash), found]


def _meant(cwd: Path, kind: str, path: str, shown: str) -> list[str]:
    """The test files of *kind* that *path* names: the file itself, else those in the folder, all of the project for ""."""
    if path and (cwd / path).is_file():
        if not re.search(_TEST_FILE[kind], path):
            raise NotRunnable(f"{path} is no test file of {shown}.")
        return [path]
    if not (files := test_files(cwd, kind, path)):
        raise NotRunnable(f"{path or 'The project'} holds no test file of {shown}.")
    return files


def bats_plan(kind: str, cwd: Path, ctx: Optional[LanguageContext], path: str, picks: tuple[str, ...]) -> TestPlan:
    command = _bats(cwd)
    files = _meant(cwd, "bats", path, "bats (*.bats)")
    if not (path and (cwd / path).is_file()):
        files = sorted({PurePosixPath(rel).parent.as_posix() for rel in files})
    return TestPlan(kind, (("test", (*command, *picks, *files)),), timeout=None)


def _quoted(word: str) -> str:
    """*word* as one text of PowerShell."""
    return "'" + _QUOTES.sub(r"\1\1", word) + "'"


def pester_plan(kind: str, cwd: Path, ctx: Optional[LanguageContext], path: str, picks: tuple[str, ...]) -> TestPlan:
    shell = _which("pwsh", cwd) or (_which("powershell", cwd) if sys.platform == "win32" else None)
    if not shell:
        raise NotRunnable("PowerShell was not found." + comes_from("pwsh"))
    files = _meant(cwd, "pester", path, "Pester (*.Tests.ps1)")
    words = [_PESTER, "-Path", ",".join(_quoted(f"./{rel}") for rel in files)]
    values: dict[str, list[str]] = {}       # an option of the line -> what stands behind it
    option = ""
    for word in picks:
        if found := re.fullmatch(r"(-[A-Za-z]+)(?::(.*))?", word):
            option = found[1]
            values.setdefault(option, []).extend([found[2]] if found[2] else [])
        else:
            values.setdefault(option, []).append(word)
    if other := [option or " ".join(given) for option, given in values.items() if option.lower() not in _PESTER_OPTIONS]:
        raise NotRunnable(f"LocaLM's run of Pester does not take {', '.join(other)}. It takes -Tag, -ExcludeTag, -FullNameFilter "
                          "and -Output.")
    meant = [_SAME_OPTION.get(option.lower(), option.lower()) for option in values]
    if len(set(meant)) < len(meant) or not all(values.values()) or any(
            option.lower() == "-output" and [word.lower() for word in given] not in _VERBOSITY for option, given in values.items()):
        raise NotRunnable("LocaLM's run of Pester takes each of its options once and with a value, -Output with one of "
                          f"{', '.join(word for [word] in _VERBOSITY)}.")
    for option, given in values.items():
        if "tag" in option.lower():
            given = [one for word in given for one in word.split(",") if one]
        words += [option] if option else []
        words += [",".join(map(_quoted, given))] if given else []
    text = " ".join(words)
    if len(text) > _COMMAND_ROOM:
        raise NotRunnable("There are too many test files to name in one command. Run a folder or a file of them with path.")
    return TestPlan(kind, (("test", (shell, "-NoProfile", "-NonInteractive", "-Command", text)),), timeout=None)


PLANS: dict[str, Callable] = {"bats": bats_plan, "pester": pester_plan}
