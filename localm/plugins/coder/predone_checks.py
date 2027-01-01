# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done checks that are not tests: files the run left behind, and the
project's own linter over the files the run changed.

:func:`scratch_candidates` names the new untracked files nothing refers to;
:func:`run_lint` runs the linters and formatters the project configures (``languages.LINTERS``)
over the changed files and returns their findings. They change no file and download nothing.
"""

from __future__ import annotations

import configparser
import contextlib
import difflib
import hashlib
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field, replace
from fnmatch import fnmatch
from os.path import exists
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional
from urllib.parse import unquote
from xml.etree import ElementTree

from localm.config import coder_command_mark, user_command_env
from localm.jsonreply import loads

from . import languages, php_ruby, run_baseline
from .data_guard import near_path
from .languages.getting import comes_from
from .own_run import NOT_FETCHED, _fetches, _missing_sdks, sdks_to_download, telling_line
from .run_end import Said
from .session_tests import _SKIPPED_DIRS, _by_part, _js_patterns, files_state, test_file_kind
from .testresults import _ANSI
from .marks import IN_LINE, without, without_comments
from .testrunners import NotRunnable, _has_dotnet_project, _java_env, _read, configured_cmake_dirs, gradle_projects, grouped, module_of, offline_build
from .toolchains import active_context
from .versioncheck import line_map, not_there

_SCRATCH_SUFFIXES = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".sh", ".bat", ".ps1",
    ".txt", ".log", ".md"})
_MAX_LINT_FINDINGS_SHOWN = 40
_MAX_PLACES, _MAX_SIDE = 4, 6         # of a difference: the places shown, and the lines of each side
LINT_IDLE_TIMEOUT_S = 120.0

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _listed(cwd: Path, *args: str) -> Optional[list[str]]:
    """The paths ``git ls-files *args`` prints in *cwd*, relative to *cwd*, or
    None when git is missing or fails. Runs no program the repository names:
    ``ls-files`` compares no file contents, so it starts no filter, and the
    hardened git starts no fsmonitor."""
    from .tools.git import run_git
    done = run_git(("ls-files", "-z", *args), cwd, timeout=30)
    if done.error is not None or done.returncode != 0:
        return None
    return [p for p in str(done.stdout).split("\0") if p]


def scratch_candidates(cwd: Path, written: list[str], task: str = "") -> list[str]:
    """The files in *written* (paths relative to *cwd*) that the run created and
    git does not track, that no other file of *written* refers to by its module
    name, and that are not tests placed next to tests the project already
    tracks, and whose path or file name the *task* text does not name. Empty
    outside a git work tree."""
    cwd = near_path(cwd)
    existing = sorted({Path(p).as_posix() for p in written
                       if (cwd / p).is_file() and Path(p).suffix in _SCRATCH_SUFFIXES})
    if not existing:
        return []
    untracked = [p for p in _listed(cwd, "--others", "--exclude-standard", "--", *existing) or []
                 if not p.startswith("../")]
    if not untracked:
        return []
    tracked_tests_by_dir: set[str] = {
        Path(t).parent.as_posix() for t in _listed(cwd) or [] if test_file_kind(t)}
    texts = {p: _read(cwd / p) for p in existing}
    found = []
    for rel in untracked:
        if test_file_kind(rel) and Path(rel).parent.as_posix() in tracked_tests_by_dir:
            continue
        if task and (rel in task or Path(rel).name in task):
            continue
        stem = Path(rel).stem
        pattern = re.compile(rf"(?<![\w]){re.escape(stem)}(?![\w])")
        if any(stem in text and pattern.search(text) for other, text in texts.items() if other != rel):
            continue
        found.append(rel)
    return found


def scratch_feedback(files: list[str]) -> str:
    """The message that asks once about the new untracked files in *files*."""
    return (
        "[scratch files] This run created files that git does not track, that no other "
        "file you changed refers to, and that are not tests beside the project's own "
        "tests:\n" + "\n".join(f"- {f}" for f in files) + "\n"
        "If they are scratch (a debug script, a throwaway test, a check you ran once), "
        "delete them now. If one belongs to the change, say which and why in your "
        "answer, and carry on.")


@dataclass
class LintRun:
    """The outcome of :func:`run_lint`: *state* is ``clean`` (every program shows that it looked at the files),
    ``silent`` (one reported nothing and does not say which files it looks at), ``failed``,
    ``unavailable`` (no configured linter, or none could run) or ``unfinished``;
    *findings* are the reported problems with line and column numbers left out,
    *output* the linters' text about them, *tools* the linters that reported them. *broken* are those of the
    *findings* with which the code does not compile."""
    state: str
    tools: list = field(default_factory=list)
    findings: frozenset = frozenset()
    output: str = ""
    notes: list = field(default_factory=list)
    once: dict = field(default_factory=dict)        # of each linter its new lines about lines the task did not change
    broken: frozenset = frozenset()


def _bare(path: Path) -> str:
    """The text of the settings file *path*, that of a build file without its comments."""
    text = _read(path)
    if path.name.endswith((".xml", ".xml.dist", "proj")):
        return without(text, "<!--", "-->")
    return without_comments(text, IN_LINE) if ".gradle" in path.name else text


def _settings(cwd: Path, linter: languages.Linter, files: list[str]) -> str:
    """The text of every file that sets up *linter* for the *files*: in their folders and above, up to *cwd*, and what it
    ``reads`` also above *cwd*."""
    inside = dict.fromkeys(folder for file in files for folder in (cwd / file).parents if folder.is_relative_to(cwd))
    named = (*linter.files, *linter.sections, *linter.says)
    return "\n".join(_bare(path) for folder in (*inside, *cwd.parents) for name in (*(named if folder in inside else ()), *linter.reads)
                     for path in sorted(folder.glob(name)))


def _shared(cwd: Path) -> str:
    """The text of the build files that the modules of a Gradle build in *cwd* share."""
    return "\n".join(_bare(path) for place in ("buildSrc/src/main/*", "gradle") for path in sorted(cwd.glob(f"{place}/*.gradle*")))


def _all_settings(cwd: Path, linter: languages.Linter, files: list[str]) -> str:
    """:func:`_settings` for the *files* and for the other modules of the build, which *linter* loads too."""
    if linter.start == "maven":
        return "\n".join([*map(_bare, _poms(cwd)), *(_read(up / ".mvn" / "maven.config") for up in (cwd, *cwd.parents))])
    others = []
    if linter.start == "gradle":
        others = [f"{folder}/build.gradle" for folder in gradle_projects(cwd) or ()]
    elif linter.start == "dotnet":
        others = [path.relative_to(cwd).as_posix() for depth in ("*", "*/*") for path in cwd.glob(f"{depth}/*.??proj")]
    return _settings(cwd, linter, [*files, *others]) + (_shared(cwd) if linter.start == "gradle" else "")


def _poms(cwd: Path) -> list[Path]:
    """Each pom.xml of the Maven build in *cwd*: those of its modules, and their parents as far as they are on this machine."""
    top, left, seen = cwd.resolve(), [cwd / "pom.xml"], {}
    while left:
        pom = left.pop().resolve()
        if pom in seen or not pom.is_file():
            continue
        text = seen[pom] = _bare(pom)
        if pom.is_relative_to(top):
            left += [path if path.suffix == ".xml" else path / "pom.xml" for path in (
                pom.parent / name for name in re.findall(r"<module>\s*([^<\s]+)", text))]
        parent, ended, _ = text.partition("<parent>")[2].partition("</parent>")
        if ended:
            said = dict(re.findall(r"<(\w+)>\s*([^<\s]+)", parent))
            near, name, version = pom.parent / said.get("relativePath", ".."), said.get("artifactId", ""), said.get("version", "")
            left += [near / "pom.xml" if near.is_dir() else near, Path.home() / ".m2" / "repository" / said.get(
                "groupId", "").replace(".", "/") / name / version / f"{name}-{version}.pom"]
    return list(seen)


# A path below the build folder, as the settings of Gradle and Maven write it.
_IN_BUILD = re.compile(r"(?:\$\{(?:project\.)?(?:basedir|projectDir)\}/|\./)?(?:target|build)/|\$\{(?:project\.build\.directory|buildDir)\}/|\$\{checkstyle\.cache\.file\}$")


def _named_files(path: Path, linter: languages.Linter) -> Iterator[str]:
    """Yields what the settings file *path* gives as the file or folder of each of the ``reports`` of *linter*."""
    try:
        if path.suffix in (".xml", ".pom"):
            root = ElementTree.fromstring(path.read_bytes())
            plugin = re.compile(rf"\s*(?>[\w-]*?{linter.name.split(' ')[0]})[\w-]*plugin\s*$")
            for part in [root] if root.tag == "module" else [part for part in root.iter() if any(
                    child.tag.endswith("artifactId") and plugin.match(child.text or "") for child in part)]:
                for one in part.iter():
                    name, value = (one.get("name"), one.get("value")) if one.tag == "property" else (one.tag.rpartition("}")[2], one.text)
                    if name in linter.reports:
                        yield (value or "").strip()
            return
        section = linter.sections.get(path.name, linter.name)
        if path.suffix == ".toml":
            data = tomllib.loads(_read(path))
            for name in section.split("."):
                data = data[name]
        else:
            reader = configparser.RawConfigParser(strict=False)
            reader.read_string(_read(path))
            data = dict(reader[section])
        yield from (str(value) for key, value in data.items() if any(fnmatch(key, name) for name in linter.reports))
    except (ElementTree.ParseError, configparser.Error, ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError):
        return                                           # the program cannot read them either


def _writes_a_report(cwd: Path, linter: languages.Linter, settings: str) -> bool:
    """Whether the *settings* of *linter* have it write one of its ``reports`` outside of the build folders."""
    if linter.start in ("gradle", "maven"):
        rules = {"checkstyle.xml", *re.findall(r"(?<![\w.-])[\w.-]+\.xml", settings)}
        paths = [*(_poms(cwd) if linter.start == "maven" else ()), *(
            cwd / file for file in files_state(cwd, every=True) or () if file.rpartition("/")[2] in rules and not file.endswith("pom.xml"))]
    else:
        paths = [cwd / name for name in (*linter.files, *linter.sections)]
    return any(not _IN_BUILD.match(place := name.replace("\\", "/")) or ".." in place.split("/")
               for path in paths for name in _named_files(path, linter) if name)


def _has_section(text: str, name: str) -> bool:
    return re.search(rf"^[ \t]*\[{re.escape(name)}[\].]", text, re.MULTILINE) is not None


def _has_key(text: str, key: str) -> bool:
    try:
        data = json.loads(text or "{}")
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and key in data


def configured_linters(cwd: Path) -> list[str]:
    """The linters *cwd* configures, in the order of ``languages.LINTERS``. A
    linter counts only when the project has configuration for it."""
    cwd = near_path(cwd)
    modules = [cwd / folder for folder in gradle_projects(cwd.resolve()) or ()]
    return [linter.name for linter in languages.LINTERS
            if any((cwd / name).is_file() for name in linter.files)
            or linter.name == "dotnet build" and _has_dotnet_project(cwd)
            or any(_has_section(_read(cwd / file), name) for file, name in linter.sections.items())
            or any(_has_key(_read(cwd / file), key) for file, key in linter.keys.items())
            or any(re.search(line, text, re.MULTILINE) for file, line in linter.says.items() for text in (
                (*(_bare(folder / file) for folder in (cwd, *modules)), _shared(cwd)) if linter.start == "gradle" else (without(_bare(cwd / file), "<reporting>", "</reporting>"),)))]


_BY_NAME = {linter.name: linter for linter in languages.LINTERS}
# Ends with 4 when the pyright of this Python would have to download Node.
_NODE_FOR_PYRIGHT = ("import importlib.util as i, shutil, sys\nfrom pyright import node\nsys.exit(4 * (not i.find_spec("
                     "'nodejs_wheel') and not shutil.which('node') and not any(node.BINARIES_DIR.glob('node*'))))")


def _start_of(cwd: Path, linter: languages.Linter) -> Optional[list[str]]:
    """What starts *linter* in *cwd*, None when it is not there; for a module of Python that is not known yet.
    Starts nothing. Raises ``NotRunnable`` when it would have to be downloaded."""
    from .pyenv import find_any_python
    from .tools.diagnostics import find_ruff
    from .tools.shell import resolve_tool
    program, start, context = linter.name.split(" ")[0], linter.start, active_context()
    if start in ("gradle", "maven"):
        return offline_build(cwd, start)
    if start in ("vendor", "gem"):
        return php_ruby.linter_start(cwd, context, program)
    if start == "python" or start == "ruff" and not find_ruff():
        return [find_any_python(cwd).python or "", "-m", program]
    if start == "node":
        places = (cwd / "node_modules" / ".bin" / f"{program}{end}" for end in (".cmd", ".exe", ""))
        return next(([str(place)] for place in places if place.is_file()), None)
    exe = find_ruff() if start == "ruff" else (
        context.tool(linter.languages[0], start, cwd) if context is not None else None) or resolve_tool(start, cwd)
    if not exe and start == "pwsh" and sys.platform == "win32":        # Windows PowerShell reads the same
        exe = (context.tool(linter.languages[0], "powershell", cwd) if context is not None else None) or resolve_tool("powershell", cwd)
    return [exe] if exe else None


def project_linters(cwd: Path, files: Iterable[str] = ()) -> list[str]:
    """The configured linters of the project in *cwd*, of its parts and of those the *files* lie in that run code of the
    project (``Linter.code``) or are a program of it (``of_project``) and can be started."""
    from .langdetect import find_subprojects
    from .toolchains import of_project
    cwd = near_path(cwd).resolve()
    found = []
    for root in dict.fromkeys((cwd, *(cwd / part for part in find_subprojects(cwd)), *_by_part(cwd, list(files)))):
        for name in configured_linters(root):
            with contextlib.suppress(NotRunnable):
                start = _start_of(root, _BY_NAME[name])
                if start and (_BY_NAME[name].code == "always" or "-m" in start or of_project(start[0], cwd)):
                    found.append(name)
    return list(dict.fromkeys(found))


def _keeps_its_toolchain(cargo: str) -> None:
    """Raises ``NotRunnable`` when the program *cargo* is started through a rustup that downloads a missing toolchain
    without being asked: one older than 1.28.1, the first that heeds RUSTUP_AUTO_INSTALL."""
    for folder in dict.fromkeys((Path(cargo).parent, Path(cargo).resolve().parent)):
        rustup = folder / f"rustup{Path(cargo).suffix}"
        if rustup.is_file():
            done = subprocess.run([str(rustup), "--help"], capture_output=True, text=True, timeout=60, creationflags=_NO_WINDOW,
                                  env={**user_command_env(), **coder_command_mark()})
            version = re.match(r"\s*rustup (\d+)\.(\d+)\.(\d+)", f"{done.stdout or ''}")
            if version is None or tuple(map(int, version.groups())) < (1, 28, 1):
                raise NotRunnable("its rustup is older than 1.28.1 and could download a version of Rust by itself")


def _sdks_needed(cwd: Path, settings: str) -> list[str]:
    """The SDKs that ``dotnet build`` in *cwd*, with the text *settings* of its settings files, would first download."""
    return list(dict.fromkeys((*_missing_sdks(settings, cwd), *sdks_to_download(cwd))))


def sdks_to_fetch(cwd: Path, files: Iterable[str] = ()) -> list[str]:
    """The SDKs that ``dotnet build`` would first download in the project in *cwd*, in its parts and in those the *files*
    lie in."""
    from .langdetect import find_subprojects
    linter, cwd, found = _BY_NAME["dotnet build"], near_path(near_path(cwd).resolve()), []
    for root in dict.fromkeys((cwd, *(cwd / part for part in find_subprojects(cwd)), *_by_part(cwd, list(files)))):
        if linter.name in configured_linters(root):
            found += _sdks_needed(root, _all_settings(root, linter, []))
    return list(dict.fromkeys(found))


def sdk_source(cwd: Path) -> str:
    """Where NuGet takes the packages of the project in *cwd* from, in words: the project's package sources when a
    ``nuget.config`` in *cwd* or above names one or cannot be read as XML, else nuget.org."""
    cwd = near_path(cwd)
    for config in (config for up in (cwd, *cwd.parents) for config in up.glob("[Nn]u[Gg]et.[Cc]onfig")):
        try:
            nodes = ElementTree.fromstring(config.read_bytes()).iter()
            names = any(node.tag.lower() == "packagesources" and any(c.tag.lower() == "add" for c in node) for node in nodes)
        except (ElementTree.ParseError, LookupError, ValueError, OSError, RecursionError):
            names = True
        if names:
            return "the project's package sources"
    return "nuget.org"


def _tool_command(cwd: Path, name: str, files: list[str],
                  download: Optional[Callable[[list[str]], str]] = None) -> Optional[list[str]]:
    """The argv that runs linter *name* on *files*, without their names and its ``{words}`` not filled in, or None when the
    linter is not installed for this project. Raises ``NotRunnable`` when it would download something or change a file.
    *download* says for the SDKs that ``dotnet build`` would first download why it may not, "" when it may; without it
    it may not."""
    linter = _BY_NAME[name]
    start = _start_of(cwd, linter)
    if not start or not start[0]:
        return None
    builds_dotnet = name == "dotnet build"
    settings = _all_settings(cwd, linter, files) if linter.unless or linter.reports or builds_dotnet else ""
    if builds_dotnet:
        if sdks := _sdks_needed(cwd, settings):
            if why := download(sdks) if download else f"it would have to download {sdks[0]} first":
                raise NotRunnable(why)
        # A nuget.config of the project that moves the package folder leaves open what is there.
        moved = any(re.search("(?i)fallbackPackageFolders|globalPackagesFolder", _read(config))
                    for up in (cwd, *cwd.parents) for config in up.glob("[Nn]u[Gg]et.[Cc]onfig"))
        if moved and re.search(_BY_NAME["dotnet format"].unless[0][0], settings):
            raise NotRunnable(_BY_NAME["dotnet format"].unless[0][1])
    for pattern, why in linter.unless:
        if re.search(pattern, settings, re.MULTILINE):
            raise NotRunnable(why)
    if linter.reports and _writes_a_report(cwd, linter, settings):
        raise NotRunnable("its settings have it write a file into the project")
    if "RUSTUP_AUTO_INSTALL" in linter.env:
        _keeps_its_toolchain(start[0])
    folders = sorted({f"./{Path(f).parent.as_posix()}".removesuffix("/.") for f in files}) if linter.over == "folders" else ()
    argv = [*start, *linter.args, *folders]
    if "-m" not in start:
        return argv
    ask = ("-c", _NODE_FOR_PYRIGHT) if name == "pyright" else (*start[1:], "--version")
    probe = subprocess.run(
        [start[0], *ask], cwd=cwd, capture_output=True, text=True,
        timeout=60, creationflags=_NO_WINDOW,
        env={**user_command_env(), **coder_command_mark(), **linter.env})
    if name == "pyright" and probe.returncode == 4:
        raise NotRunnable("it would have to download Node first")
    if probe.returncode != 0:
        return None
    return argv


# The forms in which golangci-lint 2 writes a report besides the text.
_GO_REPORTS = ("json", "tab", "html", "checkstyle", "code-climate", "junit-xml", "teamcity", "sarif")


def _analysis(files: list[str]) -> str:
    """The PowerShell text that has PSScriptAnalyzer check *files* with the project's ``PSScriptAnalyzerSettings.psd1``, one line
    for each problem; what the parser cannot read is a problem also where those settings leave it out. Raises ``NotRunnable``
    when the names are too long for one command."""
    from .script_tests import _COMMAND_ROOM, _quoted
    named = ",".join(_quoted(f"./{file}") for file in files)
    # The lines go out as UTF-8 bytes: setting the console's encoding would change the console localm itself runs in.
    text = ("$ErrorActionPreference = 'Stop'; "
            "if (-not (Get-Module -ListAvailable PSScriptAnalyzer)) { 'PSScriptAnalyzer was not found'; exit 3 }; "
            "$lines = New-Object 'Collections.Generic.List[string]'; $unknown = 'TypeNotFound|ModuleNotFoundDuringParse'; "
            f"foreach ($f in @({named})) {{ $said = @(Invoke-ScriptAnalyzer -Path ([WildcardPattern]::Escape($f)) "
            "-Settings ./PSScriptAnalyzerSettings.psd1 | Where-Object { $_.RuleName -notmatch $unknown }); "
            "$said | ForEach-Object { $lines.Add(('{0}:{1}:{2}: {3}: {4} [{5}]' -f $f, [int]$_.Line, [int]$_.Column, $_.Severity, "
            "($_.Message -replace '\\s+', ' '), $_.RuleName)) }; "
            "if (-not ($said | Where-Object { \"$($_.Severity)\" -eq 'ParseError' })) { $errors = $null; "
            "[void][System.Management.Automation.Language.Parser]::ParseFile((Convert-Path -LiteralPath $f), [ref]$null, [ref]$errors); "
            "$errors | Where-Object { $_.ErrorId -notmatch $unknown } | ForEach-Object { $lines.Add(('{0}:{1}:{2}: ParseError: {3} [{4}]' "
            "-f $f, $_.Extent.StartLineNumber, $_.Extent.StartColumnNumber, ($_.Message -replace '\\s+', ' '), $_.ErrorId)) } } }; "
            f"$found = $lines.Count; $lines.Add('analyzed {len(files)} files'); "
            "$bytes = [Text.Encoding]::UTF8.GetBytes(($lines -join \"`n\") + \"`n\"); "
            "[Console]::OpenStandardOutput().Write($bytes, 0, $bytes.Length); if ($found) { exit 1 }")
    if len(text) > _COMMAND_ROOM:
        raise NotRunnable("there are too many files to name in one command")
    return text


def _filled(cwd: Path, argv: list[str], files: list[str]) -> list[str]:
    """*argv* with its ``{words}`` filled in: the first of the *files*, the edition of its Rust crate, the id of the
    execution that sets up Maven's checkstyle, where Go takes modules from, the options with which golangci-lint prints
    its report and writes none, patterns of the *files* for Spotless, the option that keeps Black from the cache its
    settings name, the settings for PHPStan, and the folder of ``compile_commands.json``."""
    file = files[0]
    def value(word: re.Match) -> str:
        if word.group(1) == "file":
            return file
        if word.group(1) == "ignored":      # shfmt leaves out what .editorconfig says to ignore only when told to
            return "--apply-ignore" if re.search(r"^[ \t]*ignore[ \t]*=[ \t]*true", _settings(cwd, _BY_NAME["shfmt"], files), re.MULTILINE) else ""
        if word.group(1) == "settings":
            return php_ruby.phpstan_settings(cwd)
        if word.group(1) == "refs":         # a tsconfig.json that only names other projects is checked with those
            return "-b" if re.search(r'"references"\s*:', _read(cwd / "tsconfig.json")) else ""
        if word.group(1) == "build":
            if not (folders := configured_cmake_dirs(cwd)):
                raise NotRunnable("it needs a configured build folder; run_tests makes one")
            made = (folders[0] / "CMakeCache.txt").stat().st_mtime
            if "ExternalProject_Add" in _read(cwd / "CMakeLists.txt") or any(
                    path.is_file() and path.stat().st_mtime > made and _fetches(path) for path in (cwd / name for name in ("CMakeLists.txt", *files))):
                raise NotRunnable("a build file fetches code from elsewhere")
            return folders[0].relative_to(cwd).as_posix()
        if word.group(1) == "edition":
            crates = "\n".join(_read(folder / "Cargo.toml") for folder in (cwd / file).parents)
            named = re.search(r"^[ \t]*edition\s*=\s*[\"'](\d+)", crates, re.MULTILINE)
            return named.group(1) if named else "2015"
        if word.group(1) == "modules":
            return "vendor" if (cwd / "vendor" / "modules.txt").is_file() else "readonly"
        if word.group(1) == "patterns":
            return ",".join(map(_pattern, files))
        if word.group(1) == "analyze":
            return _analysis(files)
        if word.group(1) == "cache":
            cache = replace(_BY_NAME["black"], reports=("cache[-_]dir",))
            return "--no-cache" if any([*_named_files(folder / "pyproject.toml", cache)] for folder in (cwd / file).parents
                                       if folder.is_relative_to(cwd)) else ""
        if word.group(1) == "reports":
            settings = _settings(cwd, _BY_NAME["golangci-lint"], files)
            return "\0".join(("--output.text.path=stdout", *(f"--output.{form}.path=" for form in _GO_REPORTS)) if re.search(
                r"^[ \t{]*[\"']?version[\"']?[ \t]*[:=][ \t]*[\"']?2", settings, re.MULTILINE) else ("--out-format=colored-line-number",))
        if word.group(1) == "execution":
            plugin = _bare(cwd / "pom.xml").partition("maven-checkstyle-plugin")[2].partition("</plugin>")[0]
            own = [part for part in plugin.split("<execution>")[1:] if re.search(r"<goal>\s*check\s*<", part)]
            named = re.search(r"<id>\s*([^<\s]+)", own[0]) if own else None
            return f"@{named.group(1) if named else 'default'}" if own else ""
        found = [path for place in ("", "*/", "out/build/*/") for path in sorted(cwd.glob(f"{place}compile_commands.json"))]
        if not found:
            raise NotRunnable("it needs compile_commands.json, which the build of this project has not written")
        if re.search(languages.WRITTEN_BY_CLANG, found[0].read_text(encoding="utf-8", errors="replace")):
            raise NotRunnable("compile_commands.json has it write a file")
        return str(found[0].parent)
    # Every word is filled in one pass, so no file name that was put in is read as a word.
    return [part for arg in argv for part in re.sub(
        r"\{(file|ignored|settings|refs|build|edition|execution|modules|patterns|reports|cache|database|analyze)\}", value, arg).split("\0") if part]


def _pattern(name: str) -> str:
    """What Spotless finds the file *name* by."""
    return ".*" + r"[/\\]".join(map(re.escape, name.split("/")))


# cmd.exe takes 8191 characters.
_MAX_LINE = 7500


def _parts(linter: languages.Linter, command: list[str], files: list[str]) -> list[list[str]]:
    """The *files* as *linter* gets them, one start each: every file alone, or as many as fit behind *command*."""
    if linter.formats or linter.over == "each":
        return [[file] for file in files]
    if linter.over != "files" and "{patterns}" not in "".join(command):
        return [files]
    parts: list[list[str]] = []
    length = 0
    for file in files:
        more = len(file if linter.over == "files" else _pattern(file)) + 3
        if not parts or length + more > _MAX_LINE:
            parts.append([])
            length = sum(len(word) + 3 for word in command)
        parts[-1].append(file)
        length += more
    return parts


class _Stopped(Exception):
    """The person stopped the run."""


class _SwitchedOff(Exception):
    """The person switched running off."""


def _run(cwd: Path, linter: languages.Linter, argv: list[str], cancel, may_start, text: str = ""):
    """The finished run of *argv* with *text* as its input. Raises ``NotRunnable`` when it did not start,
    ``TimeoutError`` when it went silent, :class:`_Stopped` when *cancel* ended it, and :class:`_SwitchedOff`, without
    a start, when *may_start* says no."""
    if may_start is not None and not may_start():
        raise _SwitchedOff("running was switched off")
    from .tools.base import run_subprocess
    from .tools.shell import _launch_form
    java = _java_env(active_context(), cwd) if linter.start in ("gradle", "maven") else {}
    env = {name: value for name, value in os.environ.items() if not linter.gets or name.upper() in linter.gets}
    with tempfile.TemporaryFile() as given:
        given.write(text.encode("utf-8"))
        given.seek(0)
        done = run_subprocess(_launch_form(argv), cwd, timeout=None, cancel=cancel, stdin=given,
                              idle_timeout=LINT_IDLE_TIMEOUT_S, env={**env, **linter.env, **java})
    if done.cancelled:
        raise _Stopped
    if done.not_found or done.error is not None:
        raise NotRunnable(done.error or "it did not start")
    if done.timed_out:
        raise TimeoutError(f"it printed nothing for {LINT_IDLE_TIMEOUT_S:.0f}s and was stopped")
    return done


def _why(text: str) -> str:
    """What the output *text* of a linter that named no problem says about itself, in one line."""
    line = telling_line(re.sub(r"(?<! ) {2,}", " ", text))
    return f"it would have to download something first ({line})" if NOT_FETCHED.search(text) else line


def _reported(linter: languages.Linter, text: str, patterns: tuple[str, ...] = ()):
    """Yields ``(file, problem, the lines that say so, the match)`` of each problem in the output *text* of *linter*, or
    of what the *patterns* find."""
    heads = [(m.start(), m.group(0)) for m in re.finditer(r"^(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+$", text, re.MULTILINE)]
    for pattern in patterns or linter.finding:
        for found in re.finditer(pattern, text, re.MULTILINE):
            said, lines = found.groupdict(), found.group(0).strip()
            above = max((head for head in heads if head[0] < found.start()), default=(0, ""))[1]
            problem = " ".join(filter(None, (said.get("rule"), said.get("rest")))) or "has format problems"
            yield said.get("file") or above, problem, lines if said.get("file") else f"{above}:{lines}", found


# What a build prints ahead of the output of a module, with the name of that module.
_MODULE = {"gradle": re.compile(r"(?:^> Task |for task ')(\S*?):\w+(?=[' \n]|$)", re.MULTILINE),
           "maven": re.compile(r"(?:^\[INFO\] --- .* @ |on project )([\w.-]+)(?= ---|:)", re.MULTILINE)}


def _module(cwd: Path, kind: str, file: str) -> tuple[Path, str]:
    """The folder of the module of a *kind* build (``gradle``, ``maven``) that *file* lies in, and what the build calls it."""
    folder = cwd / (module_of(cwd, kind, file) or ".")
    if kind == "maven":
        named = re.search(r"<artifactId>\s*([^<\s]+)", without(_bare(folder / "pom.xml"), "<parent>", "</parent>"))
        return folder, named.group(1) if named else ""
    top = next((up for up in (cwd, *cwd.parents) if any((up / f"settings.gradle{end}").is_file() for end in ("", ".kts"))), cwd)
    projects = {top / below: name for below, name in (gradle_projects(top) or {}).items()}
    folder = next((up for up in (cwd / file).parents if up in projects), folder)
    return folder, projects.get(folder, "".join(f":{part}" for part in folder.relative_to(top).parts))


# Why nothing is known of a file for which a linter that does not name the files it looks at reported nothing.
_SILENT = "it does not say which files it looks at"
# The same of a file that stands in a line no pattern read; that line follows.
_UNREAD = "it names this file in a line that cannot be read: "
_NAMED = re.compile(r"^[ \t]*(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+):\d+(?!(?::\d+)*\W*note\b)\D.*$", re.MULTILINE)


def _same(path: Path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _sets_up(linter: languages.Linter, file: str) -> bool:
    return any(fnmatch(Path(file).name, name) for name in (*linter.files, *linter.reads))


def _redeclared(cwd: Path, linter: languages.Linter, files: list[str], before) -> Optional[re.Pattern]:
    """What finds a name whose declaration the change of the *files* added, took away or wrote another way, or the class
    around it. None, for any name, when a build file changed or a text cannot be read; *before* as in :func:`run_lint`."""
    from . import outline, uses
    names: set[str] = set()
    for file in files:
        sides: list[set] = []
        for text in (before(file) if before else None, _read(cwd / file)):
            ending = Path(file).suffix.lower()
            if text is None or _sets_up(linter, file) or (found := uses.declared(text.encode("utf-8"), ending, lambda: False, 2)) is None:
                return None
            heads = {("", entry.name, entry.text) for entry in outline.outline_source(text, ending).entries}
            listed = {name for _, name, _ in heads}
            sides.append(heads | {(owner, name, "" if name in listed else "\n".join(
                line.strip() for line in text.splitlines() if re.search(rf"\b{re.escape(name)}\b", line))) for owner, name, _ in found[0]})
        names |= {word for owner, name, _ in sides[0] ^ sides[1] for word in (owner, name) if word}
    return re.compile(rf"\b(?:{'|'.join(map(re.escape, sorted(names)))})\b" if names else r"(?!)")


def _breaks(cwd: Path, linter: languages.Linter, path: Path, files: list[str], uses: Optional[re.Pattern]) -> bool:
    """Whether a problem a compile check names in *path*, no file of the *files*, counts: for a check that builds when it
    *uses* what changed (:func:`_redeclared`)."""
    if not path.resolve().is_relative_to(cwd.resolve()):
        return False
    if linter.compiles == "build":
        return uses is None or bool(uses.search(_read(path)))
    return not _SKIPPED_DIRS & {*path.resolve().relative_to(cwd.resolve()).parts} and any(
        Path(file).name in linter.files or _js_patterns(file)[1].search(_read(path)) for file in files)


def _judged(cwd: Path, linter: languages.Linter, code: Optional[int], text: str, files: list[str],
            before=None) -> tuple[list[tuple], dict[str, str], list[str]]:
    """What *linter*, which ended with *code* and printed *text*, reports for *files*: file, line, problem and text, then
    ``{file: reason}`` of those that are not known to be clean, then those with a problem that the settings of the project
    let pass. Raises ``NotRunnable`` with the reason when it checked none."""
    def meant(named: str, at: int) -> Path:
        """The file that *named* at the place *at* of the output is."""
        named = re.sub(r"^/(?=[A-Za-z]:/)", "", named)                # Maven and Kotlin on Windows
        path = Path(named if "%" not in named or exists(named) else unquote(named))
        mark = next((m.group(1) for m in reversed(marks) if m.start() <= at), None)
        if path.root or mark is None:
            if not path.root and not exists(cwd / path) and any(f.endswith(f"/{path.as_posix()}") for f in files):
                raise NotRunnable(f"it names {named}, and it is not clear in which folder")
            return next((base / path for base in (top, cwd) if exists(base / path)), top / path)
        folder = next((folder for folder, name in modules.values() if name == mark), None)
        if folder is None:
            return cwd / mark.strip(":").replace(":", "/") / path
        fits = [p for p in folder.rglob(named) if not _SKIPPED_DIRS & {*p.relative_to(folder).parts}] if path.name == named else []
        if len(fits) > 1:
            raise NotRunnable(f"it names {named}, and {len(fits)} files are called so")
        return fits[0] if fits else folder / path
    text, settings, units = _ANSI.sub("", text), _settings(cwd, linter, files), []
    if linter.units:
        units, text = re.findall(linter.units, text, re.MULTILINE), re.sub(linter.units, "", text, flags=re.MULTILINE)
    for pattern, reason in linter.instead:
        if re.search(pattern, text):
            raise NotRunnable(reason)
    marks = [*_MODULE[linter.start].finditer(text)] if linter.start in _MODULE else []
    modules = {f: _module(cwd, linter.start, f) for f in files} if linter.start in _MODULE else {}
    top = next((up for up in (cwd, *cwd.parents) if linter.start == "cargo" and re.search(       # the workspace names the files
        r"^[ \t]*\[workspace\b", _read(up / "Cargo.toml"), re.MULTILINE)), cwd)
    mine, found, passed, elsewhere, gone = {_same(cwd / f): f for f in files}, {}, [], [], ""
    changed = _redeclared(cwd, linter, files, before) if linter.compiles == "build" and code != 0 else None
    read, unread = set(), {}
    for named, problem, lines, match in _reported(linter, text):
        read.add(match.start("file") if "file" in match.groupdict() else match.start())
        path = meant(named, match.start())
        file = mine.get(_same(path))
        if file is None and path.name in linter.files and not problem.lower().startswith("warning"):
            raise NotRunnable(f"its settings in {path.name} cannot be used: {problem}")
        if match.groupdict().get("mild") and not re.search(linter.strict, settings):
            continue
        if file is None and linter.compiles and exists(path) and _breaks(cwd, linter, path, files, changed):
            file = path.resolve().relative_to(cwd.resolve()).as_posix()
        if file is None:
            elsewhere.append(f"{named}: {problem}")
            gone = gone if exists(path) else named
        elif code != 0 or linter.warns:
            found[file, int(match.groupdict().get("line") or 0), problem, lines] = None
        else:
            passed.append(file)
    idle = re.search(rf"^.*(?:{linter.idle}).*$", text, re.MULTILINE) if linter.idle else None
    if idle and (idle.groupdict().get("own") or "\0") not in settings:
        raise NotRunnable(_why(idle.group(0)))
    ended = re.search(rf"^.*(?:{linter.stops}).*$", text, re.MULTILINE) if linter.stops else None
    skips = [*_reported(linter, text, (linter.skips,))] if linter.skips else []
    read |= {match.start("file") if "file" in match.groupdict() else match.start() for *_, match in skips}
    skipped = {mine.get(_same(meant(named, match.start())), ""): f"it leaves this file out ({why})" for named, why, _, match in skips}
    if code != 0 and linter.compiles == "build" and elsewhere and not (found or gone):
        raise NotRunnable(f"the code does not compile, in files this task did not change: {'; '.join([*dict.fromkeys(elsewhere)][:3])}")
    for line in () if linter.builds or linter.compiles else _NAMED.finditer(text):                # a build prints lines of its compiler too
        if line.start("file") not in read and (file := mine.get(_same(meant(line.group("file"), line.start())))):
            unread.setdefault(file, _UNREAD + line.group(0).strip()[:200])
    if code != 0 and not (found or elsewhere or skipped or ended or unread):
        raise NotRunnable(_why(text) if text.strip() else f"it ended with exit code {code} and said nothing")
    left = dict.fromkeys(files, _why(ended.group(0))) if ended else dict.fromkeys(
        files, f"it names {gone}, and there is no such file") if gone else {} if linter.compiles else {
        **_not_shown(cwd, linter, text, dict.fromkeys([folder for folder, _ in modules.values()] or [top]), files, units), **skipped}
    left |= unread
    with_problem = {*passed, *(file for file, *_ in found)}
    return ([*found], {file: why for file, why in left.items() if file in files and file not in with_problem}, sorted({*passed}))


_OUTSIDE = -2.0                          # the time of what cargo built for a crate that is no part of the workspace


def _not_shown(cwd: Path, linter: languages.Linter, text: str, folders: dict[Path, None], files: list[str], units: list[str]) -> dict[str, str]:
    """``{file: reason}`` of the *files* for which neither the output *text* of *linter* nor what it wrote into the build
    folders of *folders* since the last change, nor for Rust its *units* and the lists beside them, which cargo keeps up to
    date, shows that it looked at them. Clippy looks at the crates of the workspace alone: the one in *cwd*, and those of
    which cargo builds the tests or checks a program or an example. A build that broke off does not show the others."""
    if linter.count:
        numbers = [int(found.groupdict().get("count") or 1) for found in re.finditer(linter.count, text, re.MULTILINE)]
        return {} if sum(numbers) >= len(files) else dict.fromkeys(
            files, f"it looked at {sum(numbers)} of {len(files)} files" if numbers else _SILENT)
    changed = max((cwd / file).stat().st_mtime for file in files) if linter.record else 0.0
    said = [(0.0, cwd, text)] if linter.names and not (linter.record or linter.units) else [
        (path.stat().st_mtime, folder, path.read_text(encoding="utf-8", errors="replace"))
        for folder in folders for place in linter.record for path in folder.glob(place)]
    told = [*map(loads, units)]
    built = [unit for unit in told if "filenames" in unit]
    members = {unit["package_id"] for unit in built if unit["profile"]["test"] or _same(Path(unit["manifest_path"])) == _same(cwd / "Cargo.toml")
               or not {"bin", "example"}.isdisjoint(unit["target"]["kind"]) and any(name.endswith(".rmeta") for name in unit["filenames"])}
    others = {unit["package_id"] for unit in built if unit["target"].get("test") and any(line.get("success") for line in told)} - members
    for unit in built:
        lists = [path for name in unit["filenames"] for path in (
            Path(name).parent.glob("*.d") if "custom-build" in unit["target"]["kind"] else
            [Path(name).with_name(Path(name).stem.removeprefix("lib") + ".d")] if name.endswith(".rmeta") else ())]
        at = float("inf") if unit["package_id"] in members else _OUTSIDE if unit["package_id"] in others else -1.0
        said += [(at, folder, "\n".join((f"{unit['target']['src_path']}:", *map(_read, lists)))) for folder in folders]
    named: dict[str, float] = {}
    for time, folder, listed in said:
        for found in re.finditer(linter.names, listed, re.MULTILINE):
            path = _same(folder / html.unescape(found.group("file")).replace("\\ ", " "))
            named[path] = max(time, named.get(path, time))
    times = {file: named.get(_same(cwd / file)) for file in files}
    return {file: "its crate is no part of the workspace" if time == _OUTSIDE else _SILENT if time is not None or not any(at >= changed for at, *_ in said) else "it is not among the files it looked at"
            for file, time in times.items() if time is None or time < changed}


def _difference(now: list[str], want: list[str]) -> tuple[int, list[str]]:
    """How many lines differ, and the first places where they do with both sides; it says how much it leaves out."""
    places = [part[1:] for part in difflib.SequenceMatcher(None, now, want).get_opcodes() if part[0] != "equal"]
    shown = []
    for a, b, c, d in places[:_MAX_PLACES]:
        shown.append(f"from line {a + 1}:")
        for sign, side in (("-", now[a:b]), ("+", want[c:d])):
            shown += [sign + line for line in side[:_MAX_SIDE]]
            shown += [f"  ({len(side) - _MAX_SIDE} more lines with {sign} here)"] if len(side) > _MAX_SIDE else []
    shown += [f"({len(places) - _MAX_PLACES} more places are not shown)"] if len(places) > _MAX_PLACES else []
    return sum(max(b - a, d - c) for a, b, c, d in places), shown


def _ill_formatted(cwd: Path, linter: languages.Linter, argv: list[str], file: str, before, cancel, may_start) -> dict[str, str]:
    """``{problem: lines}`` when the formatter *argv* would write *file* another way, empty when not, or when it would
    also have written its text *before* the task another way. Raises ``NotRunnable`` when it gives no answer, or gives
    back unchanged even the text with empty lines at its end."""
    def lines(text: str) -> list[str]:
        return text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")

    def wanted(text: str) -> list[str]:
        done = _run(cwd if "{file}" in "".join(linter.args) else (cwd / file).parent, linter, argv, cancel, may_start, text)
        said = _ANSI.sub("", f"{done.stderr or ''}")
        if done.returncode != 0:
            raise NotRunnable(_why(said) if said.strip() else f"it ended with exit code {done.returncode} and said nothing")
        if text.strip() and not f"{done.stdout or ''}".strip():
            raise NotRunnable("it gives no text back for this file, so it does not format it")
        return lines(f"{done.stdout or ''}")
    now = (cwd / file).read_bytes().decode("utf-8")
    if (want := wanted(now)) == lines(now):
        if wanted(spoiled := now + "\n\n\n") == lines(spoiled):
            raise NotRunnable("it gives every text of this file back as it is, so it does not format it")
        return {}
    old = before(file) if before else ""
    if old is None:
        raise NotRunnable("its text before the task is not known")
    with contextlib.suppress(NotRunnable):
        if old and wanted(old) != lines(old):
            return {}
    number, shown = _difference(lines(now), want)
    problem = f"{file}: not formatted the way {linter.name} wants it (lines that differ: {number})"
    return {problem: "\n".join([f"{problem}, - your line, + its line", *shown])}


def _untouched(spots: list, start: str, text: str, whole: bool, last: tuple) -> tuple[tuple, list]:
    """A look at a file that had *start* before the task and has *text*: text and problems of the first look that no compile
    error cut short (*whole*), else of this one and those before it; *text*; the *spots* in lines the task did not change that
    this look had too; those of them that *last* did not name. Then the other *spots*, which count."""
    old, was, now = (re.findall(r"[^\n]*\n|[^\n]+", one.replace("\r\n", "\n")) for one in (start, last[0], text))
    said, same, then = [(line, re.sub(r"\bline \d+", "line", problem)) for line, problem, _ in spots], line_map(old, now), line_map(was, now)
    still = [n for n, (line, _) in enumerate(said) if line - 1 in same]
    new = {still[n] for n in not_there([said[n] for n in still], last[1], was, now, then)}
    left = [n for n in still if not last[2] or n not in new]
    named = [said[n] for n in still] + [(row + 1, words) for line, words in last[1] for row, at in then.items() if at == line - 1 and (row + 1, words) not in said]
    return ((*(last[:3] if last[2] else (text, named, whole)), text, [spots[n][1] for n in left], [spots[n][2] for n in left if n in new]), [
        spot for n, spot in enumerate(spots) if n not in left])


def untouched_left(cwd: Path, kept: dict) -> list[Said]:
    """The lines of the answer about the problems of *kept* that do not count, of files that are as the last look saw them."""
    left = {by: sorted(f"{file}: {problem}" for (name, file), look in kept.items() if name == by
                       and look[3] == run_baseline.snapshot(cwd, {file: {}})[file] for problem in look[4]) for by, _ in kept}
    return [Said(f"\n\n[lint] {name} names {len(said)} problem{'s'[:len(said) != 1]} in lines this task did not change: {'; '.join(said[:5])}",
                 code="lint_left", name=name, count=len(said), problems="; ".join(said[:5])) for name, said in left.items() if said]


def _checked(cwd: Path, linter: languages.Linter, command: list[str], files: list[str], before, cancel, may_start, task, looks) -> tuple[dict, list, list]:
    """Runs *command*, the start of *linter*, over *files*: its problems with their lines, the states of :class:`LintRun`
    of its runs, and the notes. Raises :class:`_Stopped` when *cancel* ends it. *looks* gets each :func:`_untouched`."""
    name, found, states, notes = linter.name, {}, [], []
    unknown: dict[str, str] = {}
    let_pass: list[str] = []
    for part in _parts(linter, command, files):
        try:
            if cancel is not None and cancel():
                raise _Stopped
            argv = [*_filled(cwd, command, part), *(part if linter.over in ("files", "each") and not linter.formats else ())]
            if linter.formats:
                here, left, passed = _ill_formatted(cwd, linter, argv, part[0], before, cancel, may_start), {}, []
            else:
                done = _run(cwd, linter, argv, cancel, may_start)
                spots, left, passed = _judged(cwd, linter, done.returncode, text := _ANSI.sub("", f"{done.stdout or ''}\n{done.stderr or ''}"), part, before)
                here, whole = {}, not (linter.stops and re.search(linter.stops, text, re.MULTILINE))
                for file in dict.fromkeys([*part, *(spot[0] for spot in spots)]):
                    mine, now = [spot[1:] for spot in spots if spot[0] == file], run_baseline.snapshot(cwd, {file: {}})[file]
                    if not linter.compiles and left.get(file, _SILENT) == _SILENT and now and (start := task[0](file)) and not re.search(r"\r(?!\n)", f"{start} {now}"):
                        looks[name, file], mine = _untouched(mine, start, now, whole, task[1].get((name, file), ("", [], False)))
                    for _, problem, lines in mine:
                        here[f"{file}: {problem}"] = "\n".join(filter(None, (here.get(f"{file}: {problem}"), lines)))
            found |= here
            states += [*(["clean"] if len(left) < len(part) else []), *(["silent"] if _SILENT in left.values() else [])]
            unknown |= left
            let_pass += passed
        except (NotRunnable, _SwitchedOff, OSError, ValueError) as e:
            states += ["unfinished"] if isinstance(e, TimeoutError) else []
            unknown |= dict.fromkeys(part, str(e))
    for why, those in grouped([*unknown], unknown.__getitem__).items():
        notes.append(Said(f"{name} reported nothing for {', '.join(those)}; {why}", code="lint_silent", name=name, files=", ".join(those)) if why == _SILENT
                     else f"{name} names {', '.join(those)} in a line that cannot be read: {why.removeprefix(_UNREAD)}" if why.startswith(_UNREAD)
                     else Said(f"{name} did not check {', '.join(those)}: {why}", code="lint_skipped", name=name, files=", ".join(those), why=why))
    if let_pass:
        notes.append(f"{name} names problems in {', '.join(let_pass)} that the settings of the project let pass")
    return found, states, notes


class Watch:
    """What :func:`run_lint` keeps from one run to the next: the files of the project as :meth:`look` saw them last, the
    linters during which one changed (*changed*), and those that are not started again (*barred*)."""
    _MAX_BYTES = 20_000_000              # of a larger file only the size and the time are compared
    _MOST_BYTES = 1_000_000_000          # what one look reads; of the rest too

    def __init__(self) -> None:
        self.changed: set[str] = set()
        self.barred: set[str] = set()
        self._seen: dict[Path, tuple[tuple[int, int], object]] = {}

    def look(self, cwd: Path, cancel: Optional[Callable[[], bool]] = None) -> Optional[dict[str, object]]:
        """``{file: what stands for its content}`` of the project in *cwd*, None when it has too many files or git does
        not answer. Reads only the files whose size or time is not the one of the last look. Raises :class:`_Stopped`
        when *cancel* ends it."""
        state = files_state(cwd, every=True)
        if state is None:
            return None
        last, now, left = self._seen, {}, self._MOST_BYTES
        for file, stamp in state.items():
            path = cwd / file
            seen = last.get(path)
            if not seen or seen[0] != stamp:
                if cancel is not None and cancel():
                    raise _Stopped
                fits = stamp[0] <= min(self._MAX_BYTES, left)
                left -= stamp[0] if fits else 0
                seen = stamp, self._content(path, stamp) if fits else stamp
            now[path] = seen
        self._seen = now
        return {file: now[cwd / file][1] for file in state}

    def _content(self, path: Path, stamp: tuple[int, int]) -> object:
        with contextlib.suppress(OSError):
            return hashlib.blake2b(path.read_bytes(), digest_size=16).digest()
        return stamp


def _keep(cwd: Path, linter: languages.Linter, state: Optional[dict], watch: Watch) -> Callable[[], list[str]]:
    """What puts back the files that *linter* writes by itself (``Linter.puts_back``), those of the *state* of the project, new
    ones, and a fixed name in *cwd* and the folders of the workspace above it. It returns the names of those it cannot."""
    def new_or_known(files) -> list[Path]:
        return [cwd / file for file in files or () if any(fnmatch(Path(file).name, pattern) for pattern in linter.puts_back)]
    held: dict[Path, Optional[bytes]] = {}
    for path in [*new_or_known(state), *(up / name for name in linter.puts_back if "*" not in name
                                         for up in (cwd, *cwd.parents) if up == cwd or (up / "Cargo.toml").is_file())]:
        with contextlib.suppress(OSError):
            held[path] = path.read_bytes() if path.is_file() else None

    def put_back() -> list[str]:
        stuck, new = [], new_or_known((watch.look(cwd) or {}).keys() - state.keys()) if linter.puts_back and state is not None else []
        for path, was in (dict.fromkeys(new) | held).items():
            try:
                if was is None:
                    path.unlink(missing_ok=True)
                elif not path.is_file() or path.read_bytes() != was:
                    path.write_bytes(was)
            except OSError:
                stuck.append(path.name)
        return stuck
    return put_back


def run_lint(cwd: Path, files: list[str],
             cancel: Optional[Callable[[], bool]] = None,
             started: Optional[Callable[[str, list[str]], None]] = None,
             before: Optional[Callable[[str], Optional[str]]] = None, watch: Optional[Watch] = None,
             wrote: Optional[Callable[[str, list[str]], None]] = None,
             may_start: Optional[Callable[[], bool]] = None, compiled: bool = False,
             only: Optional[dict[str, list[str]]] = None,
             task: tuple[Callable[[str], Optional[str]], dict] = (lambda rel: None, {}),
             download: Optional[Callable[[list[str]], str]] = None) -> LintRun:
    """Run each linter *cwd* configures, or those of *only* with the files of each, over the files in *files* it reads
    (relative to *cwd*, see :func:`_concerns`), for its findings in these files. A linter that is not installed
    or that stops without naming a problem is left out with a note in *notes*,
    and never counts as a failure of the change. *started* gets each linter's
    name and files right before it runs. With *compiled* a whole green test run has built the change, and no check that
    builds runs. No program starts once *may_start* says no. *before* gives the text of a file
    before the task, "" for a new one and None when it is not known. A stop by *cancel* ends the whole run, ``unfinished``.
    *task* has the same for the linters that are no formatter, and what the earlier runs of the task saw (:func:`_untouched`).
    *download* is that of :func:`_tool_command`.

    The files of the project are compared before and after each linter, however it ended. Those that changed, appeared
    or went are named, and *wrote* gets its name and them. What it found does not count when it was asked about one of
    them. With the same *watch* it is not started again then, and not after the second time files changed."""
    cwd, watch = near_path(cwd), watch or Watch()
    run = LintRun(state="unavailable")
    outputs, states, state, seen = [], [], None, {}
    linters = [*(configured_linters(cwd) if only is None else only)]
    for name in linters:
        linter, stopped = _BY_NAME[name], False
        mine = sorted({Path(f).as_posix() for f in (files if only is None else only[name]) if _concerns(cwd, linter, f)})
        if linter.start == "vendor" and (out := {file: why for file in mine if (why := php_ruby.left_out(cwd, name, file))}):
            mine = [file for file in mine if file not in out]
            run.notes += [Said(f"{name} did not check {', '.join(those)}: {why}", code="lint_skipped", name=name, files=", ".join(those), why=why)
                          for why, those in grouped([*out], out.__getitem__).items()]
        if not mine or compiled and linter.compiles == "build":
            continue
        if name in watch.barred:
            why = "files changed while it ran earlier in this session, so it is not started again"
            run.notes.append(Said(f"{name} did not check {', '.join(mine)}: {why}", code="lint_skipped", name=name, files=", ".join(mine), why=why))
            continue
        if may_start is not None and not may_start():
            run.notes.append(Said(f"{name} was not started: running was switched off", code="lint_off", name=name))
            continue
        try:
            command = _tool_command(cwd, name, mine, download)
            if command is None:
                raise NotRunnable(f"it is configured but not installed for this project.{comes_from(_BY_NAME[name].start)}".rstrip("."))
        except (NotRunnable, OSError, subprocess.SubprocessError) as e:
            run.notes.append(Said(f"{name} did not check {', '.join(mine)}: {e}", code="lint_skipped", name=name, files=", ".join(mine), why=str(e)))
            continue
        if started is not None:
            started(name, mine)
        try:
            state = watch.look(cwd, cancel) if state is None else state
        except _Stopped:
            run.notes.append(f"stopped before {name} ran")
            run.state = "unfinished"
            return run
        put_back, asked, looks = _keep(cwd, linter, state, watch), False, {}
        try:
            found, said, notes = _checked(cwd, linter, command, mine, before, cancel, may_start, task, looks)
        except _Stopped:
            found, said, notes, stopped = {}, [], [f"stopped while {name} ran"], True
        finally:
            stuck = put_back()
            now = watch.look(cwd)
            built = configured_cmake_dirs(cwd) if linter.name == "CMake build" else []
            changed = [] if state is None or now is None else sorted(
                file for file in state.keys() | now.keys()
                if state.get(file) != now.get(file) and not any((cwd / file).is_relative_to(folder) for folder in built))
            if changed:
                asked = not {*mine}.isdisjoint(changed)
                (watch.barred if asked or name in watch.changed else watch.changed).add(name)
                if wrote is not None:
                    wrote(name, changed)
        if stuck:
            notes.append(f"{name} wrote {', '.join(stuck)}, and that could not be put back")
        if state is None or now is None:
            notes.append(f"whether files changed while {name} ran is not known: the project has too many, or git did not answer")
        elif changed:
            if asked:
                found, said, notes, looks = {}, [], notes[:stopped], {}
            notes.append(f"files changed while {name} ran: {', '.join(changed[:5])}{f' and {len(changed) - 5} more' if len(changed) > 5 else ''}."
                         + (" It was asked about one of them, so what it found does not count." if asked else "")
                         + (" It is not started again in this session." if name in watch.barred else ""))
        state, seen = now, seen | looks
        run.notes += notes
        states += said
        if stopped:
            run.state = "unfinished"
            return run
        if found:
            run.tools.append(name)
            states.append("failed")
            outputs.append(f"{name}:\n" + "\n".join(found.values()))
            run.findings |= frozenset(found)
            run.broken |= frozenset(found if linter.compiles == "build" else ())
    task[1].update(seen)
    run.once = {name: new for name in linters if (new := [said for (by, _), look in seen.items() if by == name for said in look[5]])}
    run.output = "\n\n".join(outputs)
    run.state = next((state for state in ("failed", "unfinished", "silent", "clean") if state in states), "unavailable")
    return run


def _concerns(cwd: Path, linter: languages.Linter, file: str) -> bool:
    """Whether *linter* looks at a changed *file*: a file of its languages that is there, and for a compile check also
    one that is gone and a build file."""
    lang = languages.of_file(file)
    return bool(lang) and lang.name in linter.languages and bool(linter.compiles or (cwd / file).is_file()) or bool(
        linter.compiles) and _sets_up(linter, file)


def _whole(cwd: Path, name: str, part: Path) -> Path:
    """The folder up to *cwd* in which the check *name* builds the *part* with what uses it: that of the cargo workspace it
    is a member of, or of the .NET solution that names its project; else the *part*."""
    for up in [up for up in (part, *part.parents) if up.is_relative_to(cwd)]:
        if name == "cargo check" and _has_section(text := _read(up / "Cargo.toml"), "workspace"):
            with contextlib.suppress(tomllib.TOMLDecodeError, ValueError, NotImplementedError, RecursionError):
                space = tomllib.loads(text)["workspace"]
                if not any(part.is_relative_to(up / out) for out in space.get("exclude", ())) and any(
                        part in up.glob(member) for member in space.get("members", ())):
                    return up
            break
        if name == "dotnet build" and any(project.name in _read(sln) for sln in up.glob("*.sln*") for project in part.glob("*.??proj")):
            return up
    return part


def check_places(cwd: Path, files: list[str]) -> dict[Path, dict[str, list[str]]]:
    """``{folder: {linter: files relative to it}}`` for the changed *files*: a linter runs in the part of the project they
    lie in when it is configured there, else in *cwd*, and a check that builds with all that is built together (:func:`_whole`)."""
    cwd, places = near_path(cwd).resolve(), {}
    for root, mine in _by_part(cwd, files).items():
        here = configured_linters(root)
        for name in dict.fromkeys((*here, *configured_linters(cwd))):
            at = _whole(cwd, name, root) if name in here else cwd
            inside = mine if at == cwd else [path.relative_to(at).as_posix() for file in mine if (path := (cwd / file).resolve()).is_relative_to(at)]
            if wanted := [file for file in inside if _concerns(at, _BY_NAME[name], file)]:
                places.setdefault(at, {}).setdefault(name, []).extend(wanted)
    return places


def _of_part(note: str, at: str) -> Said:
    """The *note* of a check in the part *at* of the project, with its files named from the project."""
    parts = vars(note) if isinstance(note, Said) else {}
    files = {"files": ", ".join(at + file for file in parts["files"].split(", "))} if "files" in parts else {}
    return Said(f"{note} (in {at})", **parts | files)


def run_checks(cwd: Path, files: list[str], **options) -> LintRun:
    """:func:`run_lint` with its *options* in each folder of :func:`check_places`, taken together."""
    cwd, whole = near_path(cwd).resolve(), LintRun("unavailable")
    before, wrote, (start, seen) = options.get("before"), options.get("wrote"), options.get("task") or (lambda rel: None, {})
    for root, only in check_places(cwd, files).items():
        at = "" if root == cwd else f"{root.relative_to(cwd).as_posix()}/"
        options |= {"before": before and (lambda rel, at=at: before(at + rel)),
                    "wrote": wrote and (lambda name, changed, at=at: wrote(name, [at + file for file in changed])),
                    "task": (lambda rel, at=at: start(at + rel), known := {(name, file[len(at):]): look for (name, file), look in seen.items() if file.startswith(at)})}
        run = run_lint(root, files, only=only, **options)
        seen.update({(name, at + file): look for (name, file), look in known.items()})
        whole = LintRun(max(whole.state, run.state, key=("unavailable", "silent", "clean", "unfinished", "failed").index), whole.tools + run.tools,
                        whole.findings | {at + finding for finding in run.findings},
                        "\n\n".join(filter(None, (whole.output, f"In {at}:\n{run.output}" if at and run.output else run.output))),
                        whole.notes + [_of_part(note, at) if at else note for note in run.notes],
                        whole.once | {f"{name} in {at}" if at else name: said for name, said in run.once.items()},
                        whole.broken | {at + finding for finding in run.broken})
    return whole


def lint_feedback(run: LintRun) -> str:
    """The message that hands the model the linter's findings, and behind them those in lines the task did not change."""
    once = [f"{name}, in lines this task did not change: {len(said)} problem{'s'[:len(said) != 1]}\n" + "\n".join(said[:_MAX_LINT_FINDINGS_SHOWN]) for name, said in run.once.items()]
    lines = [ln for ln in run.output.splitlines() if ln.strip()]
    shown = lines[:_MAX_LINT_FINDINGS_SHOWN * 2]
    more = len(lines) - len(shown)
    said = "The compile check ({}) reports that the code does not compile:" if run.broken else (
        "The project's linter ({}) reports problems in files you changed:")
    return (
        f"[lint] {said.format(', '.join(run.tools if run.broken else dict.fromkeys([*run.tools, *run.once])))}\n" + "\n".join([*shown, *([f"... and {more} more lines"] if more > 0 else []), *once]) + "\n\n"
        + "Fix them in the code. " * bool(run.findings) + (
            "For those in lines this task did not change: fix one only if your change caused it, for example because you removed or "
            "renamed something the line uses, and leave the others as they are. You are told this once." if once else "")).strip()
