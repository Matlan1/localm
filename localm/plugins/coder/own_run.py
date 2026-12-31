# SPDX-License-Identifier: AGPL-3.0-or-later
"""The test runs localm starts by itself: how they are started so that nothing is downloaded, and what
their output shows.

A run that ends red counts as failed only when the output says so (:func:`failed`): it names failing tests, the
reader of the tool says that tests failed, the test program crashed, or a compiler places an error in a file of the
project. For any other, :func:`telling_line` is why nothing is known. A green run counts only for the files of which
its output shows a test that passed (:func:`unproven`, :func:`shown_files`)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Union

from . import languages
from .data_guard import allowed_shares, follow_links, near_path
from localm.pathsafe import is_unc_or_device_path

from .marks import without_comments
from .testrunners import _TEST_CLASS, _read, wrapped_tools

# What a program says when something it needs is not on this machine and it may not fetch it.
NOT_FETCHED = re.compile(
    r"module lookup disabled|--cached-only is specified|Failed loading https?://|found it in a package\.json|\boffline mode\b"
    r"|--offline was specified|was not found in any of the following sources|No cached version of|\berror NU1\d{3}\b"
    r"|\bNETSDK10(?:04|05|47|64)\b|\bENOTCACHED\b|Network access disabled by the environment|npx canceled due to missing packages"
    r"|; GOTOOLCHAIN=local\)|^error: toolchain '.*' is not installed|No matching distribution found for |network was disabled"
    r"|Network connectivity is disabled|Could not find a package configuration file|\bCould NOT find |ERROR: Dependency (?:(?!ERROR: Dependency ).)* not found"
    r"|\(Bundler::GemNotFound\)|can't find (?:gem|executable) \S+|^Could not open input file: |missing go\.sum entry|no required module provides|Could not (?:resolve|GET) |no matching package named", re.M)

# The lines with which a compiler, an interpreter or a build tool places an error in FILE.
_PLACED = tuple(re.compile(line.replace("FILE", r"(?:file://)?(?P<file>/?(?:[A-Za-z]:)?(?=\S)[^:\n(\"'`]{1,400}?\.\w+)"), re.M) for line in (
    r"^(?:\[ERROR\] )?FILE:\d+(?::\d+)?: (?:(?:fatal )?error: |ERROR: |\*\*\* )",                      # javac, gcc, clang, Meson, make
    r"^[ \t]*FILE\(\d+(?:,\d+)*\) ?: (?:fatal )?error (?!NU|NETSDK|MSB3)[A-Z]+\d+: ",                 # .NET, tsc, MSVC
    r"^FILE:\d+:\d+ - error TS\d+: ", r"^TS\d+ \[ERROR\]: .*\n(?:.*\n){0,12}?\s+at FILE:\d+:\d+",      # tsc, Deno
    r"^e: FILE:(?:\d+:\d+| \(\d+, \d+\))", r"^\[ERROR\] FILE: ?[\[(]\d+, ?\d+[\])]",                    # Kotlin, Maven
    r"^error(?:\[E\d+\])?: .*\n(?:[ |].*\n){0,3}? *--> FILE:\d+:\d+",                                   # rustc
    r"^# \S.*\n(?:(?!# |FAIL|ok ).*\n)*?(?:vet: )?FILE:\d+:\d+: ", r"^(?P<file>go\.mod):\d+: ",         # Go
    r"^(?:E ++)? *File \"FILE\", line \d+\n(?:.*\n){1,3}?(?:E +)?(?:Syntax|Indentation|Tab)Error: ",     # Python
    r"^(?: ?Exception during run: )?FILE:\d+\n(?:.*\n){1,4}?SyntaxError: ",                            # Node
    r"^error: (?:SyntaxError|The module's source|Module not found|Relative import|Expected|Unexpected)"
    r"(?:(?!\nerror: )[\s\S]){0,1500}?\bat FILE:\d+:\d+",                                               # Deno, bun
    r"^(?:\[\w+\] )*(?:.{0,200}(?:Non-parseable|Malformed|Non-readable) POM |error: failed to parse manifest at `"
    r"|(?:Build|Settings) file '|CMake Error at |\[ERROR\] +The project \S+ \()FILE(?![\w./\\-])",
    r"^ImportError while loading conftest 'FILE'", r"^ ?Exception during run: \w*Error\b.*\n(?: +at .*(?:node:|node_modules).*\n)* +at (?:.* \()?FILE:\d+:\d+",
    r"^FILE:\d+: (?:syntax error|[^(\n]*\(SyntaxError\))", r"in [`'][^`'\n]*[`']: --> FILE$", r"^FILE:\d+:in [`'].*\(\w*(?:Error|Exception)\)$",  # Ruby
    r"^(?:An error occurred while loading|While loading) FILE(?:\.(?: -|$)| a `)",
    r"^(?:PHP )?(?:Parse|Fatal) error: .* in FILE(?: on line |:)\d+", r"^Message: .*\nLocation: FILE:\d+$", r"^  at FILE:\d+\n(?: +(?:\u279c +)?\d+\u2595.*\n?)",  # PHP
    r"^error: .{0,300}\bconfig.{0,300}?FILE(?![\w./\\-])", r"^npm (?:error|ERR!) code EJSONPARSE\nnpm (?:error|ERR!) path FILE$"))
_NO_PLACE = re.compile(r"^(?:CSC|FSC|VBC) : error [A-Z]+\d+: |undefined reference to |unresolved external symbol |multiple definition of "
                       r"|Undefined symbols for |duplicate symbol ", re.M)
_ENTERED = re.compile(r"Entering directory [`'\"]((?:(?!Entering directory ).)+?)['\"]$", re.M)
# A module that code asks for when it is loaded and that is not there, or not what the code expects.
_NO_MODULE = re.compile(r"^(?:E +\w+: (?:No module named|cannot import name '.*' from)|(?: ?Exception during run: )?\w*Error\b.*: Cannot find "
                        r"(?:module|package)) '(?:file://)?([^'\n]{1,500})'", re.M)

_CODES = r"(?:13[2-69]|-10737\d{5}|32212\d{5})\b"       # the exit codes of a crash
_DIED = r"(?:Segmentation fault|Aborted|Illegal instruction|Bus error|Floating point exception|Trace/breakpoint trap)"
_GIVES_UP = r"^(?:\S{0,200}[\\/])?(?:g|mingw32-)?make(?:\.exe)?(?:\[\d+\])?: \*\*\* "
_CRASHED = re.compile(
    rf"{_GIVES_UP}\[.*\] (?:{_DIED}|Error {_CODES})|^(?:.{{0,200}}: line \d+: +\d+ )?{_DIED}(?: \(core dumped\)|$)"
    r"|^error: (?:test failed, to rerun pass|\d+ targets? failed:)(?![\s\S]{0,2000}\(never executed\))| has overflowed its stack"
    rf"|^(?:panic: |fatal error: |signal: (?!killed|interrupt))|^Fatal Python error: (?:{_DIED}|Cannot recover)|Test host process crashed"
    rf"|finished with non-zero exit value {_CODES}|Process Exit Code: {_CODES}", re.M)
# The lines of C test programs about a failed test: its place or its name; and how many failed.
_FAILED_AT = re.compile(r"^(?:.{0,200}: )?(?P<file>[^\s:]+\.\w+):\d+: (?:Failure$|FAILED:|.{0,300}Assertion\b.*\bfailed)"
                        r"|^(?P<place>[^\s:]+\.\w+):\d+:\w+:FAIL\b|Assertion failed: (?:(?!Assertion failed: ).)*\bfile (?P<name>[^\s,]+), line \d", re.M)
_FAILED_TEST = re.compile(r"^(?:\[  FAILED  \] (?=[\w/]+\.)|FAIL: +|thread '(?=.* has overflowed its stack))([^\s']+)", re.M)
_SOME_FAILED = re.compile(r"^\D{0,20}[1-9]\d* (?:of|/|out of) \d+ tests? failed\b|^ +Errors +[1-9]\d* errors?$", re.M)

_TELLS = re.compile(
    r"(?i)\berrors?\b|\bfail|\bcannot\b|n't\b|\bcould not\b|\bnot (?:found|defined|recognized|installed|supported)\b|\bunable\b|\brequires\b"
    r"|\bunknown\b|\binvalid\b|\bno such\b|\bdisabled\b|exception\b|\bdenied\b|\bmissing\b|\bcancell?ed\b|\bfatal\b|\bnot (?:met|reached)\b|^\W*No |^\w+Error: ")
# Lines that say that something went wrong and not what.
_SAYS_LITTLE = re.compile(
    r"^(?:[$>#] |FAIL(?:\s+\S+(?: \[.*\])?(?:\s+[\d.]+s)?)?$|FAILURE: |BUILD FAILED|\[\w+\](?:$| BUILD FAILURE| -> )|npm (?:error|ERR!) (?:code|Lifecycle|errno)|Exit code|\w+ failed$|\W*Startup Error|test result: ok)|\b0 (?:failed|failures|errors)\b|:$")
_LINE_MAX = 1000


def tool_named(name: Optional[str]) -> Optional[languages.TestTool]:
    """The test tool of the table with this name, or the one a command of it is called by."""
    return next((tool for tool in languages.TEST_TOOLS if name in (tool.name, tool.called)), None) if name else None


def offline(command: Union[list, str], root: Path) -> tuple[Union[list, str], dict]:
    """*command* and the variables with which the test tool that its last part starts in *root* downloads nothing. The test
    task of Deno is started as the ``deno test`` it holds, because ``deno task`` fetches the packages of the lock file first."""
    from .testresults import test_program
    tool = tool_named(test_program(command))
    if tool is None:
        return command, {}
    if tool.name == "deno" and command[1] == "task" and (task := _deno_test(root)):
        return [command[0], "test", *task[1], *tool.offline, *command[3:]], task[0]
    return " ".join([command, *tool.offline]) if isinstance(command, str) else [*command, *tool.offline], dict(tool.offline_env)


@contextlib.contextmanager
def put_back(name: Optional[str], root: Path) -> Iterator[list[str]]:
    """While a run of the test tool *name* in *root* lasts, the files the tool writes there by itself (``TestTool.puts_back``)
    are kept: they are given back what they held and their time, or taken away when they were not there. Yields the list that
    then holds the names of those for which this failed."""
    tool, stuck, held = tool_named(name), [], {}
    for path in (root / file for file in tool.puts_back) if tool else ():
        with contextlib.suppress(OSError):       # one that cannot be read is left as it is
            if path.is_file() or not os.path.lexists(path):
                held[path] = (path.read_bytes(), path.stat()) if path.is_file() else None
    try:
        yield stuck
    finally:
        for path, was in held.items():
            try:
                if was is None:
                    path.unlink(missing_ok=True)
                elif not path.is_file() or path.read_bytes() != was[0]:
                    path.write_bytes(was[0])
                    os.utime(path, ns=(was[1].st_atime_ns, was[1].st_mtime_ns))
            except OSError:
                stuck.append(path.name)


def cannot_start(root: Path, tool: str, program: str, changed: Iterable[Path] = ()) -> str:
    """Why the *tool* cannot run the tests in *root* without a download, "" when nothing speaks against it: the wrapper
    *program* has no copy of its build tool, a package of a .NET project is not restored, a task of Deno starts more
    than its tests, or a build file of C or C++ in *changed* fetches code."""
    wrapper = re.sub(r"\.\w+$", "", Path(program).name.lower())
    if wrapper in ("mvnw", "gradlew") and (not wrapped_tools(root, wrapper) or (
            wrapper == "mvnw" and "maven-wrapper.jar" in _read(root / "mvnw") and not (root / ".mvn/wrapper/maven-wrapper.jar").is_file())):
        return f"{wrapper} would download its {tool.capitalize()} first"
    if tool == "dotnet" and (package := _not_restored(root)):
        return f"the package {package} is not restored (dotnet restore does it)"
    if tool == "deno" and "task" in program.split() and not _deno_test(root):
        return "its test task does more than deno test, so it may download packages"
    if (entry := tool_named(tool)) and ".c" in entry.covers and any(_fetches(root / file) for file in changed):
        return "a changed build file fetches code from elsewhere"
    return ""


def _dotnet_projects(root: Path) -> Iterator[tuple[Path, str]]:
    """Each .NET project of the solution in *root*, else one there or nearest below, and those it refers to, with its
    text without comments and without what stands under a condition. One that lies on another computer, but on an
    allowed share, is left out."""
    solutions = [_read(p) for p in root.glob("*.sln*")]
    left = [root / rel.replace("\\", "/") for text in solutions for rel in re.findall(r"[\"']([^\"'\n]+\.\w\wproj)[\"']", text)] or next(
        filter(None, (list(root.glob(f"{depth}*.??proj")) for depth in ("", "*/", "*/*/"))), [])
    seen = set()
    while left:
        named = left.pop()
        if follow_links(str(named), str(root), allowed_shares(str(named)))[0] is None:
            continue
        project = named.resolve()
        text = "" if project in seen else re.sub(
            r"<!--[\s\S]*?(?:-->|\Z)|<(ItemGroup|ImportGroup|When)\b[^<>]*\bCondition=[\s\S]*?(?:</\1>|\Z)", "", _read(project))
        seen.add(project)
        yield project, text
        left += [project.parent / other.replace("\\", "/") for other in re.findall(r"<ProjectReference\b[^<>]*\bInclude=\"([^\"$]+)\"", text)]


def sdks_to_download(root: Path) -> list[str]:
    """The SDKs with a version that the .NET projects of *root* take from NuGet and that are not on this PC."""
    return [sdk for project, text in _dotnet_projects(root) for sdk in _missing_sdks(text, project.parent)]


def _not_restored(root: Path) -> str:
    """A package that a .NET project of *root* (:func:`_dotnet_projects`) names without a condition and that its last
    restore did not bring, or an SDK of theirs that is not on this PC."""
    for project, text in _dotnet_projects(root):
        if missing := _missing_sdk(text, project.parent):
            return missing
        assets = _read(project.parent / "obj" / "project.assets.json")
        for name, version in re.findall(r"<PackageReference\b(?![^<>]*\bCondition=)[^<>]*?\bInclude=\"([^\"$]+)\"(?:[^<>]*?\bVersion=\"([\w.+-]+)\")?",
                                        text) if assets else ():
            exact = re.escape(re.sub(r"(?<!\.0)(?:\.0)+$", "", version))
            if not re.search(rf"\"{re.escape(name)}\": *\{{[^{{}}]*\"version\": *\"\[?" + (rf"{exact}(?:\.0)*[,\])\"]" if version else ""), assets, re.I):
                return f"{name} {version}".strip()
    return ""


def _missing_sdk(text: str, folder: Path) -> str:
    """The first of :func:`_missing_sdks`, else ""."""
    return next(iter(_missing_sdks(text, folder)), "")


def _missing_sdks(text: str, folder: Path) -> list[str]:
    """The SDKs with a version that the .NET project *text* in *folder* takes from NuGet and that are not on this PC."""
    above, kept = [folder, *folder.parents], os.environ.get("NUGET_PACKAGES")
    text = re.sub(r"<!--[\s\S]*?(?:-->|\Z)", "", text).replace("'", '"')
    settings = "".join(map(_read, [file for one in above for file in one.glob("[Nn]u[Gg]et.[Cc]onfig")] + [file for one in (
        f"{os.environ.get('APPDATA') or '~'}/NuGet", "~/.nuget/NuGet", "~/.nuget/config") for file in Path(one).expanduser().rglob("*.[Cc]onfig")]))
    if os.environ.get("NUGET_FALLBACK_PACKAGES") or re.search("(?i)fallbackPackageFolders" + "|globalPackagesFolder" * (not kept), settings):
        return []
    fixed = dict(re.findall(r'"([\w.-]+)"\s*:\s*"([^"]+)"', "".join(re.findall(
        r'"msbuild-sdks"\s*:\s*\{([^{}]*)\}', next(filter(None, (_read(one / "global.json") for one in above)), "")))))
    tags = [dict(re.findall(r'(?<!\w)(\w+)="([^"]*)"', tag)) for tag in re.findall(r"<(?:Sdk|Import)\b(?![^<>]*\bCondition=)[^<>]*>", text)]
    asked = [one.strip().partition("/")[::2] for named in re.findall(r'<Project\b[^<>]*?\bSdk="([^"]+)"', text) for one in named.split(";")]
    asked += [(tag.get("Sdk") or tag.get("Name", ""), tag.get("Version", "")) for tag in tags]
    end = r"(?<!\.0)(?:\.0)+(?=[-+]|$)|\+.*|(?<=\.)0+(?=\d)"       # what NuGet leaves out of the name of a package's folder, or adds
    return [f"{name} {version}" for name, version in ((name, version or fixed.get(name, "")) for name, version in asked)
            if re.fullmatch(r"[\w.-]+", name) and re.fullmatch(r"\d[\w.+-]*", version) and not name.startswith("Microsoft.NET.Sdk") and re.sub(end, "", version.lower())
            not in {re.sub(end, "", one.name.lower()) for one in (Path(kept or "~/.nuget/packages").expanduser() / name.lower()).glob("*")}]


def _deno_test(root: Path) -> Optional[tuple[dict, list[str]]]:
    """The variables and the arguments with which the ``test`` task in the settings of Deno in *root* starts ``deno test``,
    None when it does more, a shell would change its words or it cannot be read."""
    text = without_comments("".join(_read(root / name) for name in languages.DENO_FILES), {'"': re.compile(r'(?:[^"\\]|\\.)*+')})
    try:
        task = json.loads(re.sub(r",(\s*[}\]])", r"\1", text))["tasks"]["test"]
        said = str(task if isinstance(task, str) else "" if task.get("dependencies") else task["command"]).strip()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None
    plain = r"[^\s$`(&|;<>*?\[{~\"'\\]"
    if not re.fullmatch(rf"(?:\w+={plain}* +)*deno test(?![^ ])(?:(?! --(?: |$))(?:{plain}| |\"[^\"$`\\\n]*\"|'[^'\n]*'))*", said):
        return None
    words = shlex.split(said)
    at = words.index("deno")
    return dict(word.split("=", 1) for word in words[:at]), words[at + 2:]


def _fetched(file: Path, text: str) -> set[str]:
    """What the build file *file* of CMake or Meson with *text* tells the build to download: its calls, a list of packages as a whole."""
    listed = file.suffix == ".wrap" or file.name in ("vcpkg.json", "vcpkg-configuration.json", "conanfile.txt", "conanfile.py")
    return {" ".join(call.split()) for call in ([text] if listed else re.findall(
        r"(?i)(?:\bFetchContent_|\bExternalProject_Add|\bCPMAddPackage|\bfile\s*\(\s*DOWNLOAD|\bsubproject\s*\()[^)]*", text)
        if file.name in ("CMakeLists.txt", "meson.build") or file.suffix == ".cmake" else ())}


def _fetches(file: Path) -> bool:
    """Whether the build file *file* tells the build to download something now."""
    return bool(_fetched(file, _read(file)))


def fetch_anew(root: Path, files: Iterable[str], start: Callable[[str], Optional[str]]) -> list[str]:
    """Those of *files* that tell a build to download something that their text at the start of the task, *start*, did not."""
    return [file for file in files if _fetched(root / file, _read(root / file)) - _fetched(root / file, start(file) or "")]


def failed(tool: Optional[str], text: str, cwd: Path, root: Path, files: Iterable[str], changed: Iterable[str] = ()) -> bool:
    """Whether the output *text* of a red run of *tool* in *root* shows that tests failed, that their program crashed or
    that the code does not compile. A build file counts when it is in *changed*. *files* are the test files that were
    asked for, relative to the project *cwd*."""
    from .testresults import _ANSI, FAILED, _by_any_tool
    text = _ANSI.sub("", text)
    return bool(_failing(text)) or tool != "go" and _by_any_tool(text)[0] == FAILED or bool(
        _CRASHED.search(text) or _SOME_FAILED.search(text) or _broken(text, cwd, root, [*files, *changed], changed))


def _failing(text: str) -> set[str]:
    """What the output *text* names of its failing tests: the tests, or the places of failed assertions."""
    from .failure_report import failing_ids
    packages = set(re.findall(r"^FAIL\t(\S+)", text, re.M))
    return {*failing_ids(text) - packages, *_FAILED_TEST.findall(text), *(
        next(filter(None, found.groups())) for found in _FAILED_AT.finditer(text))}


def _broken(text: str, cwd: Path, root: Path, known: Iterable[str], changed: Iterable[str]) -> bool:
    """Whether the output *text* of a run in *root* says that code of the project *cwd* does not compile or load."""
    if NOT_FETCHED.search(text):
        return False
    if missing := _NO_MODULE.search(text):
        return _own_module(missing.group(1), cwd, root)
    if _NO_FILE.search(text):
        return not not_in_project(text, root)
    return bool(_NO_PLACE.search(text) or places(text, cwd, root, known, changed))


# A file or package that Ruby code asks for and that is not there.
_NO_FILE = re.compile(r"cannot load such file -- (?P<name>\S+)")


def not_in_project(text: str, cwd: Path) -> str:
    """The package that Ruby code asks for in the output *text* and that is not there, "" for a file of the project *cwd*."""
    found = _NO_FILE.search(text)
    name = found.group("name") if found else ""
    if not name or re.match(r"\.|/|[A-Za-z]:", name) or any(
            (near_path(cwd) / folder / part).exists() for folder in ("", "lib", "app", "test", "spec")
            for part in (name.partition("/")[0], f"{name.partition('/')[0]}.rb")):
        return ""
    return name


def _own_module(name: str, cwd: Path, root: Path) -> bool:
    """Whether the module *name* of an import is one of the project *cwd*: a path in it, or a folder or file of Python."""
    if "node_modules" in name or is_unc_or_device_path(name):
        return False
    if re.match(r"\.\.?/|/|[A-Za-z]:", name):
        return name.startswith(".") or Path(os.path.abspath(re.sub(r"^/(?=[A-Za-z]:)", "", name))).is_relative_to(cwd.resolve())
    return any((base / (name.split(".")[0] + end)).exists() for base in {cwd, root, cwd / "src"} for end in ("", ".py"))


def places(text: str, cwd: Path, root: Path, known: Iterable[str], changed: Iterable[str] = ()) -> set[str]:
    """The files of the project *cwd*, relative to it, in which a line of the output *text* of a run in *root* places an
    error, build files only when they are in *changed*. A path is looked up from *root*, the folders above it in the
    project and those the build entered; a name that is in none of them can be one of *known*."""
    from .session_tests import _SKIPPED_DIRS
    top, known, changed = cwd.resolve(), list(known), set(changed)
    bases = [folder for folder in (root, *root.parents) if folder.is_relative_to(top)] + [
        near_path(folder) for folder in dict.fromkeys(_ENTERED.findall(text)) if not is_unc_or_device_path(folder)]
    found = set()
    for name in {re.sub(r"^/(?=[A-Za-z]:)", "", at.group("file")) for line in _PLACED for at in line.finditer(text)
                 if not is_unc_or_device_path(at.group("file").strip())}:
        full = next((full for full in (near_path(os.path.abspath(base / name)) for base in bases) if full.is_file()), None)
        rel = "" if full is None or not full.is_relative_to(top) else full.relative_to(top).as_posix()
        rel = rel if full or Path(name).is_absolute() else next((file for file in known if Path(file).name == Path(name).name), "")
        if rel and not _SKIPPED_DIRS & set(Path(rel).parts[:-1]) and not any(languages.holds_packages(top / above) for above in Path(rel).parents[:-1]) and (rel in changed or not _is_build_file(rel)):
            found.add(rel)
    return found


def _is_build_file(rel: str) -> bool:
    name, (names, endings) = Path(rel).name, languages.build_files()
    return name in names or name.endswith((*endings, ".cmake", ".wrap")) or name.lower() in ("makefile", "gnumakefile")


def telling_line(text: str) -> str:
    """The line of the output *text* that says what went wrong: the last one before make gives up, else the first that
    tells of an error, else the first."""
    from .testresults import _ANSI
    lines = [line.strip() for line in _ANSI.sub("", text).replace("(no output)", "").splitlines()]
    if "* What went wrong:" in lines:                                    # Gradle: this line and the one below it
        lines = [" ".join(line.lstrip("> ") for line in lines[lines.index("* What went wrong:") + 1:][:2])]
    lines = [line for line in lines if line and not line.startswith("$ ")]
    if stop := next((i for i, line in enumerate(lines) if re.match(_GIVES_UP, line)), 0):
        lines = lines[stop - 1:stop]
    telling = next((line for line in lines if _TELLS.search(line[:_LINE_MAX]) and not _SAYS_LITTLE.search(line[:_LINE_MAX])), lines[0] if lines else "")
    return telling[:200] or "it printed nothing"


def _names(rel: str, text: str) -> set[str]:
    """What the names of the tests in the file *rel* with *text* hold: the functions of Go and Rust, else the classes."""
    if rel.endswith(".go"):
        from .tools.shell import _RE_GO_TEST
        return set(_RE_GO_TEST.findall(text))
    if not rel.endswith(".rs"):
        return {Path(rel).stem, *_TEST_CLASS.findall(text)}
    names, marked = set(), False
    for line in (line.strip()[:_LINE_MAX] for line in text.splitlines()):
        marked = marked or bool(re.match(r"#\[[\w:]*test\b", line))
        if not marked or not line or line.startswith("//"):
            continue
        if found := re.search(r"\bfn\s+(\w+)", line):
            names.add(found.group(1))
        marked = not found and line.startswith("#")
    return names


def _belongs(root: Path, rel: str, name: str) -> bool:
    """Whether the test *name* of an output is one of the file *rel* in *root*. In Rust the name begins with the module."""
    if rel in name:
        return True
    if not _names(rel, _read(root / rel)) & {*re.findall(r"\w+", name), *re.findall(r"[\w-]+", name)}:
        return False
    if not rel.endswith(".rs"):
        return True
    before, _, inside = rel.rpartition("src/")
    module = [part for part in Path(inside).with_suffix("").parts if part not in ("mod", "lib", "main")] if "src/" in rel else []
    module, source = module[2:] if module[:1] == ["bin"] else module, root / before / "src"
    first = name.split("::")[0] if "::" in name else ""
    return name.startswith("::".join(module) + "::") if module else not first or not (
        (source / f"{first}.rs").is_file() or (source / first).is_dir())


def _mentions(root: Path, rel: str, name: str) -> bool:
    """Whether the text of the file *rel* in *root* holds the suite of the test *name*, or the test when it has none."""
    words = re.findall(r"\w+", name.partition("(")[0])
    return not rel.endswith((".go", ".rs")) and bool(words) and words[-2:][0] in re.findall(r"\w+", _read(root / rel))


def unproven(tool: str, root: Path, files: list[str], text: str) -> dict[str, str]:
    """The *files* of a green run of *tool* in *root* of which its output *text* shows no test that passed, each with why.
    Go, Cargo and Maven name the tests or classes that ran; under make a line has to name the file or a test of it. Of
    CTest and Meson only a skipped test named for the file counts, of the others nothing does."""
    from .shown_tests import shown_tests
    from .testresults import RAN, SKIPPED, read_tests
    if (entry := tool_named(tool)) and (entry.hides_passed or entry.by_path and entry.by_name and len(files) == 1 and read_tests(tool, text)[0] == RAN):
        return {}
    shown = shown_tests(text)
    passed, skipped = set(shown.passed), set(shown.skipped)
    if tool == "make":
        passed |= set(re.findall(r"^\[       OK \] (\S+)", text, re.M))
        lines = [line for line in text.splitlines() if not re.match(r"\$ ", line) and not re.search(
            r"(?i)^\S+$|\bskip|\bignored|\bpending|\.\w+:\d+|In file |\bcc\b|\bg?cc\b|\bclang\b|\bg\+\+|\becho\b"
            r"|^\s*(?:cc|cxx|ccld|cxxld|ccas|fc|fcld|ld|ar|as|link|gen|rm|clean)\s|^\[ *\d+%\]|\b(?:built target|dependencies of target|building|linking|compiling|generating|rm|disabled|todo"
            r"|not (?:built|run|available|supported))\b", line[:_LINE_MAX])]
        return {file: "nothing shows that it ran" for file in files if not any(_mentions(root, file, name) for name in passed)
                and not any(map(_file_word(file).search, lines))}
    if tool == "composer" and not passed:
        return dict.fromkeys(files, "nothing shows that it ran")
    if entry and ".c" in entry.covers:
        return {file: SKIPPED for file in files if any(Path(file).stem in name for name in skipped)
                and not any(Path(file).stem in name for name in passed)}
    if tool == "maven":
        classes = re.findall(r"^(?:\[\w+\] )?Tests run: (\d+), Failures: \d+, Errors: \d+, Skipped: (\d+)(?:, Flakes: \d+)?, "
                             r"Time elapsed: [\d.,]+ \w+ -{1,2} in ([\w.$]+)$", text, re.M)
        passed, skipped = ({name for ran, left, name in classes if (int(ran) > int(left)) is well} for well in (True, False))
        if not classes and len(files) == 1 and read_tests("maven", text)[0] == RAN:       # the total of the one class that was asked for
            return {}
    left = {}
    for file in files:
        if not any(_belongs(root, file, name) and _only_one(root, file, files, name, text) for name in passed) and not (
                passed and not _names(file, _read(root / file))):
            left[file] = SKIPPED if any(_belongs(root, file, name) for name in skipped) else "none of its tests ran"
    return left


def named_for(root: Path, file: str, passed: Iterable[str]) -> bool:
    """Whether one of the *passed* tests of CTest or Meson is named for the test file *file* in *root*, or for a suite or a test
    that it declares."""
    stem = re.sub(r"(?i)^(?:unit)?tests?(?:[_-]|(?=[A-Z])|$)|(?:^|[_-])(?:unit)?tests?$|(?<=[a-z\d])Tests?$", "", Path(file).stem)
    word = re.compile(rf"(?i)(?<![a-z\d]){re.escape(stem)}(?![a-z\d])|{re.escape(stem) if len(stem) > 3 else '(?!)'}")
    declared = set(re.findall(r"TEST(?:_F|_P|_CASE|_SUITE)?\s*\(\s*\"?((?<=\")[^\"]*|\w+)", _read(root / file)))
    return any(word.search(name) or name in declared or any(part in declared for part in re.findall(r"(?<!\w)(\w+)\.\w+(?:/\w+)*$", name)) for name in passed)


def _file_word(file: str) -> re.Pattern:
    """What names the test file *file* in a line: its path or its program, and its bare name when that is no usual word."""
    stem = re.escape(Path(file).stem)
    bare = "" if re.fullmatch(r"(?i)tests?|checks?|main|all|unit|run", stem) else rf"|(?<![\w-]){stem}(?![\w-])"
    return re.compile(rf"[\\/]{stem}(?![\w-])|(?<![\w-]){stem}\.\w{bare}")


def _only_one(root: Path, rel: str, files: list[str], name: str, text: str) -> bool:
    """Whether the output *text* shows the passed test *name* of Rust as often as there are files, *rel* or others, that can hold it."""
    there = {*files, *(p.relative_to(root).as_posix() for pattern in ("tests/*.rs", "src/lib.rs", "src/main.rs", "src/bin/*.rs") for p in root.glob(pattern))}
    return not rel.endswith(".rs") or len(re.findall(rf"^test {re.escape(name)} \.\.\. ok", text, re.M)) >= sum(_belongs(root, file, name) for file in there)


_RAN = re.compile("\u2713|\u2714|\u221a|\\b(?i:pass(?:ed|es)?|ran|ok)\\b")
_HEAD = re.compile(r"^(?:running \d+ tests? from (\S+)|(\S+\.[cm]?[jt]sx?):)$")


def shown_files(files: list[str], text: str) -> list[str]:
    """Those of *files*, of JavaScript or Python, of which a line of the green output *text* shows a test that passed. A
    line that begins with ``>`` or ``$`` is a command."""
    from .shown_tests import shown_tests
    from .testresults import _ANSI
    text, head = _ANSI.sub("", text), ""
    names = {f: rf"(?:^|[\s(])(?:\./)?{re.escape(f)}" if sum(Path(f).name == Path(other).name for other in files) > 1
             else rf"(?<![\w.-]){re.escape(Path(f).name)}" for f in files}
    found = {name.replace("\\", "/").partition("::")[0] for name in shown_tests(text).passed if "::" in name}
    for line in (line.replace("\\", "/") for line in text.splitlines() if len(line) <= _LINE_MAX and not re.match(r"[>$] |\s*\u2193", line)):
        if start := _HEAD.match(line):
            head = start.group(1) or start.group(2)
        elif head and re.search(r" \.\.\. ok\b|^\(pass\) ", line):
            found.add(head)
        elif re.search(r"::.* (?:SKIPPED|XFAIL|FAILED|ERROR)\b|^(?:\[gw\d+\] .*)?(?:SKIPPED|XFAIL|FAILED|ERROR)\b", line):
            continue
        elif _RAN.search(line) or re.match(r"\S+\.py [.sxXFE]*\.", line):
            found.add(line)
    return [f for f in files if any(re.search(rf"{names[f]}(?![\w-])", said) for said in found)]


def others(cwd: Path, root: Path, files: list[str], changed: Iterable[str], text: str) -> tuple[bool, list[str]]:
    """``(only, names)`` for the output *text* of a red run of all tests in *root*: the failing tests that belong to none
    of *files*, and whether nothing in it is about these, the files in *changed* or code that does not compile."""
    from .failure_report import _parse
    from .testresults import _ANSI
    text, changed = _ANSI.sub("", text), list(changed)
    asked = [(root / file).relative_to(cwd.resolve()).as_posix() for file in files]
    names, target = _failing(text), re.search(r"^error: test failed, to rerun pass `.*--test (\S+?)`", text, re.M)
    if not names and target:
        names = {f"tests/{target.group(1)}.rs"}
    foreign = sorted(name for name in names if not any(_belongs(root, file, name) or _mentions(root, file, name) for file in files))
    if _broken(text, cwd, root, [*asked, *changed], changed) or len(foreign) < len(names) or not names and _CRASHED.search(text):
        return False, foreign
    here = re.compile("|".join(rf"(?<![\w.-]){re.escape(Path(file).name)}(?::line |, line |[:(\[])\d" for file in {*asked, *changed}) or r"(?!)")
    return (False, []) if any(here.search(body) for _, body in _parse(text).sections) else (
        True, foreign or ["a test that the output does not name"])
