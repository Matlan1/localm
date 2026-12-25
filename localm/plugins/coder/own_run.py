# SPDX-License-Identifier: AGPL-3.0-or-later
"""The test runs localm starts by itself: how they are started so that nothing is downloaded, and what
their output shows.

A run that ends red counts as failed only when the output says so (:func:`failed`): it names failing tests, the
reader of the tool says that tests failed, or it places an error in a file of the project. For any other,
:func:`telling_line` is why nothing is known. A green run counts only for the files of :func:`unproven` left out."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Optional

from . import languages
from localm.pathsafe import is_unc_or_device_path

from .testrunners import _TEST_CLASS, _read

# What a program says when something it needs is not on this machine and it may not fetch it.
NOT_FETCHED = re.compile(
    r"module lookup disabled|--cached-only is specified|Failed loading https?://|found it in a package\.json|\boffline mode\b"
    r"|was not found in any of the following sources|No cached version of|\berror NU1\d{3}\b|\bNETSDK1004\b|\bENOTCACHED\b"
    r"|Network access disabled by the environment|npx canceled due to missing packages")
# A place in a file: "a.go:3", "A.java:[3,", "A.cs(3,", "a.py\", line 3", "build.gradle' line: 3".
_PLACE = re.compile(r"\.\w+(?=[:(]\[?\d|[\"']?,? line:? \d)")
_NO_ERROR = re.compile(r"(?i)\b(?:warning|note|info)\b *(?:[:(\[]|\w+\d+:)|\[WARNING\]|^SKIPPED |^ *(?:In file included )?from ")
_NOT_LINKED = re.compile(r"undefined reference to |unresolved external symbol |multiple definition of |Undefined symbols for |duplicate symbol ")
_TELLS = re.compile(
    r"(?i)\berrors?\b|\bfail|\bcannot\b|n't\b|\bcould not\b|\bnot (?:found|defined|recognized|installed|supported)\b|\bunable\b|\brequires\b"
    r"|\bunknown\b|\binvalid\b|\bno such\b|\bdisabled\b|exception\b|\bdenied\b|\bmissing\b|\bcancell?ed\b|\bfatal\b|^No ")
# Lines that say that something went wrong and not what.
_SAYS_LITTLE = re.compile(
    r"^(?:[$>#] |FAIL\b|FAILURE: |BUILD FAILED|\[\w+\] (?:BUILD FAILURE|-> )|\S*make.*\*\*\*|npm (?:error|ERR!) (?:code|Lifecycle|errno)|Exit code|\W*Startup Error|test result: ok)|\b0 (?:failed|failures|errors)\b|:$")
_LINE_MAX = 1000


def tool_named(name: Optional[str]) -> Optional[languages.TestTool]:
    """The test tool of the table with this name, or the one a command of it is called by."""
    return next((tool for tool in languages.TEST_TOOLS if name in (tool.name, tool.called)), None) if name else None


def offline(command: list) -> tuple[list, dict]:
    """*command*, an argument list, and the variables with which the test tool it starts downloads nothing."""
    from .testresults import test_program
    tool = tool_named(test_program(command))
    return ([*command, *tool.offline], dict(tool.offline_env)) if tool else (command, {})


def cannot_start(root: Path, tool: str, program: str, changed: Iterable[str] = ()) -> str:
    """Why the *tool* cannot run the tests in *root* without a download, "" when nothing speaks against it: the wrapper
    *program* has no copy of its build tool, a package of a .NET project is not restored, a task of Deno starts more
    than its tests, or a build file of C or C++ in *changed* fetches code."""
    wrapper = re.sub(r"\.\w+$", "", Path(program).name.lower())
    if wrapper in ("mvnw", "gradlew") and not _wrapped_tool_is_there(root, wrapper):
        return f"{wrapper} would download its {tool.capitalize()} first"
    if tool == "dotnet" and (package := _not_restored(root)):
        return f"the package {package} is not restored (dotnet restore does it)"
    if tool == "deno" and "task" in program.split() and not re.fullmatch(r"deno test(?:(?! -- )[^&|;])*", _deno_task(root)):
        return "its test task does more than deno test, so it may download packages"
    if (entry := tool_named(tool)) and ".c" in entry.covers and any(_fetches(root / file) for file in changed):
        return "a changed build file fetches code from elsewhere"
    return ""


def _wrapped_tool_is_there(root: Path, wrapper: str) -> bool:
    """Whether the build tool that *wrapper* starts was downloaded before, by its settings file in *root*."""
    gradle = wrapper == "gradlew"
    text = _read(root / ("gradle/wrapper/gradle-wrapper.properties" if gradle else ".mvn/wrapper/maven-wrapper.properties"))
    said = dict(re.findall(r"^[ \t]*(\w+)[ \t]*[=:][ \t]*(\S+)", text, re.M))
    archive = said.get("distributionUrl", "").rsplit("/", 1)[-1]
    variable, folder = ("GRADLE_USER_HOME", ".gradle") if gradle else ("MAVEN_USER_HOME", ".m2")
    base = root if said.get("distributionBase") == "PROJECT" else Path(os.environ.get(variable) or Path.home() / folder)
    kept = base / said.get("distributionPath", "wrapper/dists")
    name = archive.rpartition(".")[0]
    if not name:
        return False
    if gradle:
        return any((kept / name).glob(f"*/{archive}.ok"))
    if "maven-wrapper.jar" in _read(root / "mvnw") and not (root / ".mvn/wrapper/maven-wrapper.jar").is_file():
        return False
    return any(any((kept / stem).glob(f"*{below}/bin/mvn*")) for stem in {name, name.removesuffix("-bin")} for below in ("", "/*"))


def _not_restored(root: Path) -> str:
    """A package that a .NET project below *root*, or one it refers to, names and that its last restore did not bring."""
    left, seen = [p for depth in ("", "*/", "*/*/") for p in root.glob(f"{depth}*.??proj")], set()
    while left:
        project = left.pop().resolve()
        text = "" if project in seen else _read(project)
        seen.add(project)
        left += [project.parent / other.replace("\\", "/") for other in re.findall(r"<ProjectReference\b[^>]*\bInclude=\"([^\"$]+)\"", text)]
        assets = _read(project.parent / "obj" / "project.assets.json")
        for name, version in re.findall(r"<PackageReference\b[^>]*?\bInclude=\"([^\"$]+)\"(?:[^>]*?\bVersion=\"([\w.+-]+)\")?", text) if assets else ():
            if not re.search(rf"\"{re.escape(name)}\": *\{{[^{{}}]*\"version\": *\"\[?" + (
                    rf"{re.escape(version)}(?:\.0)*[,\])\"]" if version else ""), assets, re.I):
                return f"{name} {version}".strip()
    return ""


def _deno_task(root: Path) -> str:
    """The command of the ``test`` task in the settings of Deno in *root*, "" when it is no single text."""
    text = "\n".join(_read(root / name) for name in languages.DENO_FILES)
    found = re.search(r'"tasks"\s*:\s*\{(?:[^{}]|\{[^{}]*\})*?"test"\s*:\s*(?:"([^"\\]*)"|\{\s*"command"\s*:\s*"([^"\\]*)"\s*\})', text)
    return (found.group(1) or found.group(2) or "").strip() if found else ""


def _fetches(file: Path) -> bool:
    """Whether the build file *file* of CMake or Meson tells the build to download code."""
    return file.suffix == ".wrap" or (file.name in ("CMakeLists.txt", "meson.build") or file.suffix == ".cmake") and bool(re.search(
        r"(?i)\bFetchContent_|\bExternalProject_Add|\bCPMAddPackage|\bfile\s*\(\s*DOWNLOAD|\bsubproject\s*\(", _read(file)))


def failed(tool: Optional[str], text: str, cwd: Path, root: Path, files: Iterable[str], changed: Iterable[str] = ()) -> bool:
    """Whether the output *text* of a red run of *tool* in *root* shows that the tests failed or the code does not
    compile: names of failing tests, a result line, or an error placed in a file of the project *cwd*. A build file
    counts when it is in *changed*. *files* are the test files that were asked for, relative to *cwd*."""
    from .failure_report import failing_ids
    from .testresults import FAILED, _by_any_tool
    packages = set(re.findall(r"^FAIL\t(\S+) \[\w+ failed\]", text, re.M))       # go: not built
    return bool(failing_ids(text) - packages) or (
        tool != "go" and _by_any_tool(text)[0] == FAILED) or bool(
        _NOT_LINKED.search(text) or places(text, cwd, root, [*files, *changed], changed))


def places(text: str, cwd: Path, root: Path, known: Iterable[str], changed: Iterable[str] = ()) -> set[str]:
    """The files of the project *cwd*, relative to it, in which the output *text* of a run in *root* places an error. A
    name without its folder is one of *known*. A line about something that is not fetched places none."""
    from .testresults import _ANSI
    from .session_tests import _SKIPPED_DIRS, is_code
    known, changed, found, fetched = list(known), set(changed), set(), not NOT_FETCHED.search(text)
    lines = _ANSI.sub("", text).splitlines()
    for at, line in enumerate(lines):
        head = lines[at - 1] if at and line.lstrip().startswith("--> ") else line
        if len(line) > _LINE_MAX or _NO_ERROR.search(head) or any(map(NOT_FETCHED.search, lines[max(at - 3, 0):at + 1])):
            continue
        for end in _PLACE.finditer(line):
            name = re.sub(r"^/(?=[A-Za-z]:)", "", re.split(r"[\s()\"'`\[\],;=]|file://", line[:end.end()])[-1])
            if is_unc_or_device_path(name):
                continue
            path = Path(name)
            full = Path(os.path.abspath(path if path.is_absolute() else root / path))
            rel = full.relative_to(cwd.resolve()).as_posix() if full.is_file() and full.is_relative_to(cwd.resolve()) else next(
                (file for file in known if Path(file).name == path.name), "")
            if rel and not _SKIPPED_DIRS & set(Path(rel).parts[:-1]) and (
                    rel in changed and fetched if _is_build_file(rel) else is_code(rel)):
                found.add(rel)
    if fetched:
        found |= {rel for rel in changed if _is_build_file(rel) and any(
            Path(rel).name in line and _TELLS.search(line) for line in lines if len(line) <= _LINE_MAX)}
    return found


def _is_build_file(rel: str) -> bool:
    name, (names, endings) = Path(rel).name, languages.build_files()
    return name in names or name.endswith((*endings, ".cmake", ".wrap")) or name.lower() in ("makefile", "gnumakefile")


def telling_line(text: str) -> str:
    """The first line of the output *text* that says what went wrong, else its first line."""
    from .testresults import _ANSI
    lines = [line.strip() for line in _ANSI.sub("", text).replace("(no output)", "").splitlines()]
    if "* What went wrong:" in lines:                                    # Gradle: this line and the one below it
        lines = [" ".join(line.lstrip("> ") for line in lines[lines.index("* What went wrong:") + 1:][:2])]
    lines = [line for line in lines if line and not line.startswith("$ ")]
    telling = next((line for line in lines if _TELLS.search(line) and not _SAYS_LITTLE.search(line)), lines[0] if lines else "")
    return telling[:200] or "it printed nothing"


def _names(rel: str, text: str) -> set[str]:
    """What the names of the tests in the file *rel* with *text* hold: the functions of Go and Rust, else the classes."""
    if rel.endswith(".go"):
        from .tools.shell import _RE_GO_TEST
        return set(_RE_GO_TEST.findall(text))
    if rel.endswith(".rs"):
        return set(re.findall(r"#\[[\w:]*test\b[^\]\n]*\]\s*(?:#\[[^\n]*\]\s*|//[^\n]*\s*)*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)", text))
    return {Path(rel).stem, *_TEST_CLASS.findall(text)}


def _belongs(root: Path, rel: str, name: str) -> bool:
    """Whether the test *name* of an output is one of the file *rel* in *root*. In Rust the name begins with the module."""
    if rel in name:
        return True
    if not _names(rel, _read(root / rel)) & {*re.findall(r"\w+", name), *re.findall(r"[\w-]+", name)}:
        return False
    parts = list(Path(rel).with_suffix("").parts)
    if not rel.endswith(".rs") or "src" not in parts:
        return True
    module = [part for part in parts[parts.index("src") + 1:] if part not in ("mod", "lib", "main")]
    source, first = root.joinpath(*parts[:parts.index("src") + 1]), name.split("::")[0]
    return name.startswith("::".join(module) + "::") if module else not (
        (source / f"{first}.rs").is_file() or (source / first).is_dir())


def _mentions(root: Path, rel: str, name: str) -> bool:
    """Whether the text of the file *rel* in *root* holds the suite of the test *name*, or the test when it has none."""
    words = re.findall(r"\w+", name.partition("(")[0])
    return not rel.endswith((".go", ".rs")) and bool(words) and words[-2:][0] in re.findall(r"\w+", _read(root / rel))


def unproven(tool: str, root: Path, files: list[str], text: str) -> dict[str, str]:
    """The *files* of a green run of *tool* in *root* of which its output *text* shows no test that passed, each with why.
    Only Go, Cargo and Maven name the tests or classes that ran, and make the programs it built; of the others none."""
    from .shown_tests import shown_tests
    from .testresults import SKIPPED
    if tool == "make":
        return {file: "nothing shows that it ran" for file in files if Path(file).stem not in text}
    if tool == "maven":
        classes = re.findall(r"Tests run: (\d+),.* Skipped: (\d+), Time elapsed: .*? in ([\w.$]+)$", text, re.M)
        passed, skipped = ({name for ran, left, name in classes if (int(ran) > int(left)) is well} for well in (True, False))
    elif tool in ("go", "cargo"):
        shown = shown_tests(text)
        passed, skipped = set(shown.passed), set(shown.skipped)
    else:
        return {}
    if not (passed or skipped):
        return {}
    left = {}
    for file in files:
        if not (any(_belongs(root, file, name) for name in passed) or passed and not _names(file, _read(root / file))):
            left[file] = SKIPPED if any(_belongs(root, file, name) for name in skipped) else "none of its tests ran"
    return left


# The lines of a compiler about code it does not take.
_NOT_COMPILED = re.compile(r":\d+(?::\d+)?: (?:fatal )?error:|\d\): (?:fatal )?error [A-Z]+\d+:")


def others(cwd: Path, root: Path, files: list[str], changed: Iterable[str], text: str) -> tuple[bool, list[str]]:
    """``(only, names)`` for the output *text* of a red run of all tests in *root*: the failing tests that belong to none
    of *files*, and whether nothing in it is about these, the files in *changed* or code that does not compile."""
    from .failure_report import failing_ids
    google_test = re.findall(r"^\[  FAILED  \] ([\w/]+\.[\w/]+)", text, re.M)
    names, asked = {*failing_ids(text), *google_test}, [(root / file).relative_to(cwd.resolve()).as_posix() for file in files]
    foreign = sorted(name for name in names if not any(
        _belongs(root, file, name) or _mentions(root, file, name) for file in files))
    if len(foreign) < len(names):
        return False, foreign
    if _NOT_COMPILED.search(text) or _NOT_LINKED.search(text) or places(text, cwd, root, [*asked, *changed], changed) & {*asked, *changed}:
        return False, []
    return True, foreign or ["a test that the output does not name"]
