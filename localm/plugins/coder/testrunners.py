# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test commands for build-tool projects: Maven, Gradle, .NET, CMake/ctest,
meson and make.

A :class:`TestPlan` is the ordered steps ``run_tests`` runs (configure, build,
test), stopping at the first that fails. A wrapper script the project ships
(``mvnw``, ``gradlew``) comes before the tool on PATH: it is the project's own
pinned build tool.

CMake uses, in order: the project's ``CMakePresets.json`` test preset, an
existing configured build folder of this source folder (built and tested, never
reconfigured, deleted or overwritten), or a fresh ``cmake -S . -B build`` when
no ``build`` folder exists. meson does the same with its build folders.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from localm.pathsafe import is_unc_or_device_path

from . import languages
from .data_guard import local_path
from .languages.getting import comes_from
from .marks import without, without_comments
from .testcalls import is_test_command, runs_tests  # noqa: F401
from .toolchains import LanguageContext, active_context

BUILD_TIMEOUT_S = 600


@dataclass(frozen=True)
class TestPlan:
    """What ``run_tests`` runs for a build-tool project.

    ``steps`` are ``(label, argv)`` pairs run in order; the last one runs the
    tests and receives ``extra_args``. ``note`` is said in the tool result
    (what was configured, and where). ``env`` holds variables to add to the
    environment (``JAVA_HOME``). ``fresh`` marks a plan whose first step
    configures a new build folder. ``timeout`` is the limit of each step in seconds, None for
    one that only ends a step that prints nothing (``TEST_IDLE_TIMEOUT_S``)."""
    runner: str
    steps: tuple
    note: str = ""
    fresh: bool = False
    env: dict = field(default_factory=dict)
    timeout: Optional[float] = BUILD_TIMEOUT_S


class NotRunnable(Exception):
    """The project has this kind of build but its tests cannot be run as it is;
    the message says why and what to do."""


def _which(name: str, cwd: Path) -> Optional[str]:
    """*name* from PATH, never from the current folder or inside *cwd*
    (``shell.resolve_tool``)."""
    from .tools.shell import resolve_tool
    return resolve_tool(name, cwd)


def _wrapper(cwd: Path, name: str) -> Optional[str]:
    """The project's wrapper script *name* (``mvnw``, ``gradlew``) for this OS."""
    candidates = ((name + ".cmd", name + ".bat") if sys.platform == "win32" else (name,))
    for candidate in candidates:
        path = cwd / candidate
        if path.is_file():
            return str(path.resolve())
    return None


def _address_names(url: str, gradle: bool, root: Path) -> Optional[set[str]]:
    """The names a wrapper in *root* can give the folder for the archive at *url*, Gradle's or a Maven script's; None when not certain."""
    script = "" if gradle else _read(root / ("mvnw.cmd" if sys.platform == "win32" else "mvnw"))
    if not re.fullmatch(r"https?://[!\"$&->A-\[\]-~]{1,500}", url) or not gradle and ("maven-mvnd-" in url or os.environ.get("MVNW_REPOURL")):
        return None
    def digits(number: int, base: int) -> str:
        return digits(number // base, base) + "0123456789abcdefghijklmnopqrstuvwxyz"[number % base] if number else ""
    if gradle:
        return {digits(int(hashlib.md5(url.encode(), usedforsecurity=False).hexdigest(), 16), base) for base in (32, 36)}
    if sys.platform == "win32":
        kind = re.search(r"\.(MD5|SHA256)\]::Create\(\)\.ComputeHash\(\[byte\[\]\]\[char\[\]\]\$distributionUrl\)", script)
        return {hashlib.new(kind.group(1), url.encode(), usedforsecurity=False).hexdigest()} if kind else None
    return {f"{sum(ord(one) * 31 ** at for at, one in enumerate(reversed(url))) % 2 ** 32:x}"} if "h * 31 +" in script else None


def wrapped_tools(root: Path, wrapper: str) -> list[Path]:
    """The folders of the build tool that *wrapper* (``gradlew``, ``mvnw``) starts by its settings file in *root*, empty
    when it was not downloaded."""
    gradle = wrapper == "gradlew"
    text = _read(root / ("gradle/wrapper/gradle-wrapper.properties" if gradle else ".mvn/wrapper/maven-wrapper.properties"))
    said = dict(re.findall(r"^[ \t]*(\w+)[ \t]*[=:][ \t]*(\S+)", text, re.M))
    archive = said.get("distributionUrl", "").rsplit("/", 1)[-1]
    variable, folder = ("GRADLE_USER_HOME", ".gradle") if gradle else ("MAVEN_USER_HOME", ".m2")
    base = root if said.get("distributionBase") == "PROJECT" else Path(os.environ.get(variable) or Path.home() / folder)
    name = archive.rpartition(".")[0]
    kept = base / said.get("distributionPath", "wrapper/dists")
    if not name or len(name) > 200 or any(local_path(str(path), str(base)) is None for path in (kept, kept / name)):
        return []
    names = _address_names(re.sub(r"\\(.)", r"\1", said["distributionUrl"]) if gradle else said["distributionUrl"], gradle, root)
    if gradle:
        return [done.parent for done in (kept / name).glob(f"*/{archive}.ok") if names is None or done.parent.name in names]
    return [program.parent.parent for stem in sorted({name, name.removesuffix("-bin")}) for below in ("", "/*")
            for program in (kept / stem).glob(f"*{below}/bin/mvn*") if names is None or program.relative_to(kept / stem).parts[0] in names]


def offline_build(cwd: Path, kind: str) -> Optional[list[str]]:
    """The start of a *kind* (``gradle`` or ``maven``) command that only checks and downloads nothing, None without the
    program: the version of the project's wrapper script, without such a script the one on PATH. Raises
    :class:`NotRunnable` when the script would have to download it."""
    program, script = ("gradle", "gradlew") if kind == "gradle" else ("mvn", "mvnw")
    exe = _which(program, cwd)
    if _wrapper(cwd, script):
        ends = (".cmd", ".bat") if sys.platform == "win32" else ("",)
        exe = next((str(path) for folder in wrapped_tools(cwd, script) for deep in ("", "*/") for end in ends
                    for path in folder.glob(f"{deep}bin/{program}{end}")), None)
        if exe is None:
            raise NotRunnable(f"{script} would have to download {kind.capitalize()} first")
    guard = Path(languages.__file__).with_name("only_checks.gradle")
    options = ("--no-daemon", "--continue", "--console=plain", "--init-script", str(guard),
               f"-Pkotlin.project.persistent.dir={cwd / 'build' / 'kotlin'}") if kind == "gradle" else ("-B", "-ntp", "-fae")
    return [exe, *next(tool.offline for tool in languages.TEST_TOOLS if tool.name == kind), *options] if exe else None


def _java_env(ctx: Optional[LanguageContext], cwd: Path) -> dict:
    """``JAVA_HOME`` for the user's java/javac toolchain path, else {}."""
    if ctx is None:
        return {}
    tool = ctx.toolchain_for(cwd, "java") or ctx.toolchain_for(cwd, "kotlin")
    if tool is None:
        return {}
    folder = Path(tool.path).resolve().parent
    home = folder.parent if folder.name.lower() == "bin" else folder
    return {"JAVA_HOME": str(home)}


def _makefile_target(cwd: Path) -> Optional[str]:
    for name in ("GNUmakefile", "makefile", "Makefile"):
        path = cwd / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for target in ("test", "check"):
            if re.search(rf"^{target}\s*:(?!=)", text, re.M):
                return target
    return None


def _has_dotnet_project(cwd: Path) -> bool:
    try:
        entries = list(cwd.iterdir())
    except OSError:
        return False
    if any(p.suffix in (".sln", ".slnx", ".csproj", ".fsproj") for p in entries):
        return True
    for sub in entries:
        try:
            if sub.is_dir() and not sub.name.startswith(".") and any(
                    p.suffix in (".csproj", ".fsproj") for p in sub.iterdir()):
                return True
        except OSError:
            continue
    return False


def present_kinds(cwd: Path) -> list[str]:
    """The build-tool kinds whose project files are in *cwd*, in the order of
    ``languages.STARTED``."""
    def there(tool) -> bool:
        if tool.name == "dotnet":
            return _has_dotnet_project(cwd)
        if tool.name == "make":
            return _makefile_target(cwd) is not None
        if tool.by_path:
            from .php_ruby import present
            return present(tool.name, cwd)
        return any((cwd / name).is_file() for name in tool.project_files)
    return [tool.name for tool in languages.STARTED if there(tool)]


# --------------------------------------------------------------------------- #
#  CMake                                                                        #
# --------------------------------------------------------------------------- #

def _cache_source(build: Path) -> Optional[str]:
    """The source folder recorded in *build*'s ``CMakeCache.txt``, or None."""
    try:
        text = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = re.search(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.*)$", text, re.M)
    return m.group(1).strip() if m else None


def _same_folder(a: str, b: Path) -> bool:
    if local_path(a, str(b)) is None:
        return False
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


def _configured(build: Path, cwd: Path) -> bool:
    """True when *build* holds a ``CMakeCache.txt`` whose source folder is *cwd*."""
    return local_path(str(build), str(cwd)) is not None and build.is_dir() and (src := _cache_source(build)) is not None and _same_folder(src, cwd)


def configured_cmake_dirs(cwd: Path) -> list[Path]:
    """Build folders of *cwd*'s CMake project that are configured for it
    (``build``, ``cmake-build-*``, ``out/build/*`` holding a ``CMakeCache.txt``
    whose source folder is *cwd*)."""
    candidates = [cwd / "build"]
    try:
        candidates += sorted(p for p in cwd.iterdir() if p.name.startswith("cmake-build-"))
    except OSError:
        pass
    out = cwd / "out" / "build"
    if out.is_dir():
        try:
            candidates += sorted(p for p in out.iterdir() if p.is_dir())
        except OSError:
            pass
    return [p for p in candidates if _configured(p, cwd)]


def _build_type(build: Path) -> Optional[str]:
    """The build type (Debug, Release ...) to use in the CMake folder *build*, None
    when it holds one only: the one built last, else Debug, else the first."""
    try:
        cache = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
        found = re.search(r"^CMAKE_CONFIGURATION_TYPES:\w+=(.+)$", cache, re.M)
        types = [name for name in found.group(1).strip().split(";") if name] if found else []
        built = {max(file.stat().st_mtime for file in files): name for name in types
                 if (files := [file for deep in range(5) for file in build.glob(f"{'*/' * deep}{name}/*")])}
    except OSError:
        return None
    return built[max(built)] if built else "Debug" if "Debug" in types else types[0] if types else None


def with_build_type(plan: TestPlan, extra_args: str) -> TestPlan:
    """*plan* with the build type that *extra_args* name for ctest (``-C Release``)
    in its build step too."""
    named = re.search(r"(?:^|\s)(?:-C|--build-config)[ =](\w[\w.-]*)(?=\s|$)", extra_args or "")
    if plan.runner != "ctest" or not named:
        return plan
    return replace(plan, steps=tuple(
        (label, (*argv[:3], "--config", named.group(1)) if label == "build" and "--preset" not in argv else argv)
        for label, argv in plan.steps), note=re.sub(r" Build type: \w+\.", f" Build type: {named.group(1)}.", plan.note))


def _binary_dir(cwd: Path, name: str, configures: list) -> Optional[Path]:
    """The ``binaryDir`` of the configure preset *name* (looked up through its
    ``inherits``), with ``${sourceDir}``, ``${sourceParentDir}``,
    ``${sourceDirName}`` and ``${presetName}`` filled in and a relative path
    taken from *cwd*. None when no preset in the chain sets one or it uses
    another macro or leads to another computer."""
    by_name = {p.get("name"): p for p in configures}
    queue, seen = [name], set()
    while queue:
        current = queue.pop(0)
        if current in seen or current not in by_name:
            continue
        seen.add(current)
        preset = by_name[current]
        value = preset.get("binaryDir")
        if isinstance(value, str) and value:
            for macro, text in (("${sourceDir}", str(cwd)), ("${sourceParentDir}", str(cwd.parent)),
                                ("${sourceDirName}", cwd.name), ("${presetName}", name)):
                value = value.replace(macro, text)
            if "${" in value or "$env{" in value or "$penv{" in value:
                return None
            return cwd / value if local_path(value, str(cwd)) is not None else None
        parents = preset.get("inherits")
        queue += [parents] if isinstance(parents, str) else [
            x for x in parents or [] if isinstance(x, str)]
    return None


def _presets(cwd: Path) -> Optional[tuple[str, Optional[str], str, Optional[Path], Optional[str]]]:
    """``(configure preset, build preset or None, test preset, its build
    folder or None, its build type or None)`` from the project's CMake presets: the first visible test
    preset, the presets it names, and the configure preset's ``binaryDir``
    (:func:`_binary_dir`). None when there is no usable test preset."""
    merged: dict[str, list] = {"configurePresets": [], "buildPresets": [], "testPresets": []}
    for name in ("CMakePresets.json", "CMakeUserPresets.json"):
        try:
            data = json.loads((cwd / name).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(data, dict):
            for key in merged:
                if isinstance(data.get(key), list):
                    merged[key] += [p for p in data[key] if isinstance(p, dict)]
    tests = [p for p in merged["testPresets"] if not p.get("hidden") and p.get("name")]
    if not tests:
        return None
    test = tests[0]
    configure = test.get("configurePreset")
    if not isinstance(configure, str):
        return None
    build = next((p for p in merged["buildPresets"]
                  if not p.get("hidden") and p.get("configurePreset") == configure
                  and isinstance(p.get("name"), str)), {})
    kind = build.get("configuration") or test.get("configuration")
    return (configure, build.get("name"), test["name"], _binary_dir(cwd, configure, merged["configurePresets"]),
            kind if isinstance(kind, str) else None)


def _cmake_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str = "") -> TestPlan:
    cmake = _which("cmake", cwd)
    ctest = _which("ctest", cwd)
    if not cmake or not ctest:
        raise NotRunnable("CMake is not installed (cmake and ctest are not on PATH)." + comes_from("cmake"))
    only = (f" Ran only the tests of {subdir}/ (ctest --test-dir <build folder>/{subdir})."
            if subdir else "")
    presets = _presets(cwd)
    if presets is not None:
        configure, build, test, binary, kind = presets
        steps: list[tuple[str, tuple[str, ...]]] = [("configure", (cmake, "--preset", configure))]
        if build:
            steps.append(("build", (cmake, "--build", "--preset", build)))
        if subdir:
            if binary is None:
                raise NotRunnable(
                    "The project's CMake presets do not say where the build folder is, so "
                    f"the tests of {subdir}/ cannot be picked by folder. Run run_tests "
                    "without a path and name the tests with tests=.")
            if kind is None and (kind := _build_type(binary)) and build:
                steps[-1] = ("build", (*steps[-1][1], "--config", kind))
            steps.append(("test", (ctest, "--test-dir", str(binary / subdir),
                                   "--output-on-failure", *(("-C", kind) if kind else ()))))
        else:
            steps.append(("test", (ctest, "--preset", test, "--output-on-failure")))
        return TestPlan("ctest", tuple(steps),
                        note=f"Used the project's CMake presets: configure '{configure}'"
                             + (f", build '{build}'" if build else "") + f", test '{test}'."
                             + only,
                        fresh=not _configured(binary, cwd) if binary is not None
                        else not configured_cmake_dirs(cwd))
    dirs = configured_cmake_dirs(cwd)
    if dirs:
        rel = dirs[0].relative_to(cwd).as_posix()
        test_dir = f"{rel}/{subdir}" if subdir else rel
        kind = _build_type(dirs[0])
        return TestPlan("ctest", (("build", (cmake, "--build", rel, *(("--config", kind) if kind else ()))),
                                  ("test", (ctest, "--test-dir", test_dir, "--output-on-failure",
                                            *(("-C", kind) if kind else ())))),
                        note=f"Built and tested the existing build folder {rel}/."
                             + (f" Build type: {kind}." if kind else "") + only)
    if (cwd / "build").exists():
        raise NotRunnable(
            "build/ exists but is not a CMake build folder of this project (no "
            "CMakeCache.txt for it), so it was left alone. Configure a build folder "
            "yourself (cmake -S . -B <folder>), then run run_tests again.")
    configure_cmd = [cmake, "-S", ".", "-B", "build"]
    for lang, var in (("cpp", "CMAKE_CXX_COMPILER"), ("c", "CMAKE_C_COMPILER")):
        tool = ctx.toolchain_for(cwd, lang) if ctx is not None else None
        if tool is not None:
            configure_cmd.append(f"-D{var}={tool.path}")
    test_dir = f"build/{subdir}" if subdir else "build"
    # Visual Studio, CMake's default on Windows, needs a build type; other tools ignore it.
    kinds = (("--config", "Debug"), ("-C", "Debug")) if sys.platform == "win32" else ((), ())
    return TestPlan("ctest", (("configure", tuple(configure_cmd)),
                              ("build", (cmake, "--build", "build", *kinds[0])),
                              ("test", (ctest, "--test-dir", test_dir, "--output-on-failure", *kinds[1]))),
                    note="Configured the project into build/ (cmake -S . -B build)." + only,
                    fresh=True)


def _meson_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str) -> TestPlan:
    meson = _which("meson", cwd)
    if not meson:
        raise NotRunnable("meson is not installed (not on PATH)." + comes_from("meson"))
    for name in ("build", "builddir", "_build"):
        folder = cwd / name
        if (folder / "meson-private").is_dir():
            return TestPlan("meson", (("test", (meson, "test", "-C", name)),),
                            note=f"Tested the existing build folder {name}/.")
    if (cwd / "build").exists():
        raise NotRunnable(
            "build/ exists but is not a meson build folder, so it was left alone. "
            "Set one up yourself (meson setup <folder>), then run run_tests again.")
    return TestPlan("meson", (("configure", (meson, "setup", "build")),
                              ("test", (meson, "test", "-C", "build"))),
                    note="Set up the project into build/ (meson setup build).",
                    fresh=True)


# --------------------------------------------------------------------------- #
#  Plans                                                                        #
# --------------------------------------------------------------------------- #

# The kinds whose tests can be limited to one module folder of the build.
MODULE_KINDS = {tool.name: tool.module_files for tool in languages.STARTED if tool.module_files}


def module_of(cwd: Path, kind: str, path: str) -> Optional[str]:
    """The module folder of *path* in the *kind* build rooted at *cwd*: the
    nearest folder from *path* up to *cwd* (excluded) holding the kind's build
    file (:data:`MODULE_KINDS`), as a POSIX path relative to *cwd*. None when
    there is none, *kind* has no modules, or *path* is not inside *cwd*."""
    names = MODULE_KINDS.get(kind)
    if not names or not path or path in (".", "./"):
        return None
    base = cwd.resolve()
    target = (base / path).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    folder = target if target.is_dir() else target.parent
    while folder != base and folder.parent != folder:
        if any((folder / n).is_file() for n in names):
            return folder.relative_to(base).as_posix()
        folder = folder.parent
    return None


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


_QUOTED = r"""(?:'([^']*)'|"([^"]*)")"""


def _gradle_settings(root: Path) -> Optional[Path]:
    """The ``settings.gradle`` or ``settings.gradle.kts`` file of the build at
    *root*, or None."""
    for name in ("settings.gradle", "settings.gradle.kts"):
        if (root / name).is_file():
            return root / name
    return None


def _include_args(text: str, at: int) -> Optional[list[str]]:
    """The quoted names of the Gradle ``include`` whose arguments start at
    *at* in *text*: ``include 'a', 'b'`` (Groovy, a comma carries the list to
    the next line) or ``include("a",\n "b")`` (any layout inside the
    parentheses). None when an argument is not a plain quoted name (a
    variable, an interpolated ``${...}`` or ``$name``, code)."""
    n = len(text)

    def skip(i: int, newlines: bool) -> int:
        while i < n and (text[i] in " \t" or (newlines and text[i] in "\r\n")):
            i += 1
        return i

    i = skip(at, False)
    paren = i < n and text[i] == "("
    if paren:
        i += 1
    args: list[str] = []
    quoted = re.compile(_QUOTED)
    while True:
        i = skip(i, paren or bool(args))
        if paren and args and i < n and text[i] == ")":
            return args
        m = quoted.match(text, i)
        if not m:
            return None
        value = m.group(1) if m.group(1) is not None else m.group(2)
        if "$" in value:
            return None
        args.append(value)
        i = skip(m.end(), paren)
        if i < n and text[i] == ",":
            i += 1
            continue
        if paren:
            return args if i < n and text[i] == ")" else None
        return args


def gradle_projects(root: Path) -> Optional[dict[str, str]]:
    """The Gradle subprojects the settings file at *root* includes, as
    ``{folder: project path}``: *folder* is a POSIX path relative to *root*,
    *project path* the task prefix (``:libs:core``). Reads every ``include``
    (:func:`_include_args`) and every ``project(':x').projectDir =
    file('dir')`` (or ``new File(settingsDir, 'dir')``, ``File(rootDir,
    "dir")``), with comments removed. None when there is no settings file, or
    when any ``include`` or ``projectDir`` cannot be read as plain names and a
    relative folder inside *root*, so the caller accepts every folder."""
    settings = _gradle_settings(root)
    if settings is None:
        return None
    text = without_comments(_read(settings), {})
    paths: list[str] = []
    for call in re.finditer(r"\binclude\b", text):
        found = _include_args(text, call.end())
        if found is None:
            return None
        paths += found
    folders = {}
    for project in paths:
        project = ":" + project.lstrip(":")
        folder = folders[project] = project.strip(":").replace(":", "/")
        if is_unc_or_device_path(folder):
            return None
    moved = list(re.finditer(
        r"project\s*\(\s*" + _QUOTED + r"\s*\)\s*\.projectDir\s*=\s*"
        r"(?:new\s+)?(?:file|File)\s*\(\s*(?:(?:settingsDir|rootDir|rootProject\.projectDir)"
        r"\s*,\s*)?" + _QUOTED + r"\s*\)", text))
    if len(moved) != len(re.findall(r"\.projectDir\s*=", text)):
        return None
    base = root.resolve()
    for m in moved:
        project = ":" + (m.group(1) or m.group(2) or "").lstrip(":")
        folder = (m.group(3) or m.group(4) or "").replace("\\", "/")
        if "$" in project or "$" in folder or not folder or os.path.isabs(folder) \
                or re.match(r"[A-Za-z]:", folder) or folder.startswith("/"):
            return None
        if project not in folders:
            continue
        try:
            folders[project] = (root / folder).resolve().relative_to(base).as_posix()
        except ValueError:
            return None
    return {folder: project for project, folder in folders.items()}


_CMAKE_ROOT_VARS = ("CMAKE_SOURCE_DIR", "PROJECT_SOURCE_DIR")
_CMAKE_HERE_VARS = ("CMAKE_CURRENT_SOURCE_DIR", "CMAKE_CURRENT_LIST_DIR")


_CMAKE_EXPANSIONS = 32


def _cmake_subdirs(folder: Path, root: Path) -> Optional[list[Path]]:
    """The folders the ``add_subdirectory`` calls in *folder*'s
    ``CMakeLists.txt`` can name, resolved. Line and bracket comments are
    removed; ``${CMAKE_CURRENT_SOURCE_DIR}``, ``${CMAKE_CURRENT_LIST_DIR}``
    (*folder*), ``${CMAKE_SOURCE_DIR}``, ``${PROJECT_SOURCE_DIR}`` (*root*)
    and every literal value a ``set()`` in that file gives a variable are
    expanded, each value tried (a variable set in two ``if()`` branches gives
    both folders), values that hold variables expanded again. None when an
    argument keeps a variable that cannot be expanded, has more than
    ``_CMAKE_EXPANSIONS`` forms, or does not finish expanding (a variable set
    to a value that holds itself)."""
    text = without(_read(folder / "CMakeLists.txt"), r"#\[(=*)\[", r"]\1]")
    text = re.sub(r"#[^\n]*", "", text)
    names: dict[str, set[str]] = {v: {str(root)} for v in _CMAKE_ROOT_VARS}
    names.update({v: {str(folder)} for v in _CMAKE_HERE_VARS})
    for m in re.finditer(r"\bset\s*\(\s*(\w+)\s+(\"[^\"]*\"|[^\s)]+)\s*\)", text, re.I):
        if m.group(1) not in _CMAKE_ROOT_VARS + _CMAKE_HERE_VARS:
            names.setdefault(m.group(1), set()).add(m.group(2).strip('"'))
    variable = re.compile(r"\$\{(\w+)\}")

    def forms(arg: str) -> Optional[set[str]]:
        done: set[str] = set()
        todo = [arg]
        steps = 0
        while todo:
            steps += 1
            if steps > 8 * _CMAKE_EXPANSIONS:
                return None
            value = todo.pop()
            m = variable.search(value)
            if m is None:
                if "${" in value or "$ENV{" in value:
                    return None
                done.add(value)
            elif m.group(1) not in names:
                return None
            else:
                todo += [value[:m.start()] + v + value[m.end():] for v in names[m.group(1)]]
            if len(done) + len(todo) > _CMAKE_EXPANSIONS:
                return None
        return done

    out = []
    for m in re.finditer(r"\badd_subdirectory\s*\(\s*(\"[^\"]*\"|[^\s)]+)", text, re.I):
        found = forms(m.group(1).strip('"'))
        if found is None:
            return None
        out += [(folder / arg).resolve() for arg in found]
    return out


def _not_a_module(cwd: Path, kind: str, subdir: str) -> Optional[str]:
    """Why the folder *subdir* is not a module of the *kind* build rooted at
    *cwd*, naming its build file, or None when it is one: a ``<module>`` of a
    ``pom.xml`` above it resolves to it; the root settings file includes a
    project in that folder (:func:`gradle_projects`); an ``add_subdirectory``
    of a ``CMakeLists.txt`` above it resolves to it (:func:`_cmake_subdirs`).
    None too when a settings file or ``CMakeLists.txt`` names its folders in
    code that cannot be read as text."""
    base = cwd.resolve()
    target = (base / subdir).resolve()
    if kind == "gradle":
        settings = _gradle_settings(base)
        if settings is None:
            return (f"{subdir}/build.gradle is not a module of the root build (there is no "
                    "settings.gradle at the project root), so its tests cannot be run from "
                    f"the root build. Run them with run_shell in {subdir}/.")
        projects = gradle_projects(base)
        if projects is None or subdir in projects:
            return None
        return (f"{subdir}/build.gradle is not included in {settings.name} (no project "
                f"there has the folder {subdir}), so its tests cannot be run from the root "
                f"build. Run them with run_shell in {subdir}/, or include it.")
    folder = target.parent
    while True:
        if kind == "maven" and (folder / "pom.xml").is_file():
            for value in re.findall(r"<module>([^<]+)</module>",
                                    _read(folder / "pom.xml")):
                if (folder / value.strip()).resolve() == target:
                    return None
        if kind == "cmake" and (folder / "CMakeLists.txt").is_file():
            subdirs = _cmake_subdirs(folder, base)
            if subdirs is None or target in subdirs:
                return None
        if folder == base or folder.parent == folder:
            break
        folder = folder.parent
    file = {"maven": "pom.xml", "cmake": "CMakeLists.txt"}[kind]
    how = {"maven": f"no <module> of a pom.xml above it names {subdir}",
           "cmake": f"no add_subdirectory above it names {subdir}"}[kind]
    return (f"{subdir}/{file} is not a module of the root build ({how}), so its tests "
            f"cannot be run from the root build. Run them with run_shell in {subdir}/, or "
            "add it to the root build.")


def _maven_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str) -> TestPlan:
    exe = _wrapper(cwd, "mvnw") or _which("mvn", cwd)
    if not exe:
        raise NotRunnable("Maven is not installed (mvn is not on PATH) and the "
                          "project has no mvnw wrapper." + comes_from("mvn"))
    if subdir:
        return TestPlan("maven", (("test", (exe, "-B", "-ntp", "-pl", subdir, "-am",
                                            "-Dsurefire.failIfNoSpecifiedTests=false",
                                            "test")),),
                        note=f"Ran module {subdir} from the root pom.xml (-pl {subdir} -am, "
                             "which also builds and tests the modules it depends on).",
                        env=_java_env(ctx, cwd))
    return TestPlan("maven", (("test", (exe, "-B", "-ntp", "test")),),
                    env=_java_env(ctx, cwd))


def _gradle_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str) -> TestPlan:
    exe = _wrapper(cwd, "gradlew") or _which("gradle", cwd)
    if not exe:
        raise NotRunnable("Gradle is not installed (gradle is not on PATH) and "
                          "the project has no gradlew wrapper." + comes_from("gradle"))
    tasks = _gradle_tasks(cwd, subdir)
    return TestPlan("gradle", (("test", (exe, *tasks, "--console=plain")),),
                    note=f"Ran subproject {subdir} from the root build ({tasks[0]})." if subdir else "",
                    env=_java_env(ctx, cwd))


def gradle_test_task(folder: Path) -> tuple[str, bool]:
    """The task that runs the tests of the Gradle project in *folder*, and whether it takes ``--tests``."""
    text = "\n".join(line for name in ("build.gradle", "build.gradle.kts") for line in _read(folder / name).splitlines()
                     if not re.search(r"\bapply\b\W*false|^\s*//", line))
    android = re.search(r"com\.android\.|plugins\.android|\bandroid *\{", text, re.I)
    if re.search(r"kotlin\W{0,3}multiplatform|plugins\.multiplatform", text, re.I):
        if jvm := re.search(r"\bjvm\s*(?:\(\s*(?:[\"'](\w+))?|\{)", text):
            return f"{jvm.group(1) or 'jvm'}Test", True
        if not android:
            return "allTests", False
    if android:
        return ("test", False) if "productFlavors" in text else ("testDebugUnitTest", True)
    return "test", True


def _gradle_tasks(cwd: Path, subdir: str, named: bool = False) -> list[str]:
    """The tasks that run the tests of the Gradle build in *cwd*, or of its module *subdir*. With *named* each takes
    ``--tests``; none when no task does."""
    base = cwd.resolve()
    projects = gradle_projects(base) or {}
    if subdir:
        task, takes = gradle_test_task(base / subdir)
        return [f"{projects.get(subdir) or ':' + subdir.replace('/', ':')}:{task}"] if takes or not named else []
    found = [(project, *gradle_test_task(base / folder)) for folder, project in {"": "", **projects}.items()
             if (base / folder / "src").is_dir()]
    if named and any(task != "test" or not takes for _, task, takes in found):
        return [f"{project}:{task}" for project, task, takes in found if takes]
    return sorted({"test" if task == "testDebugUnitTest" else task for _, task, _ in found}) or ["test"]


def _dotnet_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str) -> TestPlan:
    exe = (ctx.tool("csharp", "dotnet", cwd) if ctx is not None else None) or _which("dotnet", cwd)
    if not exe:
        raise NotRunnable(".NET is not installed (dotnet is not on PATH)." + comes_from("dotnet"))
    return TestPlan("dotnet", (("test", (exe, "test")),))


def _make_plan(cwd: Path, ctx: Optional[LanguageContext], subdir: str) -> TestPlan:
    target = _makefile_target(cwd)
    exe = _which("make", cwd) or (_which("mingw32-make", cwd) if sys.platform == "win32" else None)
    if not target:
        raise NotRunnable("The Makefile has no test or check target.")
    if not exe:
        raise NotRunnable("make is not installed (not on PATH)." + comes_from("make"))
    return TestPlan("make", (("test", (exe, target)),))


# The kinds whose plan takes the path of a file or folder.
BY_PATH = frozenset(tool.name for tool in languages.STARTED if tool.by_path)
_PLANS = {"maven": _maven_plan, "gradle": _gradle_plan, "dotnet": _dotnet_plan,
          "cmake": _cmake_plan, "meson": _meson_plan, "make": _make_plan}


def build_plan(kind: str, cwd: Path, ctx: Optional[LanguageContext] = None,
               subdir: str = "", picks: Sequence[str] = (), path: str = "") -> TestPlan:
    """The :class:`TestPlan` for the build-tool *kind* in *cwd*; with *subdir*
    (a module folder from :func:`module_of`), only that module's tests run
    from the root build: ``mvn -pl <subdir> -am`` (which also builds the
    modules it depends on), ``gradle :<sub>:<project>:test``, or ctest in that
    folder of the build folder. *picks* are the arguments that pick single tests
    (``TestTool.by_name``), *path* is the file or folder whose tests one of :data:`BY_PATH` runs. Raises :class:`NotRunnable` when its tests
    cannot be run as the project is, also when *subdir* is not listed as a
    module by a build file above it (:func:`_not_a_module`)."""
    ctx = ctx if ctx is not None else active_context()
    if subdir and kind not in MODULE_KINDS:
        raise ValueError(f"{kind} has no module folders")
    if subdir:
        reason = _not_a_module(cwd, kind, subdir)
        if reason:
            raise NotRunnable(reason)
    if kind in BY_PATH:
        from .php_ruby import PLANS
        return PLANS[kind](kind, cwd, ctx, "" if path in (".", "./") else path, tuple(picks))
    if kind not in _PLANS:
        raise ValueError(f"unknown build kind {kind!r}")
    plan = _PLANS[kind](cwd, ctx, subdir)
    if not picks:
        return plan
    label, argv = plan.steps[-1]
    if kind == "gradle":        # each task takes the options behind it
        if not (tasks := _gradle_tasks(cwd, subdir, named=True)):
            raise NotRunnable("The Gradle task that runs these tests cannot run single ones. Run all of them.")
        argv, picks = (argv[0], "--console=plain"), [word for task in tasks for word in (task, *picks)]
    return replace(plan, steps=(*plan.steps[:-1], (label, (*argv, *picks))))


def tool_of_file(file: str) -> str:
    """The test tool that alone runs the test *file*, by its name (``TestTool.runs``), "" for any other file."""
    lang = languages.of_file(file)
    return next((tool.name for tool in languages.STARTED if tool.runs and lang and tool.name in lang.test_tools and re.search(tool.runs, file)), "")


def starts(language: languages.Language) -> bool:
    """Whether :func:`tool_for` or the project's own script can start a test tool of *language*."""
    return language.test_family in ("python", "js") or any(name in _PLANS or name in BY_PATH or name in ("cargo", "go")
                                                           for name in language.test_tools)


def tool_for(cwd: Path, test: str) -> tuple[str, Optional[TestPlan]]:
    """The test tool the project in *cwd* has for the language of the file *test*, with its plan when it is a build
    tool (:func:`build_plan`). Raises :class:`NotRunnable` when it has none, or none that can run or that LocaLM starts."""
    lang, here, why = languages.of_file(test), present_kinds(cwd), None
    tools, files = (lang.test_tools, lang.project_files) if lang else ((), ())
    for name in [own] if (own := tool_of_file(test)) else tools:
        if name in ("cargo", "go") and any((cwd / file).is_file() for file in files):
            return name, None
        if (name in _PLANS or name in BY_PATH) and name in here:
            try:
                return name, build_plan(name, cwd)
            except NotRunnable as e:
                why = why or e
    if lang and tools and not starts(lang):
        shown = next(program for tool in languages.STARTED if tool.name == tools[0] for program in tool.programs.values())
        raise NotRunnable(f"LocaLM does not start {shown} itself")
    raise why or NotRunnable(f"the project has no test tool for {test} that is known")


# Most characters of the options that pick tests; Windows takes about 32,000 for a whole command.
_PICKS_MAX = 6000
_TEST_CLASS = re.compile(r"^[ \t]*(?:[\w@]+[ \t]+)*(?:class|object|module|type)[ \t]+(\w+)", re.MULTILINE)


def picked(kind: str, cwd: Path, files: list[str]) -> list[tuple[list[str], str, str]]:
    """The runs of the test *files* (relative to *cwd*) with the test tool *kind*, each as its files and the ``path``
    and ``extra_args`` of run_tests: the tests of the files in one Go package, the integration tests of a Rust crate,
    the test classes in one module of a build, each file of PHP or Ruby. All tests where they cannot be picked by file or are too many."""
    whole = [(files, ".", "")]
    if kind in BY_PATH and kind != "composer":
        return [([file], file, "") for file in files]
    if kind == "cargo":
        named = " ".join(f"--test {Path(Path(f).parts[1]).stem}" for f in files if f.startswith("tests/"))
        return [(files, ".", named)] if all(f.startswith("tests/") for f in files) and len(named) < _PICKS_MAX else whole
    if kind == "go":
        return _go_packages(cwd, files)
    if kind not in ("maven", "gradle", "dotnet") or kind == "dotnet" and any(
            "Microsoft.Testing.Platform" in _read(folder / "global.json") for folder in (cwd, *cwd.parents)):
        return whole
    by_name = next(tool.by_name[kind] for tool in languages.STARTED if tool.name == kind)
    runs = []
    for module, mine in grouped(files, lambda file: module_of(cwd, kind, file) or ".").items():
        names = dict.fromkeys(name for file in mine for name in (Path(file).stem, *_TEST_CLASS.findall(_read(cwd / file))))
        extra = re.sub(r"(?<![A-Za-z])Name=", "FullyQualifiedName~", " ".join(by_name(list(names))))      # classes, by a part
        takes = len(extra) < _PICKS_MAX and (kind != "gradle" or gradle_test_task(cwd / module)[1])
        runs.append((mine, module, extra if takes else ""))
    return runs


def grouped(files: list[str], key: Callable[[str], Any]) -> dict[Any, list[str]]:
    """The *files* by their *key*, in order."""
    found: dict[Any, list[str]] = {}
    for file in files:
        found.setdefault(key(file), []).append(file)
    return found


def _go_packages(cwd: Path, files: list[str]) -> list[tuple[list[str], str, str]]:
    """:func:`picked` for Go. With a file that holds no test itself all tests of its package run."""
    from .tools.shell import _RE_GO_TEST
    runs = []
    for folder, mine in grouped(files, lambda file: Path(file).parent.as_posix()).items():
        tests = {f: _RE_GO_TEST.findall(_read(cwd / f)) for f in (
            *mine, *(p.relative_to(cwd).as_posix() for p in sorted((cwd / folder).glob("*_test.go"))))}
        names = [name for f in mine for name in tests[f]] if all(tests[f] for f in mine) else []
        holder, picks = next((f for f in tests if tests[f]), mine[0]), f"-run ^({'|'.join(names)})$"
        runs.append((mine, holder, picks if names and len(picks) < _PICKS_MAX else "-run ."))
    return runs


def chosen_kinds(cwd: Path, ctx: Optional[LanguageContext] = None) -> list[str]:
    """The runner kinds of each language the user set for *cwd* (``--language``,
    GUI, MCP, config), the deepest folder's choice first; empty when the user
    set none."""
    ctx = ctx if ctx is not None else active_context()
    first: list[str] = []
    if ctx is None:
        return first
    rel = ctx._folder_of(cwd) or ""
    entries = list(ctx.settings.languages) + list(ctx.settings.config_languages)
    entries = [e for e in entries if e[0] == "" or rel == e[0] or rel.startswith(e[0] + "/")]
    entries.sort(key=lambda e: -len(e[0]))
    for _, name, _ in entries:
        for kind in languages.tools_of(name):
            if kind not in first:
                first.append(kind)
    return first


def preferred_order(cwd: Path, ctx: Optional[LanguageContext] = None) -> list[str]:
    """Every runner kind, the user's chosen language's kinds first
    (:func:`chosen_kinds`), then the rest in the order of ``languages.STARTED``."""
    first = chosen_kinds(cwd, ctx)
    return first + [tool.name for tool in languages.STARTED if tool.name not in first]


def shell_join(argv) -> str:
    """*argv* as one command line for the platform shell (cmd on Windows)."""
    if sys.platform == "win32":
        special = set(" \t&|<>^(),;=!")
        return " ".join(f'"{a}"' if (not a or any(c in special for c in a)) else a
                        for a in argv)
    import shlex
    return shlex.join(argv)


def plan_as_command(plan: TestPlan) -> Union[list, str]:
    """*plan* as one verify command: the argv of a single step, else the steps
    joined with ``&&`` for the platform shell. A plan with an environment
    (:func:`run_env`) is always a shell string that sets it first."""
    if len(plan.steps) == 1 and not plan.env:
        return list(plan.steps[0][1])
    parts = [shell_join(step) for _, step in plan.steps]
    if plan.env:
        if sys.platform == "win32":
            parts[:0] = [f'set "{k}={v}"' for k, v in plan.env.items()]
        else:
            import shlex
            parts[:0] = [f"export {k}={shlex.quote(v)}" for k, v in plan.env.items()]
    return " && ".join(parts)


def run_env(plan: TestPlan) -> Optional[dict]:
    """The environment for *plan*'s steps, or None for the inherited one."""
    if not plan.env:
        return None
    env = dict(os.environ)
    env.update(plan.env)
    return env


# A test run stopped for printing nothing this long (seconds). A run that keeps
# printing is never cut.
TEST_IDLE_TIMEOUT_S = 300
