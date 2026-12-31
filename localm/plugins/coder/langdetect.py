# SPDX-License-Identifier: AGPL-3.0-or-later
"""The languages a project is written in and the version each targets, read
from the project's own files. A folder without any build file has the languages
of its source files, most files first and without a version.

Detection only reads files; it never starts a process. Each language found is a
:class:`ProjectLanguage` naming the file and key its version came from. The
primary language comes first. A project with no signal yields an empty tuple.

Results are cached per project folder, keyed by the names and modification
times of the build files in it (one directory listing per call), so a change to
``pyproject.toml`` or ``pom.xml`` is seen on the next call.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from . import languages
from .data_guard import near_path
from .indexer import _SKIP_DIRS
from .languages.powershell import POWERSHELL

# Canonical language names and how each is shown.
DISPLAY_NAMES = {lang.name: lang.shown for lang in languages.KNOWN}

_ALIASES = languages.aliases()

# Source file extensions counted to order the languages of a mixed project.
_EXTENSIONS = languages.by_ending("counted")
_FILE_LANGUAGES = languages.by_ending("file")

_COUNT_LIMIT = 20_000
_COUNT_FOLDERS = 500
_COUNT_DEPTH = 8
_READ_LIMIT = 512 * 1024

PROJECT_VENV_NAMES = (".venv", "venv", "env", ".env")

_MANIFESTS, _MANIFEST_SUFFIXES = languages.build_files()
# Build files that refine a project's languages but do not make a folder a
# project of its own when a project file sits above it.
_AUX_MANIFESTS = languages.helping_files()
_PART_WITH = languages.part_with()
# The languages no project file names, with the number of files from which they count beside another language.
_BESIDE = {lang.name: lang.beside for lang in languages.KNOWN if lang.beside}
# A line of a PowerShell script or module manifest that names the oldest version it takes.
_PS_VERSION = re.compile(r"(?im)^[ \t]*(?:#requires\b[^\n]*?[ \t]-version[ \t]+|PowerShellVersion[ \t]*=[ \t]*['\"])(\d{1,4}(?:\.\d{1,4})?)(?!\d)")
_PS_FILES_READ = 40


# Most characters kept of each text field of a ProjectLanguage read from the
# project; whitespace runs, line breaks included, become one space.
_FIELD_LIMITS = {"version": 24, "source": 120, "below": 24, "runtime": 24, "target": 24,
                 "toolchain": 64}


@dataclass(frozen=True)
class ProjectLanguage:
    """One language of a project.

    ``name`` is a key of :data:`DISPLAY_NAMES`. ``version`` is "" when unknown;
    for C and C++ it is the language standard ("20" for C++20), for Rust the
    edition, for C# the LangVersion or target framework. ``at_least`` marks a
    version that is a lower bound (``requires-python = ">=3.9"``), and
    ``below`` an exclusive upper bound from the same declaration ("" for
    none). ``source`` names where it came from. For TypeScript ``version`` is
    the TypeScript version, ``target`` the tsconfig target and ``runtime``
    the Node version or ``Deno``; for JavaScript the Node version is ``version``.
    ``toolchain`` names the compiler or runtime the user set and the version
    it reports (``compiler g++ 13.2.0``), else the one the project's files ask
    for (``toolchain go1.22.5``), "" for none; it is never the language version.
    ``files`` is None for a language a build file names; for one that only the
    source files show it is their number, 0 when not all of them were counted."""
    name: str
    version: str = ""
    source: str = ""
    at_least: bool = False
    below: str = ""
    runtime: str = ""
    target: str = ""
    toolchain: str = ""
    files: Optional[int] = None

    def __post_init__(self) -> None:
        for name, limit in _FIELD_LIMITS.items():
            value = getattr(self, name)
            clean = " ".join(str(value).split())
            if len(clean) > limit:
                clean = clean[:limit - 3].rstrip() + "..."
            if clean != value:
                object.__setattr__(self, name, clean)

    def label(self) -> str:
        """``Python 3.14``, ``C++20``, ``Rust (edition 2021)``, ``JavaScript
        (Node 22)``, ``TypeScript 5.6 (target ES2022, Node 22)``, ``Java``;
        with a toolchain, followed by it (``C++17, compiler g++ 13.2.0``)."""
        head = self._language_label()
        return f"{head}, {self.toolchain}" if self.toolchain else head

    def _language_label(self) -> str:
        shown = DISPLAY_NAMES.get(self.name, self.name)
        if self.name == "javascript":
            return f"{shown} (Node {self.version})" if self.version else shown
        if self.name == "typescript":
            head = f"{shown} {self.version}" if self.version else shown
            bits = ([f"target {self.target}"] if self.target else []) + (
                [f"Node {self.runtime}" if self.runtime[0].isdigit() else self.runtime] if self.runtime else [])
            return f"{head} ({', '.join(bits)})" if bits else head
        if not self.version:
            return shown
        if self.name in ("c", "cpp"):
            return f"{shown}{self.version}"
        if self.name == "rust":
            return f"{shown} (edition {self.version})"
        suffix = " or newer" if self.at_least else ""
        return f"{shown} {self.version}{suffix}"


def canonical_name(name: str) -> Optional[str]:
    """The canonical language name for *name* (case-insensitive, aliases such
    as ``c++`` or ``ts`` accepted), or None when it names no known language."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    return key if key in DISPLAY_NAMES else None


def parse_language_spec(spec: str) -> tuple[str, str]:
    """``(name, version)`` from ``name`` or ``name@version`` (``python@3.13``,
    ``cpp@20``, ``rust@2021``). Raises ``ValueError`` naming the known
    languages when the name is unknown or the spec is empty."""
    text = (spec or "").strip()
    name, _, version = text.partition("@")
    canon = canonical_name(name) if name.strip() else None
    if canon is None:
        known = ", ".join(sorted(DISPLAY_NAMES))
        raise ValueError(f"unknown language {name.strip()!r} in {text!r}; "
                         f"use one of: {known} (optionally name@version)")
    version = version.strip()
    if canon in ("c", "cpp"):
        version = re.sub(r"^(?:c\+\+|gnu\+\+|c|gnu)", "", version, flags=re.I)
    return canon, version


# --------------------------------------------------------------------------- #
#  File reading helpers                                                         #
# --------------------------------------------------------------------------- #

def _read(path: Path) -> str:
    """The text of *path* (at most ``_READ_LIMIT`` bytes), "" when unreadable."""
    try:
        with path.open("rb") as f:
            return f.read(_READ_LIMIT).decode("utf-8", "replace")
    except OSError:
        return ""


def _toml(path: Path) -> dict:
    """*path* parsed as TOML, {} when absent or not valid TOML."""
    text = _read(path)
    if not text:
        return {}
    try:
        import tomllib
        return tomllib.loads(text)
    except Exception as e:                                     # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("language detection: %s is not valid TOML (%s); not read",
                     path.name, e)
        return {}


def _first_line(path: Path) -> str:
    for line in _read(path).splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            return line
    return ""


def _minor(version: str) -> str:
    """``3.13`` from ``3.13.1``, ``cpython-3.13``, ``pypy3.10``; "" when none."""
    m = re.search(r"(\d{1,9})\.(\d{1,9})", version)
    return f"{m.group(1)}.{m.group(2)}" if m else ""


_SPEC_RE = re.compile(r"(~=|==|>=|<=|!=|\^|~|>|<)\s*([0-9]+(?:\.[0-9*]+)*)")


def parse_python_requirement(spec: str) -> tuple[str, bool, str]:
    """``(version, at_least, below)`` for a ``requires-python`` specifier.

    ``==3.11.*`` gives ``("3.11", False, "")``; ``>=3.9,<3.13`` gives
    ``("3.9", True, "3.13")``; ``~=3.10`` and Poetry's ``^3.10`` give
    ``("3.10", True, "4")``; ``~=3.10.2`` gives ``("3.10", True, "3.11")``;
    Poetry's ``~3.11`` and a bare ``3.11`` give ``("3.11", False, "")``.
    An exclusive bound is kept as ``below``. ``("", False, "")`` when the
    specifier names no lower bound."""
    text = (spec or "").strip()
    if re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9*]+)?", text):
        return _minor(text), False, ""
    low, at_least, below = "", False, ""
    for op, ver in _SPEC_RE.findall(text):
        minor = _minor(ver) or (ver.split(".")[0] if ver[:1].isdigit() else "")
        if op in ("==", "~") and minor:
            return minor, False, ""
        if op in (">=", "~=", "^", ">") and minor:
            low, at_least = minor, True
            if op == "~=" and len(ver.split(".")) >= 3:
                below = _next_minor(minor)
            elif op in ("~=", "^"):
                below = str(int(minor.split(".")[0]) + 1)
        elif op in ("<", "<=") and minor:
            below = minor if op == "<" else _next_minor(minor)
    return low, at_least, below


def _next_minor(minor: str) -> str:
    major, _, rest = minor.partition(".")
    return f"{major}.{int(rest or 0) + 1}"


# --------------------------------------------------------------------------- #
#  Per-language detection                                                       #
# --------------------------------------------------------------------------- #

def _venv_version(root: Path) -> tuple[str, str]:
    """``(version, source)`` from a project virtual environment's pyvenv.cfg."""
    for name in PROJECT_VENV_NAMES:
        cfg = root / name / "pyvenv.cfg"
        for line in _read(cfg).splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().lower() in ("version_info", "version"):
                minor = _minor(value)
                if minor:
                    return minor, f"{name}/pyvenv.cfg"
    return "", ""


def _setup_cfg_requires(text: str) -> str:
    """The value of the first ``python_requires`` line of a setup.cfg, on that
    line or the next one that is not blank; "" when there is none."""
    lines = iter(text.splitlines())
    for line in lines:
        key, eq, value = line.partition("=")
        if eq and key.strip() == "python_requires":
            return value.strip() or next((rest.strip() for rest in lines if rest.strip()), "")
    return ""


def _python(root: Path, names: set[str]) -> Optional[ProjectLanguage]:
    version, source = _venv_version(root)
    if version:
        return ProjectLanguage("python", version, source)
    if ".python-version" in names:
        minor = _minor(_first_line(root / ".python-version"))
        if minor:
            return ProjectLanguage("python", minor, ".python-version")
    spec, where = "", ""
    if "pyproject.toml" in names:
        data = _toml(root / "pyproject.toml")
        project = data.get("project", {})
        if isinstance(project, dict) and isinstance(project.get("requires-python"), str):
            spec, where = project["requires-python"], "pyproject.toml requires-python"
        else:
            tool = data.get("tool")
            poetry = tool.get("poetry") if isinstance(tool, dict) else None
            deps = poetry.get("dependencies") if isinstance(poetry, dict) else None
            if isinstance(deps, dict) and isinstance(deps.get("python"), str):
                spec, where = deps["python"], "pyproject.toml Poetry python"
    if not spec and "setup.cfg" in names:
        spec = _setup_cfg_requires(_read(root / "setup.cfg"))
        where = "setup.cfg python_requires" if spec else where
    if not spec and "setup.py" in names:
        m = re.search(r"python_requires\s*=\s*['\"]([^'\"]+)", _read(root / "setup.py"))
        if m:
            spec, where = m.group(1), "setup.py python_requires"
    if spec:
        version, at_least, below = parse_python_requirement(spec)
        if version:
            return ProjectLanguage("python", version, f"{where} {spec.strip()}",
                                   at_least, below)
    if names & {"pyproject.toml", "setup.py", "setup.cfg", "requirements.txt",
                ".python-version"}:
        return ProjectLanguage("python", "", "Python project files")
    return None


def _java_version(value: str) -> str:
    value = value.strip().strip("'\"")
    if value.startswith("1.") and len(value) > 2:
        value = value[2:]
    return value.replace("VERSION_", "").replace("_", ".").split(".")[0]


_POM_PATTERNS = (("maven.compiler.release", r"<maven\.compiler\.release>\s*([\d.]+)"),
                 ("release", r"<release>\s*([\d.]+)\s*</release>"),
                 ("maven.compiler.source", r"<maven\.compiler\.source>\s*([\d.]+)"),
                 ("java.version", r"<java\.version>\s*([\d.]+)"))
_GRADLE_PATTERNS = (r"JavaLanguageVersion\.of\(\s*(\d+)\s*\)",
                    r"(?:sourceCompatibility|targetCompatibility)\s*=\s*(?:JavaVersion\.)?['\"]?([\w.]+)",
                    r"jvmToolchain\(\s*(\d+)\s*\)", r"jvmTarget\s*(?:=|\.set\()\s*['\"]?(?:JvmTarget\.JVM_)?([\d.]+)")


_KOTLIN_VERSION = re.compile(
    r"(?:kotlin\(\s*['\"][\w.-]+['\"]\s*\)|id(?:\s*\(\s*|\s+)['\"]org\.jetbrains\.kotlin[\w.]*['\"](?:\s*\))?)\s*version\s*['\"]([\d.]+)"
    r"|kotlin_version\s*=\s*['\"]([\d.]+)|kotlin-gradle-plugin:([\d.]+)|<kotlin\.version>\s*([\d.]+)")


def _kotlin(root: Path, text: str, source: str) -> ProjectLanguage:
    """Kotlin with the version of its plugin in *text*, the build file *source*, else in the catalog of versions."""
    if m := _KOTLIN_VERSION.search(re.sub(r"(?s)(?<!:)//[^\n]*|/\*.*?(?:\*/|\Z)|<!--.*?(?:-->|\Z)", "", text)):
        return ProjectLanguage("kotlin", next(filter(None, m.groups())), source)
    catalog = "gradle/libs.versions.toml"
    named = re.search(r"^[ \t]*kotlin(?:[-_]?version)?[ \t]*=[ \t]*[\"']([\d.]+)", _read(root / catalog), re.M | re.I)
    return ProjectLanguage("kotlin", named.group(1), catalog) if named else ProjectLanguage("kotlin", "", source)


def _jvm(root: Path, names: set[str], top: Optional[Path] = None) -> list[ProjectLanguage]:
    """Java and Kotlin by the build files *names* in *root*, a module of *top*, or by those of its Gradle modules."""
    found: list[ProjectLanguage] = []
    if "pom.xml" in names:
        text = _read(root / "pom.xml")
        version, key = "", ""
        for name, pattern in _POM_PATTERNS:
            m = re.search(pattern, text)
            if m:
                version, key = _java_version(m.group(1)), name
                break
        found.append(ProjectLanguage("java", version, "pom.xml" + (f" {key}" if key else "")))
        if "kotlin-maven-plugin" in text or (root / "src" / "main" / "kotlin").is_dir():
            found.append(_kotlin(root, text, "pom.xml kotlin-maven-plugin"))
        return found
    for name in ("build.gradle.kts", "build.gradle"):
        if name not in names:
            continue
        text = _read(root / name)
        version = ""
        for pattern in _GRADLE_PATTERNS:
            m = re.search(pattern, text)
            if m:
                version = _java_version(m.group(1))
                break
        kotlin = ("kotlin(" in text or "org.jetbrains.kotlin" in text
                  or (root / "src" / "main" / "kotlin").is_dir())
        java = (root / "src" / "main" / "java").is_dir() or not kotlin
        if java:
            found.append(ProjectLanguage("java", version, name))
        if kotlin:
            found.append(_kotlin(top or root, text, name))
        return found
    if settings := next((name for name in sorted(names) if name.startswith("settings.gradle")), None):
        from .testrunners import gradle_projects
        for folder in sorted(gradle_projects(root) or ()):
            below = {name for name in ("build.gradle.kts", "build.gradle") if (root / folder / name).is_file()}
            for lang in _jvm(root / folder, below, root):
                if all(lang.name != other.name for other in found):
                    found.append(lang if "/" in lang.source else replace(lang, source=f"{folder}/{lang.source}"))
        return found or [ProjectLanguage("java", "", settings)]
    return found


_PROJECT_OPEN_RE = re.compile(r"project\s*\(")
_PROJECT_OPEN_FOLDED_RE = re.compile(r"project\s*\(", re.I)


def _project_args(text: str, ignore_case: bool) -> Optional[str]:
    """The text between the parentheses of the first ``project(`` call in
    *text*, None when there is none or it is never closed."""
    m = (_PROJECT_OPEN_FOLDED_RE if ignore_case else _PROJECT_OPEN_RE).search(text)
    if m is None:
        return None
    end = text.find(")", m.end())
    return text[m.end():end] if end >= 0 else None


def _c_family(root: Path, names: set[str]) -> list[ProjectLanguage]:
    std = {"c": ("", ""), "cpp": ("", "")}
    langs: set[str] = set()
    sources: list[str] = []
    if "CMakeLists.txt" in names:
        text = _read(root / "CMakeLists.txt")
        sources.append("CMakeLists.txt")
        args = _project_args(text, True)
        if args is not None:
            words = args.upper().split()
            if "CXX" in words:
                langs.add("cpp")
            if "C" in words:
                langs.add("c")
        for lang, patterns in (("cpp", (r"CMAKE_CXX_STANDARD\s+(\d+)", r"cxx_std_(\d+)")),
                               ("c", (r"CMAKE_C_STANDARD\s+(\d+)", r"\bc_std_(\d+)"))):
            for pattern in patterns:
                mm = re.search(pattern, text)
                if mm and not std[lang][0]:
                    std[lang] = (mm.group(1), "CMakeLists.txt")
                    langs.add(lang)
    if "meson.build" in names:
        text = _read(root / "meson.build")
        sources.append("meson.build")
        head = _project_args(text, False)
        if head is not None:
            if "'cpp'" in head or '"cpp"' in head:
                langs.add("cpp")
            if re.search(r"['\"]c['\"]", head):
                langs.add("c")
        for lang, pattern in (("cpp", r"cpp_std\s*=\s*(?:c|gnu)\+\+(\d+)"),
                              ("c", r"\bc_std\s*=\s*(?:c|gnu)(\d+)")):
            mm = re.search(pattern, text)
            if mm and not std[lang][0]:
                std[lang] = (mm.group(1), "meson.build")
                langs.add(lang)
    for name in ("compile_commands.json", "Makefile", "makefile", "GNUmakefile"):
        if name not in names:
            continue
        text = _read(root / name)
        for lang, pattern in (("cpp", r"-std=(?:c|gnu)\+\+(\d+)"), ("c", r"-std=(?:c|gnu)(\d+)\b")):
            mm = re.search(pattern, text)
            if mm and not std[lang][0]:
                std[lang] = (mm.group(1), name)
                langs.add(lang)
        if name == "compile_commands.json":
            sources.append(name)
    if not sources and not langs:
        return []
    if not langs:
        langs = {"c", "cpp"}
    return [ProjectLanguage(lang, std[lang][0], std[lang][1] or (sources[0] if sources else ""))
            for lang in ("cpp", "c") if lang in langs]


def _dotnet(root: Path, entries: list[Path]) -> list[ProjectLanguage]:
    projects = [p for p in entries if p.suffix in (".csproj", ".fsproj")]
    if not projects:
        from . import data_guard
        inside_data = data_guard.in_data_folder(root)
        try:
            for sub in sorted(root.iterdir()):
                if (sub.is_dir() and sub.name not in _SKIP_DIRS and not sub.name.startswith(".")
                        and (inside_data or not data_guard.in_data_folder(sub))):
                    projects.extend(sorted(p for p in sub.iterdir()
                                           if p.suffix in (".csproj", ".fsproj")))
                if len(projects) >= 8:
                    break
        except OSError:
            pass
    found: list[ProjectLanguage] = []
    for proj in projects:
        lang = "fsharp" if proj.suffix == ".fsproj" else "csharp"
        if any(f.name == lang for f in found):
            continue
        text = _read(proj)
        values = (v.strip() for v in re.findall(r"<LangVersion>([^<]*)</LangVersion>", text))
        version = next((v for v in values if v), "")
        if not version:
            mm = re.search(r"<TargetFrameworks?>\s*([^<;]+)", text)
            version = mm.group(1).strip() if mm else ""
        rel = proj.relative_to(root).as_posix()
        found.append(ProjectLanguage(lang, version, rel))
    sdk = re.search(r'"sdk"\s*:\s*\{[^{}]*?"version"\s*:\s*"([\w.+-]+)"', _read(root / "global.json"))
    return [replace(lang, toolchain=f".NET SDK {sdk.group(1)}") for lang in found] if sdk else found


_LOCKS = {"pnpm-lock.yaml": "pnpm", "bun.lock": "bun", "bun.lockb": "bun", "yarn.lock": "yarn", "package-lock.json": "npm"}


def package_manager(root: Path) -> str:
    """What runs the scripts of the package in *root*: what its package.json names, else what its lock file belongs to,
    the same for the nearest folder above in the same git repository, else ``npm``."""
    root = near_path(root)
    folders = (root, *root.parents)
    top = next((i for i, folder in enumerate(folders) if (folder / ".git").exists()), 0)
    for folder in folders[:top + 1]:
        if named := re.search(r'"packageManager"\s*:\s*"(npm|yarn|pnpm|bun)@', _read(folder / "package.json")):
            return named.group(1)
        if lock := next((lock for lock in _LOCKS if (folder / lock).is_file()), ""):
            return _LOCKS[lock]
    return "npm"


def _js(root: Path, names: set[str]) -> list[ProjectLanguage]:
    if (deno := names & set(languages.DENO_FILES)) and "package.json" not in names:
        return [ProjectLanguage("typescript", "", min(deno), runtime="Deno")]
    if not names & {"package.json", "tsconfig.json", ".nvmrc", ".node-version"}:
        return []
    node, node_source = "", ""
    for name in (".nvmrc", ".node-version"):
        if name in names:
            line = _first_line(root / name).lstrip("v")
            if line and line[0].isdigit():
                node, node_source = line, name
                break
    typescript = "tsconfig.json" in names
    ts_version = ""
    if "package.json" in names:
        try:
            pkg = json.loads(_read(root / "package.json") or "{}")
        except (ValueError, RecursionError) as e:
            from localm.debuglog import logger
            logger.debug("language detection: package.json is not valid JSON (%s); "
                         "not read", type(e).__name__)
            pkg = {}
        if isinstance(pkg, dict):
            engines = pkg.get("engines")
            if not node and isinstance(engines, dict) and isinstance(engines.get("node"), str):
                m = re.search(r"(\d+(?:\.\d+)*)", engines["node"])
                if m:
                    node, node_source = m.group(1), "package.json engines.node"
            for key in ("dependencies", "devDependencies"):
                deps = pkg.get(key)
                if isinstance(deps, dict) and "typescript" in deps:
                    typescript = True
                    m = re.search(r"(\d+(?:\.\d+)?)", str(deps["typescript"]))
                    ts_version = ts_version or (m.group(1) if m else "")
    if typescript:
        target = ""
        m = re.search(r'"target"\s*:\s*"([^"]+)"', _read(root / "tsconfig.json"))
        if m:
            target = m.group(1)
        return [ProjectLanguage("typescript", ts_version,
                                "package.json / tsconfig.json", runtime=node, target=target)]
    return [ProjectLanguage("javascript", node,
                            node_source or "package.json")]


def _go(root: Path, names: set[str]) -> list[ProjectLanguage]:
    if "go.mod" not in names:
        return []
    m, named = (re.search(line, _read(root / "go.mod"), re.M) for line in (
        r"^go\s+(\d+\.\d+(?:\.\d+)?)", r"^toolchain[ \t]+go[\w.+-]+(?=\s|$)"))
    return [ProjectLanguage("go", m.group(1) if m else "", "go.mod", toolchain=named.group(0) if named else "")]


def _rust(root: Path, names: set[str]) -> list[ProjectLanguage]:
    if "Cargo.toml" not in names:
        return []
    cargo = _toml(root / "Cargo.toml")
    raw = cargo.get("package")
    package: dict = raw if isinstance(raw, dict) else {}
    edition = package.get("edition")
    if not isinstance(edition, str):
        workspace = cargo.get("workspace")
        wp = workspace.get("package") if isinstance(workspace, dict) else None
        edition = wp.get("edition") if isinstance(wp, dict) else None
    source = "Cargo.toml edition"
    if isinstance(package.get("rust-version"), str):
        source += f" (rust-version {package['rust-version']})"
    named = re.search(r"^[ \t]*(?:channel[ \t]*=[ \t]*[\"'])?([\w.-]+)[\"']?\s*(?:#.*)?$", "\n".join(
        _read(root / file) for file in ("rust-toolchain.toml", "rust-toolchain")), re.M)
    return [ProjectLanguage("rust", edition if isinstance(edition, str) else "", source,
                            toolchain=f"toolchain {named.group(1)}" if named else "")]


def _tool_version(root: Path, tool: str) -> tuple[str, str]:
    """``(version, source)`` of *tool* as ``.<tool>-version`` or ``.tool-versions`` in *root* pin it, "" for both without one."""
    for name, pattern in ((f".{tool}-version", rf"\A\s*(?:{tool}-)?(\d+\.\d+)"), (".tool-versions", rf"^{tool}[ \t]+(\d+\.\d+)")):
        if found := re.search(pattern, _read(root / name), re.M):
            return found.group(1), name
    return "", ""


def _bounds(spec: str) -> tuple[str, bool, str]:
    """:func:`parse_python_requirement` for a requirement of Composer or RubyGems, whose parts ``|`` can join."""
    spec = re.sub(r"~(?=\s*\d+\.\d+(?![.\d]))", "^", re.sub(r"~>\s*", "~=", spec))
    parts = [found for part in re.split(r"\|\|?", spec) if (found := parse_python_requirement(part))[0]]
    return parts[0] if len(parts) == 1 else (parts[0][0], True, parts[-1][2]) if parts else ("", False, "")


def _php(root: Path, names: set[str]) -> Optional[ProjectLanguage]:
    if not names & {"composer.json", ".php-version"}:
        return None
    try:
        composer = json.loads(_read(root / "composer.json"))
        config, asked = composer.get("config"), composer.get("require")
    except (ValueError, AttributeError, RecursionError):
        config = asked = None
    platform = config.get("platform") if isinstance(config, dict) else None
    fixed = _minor(str(platform.get("php"))) if isinstance(platform, dict) else ""
    version, source = (fixed, "composer.json platform") if fixed else _tool_version(root, "php")
    if version:
        return ProjectLanguage("php", version, source)
    spec = str(asked.get("php") or "") if isinstance(asked, dict) else ""
    version, at_least, below = _bounds(spec)
    return ProjectLanguage("php", version, f"composer.json php {spec}" if version else "composer.json", at_least, below)


def _ruby(root: Path, names: set[str]) -> Optional[ProjectLanguage]:
    gems = sorted(name for name in names if name.endswith(".gemspec"))
    if not gems and not names & {"Gemfile", "gems.rb", "Rakefile", ".ruby-version"}:
        return None
    version, source = _tool_version(root, "ruby")
    if version:
        return ProjectLanguage("ruby", version, source)
    for name, pattern in (*((gems_of, r"^[ \t]*ruby[ \t(]+['\"]([^'\"\n]+)") for gems_of in ("Gemfile", "gems.rb")), *((gem, r"required_ruby_version *+= *+(?:Gem::Requirement\.new\()?\[? *+['\"]([^'\"\n]+)") for gem in gems)):
        if found := re.search(pattern, _read(root / name), re.M):
            version, at_least, below = _bounds(found.group(1))
            if version:
                return ProjectLanguage("ruby", version, f"{name} ruby {found.group(1)}", at_least, below)
    return ProjectLanguage("ruby", "", "Ruby project files")


# --------------------------------------------------------------------------- #
#  Mixed projects: order by manifest, then by source file count                 #
# --------------------------------------------------------------------------- #

def _script_text(path: Path) -> str:
    """:func:`_read` for a PowerShell file, which may be UTF-16 and may start with a byte order mark."""
    try:
        with path.open("rb") as f:
            data = f.read(_READ_LIMIT)
    except OSError:
        return ""
    return data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "replace")


def _powershell_version(root: Path) -> tuple[str, str]:
    """``(version, file)`` of the newest version that a module manifest or a ``#Requires`` line in *root* itself asks for,
    ``("", "")`` for none. At most ``_PS_FILES_READ`` files are read, manifests first."""
    try:
        with os.scandir(root) as listing:
            names = [entry.name for entry in listing
                     if entry.name.lower().endswith(POWERSHELL.endings) and entry.is_file(follow_symlinks=False)]
    except OSError:
        return "", ""
    found = [(match, name) for name in sorted(names, key=lambda n: (not n.lower().endswith(".psd1"), n))[:_PS_FILES_READ]
             for match in _PS_VERSION.findall(_script_text(root / name))]
    return max(found, key=lambda one: tuple(int(part) for part in one[0].split(".")), default=("", ""))


def _by_files(root: Path, name: str, count: int, whole: bool) -> ProjectLanguage:
    """The language *name* as its *count* files in *root* show it; with a count that is not *whole* no number is given."""
    source = f"{count} source file{'s' if count > 1 else ''}" if whole else "source files"
    version, asked = _powershell_version(root) if name == "powershell" else ("", "")
    return ProjectLanguage(name, version, asked or source, at_least=bool(version), files=count if whole else 0)


def _count_sources(root: Path, every: bool = False) -> tuple[dict[str, int], bool]:
    """How many source files of each language sit in *root* (at most
    ``_COUNT_LIMIT`` files in ``_COUNT_FOLDERS`` folders and ``_COUNT_DEPTH``
    folders deep, the upper folders first, skipping links, the folders the project
    map skips and the parts with build files of their own), and whether none of
    these limits ended the count. With *every* those parts are counted too, as are the files of the languages that are
    only partly known."""
    counts: dict[str, int] = {}
    seen = folders = 0
    whole = True
    queue = deque([(root, 0)])
    while queue:
        if seen >= _COUNT_LIMIT or folders >= _COUNT_FOLDERS:
            return counts, False
        folder, depth = queue.popleft()
        folders += 1
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        if depth and not every and _part_files({entry.name for entry in entries}):
            continue
        for entry in entries:
            if seen >= _COUNT_LIMIT:
                return counts, False
            try:
                if entry.is_dir(follow_symlinks=False):
                    if (entry.name in _SKIP_DIRS or entry.name.startswith(".")
                            or entry.name in PROJECT_VENV_NAMES or entry.is_junction() or languages.holds_packages(entry.path)):
                        continue
                    if depth >= _COUNT_DEPTH:
                        whole = False
                    else:
                        queue.append((Path(entry.path), depth + 1))
                    continue
            except OSError:
                continue
            seen += 1
            known = languages.of_file(entry.name) if every else None
            lang = known.name if known else _EXTENSIONS.get(os.path.splitext(entry.name)[1].lower())
            if lang:
                counts[lang] = counts.get(lang, 0) + 1
    return counts, whole


def _too_wide(root: Path) -> bool:
    """Whether *root* is a drive's root or the user's own folder, whose files say nothing about a project."""
    try:
        home = near_path(Path.home())
    except (OSError, RuntimeError):
        home = None
    root = near_path(os.path.abspath(root))
    return root.parent == root or root == home


def _of_loose_files(root: Path) -> tuple[ProjectLanguage, ...]:
    """The languages of the source files in *root*, a folder without a build
    file, most files first; those of ``_BESIDE`` after the others, and beside another language only with that many files.
    Empty for a drive's root and the user's own folder."""
    if _too_wide(root):
        return ()
    root = near_path(os.path.abspath(root))
    counts, whole = _count_sources(root)
    other = any(name not in _BESIDE for name in counts)
    return tuple(_by_files(root, name, n, whole) for name, n in sorted(counts.items(), key=lambda item: (item[0] in _BESIDE, -item[1], item[0]))
                 if not other or n >= _BESIDE.get(name, 0))


def _detect_uncached(root: Path, entries: list[Path]) -> tuple[ProjectLanguage, ...]:
    names = {p.name for p in entries}
    found: list[ProjectLanguage] = []
    for group in (_rust(root, names), _go(root, names), _jvm(root, names),
                  _dotnet(root, entries), _c_family(root, names), _js(root, names)):
        found.extend(group)
    found += [lang for lang in (_php(root, names), _ruby(root, names), _python(root, names)) if lang is not None]
    if not found and not entries:
        return _of_loose_files(root)
    wide = _too_wide(root)
    counts, whole = ({}, False) if wide and len(found) < 2 else _count_sources(root)
    # Scripts come after the languages that build files name. Where these name none, scripts join only when no other
    # source file is there, in the parts too: with one, ``languages_by_files`` goes by the source files.
    scripts = []
    if not wide and any(name in counts for name in _BESIDE):
        if found or all(name in _BESIDE for name in _count_sources(root, every=True)[0]):
            scripts = [_by_files(root, name, counts[name], whole) for name, least in sorted(
                _BESIDE.items(), key=lambda item: (-counts.get(item[0], 0), item[0]))
                if counts.get(name, 0) >= (least if found else 1)]
    if len(found) < 2:
        return (*found, *scripts)
    # A Gemfile or a composer.json beside another language can serve its tools alone.
    found = [lang for lang in found if lang.name not in ("php", "ruby") or counts.get(lang.name) or not whole] or found
    c_family = [lang for lang in found if lang.name in ("c", "cpp")]
    if len(c_family) == 2 and any(counts.get(lang.name) for lang in c_family):
        found = [lang for lang in found
                 if lang not in c_family or lang.version or counts.get(lang.name)]
    found.sort(key=lambda lang: -counts.get(lang.name, 0))
    return (*found, *scripts)


def languages_by_files(root: Path) -> tuple[ProjectLanguage, ...]:
    """:func:`detect_languages`, or, where the build files in *root* name no language, the languages of its source files."""
    return detect_languages(root) or _of_loose_files(root)


# A cached detection is used while the folder's build files are unchanged, for
# at most this many seconds (source files and nested project files are not in
# the cache key).
_CACHE_TTL_S = 30.0
_cache: dict[str, tuple[tuple, tuple[ProjectLanguage, ...], float]] = {}
_cache_lock = threading.Lock()


def _is_build_file(name: str) -> bool:
    return name in _MANIFESTS or name.endswith(_MANIFEST_SUFFIXES)


def _part_files(names: set[str]) -> set[str]:
    """Those of the *names* in a folder below a project that are build files and make it a part of its own (``Language.part_with``)."""
    return {name for name in names if _is_build_file(name) and (
        (beside := _PART_WITH.get(name) or _PART_WITH.get(os.path.splitext(name)[1])) is None or names.intersection(beside))}


def _signature(root: Path, part: bool = False) -> tuple[tuple, list[Path]]:
    """The cache key of *root* and its build-file entries, of a folder below a project (*part*) only :func:`_part_files`."""
    root = near_path(root)
    entries: list[Path] = []
    key: list[tuple] = []
    try:
        listing = sorted(os.scandir(root), key=lambda e: e.name)
    except OSError:
        return (), []
    wanted = _part_files({entry.name for entry in listing}) if part else None
    for entry in listing:
        name = entry.name
        found = root / name
        try:
            if _is_build_file(name) if wanted is None else name in wanted:
                st = found.stat()
                entries.append(found)
                key.append((name, st.st_mtime_ns, st.st_size))
            elif name in PROJECT_VENV_NAMES and found.is_dir():
                cfg = found / "pyvenv.cfg"
                key.append((name, cfg.stat().st_mtime_ns if cfg.is_file() else 0, 0))
            elif name in ("src", "lib", "app") and found.is_dir():
                key.append((name, found.stat().st_mtime_ns, 0))
        except OSError:
            continue
    return tuple(key), entries


def has_build_file(folder: Path, part: bool = False) -> bool:
    """True when *folder* holds a build file :func:`detect_languages` reads, with *part* one that makes a folder below a
    project a part of its own."""
    return bool(_signature(folder, part)[1])


# A build file of a module of an enclosing build, mapped to the files that mark
# that build's root folder: a CMakeLists.txt under a folder with a
# CMakeLists.txt (add_subdirectory), a Gradle build under a settings.gradle
# (a subproject), a pom.xml under a pom.xml (a Maven module).
_MEMBER_ROOTS = languages.module_roots()


def build_root(folder: Path, top: Path, name: str) -> Optional[Path]:
    """The folder above *folder*, up to *top* (included), whose build the build
    file *name* in *folder* is a module of: the topmost folder holding a
    ``CMakeLists.txt`` (for ``CMakeLists.txt``) or a ``pom.xml`` (for
    ``pom.xml``), the nearest holding a ``settings.gradle(.kts)`` (for
    ``build.gradle(.kts)``). None when *name* is no such file, no folder in
    between holds the root file, or *folder* is not below *top*. A folder with
    a ``settings.gradle(.kts)`` of its own stays a project: that file is a
    project file that never belongs to an enclosing build."""
    roots = _MEMBER_ROOTS.get(name)
    if roots is None:
        return None
    try:
        current = near_path(os.path.abspath(folder))
        stop = near_path(os.path.abspath(top))
        current.relative_to(stop)
    except ValueError:
        return None
    gradle = name.startswith("build.gradle")
    found: Optional[Path] = None
    while current != stop and current.parent != current:
        current = current.parent
        if any((current / r).is_file() for r in roots):
            found = current
            if gradle:
                break
    return found


def has_project_file(folder: Path, top: Optional[Path] = None) -> bool:
    """True when *folder* holds a build file that makes it a project of its own
    (``pyproject.toml``, ``package.json``, ``pom.xml``...), not only one that
    refines a project's languages (``requirements.txt``, ``Makefile``,
    ``tsconfig.json``...). With *top*, a build file of a module of an
    enclosing build below *top* (:func:`build_root`) does not count either."""
    part = top is not None and near_path(os.path.abspath(folder)) != near_path(os.path.abspath(top))
    names = [p.name for p in _signature(folder, part)[1] if p.name not in _AUX_MANIFESTS]
    if top is not None:
        names = [n for n in names if build_root(folder, top, n) is None]
    return bool(names)


def manifest_root(folder: Path, top: Path) -> Optional[Path]:
    """The project folder of *folder*: the nearest folder from *folder* up to
    *top* (both included) holding a project file (:func:`has_project_file`,
    so a module of an enclosing CMake, Gradle or Maven build resolves to that
    build's root), else the nearest one holding any build file. None when there
    is none in between or *folder* is not inside *top*."""
    try:
        current = near_path(os.path.abspath(folder))
        stop = near_path(os.path.abspath(top))
        current.relative_to(stop)
    except ValueError:
        return None
    nearest: Optional[Path] = None
    while True:
        if has_project_file(current, stop):
            return current
        if nearest is None and has_build_file(current, current != stop):
            nearest = current
        if current == stop or current.parent == current:
            return nearest
        current = current.parent


def extension_language(path) -> Optional[str]:
    """The language of a source file by its extension (``.h`` reads as C),
    or None."""
    return _FILE_LANGUAGES.get(os.path.splitext(str(path))[1].lower())


_PARTS_DEPTH = 3
_PARTS_LIMIT = 24
# Most folders find_subprojects lists before it stops looking.
_PARTS_SCAN_LIMIT = 400
# find_subprojects results by folder and its modification time: (time, parts),
# kept _PARTS_TTL_S seconds.
_PARTS_TTL_S = 5.0
_parts_cache: dict[str, tuple[float, list[str]]] = {}


def _project_file_between(folder: Path, top: Path) -> bool:
    """True when *folder* or a folder above it, up to *top* (both included),
    holds a project file (:func:`has_project_file`)."""
    current = near_path(os.path.abspath(folder))
    stop = near_path(os.path.abspath(top))
    while True:
        if has_project_file(current, stop):
            return True
        if current == stop or current.parent == current:
            return False
        current = current.parent


def find_subprojects(cwd: Path) -> list[str]:
    """The folders below *cwd* (at most ``_PARTS_DEPTH`` deep, at most
    ``_PARTS_LIMIT`` of them, skipping the folders the project map skips and
    hidden ones) that are projects of their own (see :func:`manifest_root`),
    as project-relative POSIX paths. Empty for a drive or filesystem root; at
    most ``_PARTS_SCAN_LIMIT`` folders are listed. The result is kept for
    ``_PARTS_TTL_S`` seconds."""
    root = near_path(os.path.abspath(cwd))
    if root.parent == root:
        return []
    try:
        stamp = os.stat(root).st_mtime_ns
    except OSError:
        return []
    key = f"{os.path.normcase(str(root))}|{stamp}"
    now = time.monotonic()
    with _cache_lock:
        hit = _parts_cache.get(key)
        if hit is not None and now - hit[0] < _PARTS_TTL_S:
            return list(hit[1])
    found = _find_subprojects(root)
    with _cache_lock:
        _parts_cache[key] = (now, found)
    return list(found)


def _find_subprojects(root: Path) -> list[str]:
    """The walk of :func:`find_subprojects`. Every folder listing (a folder's
    subfolders, a subfolder's build files) counts against
    ``_PARTS_SCAN_LIMIT``; the walk stops when it is spent."""
    found: list[str] = []
    queue = [(root, 0)]
    reads = 0

    def spent() -> bool:
        if reads < _PARTS_SCAN_LIMIT:
            return False
        from localm.debuglog import logger
        logger.debug("language detection: stopped looking for project parts in %s "
                     "after %d folder reads", root, reads)
        return True

    while queue and len(found) < _PARTS_LIMIT and not spent():
        folder, depth = queue.pop(0)
        reads += 1
        try:
            entries = sorted((e for e in os.scandir(folder) if e.is_dir(follow_symlinks=False)),
                             key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            if (name in _SKIP_DIRS or name.startswith(".") or name in PROJECT_VENV_NAMES
                    or name in ("build", "out", "target", "dist") or languages.holds_packages(entry.path)):
                continue
            if spent():
                return found
            path = Path(entry.path)
            reads += 1
            if _signature(path, True)[1] and (
                    has_project_file(path, root)
                    or not _project_file_between(path.parent, root)):
                found.append(path.relative_to(root).as_posix())
                if len(found) >= _PARTS_LIMIT:
                    break
            if depth + 1 < _PARTS_DEPTH:
                queue.append((path, depth + 1))
    return found


def detect_languages(cwd: Path) -> tuple[ProjectLanguage, ...]:
    """The languages of the project in *cwd*, primary first: those its build
    files name, or, without a build file, those of its source files. Empty when
    the folder gives no signal. Never raises; never starts a process."""
    root = near_path(cwd)
    key, entries = _signature(root)
    cache_key = os.path.normcase(os.path.abspath(root))
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(cache_key)
        if hit is not None and hit[0] == key and now - hit[2] < _CACHE_TTL_S:
            return hit[1]
    result = _detect_uncached(root, entries)
    with _cache_lock:
        _cache[cache_key] = (key, result, now)
    return result
