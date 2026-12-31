# SPDX-License-Identifier: AGPL-3.0-or-later
"""uv.lock must resolve each platform to its own torch.

The win32 ROCm torch is a Windows-only URL wheel. If the lock's darwin or linux
resolution reaches that wheel (or any `rocm*` package), `uv sync` / `uv export`
from the lock cannot install there. These tests walk the lock's dependency graph
the way an installer on each platform would, following only edges whose marker
holds on that platform, and assert on what is reachable.

What setup installs must also have a file for every system the docs name: setup and
updates take the packages from the lock, so one package without a file for a system
leaves that system without LocaLM.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from urllib.parse import unquote

import pytest
from packaging import tags
from packaging.markers import Marker
from packaging.utils import parse_wheel_filename
from packaging.version import Version

from localm import setup_spec

REPO_ROOT = Path(__file__).resolve().parents[1]

_ENVIRONMENTS = {
    "win32": {
        "sys_platform": "win32",
        "platform_system": "Windows",
        "platform_machine": "AMD64",
        "os_name": "nt",
    },
    "linux": {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
    },
    "darwin": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "arm64",
        "os_name": "posix",
    },
    "win32-arm": {
        "sys_platform": "win32",
        "platform_system": "Windows",
        "platform_machine": "ARM64",
        "os_name": "nt",
    },
    "linux-arm": {
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "aarch64",
        "os_name": "posix",
    },
    "darwin-intel": {
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "x86_64",
        "os_name": "posix",
    },
}
_COMMON = {
    "python_version": "3.12",
    "python_full_version": "3.12.0",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
}


def _load_lock(text: str | None = None) -> dict:
    if text is None:
        text = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    return tomllib.loads(text)


def _holds(marker: str | None, platform: str) -> bool:
    if not marker:
        return True
    env = {**_COMMON, **_ENVIRONMENTS[platform], "extra": ""}
    return Marker(marker).evaluate(env)


def _index(lock: dict) -> dict[str, list[dict]]:
    by_name: dict[str, list[dict]] = {}
    for pkg in lock["package"]:
        by_name.setdefault(pkg["name"], []).append(pkg)
    return by_name


def _target(by_name: dict[str, list[dict]], edge: dict) -> dict:
    candidates = by_name[edge["name"]]
    if "version" in edge:
        candidates = [c for c in candidates if c.get("version") == edge["version"]]
    if "source" in edge:
        candidates = [c for c in candidates if c.get("source") == edge["source"]]
    assert len(candidates) == 1, f"ambiguous or missing lock edge target: {edge}"
    return candidates[0]


def reachable_packages(lock: dict, platform: str, extras: tuple[str, ...] | None = None) -> list[dict]:
    """Every package an install of the project pulls in on *platform*: with *extras*, or with
    ALL extras and groups when that is None."""
    by_name = _index(lock)
    root = next(p for p in lock["package"] if p["name"] == "localm")
    seen: dict[int, dict] = {}
    everything = extras is None
    first = tuple(root.get("optional-dependencies", {})) if extras is None else extras
    stack: list[tuple[dict, tuple[str, ...]]] = [(root, first)]
    visited: set[tuple[int, tuple[str, ...]]] = set()
    while stack:
        pkg, extras = stack.pop()
        key = (id(pkg), extras)
        if key in visited:
            continue
        visited.add(key)
        seen[id(pkg)] = pkg
        edges = list(pkg.get("dependencies", []))
        for extra in extras:
            edges += pkg.get("optional-dependencies", {}).get(extra, [])
        if pkg is root and everything:
            for group_edges in pkg.get("dev-dependencies", {}).values():
                edges += group_edges
        for edge in edges:
            if not _holds(edge.get("marker"), platform):
                continue
            stack.append((_target(by_name, edge), tuple(edge.get("extra", ()))))
    return list(seen.values())


def _is_rocm_artefact(pkg: dict) -> bool:
    source = pkg.get("source", {})
    return (
        pkg["name"].startswith("rocm")
        or "+rocm" in pkg.get("version", "")
        or "win_amd64" in source.get("url", "")
    )


@pytest.fixture(scope="module")
def lock() -> dict:
    return _load_lock()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_non_windows_resolutions_reach_no_rocm_artefact(lock, platform):
    offenders = [
        f"{p['name']} {p.get('version', '')}"
        for p in reachable_packages(lock, platform)
        if _is_rocm_artefact(p)
    ]
    assert offenders == [], f"uv.lock hands {platform} a Windows-only ROCm artefact: {offenders}"


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_non_windows_resolutions_get_pypi_torch(lock, platform):
    torches = [p for p in reachable_packages(lock, platform) if p["name"] == "torch"]
    assert len(torches) == 1
    assert torches[0]["source"] == {"registry": "https://pypi.org/simple"}
    assert Version(torches[0]["version"]) >= Version("2.13.0")


def test_an_intel_mac_resolution_reaches_no_torch(lock):
    assert "torch" not in {p["name"] for p in reachable_packages(lock, "darwin-intel")}


def test_windows_resolution_still_gets_the_pinned_rocm_torch(lock):
    torches = [p for p in reachable_packages(lock, "win32") if p["name"] == "torch"]
    assert len(torches) == 1
    assert torches[0]["version"].endswith("+rocm7.13.0")
    assert "win_amd64" in torches[0]["source"]["url"]
    names = {p["name"] for p in reachable_packages(lock, "win32")}
    assert {"rocm", "rocm-sdk-core", "rocm-sdk-libraries-gfx103x-all"} <= names


_FORKED_LOCK_WRONG = """
version = 1
requires-python = "==3.12.*"

[[package]]
name = "localm"
version = "0.0.0"
source = { editable = "." }
dependencies = [
    { name = "accelerate" },
]

[[package]]
name = "accelerate"
version = "1.0"
source = { registry = "https://pypi.org/simple" }
dependencies = [
    { name = "torch", version = "2.11.0+rocm7.13.0", source = { url = "https://example.invalid/torch-2.11.0%2Brocm7.13.0-cp312-cp312-win_amd64.whl" }, marker = "sys_platform == 'darwin' or sys_platform == 'win32'" },
    { name = "torch", version = "2.13.0", source = { registry = "https://pypi.org/simple" }, marker = "sys_platform != 'darwin' and sys_platform != 'win32'" },
]

[[package]]
name = "torch"
version = "2.11.0+rocm7.13.0"
source = { url = "https://example.invalid/torch-2.11.0%2Brocm7.13.0-cp312-cp312-win_amd64.whl" }
dependencies = [
    { name = "rocm" },
]

[[package]]
name = "torch"
version = "2.13.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "rocm"
version = "7.13.0"
source = { registry = "https://repo.amd.com/rocm/whl/gfx103X-all/" }
"""


def test_walker_flags_a_lock_that_hands_darwin_the_rocm_wheel():
    wrong = _load_lock(_FORKED_LOCK_WRONG)
    darwin = {p["name"] for p in reachable_packages(wrong, "darwin") if _is_rocm_artefact(p)}
    linux = {p["name"] for p in reachable_packages(wrong, "linux") if _is_rocm_artefact(p)}
    assert darwin == {"torch", "rocm"}
    assert linux == set()


# ---------------------------- a file for every system ------------------------- #

def _named(name: str, pattern: str) -> tuple[int, ...]:
    """The numbers the sentence *pattern* of the document *name* states."""
    text = re.sub(r"\s+", " ", (REPO_ROOT / name).read_text(encoding="utf-8"))
    found = re.search(pattern, text)
    assert found, f"{name} no longer says {pattern!r}: change the systems of this test with it"
    return tuple(int(n) for n in found.groups())


def _linux_tags(arch: str, glibc: tuple[int, ...]) -> list[str]:
    old = {"x86_64": ["manylinux1_x86_64", "manylinux2010_x86_64"], "aarch64": []}[arch]
    return [*old, f"manylinux2014_{arch}", f"linux_{arch}",
            *(f"manylinux_2_{minor}_{arch}" for minor in range(5, glibc[1] + 1))]


def systems() -> dict[str, tuple[str, list[str]]]:
    """Each system the docs name: its environment in _ENVIRONMENTS and the file tags the
    oldest one they name takes."""
    _named("README.md", r"\*\*Windows:\*\* download")
    _named("docs/native-image.md", r"ARM computers with Windows or Linux")
    _named("docs/linux-setup.md", r"On ARM64 there are `cpu`")
    glibc = _named("docs/linux-setup.md", r"need a Linux with glibc (\d+)\.(\d+) or newer")
    silicon, intel, minor = _named("docs/linux-setup.md", r"needs macOS (\d+) or newer on Apple Silicon "
                                                          r"and macOS (\d+)\.(\d+) or newer on an Intel Mac")
    return {
        "Windows x64": ("win32", ["win_amd64"]),
        "Windows ARM64": ("win32-arm", ["win_arm64"]),
        "Linux x64": ("linux", _linux_tags("x86_64", glibc)),
        "Linux ARM64": ("linux-arm", _linux_tags("aarch64", glibc)),
        "Apple Silicon": ("darwin", list(tags.mac_platforms((silicon, 0), "arm64"))),
        "Intel Mac": ("darwin-intel", list(tags.mac_platforms((intel, minor), "x86_64"))),
    }


SYSTEMS = ("Windows x64", "Windows ARM64", "Linux x64", "Linux ARM64", "Apple Silicon", "Intel Mac")

#: Packages without a fitting file that install from their source as plain Python, without a
#: compiler, and the systems they do so on.
FROM_SOURCE = {"proxy-tools": set(SYSTEMS), "zeroconf": {"Intel Mac"}}


def without_a_file(lock: dict, environment: str, platforms: list[str], extras: tuple[str, ...]) -> dict:
    """``{name: whether it has a source package}`` of the packages an install with *extras*
    takes on *environment* that have no file for one of *platforms*."""
    fitting = {*tags.cpython_tags((3, 12), platforms=platforms),
               *tags.compatible_tags((3, 12), "cp312", platforms)}
    missing = {}
    for pkg in reachable_packages(lock, environment, extras):
        if pkg["name"] == "localm":
            continue
        files = [unquote(w["url"].rsplit("/", 1)[-1]) for w in pkg.get("wheels", [])]
        if not any(parse_wheel_filename(f)[3] & fitting for f in files):
            missing[pkg["name"]] = "sdist" in pkg
    return missing


def test_every_system_the_docs_name_is_looked_at():
    assert tuple(systems()) == SYSTEMS
    page = (REPO_ROOT / "docs" / "linux-setup.md").read_text(encoding="utf-8")
    table = page.split("| Mac | Build |", 1)[1].split("\n\n", 1)[0]
    assert re.findall(r"^\| ([A-Z][^|]*?) \|", table, re.M) == ["Apple Silicon", "Intel"]


def _app_window_glibc() -> tuple[int, ...]:
    """The glibc the docs name for the app window on ARM64, newer than for the rest."""
    return _named("docs/linux-setup.md",
                  r"On ARM64 the \[app window\]\(native-app\.md\) needs glibc (\d+)\.(\d+) or newer")


def test_the_docs_name_the_glibc_setup_asks_for_before_it_offers_the_app_window():
    needs = {arch: (2, setup_spec._window_glibc(REPO_ROOT, arch)) for arch in ("aarch64", "x86_64")}
    assert needs["aarch64"] == _app_window_glibc()
    assert needs["x86_64"] <= _named("docs/linux-setup.md", r"need a Linux with glibc (\d+)\.(\d+) or newer")


@pytest.mark.parametrize("app_window", [False, True])
@pytest.mark.parametrize("system", SYSTEMS)
def test_each_package_setup_installs_has_a_file_for_each_system_the_docs_name(lock, system, app_window):
    environment, platforms = systems()[system]
    if app_window and system == "Linux ARM64":
        platforms = _linux_tags("aarch64", _app_window_glibc())
    extras = (*setup_spec.BASE_EXTRAS.split(","), *([setup_spec.DESKTOP_EXTRA] if app_window else []))
    missing = without_a_file(lock, environment, platforms, extras)
    wrong = {name: "from source only" if source else "neither a file nor its source"
             for name, source in missing.items() if system not in FROM_SOURCE.get(name, ()) or not source}
    assert wrong == {}, f"setup cannot install these on {system}: {wrong}"


@pytest.mark.parametrize("system", [s for s in SYSTEMS if s != "Intel Mac"])
def test_only_an_intel_mac_gets_the_older_cryptography(lock, system):
    """With every extra and group. The dependency review allows the advisories of the older one."""
    found = [p["version"] for p in reachable_packages(lock, systems()[system][0])
             if p["name"] == "cryptography"]
    assert len(found) == 1
    assert Version(found[0]) >= Version("50.0.1")


def test_a_package_for_apple_silicon_alone_is_named_for_an_intel_mac():
    lock = _load_lock("""
version = 1

[[package]]
name = "localm"
version = "0.0.0"
source = { editable = "." }
dependencies = [{ name = "fast" }, { name = "plain" }]

[[package]]
name = "fast"
version = "2.0"
source = { registry = "https://pypi.org/simple" }
wheels = [{ url = "https://example.invalid/fast-2.0-cp312-cp312-macosx_14_0_arm64.whl" }]

[[package]]
name = "plain"
version = "1.0"
source = { registry = "https://pypi.org/simple" }
wheels = [{ url = "https://example.invalid/plain-1.0-py3-none-any.whl" }]
""")
    every = systems()
    assert without_a_file(lock, *every["Intel Mac"], ()) == {"fast": False}
    assert without_a_file(lock, *every["Apple Silicon"], ()) == {}
