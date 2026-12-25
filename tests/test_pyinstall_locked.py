# SPDX-License-Identifier: AGPL-3.0-or-later
"""Python package installs localm starts: the network policy check runs first,
the update's dependency step installs from the shipped uv.lock, and a plugin's
dependencies are installed at their locked versions with --require-hashes.

The lock reads run the real uv against the real uv.lock of this tree; only the
installing child process is faked."""

from __future__ import annotations

import importlib.metadata as md
import re
import shutil
import sys
from pathlib import Path

import pytest

from localm import _apply_update as au, pyinstall, uv_tool
from localm.plugins import deps

ROOT = uv_tool.install_root()


@pytest.fixture(autouse=True)
def _markers_read_on_this_machine():
    """Make ``packaging`` read this machine again before each test, so a system an
    earlier test faked is not in its per-process cache."""
    from packaging import markers
    markers._cached_default_environment.cache_clear()


def _uv():
    uv = uv_tool.find_uv(ROOT)
    if not uv or pyinstall.lock_file(ROOT) is None:
        pytest.skip("needs uv and the tree's uv.lock")
    return uv


def _lock_hashes(name: str, version: str) -> set:
    """Every sha256 the tree's uv.lock records for *name* at *version*."""
    text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    m = re.search(r'\[\[package\]\]\r?\nname = "' + re.escape(name) + r'"\r?\nversion = "'
                  + re.escape(version) + r'"(.*?)(?=\r?\n\[\[package\]\]|\Z)', text, re.S)
    assert m, (name, version)
    return set(re.findall(r'hash = "(sha256:[0-9a-f]{64})"', m.group(1)))


# ------------------------------ the helper --------------------------------- #

def test_index_urls_names_pypi_and_every_index_option():
    cmd = ["uv", "pip", "install", "x", "--index-url", "https://a.example/simple",
           "--extra-index-url=https://b.example/simple", "-f", "https://c.example/wheels",
           "--find-links", "./local", "torch @ https://d.example/t.whl"]
    urls = pyinstall.index_urls(cmd)
    assert urls[:2] == list(pyinstall.PYPI_URLS)
    for u in ("https://a.example/simple", "https://b.example/simple",
              "https://c.example/wheels", "https://d.example/t.whl"):
        assert u in urls
    assert "./local" not in urls


def test_net_mode_off_refuses_an_install(monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    with pytest.raises(pyinstall.InstallRefused, match="net_mode=off"):
        pyinstall.check_command(["uv", "pip", "install", "x"])


def test_net_allow_model_downloads_exempts_off(monkeypatch):
    from localm.config import update_config
    update_config(lambda c: c.update({"net_allow_model_downloads": True}))
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    pyinstall.check_command(["uv", "pip", "install", "x"])


def test_the_deny_list_refuses_an_extra_index(monkeypatch):
    from localm.config import update_config
    update_config(lambda c: c.update({"net_deny": ["evil.example"]}))
    with pytest.raises(pyinstall.InstallRefused, match="deny list"):
        pyinstall.check_command(["pip", "install", "x", "-i", "https://evil.example/simple"])


def test_parse_export_refuses_an_entry_without_a_hash():
    with pytest.raises(ValueError):
        pyinstall.parse_export("six==1.16.0 ; sys_platform == 'win32'\n")
    with pytest.raises(ValueError):
        pyinstall.parse_export("six>=1.16.0 --hash=sha256:" + "a" * 64 + "\n")


def test_locked_requirements_reads_exact_hashed_pins_from_the_lock():
    uv = _uv()
    entries = pyinstall.locked_requirements(uv, ROOT, ["voice"])
    by_name = {e.name: e for e in entries}
    assert "faster-whisper" in by_name and "localm" not in by_name
    for e in entries:
        assert e.hashes and set(e.hashes) <= _lock_hashes(e.name, e.version), e.name


def test_locked_requirements_refuses_a_root_without_a_lock(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    with pytest.raises(pyinstall.InstallRefused):
        pyinstall.locked_requirements("uv", tmp_path, ["voice"])


# --------------------------- the update's step ----------------------------- #

def test_the_update_dependency_step_syncs_from_the_lock():
    cmd = au.post_swap_command("deps", uv="/x/uv")
    assert cmd[:2] == ["/x/uv", "sync"]
    assert "--frozen" in cmd and "--inexact" in cmd and "--no-config" in cmd
    extras = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--extra"]
    assert extras == list(au.DEPS_EXTRAS)
    assert not any("verify-hashes" in a or a == "pip" for a in cmd)


def test_an_update_installs_the_extras_every_setup_installs_and_no_more():
    """The extras every update installs are the ones every setup variant installed, so
    an update adds no feature the user never had."""
    from localm import setup_spec
    assert tuple(setup_spec.BASE_EXTRAS.split(",")) == au.DEPS_EXTRAS


def test_the_update_dependency_step_installs_what_the_lock_names():
    """The extras the step syncs resolve, in the shipped lock, to hashed pins."""
    uv = _uv()
    assert pyinstall.locked_requirements(uv, ROOT, au.DEPS_EXTRAS)


# --------------------------- plugin dependencies --------------------------- #

@pytest.fixture
def capture(monkeypatch):
    """Records each install attempt list and the requirements file it names."""
    seen: dict = {"attempts": None, "file": None}

    def fake_run(attempts, env, on_progress):
        seen["attempts"] = attempts
        for i, a in enumerate(attempts[0]):
            if a == "-r":
                seen["file"] = Path(attempts[0][i + 1]).read_text(encoding="utf-8")
        return True, "ok"
    monkeypatch.setattr(deps, "_run_attempts", fake_run)
    return seen


def test_plugin_install_takes_the_locked_hashed_versions(monkeypatch, capture):
    _uv()
    monkeypatch.setattr(deps, "_has_pip", lambda: True)
    monkeypatch.setattr(deps, "_unmet_dependencies", lambda names: [])
    real_version = md.version

    def version(name):
        if name.lower().replace("_", "-") == "faster-whisper":
            raise md.PackageNotFoundError(name)
        return real_version(name)
    monkeypatch.setattr(md, "version", version)
    ok, _out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"])
    assert ok
    uv_cmd, pip_cmd = capture["attempts"]
    for cmd in (uv_cmd, pip_cmd):
        assert "--require-hashes" in cmd and "--no-deps" in cmd
        assert "faster-whisper>=1.2.1" not in cmd
    line = next(ln for ln in capture["file"].splitlines() if ln.startswith("faster-whisper=="))
    version_ = line.split("==", 1)[1].split()[0]
    hashes = set(re.findall(r"--hash=(sha256:[0-9a-f]{64})", line))
    assert hashes and hashes <= _lock_hashes("faster-whisper", version_)


def test_plugin_install_refused_under_net_mode_off(monkeypatch, capture):
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    ok, out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"])
    assert ok is False and "net_mode=off" in out
    assert capture["attempts"] is None


def test_plugin_install_with_an_unreadable_lock_installs_nothing(monkeypatch, tmp_path, capture):
    uv = _uv()
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    (tmp_path / "uv.lock").write_text("not a lock\n", encoding="utf-8")
    monkeypatch.setattr(deps.uv_tool, "install_root", lambda: tmp_path)
    monkeypatch.setattr(deps.uv_tool, "own_uv", lambda root: uv)
    ok, out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"])
    assert ok is False and "uv.lock" in out
    assert capture["attempts"] is None


def test_plugin_install_without_a_lock_says_hashes_are_not_checked(monkeypatch, tmp_path,
                                                                    capture):
    monkeypatch.setattr(deps.uv_tool, "install_root", lambda: tmp_path)
    monkeypatch.setattr(deps.uv_tool, "own_uv", lambda root: "/x/uv")
    monkeypatch.setattr(deps, "_has_pip", lambda: True)
    lines: list = []
    ok, _out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"],
                             on_progress=lines.append)
    assert ok
    assert capture["attempts"][0] == ["/x/uv", "pip", "install", "--python",
                                      deps.sys.executable, "faster-whisper>=1.2.1"]
    assert any("not checked against known hashes" in ln for ln in lines)


def test_plugin_install_fails_when_an_installed_package_has_an_unmet_dependency(
        monkeypatch, capture):
    _uv()
    real_version = md.version

    def version(name):
        if name.lower().replace("_", "-") == "faster-whisper":
            raise md.PackageNotFoundError(name)
        return real_version(name)
    monkeypatch.setattr(md, "version", version)
    monkeypatch.setattr(md, "requires",
                        lambda name: ["no-such-dist-xyz>=1"] if name == "faster-whisper" else [])
    ok, out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"])
    assert ok is False and "faster-whisper needs no-such-dist-xyz>=1" in out


def test_managed_comfy_pip_install_is_refused_under_net_mode_off(monkeypatch):
    from localm.media import managed_comfy_provision as mcp
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    monkeypatch.setattr(mcp.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("a refused install must not start"))
    ok, out = mcp._run(["python", "-m", "pip", "install", "torch",
                        "--index-url", "https://download.pytorch.org/whl/cpu"])
    assert ok is False and "net_mode=off" in out


def test_managed_comfy_non_install_command_is_not_checked(monkeypatch):
    from localm.media import managed_comfy_provision as mcp
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    ran = []

    class P:
        stdout = iter(())
        returncode = 0

        def wait(self, timeout=None):
            return 0
    monkeypatch.setattr(mcp.subprocess, "Popen", lambda cmd, **k: ran.append(cmd) or P())
    ok, _out = mcp._run(["python", "-m", "venv", "x"])
    assert ok and ran


_HASH = " --hash=sha256:" + "a" * 64


def _elsewhere() -> str:
    return "linux" if sys.platform == "win32" else "win32"


def test_parse_export_leaves_out_an_entry_nothing_here_would_install():
    text = (f"rocm @ https://example.invalid/rocm.tar.gz ; sys_platform == '{_elsewhere()}'{_HASH}\n"
            f"sdk==7.13.0 ; sys_platform == '{_elsewhere()}'\n"
            f"numpy==2.0.0 ; sys_platform == '{_elsewhere()}'{_HASH}\n"
            f"six==1.16.0{_HASH}\n")
    assert [e.name for e in pyinstall.parse_export(text)] == ["six"]


def test_parse_export_refuses_the_same_unhashed_pin_where_it_applies():
    text = f"sdk==7.13.0 ; sys_platform == '{sys.platform}'\nsix==1.16.0{_HASH}\n"
    with pytest.raises(ValueError, match="not a hashed exact pin: sdk==7.13.0"):
        pyinstall.parse_export(text)


def test_parse_export_refuses_an_export_with_no_hash_at_all():
    text = (f"sdk==7.13.0 ; sys_platform == '{_elsewhere()}'\n"
            f"six==1.16.0 ; sys_platform == '{_elsewhere()}'\n")
    with pytest.raises(ValueError, match="no entry of the export carries a hash"):
        pyinstall.parse_export(text)


@pytest.mark.parametrize("marker", ["sys_platform == '{here}'", "no_such_name == '1'", "sys_platform ==", ""])
def test_parse_export_still_refuses_an_unpinned_entry_that_applies_or_cannot_be_ruled_out(marker):
    marker = marker.format(here=sys.platform)
    line = "rocm @ https://example.invalid/rocm.tar.gz" + (f" ; {marker}" if marker else "") + _HASH
    with pytest.raises(ValueError, match="not a hashed exact pin"):
        pyinstall.parse_export(line + "\n")


def _as_machine(monkeypatch, system: str) -> None:
    """Make markers be read as on an x86-64 *system* ("linux" or "win32")."""
    from packaging import markers
    real = markers.default_environment()
    seen = {**real, "sys_platform": system, "platform_machine": "x86_64" if system == "linux" else "AMD64",
            "platform_system": "Linux" if system == "linux" else "Windows",
            "os_name": "posix" if system == "linux" else "nt"}
    monkeypatch.setattr(markers, "default_environment", lambda: dict(seen))


def test_the_exllama_plugins_packages_can_be_read_from_the_lock_on_linux(monkeypatch):
    uv = _uv()
    _as_machine(monkeypatch, "linux")
    entries = pyinstall.locked_requirements(uv, ROOT, ["hf", "exllama"])
    applying = {e.name for e in entries if e.applies()}
    assert {"exllamav3", "exllamav2", "torch", "transformers"} <= applying


def test_a_download_address_that_applies_is_still_refused(monkeypatch):
    uv = _uv()
    _as_machine(monkeypatch, "win32")
    with pytest.raises(RuntimeError, match="rocm @ https://repo.amd.com"):
        pyinstall.locked_requirements(uv, ROOT, ["hf", "exllama"])


def test_plugin_install_uses_the_uv_in_its_own_environment_and_stays_locked(monkeypatch, capture):
    monkeypatch.setattr(deps.uv_tool, "find_uv", lambda root: None)
    assert deps.uv_tool.bundled_uv(), "the uv package is a dependency of localm"
    monkeypatch.setattr(deps, "_unmet_dependencies", lambda names: [])
    real_version = md.version

    def version(name):
        if name.lower().replace("_", "-") == "faster-whisper":
            raise md.PackageNotFoundError(name)
        return real_version(name)
    monkeypatch.setattr(md, "version", version)
    ok, _out = deps._run_pip(["faster-whisper>=1.2.1"], extras=["voice"])
    assert ok
    assert capture["attempts"][0][0] == deps.uv_tool.bundled_uv()
    assert "--require-hashes" in capture["attempts"][0]
