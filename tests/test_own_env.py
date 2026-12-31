"""A plugin's own packages: built in a folder of their own, left alone or rebuilt as their
abi and Python say, and never half installed."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from localm import pyinstall, uv_tool
from localm.plugins import catalog, deps, own_env
from localm.plugins.builtin.exllama import envsetup
from localm.plugins.engine import PluginManager
from localm.setup_llama import native_deps, older_glibc

PLUGIN = Path(catalog.__file__).parent / "builtin" / "exllama"
SPEC = own_env.EnvSpec("req.txt", abi=1, download_bytes=1000, disk_bytes=2000)


@pytest.fixture
def requirements(tmp_path):
    path = tmp_path / "req.txt"
    path.write_text("thing==1 --hash=sha256:00\n", encoding="utf-8")
    return path


@pytest.fixture
def uv(monkeypatch):
    """A uv that writes a file into --target, or fails when told to."""
    state = {"ok": True, "runs": []}

    def run(attempts, env, on_progress):
        command = attempts[0]
        state["runs"].append((command, env))
        target = Path(command[command.index("--target") + 1])
        target.mkdir(parents=True)
        (target / "thing.py").write_text("", encoding="utf-8")
        return state["ok"], "" if state["ok"] else "No space left on device"

    monkeypatch.setattr(uv_tool, "own_uv", lambda root: "uv")
    monkeypatch.setattr(pyinstall, "check_network", lambda *a: None)
    monkeypatch.setattr(deps, "_run_attempts", run)
    return state


def test_an_install_uses_hashes_and_leaves_a_stamped_folder(requirements, uv):
    result = own_env.install("p", SPEC, requirements)
    assert result.ok and result.installed == ["p"]
    folder = own_env.usable("p", SPEC, requirements)
    assert (folder / "thing.py").is_file() and own_env.current("p", SPEC, requirements)
    command, env = uv["runs"][0]
    assert command[1:4] == ["pip", "install", "--link-mode=hardlink"]
    assert "--require-hashes" in command and "--no-deps" in command and command[-2:] == ["-r", str(requirements)]
    assert Path(env["UV_CACHE_DIR"]).parent == own_env.env_root("p")
    assert [p.name for p in own_env.env_root("p").iterdir() if p.is_dir()] == [folder.name]
    assert own_env.install("p", SPEC, requirements).skipped == ["p"] and len(uv["runs"]) == 1


def test_a_failed_install_leaves_nothing_usable(requirements, uv):
    uv["ok"] = False
    result = own_env.install("p", SPEC, requirements)
    assert not result.ok and "No space left on device" in result.error
    assert own_env.usable("p", SPEC, requirements) is None
    assert [p for p in own_env.env_root("p").iterdir() if p.is_dir()] == []


def test_a_finish_step_that_fails_leaves_the_earlier_folder(requirements, uv):
    own_env.install("p", SPEC, requirements)
    old = own_env.usable("p", SPEC, requirements)
    requirements.write_text("thing==2 --hash=sha256:11\n", encoding="utf-8")

    def broken(folder, say):
        raise RuntimeError("torch does not load")

    result = own_env.install("p", SPEC, requirements, finish=broken)
    assert not result.ok and "torch does not load" in result.error
    assert own_env.usable("p", SPEC, requirements) == old and not own_env.current("p", SPEC, requirements)


def test_a_changed_list_keeps_the_folder_usable_until_the_newer_one_is_built(requirements, uv):
    own_env.install("p", SPEC, requirements)
    old = own_env.usable("p", SPEC, requirements)
    requirements.write_text("thing==2 --hash=sha256:11\n", encoding="utf-8")
    assert own_env.usable("p", SPEC, requirements) == old
    assert own_env.usable("p", own_env.EnvSpec("req.txt", 2, 1000, 2000), requirements) is None
    assert own_env.install("p", SPEC, requirements).ok
    assert own_env.usable("p", SPEC, requirements) != old and not old.exists()


def test_too_little_disk_downloads_nothing(requirements, uv, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10_000, 9_000, 1_000))
    result = own_env.install("p", SPEC, requirements)
    assert not result.ok and "Nothing was downloaded" in result.error and uv["runs"] == []


def test_a_refused_network_downloads_nothing(requirements, uv, monkeypatch):
    def refuse(*a):
        raise pyinstall.InstallRefused("localm cannot download Python packages: net is off")

    monkeypatch.setattr(pyinstall, "check_network", refuse)
    result = own_env.install("p", SPEC, requirements)
    assert not result.ok and "net is off" in result.error and uv["runs"] == []


def test_remove_deletes_every_folder(requirements, uv):
    own_env.install("p", SPEC, requirements)
    assert own_env.remove("p") and not own_env.env_root("p").exists()


@pytest.mark.parametrize("table", [
    {"requirements": "../x", "abi": 1, "download_bytes": 1, "disk_bytes": 1},
    {"requirements": "r", "abi": "1", "download_bytes": 1, "disk_bytes": 1},
    ["r"],
])
def test_a_manifest_table_that_is_not_whole_is_refused(table):
    with pytest.raises(ValueError, match="environment"):
        own_env.parse(table, "plugin.toml")


def _shipped_spec():
    with open(PLUGIN / "plugin.toml", "rb") as f:
        return own_env.parse(tomllib.load(f)["environment"], "plugin.toml")


def test_the_shipped_list_pins_every_package_by_hash():
    spec = _shipped_spec()
    text = (PLUGIN / spec.requirements).read_text(encoding="utf-8")
    entries = [block for block in text.replace("\\\n", " ").splitlines()
               if block.strip() and not block.lstrip().startswith("#")]
    assert entries and all("--hash=sha256:" in e for e in entries)
    sources = (" @ https://github.com/turboderp-org/", " @ https://download.pytorch.org/whl/")
    assert all("==" in e or any(source in e for source in sources) for e in entries)
    named = {e.split("==")[0].split(" @ ")[0].strip() for e in entries}
    kernels = {"triton-windows"} if sys.platform == "win32" else {"triton", "ziglang"}
    assert {"torch", "exllamav3", "transformers"} | kernels <= named and not {"exllamav2", "pillow"} & named
    assert spec.finish == "envsetup.py" and (PLUGIN / spec.finish).is_file()


def test_the_offered_size_is_the_manifests():
    spec = _shipped_spec()
    description = catalog.get("exllama").description
    assert own_env.gigabytes(spec.download_bytes) in description
    assert own_env.gigabytes(spec.disk_bytes) in description


#: What the shipped manifest says of this system's download, and of what it occupies.
DOWNLOAD, DISK = ("2.2 GB", "3.4 GB") if sys.platform == "win32" else ("3.1 GB", "5.6 GB")


def test_missing_packages_are_named_only_where_they_can_be_built(monkeypatch):
    manager = PluginManager(None)
    monkeypatch.setattr(own_env, "supported", lambda env: True)
    monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
    assert manager.plugin_missing_deps("exllama") == [f"PyTorch, ExLlama ({DOWNLOAD})"]
    assert manager.plugin_environment("exllama") == {"download": DOWNLOAD, "disk": DISK}
    monkeypatch.setattr(catalog, "_nvidia_pc", lambda: False)
    assert manager.plugin_missing_deps("exllama") == []


@pytest.mark.parametrize("libc,adapted", [("2.34", True), ("2.39", False)])
def test_an_older_linux_gets_the_adapted_libraries(tmp_path, monkeypatch, libc, adapted):
    monkeypatch.setattr(sys, "platform", "linux")
    for name in ("exllamav3_ext.so",):
        (tmp_path / name).write_bytes(b"lib")
    calls: list = []
    monkeypatch.setattr(envsetup.platform, "libc_ver", lambda: ("glibc", libc))
    monkeypatch.setattr(older_glibc, "adapt", lambda data, glibc, also=None: calls.append(("adapt", sorted(also))))
    monkeypatch.setattr(native_deps, "_bundle_newer_libstdcxx", lambda folder, libs: calls.append(("cxx", len(libs))))
    monkeypatch.setattr(envsetup.subprocess, "run",
                        lambda command, **kw: calls.append(("run", command)) or subprocess.CompletedProcess(command, 0, "", ""))
    envsetup.finish(tmp_path, lambda line: None)
    names = sorted(envsetup._MVEC)
    assert [c for c in calls if c[0] == "adapt"] == ([("adapt", names)] * 1 if adapted else [])
    compiled = [c[1] for c in calls if c[0] == "run" and "ziglang" in c[1]]
    assert bool(compiled) is adapted
    assert ("cxx", 1) in calls and calls[-1][1][1:3] == ["-P", "-c"]


def test_triton_compiles_with_the_folders_zig(tmp_path, monkeypatch):
    seen: list = []
    monkeypatch.setattr(envsetup, "_libcuda", lambda: "/usr/lib/libcuda.so.1")
    monkeypatch.setattr(envsetup.subprocess, "run",
                        lambda command, **kw: seen.append((command, kw["env"])) or subprocess.CompletedProcess(command, 0, "", ""))
    built = envsetup._triton_build("/envs/x")("stub", "a.c", str(tmp_path), [], ["/inc"], ["cuda", "m"])
    command, env = seen[0]
    assert command[1:5] == ["-P", "-m", "ziglang", "cc"] and env["PYTHONPATH"] == "/envs/x"
    assert "/usr/lib/libcuda.so.1" in command and "-lm" in command and "-I/inc" in command
    assert command[command.index("-o") + 1] == built


def test_the_stamp_is_json_the_next_start_can_read(requirements, uv):
    own_env.install("p", SPEC, requirements)
    stamp = json.loads((own_env.usable("p", SPEC, requirements) / own_env.STAMP).read_text(encoding="utf-8"))
    assert stamp["abi"] == 1 and len(stamp["requirements"]) == 64


def test_the_download_addresses_of_the_list_pass_the_network_policy(requirements, uv, monkeypatch):
    requirements.write_text("thing @ https://downloads.example/thing.whl --hash=sha256:00\n", encoding="utf-8")
    seen: list = []
    monkeypatch.setattr(pyinstall, "check_network", lambda urls=(): seen.extend(urls))
    assert own_env.install("p", SPEC, requirements).ok
    assert any("downloads.example" in url for url in seen)


def test_a_left_over_download_is_dropped_before_the_room_is_judged(requirements, uv, monkeypatch):
    cache = own_env.env_root("p") / ".cache"
    cache.mkdir(parents=True)
    (cache / "big").write_bytes(b"x")
    seen: list = []
    monkeypatch.setattr(own_env, "room_refusal", lambda spec, root: seen.append(cache.exists()) or "")
    assert own_env.install("p", SPEC, requirements).ok and seen == [False]


def _exllama(monkeypatch):
    manager = PluginManager(None)
    monkeypatch.setattr(own_env, "supported", lambda env: True)
    monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
    return manager


def test_a_changed_list_is_offered_again(monkeypatch):
    manager = _exllama(monkeypatch)
    folder = own_env.env_root("exllama") / "abi1-old"
    folder.mkdir(parents=True)
    stamp = {"abi": _shipped_spec().abi, "python": own_env._python_tag(), "requirements": "0" * 64,
             "system": _shipped_spec().system}
    (folder / own_env.STAMP).write_text(json.dumps(stamp), encoding="utf-8")
    assert manager.plugin_missing_deps("exllama") == [f"PyTorch, ExLlama ({DOWNLOAD})"]
    stamp["requirements"] = own_env._digest(PLUGIN / _shipped_spec().requirements)
    (folder / own_env.STAMP).write_text(json.dumps(stamp), encoding="utf-8")
    assert manager.plugin_missing_deps("exllama") == []


def test_the_packages_are_not_built_for_a_plugin_that_is_not_installed(monkeypatch):
    manager = _exllama(monkeypatch)
    monkeypatch.setattr(own_env, "install", lambda *a, **k: pytest.fail("downloaded"))
    result = manager.install_plugin_deps("exllama")
    assert not result.ok and "Install the exllama plugin first" in result.error


def test_uninstall_waits_for_a_running_install(monkeypatch):
    manager = _exllama(monkeypatch)
    manager.set_installed_state("exllama", True)
    monkeypatch.setattr(own_env, "busy", lambda name: True)
    with pytest.raises(ValueError, match="being installed"):
        manager.uninstall_report("exllama")
    assert "exllama" in manager._installed_set()


def test_busy_is_said_while_the_lock_is_held():
    from filelock import FileLock
    own_env.env_root("p").mkdir(parents=True)
    assert not own_env.busy("p")
    with FileLock(str(own_env.env_root("p") / ".lock")):
        assert own_env.busy("p")


def test_a_linux_too_old_for_the_engines_is_not_offered_the_download(monkeypatch):
    from localm import hwdetect
    monkeypatch.setattr(hwdetect, "platform_key", lambda: "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "detect", lambda: type("Card", (), {"vendors": ["nvidia"], "cuda_caps": [(8, 9)]})())
    entry = catalog.get("exllama")
    catalog._machine.cache_clear()
    try:
        monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
        assert catalog.runnable_here(entry)
        catalog._machine.cache_clear()
        monkeypatch.setattr(hwdetect, "system_too_old", lambda: "This one has glibc 2.31.")
        assert not catalog.runnable_here(entry)
        assert catalog.not_runnable_reason(entry) == "This one has glibc 2.31."
    finally:
        catalog._machine.cache_clear()


def test_an_arm_computer_is_told_why(monkeypatch):
    from localm import hwdetect
    from localm.plugins.builtin.exllama import backend
    monkeypatch.setattr(backend.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "arm64")
    assert "x86-64" in backend._platform_refusal()


def test_the_mcp_tool_names_the_size_instead_of_downloading(monkeypatch):
    from localm.plugins.mcpserver.tools import plugin_admin
    monkeypatch.setattr(own_env, "supported", lambda env: True)
    monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
    monkeypatch.setattr(own_env, "install", lambda *a, **k: pytest.fail("downloaded"))
    reply = plugin_admin.build()["install_plugin"]["handler"]({"plugin": "exllama"})
    text = " ".join(part["text"] for part in reply["content"])
    assert DOWNLOAD in text and "with_deps=true" in text


@pytest.mark.parametrize("driver,said", [("550.54", True), ("580.65.06", False), ("595.112.13", False), ("", False)])
def test_an_older_driver_is_not_offered_the_download(monkeypatch, driver, said):
    from localm import hwdetect
    monkeypatch.setattr(hwdetect, "platform_key", lambda: "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
    monkeypatch.setattr(hwdetect, "detect", lambda: type("Card", (), {"vendors": ["nvidia"], "cuda_caps": [(8, 9)]})())
    monkeypatch.setattr(hwdetect, "nvidia_driver_version", lambda: driver)
    entry = catalog.get("exllama")
    catalog._machine.cache_clear()
    try:
        assert catalog.runnable_here(entry) is not said
        assert (f"needs NVIDIA driver 580 or newer. This PC has {driver}." in catalog.not_runnable_reason(entry)) is said
    finally:
        catalog._machine.cache_clear()


def test_triton_links_the_driver_library_under_either_name(tmp_path, monkeypatch):
    seen: list = []
    monkeypatch.setattr(envsetup, "_libcuda", lambda: "/usr/lib/libcuda.so.1")
    monkeypatch.setattr(envsetup.subprocess, "run",
                        lambda command, **kw: seen.append(command) or subprocess.CompletedProcess(command, 0, "", ""))
    envsetup._triton_build("/envs/x")("stub", "a.c", str(tmp_path), [], [], ["libcuda.so.1"])
    assert "/usr/lib/libcuda.so.1" in seen[0] and "-llibcuda.so.1" not in seen[0]


@pytest.mark.parametrize("caps,said", [([(6, 1)], True), ([(7, 0)], True), ([(7, 5)], False), ([(6, 1), (8, 6)], False), ([], False)])
def test_an_older_card_is_not_offered_the_download(monkeypatch, caps, said):
    from localm import hwdetect
    monkeypatch.setattr(hwdetect, "platform_key", lambda: "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
    monkeypatch.setattr(hwdetect, "detect", lambda: type("Card", (), {"vendors": ["nvidia"], "cuda_caps": caps})())
    monkeypatch.setattr(hwdetect, "nvidia_driver_version", lambda: "595.112.13")
    entry = catalog.get("exllama")
    catalog._machine.cache_clear()
    try:
        assert catalog.runnable_here(entry) is not said
        assert ("GTX 16 or RTX 20" in catalog.not_runnable_reason(entry)) is said
    finally:
        catalog._machine.cache_clear()
