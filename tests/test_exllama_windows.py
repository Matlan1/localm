# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ExLlama plugin on Windows: its own list, sizes and folder, the compiler of the kernels in
the worker process alone, and what is said where it cannot run. Linux stays as it was."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import types
from pathlib import Path

import pytest

from localm import hwdetect, pyinstall, uv_tool, vc_runtime
from localm.plugins import catalog, deps, own_env
from localm.plugins.builtin.exllama import backend as exl_backend
from localm.plugins.builtin.exllama import envsetup
from localm.plugins.engine import PluginManager
from tests.test_exllama_plugin import EXL3_QUANT, HI, _model_dir, backend_env, fakes  # noqa: F401

PLUGIN = Path(catalog.__file__).parent / "builtin" / "exllama"
LINUX_LIST = "eff4e8756047ff14cb2ff37c212cb12cd49ed463bb01c1b900c4ac00b9f7532a"
FLAT = {"requirements": "r.txt", "abi": 3, "download_bytes": 10, "disk_bytes": 20}


def _table():
    with open(PLUGIN / "plugin.toml", "rb") as f:
        return tomllib.load(f)["environment"]


def _parsed(monkeypatch, system, table):
    monkeypatch.setattr(sys, "platform", system)
    return own_env.parse(table, "plugin.toml")


# --- the manifest ---

def test_windows_reads_its_own_values_and_linux_the_ones_it_had(monkeypatch):
    linux, windows = (_parsed(monkeypatch, name, _table()) for name in ("linux", "win32"))
    assert linux == own_env.EnvSpec(
        "requirements-linux-x64.txt", 1, 3092157924, 5627586159, finish="envsetup.py",
        download_name="PyTorch, ExLlama")
    assert (windows.requirements, windows.download_bytes, windows.disk_bytes) == (
        "requirements-windows-x64.txt", 2182680649, 3369694279)
    assert (windows.platform, windows.system, windows.abi, windows.finish, windows.longest_path) == (
        "win32", "win32", 1, "envsetup.py", 119)


@pytest.mark.parametrize("table,platform", [(FLAT, "linux"), ({**FLAT, "platform": "win32"}, "win32")])
def test_a_manifest_without_a_table_for_the_system_keeps_its_folder_and_stamp(monkeypatch, tmp_path, table, platform):
    listed = tmp_path / "r.txt"
    listed.write_text("thing==1 --hash=sha256:00\n", encoding="utf-8")
    digest = own_env._digest(listed)
    for system in ("linux", "win32"):
        spec = _parsed(monkeypatch, system, table)
        assert (spec.platform, spec.system, spec.longest_path) == (platform, "", 0)
        assert own_env._key(spec, digest) == f"abi3-py{own_env._python_tag()}-{digest[:12]}"
    folder = own_env.env_root("p") / "abi3-old"
    folder.mkdir(parents=True)
    (folder / own_env.STAMP).write_text(
        json.dumps({"abi": 3, "python": own_env._python_tag(), "requirements": digest}), encoding="utf-8")
    assert own_env.usable("p", spec, listed) == folder and own_env.current("p", spec, listed)


def test_a_system_entry_that_is_no_table_is_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"\[environment.win32\] must be a table"):
        _parsed(monkeypatch, "win32", {**FLAT, "win32": "r"})


def _packages(name):
    """``{package: version}`` of a shipped list, a download address by the version in its file name."""
    found = {}
    for block in (PLUGIN / name).read_text(encoding="utf-8").replace("\\\n", " ").splitlines():
        if not block.strip() or block.lstrip().startswith("#"):
            continue
        assert "--hash=sha256:" in block, block
        wheel = re.match(r"(\S+) @ \S+/[^/-]+-([0-9.]+)\S* ", block)
        found.update([wheel.groups() if wheel else re.match(r"([^=\s]+)==(\S+)", block).groups()])
    return found


def test_both_lists_name_the_same_versions_and_the_linux_one_is_unchanged():
    linux, windows = _packages("requirements-linux-x64.txt"), _packages("requirements-windows-x64.txt")
    shared = linux.keys() & windows.keys()
    assert {"torch", "exllamav3", "transformers", "tokenizers", "safetensors"} <= shared
    assert {n: linux[n] for n in shared} == {n: windows[n] for n in shared}
    assert windows.keys() - shared == {"colorama", "triton-windows"}
    assert windows["triton-windows"].startswith(f"{linux['triton']}.")
    text = (PLUGIN / "requirements-linux-x64.txt").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == LINUX_LIST


# --- the folder ---

WINDOWS = own_env.EnvSpec("req.txt", 1, 1000, 2000, platform="win32", longest_path=119, system="win32")
OTHER = own_env.EnvSpec("req.txt", 1, 1000, 2000)


@pytest.fixture
def requirements(tmp_path):
    path = tmp_path / "req.txt"
    path.write_text("thing==1 --hash=sha256:00\n", encoding="utf-8")
    return path


@pytest.fixture
def uv(monkeypatch):
    """A uv that writes a file into --target; ``runs`` counts its starts."""
    runs: list = []

    def run(attempts, env, on_progress):
        runs.append(attempts[0])
        target = Path(attempts[0][attempts[0].index("--target") + 1])
        target.mkdir(parents=True)
        (target / "thing.py").write_text("", encoding="utf-8")
        return True, ""

    monkeypatch.setattr(uv_tool, "own_uv", lambda root: "uv")
    monkeypatch.setattr(pyinstall, "check_network", lambda *a: None)
    monkeypatch.setattr(deps, "_run_attempts", run)
    monkeypatch.setattr(own_env, "_long_paths", lambda: True)
    return runs


def test_each_system_keeps_its_own_folder_in_one_data_folder(requirements, uv):
    assert own_env.install("p", OTHER, requirements).ok
    linux = own_env.usable("p", OTHER, requirements)
    assert own_env.usable("p", WINDOWS, requirements) is None
    assert own_env.install("p", WINDOWS, requirements).ok
    windows = own_env.usable("p", WINDOWS, requirements)
    assert windows.name.startswith("win32-1-") and linux.is_dir() and windows != linux
    assert json.loads((windows / own_env.STAMP).read_text(encoding="utf-8"))["system"] == "win32"
    assert "system" not in json.loads((linux / own_env.STAMP).read_text(encoding="utf-8"))
    requirements.write_text("thing==2 --hash=sha256:11\n", encoding="utf-8")
    assert own_env.install("p", WINDOWS, requirements).ok
    assert not windows.exists() and own_env.usable("p", OTHER, requirements) == linux


def test_a_data_folder_too_deep_for_this_windows_downloads_nothing(requirements, uv, monkeypatch):
    monkeypatch.setattr(own_env, "_long_paths", lambda: False)
    deep = own_env.EnvSpec("req.txt", 1, 1000, 2000, longest_path=259, system="win32")
    result = own_env.install("p", deep, requirements)
    assert not result.ok and "is too long for the files of this download on this Windows" in result.error
    assert uv == []


def test_what_the_plugin_cannot_use_is_said_before_the_download(requirements, uv):
    seen: list = []
    result = own_env.install("p", WINDOWS, requirements, refusal=lambda root: seen.append(root) or "Not here.")
    assert not result.ok and result.error == "Not here." and uv == []
    assert seen == [own_env.env_root("p")] and seen[0].is_dir()
    assert own_env.install("p", WINDOWS, requirements, refusal=lambda root: "").ok


def test_the_engine_asks_the_plugin_before_the_download(monkeypatch):
    manager = PluginManager(None)
    monkeypatch.setattr(own_env, "supported", lambda env: True)
    monkeypatch.setattr(catalog, "_nvidia_pc", lambda: True)
    manager.set_installed_state("exllama", True)
    given: dict = {}
    monkeypatch.setattr(own_env, "install", lambda *a, **kw: given.update(kw) or deps.InstallResult(ok=True))
    assert manager.install_plugin_deps("exllama").ok
    assert given["refusal"](own_env.env_root("p")) == "" and callable(given["finish"])


@pytest.mark.parametrize("over,long_paths,refused", [(0, False, False), (1, False, True), (1, True, False)])
def test_the_longest_path_counts_to_the_last_letter(monkeypatch, over, long_paths, refused):
    monkeypatch.setattr(own_env, "_long_paths", lambda: long_paths)
    folder = Path("x" * (259 - 1 - 119 + over))
    assert bool(own_env.path_refusal(WINDOWS, folder)) is refused
    assert own_env.path_refusal(OTHER, folder) == ""


def test_an_ordinary_data_folder_fits_with_long_paths_off(monkeypatch):
    monkeypatch.setattr(own_env, "_long_paths", lambda: False)
    spec = _parsed(monkeypatch, "win32", _table())
    staging = own_env._key(spec, "0" * 64) + own_env._STAGING
    home = r"C:\Users\Bartholomew Featherstone\Documents\Programs\localm\home"
    assert own_env.path_refusal(spec, Path(rf"{home}\envs\exllama\{staging}")) == ""


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows")
def test_windows_answers_whether_it_opens_long_paths(tmp_path):
    folder = tmp_path
    while len(str(folder)) < 230:
        folder = folder / "dddddddd"
    folder.mkdir(parents=True)
    path = folder / ("f" * (270 - len(str(folder))))
    try:
        path.write_text("", encoding="utf-8")
        opened = True
    except OSError:
        opened = False
    assert own_env._long_paths() is opened


@pytest.mark.parametrize("system,held,tries", [("win32", 2, 3), ("linux", 1, 1)])
def test_a_file_held_for_a_moment_does_not_lose_the_install(tmp_path, monkeypatch, system, held, tries):
    calls: list = []
    real = Path.rename

    def rename(self, target):
        calls.append(target)
        if len(calls) <= held:
            raise PermissionError(5, "Access is denied")
        return real(self, target)

    (tmp_path / "a").mkdir()
    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(own_env.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "platform", system)
    if system == "win32":
        own_env._put_in_place(tmp_path / "a", tmp_path / "b")
        assert (tmp_path / "b").is_dir()
    else:
        with pytest.raises(PermissionError):
            own_env._put_in_place(tmp_path / "a", tmp_path / "b")
    assert len(calls) == tries


def test_folders_are_deleted_by_the_name_that_reaches_their_longest_paths(requirements, uv, monkeypatch):
    seen: list = []
    real = own_env.shutil.rmtree
    monkeypatch.setattr(own_env.shutil, "rmtree", lambda path, **kw: seen.append(str(path)) or real(path, **kw))
    assert own_env.install("p", OTHER, requirements).ok and own_env.remove("p")
    assert seen and all(path.startswith("\\\\?\\") is (os.name == "nt") for path in seen)


# --- the compiler of the kernels ---

TRITON = {"triton/__init__.py": "", "triton/knobs.py": """
import json, os, sys, tempfile
class cache:
    dir = None
class build:
    impl = None
with open(os.environ["FAKE_TRITON_LOG"], "w", encoding="utf-8") as f:
    json.dump({"pid": os.getpid(), "CC": os.environ.get("CC"), "CUDA_PATH": os.environ.get("CUDA_PATH"),
               "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"), "first": sys.path[0],
               "temp": tempfile.gettempdir()}, f)
"""}
COMPILER = ("CC", "CUDA_PATH", "TRITON_CACHE_DIR")


@pytest.fixture
def packages(tmp_path, monkeypatch):
    """A folder of packages with a triton that writes down what its process was given."""
    folder = tmp_path / "packages"
    for name, body in TRITON.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(body, encoding="utf-8")
    monkeypatch.setenv("FAKE_TRITON_LOG", str(tmp_path / "triton.json"))
    for name in COMPILER:
        monkeypatch.delenv(name, raising=False)
    return folder


def test_the_compiler_is_set_in_the_worker_process_alone(tmp_path, monkeypatch, packages, backend_env):  # noqa: F811
    before = list(sys.path)
    monkeypatch.setattr(exl_backend, "packages_folder", lambda: packages)
    b = exl_backend.ExllamaBackend(str(_model_dir(tmp_path / "m", EXL3_QUANT)), n_ctx=512, fmt="exl3")
    try:
        b.load()
        assert "".join(b.chat_stream(HI, max_tokens=8)) == "Hello there!"
        given = json.loads((tmp_path / "triton.json").read_text(encoding="utf-8"))
        assert given["pid"] != os.getpid() and Path(given["first"]) == packages
        if sys.platform == "win32":
            assert Path(given["CC"]) == packages / "triton" / "runtime" / "tcc" / "tcc.exe"
            assert Path(given["CUDA_PATH"]) == packages / "triton" / "backends" / "nvidia"
        else:
            assert given["CC"] is None and given["TRITON_CACHE_DIR"]
        assert not set(COMPILER) & set(os.environ) and sys.path == before
        seen = subprocess.run([sys.executable, "-c", "import os, json; print(json.dumps(dict(os.environ)))"],
                              capture_output=True, text=True, check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        assert not set(COMPILER) & set(json.loads(seen))
    finally:
        b.unload()


@pytest.fixture
def prepared(tmp_path, monkeypatch, packages):
    """``prepare`` as on Windows in this process, undone when the test ends; returns the fake knobs."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.gettempdir())
    monkeypatch.setattr(envsetup, "_readable", lambda path: path)
    monkeypatch.setattr(sys, "base_exec_prefix", sys.base_exec_prefix)
    monkeypatch.setitem(sysconfig.get_config_vars(), "installed_base", sys.base_prefix)
    for name in COMPILER:
        monkeypatch.setenv(name, "from outside")
    knobs = types.ModuleType("triton.knobs")
    knobs.cache = types.SimpleNamespace(dir=None)
    triton = types.ModuleType("triton")
    triton.knobs = knobs
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.knobs", knobs)
    monkeypatch.setattr(sys, "platform", "win32")
    return knobs


def test_the_kernels_go_into_the_data_folder_and_not_through_the_environment(tmp_path, packages, prepared):
    cache = tmp_path / "Jürgen" / "exllama"
    envsetup.prepare(str(packages), str(cache))
    assert prepared.cache.dir == str(cache / "triton") and cache.is_dir()
    assert os.environ["TRITON_CACHE_DIR"] == "from outside"
    assert os.environ["CC"] == str(packages / "triton" / "runtime" / "tcc" / "tcc.exe")
    assert os.environ["CUDA_PATH"] == str(packages / "triton" / "backends" / "nvidia")
    assert sys.path[0] == str(packages)


def test_the_compiler_gets_a_readable_name_of_pythons_folder(tmp_path, packages, prepared, monkeypatch):
    monkeypatch.setattr(envsetup, "_readable", lambda path: "short" if path == sys.base_prefix else path)
    envsetup.prepare(str(packages), str(tmp_path / "cache"))
    assert sys.base_exec_prefix == "short"
    assert sysconfig.get_paths(scheme="nt")["include"].replace("\\", "/") == "short/Include"


def test_a_python_the_compiler_cannot_read_is_said_before_the_download(tmp_path, monkeypatch):
    def readable(path):
        if path == sys.base_prefix:
            raise RuntimeError("not readable: Python")
        return path

    monkeypatch.setattr(envsetup, "_readable", readable)
    assert envsetup.refusal(tmp_path) == "not readable: Python"


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows for its letters and short names")
def test_a_path_the_compiler_cannot_read_gets_its_short_name_or_is_refused(tmp_path):
    plain = tmp_path / "Jürgen"
    plain.mkdir()
    assert envsetup._readable(str(plain)) == str(plain)
    strange = tmp_path / "данные"
    strange.mkdir()
    try:
        short = envsetup._readable(str(strange))
    except RuntimeError as e:
        assert "letters the ExLlama compiler cannot read" in str(e) and str(strange) in str(e)
        assert envsetup.refusal(strange) == str(e)
    else:
        assert envsetup.refusal(strange) == ""
        short.encode("mbcs", "strict")
        assert os.path.samefile(short, strange)


# --- the last step of an install ---

@pytest.fixture
def finishing(tmp_path, monkeypatch):
    """A freshly installed folder on a Windows that lacks ``missing``; ``runs`` are the checks started."""
    state = types.SimpleNamespace(folder=tmp_path, missing=[], runs=[], code=0)
    (tmp_path / "exllamav3_ext.cp312-win_amd64.pyd").write_bytes(b"lib")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(envsetup, "_readable", lambda path: path)
    monkeypatch.setattr(vc_runtime, "absent_from_system", lambda folder: state.missing)
    monkeypatch.setattr(envsetup.subprocess, "run", lambda command, **kw: state.runs.append(command)
                        or subprocess.CompletedProcess(command, state.code, "", "ImportError: DLL load failed"))
    return state


def test_windows_checks_the_compiler_with_the_packages(finishing):
    envsetup.finish(finishing.folder, lambda line: None)
    (command,) = finishing.runs
    assert command[1:3] == ["-P", "-c"] and command[3].endswith("CudaUtils()")
    finishing.code = 1
    with pytest.raises(RuntimeError, match="do not load: ImportError: DLL load failed"):
        envsetup.finish(finishing.folder, lambda line: None)


def test_a_check_that_ends_without_a_word_is_told_by_its_exit_code(finishing, monkeypatch):
    monkeypatch.setattr(envsetup.subprocess, "run", lambda command, **kw: subprocess.CompletedProcess(command, 3221225477, "", ""))
    with pytest.raises(RuntimeError, match="do not load: the check ended with exit code 3221225477"):
        envsetup.finish(finishing.folder, lambda line: None)


def test_a_windows_without_the_runtime_library_is_told_its_name(finishing):
    finishing.missing = ["vcruntime140_1.dll"]
    with pytest.raises(RuntimeError, match=r"Redistributable is not installed \(vcruntime140_1.dll\)"):
        envsetup.finish(finishing.folder, lambda line: None)
    assert finishing.runs == []


def test_a_folder_without_the_exllama_library_is_not_put_in_place(finishing):
    next(finishing.folder.glob("*.pyd")).unlink()
    with pytest.raises(RuntimeError, match="the ExLlama library was not installed"):
        envsetup.finish(finishing.folder, lambda line: None)


# --- where it is offered ---

@pytest.fixture
def pc(monkeypatch):
    """A Windows x64 PC; ``found`` sets what the card check answers and counts how often it ran."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "platform_key", lambda: "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
    monkeypatch.setattr(hwdetect, "nvidia_driver_version", lambda: "595.10")
    catalog._machine.cache_clear()
    asked: list = []

    def found(**kw):
        catalog._machine.cache_clear()
        asked.clear()
        monkeypatch.setattr(hwdetect, "detect", lambda: asked.append(1) or hwdetect.Detection(**kw))
        return asked

    yield found
    catalog._machine.cache_clear()


def test_a_windows_pc_with_an_nvidia_card_is_offered_it(pc):
    asked = pc(vendors=["nvidia"], cuda_caps=[(8, 9)])
    entry = catalog.get("exllama")
    assert catalog.runnable_here(entry) and catalog.not_runnable_reason(entry) == ""
    assert len(asked) == 1
    assert exl_backend._platform_refusal() is None


def test_a_windows_pc_without_one_is_told_what_is_missing(pc, monkeypatch):
    entry = catalog.get("exllama")
    pc(vendors=["amd"])
    assert catalog.not_runnable_reason(entry) == (
        "needs Windows or Linux with an NVIDIA GPU, which this machine does not have")
    asked = pc(vendors=["intel"], driverless=["amd", "nvidia"])
    said = catalog.not_runnable_reason(entry)
    assert said.startswith("There is an NVIDIA card in this PC, but Windows has no working driver for it.")
    assert not catalog.runnable_here(entry) and len(asked) == 1
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "arm64")
    assert catalog.not_runnable_reason(entry) == "needs an x86-64 computer, which this one is not"
