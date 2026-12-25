# SPDX-License-Identifier: AGPL-3.0-or-later
"""Installing and choosing the stable-diffusion.cpp runtime: verification,
load-test markers, the auto fallback order, explicit choices, and the network
policy gate. Archives are real zip files built here; the download itself and the
worker load-test are replaced where a test says so."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import hwdetect
from localm.media.sdcpp import _binding, pins, runtime


PART = "ggml-part" + Path(_binding.lib_filename()).suffix


def _make_zip(path: Path, *, nested: str = "") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{nested}/" if nested else ""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(prefix + _binding.lib_filename(), os.urandom(300 * 1024))
        zf.writestr(prefix + PART, os.urandom(20 * 1024))
        zf.writestr(prefix + "ggml.txt", "license")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def fake_release(tmp_path, monkeypatch):
    """Point every backend's asset at a local zip and serve "downloads" by copy."""
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    served = {}
    for backend in ("cpu", "vulkan", "rocm", "cuda"):
        name = f"fake-{backend}.zip"
        sha = _make_zip(tmp_path / "release" / name)
        served[name] = tmp_path / "release" / name
        monkeypatch.setitem(pins.ASSETS, ("windows", backend), (name, sha))
    monkeypatch.setitem(pins.EXTRA_ASSETS, ("windows", "cuda"), [])
    calls = []

    def fake_download(url, dest, on_progress, label):
        calls.append(label)
        shutil.copyfile(served[label], dest)

    monkeypatch.setattr(runtime, "_download", fake_download)
    return calls


def _ok_probe(rt):
    return {"devices": [["Dev0", f"{rt.backend} device"]]}


def test_install_verifies_extracts_and_marks(fake_release):
    rt = runtime.install("vulkan", probe=_ok_probe)
    assert rt.path == runtime.runtime_dir("vulkan")
    assert (rt.path / _binding.lib_filename()).is_file()
    meta = json.loads((rt.path / runtime.MARKER).read_text(encoding="utf-8"))
    assert meta["tag"] == pins.TAG and meta["backend"] == "vulkan"
    assert runtime.installed("vulkan").devices == [["Dev0", "vulkan device"]]
    assert runtime.resolve("vulkan").backend == "vulkan"


def test_an_installed_runtime_is_not_downloaded_again(fake_release):
    runtime.install("cpu", probe=_ok_probe)
    runtime.install("cpu", probe=_ok_probe)
    assert fake_release == ["fake-cpu.zip"]
    runtime.install("cpu", probe=_ok_probe, force=True)
    assert fake_release == ["fake-cpu.zip", "fake-cpu.zip"]


def test_a_wrong_sha256_refuses_and_installs_nothing(fake_release, monkeypatch):
    name, _sha = pins.ASSETS[("windows", "vulkan")]
    monkeypatch.setitem(pins.ASSETS, ("windows", "vulkan"), (name, "0" * 64))
    with pytest.raises(runtime.DownloadError, match="sha256 does not match"):
        runtime.install("vulkan", probe=_ok_probe)
    assert not runtime.runtime_dir("vulkan").exists()
    assert runtime.installed("vulkan") is None


def test_an_archive_with_one_top_folder_is_flattened(fake_release, tmp_path, monkeypatch):
    name = "nested.zip"
    sha = _make_zip(tmp_path / "release2" / name, nested="sd-bin")
    monkeypatch.setitem(pins.ASSETS, ("windows", "cpu"), (name, sha))
    monkeypatch.setattr(runtime, "_download",
                        lambda url, dest, p, label: shutil.copyfile(tmp_path / "release2" / name, dest))
    rt = runtime.install("cpu", probe=_ok_probe)
    assert (rt.path / _binding.lib_filename()).is_file()


def test_a_failed_load_test_is_recorded_and_not_installed(fake_release):
    def bad_probe(rt):
        raise RuntimeError("hipblas.dll not found")

    with pytest.raises(runtime.ProvisionError, match="hipblas.dll not found"):
        runtime.install("rocm", probe=bad_probe)
    assert runtime.installed("rocm") is None
    assert "hipblas.dll not found" in runtime.load_test_failed("rocm")


def test_a_runtime_without_devices_is_refused(fake_release):
    with pytest.raises(runtime.ProvisionError, match="no compute device"):
        runtime.install("vulkan", probe=lambda rt: {"devices": []})
    assert runtime.installed("vulkan") is None


def _cpu_only_probe(rt):
    return {"devices": [["CPU", "AMD Ryzen 5 5600X 6-Core Processor"]]}


def test_a_gpu_runtime_that_finds_only_the_cpu_is_refused(fake_release):
    with pytest.raises(runtime.ProvisionError, match="no vulkan device, only the CPU"):
        runtime.provision("vulkan", probe=_cpu_only_probe)
    assert runtime.installed("vulkan") is None
    assert "no vulkan device" in runtime.load_test_failed("vulkan")
    assert runtime.installed("cpu") is None


def test_the_cpu_runtime_with_only_the_cpu_installs(fake_release):
    rt = runtime.install("cpu", probe=_cpu_only_probe)
    assert rt.devices == [["CPU", "AMD Ryzen 5 5600X 6-Core Processor"]]
    assert runtime.installed("cpu").backend == "cpu"


def test_auto_falls_back_to_cpu_when_vulkan_finds_only_the_cpu(fake_release, monkeypatch):
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "vulkan")
    said = []
    rt = runtime.provision("auto", on_progress=said.append, probe=_cpu_only_probe)
    assert rt.backend == "cpu"
    assert any("no vulkan device" in m for m in said)
    assert runtime.resolve("auto").backend == "cpu"


@pytest.mark.parametrize("devices, expected", [
    ([["CPU", "x"]], False),
    ([["Vulkan0", "AMD Radeon RX 6900 XT"], ["CPU", "x"]], True),
    ([], False),
    ([5, "CPU", None, []], False),
])
def test_installed_requires_a_gpu_device_for_a_gpu_runtime(fake_release, devices, expected):
    runtime.install("vulkan", probe=_ok_probe)
    marker = runtime.runtime_dir("vulkan") / runtime.MARKER
    meta = json.loads(marker.read_text(encoding="utf-8"))
    meta["devices"] = devices
    marker.write_text(json.dumps(meta), encoding="utf-8")
    assert (runtime.installed("vulkan") is not None) is expected


def test_auto_falls_back_to_vulkan_when_the_recommended_backend_fails(fake_release, monkeypatch):
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "rocm")
    said = []

    def probe(rt):
        if rt.backend == "rocm":
            raise RuntimeError("no hipblas")
        return _ok_probe(rt)

    rt = runtime.provision("auto", on_progress=said.append, probe=probe)
    assert rt.backend == "vulkan"
    assert any("rocm runtime did not work" in m for m in said)
    rt2 = runtime.provision("auto", probe=probe)
    assert rt2.backend == "vulkan"
    assert fake_release.count("fake-rocm.zip") == 1


def test_an_explicit_backend_is_never_swapped_for_another(fake_release):
    def probe(rt):
        raise RuntimeError("no hipblas")

    with pytest.raises(runtime.ProvisionError, match="no hipblas"):
        runtime.provision("rocm", probe=probe)
    assert runtime.installed("vulkan") is None
    assert "fake-vulkan.zip" not in fake_release


def test_a_download_failure_stops_auto_without_trying_other_backends(fake_release, monkeypatch):
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "rocm")

    def broken(url, dest, on_progress, label):
        fake_release.append(label)
        raise runtime.DownloadError("connection reset")

    monkeypatch.setattr(runtime, "_download", broken)
    with pytest.raises(runtime.DownloadError, match="connection reset"):
        runtime.provision("auto", probe=_ok_probe)
    assert fake_release == ["fake-rocm.zip"]


def test_net_mode_off_refuses_before_any_connection(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    import localm.http_ssl as http_ssl
    import localm.netpolicy as netpolicy
    calls = []

    def no_network(*a, **k):
        calls.append(a)
        raise AssertionError("a connection was attempted")

    monkeypatch.setattr(netpolicy, "pinned_request", no_network)
    monkeypatch.setattr(http_ssl, "verified_urlopen", no_network)
    with pytest.raises(runtime.DownloadError, match="Network access is off"):
        runtime.install("cpu", probe=_ok_probe)
    assert calls == []
    assert not runtime.runtime_dir("cpu").exists()


def test_unknown_or_unavailable_backends_are_refused(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "linux")
    with pytest.raises(runtime.ProvisionError, match="no 'cuda' build"):
        runtime.install("cuda")
    with pytest.raises(runtime.ProvisionError, match="unknown runtime backend"):
        runtime.provision("opencl")


def _det(vendors, state="found"):
    return hwdetect.Detection(vendors=list(vendors), probe_ok=state != "unknown",
                              gpu_names=" ".join(vendors))


@pytest.mark.parametrize("plat,vendors,rocm,expected", [
    ("macos-arm64", [], False, "metal"),
    ("windows", [], False, "cpu"),
    ("windows", ["nvidia"], False, "cuda"),
    ("linux", ["nvidia"], False, "vulkan"),
    ("windows", ["amd"], True, "rocm"),
    ("windows", ["amd"], False, "vulkan"),
    ("linux", ["amd"], True, "rocm"),
    ("windows", ["intel"], False, "vulkan"),
])
def test_recommended_backend(monkeypatch, plat, vendors, rocm, expected):
    monkeypatch.setattr(runtime, "platform_key", lambda: plat)
    monkeypatch.setattr(runtime, "rocm_library_dirs", lambda: [Path("x")] if rocm else [])
    assert runtime.recommended_backend(_det(vendors)) == expected


def test_recommended_backend_with_an_unanswered_gpu_probe_is_vulkan(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    det = hwdetect.Detection(vendors=[], probe_ok=False, probe_error="no wmic")
    assert det.gpu_state == "unknown"
    assert runtime.recommended_backend(det) == "vulkan"


def test_rocm_library_dirs_needs_hipblas(tmp_path, monkeypatch):
    site_dir = tmp_path / "site"
    sub = "bin" if os.name == "nt" else "lib"
    with_lib = site_dir / "_rocm_sdk_libraries_gfx103X_all" / sub
    without = site_dir / "_rocm_sdk_core" / sub
    with_lib.mkdir(parents=True)
    without.mkdir(parents=True)
    (with_lib / ("hipblas.dll" if os.name == "nt" else "libhipblas.so.3")).write_bytes(b"x")
    (without / "amdhip64_7.dll").write_bytes(b"x")
    import site
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(site_dir)])
    found = runtime.rocm_library_dirs()
    assert with_lib in found
    assert without not in found


def test_setup_sdcpp_status_lists_every_backend(cli_runner, monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "vulkan")
    from localm.media.sdcpp.cli import main
    result = cli_runner.invoke(main, ["--status"])
    assert result.exit_code == 0, result.output
    for b in ("cpu", "vulkan", "cuda", "rocm"):
        assert f"{b}: not installed" in result.output
    assert pins.TAG in result.output


def test_setup_sdcpp_reports_a_failure_and_exits_1(cli_runner, monkeypatch):
    def boom(*a, **k):
        raise runtime.ProvisionError("no build for this platform")

    monkeypatch.setattr(runtime, "provision", boom)
    from localm.media.sdcpp.cli import main
    result = cli_runner.invoke(main, [])
    assert result.exit_code == 1
    assert "no build for this platform" in result.output


def test_a_failed_install_is_not_also_a_console_warning(monkeypatch, caplog):
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    caplog.set_level("INFO", logger="localm")
    with pytest.raises(runtime.ProvisionError, match="no 'metal' build"):
        runtime.install("metal")
    failed = [r for r in caplog.records if "installing the metal runtime failed" in r.message]
    assert failed and all(r.levelname == "INFO" for r in failed)


def test_setup_sdcpp_metal_prints_its_refusal_once(tmp_path):
    import subprocess
    import sys
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({
        "update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")
    env = dict(os.environ, LOCALM_HOME=str(home))
    env.pop("LOCALM_DEBUG", None)
    r = subprocess.run([sys.executable, "-m", "localm", "setup-sdcpp", "--backend", "metal"],
                       capture_output=True, text=True, timeout=180, env=env,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    both = r.stdout + r.stderr
    assert r.returncode == 1, both
    assert both.count("publishes no 'metal' build") == 1, both
    assert "WARNING" not in both, both


def test_setup_sdcpp_is_a_localm_command():
    from localm.cli import main
    assert "setup-sdcpp" in main.commands


@pytest.mark.parametrize("doc", ["[" * 100_000, "9" * 5_000], ids=["deep", "bigint"])
def test_read_json_of_a_hostile_file_is_none(tmp_path, doc):
    path = tmp_path / "meta.json"
    path.write_text(doc, encoding="utf-8")
    assert runtime._read_json(path) is None


def _make_cudart_zip(path: Path) -> str:
    """A zip shaped like cudart-sd-bin-win-cu12-x64.zip: the three NVIDIA DLLs
    at the top level and no license file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"):
            zf.writestr(name, os.urandom(100 * 1024))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_cuda_runtime_keeps_an_nvidia_license_notice(fake_release, tmp_path, monkeypatch):
    name = "cudart-sd-bin-win-cu12-x64.zip"
    sha = _make_cudart_zip(tmp_path / "release" / name)
    monkeypatch.setitem(pins.EXTRA_ASSETS, ("windows", "cuda"), [(name, sha)])
    build = pins.ASSETS[("windows", "cuda")][0]
    served = {name: tmp_path / "release" / name, build: tmp_path / "release" / build}
    monkeypatch.setattr(runtime, "_download",
                        lambda url, dest, on_progress, label: shutil.copyfile(served[label], dest))
    rt = runtime.install("cuda", probe=_ok_probe)
    assert (rt.path / "cudart64_12.dll").is_file()
    assert ((rt.path / runtime.NVIDIA_CUDA_LICENSE).read_text(encoding="utf-8")
            == runtime.NVIDIA_CUDA_LICENSE_NOTICE)
    assert runtime.NVIDIA_CUDA_LICENSE == "LICENSE.nvidia-cuda"


def test_a_runtime_without_a_cudart_bundle_gets_no_nvidia_notice(fake_release):
    rt = runtime.install("vulkan", probe=_ok_probe)
    assert not (rt.path / runtime.NVIDIA_CUDA_LICENSE).exists()


def test_sdcpp_nvidia_notice_matches_setup_llama():
    from localm.setup_llama import cuda
    assert runtime.NVIDIA_CUDA_LICENSE_NOTICE == cuda.NVIDIA_CUDA_LICENSE_NOTICE
    assert runtime.NVIDIA_CUDA_LICENSE == cuda.NVIDIA_CUDA_LICENSE


_REAL_DOWNLOAD = runtime._download


def _only_cpu_installed(monkeypatch, recommended):
    runtime.install("cpu", probe=_cpu_only_probe)
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: recommended)


def test_auto_replaces_an_installed_cpu_runtime_with_the_recommended_one(fake_release,
                                                                          monkeypatch):
    _only_cpu_installed(monkeypatch, "rocm")
    rt = runtime.ensure("auto", probe=_ok_probe)
    assert rt.backend == "rocm"
    assert fake_release == ["fake-cpu.zip", "fake-rocm.zip"]
    assert runtime.ensure("auto", probe=_ok_probe).backend == "rocm"
    assert fake_release == ["fake-cpu.zip", "fake-rocm.zip"]


@pytest.mark.parametrize("backend_module", [
    "localm.plugins.builtin.image.backends.native",
    "localm.plugins.builtin.video.backends.native",
])
def test_a_generation_on_auto_replaces_an_installed_cpu_runtime(fake_release, monkeypatch,
                                                                backend_module):
    import importlib
    native = importlib.import_module(backend_module)
    _only_cpu_installed(monkeypatch, "rocm")
    monkeypatch.setattr(runtime, "_probe", _ok_probe)
    rt = native._ensure_runtime({"native": {"runtime": "auto"}}, lambda _m: None)
    assert rt.backend == "rocm"
    assert "fake-rocm.zip" in fake_release


def test_auto_keeps_the_cpu_runtime_when_the_download_fails(fake_release, monkeypatch):
    _only_cpu_installed(monkeypatch, "rocm")

    def broken(url, dest, on_progress, label):
        fake_release.append(label)
        raise runtime.DownloadError("connection reset")

    monkeypatch.setattr(runtime, "_download", broken)
    said = []
    rt = runtime.ensure("auto", on_progress=said.append, probe=_ok_probe)
    assert rt.backend == "cpu"
    assert fake_release == ["fake-cpu.zip", "fake-rocm.zip"]
    assert [m for m in said if "could not be downloaded" in m] == [
        "The rocm runtime could not be downloaded (connection reset); using the "
        "installed cpu runtime."]


def test_auto_keeps_the_cpu_runtime_when_the_network_policy_refuses(fake_release,
                                                                     monkeypatch):
    _only_cpu_installed(monkeypatch, "rocm")
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    import localm.http_ssl as http_ssl
    import localm.netpolicy as netpolicy

    def no_network(*a, **k):
        raise AssertionError("a connection was attempted")

    monkeypatch.setattr(netpolicy, "pinned_request", no_network)
    monkeypatch.setattr(http_ssl, "verified_urlopen", no_network)
    monkeypatch.setattr(runtime, "_download", _REAL_DOWNLOAD)
    said = []
    rt = runtime.ensure("auto", on_progress=said.append, probe=_ok_probe)
    assert rt.backend == "cpu"
    assert fake_release == ["fake-cpu.zip"]
    assert any("Network access is off" in m for m in said)


def test_auto_tries_vulkan_when_the_recommended_runtime_does_not_load(fake_release,
                                                                       monkeypatch):
    _only_cpu_installed(monkeypatch, "rocm")

    def probe(rt):
        if rt.backend == "rocm":
            raise RuntimeError("no hipblas")
        return _ok_probe(rt)

    said = []
    assert runtime.ensure("auto", on_progress=said.append, probe=probe).backend == "vulkan"
    assert any("rocm runtime did not work" in m for m in said)


def test_auto_keeps_the_cpu_runtime_when_every_gpu_runtime_failed_its_load_test(
        fake_release, monkeypatch):
    _only_cpu_installed(monkeypatch, "rocm")

    def probe(rt):
        raise RuntimeError("no gpu here")

    assert runtime.ensure("auto", probe=probe).backend == "cpu"
    downloads = list(fake_release)
    assert runtime.ensure("auto", probe=probe).backend == "cpu"
    assert fake_release == downloads


@pytest.mark.parametrize("installed_backend, recommended, choice, expected", [
    ("vulkan", "rocm", "auto", "vulkan"),
    ("cpu", "cpu", "auto", "cpu"),
    ("cpu", "rocm", "cpu", "cpu"),
])
def test_ensure_downloads_nothing_when_the_installed_runtime_stays(
        fake_release, monkeypatch, installed_backend, recommended, choice, expected):
    runtime.install(installed_backend,
                    probe=_cpu_only_probe if installed_backend == "cpu" else _ok_probe)
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: recommended)
    downloads = list(fake_release)
    assert runtime.ensure(choice, probe=_ok_probe).backend == expected
    assert fake_release == downloads


def test_ensure_with_nothing_installed_provisions_the_recommended_runtime(fake_release,
                                                                          monkeypatch):
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "rocm")
    assert runtime.ensure("auto", probe=_ok_probe).backend == "rocm"
    assert fake_release == ["fake-rocm.zip"]


@pytest.fixture
def engine(fake_release, monkeypatch):
    """An installed vulkan runtime that generations use: ``use()`` is what a job does before it
    loads a model, ``said`` its lines, ``loads`` the downloads."""
    monkeypatch.setattr(runtime, "_repaired", {})
    path = runtime.install("vulkan", probe=_ok_probe).path
    fake_release.clear()
    said = []

    def use(probe=_ok_probe, choice="vulkan"):
        said.clear()
        return runtime.ensure(choice, on_progress=said.append, probe=probe)

    return SimpleNamespace(path=path, use=use, said=said, loads=fake_release,
                           lib=path / _binding.lib_filename(), part=path / PART)


def _cut(path: Path, size: int) -> None:
    path.write_bytes(path.read_bytes()[:size])


def _zeros(path: Path, start: int = 0) -> None:
    data = path.read_bytes()
    path.write_bytes(data[:start] + bytes(len(data) - start))


@pytest.mark.parametrize("name, harm", [
    (PART, lambda p: p.unlink()), (_binding.lib_filename(), lambda p: p.unlink()),
    (PART, lambda p: _cut(p, 10_000)), (_binding.lib_filename(), lambda p: _cut(p, 100)),
    (PART, _zeros), (_binding.lib_filename(), lambda p: _zeros(p, 200_000)), (PART, lambda p: p.write_bytes(bytes(9_000)))])
def test_a_library_that_is_gone_cut_short_or_zeros_is_fetched_again(engine, name, harm):
    whole = {p.name: p.read_bytes() for p in (engine.lib, engine.part)}
    engine.use()
    assert engine.loads == [] and engine.said == []
    harm(engine.path / name)
    assert runtime.installed("vulkan") is None and runtime.damaged("vulkan") == (name,)
    engine.use()
    assert {p.name: p.read_bytes() for p in (engine.lib, engine.part)} == whole
    assert engine.loads == ["fake-vulkan.zip"] and not list(engine.path.glob("*.own"))
    assert engine.said[0] == ("The native image and video runtime is damaged (missing or incomplete: "
                              f"{name}); localm downloads it again.")


@pytest.mark.parametrize("size", [9_000, 20 * 1024, 30_000])
def test_a_library_of_the_users_own_is_never_replaced(engine, size):
    own = os.urandom(size)
    engine.part.write_bytes(own)
    other = engine.path / PART.replace("part", "more")
    listed = json.loads((engine.path / runtime.MARKER).read_text(encoding="utf-8"))
    listed["files"][other.name] = [1000, "0", "0"]                            # and one that is missing
    (engine.path / runtime.MARKER).write_text(json.dumps(listed), encoding="utf-8")
    assert engine.use().path == engine.path
    assert engine.loads == [] and engine.part.read_bytes() == own and engine.said == []
    engine.lib.unlink()                                                  # without it nothing runs
    engine.use()
    assert engine.lib.is_file() and (engine.path / f"{PART}.own").read_bytes() == own


def test_what_the_user_added_to_the_folder_is_still_there_after_a_repair(engine):
    (engine.path / "mine").mkdir()
    (engine.path / "mine" / "notes.txt").write_text("my notes", encoding="utf-8")
    (engine.path / PART.replace("part", "mine")).write_bytes(b"my library")
    engine.part.unlink()
    for _ in range(2):
        engine.use()
        assert (engine.path / "mine" / "notes.txt").read_text(encoding="utf-8") == "my notes"
        assert (engine.path / PART.replace("part", "mine")).read_bytes() == b"my library"
    assert engine.part.is_file() and engine.loads == ["fake-vulkan.zip"]
    assert not list(engine.path.glob("*.own"))


def test_a_runtime_installed_before_localm_kept_a_list_is_left_alone(engine):
    (engine.path / runtime.MARKER).write_text(json.dumps(
        {**json.loads((engine.path / runtime.MARKER).read_text(encoding="utf-8")), "files": None}), encoding="utf-8")
    engine.part.unlink()
    assert engine.use().path == engine.path and engine.loads == []


def test_what_goes_missing_again_is_not_fetched_a_third_time(engine):
    engine.part.unlink()
    engine.use()
    engine.part.unlink()
    for _ in range(2):
        with pytest.raises(runtime.ProvisionError, match="A virus scanner may have removed the files") as e:
            engine.use()
        assert PART in str(e.value) and engine.said == []
    assert engine.loads == ["fake-vulkan.zip"]
    engine.lib.unlink()                                                  # the files changed
    assert engine.use().path == engine.path and len(engine.loads) == 2


def test_a_repair_that_does_not_load_is_made_once_and_not_kept_for_good(engine, monkeypatch):
    monkeypatch.setattr("localm.media.runtime_files.RETRY_S", 0)

    def bad_probe(rt):
        raise RuntimeError("no driver")

    engine.part.unlink()
    for _ in range(2):
        with pytest.raises(runtime.ProvisionError, match="no driver"):
            engine.use(bad_probe)
    assert engine.loads == ["fake-vulkan.zip"] and runtime.load_test_failed("vulkan") is None
    monkeypatch.setattr(runtime, "_repaired", {})                        # a restart
    engine.use()
    assert engine.part.is_file()


def test_a_repair_that_cannot_download_is_tried_at_the_next_job(engine, monkeypatch):
    engine.part.unlink()
    served = runtime._download

    def refuse(*args):
        raise runtime.DownloadError("no network")

    monkeypatch.setattr(runtime, "_download", refuse)
    for _ in range(2):
        with pytest.raises(runtime.ProvisionError, match="no network$"):
            engine.use()
    monkeypatch.setattr(runtime, "_download", served)
    engine.use()
    assert engine.part.is_file()


def test_a_damaged_runtime_that_a_job_uses_is_left_alone(engine):
    from localm.media.sdcpp import shared
    engine.part.unlink()
    with shared.lock, pytest.raises(runtime.ProvisionError, match="in use, so localm cannot replace it now"):
        engine.use()
    assert engine.loads == []
    engine.use()
    assert engine.part.is_file()


def _auto(monkeypatch, best="rocm"):
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: best)


def test_auto_repairs_the_runtime_it_would_use_although_another_one_is_installed(engine, monkeypatch):
    _auto(monkeypatch)
    best = runtime.install("rocm", probe=_ok_probe).path
    engine.loads.clear()
    (best / PART).unlink()
    assert engine.use(choice="auto").path == best
    assert engine.loads == ["fake-rocm.zip"] and (best / PART).is_file()


@pytest.mark.parametrize("other_installed", [True, False])
def test_auto_does_not_download_another_runtime_when_files_go_missing_again(engine, monkeypatch, other_installed):
    _auto(monkeypatch, "rocm" if other_installed else "vulkan")
    best = runtime.install("rocm", probe=_ok_probe).path if other_installed else engine.path
    (best / PART).unlink()
    engine.use(choice="auto")
    (best / PART).unlink()
    engine.loads.clear()
    for _ in range(2):
        if other_installed:
            assert engine.use(choice="auto").backend == "vulkan"
            assert len(engine.said) == 1 and "A virus scanner may have removed the files" in engine.said[0]
            assert engine.said[0].endswith("tries once more. Until then localm uses the installed vulkan runtime.")
        else:
            with pytest.raises(runtime.ProvisionError, match="^The native .* A virus scanner may have"):
                engine.use(choice="auto")
        assert engine.loads == []


def test_auto_does_not_download_another_runtime_while_the_damaged_one_is_in_use(engine, monkeypatch):
    from localm.media.sdcpp import shared
    _auto(monkeypatch, "vulkan")
    engine.part.unlink()
    with shared.lock, pytest.raises(runtime.ProvisionError, match="^The native .* in use, so localm"):
        engine.use(choice="auto")
    assert engine.loads == []


def test_files_that_are_being_moved_do_not_look_missing(engine, monkeypatch):
    from localm.update_mechanism import steps
    engine.part.unlink()
    monkeypatch.setattr(steps, "unsettled", lambda root: "another program moves them")
    assert runtime.damaged("vulkan") == ()


def test_auto_with_a_damaged_leftover_of_another_card_installs_the_right_runtime(engine, monkeypatch):
    left = runtime.install("cuda", probe=_ok_probe).path
    shutil.rmtree(engine.path)
    engine.loads.clear()
    (left / PART).unlink()
    _auto(monkeypatch, "vulkan")
    assert engine.use(choice="auto").backend == "vulkan" and engine.loads == ["fake-vulkan.zip"]


def test_auto_uses_an_installed_runtime_when_the_repair_cannot_download(engine, monkeypatch):
    _auto(monkeypatch)
    best = runtime.install("rocm", probe=_ok_probe).path
    (best / PART).unlink()

    def refuse(*args):
        raise runtime.DownloadError("no network")

    monkeypatch.setattr(runtime, "_download", refuse)
    assert engine.use(choice="auto").backend == "vulkan"
    assert engine.said[-1] == "no network. Until then localm uses the installed vulkan runtime."


def test_two_jobs_at_once_fetch_a_damaged_runtime_once(engine):
    engine.part.unlink()
    jobs = [threading.Thread(target=runtime.ensure, args=("vulkan",), kwargs={"probe": _ok_probe}) for _ in range(3)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(60)
    assert engine.loads == ["fake-vulkan.zip"] and engine.part.is_file()


def test_a_file_of_the_users_that_cannot_be_read_stops_the_repair_and_not_the_check(engine, monkeypatch):
    mine = engine.path / "mine.txt"
    mine.write_text("mine", encoding="utf-8")
    engine.part.unlink()
    look = runtime._look

    def refuse(path):
        if path == mine:
            raise PermissionError("held")
        return look(path)

    monkeypatch.setattr(runtime, "_look", refuse)
    assert runtime.damaged("vulkan") == (PART,)
    with pytest.raises(runtime.ProvisionError, match="a file of yours in .* nothing was replaced"):
        engine.use()
    assert mine.read_text(encoding="utf-8") == "mine" and not engine.part.exists()


def test_a_reinstall_by_hand_sets_every_library_of_the_users_aside(engine):
    more = PART.replace("part", "mine")
    for own in (b"first", b"second"):
        engine.part.write_bytes(own * 9_000)
        (engine.path / more).write_bytes(own)
        runtime.install("vulkan", force=True, probe=_ok_probe)
        assert not (engine.path / more).exists() and engine.part.read_bytes()[:5] != own[:5]
    kept = sorted(p.read_bytes()[:5] for p in engine.path.glob(f"{PART}.own*"))
    assert kept == [b"first", b"secon"]
    assert sorted(p.read_bytes() for p in engine.path.glob(f"{more}.own*")) == [b"first", b"second"]


def test_a_file_the_user_changed_twice_is_kept_both_times(engine):
    for text in ("first", "second"):
        (engine.path / "ggml.txt").write_text(text, encoding="utf-8")
        engine.part.unlink()
        runtime._repaired.clear()
        engine.use()
    assert (engine.path / "ggml.txt").read_text(encoding="utf-8") == "license"
    assert sorted(p.read_text(encoding="utf-8") for p in engine.path.glob("ggml.txt.own*")) == ["first", "second"]


def _with_an_earlier_rocm(monkeypatch):
    """Vulkan of this version, and rocm of the one before, which this machine recommends."""
    runtime.install("vulkan", probe=_ok_probe)
    monkeypatch.setattr(runtime, "_tried_again", set())
    old = runtime.runtimes_root() / "master-1-abc-rocm"
    old.mkdir()
    (old / runtime.MARKER).write_text(json.dumps({"tag": "master-1-abc", "backend": "rocm"}), encoding="utf-8")
    monkeypatch.setattr(runtime, "recommended_backend", lambda det=None: "rocm")
    return old


def test_auto_gets_the_recommended_engine_of_an_earlier_version_back(fake_release, monkeypatch):
    _with_an_earlier_rocm(monkeypatch)
    assert runtime.ensure("auto", probe=_ok_probe).backend == "rocm"
    assert runtime.ensure("auto", probe=_ok_probe).backend == "rocm"
    assert fake_release == ["fake-vulkan.zip", "fake-rocm.zip"]


def test_auto_keeps_the_installed_engine_when_that_one_fails(fake_release, monkeypatch):
    _with_an_earlier_rocm(monkeypatch)

    def probe(rt):
        raise RuntimeError("no gpu here")
    said: list = []
    assert runtime.ensure("auto", on_progress=said.append, probe=probe).backend == "vulkan"
    assert said[-1].endswith("no gpu here); using the installed vulkan runtime.")
    monkeypatch.setattr(runtime, "_tried_again", set())                    # LocaLM was started again
    assert runtime.ensure("auto", probe=probe).backend == "vulkan"
    assert fake_release == ["fake-vulkan.zip", "fake-rocm.zip"]


def test_auto_asks_for_that_engine_once_while_there_is_no_network(fake_release, monkeypatch):
    _with_an_earlier_rocm(monkeypatch)
    asked = []

    def broken(url, dest, on_progress, label):
        asked.append(label)
        raise runtime.DownloadError("connection reset")
    monkeypatch.setattr(runtime, "_download", broken)
    assert [runtime.ensure("auto", probe=_ok_probe).backend for _ in range(2)] == ["vulkan", "vulkan"]
    assert asked == ["fake-rocm.zip"]


def test_auto_fetches_no_other_engine_that_was_never_there(fake_release, monkeypatch):
    shutil.rmtree(_with_an_earlier_rocm(monkeypatch))
    assert runtime.ensure("auto", probe=_ok_probe).backend == "vulkan"
    assert fake_release == ["fake-vulkan.zip"]


_WHAT_THE_ENGINES_FIND = """
import json
from localm.inference.backends.llamacpp import _loader
from localm.media.sdcpp import runtime
said = {b: runtime.extra_dirs_for(b) for b in runtime.BACKENDS}
said["text"] = _loader.rocm_runtime_dirs()
print(json.dumps({k: [str(d) for d in v if "_rocm_sdk_" in str(d)] for k, v in said.items()}))
"""


def test_every_engine_finds_in_the_environment_of_an_update_what_it_finds_installed(tmp_path):
    """An update tests the engines in an environment that holds the packages that change and
    finds the others through a ``.pth`` file (``steps_packages.Future``). A package that
    changes counts in its new version only."""
    import subprocess
    import sys

    from localm.update_mechanism import steps_packages
    windows = sys.platform == "win32"
    inside = "Lib/site-packages" if windows else f"lib/python3.{sys.version_info[1]}/site-packages"
    sub, name = ("bin", "hipblas.dll") if windows else ("lib", "libhipblas.so.3")
    ours = [p for p in sys.path if Path(p).name == "site-packages"]

    def environment(folder, packages, links):
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(folder)], check=True)
        for package in packages:
            (folder / inside / package / sub).mkdir(parents=True)
            (folder / inside / package / sub / name).write_bytes(b"")
        lines = [f"import site; site.addsitedir({str(link)!r})\n" for link in links]
        (folder / inside / steps_packages._LINK).write_text("".join(lines), encoding="utf-8")
        said = subprocess.run([str(steps_packages.python_in(folder)), "-c", _WHAT_THE_ENGINES_FIND], check=True,
                              capture_output=True, text=True, cwd=Path(runtime.__file__).parents[3]).stdout
        return {engine: [Path(d) for d in found if tmp_path in Path(d).parents]         # this PC can have its own
                for engine, found in json.loads(said.splitlines()[-1]).items()}

    both = ["_rocm_sdk_core", "_rocm_sdk_libraries"]
    installed = environment(tmp_path / "installed", both, ours)
    tried = environment(tmp_path / "tried", both[:1], [tmp_path / "installed" / inside, *ours])
    assert [d.parent.name for d in installed["rocm"]] == [d.parent.name for d in installed["text"]] == both
    assert {k: [d.parent.name for d in v] for k, v in tried.items()} == {
        k: [d.parent.name for d in v] for k, v in installed.items()}
    assert ["tried" in d.parts for d in tried["rocm"]] == [True, False]


#: Who asks for the folders of this interpreter instead of importing, and why the environment
#: of an update is no trouble there: only rocm_paths follows its ``.pth`` file.
_FOLDERS_OF_THIS_INTERPRETER = {
    "rocm_paths.py": "takes every folder Python imports from",
    "hwdetect.py": "installed_torch: the update names the environment it asks about",
    "updater_parts.py": "the environment to repair, never that of an update",
    "applaunch.py": "LocaLM.exe, never started by an update's preparation",
    "cli/plugins.py": "a command of the person",
    "updater.py": "whether localm itself was installed by pip",
    "install_manifest.py": "what an uninstall may not delete",
    "_mp_spawn.py": "worker processes; takes sys.path of the one that starts them"}


def test_no_other_part_looks_for_packages_as_folders():
    import ast
    package = Path(runtime.__file__).parents[2]
    found = set()
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and (
                    node.attr in ("getsitepackages", "getusersitepackages")
                    or ast.unparse(node) in ("sys.prefix", "sysconfig.get_paths", "sysconfig.get_path")):
                found.add(path.relative_to(package).as_posix())
    assert found == set(_FOLDERS_OF_THIS_INTERPRETER)


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux") or not shutil.which("cc"),
                    reason="Linux with a C compiler")
def test_an_engine_opens_amds_libraries_of_the_python_packages(tmp_path):
    """A folder added to LD_LIBRARY_PATH does not count for the program that runs already."""
    import subprocess
    import sys
    site_dir, engine = tmp_path / "site-packages", tmp_path / "engine"
    amd = site_dir / "_rocm_sdk_libraries" / "lib"
    amd.mkdir(parents=True)
    engine.mkdir()
    (tmp_path / "a.c").write_text("int answer(void) { return 42; }", encoding="ascii")
    (tmp_path / "e.c").write_text("int answer(void); int ask(void) { return answer(); }", encoding="ascii")
    cc = shutil.which("cc")
    subprocess.run([cc, "-shared", "-fPIC", "-Wl,-soname,libhipblas.so.3", "-o", str(amd / "libhipblas.so.3"),
                    str(tmp_path / "a.c")], check=True)
    subprocess.run([cc, "-shared", "-fPIC", "-o", str(engine / "libengine.so"), str(tmp_path / "e.c"),
                    str(amd / "libhipblas.so.3")], check=True)
    code = ("import ctypes, sys\nfrom pathlib import Path\nfrom localm import elf_deps, rocm_paths\n"
            "assert elf_deps.open_libraries(Path(sys.argv[1]), rocm_paths.rocm_runtime_dirs()) == []\n"
            "print(ctypes.CDLL(sys.argv[1] + '/libengine.so').ask())")
    done = subprocess.run([sys.executable, "-c", code, str(engine)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(runtime.__file__).parents[3]), str(site_dir)])})
    assert done.stdout.strip() == "42", done.stderr
