# SPDX-License-Identifier: AGPL-3.0-or-later
"""Apple Silicon HF torch routing: the metal runtime pick, and a vendor-neutral
pick on an Apple Silicon Mac, provision PyPI's PyTorch (its macOS arm64 build runs
on the Apple GPU through MPS) through the same ``hwdetect torch-args`` every setup
variant and the updater ask. An Intel Mac gets no PyTorch: the newest macOS
x86_64 build on PyPI (2.2.2) is older than the transformers it would run needs."""

from pathlib import Path

import pytest

from localm import hwdetect
from localm.hwdetect import Detection, recommended_torch_variant, torch_pip_args

_APPLE = Detection(vendors=["apple"], recommended="metal", source="apple silicon")
_INTEL_MAC = Detection(vendors=[], recommended="cpu", source="macos intel")
_NVIDIA = Detection(vendors=["nvidia"], gpu_names="nvidia geforce rtx 4070")


_RELEASE = "torch==2.14.1 torchvision==0.29.1"


def _on(monkeypatch, plat: str, arch: str, macos: str = "15.6.1") -> None:
    monkeypatch.setattr(hwdetect.sys, "platform", plat)
    monkeypatch.setattr(hwdetect.platform, "mac_ver", lambda: (macos, ("", "", ""), arch))
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)


def test_metal_on_apple_silicon_installs_the_pypi_torch(monkeypatch):
    _on(monkeypatch, "darwin", "arm64")
    assert recommended_torch_variant("metal", _APPLE) == "mps"
    assert torch_pip_args("metal", _APPLE) == _RELEASE


@pytest.mark.parametrize("macos, wanted", [("14.0", _RELEASE), ("26.1", _RELEASE), ("13.7.8", "torch torchvision"),
                                           ("", "torch torchvision")])
def test_a_macos_without_files_of_the_release_gets_what_fits(monkeypatch, macos, wanted):
    _on(monkeypatch, "darwin", "arm64", macos)
    assert torch_pip_args("metal", _APPLE) == wanted


def test_an_installed_pytorch_on_a_mac_is_asked_for_without_a_version(monkeypatch):
    _on(monkeypatch, "darwin", "arm64")
    assert torch_pip_args("metal", _APPLE, installed={"torch": "", "torchvision": ""}) == "torch torchvision"


@pytest.mark.parametrize("backend", ["vulkan", "own"])
def test_a_vendor_neutral_pick_on_apple_silicon_installs_the_pypi_torch(monkeypatch, backend):
    _on(monkeypatch, "darwin", "arm64")
    assert recommended_torch_variant(backend, _APPLE) == "mps"
    assert torch_pip_args(backend, _APPLE) == _RELEASE


def test_the_cpu_pick_on_apple_silicon_installs_no_torch(monkeypatch):
    _on(monkeypatch, "darwin", "arm64")
    assert recommended_torch_variant("cpu", _APPLE) == "none"
    assert torch_pip_args("cpu", _APPLE) == ""


@pytest.mark.parametrize("backend", ["metal", "cpu", "vulkan", "own", ""])
def test_an_intel_mac_installs_no_torch(monkeypatch, backend):
    _on(monkeypatch, "darwin", "x64")
    assert recommended_torch_variant(backend, _INTEL_MAC) == "none"
    assert torch_pip_args(backend, _INTEL_MAC) == ""


def test_an_x64_interpreter_under_rosetta_installs_no_torch(monkeypatch):
    _on(monkeypatch, "darwin", "x64")
    assert recommended_torch_variant("metal", _APPLE) == "none"
    assert torch_pip_args("metal", _APPLE) == ""


def test_metal_off_macos_follows_the_detected_gpu(monkeypatch):
    _on(monkeypatch, "linux", "arm64")
    assert recommended_torch_variant("metal", _APPLE) == "none"
    assert recommended_torch_variant("metal", _NVIDIA) == "cuda"


def test_the_cli_the_setup_variants_ask_prints_the_pypi_torch(monkeypatch, capsys):
    _on(monkeypatch, "darwin", "arm64")
    monkeypatch.setattr(hwdetect, "detect", lambda: _APPLE)
    monkeypatch.setattr(hwdetect, "installed_torch", lambda _venv: {})
    assert hwdetect.main(["torch-args", "metal"]) == 0
    assert capsys.readouterr().out.strip() == _RELEASE
    assert hwdetect.main(["torch", "vulkan"]) == 0
    assert capsys.readouterr().out.strip() == "mps"


def test_the_updater_plans_the_pypi_torch_step(monkeypatch):
    from localm import updater_components
    _on(monkeypatch, "darwin", "arm64")
    tree = Path(__file__).resolve().parents[1]
    reqs, commands, line = updater_components.torch_step(tree, torch_pip_args("metal", _APPLE))
    assert line is None
    assert set(_RELEASE.split()) <= set(reqs)
    assert commands[0] == ["pip", "install", "-p", ".venv", *_RELEASE.split()]
