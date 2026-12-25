# SPDX-License-Identifier: AGPL-3.0-or-later
"""On Windows each AMD chip gets the backend whose build has kernels for it:
its family's amd-rocm build, else the hip build, else vulkan."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from localm import _version, hwdetect, updater_runtime
from localm import setup_llama as sl
from localm.cli import update_prepare
from localm.hwdetect import Detection
from localm.inference.backends.llamacpp import _gpu_targets as gt
from localm.setup_llama import assets as sl_assets
from localm.setup_llama import card_family, cli
from localm.update_mechanism import job, steps
from tests.test_setup_llama_vulkan_cpu_recovery import _wire
from tests.test_update_runtime_reprovision import (_PINS_032, _fake_setup_llama, _lib,  # noqa: F401
                                                   _provision, _tree, cfg)

HIP_ONLY = ["gfx1010", "gfx1011", "gfx1012", "gfx1033", "gfx1035", "gfx1036"]
AMD_ROCM = ["gfx1030", "gfx1031", "gfx1032", "gfx1034", "gfx1100", "gfx1103", "gfx1151",
            "gfx1170", "gfx1201", "gfx90a"]
NEITHER = ["gfx900", "gfx1013", "gfx1172"]


def _card(*archs, names="amd radeon(tm) graphics"):
    return Detection(vendors=["amd"], gpu_names=names, gpu_archs=list(archs))


@pytest.fixture
def windows(monkeypatch):
    """A Windows x64 machine without a ROCm toolkit; call it with its chips."""
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)

    def _set(*archs, **kw):
        det = _card(*archs, **kw)
        monkeypatch.setattr(hwdetect, "detect", lambda: det)
        monkeypatch.setattr(hwdetect, "amd_gpu_archs", lambda: list(archs))
        return det
    return _set


@pytest.mark.parametrize("arch, backend", [(a, "hip") for a in HIP_ONLY]
                         + [(a, "amd-rocm") for a in AMD_ROCM]
                         + [(a, "vulkan") for a in NEITHER])
def test_each_chip_is_given_the_backend_that_has_it(windows, arch, backend):
    det = windows(arch)
    assert hwdetect.recommended_install_backend(det) == backend
    assert hwdetect.amd_backend_for_chips([arch]) == backend


def test_the_discrete_card_decides_beside_an_integrated_one(windows):
    assert hwdetect.recommended_install_backend(windows("gfx1103", "gfx1010")) == "hip"
    assert hwdetect.recommended_install_backend(windows("gfx1036", "gfx1201")) == "amd-rocm"


def test_the_hip_chips_are_those_of_the_pinned_hip_build(windows):
    name = f"llama-{sl._PINNED_TAG}-bin-win-rocm-"
    releases = [n[len(name):].split("-")[0] for n in sl._PINNED_FALLBACK_SHA256
                if n.startswith(name)]
    assert len(releases) == 1
    assert hwdetect.hip_kernel_chips() == set(sl._HIP_SDK_WHEELS[releases[0]]["devices"])


@pytest.mark.parametrize("arch", HIP_ONLY)
def test_a_hip_only_chip_resolves_the_pinned_build_and_its_kernel_wheel(windows, monkeypatch,
                                                                        arch):
    windows(arch)
    monkeypatch.setattr(sl_assets._sl, "_platform_key", lambda: "win32")
    monkeypatch.setattr(sl_assets._sl, "_machine_arch", lambda: "x64")
    monkeypatch.setattr(sl_assets._sl, "_release_assets", lambda tag, repo=None: [])
    url, sha, tag = sl._resolve_backend_asset("hip")
    asset = url.rsplit("/", 1)[1]
    assert asset == f"llama-{sl._PINNED_TAG}-bin-win-rocm-10.0-x64.zip"
    assert sha == sl._PINNED_FALLBACK_SHA256[asset] and tag == sl._PINNED_TAG
    size, wheel_sha = sl._HIP_SDK_WHEELS["10.0"]["devices"][arch]
    assert size > 0 and len(wheel_sha) == 64


@pytest.mark.parametrize("archs, backend", [(["gfx1035"], "hip"), (["gfx900"], "vulkan"),
                                            (["gfx1201"], "amd-rocm"),
                                            (["gfx1201", "gfx1035"], "hip")])
def test_the_crash_hint_names_the_backend_that_has_the_chips(monkeypatch, archs, backend):
    monkeypatch.setattr(gt.sys, "platform", "win32")
    monkeypatch.setattr(gt, "SETUP_COMMAND", "localm setup-llama --backend amd-rocm --force")
    assert gt.setup_command(archs) == f"localm setup-llama --backend {backend} --force"


def test_the_amd_rocm_refusal_names_hip_for_a_hip_chip(windows, monkeypatch):
    windows("gfx1010", names="amd radeon rx 5700 xt")
    monkeypatch.setattr(sl_assets.sys, "platform", "win32")
    monkeypatch.setattr(sl_assets, "_require_prebuilt", lambda *a: None)
    with pytest.raises(Exception) as e:
        sl_assets._resolve_amd_rocm_asset()
    assert "Use --backend hip" in e.value.message


def test_an_automatic_hip_pick_that_does_not_load_ends_on_vulkan(monkeypatch, tmp_path, capsys):
    provisioned = _wire(monkeypatch, tmp_path,
                        loads=[(False, "no compute backends are loaded"), (True, "")])
    backend, _tag = sl._provision_with_fallback("hip", tmp_path, None, False, assume_yes=True,
                                                explicit=False)
    assert backend == "vulkan" and provisioned == ["hip", "vulkan"]
    out = " ".join(capsys.readouterr().out.split())
    assert "'hip' backend provisioned but failed to load" in out


@pytest.mark.parametrize("arch, have, want", [
    ("gfx1035", "amd-rocm", "hip"), ("gfx1030", "amd-rocm", ""), ("gfx900", "amd-rocm", ""),
    ("gfx1035", "vulkan", ""), ("gfx1035", "custom", "")])
def test_only_an_amd_rocm_runtime_without_the_chip_is_replaced(windows, monkeypatch, arch,
                                                              have, want):
    windows(arch)
    monkeypatch.setattr(card_family.sys, "platform", "win32")
    assert sl.replacement_backend(have) == want


def test_an_update_moves_an_amd_rocm_install_on_a_hip_chip_to_hip(windows, monkeypatch,
                                                                 tmp_path, cfg):  # noqa: F811
    windows("gfx1035")
    monkeypatch.setattr(card_family.sys, "platform", "win32")
    inst = _tree(tmp_path / "inst", _PINS_032)
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    plan = updater_runtime.plan(_tree(tmp_path / "s", _PINS_032), inst, updating=True)
    assert (plan["reprovision"], plan["backend"], plan["current"], plan["target"],
            plan["replaces"]) == (True, "hip", "b1355-cpu-b11908", "b11928", "amd-rocm")
    assert "no kernels for this GPU" in plan["note"]


def test_a_current_amd_rocm_install_on_its_own_chip_is_left_alone(windows, monkeypatch,
                                                                  tmp_path, cfg):  # noqa: F811
    windows("gfx1030")
    monkeypatch.setattr(card_family.sys, "platform", "win32")
    inst = _tree(tmp_path / "inst", _PINS_032)
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    plan = updater_runtime.plan(_tree(tmp_path / "s", _PINS_032), inst)
    assert plan["backend"] == "amd-rocm" and "replaces" not in plan


@pytest.mark.parametrize("archs, torch", [(["gfx1035"], "-e .[gpu]"), (["gfx1036"], "-e .[gpu]"),
                                          (["gfx1010"], ""), (["gfx1010", "gfx1036"], ""),
                                          (["gfx1036", "gfx1030"], "-e .[gpu]")])
def test_no_pytorch_is_chosen_that_is_built_for_another_card(windows, archs, torch):
    assert hwdetect.torch_pip_args("hip", windows(*archs)) == torch


def test_the_pending_move_to_hip_is_carried_out(windows, monkeypatch, tmp_path, cfg):  # noqa: F811
    windows("gfx1035")
    monkeypatch.setattr(card_family.sys, "platform", "win32")
    monkeypatch.setattr(_version, "read_version", lambda: "0.3.2")
    inst = _tree(tmp_path / "inst", _PINS_032, "0.3.2")
    _provision(inst, "amd-rocm", "b1355-cpu-b11908")
    assert updater_runtime.catch_up(inst) is None
    updater_runtime.write_pending(updater_runtime.plan(inst, inst, updating=True), root=inst,
                                  version="0.3.2")
    calls = []
    status = updater_runtime.finish_pending(
        root=inst, runner=_fake_setup_llama(inst, "b11928", calls=calls), env={})
    assert status["state"] == "updated", status
    command = calls[-1]
    assert command[command.index("--backend") + 1] == "hip"
    assert sl._provisioned_backend(_lib(inst)) == "hip"


@pytest.mark.parametrize("replaces", ["amd-rocm", None])
def test_a_replacement_that_does_not_work_does_not_block_the_update(monkeypatch, tmp_path,
                                                                    replaces):
    lib = tmp_path / "runtime" / "lib"
    lib.mkdir(parents=True)
    monkeypatch.setattr(updater_runtime, "runtime_lib", lambda root: lib)
    monkeypatch.setattr(updater_runtime, "_runtime_loads",
                        lambda live, backend, module: (False, "no kernels"))
    monkeypatch.setattr(update_prepare, "_run_localm",
                        lambda args, say: (sl.BUILD_UNUSABLE_EXIT, "did not load"))
    monkeypatch.setattr(job, "own_part", lambda *a: None)
    monkeypatch.setattr(steps, "unsettled", lambda *a, **kw: None)
    monkeypatch.setattr(steps, "sweep", lambda folder: None)
    monkeypatch.setattr(steps, "Place", lambda folder, update_id: SimpleNamespace(
        beside=lambda name: folder / name))
    monkeypatch.setattr(job, "discard", lambda *a: None)
    plan = {"backend": "hip", "current": "b1", "target": "b2", "pins": {},
            **({"replaces": replaces} if replaces else {})}
    out = {"notes": [], "kept": []}

    def prepare():
        return update_prepare._prepare_runtime(tmp_path, "0123456789abcdef", plan, out,
                                               lambda line: None)

    if replaces:
        assert prepare() is None and out["kept"][0]["backend"] == "hip"
    else:
        with pytest.raises(update_prepare.PrepareFailed):
            prepare()


@pytest.mark.parametrize("arch, kept", [("gfx1035", False), ("gfx1030", True)])
def test_a_plain_setup_llama_does_not_keep_a_build_without_the_chip(windows, monkeypatch,
                                                                    tmp_path, arch, kept):
    windows(arch)
    monkeypatch.setattr(card_family.sys, "platform", "win32")
    (tmp_path / ".localm-backend").write_text("amd-rocm b1 for=gfx103x", encoding="utf-8")
    (tmp_path / "llama.dll").write_bytes(b"x")
    monkeypatch.setattr(cli, "_refuse_when_net_off", lambda: None)
    monkeypatch.setattr(cli, "_release_build_when_stale", lambda *a: None)
    monkeypatch.setattr(sl, "_ensure_importable", lambda: None)
    monkeypatch.setattr(cli, "_vc_runtime_for_kept_install", lambda *a: None)
    assert cli._keeps_existing_install(tmp_path, "llama.dll", "auto", False, True) is kept
