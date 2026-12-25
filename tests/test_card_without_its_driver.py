# SPDX-License-Identifier: AGPL-3.0-or-later
"""A graphics card Windows has no driver for is named where localm would otherwise say that
there is no card, or send the person to a build it cannot use."""

from __future__ import annotations

import importlib

import click
import pytest

from localm import bugreport, hwdetect
from localm import setup_llama as sl
from localm.hwdetect import Detection
from localm.media import managed_comfy_fresh
from localm.media.sdcpp import runtime as sdcpp
from localm.plugins.builtin.exllama import backend as exllama
from localm.setup_llama import assets
from tests.conftest import make_console_wide_and_plain

doctor = importlib.import_module("localm.cli.doctor")


@pytest.fixture
def bare(monkeypatch):
    """A Windows x64 PC whose only card, by *maker*, has no driver."""
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")

    def set_(maker, **kw):
        det = Detection(driverless=[maker], **kw)
        monkeypatch.setattr(hwdetect, "detect", lambda *a: det)
        return det, hwdetect.driver_missing(det)
    return set_


def test_setup_llama_for_amd_does_not_say_that_an_amd_card_is_needed(bare, monkeypatch):
    _det, said = bare("amd")
    monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
    with pytest.raises(click.ClickException) as e:
        assets._resolve_amd_rocm_asset()
    assert e.value.message == said


def test_the_cuda_question_does_not_call_the_pc_an_intel_one(bare, monkeypatch, capsys):
    det, said = bare("nvidia", vendors=["intel"], gpu_labels=["Intel UHD Graphics 770"])
    make_console_wide_and_plain(monkeypatch)
    monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
    sl._cuda_setup_dialogue(sl.NvidiaInfo(present=False), assume_yes=True, det=det)
    out = " ".join(capsys.readouterr().out.split())
    assert said in out and "looks like" not in out


def test_comfyui_says_why_it_runs_on_the_processor(bare):
    det, said = bare("nvidia")
    spec = managed_comfy_fresh.comfy_torch_spec(det)
    assert spec.variant == "cpu" and spec.note == f"{said} Until then ComfyUI runs on the processor."
    assert "no GPU detected" in managed_comfy_fresh.comfy_torch_spec(Detection()).note


def test_the_picture_engine_says_it_too(bare, monkeypatch):
    det, said = bare("amd")
    monkeypatch.setattr(sdcpp, "platform_key", lambda: "win-x64")
    assert sdcpp.route(det) == sdcpp.Route("cpu", said)
    assert sdcpp.route(Detection()) == sdcpp.Route("cpu", "")


def test_a_model_for_nvidia_names_the_driver(bare):
    _det, said = bare("nvidia")
    assert exllama._gpu_refusal("exl2") == said
    bare("amd")
    assert "this machine has no GPU" in exllama._gpu_refusal("exl2")


def test_a_report_has_the_makers(bare):
    bare("nvidia", driver_restart=True)
    diag = bugreport.collect_diagnostics({})
    assert diag["gpu_without_driver"] == ["nvidia", "restart needed"] and diag["gpu_vendors"] == []


@pytest.mark.parametrize("driverless, hint", [(["nvidia"], False), ([], True)])
def test_diagnostics_do_not_offer_vulkan_for_it(monkeypatch, capsys, driverless, hint):
    make_console_wide_and_plain(monkeypatch)
    monkeypatch.setattr(hwdetect, "detect", lambda *a: Detection(driverless=driverless))
    monkeypatch.setattr(doctor, "_probe_gpu_devices", lambda: {"loaded": True, "devices": []})
    monkeypatch.setattr(doctor, "_provisioned_backend_name", lambda find: "cpu")
    assert doctor._check_gpu_verdict(lambda: None, True, False) is False
    assert ("--backend vulkan" in " ".join(capsys.readouterr().out.split())) is hint
