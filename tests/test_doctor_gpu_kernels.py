# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm doctor` checks that the ROCm runtime carries GPU kernels for the cards
in the machine: a runtime built for another card family (after a GPU swap) is a
failure line with the command that installs the right build, and the GPU is not
reported as used for inference."""

import importlib

import pytest

import localm.cli as cli
from localm import diagnostics
from localm.inference.backends.llamacpp import _gpu_targets as gt
from localm.setup_llama import HipLibrariesError

doctor_mod = importlib.import_module("localm.cli.doctor")


@pytest.fixture(autouse=True)
def _no_lib_override(monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)


def _runtime_dir(tmp_path, targets):
    d = tmp_path / "rt"
    d.mkdir()
    (d / "ggml-hip.dll").write_bytes(
        b"\x00".join(b"amdgcn--" + t.encode() for t in targets) + b"\x00")
    return d


def _check(d):
    return diagnostics.check_gpu_kernels(lambda: d)


def test_a_card_the_runtime_has_no_kernels_for_is_a_failure(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031", "gfx1032", "gfx1034"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
    result = _check(d)
    assert result.status == diagnostics.FAIL
    text = result.findings[0].text
    assert "gfx1201" in text and "gfx1030" in text and gt.SETUP_COMMAND in text


def test_a_covered_card_passes_and_is_named(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1200", "gfx1201"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
    result = _check(d)
    assert result.status == diagnostics.OK
    assert "gfx1201" in result.findings[0].text


def test_an_unused_integrated_gpu_without_kernels_is_a_hint_not_a_failure(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1200", "gfx1201"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1036", "gfx1201"])
    result = _check(d)
    assert result.status == diagnostics.OK
    assert "(gfx1201)" in result.findings[0].text
    assert "gfx1036" not in result.findings[0].text
    assert any(h.startswith("gfx1036: no kernels") for h in result.findings[0].hints)


def test_a_second_discrete_card_without_kernels_is_a_failure(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1200", "gfx1201"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201", "gfx1030"])
    result = _check(d)
    assert result.status == diagnostics.FAIL
    assert "(gfx1030)" in result.findings[0].text


def test_an_integrated_gpu_alone_is_the_one_used(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1030"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1036"])
    assert _check(d).status == diagnostics.FAIL


def test_the_crash_sentence_names_only_a_card_in_use(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1030"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1036", "gfx1201"])
    text = gt.unsupported_gpu_detail(d)
    assert "gfx1201" in text and "gfx1036" not in text


def test_cards_that_cannot_be_read_are_a_warning(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1030"])

    def boom(_d):
        raise HipLibrariesError("the GPU check ended with exit code 3")
    monkeypatch.setattr(gt, "_card_archs", boom)
    result = _check(d)
    assert result.status == diagnostics.WARN
    assert "exit code 3" in result.findings[0].text


def test_an_unexpected_probe_error_is_a_warning_not_a_crash(tmp_path, monkeypatch):
    d = _runtime_dir(tmp_path, ["gfx1030"])

    def boom(_d):
        raise RuntimeError("no HIP folder list")
    monkeypatch.setattr(gt, "_card_archs", boom)
    result = _check(d)
    assert result.status == diagnostics.WARN
    assert "RuntimeError: no HIP folder list" in result.findings[0].text


def test_nothing_to_say_without_a_hip_library_or_a_card(tmp_path, monkeypatch):
    assert _check(tmp_path) is None
    assert diagnostics.check_gpu_kernels(lambda: None) is None
    d = _runtime_dir(tmp_path, ["gfx1030"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: [])
    assert _check(d) is None


def test_doctor_fails_and_does_not_call_the_gpu_used(cli_runner, monkeypatch, tmp_path):
    d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031"])
    monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
    for name in dir(doctor_mod):
        if name.startswith("_check_") and name not in ("_check_gpu_kernels",
                                                       "_check_gpu_verdict"):
            monkeypatch.setattr(doctor_mod, name, lambda *a, **k: None)
    monkeypatch.setattr(doctor_mod, "_check_llama_lib", lambda *a, **k: True)
    monkeypatch.setattr(doctor_mod, "_check_gpu_driver", lambda *a, **k: True)
    monkeypatch.setattr(doctor_mod, "_check_vram_torch", lambda *a, **k: False)
    monkeypatch.setattr(doctor_mod, "_check_packages", lambda *a, **k: {})
    monkeypatch.setattr(doctor_mod, "_probe_gpu_devices",
                        lambda: {"loaded": True, "devices": [["ROCm0", 1]]})
    monkeypatch.setattr(cli, "find_binary_dir", lambda: d)
    result = cli_runner.invoke(cli.doctor, [])
    out = " ".join(result.output.split())
    assert result.exit_code == 1, result.output
    assert "no GPU kernels for your GPU (gfx1201)" in out
    assert "GPU: not used for GGUF models" in out
    assert "used for inference" not in out
