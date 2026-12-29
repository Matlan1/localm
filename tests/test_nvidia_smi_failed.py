# SPDX-License-Identifier: AGPL-3.0-or-later
"""An nvidia-smi that ends with an error and lists no GPU is said to have failed, and its error
sentence is taken for no card name or compute capability. A stand-in program is run for real."""
from __future__ import annotations

import os
import sys

import pytest

from localm import setup_llama
from localm.setup_llama import cuda

SAID = "Failed to initialize NVML: Driver/library version mismatch"


def _stand_in(tmp_path, monkeypatch, code, rows=""):
    script = tmp_path / "smi.py"
    script.write_text(
        "import sys\n"
        f"rows = {rows!r}\n"
        "asked = ' '.join(sys.argv[1:])\n"
        f"print(rows if rows and 'index,name' in asked else {SAID!r})\n"
        f"sys.exit({code})\n", encoding="utf-8")
    if os.name == "nt":
        exe = tmp_path / "nvidia-smi.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        exe = tmp_path / "nvidia-smi"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        exe.chmod(0o755)
    monkeypatch.setattr("localm.sysprog.find", lambda name: str(exe) if name == "nvidia-smi" else None)


@pytest.mark.parametrize("code", [18, 9])
def test_a_failed_nvidia_smi_names_no_card(tmp_path, monkeypatch, code):
    _stand_in(tmp_path, monkeypatch, code)

    info = cuda.nvidia_preflight()

    assert (info.present, info.failed) == (True, SAID)
    assert (info.gpu_name, info.compute_capability, info.capabilities, info.gpus) == ("", "", [], [])


def test_an_exit_code_beside_readable_rows_changes_nothing(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch, 14, rows="0, NVIDIA GeForce RTX 3090, 24576, 20000")

    info = cuda.nvidia_preflight()

    assert info.failed == ""
    assert [g["name"] for g in info.gpus] == ["NVIDIA GeForce RTX 3090"]


@pytest.mark.parametrize("assume_yes, answer, expected", [
    (False, False, ("vulkan", False, f"nvidia-smi is installed but failed: {SAID}")),
    (False, True, ("cuda", True, None)),
    (True, None, ("cuda", True, None)),
])
def test_setup_says_so_and_does_not_offer_cuda_as_the_default(
        tmp_path, monkeypatch, capsys, assume_yes, answer, expected):
    _stand_in(tmp_path, monkeypatch, 18)
    asked = []
    monkeypatch.setattr(setup_llama, "_flush_stdin", lambda: None)
    monkeypatch.setattr(setup_llama, "_confirm",
                        lambda text, default=True: asked.append(default) or answer)
    monkeypatch.setattr(cuda, "_old_glibc", lambda: "")

    assert cuda._cuda_setup_dialogue(cuda.nvidia_preflight(), assume_yes) == expected

    out = " ".join(capsys.readouterr().out.split())
    assert f"nvidia-smi is installed but failed: {SAID}" in out
    assert "OK NVIDIA GPU" not in out
    assert asked == ([] if assume_yes else [False])


def test_the_container_check_says_it_beside_a_failed_load(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch, 18)
    monkeypatch.setattr(cuda, "staged_cuda_line", lambda target: "cuda-12")
    monkeypatch.setattr(setup_llama, "_native_gpu_loads_ok", lambda: (False, "no device"))

    ok, lines = cuda.check_staged_cuda_runtime(tmp_path)

    assert ok is False
    assert lines == ["the cuda-12 runtime did not load for NVIDIA GPU: no device",
                     f"nvidia-smi is installed but failed: {SAID}"]


def test_a_bug_report_records_the_failure(tmp_path, monkeypatch):
    from localm.bugreport import assembly, diagnostics
    _stand_in(tmp_path, monkeypatch, 18)

    diag = diagnostics.collect_diagnostics({"backend": "cuda"})

    assert diag["nvidia_smi_failed"] == SAID
    assert diag["nvidia_gpu"] == diagnostics._NOT_DETECTED
    assert f"- nvidia-smi failed with: {SAID}" in assembly._environment_lines(diag)


def test_a_card_whose_memory_cannot_be_read_is_still_a_listed_card(tmp_path, monkeypatch):
    _stand_in(tmp_path, monkeypatch, 14, rows="0, NVIDIA GeForce RTX 3090, [N/A], [N/A]")

    assert cuda.nvidia_preflight().failed == ""
