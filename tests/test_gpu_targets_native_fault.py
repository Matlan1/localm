# SPDX-License-Identifier: AGPL-3.0-or-later
"""A native fault on a card the installed ROCm runtime has no kernels for says
which gfx target is unsupported and the command that installs the right build
(CODER-DOGFOOD-33). Every surface shows the runner's message, so the sentence
is asserted on the real worker-death report."""

import pytest

from localm import diagnostics
from localm.inference.backends.llamacpp import _gpu_targets as gt
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp import _runner as runner_mod
from localm.inference.backends.llamacpp._runner import ModelRunner
from localm.setup_llama import Card


def _runtime_dir(tmp_path, targets):
    d = tmp_path / "rt"
    d.mkdir()
    (d / "ggml-hip.dll").write_bytes(
        b"\x00".join(b"amdgcn--" + t.encode() for t in targets) + b"\x00")
    (d / _loader.lib_filename()).write_bytes(b"")
    return d


class TestRuntimeKernelTargets:
    def test_reads_every_target_in_the_library(self, tmp_path):
        d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031", "gfx90a"])
        assert gt.runtime_kernel_targets(d) == {"gfx1030", "gfx1031", "gfx90a"}

    def test_no_hip_library_is_none(self, tmp_path):
        assert gt.runtime_kernel_targets(tmp_path) is None


class TestUnsupportedGpuDetail:
    def test_names_the_card_and_the_command(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031"])
        monkeypatch.setattr(gt, "_cards", lambda _d: [Card("gfx1201", False)])
        text = gt.unsupported_gpu_detail(d)
        assert "gfx1201" in text
        assert "not supported by the installed runtime" in text
        assert gt.SETUP_COMMAND in text

    def test_a_covered_card_adds_nothing(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1201", "gfx1200"])
        monkeypatch.setattr(gt, "_cards", lambda _d: [Card("gfx1201", False)])
        assert gt.unsupported_gpu_detail(d) == ""

    def test_an_unanswerable_question_adds_nothing(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1030"])
        monkeypatch.setattr(gt, "_cards", lambda _d: [])
        assert gt.unsupported_gpu_detail(d) == ""

        def boom(_d):
            raise RuntimeError("probe failed")
        monkeypatch.setattr(gt, "_cards", boom)
        assert gt.unsupported_gpu_detail(d) == ""


class TestLinuxLibraryTree:
    """A Linux runtime folder holds libggml-hip.so and libamdhip64.so*; the
    card's name is asked of that library through the shared probe."""

    def _tree(self, tmp_path):
        d = tmp_path / "linux-rt"
        d.mkdir()
        (d / "libggml-hip.so").write_bytes(b"gfx1030\x00gfx1031\x00")
        (d / "libamdhip64.so.7").write_bytes(b"")
        return d

    def test_probe_finds_the_so_runtime(self, tmp_path):
        from localm.setup_llama._hip_probe import runtime_in
        d = self._tree(tmp_path)
        assert runtime_in(d) == d / "libamdhip64.so.7"

    def test_missing_target_is_found_without_a_dll(self, tmp_path, monkeypatch):
        import localm.setup_llama as sl
        d = self._tree(tmp_path)
        asked = []

        def fake_gpus(folder):
            asked.append(folder)
            return [sl.Card("gfx1201", False)]
        monkeypatch.setattr(sl, "hip_gpus", fake_gpus)
        text = gt.unsupported_gpu_detail(d)
        assert asked == [d]
        assert "gfx1201" in text
        assert gt.SETUP_COMMAND in text


class TestWorkerDeathReport:
    def _abort_message(self, monkeypatch, runtime):
        monkeypatch.setenv(runner_mod._FAULT_ENV, "abort")
        monkeypatch.setenv("LOCALM_MODE", "log")
        monkeypatch.setenv("LLAMA_CPP_LIB", str(runtime))
        r = ModelRunner()
        r._spawn()
        try:
            with pytest.raises(RuntimeError) as ei:
                list(r.chat_stream(messages=[{"role": "user", "content": "hi"}]))
            return str(ei.value)
        finally:
            r.shutdown(grace=0)

    def test_abort_on_an_unsupported_card_carries_the_fix(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031"])
        monkeypatch.setattr(gt, "_cards", lambda _d: [Card("gfx1201", False)])
        message = self._abort_message(monkeypatch, d)
        assert "Native inference fault" in message
        assert "gfx1201" in message
        assert gt.SETUP_COMMAND in message

    def test_abort_on_a_supported_card_has_no_runtime_advice(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1201"])
        monkeypatch.setattr(gt, "_cards", lambda _d: [Card("gfx1201", False)])
        message = self._abort_message(monkeypatch, d)
        assert "Native inference fault" in message
        assert "setup-llama" not in message


@pytest.mark.parametrize("arch, backend", [("gfx1035", "vulkan"), ("gfx1010", "vulkan"),
                                           ("gfx1201", "amd-rocm")])
def test_the_hint_on_windows_names_a_runtime_that_has_the_chip(tmp_path, monkeypatch, arch, backend):
    d = _runtime_dir(tmp_path, ["gfx1030", "gfx1031"])
    monkeypatch.setattr(gt, "_cards", lambda _d: [Card(arch, False)])
    monkeypatch.setattr(gt.sys, "platform", "win32")
    monkeypatch.setattr(gt, "SETUP_COMMAND", "localm setup-llama --backend amd-rocm --force")
    command = f"localm setup-llama --backend {backend} --force"
    assert command in gt.unsupported_gpu_detail(d)
    assert command in diagnostics.check_gpu_kernels(lambda: d).findings[0].text
