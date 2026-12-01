# SPDX-License-Identifier: AGPL-3.0-or-later
"""A native fault on a card the installed ROCm runtime has no kernels for says
which gfx target is unsupported and the command that installs the right build
(CODER-DOGFOOD-33). Every surface shows the runner's message, so the sentence
is asserted on the real worker-death report."""

import pytest

from localm.inference.backends.llamacpp import _gpu_targets as gt
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp import _runner as runner_mod
from localm.inference.backends.llamacpp._runner import ModelRunner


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
        monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
        text = gt.unsupported_gpu_detail(d)
        assert "gfx1201" in text
        assert "not supported by the installed runtime" in text
        assert "localm setup-llama --backend amd-rocm --force" in text

    def test_a_covered_card_adds_nothing(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1201", "gfx1200"])
        monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
        assert gt.unsupported_gpu_detail(d) == ""

    def test_an_unanswerable_question_adds_nothing(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1030"])
        monkeypatch.setattr(gt, "_card_archs", lambda _d: [])
        assert gt.unsupported_gpu_detail(d) == ""

        def boom(_d):
            raise RuntimeError("probe failed")
        monkeypatch.setattr(gt, "_card_archs", boom)
        assert gt.unsupported_gpu_detail(d) == ""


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
        monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
        message = self._abort_message(monkeypatch, d)
        assert "Native inference fault" in message
        assert "gfx1201" in message
        assert "localm setup-llama --backend amd-rocm --force" in message

    def test_abort_on_a_supported_card_has_no_runtime_advice(self, tmp_path, monkeypatch):
        d = _runtime_dir(tmp_path, ["gfx1201"])
        monkeypatch.setattr(gt, "_card_archs", lambda _d: ["gfx1201"])
        message = self._abort_message(monkeypatch, d)
        assert "Native inference fault" in message
        assert "setup-llama" not in message
