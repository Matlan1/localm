# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model worker's native output lines that name a GPU memory or device fault
are kept beside its crash trace, and the parent reads them on a death."""

from localm import debuglog


def test_native_lines_naming_a_gpu_fault_reach_the_sink(tmp_path, monkeypatch):
    sink = tmp_path / "trace.gpu-faults"
    monkeypatch.setattr(debuglog, "_native_fault_sink", None)
    debuglog.set_native_fault_sink(str(sink))
    try:
        debuglog.record_native_line("llama_context: n_ctx = 8192")
        debuglog.record_native_line("ggml_cuda: hipErrorOutOfMemory: out of memory")
        debuglog.record_native_line("VK_ERROR_DEVICE_LOST while submitting")
    finally:
        debuglog.set_native_fault_sink(None)
    assert sink.read_text(encoding="utf-8").splitlines() == [
        "ggml_cuda: hipErrorOutOfMemory: out of memory", "VK_ERROR_DEVICE_LOST while submitting"]


def test_the_parent_reads_the_fault_lines_and_removes_them(tmp_path):
    from localm.inference.backends.llamacpp._runner import ModelRunner
    trace = tmp_path / "gguf-worker.trace"
    (tmp_path / "gguf-worker.trace.gpu-faults").write_text("device lost\n", encoding="utf-8")
    r = ModelRunner()
    r._crash_trace_path = trace
    assert r._native_fault_lines() == "device lost"
    r._discard_native_crash_trace()
    assert not (tmp_path / "gguf-worker.trace.gpu-faults").exists()
