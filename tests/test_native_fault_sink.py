# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model worker's native output lines that name a GPU memory or device fault
are kept beside its crash trace, and the parent reads them on a death."""

from localm import debuglog


def test_native_lines_naming_a_gpu_fault_reach_the_sink(tmp_path, monkeypatch):
    sink = tmp_path / "trace.gpu-faults"
    monkeypatch.setattr(debuglog, "_native_fault_sink", None)
    debuglog.set_native_fault_sink(str(sink))
    try:
        debuglog.note_native_line("llama_context: n_ctx = 8192")
        debuglog.note_native_line("ggml_cuda: hipErrorOutOfMemory: out of memory")
        debuglog.note_native_line("VK_ERROR_DEVICE_LOST while submitting")
    finally:
        debuglog.set_native_fault_sink(None)
    assert sink.read_text(encoding="utf-8").splitlines() == [
        "ggml_cuda: hipErrorOutOfMemory: out of memory", "VK_ERROR_DEVICE_LOST while submitting"]


def test_a_line_is_kept_before_it_is_grouped(tmp_path, monkeypatch, capfd):
    """The last lines before a crash are still being grouped when it comes."""
    import os
    import time
    from types import SimpleNamespace
    sink, counter = tmp_path / "trace.gpu-faults", SimpleNamespace(value=0)
    monkeypatch.setattr(debuglog, "_native_fault_sink", str(sink))
    monkeypatch.setattr(debuglog, "_gpu_memory_counter", counter)
    with debuglog.dedup_native_stderr():
        os.write(2, b"ggml_vulkan: ErrorOutOfDeviceMemory\nvk::Queue::submit: ErrorDeviceLost\n")
        for _ in range(200):
            if sink.exists() and "ErrorDeviceLost" in sink.read_text(encoding="utf-8"):
                break
            time.sleep(0.02)
        assert len(sink.read_text(encoding="utf-8").splitlines()) == 2
        assert counter.value == 1
    assert len(sink.read_text(encoding="utf-8").splitlines()) == 2


def test_what_a_model_or_a_person_wrote_is_neither_kept_nor_counted(tmp_path, monkeypatch, capfd):
    import os
    from types import SimpleNamespace
    from localm import _log_digest
    sink, counter = tmp_path / "trace.gpu-faults", SimpleNamespace(value=0)
    monkeypatch.setattr(debuglog, "_native_fault_sink", str(sink))
    monkeypatch.setattr(debuglog, "_gpu_memory_counter", counter)
    written = [
        "Grammar still awaiting trigger after token 12 (` out of memory`)",
        "Grammar triggered on regex: 'my card is out of memory'",
        f"{_log_digest.CONTENT_LINE_PREFIX} the driver says ErrorOutOfDeviceMemory"]
    with debuglog.dedup_native_stderr():
        os.write(2, ("\n".join(written) + "\n").encode("utf-8"))
    assert counter.value == 0
    assert not sink.exists()


def test_the_parent_reads_the_fault_lines_and_removes_them(tmp_path):
    from localm.inference.backends.llamacpp._runner import ModelRunner
    trace = tmp_path / "gguf-worker.trace"
    (tmp_path / "gguf-worker.trace.gpu-faults").write_text("device lost\n", encoding="utf-8")
    r = ModelRunner()
    r._crash_trace_path = trace
    assert r._native_fault_lines() == "device lost"
    r._discard_native_crash_trace()
    assert not (tmp_path / "gguf-worker.trace.gpu-faults").exists()
