# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load that fails names its reason: a damaged file, a missing or broken runtime,
too little memory or a crash."""

from __future__ import annotations

import struct

import pytest

from localm.inference import load_notices
from localm.inference.backends import gguf as gguf_backend
from localm.inference.backends.base import (LoadFailedError, ModelFileDamagedError,
                                            ModelRefusedError, NotEnoughMemoryError,
                                            RuntimeBrokenError, RuntimeCrashError,
                                            RuntimeMissingError)
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._runner import (NativeLoadCrashError,
                                                     UnexpectedLoadError)
from localm.model_manager.gguf import gguf_damaged_reason
from tests.test_gguf_architecture_roles import _gguf

_HEADER = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)

DAMAGED = {
    "empty": b"",
    "not-gguf": b"<!DOCTYPE html><html>Not found</html>",
    "version-zero": b"GGUF" + bytes(20),
    "cut-counts": b"GGUF" + struct.pack("<I", 3) + bytes(4),
    "cut-key": _HEADER + struct.pack("<Q", 40) + b"general",
    "cut-value": _HEADER + struct.pack("<Q", 1) + b"k" + struct.pack("<IQ", 8, 500),
    "huge-count": b"GGUF" + struct.pack("<IQQ", 3, 2**60, 2**60) + bytes(16),
}


@pytest.mark.parametrize("name", DAMAGED)
def test_a_damaged_file_is_refused_before_the_runtime_is_touched(tmp_path, monkeypatch, name):
    path = tmp_path / "broken.gguf"
    path.write_bytes(DAMAGED[name])
    backend = gguf_backend.GgufBackend(str(path))
    reached = []
    monkeypatch.setattr(backend, "_load_native_repairing_scales", lambda: reached.append(1))
    with pytest.raises(ModelFileDamagedError) as caught:
        backend.load()
    assert reached == []
    assert caught.value.notice_code == "damaged"
    assert caught.value.notice_detail == gguf_damaged_reason(path) != None  # noqa: E711


@pytest.mark.parametrize("content", [
    # An unknown value type and a key that is not UTF-8 are the runtime's to judge.
    _HEADER + struct.pack("<Q", 1) + b"k" + struct.pack("<I", 99) + bytes(8),
    _HEADER + struct.pack("<Q", 1) + b"\xff" + struct.pack("<II", 4, 7),
])
def test_a_header_only_the_runtime_can_judge_is_not_called_damaged(tmp_path, content):
    path = tmp_path / "odd.gguf"
    path.write_bytes(content)
    assert gguf_damaged_reason(path) is None


@pytest.mark.parametrize("version", [1, 4, 0x03000000])
def test_a_version_the_header_walk_does_not_read_is_not_called_damaged(tmp_path, version):
    path = tmp_path / "old.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", version) + bytes(3))
    assert gguf_damaged_reason(path) is None


@pytest.mark.parametrize("raised", [
    RuntimeError("the native llama runtime has an incompatible struct layout (ABI mismatch)"),
    UnexpectedLoadError("AttributeError: function 'llama_model_load_from_file' not found"),
    UnexpectedLoadError("AttributeError: /x/libllama.so: undefined symbol: llama_init"),
])
def test_a_runtime_that_cannot_be_used_offers_a_repair(raised):
    assert type(gguf_backend._load_failure_error(raised)) is RuntimeBrokenError


def test_an_error_in_localm_is_not_blamed_on_the_runtime():
    raised = UnexpectedLoadError("AttributeError: 'NoneType' object has no attribute 'x'")
    assert type(gguf_backend._load_failure_error(raised)) is LoadFailedError


def test_the_visual_cpp_instruction_reaches_the_notice_of_any_load():
    load_notices.reset()
    try:
        err = RuntimeError(f"Failed to load {_loader.lib_filename()} from x: missing\n"
                           "Windows does not have the Microsoft Visual C++ runtime this build "
                           "needs.")
        notice = load_notices.record("m", err, fingerprint="f")
        assert notice.code == "runtime_broken" and "Visual C++" in notice.detail
    finally:
        load_notices.reset()


@pytest.mark.parametrize("draft, code", [(False, "needs_conversion"), (True, "refused")])
def test_a_file_to_convert_offers_the_conversion_only_for_the_model_itself(
        tmp_path, monkeypatch, draft, code):
    from localm.model_manager import gguf_repack
    model = _gguf(tmp_path / "m.gguf", "llama")
    other = _gguf(tmp_path / "d.gguf", "llama")
    kwargs = {"spec_source": "draft", "spec_draft_model": str(other)} if draft else {}
    backend = gguf_backend.GgufBackend(str(model), **kwargs)
    target = str(other) if draft else backend.model_path
    monkeypatch.setattr(gguf_repack, "needs_conversion", lambda p: str(p) == target)
    with pytest.raises(ModelRefusedError) as caught:
        backend.preflight()
    assert caught.value.notice_code == code


def test_a_whole_header_is_not_damaged(tmp_path):
    assert gguf_damaged_reason(_gguf(tmp_path / "ok.gguf", "llama")) is None


def _runtime_error(monkeypatch, tmp_path):
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: tmp_path)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    with pytest.raises(RuntimeError) as caught:
        _loader.load_lib()
    return caught.value


def test_a_missing_runtime_is_named_once_with_one_command(monkeypatch, tmp_path):
    err = gguf_backend._load_failure_error(_runtime_error(monkeypatch, tmp_path))
    assert isinstance(err, RuntimeMissingError)
    text = str(err)
    assert text.count("setup-llama") == 1
    assert "not installed" in text
    for developer_advice in ("--from", "LLAMA_CPP_LIB", "provision"):
        assert developer_advice not in text
    assert load_notices.classify(err) == ("runtime_missing", None)


def test_an_embedder_runtime_error_is_classified_by_its_text(monkeypatch, tmp_path):
    assert load_notices.classify(_runtime_error(monkeypatch, tmp_path))[0] == "runtime_missing"


@pytest.mark.parametrize("raised, hint, error", [
    (RuntimeError(f"Failed to load {_loader.lib_filename()} from x: nope"), "", RuntimeBrokenError),
    (RuntimeError("Failed to create llama context"), "", NotEnoughMemoryError),
    (RuntimeError("Failed to load model: m.gguf"), " This load needs 9 GB.", NotEnoughMemoryError),
    (RuntimeError("Failed to load model: m.gguf\nunable to allocate Vulkan0 buffer"), "",
     NotEnoughMemoryError),
    (NativeLoadCrashError("the process crashed", phase="weights"), "", RuntimeCrashError),
])
def test_each_load_failure_has_its_reason(raised, hint, error):
    assert type(gguf_backend._load_failure_error(raised, hint)) is error


def test_a_model_llama_cpp_refused_is_not_blamed_on_the_runtime():
    err = gguf_backend._load_failure_error(RuntimeError("Failed to load model: m.gguf"))
    assert type(err) is LoadFailedError
    assert "runtime" not in str(err).lower() and "setup-llama" not in str(err)


def test_a_load_that_timed_out_is_not_blamed_on_the_runtime():
    err = gguf_backend._load_failure_error(
        RuntimeError("Model load timed out after 600s - the worker process may be hung."))
    assert type(err) is LoadFailedError
    assert "setup-llama" not in str(err) and "runtime failed" not in str(err)


def test_the_notice_keeps_the_code_and_the_finding():
    load_notices.reset()
    try:
        notice = load_notices.record(
            "m", ModelFileDamagedError("long text", detail="the finding"), fingerprint="f")
        assert (notice.code, notice.detail, notice.momentary) == ("damaged", "the finding", False)
        assert notice.as_dict()["detail"] == "the finding"
    finally:
        load_notices.reset()
