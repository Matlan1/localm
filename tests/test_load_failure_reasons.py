# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load that fails names its reason: a damaged file, a missing or broken runtime,
too little memory or a crash."""

from __future__ import annotations

import struct

import pytest

from localm.inference import load_notices
from localm.inference.backends import gguf as gguf_backend
from localm.inference.backends.base import (ModelFileDamagedError, NotEnoughMemoryError,
                                            RuntimeBrokenError, RuntimeCrashError,
                                            RuntimeMissingError)
from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._runner import NativeLoadCrashError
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
    assert type(err) is RuntimeError
    assert "runtime" not in str(err).lower() and "setup-llama" not in str(err)


def test_a_load_that_timed_out_is_not_blamed_on_the_runtime():
    err = gguf_backend._load_failure_error(
        RuntimeError("Model load timed out after 600s - the worker process may be hung."))
    assert type(err) is RuntimeError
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
