# SPDX-License-Identifier: AGPL-3.0-or-later
"""A GGUF whose NVFP4 or FP8 weights have no ``<weight>.scale`` tensor is loaded
from a repaired copy that holds a scalar F32 scale of 1.0 for each, and the
original file is never changed."""

from __future__ import annotations

import hashlib
import os
import struct
import threading

import pytest

from localm.inference.backends.base import ModelFileNeedsReconversionError, ModelLoadCancelled
from localm.inference.backends.gguf import GgufBackend
from localm.model_manager import gguf_scale_repair as repair
from localm.model_manager.gguf import _gguf_header_layout

_NVFP4, _F8, _F32, _Q4 = 40, 43, 0, 2


def _pad(n: int, align: int) -> int:
    return n + (-n % align)


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _build(path, tensors, align=32, extra_alignment_key=False, pad_last=True):
    """Write a GGUF v3 file; *tensors* is a list of (name, type, nbytes). Returns
    {name: data bytes}."""
    kvs = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    count = 1
    if extra_alignment_key:
        kvs += _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", align)
        count += 1
    infos, data, blobs, off = b"", b"", {}, 0
    for i, (name, ttype, nbytes) in enumerate(tensors):
        blob = bytes((i * 7 + j) % 251 for j in range(nbytes))
        blobs[name] = blob
        infos += (_s(name) + struct.pack("<I", 1) + struct.pack("<Q", nbytes)
                  + struct.pack("<I", ttype) + struct.pack("<Q", off))
        padded = _pad(nbytes, align)
        last = i == len(tensors) - 1
        data += blob + (b"" if last and not pad_last else b"\x00" * (padded - nbytes))
        off += padded
    head = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), count)
            + kvs + infos)
    head += b"\x00" * (-len(head) % align)
    path.write_bytes(head + data)
    return blobs


def _read_infos(path):
    """{name: (type, offset)} and the data start of the GGUF at *path*."""
    with open(path, "rb") as f:
        layout = _gguf_header_layout(f)
        f.seek(layout.kv_end)
        infos = {}
        for _ in layout.tensor_names:
            (n,) = struct.unpack("<Q", f.read(8))
            name = f.read(n).decode()
            (nd,) = struct.unpack("<I", f.read(4))
            f.seek(8 * nd, 1)
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos[name] = (ttype, off)
    return infos, layout.info_end + (-layout.info_end % layout.alignment), layout


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


_TENSORS = [
    ("token_embd.weight", _Q4, 100),
    ("blk.0.ffn_down.weight", _NVFP4, 70),
    ("blk.0.ffn_up.weight", _NVFP4, 33),
    ("blk.0.ffn_up.scale", _F32, 4),
    ("blk.1.attn_q.weight", _F8, 50),
    ("output.weight", _Q4, 20),
]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path / "home")
    return tmp_path / "home"


def test_only_weights_that_need_a_scale_and_lack_one_are_listed(tmp_path):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    assert repair.weights_missing_scale(src) == ["blk.0.ffn_down.weight", "blk.1.attn_q.weight"]


@pytest.mark.parametrize("align,declared,pad_last", [
    (32, False, True), (64, True, True), (4096, True, True), (64, True, False)])
def test_the_repaired_copy_keeps_every_tensor_and_adds_unit_scales(
        tmp_path, align, declared, pad_last):
    src = tmp_path / "m.gguf"
    blobs = _build(src, _TENSORS, align=align, extra_alignment_key=declared,
                   pad_last=pad_last)
    dst = tmp_path / "fixed.gguf"
    before = _sha(src)

    added = repair.write_scale_repaired_gguf(src, dst)

    assert added == 2 and _sha(src) == before
    infos, data_start, layout = _read_infos(dst)
    assert layout.alignment == align and layout.kv_count == (2 if declared else 1)
    assert list(infos)[:len(_TENSORS)] == [t[0] for t in _TENSORS]
    raw = dst.read_bytes()
    for name, blob in blobs.items():
        ttype, off = infos[name]
        assert raw[data_start + off:data_start + off + len(blob)] == blob
    for weight in ("blk.0.ffn_down.weight", "blk.1.attn_q.weight"):
        ttype, off = infos[repair.scale_tensor_name(weight)]
        assert ttype == _F32 and off % align == 0
        assert struct.unpack("<f", raw[data_start + off:data_start + off + 4]) == (1.0,)
    assert len(raw) == data_start + max(o for _, o in infos.values()) + _pad(4, align)


def test_an_existing_scale_is_never_replaced(tmp_path):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    dst = tmp_path / "fixed.gguf"
    repair.write_scale_repaired_gguf(src, dst)
    infos, _, _ = _read_infos(dst)
    assert "blk.0.ffn_up.scale" in infos
    assert list(infos).count("blk.0.ffn_up.scale") == 1


@pytest.mark.parametrize("tensors", [
    [("a.weight", _Q4, 10)],
    [("a.weight", _NVFP4, 10), ("a.scale", _F32, 4)],
])
def test_a_file_with_nothing_to_repair_is_refused(tmp_path, tensors):
    src = tmp_path / "m.gguf"
    _build(src, tensors)
    with pytest.raises(repair.ScaleRepairImpossible, match="no weight that lacks"):
        repair.write_scale_repaired_gguf(src, tmp_path / "out.gguf")


def test_a_truncated_or_unreadable_file_is_refused(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf at all")
    with pytest.raises(repair.ScaleRepairImpossible, match="not a readable GGUF"):
        repair.weights_missing_scale(bad)
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    src.write_bytes(src.read_bytes()[:60])
    with pytest.raises(repair.ScaleRepairImpossible):
        repair.weights_missing_scale(src)


def test_a_source_shorter_than_its_header_says_is_refused(tmp_path):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    infos, data_start, _ = _read_infos(src)
    src.write_bytes(src.read_bytes()[:data_start - 8])
    with pytest.raises(repair.ScaleRepairImpossible, match="truncated"):
        repair.write_scale_repaired_gguf(src, tmp_path / "out.gguf")


def test_cancelling_stops_the_copy(tmp_path):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    with pytest.raises(repair.ScaleRepairCancelled):
        repair.write_scale_repaired_gguf(src, tmp_path / "out.gguf", lambda: True)


def test_the_copy_is_written_once_and_found_again(tmp_path, home):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    lines = []
    first = repair.ensure_repaired_copy(src, announce=lines.append)
    assert first.created and first.scales == 2 and first.path.is_file()
    assert first.path.parent == home / "cache" / repair.REPAIR_DIR_NAME
    assert len(lines) == 1 and "2 weights" in lines[0]
    assert not list(first.path.parent.glob("*.tmp"))
    again = repair.ensure_repaired_copy(src, announce=lines.append)
    assert not again.created and again.path == first.path and again.scales == 2
    assert len(lines) == 1
    assert repair.existing_repaired_copy(src).path == first.path


def test_a_changed_source_gets_a_new_copy(tmp_path, home):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    first = repair.ensure_repaired_copy(src)
    _build(src, _TENSORS + [("blk.2.ffn_up.weight", _NVFP4, 40)])
    os.utime(src, ns=(1, 1))
    assert repair.existing_repaired_copy(src) is None
    second = repair.ensure_repaired_copy(src)
    assert second.created and second.scales == 3 and second.path == first.path


def test_no_space_refuses_without_writing(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    monkeypatch.setattr(repair.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": 1024})())
    with pytest.raises(repair.ScaleRepairImpossible, match="MiB is free"):
        repair.ensure_repaired_copy(src)
    assert not list((home / "cache" / repair.REPAIR_DIR_NAME).glob("*.gguf"))


def test_a_split_model_is_refused(tmp_path, home):
    src = tmp_path / "m-00001-of-00002.gguf"
    _build(src, _TENSORS)
    with pytest.raises(repair.ScaleRepairImpossible, match="split model"):
        repair.ensure_repaired_copy(src)


def test_cancelling_leaves_no_partial_copy(tmp_path, home):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    event = threading.Event()
    event.set()
    with pytest.raises(repair.ScaleRepairCancelled):
        repair.ensure_repaired_copy(src, cancel=event)
    out = home / "cache" / repair.REPAIR_DIR_NAME
    assert not list(out.glob("*.tmp")) and not list(out.glob("*.gguf"))
    assert repair.existing_repaired_copy(src) is None


def test_removing_a_copy_and_pruning_orphans(tmp_path, home):
    keep, gone = tmp_path / "keep.gguf", tmp_path / "gone.gguf"
    _build(keep, _TENSORS)
    _build(gone, _TENSORS)
    kept = repair.ensure_repaired_copy(keep)
    orphan = repair.ensure_repaired_copy(gone)
    repair.remove_repaired_copy(keep)
    assert not kept.path.exists() and orphan.path.exists()
    gone.unlink()
    again = tmp_path / "other.gguf"
    _build(again, _TENSORS)
    repair.ensure_repaired_copy(again)
    assert not orphan.path.exists()


def test_removing_a_model_removes_its_repaired_copy(tmp_path, home, monkeypatch):
    from localm.model_manager import registry
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    copy = repair.ensure_repaired_copy(src)
    monkeypatch.setattr(registry._mm, "load_registry", lambda: {"m": {"path": str(src)}})
    monkeypatch.setattr(registry._mm, "update_registry", lambda fn: None)
    monkeypatch.setattr(registry, "_entry_path", lambda e: e["path"])
    monkeypatch.setattr(registry, "find_aliases_by_path", lambda p, r: [])
    monkeypatch.setattr(registry, "_removal_refused", lambda p: None)
    monkeypatch.setattr(registry, "is_owned_model_path", lambda p: True)
    monkeypatch.setattr(registry, "resolve_deletion_target", lambda p: p)
    assert registry.remove_model("m") is True
    assert not src.exists() and not copy.path.exists()


_MISSING = ("Failed to load model: m.gguf\nllama_model_load: error loading model: tensor "
            "'blk.0.ffn_down.weight' of type nvfp4 requires a weight scale, but "
            "'blk.0.ffn_down.scale' is missing; re-convert the model")


def _backend(tmp_path, monkeypatch, model, loads):
    backend = GgufBackend(str(model))
    monkeypatch.setattr(backend, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(backend, "_check_vram", lambda: None)

    def _load():
        loads.append(backend._load_path)
        if backend._load_path == backend.model_path:
            raise RuntimeError(_MISSING)
    monkeypatch.setattr(backend, "_load_native", _load)
    return backend


def test_a_refused_file_is_loaded_from_its_repaired_copy(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    loads = []
    backend = _backend(tmp_path, monkeypatch, src, loads)
    backend.load()
    copy = repair.existing_repaired_copy(src).path
    assert loads == [backend.model_path, str(copy)]
    loads.clear()
    _backend(tmp_path, monkeypatch, src, loads).load()
    assert loads == [str(copy)]


def test_an_unrepairable_refusal_says_why(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    monkeypatch.setattr(repair.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": 1024})())
    backend = _backend(tmp_path, monkeypatch, src, [])
    with pytest.raises(ModelFileNeedsReconversionError) as caught:
        backend.load()
    text = str(caught.value)
    assert "localm tried to repair it, but a repaired copy of m.gguf needs" in text
    assert "cannot repair this" not in text and "re-converted" in text


def test_a_copy_llama_cpp_still_refuses_is_reported_as_such(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    backend = GgufBackend(str(src))
    monkeypatch.setattr(backend, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(backend, "_check_vram", lambda: None)
    loads = []

    def _load():
        loads.append(backend._load_path)
        raise RuntimeError(_MISSING)
    monkeypatch.setattr(backend, "_load_native", _load)
    with pytest.raises(ModelFileNeedsReconversionError) as caught:
        backend.load()
    assert len(loads) == 2 and loads[0] != loads[1]
    assert "llama.cpp still refuses that copy" in str(caught.value)


def test_a_tensor_type_that_takes_no_scale_is_not_repaired(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    backend = GgufBackend(str(src))
    monkeypatch.setattr(backend, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(backend, "_check_vram", lambda: None)
    loads = []

    def _load():
        loads.append(backend._load_path)
        raise RuntimeError("tensor 'token_embd.weight' takes no weight scale, so type "
                           "nvfp4 is not supported; re-convert the model")
    monkeypatch.setattr(backend, "_load_native", _load)
    with pytest.raises(ModelFileNeedsReconversionError) as caught:
        backend.load()
    assert loads == [backend.model_path]
    assert "localm cannot repair this" in str(caught.value)
    assert repair.existing_repaired_copy(src) is None


def test_a_load_that_fails_otherwise_is_not_repaired(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    backend = GgufBackend(str(src))
    monkeypatch.setattr(backend, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(backend, "_check_vram", lambda: None)
    monkeypatch.setattr(backend, "_load_native",
                        lambda: (_ for _ in ()).throw(RuntimeError("out of memory")))
    with pytest.raises(RuntimeError, match="out of memory"):
        backend.load()
    assert repair.existing_repaired_copy(src) is None


def test_superseding_a_load_during_the_copy_cancels_it(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    backend = _backend(tmp_path, monkeypatch, src, [])
    event = threading.Event()
    event.set()
    backend.set_load_cancel(event)
    with pytest.raises(ModelLoadCancelled):
        backend.load()
