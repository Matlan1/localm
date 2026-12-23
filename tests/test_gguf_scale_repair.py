# SPDX-License-Identifier: AGPL-3.0-or-later
"""A GGUF whose NVFP4 or FP8 weights have no ``<weight>.scale`` tensor is loaded
from a repaired copy that holds a scalar F32 scale of 1.0 for each, and the
original file is never changed."""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from pathlib import Path

import pytest

from localm.inference.backends.base import ModelFileNeedsReconversionError, ModelLoadCancelled
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp._sizing import VramSizingMixin
from localm.model_manager import gguf_scale_repair as repair
from localm.model_manager.gguf import _gguf_header_layout

_NVFP4, _F8, _F32, _Q4 = 40, 43, 0, 2


def _pad(n: int, align: int) -> int:
    return n + (-n % align)


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _build(path, tensors, align=32, extra_alignment_key=False, pad_last=True,
           reverse_infos=False):
    """Write a GGUF v3 file; *tensors* is a list of (name, type, nbytes). Returns
    {name: data bytes}."""
    kvs = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    count = 1
    if extra_alignment_key:
        kvs += _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", align)
        count += 1
    infos, data, blobs, off = [], b"", {}, 0
    for i, (name, ttype, nbytes) in enumerate(tensors):
        blob = bytes((i * 7 + j) % 251 for j in range(nbytes))
        blobs[name] = blob
        infos.append(_s(name) + struct.pack("<I", 1) + struct.pack("<Q", nbytes)
                     + struct.pack("<I", ttype) + struct.pack("<Q", off))
        padded = _pad(nbytes, align)
        last = i == len(tensors) - 1
        data += blob + (b"" if last and not pad_last else b"\x00" * (padded - nbytes))
        off += padded
    head = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), count)
            + kvs + b"".join(reversed(infos) if reverse_infos else infos))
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
    assert len(lines) == 1 and "2 weights" in lines[0] and "your file is unchanged" in lines[0]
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


@pytest.fixture
def store(tmp_path, home, monkeypatch):
    """A models folder the registry treats as localm's own, and a registry dict."""
    from localm.model_manager import registry
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(registry._mm, "MODELS_DIR", models)
    reg = {}
    monkeypatch.setattr(registry._mm, "load_registry", lambda: reg)
    monkeypatch.setattr(registry._mm, "update_registry", lambda fn: fn(reg))
    return models, reg


def test_a_file_in_the_model_store_is_rewritten_in_place(store):
    models, reg = store
    src = models / "m.gguf"
    blobs = _build(src, _TENSORS)
    other = models / "other.gguf"
    other.write_bytes(b"x")
    reg["m"] = {"path": str(src), "sha256": "ab" * 32}
    reg["alias"] = {"path": str(src), "sha256": "ab" * 32}
    reg["other"] = {"path": str(other), "sha256": "cd" * 32}
    before = src.stat().st_size
    lines = []

    result = repair.repair_model_file(src, announce=lines.append)

    assert result.in_place and result.path == src and result.scales == 2 and result.created
    assert repair.weights_missing_scale(src) == []
    infos, data_start, _ = _read_infos(src)
    raw = src.read_bytes()
    for name, blob in blobs.items():
        _, off = infos[name]
        assert raw[data_start + off:data_start + off + len(blob)] == blob
    assert src.stat().st_size > before and result.size == src.stat().st_size
    assert sorted(p.name for p in models.iterdir()) == ["m.gguf", "other.gguf"]
    assert not list((src.parent.parent / "home" / "cache" / repair.REPAIR_DIR_NAME).glob("*.gguf"))
    assert "sha256" not in reg["m"] and "sha256" not in reg["alias"]
    assert reg["other"]["sha256"] == "cd" * 32
    assert len(lines) == 1 and "rewriting the file once" in lines[0]


def test_a_file_outside_the_store_is_not_rewritten(store, tmp_path):
    src = tmp_path / "elsewhere.gguf"
    _build(src, _TENSORS)
    before = _sha(src)
    result = repair.repair_model_file(src)
    assert not result.in_place and result.path != src and _sha(src) == before
    assert result.size == result.path.stat().st_size


def test_a_failed_replace_leaves_the_file_and_falls_back_to_a_copy(store, monkeypatch):
    models, _ = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    before = _sha(src)
    real = os.replace

    def _deny(a, b):
        if str(b) == str(src):
            raise PermissionError("in use")
        return real(a, b)
    monkeypatch.setattr(repair.os, "replace", _deny)

    result = repair.repair_model_file(src)

    assert not result.in_place and _sha(src) == before
    assert not list(models.glob("*.tmp"))


def test_a_repair_that_fails_verification_never_replaces_the_file(store, monkeypatch):
    models, reg = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    reg["m"] = {"path": str(src), "sha256": "ab" * 32}
    before = _sha(src)
    real = repair._verify_repaired

    def _tamper(dst, entries, missing, first_new, slot, infos, *rest):
        with open(dst, "r+b") as f:
            layout = _gguf_header_layout(f)
            f.seek(layout.kv_end + 8 + len(entries[0][0]) + 4 + 8 + 4 + 7)
            f.write(b"\x7f")
        real(dst, entries, missing, first_new, slot, infos, *rest)
    monkeypatch.setattr(repair, "_verify_repaired", _tamper)

    with pytest.raises(repair.ScaleRepairImpossible, match="changed a tensor description"):
        repair.repair_in_place(src)

    assert _sha(src) == before and not list(models.glob("*.tmp"))
    assert reg["m"]["sha256"] == "ab" * 32


def test_no_room_beside_the_file_refuses_the_rewrite_with_the_reason(store, monkeypatch):
    models, _ = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    monkeypatch.setattr(repair.shutil, "disk_usage", lambda p: type("U", (), {"free": 1024})())
    with pytest.raises(repair.ScaleRepairImpossible, match="while it is written"):
        repair.repair_in_place(src)


def test_an_unfinished_rewrite_of_a_dead_process_is_removed(store, monkeypatch):
    models, _ = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    stale = models / "m.gguf.99999.1.repair.tmp"
    stale.write_bytes(b"x")
    monkeypatch.setattr("localm.procid.pid_alive", lambda pid: False)
    repair.repair_in_place(src)
    assert not stale.exists()


def _loading_backend(model, monkeypatch, loads):
    """A backend whose native load refuses a file that lacks a scale, as llama.cpp does."""
    backend = GgufBackend(str(model))
    monkeypatch.setattr(backend, "_effective_gpu_layers", lambda: 0)
    monkeypatch.setattr(backend, "_check_vram", lambda: None)

    def _load():
        loads.append(backend._load_path or backend.model_path)
        if repair.weights_missing_scale(Path(loads[-1])):
            raise RuntimeError(_MISSING)
    monkeypatch.setattr(backend, "_load_native", _load)
    return backend


def test_a_refused_file_in_the_model_store_loads_after_one_rewrite(store, monkeypatch):
    models, _ = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    loads = []
    backend = _loading_backend(src, monkeypatch, loads)
    backend.load()
    assert loads == [backend.model_path, backend.model_path]
    assert not list((models.parent / "home" / "cache" / repair.REPAIR_DIR_NAME).glob("*.gguf"))
    loads.clear()
    _loading_backend(src, monkeypatch, loads).load()
    assert loads == [backend.model_path]


def test_a_refused_file_outside_the_store_prints_the_disk_a_copy_uses(
        store, tmp_path, monkeypatch):
    import io
    from rich.console import Console
    src = tmp_path / "elsewhere.gguf"
    _build(src, _TENSORS)
    buf = io.StringIO()
    monkeypatch.setattr("localm.inference.backends.gguf.console",
                        Console(file=buf, force_terminal=False, width=300))
    before = _sha(src)
    for _ in range(2):
        loads = []
        _loading_backend(src, monkeypatch, loads).load()
    out = buf.getvalue()
    assert _sha(src) == before
    assert out.count("loading the repaired copy of this file") == 2 + 0 or "your file is unchanged" in out
    assert "GB on disk in" in out and "your file is unchanged" in out


def test_a_valid_file_whose_tensor_infos_are_not_in_offset_order_is_repaired(tmp_path):
    src = tmp_path / "m.gguf"
    blobs = _build(src, _TENSORS, reverse_infos=True)
    dst = tmp_path / "fixed.gguf"
    assert repair.write_scale_repaired_gguf(src, dst) == 2
    infos, data_start, _ = _read_infos(dst)
    raw = dst.read_bytes()
    for name, blob in blobs.items():
        _, off = infos[name]
        assert raw[data_start + off:data_start + off + len(blob)] == blob


def test_a_data_byte_that_differs_from_the_original_never_replaces_the_file(store, monkeypatch):
    models, reg = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    reg["m"] = {"path": str(src), "sha256": "ab" * 32}
    before = _sha(src)
    real = repair._verify_repaired

    def _flip_data(dst, entries, missing, first_new, slot, infos, *rest):
        with open(dst, "r+b") as f:
            layout = _gguf_header_layout(f)
            data_start = layout.info_end + (-layout.info_end % layout.alignment)
            f.seek(data_start + 5)
            byte = f.read(1)
            f.seek(data_start + 5)
            f.write(bytes([byte[0] ^ 0xFF]))
        real(dst, entries, missing, first_new, slot, infos, *rest)
    monkeypatch.setattr(repair, "_verify_repaired", _flip_data)

    with pytest.raises(repair.ScaleRepairImpossible, match="differs from the original"):
        repair.repair_in_place(src)

    assert _sha(src) == before and not list(models.glob("*.tmp"))
    assert reg["m"]["sha256"] == "ab" * 32


@pytest.mark.parametrize("in_store", [True, False])
def test_the_repaired_file_is_flushed_to_disk_before_it_is_moved_into_place(
        store, tmp_path, monkeypatch, in_store):
    models, _ = store
    src = (models if in_store else tmp_path) / "m.gguf"
    _build(src, _TENSORS)
    events = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(repair.os, "fsync", lambda fd: (events.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(repair.os, "replace",
                        lambda a, b: (events.append("replace"), real_replace(a, b))[1])
    repair.repair_model_file(src)
    assert "fsync" in events and "replace" in events
    assert events.index("fsync") < events.index("replace")


def test_two_threads_repairing_one_file_write_it_once(store):
    models, _ = store
    src = models / "m.gguf"
    _build(src, _TENSORS)
    results, errors = [], []

    def _go():
        try:
            results.append(repair.repair_in_place(src))
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=_go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not errors
    assert sorted(r.created for r in results) == [False, True]
    assert repair.weights_missing_scale(src) == []
    assert len(_read_infos(src)[0]) == len(_TENSORS) + 2
    assert not list(models.glob("*.tmp"))


_HOLDER = (
    "import sys\n"
    "from filelock import FileLock\n"
    "lock = FileLock(sys.argv[1]); lock.acquire()\n"
    "print('held', flush=True); sys.stdin.read()\n")


def test_another_process_repairing_the_same_file_holds_this_one_back(tmp_path, home):
    import subprocess
    import sys
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    out_dir = home / "cache" / repair.REPAIR_DIR_NAME
    out_dir.mkdir(parents=True)
    holder = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, str(out_dir / f"{repair._source_key(src)}.lock")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        creationflags=0x08000000 if os.name == "nt" else 0)
    try:
        assert holder.stdout.readline().strip() == "held"
        event = threading.Event()
        threading.Timer(2.5, event.set).start()
        with pytest.raises(repair.ScaleRepairCancelled):
            repair.ensure_repaired_copy(src, cancel=event)
        assert repair.existing_repaired_copy(src) is None
    finally:
        holder.stdin.close()
        holder.wait(30)
    assert repair.ensure_repaired_copy(src).created


def _registry_with(monkeypatch, entries):
    from localm.model_manager import registry
    reg = dict(entries)
    monkeypatch.setattr(registry._mm, "load_registry", lambda: reg)
    monkeypatch.setattr(registry._mm, "update_registry", lambda fn: fn(reg))
    return registry, reg


def test_removing_a_model_added_in_place_removes_its_cache_copy(store, tmp_path, monkeypatch):
    src = tmp_path / "kept-elsewhere.gguf"
    _build(src, _TENSORS)
    copy = repair.ensure_repaired_copy(src)
    registry, reg = _registry_with(monkeypatch, {"m": {"path": str(src)}})
    assert registry.remove_model("m") is True
    assert src.exists() and not copy.path.exists()
    assert not list(copy.path.parent.glob("*.json")) and "m" not in reg


def test_a_cache_copy_stays_while_another_name_uses_the_file(store, tmp_path, monkeypatch):
    src = tmp_path / "kept-elsewhere.gguf"
    _build(src, _TENSORS)
    copy = repair.ensure_repaired_copy(src)
    registry, reg = _registry_with(monkeypatch, {"a": {"path": str(src)}, "b": {"path": str(src)}})
    assert registry.remove_model("a") is True
    assert copy.path.exists()
    assert registry.remove_model("b") is True
    assert not copy.path.exists()


def _scanned_entry(tmp_path, monkeypatch, *, finding=None):
    from localm.model_manager.template_lint import Finding
    from localm.config import load_registry, update_registry
    from localm.model_manager import model_scan, registry
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(registry._mm, "MODELS_DIR", models)
    src = models / "m.gguf"
    _build(src, _TENSORS)
    update_registry(lambda reg: reg.__setitem__("m", {"path": str(src)}))
    if finding:
        real = model_scan.scan_model_path

        def _with_finding(path, progress=None):
            report = real(path, progress=progress)
            report.findings.append(Finding(finding, "medium", "a finding"))
            return report
        monkeypatch.setattr(model_scan, "scan_model_path", _with_finding)
    [(_, _, record)] = model_scan.scan_registered(["m"])
    return src, record, lambda: load_registry()["m"]


@pytest.mark.parametrize("finding", [None, "template-suspicious"])
def test_an_in_place_repair_leaves_a_current_scan_of_the_new_file(home, tmp_path, monkeypatch,
                                                                  finding):
    from localm.model_manager import model_scan
    src, record, entry = _scanned_entry(tmp_path, monkeypatch, finding=finding)
    if finding:
        model_scan.acknowledge(["m"], src, record)

    repair.repair_in_place(src)

    state, after = model_scan.integrity_state(entry(), src)
    assert state == model_scan.STATE_FRESH
    assert after["stamp"] == model_scan.file_stamp(src) != record["stamp"]
    assert bool(model_scan.acknowledgement(entry(), src, after)) is bool(finding)


def test_a_model_without_a_current_scan_is_not_scanned_by_its_repair(home, tmp_path, monkeypatch):
    from localm.model_manager import model_scan
    src, record, entry = _scanned_entry(tmp_path, monkeypatch)
    os.utime(src, ns=(1, 1))

    repair.repair_in_place(src)

    assert entry()["integrity"]["stamp"] == record["stamp"]
    assert model_scan.integrity_state(entry(), src)[0] == model_scan.STATE_STALE


_REAL_MEASURED_READ = VramSizingMixin._measured_read


def _reading_refuses(monkeypatch, src):
    """A runtime reading that refuses *src* and answers for any other file."""
    from localm.inference.backends.llamacpp import _measured
    monkeypatch.setattr(VramSizingMixin, "_measured_read", _REAL_MEASURED_READ)
    monkeypatch.setattr(VramSizingMixin, "_measured_refusals", set())
    asked = []

    def read(params, n_ctx):
        asked.append(params["model_path"])
        if params["model_path"] == str(src):
            return None, _MISSING
        return "figures", ""
    monkeypatch.setattr(_measured, "read", read)
    return asked


def _sized_by_reading(tmp_path, monkeypatch, src, loads, figures):
    backend = _backend(tmp_path, monkeypatch, src, loads)
    monkeypatch.setattr(backend, "_effective_gpu_layers",
                        lambda: figures.append(backend._measured_read(99, 0, 4096)) or 0)
    return backend


def test_a_reading_refused_for_a_missing_scale_repairs_before_sizing(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    asked = _reading_refuses(monkeypatch, src)
    loads, figures = [], []
    backend = _sized_by_reading(tmp_path, monkeypatch, src, loads, figures)
    backend.load()
    copy = str(repair.existing_repaired_copy(src).path)
    assert asked == [str(src), copy]
    assert figures == ["figures"] and loads == [copy]
    assert backend._reading_failed is False
    asked.clear()
    _sized_by_reading(tmp_path, monkeypatch, src, [], []).load()
    assert asked == [copy]


def test_a_reading_outside_a_load_repairs_nothing(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    asked = _reading_refuses(monkeypatch, src)
    backend = GgufBackend(str(src))
    assert backend._measured_read(99, 0, 4096) is None
    assert asked == [str(src)] and backend._reading_failed is True
    assert repair.existing_repaired_copy(src) is None


def test_superseding_a_load_during_the_repair_before_sizing_cancels_it(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    _reading_refuses(monkeypatch, src)
    loads = []
    backend = _sized_by_reading(tmp_path, monkeypatch, src, loads, [])
    cancel = threading.Event()
    cancel.set()
    backend.set_load_cancel(cancel)
    with pytest.raises(ModelLoadCancelled):
        backend.load()
    assert loads == [] and repair.existing_repaired_copy(src) is None


def test_the_parallel_slot_sizing_can_already_repair(tmp_path, home, monkeypatch):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    armed = []
    backend = _backend(tmp_path, monkeypatch, src, [])
    monkeypatch.setattr(backend, "_requested_parallel_slots",
                        lambda: armed.append(backend._repair_before_sizing) or 1)
    backend.load()
    assert armed == [True]


@pytest.mark.parametrize("fits,sizings,failed", [(False, 2, True), (True, 1, True),
                                                 (False, 1, False)])
def test_a_draft_model_is_placed_again_after_a_failed_reading(
        tmp_path, home, monkeypatch, fits, sizings, failed):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    backend = _backend(tmp_path, monkeypatch, src, [])
    backend.spec_source = "draft"
    answers = [True, fits]
    sized = []

    def decide():
        backend.draft_model_on_gpu = answers.pop(0)
        return backend.draft_model_on_gpu

    def layers():
        backend._reading_failed = failed
        sized.append(backend.draft_model_on_gpu)
        return 0
    monkeypatch.setattr(backend, "_decide_draft_placement", decide)
    monkeypatch.setattr(backend, "_effective_gpu_layers", layers)
    monkeypatch.setattr(backend, "_requested_parallel_slots", lambda: 1)
    backend.load()
    assert len(sized) == sizings and sized[-1] is (sizings == 1)


def test_a_fit_prediction_reads_an_existing_copy(tmp_path, home):
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    assert GgufBackend(str(src))._measure_params(99, 0, 4096)["model_path"] == str(src)
    copy = repair.ensure_repaired_copy(src).path
    assert GgufBackend(str(src))._measure_params(99, 0, 4096)["model_path"] == str(copy)


def test_the_fit_figures_read_an_existing_copy_and_write_none(tmp_path, home, monkeypatch):
    from localm.inference.backends.llamacpp import _measured
    src = tmp_path / "m.gguf"
    _build(src, _TENSORS)
    asked = []
    monkeypatch.setattr(_measured, "cached", lambda params, n_ctx: asked.append(params["model_path"]))
    _measured.estimate_for_file(str(src), 4096, 99, 0, measure=False)
    assert asked == [str(src)] and repair.existing_repaired_copy(src) is None
    copy = repair.ensure_repaired_copy(src).path
    _measured.estimate_for_file(str(src), 4096, 99, 0, measure=False)
    assert asked[-1] == str(copy)
