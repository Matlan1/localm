# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conversion of PrismML's GGUF weight types into Q2_0 (model_manager.gguf_repack):
weight for weight equality against per-weight decoders written from the
reference C, the converted file, its cache, and the load, sizing, status and
GUI surfaces."""
from __future__ import annotations

import json
import random
import struct
import threading
from pathlib import Path

import pytest

from localm.model_manager import gguf_repack
from localm.model_manager.gguf import _gguf_scan_layout, scan_gguf
from tests.test_gguf_integrity_scan import F32, _register, basic_tensors, write_gguf


def _two_bit(block: bytes, count: int) -> list:
    return [(block[:2], ((block[2 + j // 4] >> ((j % 4) * 2)) & 3) - 1) for j in range(count)]


def _q2(block: bytes) -> list:
    return _two_bit(block, 64)


def _pq2(block: bytes) -> list:
    return _two_bit(block, 128)


def _pq1(block: bytes) -> list:
    return [(block[:2], 1 if (block[2 + j // 8] >> (j % 8)) & 1 else -1) for j in range(64)]


def _ptq1(block: bytes) -> list:
    qs, qh, scale = block[:24], block[24:26], block[26:28]
    powers = [1, 3, 9, 27, 81]
    out, at = [], 0
    for run in (16, 8):
        for n in range(5):
            out += [(scale, ((((qs[at + m] * powers[n]) & 0xFF) * 3) >> 8) - 1)
                    for m in range(run)]
        at += run
    for n in range(4):
        out += [(scale, ((((q * powers[n]) & 0xFF) * 3) >> 8) - 1) for q in qh]
    return out


_DECODERS = {142: (34, _pq2), 143: (28, _ptq1), 144: (10, _pq1)}


def _weights(data: bytes, size: int, decode) -> list:
    return [w for i in range(0, len(data), size) for w in decode(data[i:i + size])]


@pytest.mark.parametrize("kind", [142, 143, 144])
def test_every_weight_converts_to_the_same_value_and_scale(kind):
    size, decode = _DECODERS[kind]
    data = random.Random(kind).randbytes(size * 300)
    got = gguf_repack.convert_blocks(kind, data)
    assert _weights(got, 18, _q2) == _weights(data, size, decode)


def _model(path, seed: int = 1):
    """A GGUF with a PQ2_0 and a PQ1_0 tensor among ordinary ones."""
    rng = random.Random(seed)
    tensors = [*basic_tensors(),
               ("blk.0.ffn_up.weight", (256, 4), 142, rng.randbytes(34 * 8)),
               ("blk.0.ffn_down.weight", (64, 3), 144, rng.randbytes(10 * 3)),
               ("output_norm.weight", (8, 1), F32, struct.pack("<8f", *range(8)))]
    kv = struct.pack("<Q", 17) + b"general.file_type" + struct.pack("<II", 4, 141)
    return write_gguf(path, tensors, extra_kvs=(kv,)), tensors


def _tensor_data(path) -> dict:
    with open(path, "rb") as f:
        layout = _gguf_scan_layout(f)
        start = layout.info_end + (-layout.info_end % layout.alignment)
        out = {}
        for t, nxt in zip(layout.tensors, [*layout.tensors[1:], None], strict=True):
            f.seek(start + t.offset)
            end = None if nxt is None else nxt.offset - t.offset
            out[t.name] = (t.ggml_type, f.read(end if end is not None else -1))
    return out


def test_the_converted_file_holds_q2_0_and_leaves_the_source_alone(tmp_path):
    src, tensors = _model(tmp_path / "m.gguf")
    before = src.read_bytes()
    assert gguf_repack.needs_conversion(src)
    said = []
    copy = gguf_repack.ensure_converted(src, announce=said.append)
    assert copy.created and copy.path.name == "m.gguf" and copy.path != src
    assert src.read_bytes() == before
    assert said and "Converting m.gguf" in said[0]
    assert not gguf_repack.needs_conversion(copy.path)
    rep = scan_gguf(copy.path)
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)
    out = _tensor_data(copy.path)
    for name, _dims, kind, data in tensors:
        got_kind, got = out[name]
        if kind in _DECODERS:
            size, decode = _DECODERS[kind]
            assert got_kind == 42
            n = len(data) // size * (decode is _pq2 and 2 or 1) * 18
            assert _weights(got[:n], 18, _q2) == _weights(data, size, decode)
        else:
            assert got_kind == kind and got[:len(data)] == data
    assert struct.pack("<II", 4, 41) in copy.path.read_bytes()[:4096]


def test_the_copy_is_reused_until_the_source_changes_and_removed_with_it(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    first = gguf_repack.ensure_converted(src)
    again = gguf_repack.ensure_converted(src)
    assert again.path == first.path and not again.created
    _model(src, seed=2)
    assert gguf_repack.existing_converted(src) is None
    assert gguf_repack.ensure_converted(src).created
    gguf_repack.remove_converted(src)
    assert not first.path.exists() and gguf_repack.existing_converted(src) is None


def test_every_part_of_a_split_model_is_converted_under_its_own_name(tmp_path):
    parts = [_model(tmp_path / f"s-0000{i}-of-00002.gguf", seed=i)[0] for i in (1, 2)]
    copy = gguf_repack.ensure_converted(parts[0])
    for part in parts:
        written = copy.path.parent / part.name
        assert written.is_file() and not gguf_repack.needs_conversion(written)


def test_a_cancelled_conversion_leaves_no_copy(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    stop = threading.Event()
    stop.set()
    with pytest.raises(gguf_repack.ConversionCancelled):
        gguf_repack.ensure_converted(src, cancel=stop)
    assert gguf_repack.existing_converted(src) is None
    assert not list(gguf_repack._root().glob("*.tmp"))


def test_a_truncated_model_is_refused_by_name(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    src.write_bytes(src.read_bytes()[:-200])
    with pytest.raises(gguf_repack.ConversionImpossible, match="shorter than its tensors"):
        gguf_repack.ensure_converted(src)


def test_an_ordinary_model_is_not_converted(tmp_path):
    p = write_gguf(tmp_path / "plain.gguf", basic_tensors())
    assert not gguf_repack.needs_conversion(p)


def test_progress_is_reported_while_converting_and_shown_in_the_stats(tmp_path):
    from localm import sysstats
    src, _ = _model(tmp_path / "m.gguf")
    seen = []

    def _progress(done, total):
        seen.append((done, total, sysstats.cached_stats().get("converting")))

    gguf_repack.ensure_converted(src, progress=_progress)
    assert seen[-1][0] <= seen[-1][1]
    assert seen[-1][2]["model"] == "m.gguf"
    assert "converting" not in sysstats.cached_stats()


def test_the_backend_loads_and_sizes_the_converted_copy(tmp_path, capsys):
    from localm.inference.backends.gguf import GgufBackend
    src, _ = _model(tmp_path / "m.gguf")
    backend = GgufBackend(str(src))
    path = backend._converted_weights(str(src))
    assert path is not None and path != str(src)
    assert "converted copy" in capsys.readouterr().out
    backend._weights_path = path
    assert backend._weights_file() == gguf_repack.existing_converted(src).path
    plain = write_gguf(tmp_path / "plain.gguf", basic_tensors())
    assert backend._converted_weights(str(plain)) is None


def test_the_models_page_converts_a_model_ahead_of_use(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm.plugins.gui.web import attach_gui
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    _register("plain", write_gguf(tmp_path / "plain.gguf", basic_tensors()))
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: {"status": "loaded", "model": name},
               active_model=lambda: "")
    with TestClient(app) as client:
        def rows():
            return {m["name"]: m for m in client.get("/api/models").json()["models"]}
        before = rows()
        assert before["pq"]["conversion"] == "needed" and "conversion" not in before["plain"]
        assert client.post("/api/models/convert", json={"model": "plain"}).status_code == 409
        r = client.post("/api/models/convert", json={"model": "pq"})
        assert r.status_code == 200, r.text
        with client.stream("GET", f"/api/jobs/{r.json()['job_id']}/events") as stream:
            events = [line for line in stream.iter_lines() if line.startswith("data:")]
        assert '"done"' in events[-1], events
        assert rows()["pq"]["conversion"] == "done"
        assert client.post("/api/models/convert", json={"model": "pq"}).status_code == 409


def test_sizing_counts_the_size_of_the_copy_before_it_exists(tmp_path):
    from localm.inference import residency
    from localm.inference.backends.gguf import GgufBackend
    src, _ = _model(tmp_path / "m.gguf")
    expected = gguf_repack.loaded_bytes(src)
    assert expected > src.stat().st_size
    assert residency.model_footprint_bytes(src) == expected
    assert GgufBackend(str(src))._model_bytes() == expected
    copy = gguf_repack.ensure_converted(src)
    assert abs(copy.size - expected) <= 32 * 16
    assert gguf_repack.loaded_bytes(copy.path) == copy.size


def test_header_results_are_remembered_across_processes(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    grown = gguf_repack.conversion_growth(src)
    gguf_repack._growth.clear()
    monkeypatch.setattr(gguf_repack, "_growth_loaded", None)
    monkeypatch.setattr(gguf_repack, "_layout", lambda path: pytest.fail("header read again"))
    assert gguf_repack.conversion_growth(src) == grown > 0


def test_a_failed_read_is_not_remembered(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    real = gguf_repack._layout

    def _locked(path):
        raise PermissionError("in use")

    monkeypatch.setattr(gguf_repack, "_layout", _locked)
    assert not gguf_repack.needs_conversion(src)
    monkeypatch.setattr(gguf_repack, "_layout", real)
    assert gguf_repack.needs_conversion(src)


@pytest.mark.parametrize("cleanup", ["convert", "remove"])
def test_an_unfinished_copy_from_a_killed_process_is_deleted(tmp_path, cleanup):
    src, _ = _model(tmp_path / "m.gguf")
    folder = gguf_repack._folder(src)
    left = folder.with_name(folder.name + ".999999999.1.tmp")
    left.mkdir(parents=True)
    (left / "m.gguf").write_bytes(bytes(1024))
    if cleanup == "convert":
        gguf_repack.ensure_converted(src)
    else:
        gguf_repack.remove_converted(src)
    assert not left.exists()


def test_the_space_check_counts_the_growth(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    import shutil
    free = src.stat().st_size + gguf_repack._FREE_MARGIN_BYTES + 1
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: shutil._ntuple_diskusage(free * 2, free, free))
    with pytest.raises(gguf_repack.ConversionImpossible, match="MiB is free"):
        gguf_repack.ensure_converted(src)


def test_a_copy_that_lost_bytes_is_written_again(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    copy = gguf_repack.ensure_converted(src)
    copy.path.write_bytes(copy.path.read_bytes()[:-64])
    assert gguf_repack.existing_converted(src) is None
    assert gguf_repack.ensure_converted(src).created


def test_the_scale_repair_path_loads_the_converted_copy(tmp_path, monkeypatch):
    from localm.inference.backends.gguf import GgufBackend
    src, _ = _model(tmp_path / "m.gguf")
    backend = GgufBackend(str(src))
    backend._weights_path = backend._converted_weights(str(src))
    loaded = []
    monkeypatch.setattr(backend, "_load_native", lambda: loaded.append(backend._load_path))
    backend._load_native_repairing_scales()
    assert loaded == [backend._weights_path]


@pytest.mark.parametrize("kind", [142, 143, 144])
def test_the_conversion_matches_blocks_made_by_the_reference_quantizer(kind):
    fixture = json.loads((Path(__file__).parent / "data" / "prism_reference_blocks.json")
                         .read_text(encoding="utf-8"))[str(kind)]
    blocks, weights = bytes.fromhex(fixture["blocks"]), bytes.fromhex(fixture["weights"])
    converted = gguf_repack.convert_blocks(kind, blocks)
    got = [struct.unpack("<e", scale)[0] * value for scale, value in _weights(converted, 18, _q2)]
    want = list(struct.unpack(f"<{len(weights) // 4}f", weights))
    assert got == want and len(want) >= 192


def test_a_copy_is_kept_while_its_model_is_registered_but_missing(tmp_path):
    away, _ = _model(tmp_path / "away.gguf", seed=3)
    gone, _ = _model(tmp_path / "gone.gguf", seed=4)
    _register("away", away)
    kept = gguf_repack.ensure_converted(away)
    dropped = gguf_repack.ensure_converted(gone)
    away.unlink()
    gone.unlink()
    other, _ = _model(tmp_path / "other.gguf", seed=5)
    gguf_repack.ensure_converted(other)
    assert kept.path.is_file()
    assert not dropped.path.exists()


def test_cancelling_after_the_first_chunk_leaves_nothing_behind(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    monkeypatch.setattr(gguf_repack, "_BLOCKS_PER_CHUNK", 1)
    stop = threading.Event()
    seen = []

    def _progress(done, total):
        seen.append(len(gguf_repack._staging_folders(gguf_repack._folder(src))))
        stop.set()

    with pytest.raises(gguf_repack.ConversionCancelled):
        gguf_repack.ensure_converted(src, cancel=stop, progress=_progress)
    assert seen == [1]
    assert not gguf_repack._staging_folders(gguf_repack._folder(src))
    assert not gguf_repack._folder(src).exists()
    assert gguf_repack.current_conversion() is None
