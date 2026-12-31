# SPDX-License-Identifier: AGPL-3.0-or-later
"""Conversion of PrismML's GGUF weight types into Q2_0 (model_manager.gguf_repack,
convert): weight for weight equality against per-weight decoders and against
blocks made by the reference quantizer, converting in place or to a copy, and
the load, CLI and GUI surfaces that ask which."""
from __future__ import annotations

import json
import random
import struct
import threading
from pathlib import Path

import pytest

import localm.model_manager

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

    def blocks(size: int, count: int) -> bytes:
        return b"".join(struct.pack("<e", rng.uniform(0.01, 1.0)) + rng.randbytes(size - 2)
                        for _ in range(count))
    tensors = [*basic_tensors(),
               ("blk.0.ffn_up.weight", (256, 4), 142, blocks(34, 8)),
               ("blk.0.ffn_down.weight", (64, 3), 144, blocks(10, 3)),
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


def _check_weights(path, tensors) -> None:
    out = _tensor_data(path)
    for name, _dims, kind, data in tensors:
        got_kind, got = out[name]
        if kind in _DECODERS:
            size, decode = _DECODERS[kind]
            assert got_kind == 42
            n = len(data) // size * (2 if decode is _pq2 else 1) * 18
            assert _weights(got[:n], 18, _q2) == _weights(data, size, decode)
        else:
            assert got_kind == kind and got[:len(data)] == data


def _names(folder) -> list:
    return sorted(p.name for p in folder.iterdir() if p.name != ".localm")


@pytest.fixture(autouse=True)
def _the_test_folder_is_localms_models_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(localm.model_manager, "MODELS_DIR", tmp_path)


def test_a_copy_goes_beside_the_model_and_leaves_it_alone(tmp_path):
    src, tensors = _model(tmp_path / "m.gguf")
    before = src.read_bytes()
    said = []
    copy = gguf_repack.convert_to_copy(src, announce=said.append)
    assert copy == tmp_path / "m-converted-Q2_0.gguf"
    assert src.read_bytes() == before
    assert said and "Converting m.gguf" in said[0]
    assert not gguf_repack.needs_conversion(copy)
    rep = scan_gguf(copy)
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)
    _check_weights(copy, tensors)
    assert struct.pack("<II", 4, 41) in copy.read_bytes()[:4096]
    assert _names(tmp_path) == ["m-converted-Q2_0.gguf", "m.gguf"]
    assert gguf_repack.convert_to_copy(src) == copy


def test_converting_in_place_replaces_the_file_with_the_same_weights(tmp_path):
    src, tensors = _model(tmp_path / "m.gguf")
    assert gguf_repack.convert_in_place(src) == src
    assert not gguf_repack.needs_conversion(src)
    _check_weights(src, tensors)
    assert _names(tmp_path) == ["m.gguf"]


def test_another_file_under_the_copy_name_is_kept_and_the_copy_takes_the_next_name(tmp_path):
    src, tensors = _model(tmp_path / "m.gguf")
    (tmp_path / "m-converted-Q2_0.gguf").write_bytes(b"mine")
    (tmp_path / "m-converted-Q2_0-2.gguf").mkdir()
    copy = gguf_repack.convert_to_copy(src)
    assert copy == tmp_path / "m-converted-Q2_0-3.gguf"
    assert (tmp_path / "m-converted-Q2_0.gguf").read_bytes() == b"mine"
    _check_weights(copy, tensors)
    assert gguf_repack.convert_to_copy(src) == copy


def _variant(path, what: str):
    """_model() with one thing changed that leaves every name and shape as it was."""
    src, tensors = _model(path)
    changed = dict.fromkeys(("converted weights", "unchanged weights", "metadata"), False)
    changed[what] = True
    rows = []
    for name, dims, kind, data in tensors:
        if changed["converted weights"] and name == "blk.0.ffn_up.weight":
            data = data[:2] + bytes(b ^ 0xFF for b in data[2:4]) + data[4:]
        if changed["unchanged weights"] and name == "output_norm.weight":
            data = struct.pack("<8f", *range(1, 9))
        rows.append((name, dims, kind, data))
    kv = struct.pack("<Q", 17) + b"general.file_type" + struct.pack("<II", 4, 141)
    extra = [kv]
    if changed["metadata"]:
        extra.append(struct.pack("<Q", 12) + b"general.name" + struct.pack("<IQ", 8, 5) + b"other")
    return write_gguf(src, rows, extra_kvs=tuple(extra)), rows


@pytest.mark.parametrize("what", ["converted weights", "unchanged weights", "metadata"])
def test_two_models_of_one_name_and_shape_each_get_their_own_copy(tmp_path, what):
    shared = tmp_path / "shared"
    for folder in (tmp_path / "a", tmp_path / "b", shared):
        folder.mkdir()
    one, one_tensors = _model(tmp_path / "a" / "model.gguf")
    other, other_tensors = _variant(tmp_path / "b" / "model.gguf", what)
    first = gguf_repack.convert_to_copy(one, folder=shared)
    before = first.read_bytes()
    second = gguf_repack.convert_to_copy(other, folder=shared)
    assert second.name == "model-converted-Q2_0-2.gguf"
    assert first.read_bytes() == before
    _check_weights(first, one_tensors)
    _check_weights(second, other_tensors)
    said = []
    assert gguf_repack.convert_to_copy(one, folder=shared, announce=said.append) == first
    assert gguf_repack.convert_to_copy(other, folder=shared, announce=said.append) == second
    assert not said, "a finished copy is taken, not written again"
    assert _names(shared) == ["model-converted-Q2_0-2.gguf", "model-converted-Q2_0.gguf"]


def test_a_copy_cut_short_is_not_taken(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    first = gguf_repack.convert_to_copy(src)
    whole = first.read_bytes()
    for content in (whole[:-40], whole + b"more"):
        first.write_bytes(content)
        copy = gguf_repack.convert_to_copy(src)
        assert copy != first and copy.read_bytes() == whole
        copy.unlink()


def test_a_split_copy_whose_later_part_is_another_models_is_not_taken(tmp_path):
    parts = [_model(tmp_path / f"s-0000{i}-of-00002.gguf", seed=i)[0] for i in (1, 2)]
    first = gguf_repack.convert_to_copy(parts[0])
    _model(parts[1], seed=3)
    copy = gguf_repack.convert_to_copy(parts[0])
    assert copy.name == "s-converted-Q2_0-2-00001-of-00002.gguf"
    assert first.is_file()


@pytest.mark.parametrize("split", [False, True])
def test_a_file_that_appears_while_the_copy_is_written_is_kept(tmp_path, split):
    names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"] if split else ["m.gguf"]
    sources = [_model(tmp_path / name, seed=i)[0] for i, name in enumerate(names)]
    taken = gguf_repack.copy_path(sources[-1])
    copy = gguf_repack.convert_to_copy(sources[0], announce=lambda _line: taken.write_bytes(b"theirs"))
    assert taken.read_bytes() == b"theirs"
    assert copy.name == gguf_repack.copy_path(sources[0], 2).name and copy.is_file()
    assert _names(tmp_path) == sorted([*names, taken.name,
                                       *(gguf_repack.copy_path(p, 2).name for p in sources)])


def test_a_file_that_appears_between_two_parts_is_kept_and_no_part_stays_behind(tmp_path, monkeypatch):
    from localm.model_manager import placing
    names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    sources = [_model(tmp_path / name, seed=i)[0] for i, name in enumerate(names)]
    theirs = gguf_repack.copy_path(sources[1])
    real = placing.move_new

    def _move(src, dest):
        if dest == theirs and not theirs.exists():
            theirs.write_bytes(b"theirs")
        real(src, dest)
    monkeypatch.setattr(placing, "move_new", _move)
    copy = gguf_repack.convert_to_copy(sources[0])
    assert theirs.read_bytes() == b"theirs"
    assert copy == gguf_repack.copy_path(sources[0], 2)
    assert _names(tmp_path) == sorted([*names, theirs.name,
                                       *(gguf_repack.copy_path(p, 2).name for p in sources)])


def test_a_part_that_cannot_be_taken_away_again_is_named(tmp_path, monkeypatch):
    from localm.model_manager import placing
    names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    sources = [_model(tmp_path / name, seed=i)[0] for i, name in enumerate(names)]
    first, second = (gguf_repack.copy_path(source) for source in sources)
    real = placing.move_new

    def _move(src, dest):
        if dest == second:
            raise FileExistsError(str(dest))
        if src == first:
            raise PermissionError("in use")
        real(src, dest)
    monkeypatch.setattr(placing, "move_new", _move)
    with pytest.raises(gguf_repack.ConversionImpossible, match=f"Not restored: {first.name}"):
        gguf_repack.convert_to_copy(sources[0])
    assert _names(tmp_path) == sorted([*names, first.name])


def test_the_name_a_listed_model_has_for_its_missing_file_is_not_written(tmp_path):
    from localm.config import load_registry
    from localm.model_manager.convert import convert_registered
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    _register("gone", tmp_path / "pq-converted-Q2_0.gguf")
    new = convert_registered("pq", "copy")
    assert new not in ("gone", "pq")
    assert load_registry()[new]["path"] == str(tmp_path / "pq-converted-Q2_0-2.gguf")
    assert not (tmp_path / "pq-converted-Q2_0.gguf").exists()


def test_a_model_that_cannot_be_read_while_compared_writes_no_second_copy(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    gguf_repack.convert_to_copy(src)

    real = gguf_repack.convert_blocks
    calls = []

    def _fails_once(kind, data):
        calls.append(kind)
        if len(calls) == 1:
            raise OSError("the drive went away")
        return real(kind, data)
    monkeypatch.setattr(gguf_repack, "convert_blocks", _fails_once)
    with pytest.raises(OSError, match="went away"):
        gguf_repack.convert_to_copy(src)
    assert _names(tmp_path) == ["m-converted-Q2_0.gguf", "m.gguf"]


def test_cancelling_while_an_existing_copy_is_compared_writes_nothing(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    gguf_repack.convert_to_copy(src)
    cancel = threading.Event()
    with pytest.raises(gguf_repack.ConversionCancelled):
        gguf_repack.convert_to_copy(src, cancel=cancel, progress=lambda _done, _total: cancel.set())
    assert _names(tmp_path) == ["m-converted-Q2_0.gguf", "m.gguf"]


def test_every_part_of_a_split_model_is_converted_under_the_split_name(tmp_path):
    parts = [_model(tmp_path / f"s-0000{i}-of-00002.gguf", seed=i)[0] for i in (1, 2)]
    copy = gguf_repack.convert_to_copy(parts[0])
    assert copy.name == "s-converted-Q2_0-00001-of-00002.gguf"
    for i in (1, 2):
        written = tmp_path / f"s-converted-Q2_0-0000{i}-of-00002.gguf"
        assert written.is_file() and not gguf_repack.needs_conversion(written)


def test_a_stale_part_of_a_split_copy_moves_every_part_to_the_next_name(tmp_path):
    parts = [_model(tmp_path / f"s-0000{i}-of-00002.gguf", seed=i)[0] for i in (1, 2)]
    (tmp_path / "s-converted-Q2_0-00002-of-00002.gguf").write_bytes(b"stale")
    copy = gguf_repack.convert_to_copy(parts[0])
    assert copy.name == "s-converted-Q2_0-2-00001-of-00002.gguf"
    assert (tmp_path / "s-converted-Q2_0-2-00002-of-00002.gguf").is_file()
    assert (tmp_path / "s-converted-Q2_0-00002-of-00002.gguf").read_bytes() == b"stale"
    assert not (tmp_path / "s-converted-Q2_0-00001-of-00002.gguf").exists()
    assert gguf_repack.convert_to_copy(parts[0]) == copy


@pytest.mark.parametrize("how", ["convert_to_copy", "convert_in_place"])
def test_cancelling_after_the_first_chunk_leaves_the_model_and_nothing_else(tmp_path, monkeypatch, how):
    src, _ = _model(tmp_path / "m.gguf")
    before = src.read_bytes()
    monkeypatch.setattr(gguf_repack, "_BLOCKS_PER_CHUNK", 1)
    stop = threading.Event()
    seen = []

    def _progress(done, total):
        seen.append(_names(tmp_path))
        stop.set()

    with pytest.raises(gguf_repack.ConversionCancelled):
        getattr(gguf_repack, how)(src, cancel=stop, progress=_progress)
    assert len(seen) == 1 and any(n.endswith(".converting") for n in seen[0])
    assert _names(tmp_path) == ["m.gguf"] and src.read_bytes() == before
    assert gguf_repack.current_conversion() is None


@pytest.mark.parametrize("how", ["convert_to_copy", "convert_in_place"])
def test_a_written_file_that_does_not_read_back_is_not_put_in_place(tmp_path, monkeypatch, how):
    src, _ = _model(tmp_path / "m.gguf")
    before = src.read_bytes()
    monkeypatch.setattr(gguf_repack, "_data_digest", lambda path: "different")
    with pytest.raises(gguf_repack.ConversionImpossible, match="did not read back"):
        getattr(gguf_repack, how)(src)
    assert _names(tmp_path) == ["m.gguf"] and src.read_bytes() == before


def test_the_space_check_counts_the_growth(tmp_path, monkeypatch):
    import shutil
    src, _ = _model(tmp_path / "m.gguf")
    free = src.stat().st_size + gguf_repack._FREE_MARGIN_BYTES + 1
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda path: shutil._ntuple_diskusage(free * 2, free, free))
    with pytest.raises(gguf_repack.ConversionImpossible, match="MiB is free"):
        gguf_repack.convert_in_place(src)
    assert _names(tmp_path) == ["m.gguf"]


def test_an_unfinished_file_of_a_dead_process_is_deleted(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    left = tmp_path / "m-converted-Q2_0.gguf.999999999.1.converting"
    left.write_bytes(bytes(64))
    gguf_repack.convert_to_copy(src)
    assert not left.exists()


def test_a_truncated_model_is_refused_by_name(tmp_path):
    src, _ = _model(tmp_path / "m.gguf")
    src.write_bytes(src.read_bytes()[:-200])
    with pytest.raises(gguf_repack.ConversionImpossible, match="shorter than its tensors"):
        gguf_repack.convert_to_copy(src)
    assert _names(tmp_path) == ["m.gguf"]


def test_an_ordinary_model_needs_no_conversion(tmp_path):
    assert not gguf_repack.needs_conversion(write_gguf(tmp_path / "p.gguf", basic_tensors()))


def test_a_failed_read_is_not_remembered(tmp_path, monkeypatch):
    src, _ = _model(tmp_path / "m.gguf")
    real = gguf_repack._layout

    def _locked(path):
        raise PermissionError("in use")

    monkeypatch.setattr(gguf_repack, "_layout", _locked)
    assert not gguf_repack.needs_conversion(src)
    monkeypatch.setattr(gguf_repack, "_layout", real)
    assert gguf_repack.needs_conversion(src)


def test_progress_is_reported_while_converting_and_shown_in_the_stats(tmp_path):
    from localm import sysstats
    src, _ = _model(tmp_path / "m.gguf")
    seen = []

    def _progress(done, total):
        seen.append((done, total, sysstats.cached_stats().get("converting")))

    gguf_repack.convert_to_copy(src, progress=_progress)
    assert seen[-1][0] <= seen[-1][1]
    assert seen[-1][2]["model"] == "m.gguf"
    assert "converting" not in sysstats.cached_stats()


@pytest.mark.usefixtures("loader_accepts")
def test_a_registered_copy_is_its_own_model_and_is_scanned(tmp_path):
    from localm.config import load_registry
    from localm.model_manager.convert import convert_registered
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    new = convert_registered("pq", "copy")
    reg = load_registry()
    assert new == "pq-Q2_0"
    assert reg[new]["path"] == str(tmp_path / "pq-converted-Q2_0.gguf")
    assert reg[new]["model_type"] == reg["pq"]["model_type"]
    assert reg[new]["integrity"]["verdict"] == "clean"
    assert reg["pq"]["path"] == str(src)
    assert convert_registered("pq", "copy") == new


def test_converting_a_registered_model_in_place_keeps_its_name(tmp_path):
    from localm.config import load_registry, update_registry
    from localm.model_manager.convert import convert_registered
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    update_registry(lambda reg: reg["pq"].update(sha256="0" * 64))
    assert convert_registered("pq", "in_place") == "pq"
    assert "sha256" not in load_registry()["pq"]
    assert not gguf_repack.needs_conversion(src)


@pytest.mark.parametrize("make", ["backend", "embedder"])
def test_loading_refuses_and_says_how_to_convert_without_writing(tmp_path, make):
    src, _ = _model(tmp_path / "m.gguf")
    if make == "backend":
        from localm.inference.backends.gguf import GgufBackend
        load = GgufBackend(str(src)).load
    else:
        from localm.inference.embedder import IsolatedEmbedder

        def load():
            IsolatedEmbedder(str(src))._reload(cpu_only=True)
    with pytest.raises(Exception) as refused:
        load()
    assert "localm convert" in str(refused.value)
    assert _names(tmp_path) == ["m.gguf"]


def test_the_convert_command_asks_nothing_when_told_how(tmp_path, cli_runner):
    from localm import cli
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    refused = cli_runner.invoke(cli.main, ["convert", "pq"])
    assert refused.exit_code == 2 and "--copy or --in-place" in refused.output
    done = cli_runner.invoke(cli.main, ["convert", "pq", "--copy"])
    assert done.exit_code == 0, done.output
    assert "pq-Q2_0" in done.output
    again = cli_runner.invoke(cli.main, ["convert", "pq-Q2_0", "--copy"])
    assert "does not need converting" in again.output


@pytest.mark.parametrize("answer, names", [
    ("copy", ["pq-converted-Q2_0.gguf", "pq.gguf"]),
    ("in-place", ["pq.gguf"]),
])
def test_run_asks_how_to_convert(tmp_path, monkeypatch, answer, names):
    import click

    import localm.model_manager as mm
    from localm.cli.models import offer_conversion
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    monkeypatch.setattr(mm, "can_prompt", lambda: True)
    monkeypatch.setattr(click, "prompt", lambda *a, **k: answer)
    name, path = offer_conversion("pq", src)
    assert not gguf_repack.needs_conversion(path)
    assert name == ("pq-Q2_0" if answer == "copy" else "pq")
    assert _names(tmp_path) == names


@pytest.mark.parametrize("terminal, answer", [(False, "copy"), (True, "no")])
def test_run_converts_nothing_without_a_yes(tmp_path, monkeypatch, terminal, answer):
    import click

    import localm.model_manager as mm
    from localm.cli.models import offer_conversion
    src, _ = _model(tmp_path / "pq.gguf")
    monkeypatch.setattr(mm, "can_prompt", lambda: terminal)
    monkeypatch.setattr(click, "prompt", lambda *a, **k: answer)
    with pytest.raises(SystemExit):
        offer_conversion("pq", src)
    assert _names(tmp_path) == ["pq.gguf"]


def test_the_models_page_asks_and_converts(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm.plugins.gui.web import attach_gui
    src, _ = _model(tmp_path / "pq.gguf")
    _register("pq", src)
    _register("plain", write_gguf(tmp_path / "plain.gguf", basic_tensors()))
    loaded = []
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: loaded.append(name) or {"status": "loaded", "model": name},
               active_model=lambda: "")
    with TestClient(app) as client:
        def rows():
            return {m["name"]: m for m in client.get("/api/models").json()["models"]}
        before = rows()
        assert before["pq"]["conversion"] == "needed" and "conversion" not in before["plain"]
        asked = client.post("/api/models/load", json={"model": "pq"}).json()
        assert asked["status"] == "confirm_required" and asked["reason"] == "needs_conversion"
        assert not loaded
        assert client.post("/api/models/convert", json={"model": "pq"}).status_code == 422
        assert client.post("/api/models/convert",
                           json={"model": "plain", "mode": "copy"}).status_code == 409
        r = client.post("/api/models/convert", json={"model": "pq", "mode": "copy"})
        assert r.status_code == 200, r.text
        with client.stream("GET", f"/api/jobs/{r.json()['job_id']}/events") as stream:
            events = [line for line in stream.iter_lines() if line.startswith("data:")]
        assert '"done"' in events[-1], events
        assert any('"pq-Q2_0"' in line for line in events), events
        after = rows()
        assert "conversion" not in after["pq-Q2_0"]


@pytest.mark.parametrize("kind", [142, 143, 144])
def test_the_conversion_matches_blocks_made_by_the_reference_quantizer(kind):
    fixture = json.loads((Path(__file__).parent / "data" / "prism_reference_blocks.json")
                         .read_text(encoding="utf-8"))[str(kind)]
    blocks, weights = bytes.fromhex(fixture["blocks"]), bytes.fromhex(fixture["weights"])
    converted = gguf_repack.convert_blocks(kind, blocks)
    got = [struct.unpack("<e", scale)[0] * value for scale, value in _weights(converted, 18, _q2)]
    want = list(struct.unpack(f"<{len(weights) // 4}f", weights))
    assert got == want and len(want) >= 192


# ------------------------------------------------------------------ #
#  A runtime that reads a PrismML type itself                        #
# ------------------------------------------------------------------ #

def _runtime(monkeypatch, answers, identity="llama.cpp one"):
    """Stand in for the runtime: *answers* maps a ggml type to the loader's answer."""
    from localm.model_manager import unread_tensors
    asked = []

    def ask(path):
        with open(path, "rb") as f:
            kind = _gguf_scan_layout(f).tensors[0].ggml_type
        asked.append(kind)
        return answers[kind]

    gguf_repack._runtime_reads.clear()
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: identity)
    monkeypatch.setattr(unread_tensors, "ask_loader", ask)
    return asked


def _answer(status, reason=""):
    """An answer as ask_loader gives it: one that could not be asked is not answered."""
    from localm.model_manager.unread_tensors import LoaderAnswer
    return LoaderAnswer(status, reason=reason, answered=status != "unavailable")


@pytest.mark.parametrize("status, reason, reads", [
    ("unknown_model", "it needs tensor type 143", False),
    ("unreadable", "tensor 'probe' has invalid ggml type 143. should be in [0, 43)", False),
    ("unavailable", "no runtime", False),
    ("accepted", "", True),
    ("unreadable", "key llama.context_length not found", True),
])
def test_what_the_runtime_answers_says_whether_it_reads_a_type(monkeypatch, status, reason, reads):
    _runtime(monkeypatch, {143: _answer(status, reason)})
    assert gguf_repack.runtime_reads_type(143) is reads


def test_the_runtime_is_asked_once_per_type_until_it_changes(monkeypatch):
    from localm.model_manager import unread_tensors
    asked = _runtime(monkeypatch, {143: _answer("accepted")})
    assert gguf_repack.runtime_reads_type(143) and gguf_repack.runtime_reads_type(143)
    assert asked == [143]
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: "llama.cpp two")
    assert gguf_repack.runtime_reads_type(143) and asked == [143, 143]


def test_a_runtime_that_could_not_be_asked_is_asked_again(monkeypatch):
    answers = {143: _answer("unavailable", "the check did not finish")}
    asked = _runtime(monkeypatch, answers)
    assert gguf_repack.runtime_reads_type(143) is False
    answers[143] = _answer("accepted")
    assert gguf_repack.runtime_reads_type(143) is True and asked == [143, 143]


def test_a_type_the_runtime_reads_needs_no_conversion_and_the_others_still_do(tmp_path, monkeypatch):
    block = bytes(28)
    only = write_gguf(tmp_path / "ptq.gguf", [*basic_tensors(), ("blk.0.ffn_up.weight", (128, 2), 143, block * 2)])
    mixed = write_gguf(tmp_path / "mixed.gguf", [*basic_tensors(), ("blk.0.ffn_up.weight", (128, 2), 143, block * 2),
                                                 ("blk.0.ffn_down.weight", (64, 1), 144, bytes(10))])
    _runtime(monkeypatch, {143: _answer("accepted"), 144: _answer("unknown_model", "it needs tensor type 144")})
    assert gguf_repack.conversion_growth(only) > 0
    assert gguf_repack.needs_conversion(only) is False
    assert gguf_repack.needs_conversion(mixed) is True


def test_the_scan_asks_llama_cpp_about_a_file_whose_prismml_types_the_runtime_reads(tmp_path, monkeypatch):
    from localm.model_manager import model_scan
    path = write_gguf(tmp_path / "ptq.gguf", [*basic_tensors(), ("blk.0.ffn_up.weight", (128, 2), 143, bytes(56))])
    _runtime(monkeypatch, {143: _answer("accepted")})
    from localm.model_manager import unread_tensors
    asked_files = []
    real = unread_tensors.ask_loader

    def ask(p):
        if Path(p).name == "probe.gguf":
            return real(p)
        asked_files.append(Path(p).name)
        return _answer("accepted")

    monkeypatch.setattr(unread_tensors, "ask_loader", ask)
    report = model_scan.scan_model_path(path)
    assert asked_files == ["ptq.gguf"] and not any("PrismML" in line for line in report.not_judged)


def test_the_real_runtime_answers_for_a_type_it_reads_and_one_no_build_has(tmp_path):
    from localm.model_manager import unread_tensors
    probe = tmp_path / "probe.gguf"
    gguf_repack._probe_file(probe, 8)
    if unread_tensors.ask_loader(probe).status == "unavailable":
        pytest.skip("the llama.cpp runtime is not provisioned here")
    gguf_repack._runtime_reads.clear()
    assert gguf_repack.runtime_reads_type(8) is True
    assert gguf_repack.runtime_reads_type(144) is False


@pytest.mark.parametrize("extra", [[], [("blk.0.ffn_down.weight", (64, 1), 144, bytes(10))]])
def test_a_type_no_conversion_keeps_is_named_and_nothing_is_written(tmp_path, monkeypatch, extra):
    path = write_gguf(tmp_path / "m.gguf",
                      [*basic_tensors(), ("blk.0.ffn_up.weight", (128, 1), 145, bytes(36)), *extra])
    _runtime(monkeypatch, {t: _answer("unknown_model", f"it needs tensor type {t}") for t in (144, 145)})
    reason = gguf_repack.unconvertible_message(path)
    assert reason and "PQ2_0M" in reason and "cannot convert" in reason
    assert gguf_repack.needs_conversion(path) is False
    before = sorted(p.name for p in tmp_path.iterdir())
    for convert in (gguf_repack.convert_to_copy, gguf_repack.convert_in_place):
        with pytest.raises(gguf_repack.ConversionImpossible, match="PQ2_0M"):
            convert(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_runtime_that_reads_the_type_names_no_obstacle(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "m.gguf", [*basic_tensors(), ("blk.0.ffn_up.weight", (128, 1), 145, bytes(36))])
    _runtime(monkeypatch, {145: _answer("accepted")})
    assert gguf_repack.unconvertible_message(path) is None


def test_a_part_that_cannot_be_replaced_leaves_every_part_as_it_was(tmp_path, monkeypatch):
    rng = random.Random(3)
    parts = []
    for n in (1, 2):
        tensors = [(f"blk.{n}.ffn_down.weight", (64, 1), 144, struct.pack("<e", 0.5) + rng.randbytes(8))]
        parts.append(write_gguf(tmp_path / f"s-0000{n}-of-00002.gguf", tensors))
    before = [p.read_bytes() for p in parts]
    _runtime(monkeypatch, {144: _answer("unknown_model", "it needs tensor type 144")})
    real = gguf_repack.os.replace

    def replace(src, dst):
        if Path(dst) == parts[1] and str(src).endswith(gguf_repack._TMP_SUFFIX):
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(gguf_repack.os, "replace", replace)
    with pytest.raises(gguf_repack.ConversionImpossible, match="No file of the model was changed"):
        gguf_repack.convert_in_place(parts[0])
    assert [p.read_bytes() for p in parts] == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == sorted(p.name for p in parts)


def test_a_kept_original_from_an_earlier_failed_restore_is_not_overwritten(tmp_path, monkeypatch):
    rng = random.Random(4)
    parts = [write_gguf(tmp_path / f"s-0000{n}-of-00002.gguf",
                        [(f"blk.{n}.ffn_down.weight", (64, 1), 144, struct.pack("<e", 0.5) + rng.randbytes(8))])
             for n in (1, 2)]
    originals = [p.read_bytes() for p in parts]
    _runtime(monkeypatch, {144: _answer("unknown_model", "it needs tensor type 144")})
    real = gguf_repack.os.replace

    def replace(src, dst):
        stuck = str(src).endswith(gguf_repack._KEPT_SUFFIX) or (
            Path(dst) == parts[1] and str(src).endswith(gguf_repack._TMP_SUFFIX))
        if stuck:
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(gguf_repack.os, "replace", replace)
    for _ in range(2):
        with pytest.raises(gguf_repack.ConversionImpossible):
            gguf_repack.convert_in_place(parts[0])
    held = [p.read_bytes() for p in tmp_path.iterdir() if p.is_file()]
    assert all(original in held for original in originals)
