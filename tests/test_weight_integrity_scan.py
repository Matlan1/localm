# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of safetensors files, PyTorch checkpoints and model folders
(model_manager.weight_scan, model_scan), the tensor-size table against the
runtime, and the scan's progress keeping an isolated diagnostics run alive."""
from __future__ import annotations

import ctypes
import json
import struct
import zipfile
from pathlib import Path

import pytest

from localm import diagnostics
from localm.model_manager import model_scan
from localm.model_manager.gguf import GGML_TYPE_BLOCKS
from localm.model_manager.weight_scan import scan_checkpoint, scan_safetensors


def write_st(path: Path, tensors, *, trailing: bytes = b"", gap: int = 0, meta=None) -> Path:
    """*tensors*: ``[(name, dtype, shape, nbytes)]`` laid out in order, *gap*
    unowned bytes after the first one."""
    header, pos = {}, 0
    if meta is not None:
        header["__metadata__"] = meta
    for i, (name, dtype, shape, nbytes) in enumerate(tensors):
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + nbytes]}
        pos += nbytes + (gap if i == 0 else 0)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(pos) + trailing)
    return path


TENSORS = [("a", "F32", [2, 3], 24), ("b", "BF16", [4], 8), ("c", "I64", [], 8)]


def codes(report) -> set:
    return {f.code for f in report.findings}


def test_an_honest_safetensors_file_is_clean(tmp_path):
    rep = scan_safetensors(write_st(tmp_path / "ok.safetensors", TENSORS, meta={"format": "pt"}))
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)


@pytest.mark.parametrize("kwargs, code", [
    ({"trailing": b"PK\x03\x04" + bytes(32)}, "safetensors-trailing-data"),
    ({"gap": 16}, "safetensors-unreferenced-data"),
])
def test_bytes_no_tensor_owns_are_found(tmp_path, kwargs, code):
    rep = scan_safetensors(write_st(tmp_path / "x.safetensors", TENSORS, **kwargs))
    assert code in codes(rep)


def test_a_tensor_larger_than_its_shape_is_found(tmp_path):
    rep = scan_safetensors(write_st(tmp_path / "x.safetensors", [("a", "F32", [2], 64)]))
    assert "safetensors-size-mismatch" in codes(rep)


def test_an_unknown_dtype_is_not_called_clean(tmp_path):
    rep = scan_safetensors(write_st(tmp_path / "x.safetensors", [("a", "Q77", [2], 8)]))
    assert rep.verdict == "incomplete"


def test_a_truncated_safetensors_file_is_found(tmp_path):
    p = write_st(tmp_path / "x.safetensors", TENSORS)
    p.write_bytes(p.read_bytes()[:-10])
    assert "safetensors-truncated" in codes(scan_safetensors(p))


# A protocol 2 pickle of an OrderedDict holding one rebuilt tensor.
_HONEST_PICKLE = (b"\x80\x02ccollections\nOrderedDict\n)RX\x01\x00\x00\x00w"
                  b"ctorch._utils\n_rebuild_tensor_v2\n(ctorch\nFloatStorage\n"
                  b"K\x00K\x02\x85K\x01\x85tRs.")


def write_ckpt(path: Path, pickle_bytes: bytes = _HONEST_PICKLE, extra=()) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", pickle_bytes)
        z.writestr("archive/data/0", bytes(8))
        z.writestr("archive/version", "3\n")
        for name, data in extra:
            z.writestr(name, data)
    return path


def test_an_honest_checkpoint_is_clean(tmp_path):
    rep = scan_checkpoint(write_ckpt(tmp_path / "ok.pth"))
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)


@pytest.mark.parametrize("payload", [
    b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.",
    b"\x80\x04\x8c\x02os\x8c\x06system\x93\x8c\x04echo\x85R.",
])
def test_a_checkpoint_that_would_run_code_is_found(tmp_path, payload):
    rep = scan_checkpoint(write_ckpt(tmp_path / "bad.pth", payload))
    assert "pickle-runs-code" in codes(rep)
    assert rep.severity == "high"


def test_an_unknown_global_is_a_medium_finding(tmp_path):
    rep = scan_checkpoint(write_ckpt(tmp_path / "m.pth", b"\x80\x02cmypkg\nThing\n)R."))
    assert "pickle-unknown-global" in codes(rep) and rep.severity == "medium"


def test_a_file_that_is_no_part_of_a_checkpoint_is_found(tmp_path):
    rep = scan_checkpoint(write_ckpt(tmp_path / "x.pth",
                                     extra=[("archive/run.exe", b"MZ" + bytes(16))]))
    assert "checkpoint-extra-files" in codes(rep)


@pytest.mark.parametrize("where", ["before", "after"])
def test_bytes_outside_the_archive_members_are_found(tmp_path, where):
    p = write_ckpt(tmp_path / "s.pth")
    blob = p.read_bytes()
    p.write_bytes(b"MZ" + bytes(62) + blob if where == "before" else blob + bytes(64))
    assert "checkpoint-unreferenced-data" in codes(scan_checkpoint(p))


def test_a_legacy_pickle_checkpoint_is_not_called_clean(tmp_path):
    p = tmp_path / "old.pth"
    p.write_bytes(_HONEST_PICKLE)
    assert scan_checkpoint(p).verdict == "incomplete"


def test_a_model_folder_has_every_weight_file_checked(tmp_path):
    folder = tmp_path / "pipe"
    write_st(folder / "unet" / "model.safetensors", TENSORS)
    bad = write_st(folder / "vae" / "model.safetensors", TENSORS, trailing=b"hidden")
    assert model_scan.scannable(folder)
    seen = []
    rep = model_scan.scan_model_path(folder, progress=lambda d, t: seen.append((d, t)))
    assert "safetensors-trailing-data" in codes(rep)
    assert seen[-1][0] == seen[-1][1] >= bad.stat().st_size
    before = model_scan.file_stamp(folder)
    write_st(bad, TENSORS, trailing=b"hidden again")
    assert model_scan.file_stamp(folder) != before


def test_a_missing_shard_is_not_called_clean(tmp_path):
    folder = tmp_path / "sharded"
    write_st(folder / "model-00001-of-00002.safetensors", TENSORS)
    (folder / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "z": "model-00002-of-00002.safetensors"}}))
    rep = model_scan.scan_model_path(folder)
    assert rep.verdict == "incomplete" and "00002-of-00002" in " ".join(rep.incomplete)


def test_the_table_has_the_prism_types_the_fork_defines():
    assert {i: GGML_TYPE_BLOCKS[i][1:] for i in (142, 143, 144, 145)} == {
        142: (128, 34), 143: (128, 28), 144: (64, 10), 145: (128, 36)}


@pytest.mark.integration
def test_the_table_matches_the_runtime_for_every_type_it_has():
    from tests._real_gguf import native_runtime_lib_path, require_native_runtime
    lib_path = native_runtime_lib_path()
    if lib_path is None:
        pytest.skip("native llama runtime not provisioned (run 'localm setup-llama')")
    require_native_runtime()
    base = next(Path(lib_path).parent.glob("ggml-base*"), None)
    if base is None:
        pytest.skip("no ggml-base library next to the runtime")
    lib = ctypes.CDLL(str(base))
    lib.ggml_type_size.restype = ctypes.c_size_t
    lib.ggml_blck_size.restype = ctypes.c_int64
    top = max(i for i in GGML_TYPE_BLOCKS if i < 100)
    runtime = {i: (lib.ggml_blck_size(i), lib.ggml_type_size(i)) for i in range(top + 1)}
    runtime = {i: v for i, v in runtime.items() if v[1]}
    assert runtime == {i: v[1:] for i, v in GGML_TYPE_BLOCKS.items() if i < 100}


def test_scan_progress_keeps_an_isolated_run_alive(monkeypatch):
    child = (
        "import time, json\n"
        "for i in range(4):\n"
        "    time.sleep(1.0)\n"
        "    print(%r + json.dumps({'key': %r, 'label': 'x', 'done': 0, 'total': 1}),"
        " flush=True)\n"
        "print(%r + json.dumps({'checks': [], 'verdict': 'ok', 'error': ''}), flush=True)\n"
        % (diagnostics.PROGRESS_PREFIX, diagnostics.MODEL_SCAN_KEY, diagnostics.JSON_PREFIX))
    monkeypatch.setattr(diagnostics, "_CHILD_CODE", child)
    monkeypatch.setattr(diagnostics, "MODEL_SCAN_ALLOWANCE_S", 3.0)
    rep = diagnostics.run_report_isolated(timeout=2.5, scan_models=True)
    assert rep.verdict != diagnostics.ERROR, rep.error
    rep = diagnostics.run_report_isolated(timeout=2.5)
    assert rep.verdict == diagnostics.ERROR and "did not finish" in rep.error
