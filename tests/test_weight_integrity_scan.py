# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrity scan of safetensors files, PyTorch checkpoints and model folders
(model_manager.weight_scan, model_scan), the tensor-size table against the
runtime, and the scan's progress keeping an isolated diagnostics run alive."""
from __future__ import annotations

import ctypes
import io
import json
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from localm import diagnostics
from localm.model_manager import model_scan, weight_scan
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


def _text(value: str) -> bytes:
    return b"X" + struct.pack("<I", len(value)) + value.encode()


# A protocol 2 pickle of an OrderedDict holding one tensor of two floats whose
# storage is the archive member data/0, the way torch.save writes it.
_HONEST_PICKLE = (b"\x80\x02ccollections\nOrderedDict\n)R" + _text("w")
                  + b"ctorch._utils\n_rebuild_tensor_v2\n(("
                  + _text("storage") + b"ctorch\nFloatStorage\n" + _text("0") + _text("cpu")
                  + b"K\x02tQK\x00K\x02\x85K\x01\x85tRs.")


def write_ckpt(path: Path, pickle_bytes: bytes = _HONEST_PICKLE, extra=(),
               members=(("archive/data/0", bytes(8)),), version: str = "3\n") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", pickle_bytes)
        for name, data in members:
            z.writestr(name, data)
        z.writestr("archive/version", version)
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


def _descriptor(wide: bool, size: int) -> bytes:
    return b"PK\x07\x08" + bytes(4) + struct.pack("<QQ" if wide else "<II", size, size)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("signed", [False, True])
def test_a_data_descriptor_of_either_width_is_measured(wide, signed):
    info = zipfile.ZipInfo("a")
    info.compress_size = info.file_size = 6
    blob = _descriptor(wide, 6)[0 if signed else 4:]
    got = weight_scan._descriptor_length(io.BytesIO(blob + b"PK\x03\x04" + bytes(30)), info)
    assert got == len(blob)


@pytest.mark.parametrize("payload", [
    b"\x80\x02c__builtin__\nset\n]\x85R.",
    b"\x80\x02c__builtin__\ncomplex\nK\x01K\x02\x86R.",
])
def test_plain_values_of_protocol_2_are_not_code(tmp_path, payload):
    rep = scan_checkpoint(write_ckpt(tmp_path / "s.pth", payload, members=()))
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)


@pytest.mark.parametrize("payload", [
    b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R",
    b"\x80\x02\x82\x01cos\nsystem\nX\x04\x00\x00\x00echo\x85R.",
])
def test_a_broken_pickle_still_names_the_code_it_would_run(tmp_path, payload):
    rep = scan_checkpoint(write_ckpt(tmp_path / "b.pth", payload, members=()))
    assert "pickle-runs-code" in codes(rep) and rep.incomplete


def test_a_legacy_pickle_that_would_run_code_is_found(tmp_path):
    p = tmp_path / "old.pth"
    p.write_bytes(b"\x80\x02K\x01.\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.")
    rep = scan_checkpoint(p)
    assert "pickle-runs-code" in codes(rep)


@pytest.mark.parametrize("kwargs, code", [
    ({"extra": [("archive/data/999", b"MZ" + bytes(64))]}, "checkpoint-extra-files"),
    ({"version": "MZ" + "\x00" * 8}, "checkpoint-member-payload"),
    ({"version": "3" * 4096}, "checkpoint-member-payload"),
    ({"members": [("archive/data/0", bytes(8) + b"MZ" + bytes(64))]},
     "checkpoint-member-payload"),
    ({"pickle_bytes": _HONEST_PICKLE + b"MZ" + bytes(64)}, "pickle-trailing-data"),
])
def test_payloads_inside_a_checkpoint_are_found(tmp_path, kwargs, code):
    rep = scan_checkpoint(write_ckpt(tmp_path / "p.pth", **kwargs))
    assert code in codes(rep), (rep.findings, rep.incomplete)


@pytest.mark.parametrize("where", ["comment", "extra"])
def test_payloads_beside_a_member_are_found(tmp_path, where):
    p = tmp_path / "c.pth"
    write_ckpt(p)
    with zipfile.ZipFile(p, "a") as z:
        info = zipfile.ZipInfo("archive/byteorder")
        if where == "comment":
            info.comment = b"MZ" + bytes(range(1, 200))
        else:
            info.extra = struct.pack("<HH", 0x9999, 200) + bytes(range(1, 201))
        z.writestr(info, "little")
    assert "checkpoint-unreferenced-data" in codes(scan_checkpoint(p))


@pytest.mark.parametrize("tensors, meta", [
    ([("a", "F32", [2], 8)], {"k%d" % i: "x" * (3 * 1024 * 1024) for i in range(2)}),
    ([("n" * 5000, "F32", [2], 8)], None),
])
def test_data_packed_into_a_safetensors_header_is_found(tmp_path, tensors, meta):
    rep = scan_safetensors(write_st(tmp_path / "h.safetensors", tensors, meta=meta))
    assert rep.verdict == "findings"


def test_an_extra_key_on_a_tensor_entry_is_found(tmp_path):
    raw = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8],
                            "payload": "x" * 100}}).encode()
    p = tmp_path / "e.safetensors"
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(8))
    assert "safetensors-header-payload" in codes(scan_safetensors(p))


def test_a_huge_shape_is_refused_at_once(tmp_path):
    p = write_st(tmp_path / "d.safetensors", [("a", "F32", [2 ** 60] * 200000, 8)])
    assert scan_safetensors(p).verdict == "incomplete"


@pytest.mark.parametrize("name", ["adapter_model.bin", "diffusion_pytorch_model.bin",
                                  "weights.bin"])
def test_a_pickled_bin_in_a_model_folder_is_checked(tmp_path, name):
    folder = tmp_path / "hf"
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}")
    write_ckpt(folder / name, b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.", members=())
    assert "pickle-runs-code" in codes(model_scan.scan_model_path(folder))


def test_a_flagged_weight_file_is_not_offered_a_gguf_cleanup(tmp_path, capsys, monkeypatch):
    from tests.conftest import make_console_wide_and_plain
    make_console_wide_and_plain(monkeypatch)
    p = write_st(tmp_path / "t.safetensors", TENSORS, trailing=b"hidden")
    rep = model_scan.scan_model_path(p)
    model_scan.print_report("t", model_scan.result_record(rep, model_scan.file_stamp(p)),
                            report=rep, is_gguf=True)
    out = capsys.readouterr().out
    assert "replace the file" in out and "--sanitize" not in out


def test_scan_json_holds_only_json(tmp_path, cli_runner, monkeypatch):
    from localm import cli
    p = write_st(tmp_path / "j.safetensors", TENSORS)
    monkeypatch.setattr(model_scan, "_PROGRESS_MIN_BYTES", 1)
    result = cli_runner.invoke(cli.main, ["scan", str(p), "--json"])
    assert json.loads(result.output)[0]["verdict"] == "partial", result.output


def test_a_quiet_command_is_ended_and_a_talking_one_is_not():
    from localm.plugins.mcpserver.tools.diagnostics import _run_until_quiet
    talking = "import time\nfor i in range(4):\n    time.sleep(1); print(i, flush=True)"
    done = _run_until_quiet([sys.executable, "-c", talking], 3.0)
    assert done.stdout.split() == ["0", "1", "2", "3"]
    with pytest.raises(subprocess.TimeoutExpired):
        _run_until_quiet([sys.executable, "-c", "import time; time.sleep(60)"], 1.0)


def test_each_pickle_owns_its_own_storage_folder(tmp_path):
    constants = (b"\x80\x02((" + _text("storage") + b"ctorch\nFloatStorage\n" + _text("0")
                 + _text("cpu") + b"K\x04tQt.")
    p = write_ckpt(tmp_path / "ts.pth", extra=[("archive/constants.pkl", constants),
                                               ("archive/constants/0", bytes(16))])
    assert scan_checkpoint(p).verdict == "clean", scan_checkpoint(p).findings


def test_a_pickle_torch_never_writes_is_an_extra_file(tmp_path):
    p = write_ckpt(tmp_path / "x.pth", extra=[("archive/payload.pkl", b"\x80\x02N." )])
    assert "checkpoint-extra-files" in codes(scan_checkpoint(p))


def test_torch_hub_is_code(tmp_path):
    p = write_ckpt(tmp_path / "h.pth", b"\x80\x02ctorch.hub\nload\n)R.", members=())
    assert "pickle-runs-code" in codes(scan_checkpoint(p))


@pytest.mark.parametrize("extra", [
    struct.pack("<HH", 0x0001, 500) + b"M" * 500,
    (struct.pack("<HH", 0x0001, 28) + b"M" * 28) * 8,
])
def test_data_under_the_zip64_id_is_counted(extra):
    assert weight_scan._spare_extra(extra) > 64


def test_an_unreadable_pickle_does_not_hide_the_readable_one(tmp_path):
    p = tmp_path / "z.pth"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("archive/data.pkl", b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.")
        z.writestr("archive/constants.pkl", b"x" * 100, compress_type=zipfile.ZIP_BZIP2)
    rep = scan_checkpoint(p)
    assert "pickle-runs-code" in codes(rep) and rep.incomplete


def test_a_command_printing_other_scripts_is_collected_not_hung():
    from localm.plugins.mcpserver.tools.diagnostics import _run_until_quiet
    code = ("import sys\n"
            "for i in range(500):\n"
            "    sys.stdout.buffer.write('\\u0441\\u201d model\\n'.encode('utf-8'))\n")
    done = _run_until_quiet([sys.executable, "-c", code], 30.0)
    assert done.stdout.count("model") == 500


def test_checking_a_scanned_folder_lists_and_opens_nothing(tmp_path, monkeypatch):
    folder = tmp_path / "hf"
    write_st(folder / "unet" / "model.safetensors", TENSORS)
    record = model_scan.result_record(model_scan.scan_model_path(folder),
                                      model_scan.file_stamp(folder))
    entry = {model_scan.INTEGRITY_KEY: record}

    def _refuse(*args, **kwargs):
        raise AssertionError("a folder was listed or a file opened")

    for name in ("rglob", "glob", "iterdir"):
        monkeypatch.setattr(Path, name, _refuse)
    monkeypatch.setattr(model_scan, "_starts_with_gguf_magic", _refuse)
    monkeypatch.setattr(model_scan, "_pickled_bin", _refuse)
    assert model_scan.integrity_summary(entry, folder)["state"] == "fresh"
    assert model_scan.integrity_summary({}, folder) == {"state": "missing"}


@pytest.mark.parametrize("change", ["rewrite", "add", "add_folder", "remove"])
def test_a_changed_model_folder_is_no_longer_fresh(tmp_path, change):
    folder = tmp_path / "hf"
    weights = write_st(folder / "unet" / "model.safetensors", TENSORS)
    stamp = model_scan.file_stamp(folder)
    assert model_scan.stamp_current(folder, stamp)
    time.sleep(0.05)
    if change == "rewrite":
        write_st(weights, TENSORS, trailing=b"x")
    elif change == "add":
        write_st(folder / "unet" / "more.safetensors", TENSORS)
    elif change == "add_folder":
        write_st(folder / "vae" / "model.safetensors", TENSORS)
    else:
        weights.unlink()
    assert not model_scan.stamp_current(folder, stamp)


def test_a_stopped_command_takes_its_children_with_it(tmp_path):
    import psutil
    from localm.plugins.mcpserver.tools.diagnostics import _run_until_quiet
    pid_file = tmp_path / "child.pid"
    code = ("import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
            " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
            "time.sleep(60)\n")
    with pytest.raises(subprocess.TimeoutExpired):
        _run_until_quiet([sys.executable, "-c", code], 5.0)
    child = int(pid_file.read_text())
    try:
        survivors = [psutil.Process(child)]
    except psutil.NoSuchProcess:
        survivors = []
    _gone, alive = psutil.wait_procs(survivors, timeout=10)
    assert not alive


def test_a_scan_without_a_terminal_says_where_it_is_on_time(monkeypatch, capsys):
    from tests.conftest import make_console_wide_and_plain
    make_console_wide_and_plain(monkeypatch)
    monkeypatch.setattr(model_scan, "_PROGRESS_EVERY_S", 0.0)
    with model_scan.console_progress() as progress:
        progress("small", 1, 3, 10, 100)
        progress("small", 1, 3, 11, 100)
    out = capsys.readouterr().out
    assert "Scanning small (1/3): 10%" in out and "Scanning small (1/3): 11%" in out


def test_scan_has_no_deep_option(tmp_path, cli_runner):
    from localm import cli
    p = write_st(tmp_path / "d.safetensors", TENSORS)
    result = cli_runner.invoke(cli.main, ["scan", str(p), "--deep"])
    assert result.exit_code == 2 and "No such option" in result.output


@pytest.mark.parametrize("payload", [
    b"\x80\x02ctorch\nload\nX\x01\x00\x00\x00f\x85R.",
    b"\x80\x02ctorch.storage\n_load_from_bytes\nX\x01\x00\x00\x00f\x85R.",
    b"\x80\x02cdill\nloads\nX\x01\x00\x00\x00f\x85R.",
])
def test_a_global_that_unpickles_is_high_severity(tmp_path, payload):
    rep = scan_checkpoint(write_ckpt(tmp_path / "l.pth", payload, members=()))
    assert "pickle-runs-code" in codes(rep) and rep.severity == "high"


def _trainer_leftovers(folder: Path) -> None:
    """The pickled files a training run leaves beside its weights, written by the libraries."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    args = transformers.TrainingArguments(output_dir=str(folder / "out"), use_cpu=True, report_to=[])
    torch.save(args, folder / "training_args.bin")
    layer = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(layer.parameters())
    layer(torch.zeros(2)).sum().backward()
    optimizer.step()
    torch.save(optimizer.state_dict(), folder / "optimizer.pt")
    torch.save({"step": 1, "cpu": torch.get_rng_state()}, folder / "rng_state.pth")


@pytest.mark.parametrize("weights", ["model.safetensors", "pytorch_model.bin"])
def test_what_a_trainer_saves_beside_the_weights_is_not_checked_and_not_flagged(tmp_path, weights):
    folder = tmp_path / "finetune"
    folder.mkdir()
    (folder / "tokenizer_config.json").write_text("{}")
    if weights.endswith(".safetensors"):
        write_st(folder / weights, TENSORS)
    else:
        write_ckpt(folder / weights, members=(("archive/data/0", bytes(8)),))
    _trainer_leftovers(folder)
    report = model_scan.scan_model_path(folder)
    assert report.findings == [] and report.incomplete == [], (report.findings, report.incomplete)
    assert not any("training_args" in n or "optimizer" in n for n in report.not_judged), report.not_judged
    line = next(c for c in report.checked if c.startswith("files localm never loads and did not check"))
    assert all(n in line for n in ("training_args.bin", "optimizer.pt", "rng_state.pth"))


def test_a_pickled_file_a_weight_index_names_is_checked_whatever_its_name(tmp_path):
    folder = tmp_path / "hf"
    folder.mkdir()
    write_st(folder / "model.safetensors", TENSORS)
    write_ckpt(folder / "training_args.bin", b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.", members=())
    (folder / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": {"a": "training_args.bin"}}))
    assert "pickle-runs-code" in codes(model_scan.scan_model_path(folder))


@pytest.mark.parametrize("tensors", [
    [(f"{i:04}" + "Q" * 4000, "F32", [0], 0) for i in range(500)],
    [(f"{i:03}" + "Q" * 4000, "I8", [1], 1) for i in range(40)],
])
def test_text_stored_as_tensor_names_is_found(tmp_path, tensors):
    rep = scan_safetensors(write_st(tmp_path / "n.safetensors", [*TENSORS, *tensors]))
    assert "safetensors-name-payload" in codes(rep), (rep.findings, rep.incomplete)


def test_the_names_of_a_large_model_are_not_text_no_loader_needs(tmp_path):
    names = [f"model.diffusion_model.output_blocks.{i:05}.1.transformer_blocks.0.attn2.processor.to_out.0.lora.down"
             for i in range(2000)]
    tensors = [(n, "I8", [1], 1) for n in names] + [("model.layers.0.empty", "F32", [0], 0)]
    rep = scan_safetensors(write_st(tmp_path / "l.safetensors", tensors))
    assert rep.verdict == "clean", (rep.findings, rep.incomplete)


@pytest.mark.parametrize("name", ["adapter.eng.bin", "spk_dict.pt"])
def test_a_pickled_file_a_library_opens_by_name_is_checked_beside_other_weights(tmp_path, name):
    folder = tmp_path / "hf"
    folder.mkdir()
    write_st(folder / "model.safetensors", TENSORS)
    write_ckpt(folder / name, b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R.", members=())
    assert "pickle-runs-code" in codes(model_scan.scan_model_path(folder))


def test_a_safetensors_file_no_loader_opens_is_listed_with_its_size_and_is_no_finding(tmp_path):
    folder = tmp_path / "mistral"
    shard = "model-00001-of-00001.safetensors"
    write_st(folder / shard, TENSORS)
    write_st(folder / "consolidated.safetensors", TENSORS)
    write_st(folder / "single" / "only.safetensors", TENSORS)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": shard}}))
    report = model_scan.scan_model_path(folder)
    assert report.findings == [] and report.incomplete == []
    line = next(c for c in report.checked if c.startswith("safetensors files localm does not load"))
    assert "consolidated.safetensors (" in line and shard not in line and "only.safetensors" not in line
    assert any("consolidated.safetensors" in c and "accounted for" in c for c in report.checked)
