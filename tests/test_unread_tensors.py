"""A GGUF file that holds a tensor its architecture does not read is flagged: llama.cpp
refuses such a file without naming the tensor, so the scan asks the runtime and names the
tensors that look unused."""
from __future__ import annotations

import json
import struct
import sys

import pytest

from localm import install_manifest
from localm.model_manager import model_scan, unread_tensors
from localm.model_manager.template_lint import Finding, ScanReport
from localm.model_manager.unread_tensors import LoaderAnswer
from tests.test_gguf_integrity_scan import _STR, _s, write_gguf
from tests.tiny_llama_gguf import tiny_llama_tensors, write_tiny_llama


def _answer(monkeypatch, answer):
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda path: answer)


def _check(tmp_path, names=("token_embd.weight",), arch="llama"):
    report = ScanReport(path="m.gguf")
    unread_tensors.check_gguf(tmp_path / "m.gguf", names, arch, report, Finding, "medium")
    return report


def test_tensors_outside_the_layout_or_in_one_layer_only_are_the_candidates():
    names = [n for n, *_ in tiny_llama_tensors()] + ["blk.1.hidden.weight", "extra.payload", "token_embd.weight"]
    assert unread_tensors.unused_candidates(names) == ["blk.1.hidden.weight", "extra.payload"]


def test_a_refusal_for_an_extra_tensor_is_a_finding_naming_it(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("extra", 22, 21, "wrong number"))
    report = _check(tmp_path, ("token_embd.weight", "extra.payload"))
    assert [f.code for f in report.findings] == ["gguf-unread-tensors"]
    text = report.findings[0].message
    assert "1 tensor the llama loader does not use" in text and "extra.payload" in text
    assert "malicious" not in text and "hidden" not in text and report.incomplete == []


def test_a_long_list_of_candidates_is_cut_and_counted(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("extra", 60, 10, "wrong number"))
    names = [f"extra.t{i}" for i in range(30)]
    text = _check(tmp_path, names).findings[0].message
    assert "extra.t19" in text and "extra.t20" not in text and "and 10 more" in text


def test_a_model_type_the_runtime_does_not_know_is_not_judged_and_says_nothing_about_the_file(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("unknown_model", reason="unknown model architecture: 'newarch'"))
    report = _check(tmp_path)
    assert report.findings == [] and report.incomplete == [] and report.verdict == "partial"
    assert "does not know this model type yet" in report.not_judged[0]
    assert "says nothing about the file" in report.not_judged[0]


def test_a_file_the_runtime_cannot_read_is_incomplete_never_clean(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("unreadable", reason="key not found in model: llama.vocab_size"))
    report = _check(tmp_path)
    assert report.findings == [] and report.verdict == "incomplete"
    assert "the loader could not read this file" in report.incomplete[0]
    assert "key not found in model" in report.incomplete[0]


def test_an_unavailable_runtime_is_not_judged_with_its_reason(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("unavailable", reason="Cannot find llama.dll"))
    report = _check(tmp_path)
    assert report.findings == [] and "Cannot find llama.dll" in report.not_judged[0]


def test_an_accepted_file_says_so(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("accepted"))
    report = _check(tmp_path)
    assert report.findings == [] and report.not_judged == []
    assert any("accepts the tensor table" in line for line in report.checked)
    assert report.loader and report.loader.startswith("llama.cpp ")


def _needs_runtime(path):
    if unread_tensors.ask_loader(path).status == "unavailable":
        pytest.skip("the llama.cpp runtime is not provisioned here")


def test_the_real_runtime_accepts_an_honest_file_and_refuses_one_with_an_extra_tensor(tmp_path):
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    assert unread_tensors.ask_loader(honest).status == "accepted"
    extended = write_tiny_llama(tmp_path / "extra.gguf", extra=(("blk.1.hidden.weight", (4,)),))
    answer = unread_tensors.ask_loader(extended)
    assert (answer.status, answer.expected, answer.built) == ("extra", 22, 21)


def test_the_scan_of_a_model_reports_the_unread_tensor_and_leaves_an_honest_one_clean(tmp_path):
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    clean = model_scan.scan_model_path(honest)
    assert clean.findings == [] and clean.verdict == "clean"
    flagged = model_scan.scan_model_path(
        write_tiny_llama(tmp_path / "extra.gguf", extra=(("blk.1.hidden.weight", (4,)),)))
    assert [f.code for f in flagged.findings] == ["gguf-unread-tensors"]
    assert "blk.1.hidden.weight" in flagged.findings[0].message


@pytest.mark.parametrize("kvs", [
    (_s("general.architecture") + struct.pack("<I", _STR) + _s("clip"),),
    (_s("general.type") + struct.pack("<I", _STR) + _s("adapter"),),
])
def test_a_projector_and_an_adapter_are_named_as_not_judged(tmp_path, monkeypatch, kvs):
    monkeypatch.setattr(unread_tensors, "ask_loader",
                        lambda path: pytest.fail("the runtime must not be asked about this file"))
    report = model_scan.scan_model_path(write_gguf(tmp_path / "p.gguf", [], extra_kvs=kvs))
    assert report.findings == [] and len(report.not_judged) == 1
    assert unread_tensors.CANNOT_TELL in report.not_judged[0] and report.skipped == ["unused-weights"]


# ------------------------------------------------------------------ #
#  Hugging Face folders                                              #
# ------------------------------------------------------------------ #

def _folder_check(folder, monkeypatch, answer=None, runs_code=False):
    if answer is not None:
        monkeypatch.setattr(unread_tensors, "ask_transformers", lambda f: answer)
    report = ScanReport(path=str(folder))
    unread_tensors.check_hf_folder(folder, runs_code, report, Finding, "medium")
    return report


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    return tmp_path


def test_weights_with_no_place_in_the_model_are_a_finding_naming_them(folder, monkeypatch):
    unexpected = tuple(f"model.hidden.{i}" for i in range(22))
    report = _folder_check(folder, monkeypatch, unread_tensors.FolderAnswer("answered", unexpected))
    assert [f.code for f in report.findings] == ["hf-unread-tensors"]
    text = report.findings[0].message
    assert "22 weights" in text and "model.hidden.19" in text and "model.hidden.20" not in text
    assert "and 2 more" in text


def test_a_folder_whose_weights_are_all_read_says_so(folder, monkeypatch):
    report = _folder_check(folder, monkeypatch, unread_tensors.FolderAnswer("answered"))
    assert report.findings == [] and report.not_judged == []
    assert any("none is left over" in line for line in report.checked)


def test_a_folder_transformers_cannot_build_is_incomplete_with_the_reason(folder, monkeypatch):
    report = _folder_check(folder, monkeypatch, unread_tensors.FolderAnswer("failed", reason="ValueError: bad config"))
    assert report.findings == [] and report.verdict == "incomplete" and "bad config" in report.incomplete[0]


def test_a_model_type_transformers_does_not_know_is_not_judged_and_says_nothing_about_the_files(folder, monkeypatch):
    answer = unread_tensors.FolderAnswer("failed", reason="ValueError: Unrecognized model in x. Should have a model_type")
    report = _folder_check(folder, monkeypatch, answer)
    assert report.verdict == "partial" and "does not know this model type yet" in report.not_judged[0]
    assert "nothing about the files" in report.not_judged[0]


def test_transformers_that_cannot_run_is_not_judged_with_the_reason(folder, monkeypatch):
    report = _folder_check(folder, monkeypatch,
                           unread_tensors.FolderAnswer("unavailable", reason="No module named 'torch'"))
    assert report.findings == [] and "No module named" in report.not_judged[0]
    assert report.loader.startswith("transformers ")


def test_a_folder_that_needs_its_own_code_is_never_asked(folder, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_transformers",
                        lambda f: pytest.fail("a folder that runs its own code must not be built"))
    report = _folder_check(folder, monkeypatch, runs_code=True)
    assert report.findings == [] and "own code" in report.not_judged[0]


def test_a_folder_without_a_config_is_not_judged(tmp_path, monkeypatch):
    assert "no config.json" in _folder_check(tmp_path, monkeypatch).not_judged[0]


def _tiny_llama_folder(path, extra_key=None):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    config = tr.LlamaConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16,
                            vocab_size=32)
    torch.manual_seed(0)
    tr.LlamaForCausalLM(config).save_pretrained(path)
    if extra_key:
        from safetensors.torch import load_file, save_file
        weights = load_file(str(path / "model.safetensors"))
        weights[extra_key] = torch.zeros(8)
        save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})
    return path


def test_the_real_model_build_names_an_extra_weight_and_leaves_an_honest_folder_clean(tmp_path):
    honest = _tiny_llama_folder(tmp_path / "ok")
    clean = model_scan.scan_model_path(honest)
    assert clean.findings == [] and clean.not_judged == []
    assert any("none is left over" in line for line in clean.checked)
    flagged = model_scan.scan_model_path(_tiny_llama_folder(tmp_path / "extra", "model.layers.0.hidden.weight"))
    assert [f.code for f in flagged.findings] == ["hf-unread-tensors"]
    assert "model.layers.0.hidden.weight" in flagged.findings[0].message


# ------------------------------------------------------------------ #
#  The child process                                                 #
# ------------------------------------------------------------------ #

def test_a_child_that_runs_too_long_is_stopped_and_the_answer_is_unreadable(monkeypatch):
    ran = unread_tensors.run_bounded([sys.executable, "-c", "import time; time.sleep(30)"], 1, 1 << 30)
    assert ran.stopped == "it took longer than 1 seconds" and ran.code is None


def test_a_child_that_grows_past_the_memory_limit_is_stopped(tmp_path):
    code = "import time; b = bytearray(300 << 20); time.sleep(30)"
    ran = unread_tensors.run_bounded([sys.executable, "-c", code], 60, 150 << 20)
    assert "more than 150 MiB" in ran.stopped and ran.peak > (150 << 20)


def test_a_stopped_child_takes_its_own_children_with_it(tmp_path):
    marker = tmp_path / "grandchild.pid"
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open(r'{marker}', 'w').write(str(p.pid)); time.sleep(60)")
    unread_tensors.run_bounded([sys.executable, "-c", code], 2, 1 << 30)
    import psutil
    pid = int(marker.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def _stop_with_a_program_below(tmp_path, monkeypatch):
    """Run a child whose own child writes to the same output and grows past the memory limit.
    Returns what run_bounded gave, the pid of that program and the debug lines."""
    import tempfile
    pid_file = tmp_path / "pid"
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    below = f"import os, time\nwhile not os.path.exists({str(pid_file)!r}): time.sleep(0.01)\n" \
            "b = bytearray(300 << 20)\ntime.sleep(120)"
    code = ("import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys._base_executable, '-c', {below!r}], stdout=sys.stdout, stderr=sys.stderr)\n"
            f"open({str(pid_file) + '.new'!r}, 'w').write(str(p.pid))\n"
            f"os.replace({str(pid_file) + '.new'!r}, {str(pid_file)!r})\n"
            "time.sleep(120)")
    lines = []
    monkeypatch.setattr(unread_tensors.logger, "debug", lambda msg, *args: lines.append(msg % args))
    ran = unread_tensors.run_bounded([sys.executable, "-c", code], 100, 200 << 20)
    return ran, int(pid_file.read_text()), lines


def test_a_stopped_child_is_over_once_all_it_started_has_ended(tmp_path, monkeypatch):
    ran, below, lines = _stop_with_a_program_below(tmp_path, monkeypatch)
    still = install_manifest._alive(below)
    if still:
        install_manifest._stop(below)
    assert not still
    assert "more than 200 MiB" in ran.stopped and ran.code is None
    assert lines == [] and list((tmp_path / "scratch").iterdir()) == []


def test_a_program_that_does_not_end_is_named_in_the_log_and_the_answer_still_comes(tmp_path, monkeypatch):
    stop, kept = install_manifest._stop, []

    def refuses(pid, timeout=8.0, *, start=None):
        if str(pid) == (tmp_path / "pid").read_text():
            kept.append((pid, start))
            return False
        return stop(pid, timeout, start=start)

    monkeypatch.setattr(install_manifest, "_stop", refuses)
    try:
        ran, below, lines = _stop_with_a_program_below(tmp_path, monkeypatch)
        assert install_manifest._alive(below)
    finally:
        for pid, start in kept:
            stop(pid, start=start)
    assert "more than 200 MiB" in ran.stopped and ran.code is None
    assert "still running" in lines[0] and lines[0].endswith(f": {below}")
    if sys.platform == "win32":
        assert "could not be deleted" in lines[1]


def test_a_stopped_or_crashed_runtime_is_unreadable_not_clean(monkeypatch, tmp_path):
    for ran in (unread_tensors.Ran(None, "it took longer than 120 seconds", "", ""),
                unread_tensors.Ran(-1073741819, "", "", "")):
        monkeypatch.setattr(unread_tensors, "run_bounded", lambda *a, ran=ran, **k: ran)
        answer = unread_tensors.ask_loader(tmp_path / "x.gguf")
        assert answer.status == "unreadable" and ("stopped" in answer.reason or "without an answer" in answer.reason)


def test_the_child_is_started_with_every_gpu_hidden(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(unread_tensors, "run_bounded", lambda cmd, timeout, cap, env=None: seen.update(env=env)
                        or unread_tensors.Ran(0, "", "RESULT {\"loaded\": true}", ""))
    unread_tensors.ask_loader(tmp_path / "x.gguf")
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "-1" and seen["env"]["HIP_VISIBLE_DEVICES"] == "-1"


# ------------------------------------------------------------------ #
#  Order, and the record                                             #
# ------------------------------------------------------------------ #

def test_a_file_that_failed_the_header_and_data_checks_never_reaches_the_native_parser(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_loader",
                        lambda path: pytest.fail("llama.cpp must not be asked about a file that failed a check"))
    bad = write_gguf(tmp_path / "bad.gguf", [("token_embd.weight", (8, 2), 0, struct.pack("<16f", *range(16)))],
                     trailing=b"MZ" + bytes(range(256)) * 64)
    report = model_scan.scan_model_path(bad)
    assert [f.code for f in report.findings] and "was not asked" in report.not_judged[-1]


def test_the_record_stores_the_loader_and_goes_old_when_the_runtime_changes(tmp_path, monkeypatch):
    path = write_tiny_llama(tmp_path / "ok.gguf")
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda p: LoaderAnswer("accepted"))
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: "llama.cpp one")
    report = model_scan.scan_model_path(path)
    record = model_scan.result_record(report, model_scan.file_stamp(path))
    assert record["loader"] == "llama.cpp one"
    entry = {model_scan.INTEGRITY_KEY: record}
    assert model_scan.integrity_state(entry, path)[0] == model_scan.STATE_FRESH
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: "llama.cpp two")
    assert model_scan.integrity_state(entry, path)[0] == model_scan.STATE_STALE


def test_a_record_with_no_loader_answer_stays_fresh_whatever_the_runtime(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "p.gguf", [], extra_kvs=(_s("general.architecture") + struct.pack("<I", _STR)
                                                          + _s("clip"),))
    record = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path))
    assert record["loader"] is None
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: "anything else")
    assert model_scan.integrity_state({model_scan.INTEGRITY_KEY: record}, path)[0] == model_scan.STATE_FRESH


@pytest.mark.parametrize("arch", ["flux", "wan", "acestep-dit"])
def test_a_model_for_another_runtime_is_named_and_never_given_to_llama_cpp(tmp_path, monkeypatch, arch):
    monkeypatch.setattr(unread_tensors, "ask_loader",
                        lambda path: pytest.fail("llama.cpp is not the loader of this file"))
    path = write_gguf(tmp_path / "m.gguf", [], extra_kvs=(_s("general.architecture") + struct.pack("<I", _STR)
                                                          + _s(arch),))
    report = model_scan.scan_model_path(path)
    assert report.findings == [] and report.incomplete == []
    assert " is " in report.not_judged[0] and unread_tensors.CANNOT_TELL in report.not_judged[0]


def test_a_prismml_file_is_named_as_read_after_conversion_and_never_given_to_llama_cpp(tmp_path, monkeypatch):
    from localm.model_manager import gguf_repack
    monkeypatch.setattr(gguf_repack, "runtime_reads_type", lambda ggml_type: False)
    monkeypatch.setattr(unread_tensors, "ask_loader",
                        lambda path: pytest.fail("llama.cpp cannot read this file before conversion"))
    path = write_gguf(tmp_path / "bonsai.gguf", [("token_embd.weight", (128,), 142, bytes(34))])
    report = model_scan.scan_model_path(path)
    assert report.findings == [] and report.incomplete == []
    assert "after localm converts" in report.not_judged[-1]


# ------------------------------------------------------------------ #
#  Refusals localm repairs itself                                    #
# ------------------------------------------------------------------ #

SCALE_ERR = ("llama_model_load: error loading model: tensor 'blk.0.attn_q.weight' of type nvfp4 requires a weight "
             "scale, but 'blk.0.attn_q.scale' is missing; re-convert the model")


def _ran(err, out='RESULT {"loaded": false}'):
    return unread_tensors.Ran(0, "", out, err)


@pytest.mark.parametrize("err, status", [
    ("llama_model_load: error loading model: unknown pre-tokenizer type: 'newtok'", "unknown_model"),
    ("llama_model_load: error loading model: unknown model architecture: 'newarch'", "unknown_model"),
    (SCALE_ERR, "scale"),
    ("llama_model_load: error loading model: key general.file_type has wrong type str", "unreadable"),
])
def test_a_refusal_is_sorted_by_what_localm_does_about_it_on_the_load_path(monkeypatch, tmp_path, err, status):
    monkeypatch.setattr(unread_tensors, "run_bounded", lambda *a, **k: _ran(err))
    assert unread_tensors.ask_loader(tmp_path / "x.gguf").status == status


def test_a_file_the_repair_can_fix_is_not_incomplete_and_the_record_says_the_check_was_not_made(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "run_bounded", lambda *a, **k: _ran(SCALE_ERR))
    path = write_tiny_llama(tmp_path / "nvfp4.gguf", nvfp4=True)
    report = model_scan.scan_model_path(path)
    assert report.findings == [] and report.incomplete == [] and report.verdict == "partial"
    note = report.not_judged[-1]
    assert "localm adds the missing scale values when it loads the file" in note
    assert "not compared for this file" in note


def test_a_refusal_the_repair_cannot_fix_gets_the_sentence_the_load_shows(tmp_path, monkeypatch):
    def refuse(path, scale):
        _answer(monkeypatch, LoaderAnswer("scale", reason="r", scale=scale))
        report = ScanReport(path=str(path))
        unread_tensors.check_gguf(path, [], "llama", report, Finding, "medium")
        return report

    split = refuse(tmp_path / "m-00001-of-00002.gguf", ("blk.0.attn_q.weight", "nvfp4", True))
    assert split.verdict == "incomplete" and "cannot be loaded by the installed llama.cpp" in split.incomplete[0]
    assert "one part of a split model" in split.incomplete[0]
    unusable = refuse(tmp_path / "m.gguf", ("blk.0.attn_q.weight", "Q4_K", False))
    assert unusable.verdict == "incomplete" and "cannot use for that tensor" in unusable.incomplete[0]
    nothing = refuse(write_tiny_llama(tmp_path / "plain.gguf"), ("blk.0.attn_q.weight", "nvfp4", True))
    assert nothing.verdict == "incomplete" and "localm cannot repair this" in nothing.incomplete[0]


def test_the_real_runtime_refuses_the_unrepaired_file_and_accepts_the_repaired_one_with_no_unused_tensor(tmp_path):
    from localm.model_manager import gguf_scale_repair
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    path = write_tiny_llama(tmp_path / "nvfp4.gguf", nvfp4=True)
    refused = unread_tensors.ask_loader(path)
    assert refused.status == "scale" and refused.scale[2] is True
    repaired = tmp_path / "repaired.gguf"
    assert gguf_scale_repair.write_scale_repaired_gguf(path, repaired) == 14
    assert unread_tensors.ask_loader(repaired).status == "accepted"


def test_the_scan_asks_about_the_repaired_copy_when_one_exists(tmp_path, monkeypatch):
    from localm.model_manager import gguf_scale_repair
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    path = write_tiny_llama(tmp_path / "nvfp4.gguf", nvfp4=True)
    repaired = tmp_path / "repaired.gguf"
    gguf_scale_repair.write_scale_repaired_gguf(path, repaired)
    monkeypatch.setattr(gguf_scale_repair, "existing_repaired_copy",
                        lambda src: gguf_scale_repair.RepairedCopy(repaired, 14, False))
    report = model_scan.scan_model_path(path)
    assert report.findings == [] and report.incomplete == [] and report.not_judged == []
    assert any("accepts the tensor table" in line for line in report.checked)


def _quantized_folder(tmp_path, method="awq"):
    import json
    folder = _tiny_llama_folder(tmp_path / "q")
    config = json.loads((folder / "config.json").read_text())
    config["quantization_config"] = {"quant_method": method, "bits": 4}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def test_a_quantized_folder_the_check_cannot_build_is_not_judged_and_not_incomplete(tmp_path, monkeypatch):
    folder = _quantized_folder(tmp_path)
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda f: unread_tensors.FolderAnswer(
        "failed", reason="ImportError: Loading an AWQ quantized model requires gptqmodel"))
    report = ScanReport(path=str(folder))
    unread_tensors.check_hf_folder(folder, False, report, Finding, "medium")
    assert report.incomplete == [] and "stored quantized (awq)" in report.not_judged[0]
    plain = _tiny_llama_folder(tmp_path / "plain")
    other = ScanReport(path=str(plain))
    unread_tensors.check_hf_folder(plain, False, other, Finding, "medium")
    assert other.incomplete and "could not build" in other.incomplete[0]


def test_the_real_build_of_an_awq_folder_does_not_call_it_incomplete(tmp_path):
    report = model_scan.scan_model_path(_quantized_folder(tmp_path))
    assert report.incomplete == []


def test_the_model_list_summary_carries_the_checks_that_were_not_made(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "run_bounded", lambda *a, **k: _ran(SCALE_ERR))
    path = write_tiny_llama(tmp_path / "nvfp4.gguf", nvfp4=True)
    record = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path))
    summary = model_scan.integrity_summary({model_scan.INTEGRITY_KEY: record}, path)
    assert summary["verdict"] == "partial"
    assert "localm adds the missing scale values" in summary["not_judged"][-1]


def test_stopping_a_child_that_already_exited_does_not_raise():
    import subprocess
    import time
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    until = time.monotonic() + 60
    while install_manifest._alive(proc.pid) and time.monotonic() < until:
        time.sleep(0.05)
    unread_tensors._stop(proc)
    assert proc.returncode == 0


def _runtime_folder(tmp_path, monkeypatch, size=10):
    from localm import setup_llama as sl
    folder = tmp_path / "rt"
    folder.mkdir(exist_ok=True)
    lib = folder / sl._lib_name()
    lib.write_bytes(b"x" * size)
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(folder), "source": "LLAMA_CPP_LIB", "backend": None})
    return lib


def test_the_identity_is_the_runtime_in_use_and_changes_when_its_library_changes(tmp_path, monkeypatch):
    lib = _runtime_folder(tmp_path, monkeypatch)
    first = unread_tensors.loader_identity()
    assert first.startswith("llama.cpp ") and "-/-/10/" in first
    lib.write_bytes(b"y" * 25)
    assert unread_tensors.loader_identity() != first


def test_no_runtime_has_its_own_identity_and_a_new_runtime_makes_the_record_old(tmp_path, monkeypatch):
    from localm import setup_llama as sl
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": None, "source": None, "backend": None})
    assert unread_tensors.loader_identity() == "llama.cpp none"
    path = write_tiny_llama(tmp_path / "ok.gguf")
    record = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path))
    assert record["loader"] == "llama.cpp none"
    entry = {model_scan.INTEGRITY_KEY: record}
    assert model_scan.integrity_state(entry, path)[0] == model_scan.STATE_FRESH
    _runtime_folder(tmp_path, monkeypatch)
    assert model_scan.integrity_state(entry, path)[0] == model_scan.STATE_STALE


def test_a_runtime_whose_library_cannot_be_read_is_not_asked_and_never_counts_as_unchanged(tmp_path, monkeypatch):
    from localm import setup_llama as sl
    monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(tmp_path / "gone"), "source": None,
                                                       "backend": None})
    asked = []
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda p: asked.append(p) or LoaderAnswer("accepted"))
    report = ScanReport(path="m.gguf")
    unread_tensors.check_gguf(tmp_path / "m.gguf", [], "llama", report, Finding, "medium")
    assert asked == [] and report.loader is None
    assert "could not be identified" in report.not_judged[0]
    record = {"loader": "llama.cpp none"}
    assert model_scan._loader_now(record["loader"]) == "unreadable" != record["loader"]


def _rewrite_weights(folder, extra):
    from safetensors.torch import load_file, save_file
    weights = load_file(str(folder / "model.safetensors"))
    weights.update(extra)
    save_file(weights, str(folder / "model.safetensors"), metadata={"format": "pt"})


@pytest.mark.parametrize("name, kind", [
    ("model.layers.0.self_attn.rotary_emb.inv_freq", "float"),
    ("model.layers.0.self_attn.rotary_emb.inv_freq_secret", "float"),
    ("model.layers.7.self_attn.rotary_emb.inv_freq", "rotary"),
    ("model.position_ids", "long"),
])
def test_a_payload_under_a_name_transformers_ignores_is_still_named(tmp_path, name, kind):
    torch = pytest.importorskip("torch")
    folder = _tiny_llama_folder(tmp_path / "m")
    payload = {"float": lambda: torch.randn(262144), "rotary": lambda: torch.ones(4),
               "long": lambda: torch.zeros(1_000_000, dtype=torch.int64)}[kind]()
    _rewrite_weights(folder, {name: payload})
    report = model_scan.scan_model_path(folder)
    assert [f.code for f in report.findings] == ["hf-unread-tensors"] and name in report.findings[0].message


def test_an_old_checkpoint_with_its_own_rotary_buffers_stays_clean(tmp_path):
    torch = pytest.importorskip("torch")
    folder = _tiny_llama_folder(tmp_path / "old")
    _rewrite_weights(folder, {"model.layers.0.self_attn.rotary_emb.inv_freq": torch.ones(4)})
    report = model_scan.scan_model_path(folder)
    assert report.findings == [] and report.not_judged == []


def test_the_weights_another_class_of_the_same_model_takes_are_not_named(tmp_path):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    config = tr.BertConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, architectures=["BertForMaskedLM"])
    folder = tmp_path / "bert"
    tr.BertForMaskedLM(config).save_pretrained(folder)
    full = tr.BertForPreTraining(config).state_dict()
    extra = {k: v.clone() for k, v in full.items() if "pooler" in k or "seq_relationship" in k}
    extra["bert.embeddings.position_ids"] = torch.arange(config.max_position_embeddings)[None]
    _rewrite_weights(folder, extra)
    report = model_scan.scan_model_path(folder)
    assert report.findings == [] and report.not_judged == []
    line = next(c for c in report.checked if "belong to other parts of this model type" in c)
    assert line.startswith("4 weights, ") and "bert.pooler.dense.weight" in line
    assert not any("none is left over" in c for c in report.checked)


@pytest.mark.parametrize("stored, found", [("mask", False), ("noise", True)])
def test_a_stored_attention_mask_is_accepted_only_when_it_is_one(tmp_path, stored, found):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    config = tr.GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=2)
    folder = tmp_path / "gpt2"
    tr.GPT2LMHeadModel(config).save_pretrained(folder)
    mask = torch.ones(16, 16).tril()[None, None] if stored == "mask" else torch.randn(1, 1, 16, 16)
    _rewrite_weights(folder, {"transformer.h.0.attn.bias": mask,
                              "transformer.h.0.attn.masked_bias": torch.tensor(-1e4)})
    report = model_scan.scan_model_path(folder)
    assert bool(report.findings) is found, report.findings


def test_declared_next_token_layers_are_not_checked_rather_than_flagged(tmp_path, monkeypatch):
    path = tmp_path / "moe"
    path.mkdir()
    (path / "config.json").write_text("{}")
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: unread_tensors.FolderAnswer(
        "answered", (), auxiliary=("model.layers.61.mlp.weight",)))
    monkeypatch.setattr(unread_tensors, "transformers_identity", lambda: "transformers test")
    report = ScanReport(path=str(path))
    unread_tensors.check_hf_folder(path, False, report, Finding, "medium")
    assert report.findings == [] and report.checked == []
    assert "next-token prediction layers" in report.not_judged[0]


def test_a_second_file_declaring_the_small_shape_does_not_cover_a_large_tensor(tmp_path):
    torch = pytest.importorskip("torch")
    folder = _tiny_llama_folder(tmp_path / "decoy")
    name = "model.layers.0.self_attn.rotary_emb.inv_freq"
    _rewrite_weights(folder, {name: torch.randn(262144)})
    torch.save({name: torch.ones(4)}, folder / "pytorch_model.bin")
    report = model_scan.scan_model_path(folder)
    assert [f.code for f in report.findings] == ["hf-unread-tensors"] and name in report.findings[0].message


def test_a_label_list_in_the_config_does_not_make_room_for_a_classifier_weight(tmp_path):
    torch = pytest.importorskip("torch")
    import json
    folder = _tiny_llama_folder(tmp_path / "labels")
    config = json.loads((folder / "config.json").read_text())
    config["id2label"] = {str(i): f"l{i}" for i in range(5000)}
    config["label2id"] = {f"l{i}": i for i in range(5000)}
    (folder / "config.json").write_text(json.dumps(config))
    _rewrite_weights(folder, {"score.weight": torch.randn(5000, 16)})
    report = model_scan.scan_model_path(folder)
    assert [f.code for f in report.findings] == ["hf-unread-tensors"]


@pytest.mark.parametrize("name, shape, found", [
    ("model.layers.1.mlp.gate_proj.weight", (16, 16), False),
    ("model.layers.1.payload", (16, 16), True),
    ("model.layers.1.mlp.gate_proj.weight", (512, 512), True),
    ("model.layers.9.mlp.gate_proj.weight", (16, 16), True),
])
def test_a_declared_next_token_layer_holds_only_what_a_layer_holds(tmp_path, name, shape, found):
    torch = pytest.importorskip("torch")
    import json
    folder = _tiny_llama_folder(tmp_path / "mtp")
    config = json.loads((folder / "config.json").read_text())
    config["num_nextn_predict_layers"] = 1000
    (folder / "config.json").write_text(json.dumps(config))
    _rewrite_weights(folder, {name: torch.zeros(shape)})
    report = model_scan.scan_model_path(folder)
    assert bool(report.findings) is found, (report.findings, report.not_judged)
    assert bool(report.not_judged) is not found


def test_the_buffers_older_versions_stored_are_accepted(tmp_path):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    neox = tr.GPTNeoXConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                            intermediate_size=16, max_position_embeddings=16)
    folder = tmp_path / "neox"
    tr.GPTNeoXForCausalLM(neox).save_pretrained(folder)
    _rewrite_weights(folder, {"gpt_neox.layers.0.attention.bias": torch.ones(16, 16).tril().bool()[None, None],
                              "gpt_neox.layers.0.attention.masked_bias": torch.tensor(-1e9)})
    assert model_scan.scan_model_path(folder).findings == []
    t5 = tr.T5Config(vocab_size=32, d_model=16, d_ff=16, num_layers=2, num_heads=2, d_kv=8)
    other = tmp_path / "t5"
    tr.T5ForConditionalGeneration(t5).save_pretrained(other)
    _rewrite_weights(other, {"decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight":
                             torch.zeros(t5.relative_attention_num_buckets, t5.num_heads)})
    assert model_scan.scan_model_path(other).findings == []


def _exl_names(method, state):
    """*state* (``{name: shape}``) with every layer's matrix stored the way EXL2 or EXL3 stores it."""
    out = {}
    for name, shape in state.items():
        if len(shape) != 2 or not name.endswith("_proj.weight"):
            out[name] = shape
            continue
        layer, (tall, wide) = name.removesuffix(".weight"), shape
        if method == "exl3":
            out |= {f"{layer}.trellis": (wide // 16, tall // 16, 16), f"{layer}.suh": (wide,), f"{layer}.svh": (tall,)}
        else:
            out |= {f"{layer}.q_weight": (4, tall), f"{layer}.q_scale": (1, tall // 8), f"{layer}.q_scale_max": (1,),
                    f"{layer}.q_groups": (wide // 16,), f"{layer}.q_invperm": (wide,)}
    return out


@pytest.mark.parametrize("method", ["exl2", "exl3"])
@pytest.mark.parametrize("moe", [False, True])
def test_the_real_build_of_an_exl_folder_is_silent_when_whole_and_names_damage(tmp_path, method, moe):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from safetensors.torch import save_file
    common = dict(hidden_size=32, num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=1,
                  intermediate_size=64, vocab_size=64, tie_word_embeddings=False)
    config = (tr.Qwen3MoeConfig(moe_intermediate_size=32, num_experts=2, num_experts_per_tok=1, head_dim=16, **common)
              if moe else tr.LlamaConfig(**common))
    model_class = tr.Qwen3MoeForCausalLM if moe else tr.LlamaForCausalLM
    model_class(config).save_pretrained(tmp_path / "plain")
    from safetensors import safe_open
    with safe_open(str(tmp_path / "plain" / "model.safetensors"), framework="pt") as plain:
        state = {name: tuple(plain.get_slice(name).get_shape()) for name in plain.keys()}
    stored = _exl_names(method, state)
    saved = json.loads((tmp_path / "plain" / "config.json").read_text())
    saved["quantization_config"] = {"quant_method": method}

    def scan(label, shapes):
        folder = tmp_path / label
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(saved))
        save_file({name: torch.zeros(shape, dtype=torch.float16) for name, shape in shapes.items()},
                  str(folder / "model.safetensors"), metadata={"format": "pt"})
        return model_scan.scan_model_path(folder)

    whole = scan("whole", stored)
    assert whole.findings == [] and whole.incomplete == []
    assert any("none is left over" in line for line in whole.checked)
    part = next(name for name in stored if name.endswith((".svh", ".q_scale")))
    cut = scan("cut", {name: shape for name, shape in stored.items() if name != part})
    assert [f.code for f in cut.findings] == ["hf-missing-tensors"]
    assert part.rsplit(".", 1)[0] in cut.findings[0].message
    extra = scan("extra", {**stored, "model.layers.0.hidden.weight": (8,)})
    assert [f.code for f in extra.findings] == ["hf-unread-tensors"]
    whole_layer = part.rsplit(".", 1)[0]
    gone = scan("gone", {name: shape for name, shape in stored.items() if not name.startswith(whole_layer + ".")})
    assert [f.code for f in gone.findings] == ["hf-missing-tensors"]
