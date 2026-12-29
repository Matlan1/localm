# SPDX-License-Identifier: AGPL-3.0-or-later
"""The overview of a scan of all models (diagnostics.check_model_integrity): what needs
attention first, one line for everything with nothing found, and what was not checked. And
the sentence under one model that says what it is and which check it did not get."""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

import pytest

from localm import diagnostics
from localm.config import load_registry, update_registry
from localm.model_manager import gguf_dead_bytes, model_scan, unread_tensors
from localm.model_manager.template_lint import (
    SKIP_BAD_LLAMA, SKIP_FORMAT, SKIP_NO_LLAMA, SKIP_NO_TRANSFORMERS, SKIP_OLD_LLAMA, SKIP_OLD_TRANSFORMERS,
    SKIP_UNUSED, Finding, ScanReport)
from tests.conftest import make_console_wide_and_plain
from tests.test_gguf_integrity_scan import _STR, _register, _s, basic_tensors, write_gguf
from tests.test_weight_integrity_scan import TENSORS, write_ckpt, write_st

HOW = "which ones: localm list, column Scan; more about one: localm scan NAME"
UNTOLD = ("checked in part: for image, video and music models, projectors and a few other kinds localm "
          "cannot tell whether a file holds weights that nothing uses.")


def _clean():
    return {"verdict": "clean", "skipped": []}


def _partly(*skipped):
    return {"verdict": "partial", "skipped": list(skipped), "not_judged": ["n"] * len(skipped)}


def _found(severity="high"):
    return {"verdict": "findings", "severity": severity, "finding_count": 1, "findings": [{"message": "hidden data"}]}


def _overview(monkeypatch, **records):
    monkeypatch.setattr(model_scan, "scan_registered",
                        lambda **k: [([name], None, rec) for name, rec in records.items()])
    monkeypatch.setattr(model_scan, "not_covered", lambda: [])
    monkeypatch.setattr(model_scan, "not_found", lambda: [])
    return diagnostics.check_model_integrity()


def test_with_nothing_found_the_first_line_says_so_and_that_nothing_is_to_be_done(monkeypatch):
    result = _overview(monkeypatch, a=_partly(SKIP_UNUSED), b=_clean(), c=_partly(SKIP_UNUSED))
    assert [f.text for f in result.findings] == [
        "nothing found in 3 models, 2 of them checked only in part. Nothing to do.", UNTOLD]
    assert result.findings[-1].hints == (HOW,) and result.findings[-1].info
    assert result.status == "ok" and result.summary == result.findings[0].text


def test_models_that_got_every_check_need_no_second_line(monkeypatch):
    assert [f.text for f in _overview(monkeypatch, a=_clean(), b=_clean()).findings] == [
        "nothing found in 2 models. Nothing to do."]
    assert [f.text for f in _overview(monkeypatch, a=_clean()).findings] == [
        "nothing found in 1 model. Nothing to do."]
    assert _overview(monkeypatch, a=_partly(SKIP_UNUSED)).findings[0].text == (
        "nothing found in 1 model, checked only in part. Nothing to do.")


def test_what_needs_attention_stands_first_whatever_the_models_are_called(monkeypatch):
    result = _overview(monkeypatch, a=_partly(SKIP_UNUSED), b={**_found(), "acknowledged": "2026-12-01"},
                       c=_clean(), d={"verdict": "incomplete", "incomplete": ["the file ended early"]},
                       e=_found("medium"), z=_found())
    assert [(f.status, f.info) for f in result.findings] == [
        ("fail", False), ("warn", False), ("warn", False), ("ok", True), ("ok", False), ("ok", True)]
    assert result.findings[0].text == "model z: the integrity scan found 1 problem: hidden data"
    assert "found 1 thing to check: hidden data" in result.findings[2].text
    assert result.findings[3].text == "model b: 1 integrity finding kept as it is (acknowledged 2026-12-01)"
    assert "localm scan z --keep-anyway" in result.findings[0].hints[0]
    assert result.findings[4].text == "nothing found in 2 other models, 1 of them checked only in part."
    assert result.status == "fail" and result.summary == result.findings[0].text


@pytest.mark.parametrize("record", [_found(), _found("medium"), {"verdict": "incomplete", "incomplete": ["x"]}])
def test_nothing_to_do_is_never_said_beside_a_problem(monkeypatch, record):
    result = _overview(monkeypatch, a=_clean(), b=record)
    assert not any("Nothing to do" in f.text for f in result.findings)


@pytest.mark.parametrize("code, why, command", [
    (SKIP_NO_LLAMA, "is not installed", "localm setup-llama"),
    (SKIP_BAD_LLAMA, "could not be used", "localm doctor"),
])
def test_a_runtime_that_could_not_be_asked_is_one_warning_with_a_command(monkeypatch, code, why, command):
    result = _overview(monkeypatch, a=_partly(code), b=_partly(code), c=_clean())
    assert result.findings[0].status == "warn" and command in result.findings[0].hints[0]
    assert result.findings[0].text == ("2 models were not checked for weights that nothing uses, because the "
                                       f"llama.cpp runtime {why}")
    assert result.findings[1].text == "nothing found in 3 models, 2 of them checked only in part."
    assert len(result.findings) == 2


def test_a_model_that_lacks_two_checks_is_counted_once_and_named_for_both(monkeypatch):
    result = _overview(monkeypatch, a=_partly(SKIP_FORMAT + "PQ2_0", SKIP_UNUSED),
                       b=_partly(SKIP_FORMAT + "Q8_K", SKIP_FORMAT + "PQ2_0"), c=_partly(SKIP_NO_TRANSFORMERS))
    assert [f.text for f in result.findings] == [
        "nothing found in 3 models, 3 of them checked only in part.", UNTOLD,
        "1 model was not checked for weights that nothing uses, because transformers is not installed or "
        "could not be used.",
        "some weights of 2 models were not searched for hidden data: localm has no check for their format "
        "(PQ2_0, Q8_K)."]
    assert [bool(f.hints) for f in result.findings] == [False, False, False, True]


@pytest.mark.parametrize("code, loader, helps", [
    (SKIP_OLD_LLAMA, "llama.cpp", " An update of localm can bring a newer llama.cpp."),
    (SKIP_OLD_TRANSFORMERS, "transformers", ""),
])
def test_a_model_too_new_for_its_loader_is_named_with_what_helps(monkeypatch, code, loader, helps):
    def _line(count):
        result = _overview(monkeypatch, **{f"m{i}": _partly(code) for i in range(count)})
        assert result.status == "ok" and result.findings[1].info and len(result.findings) == 2
        assert ("Nothing to do." in result.findings[0].text) is not bool(helps)
        assert bool(result.findings[1].hints) is (count > 3)
        return result.findings[1].text
    uses = f"not checked for weights that nothing uses, because the installed {loader} does not support"
    assert _line(1) == f"m0 was {uses} it yet.{helps}"
    assert _line(3) == f"m0, m1, m2 were {uses} them yet.{helps}"
    assert _line(4) == f"4 models were {uses} them yet.{helps}"


def test_a_gguf_llama_cpp_does_not_know_yet_is_told_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda path: unread_tensors.LoaderAnswer("unknown_model", reason="r"))
    report = model_scan.scan_model_path(write_gguf(tmp_path / "m.gguf", basic_tensors()))
    assert report.skipped == [SKIP_OLD_LLAMA]


def test_a_file_with_two_names_is_one_model_in_the_sentence_that_names_it(monkeypatch):
    monkeypatch.setattr(model_scan, "scan_registered", lambda **k: [(["alpha", "beta"], None, _partly(SKIP_OLD_LLAMA))])
    texts = [f.text for f in diagnostics.check_model_integrity().findings]
    assert texts[0].startswith("nothing found in 1 model,") and texts[1].startswith("alpha was not checked")


def test_a_long_reason_becomes_one_sentence_and_a_short_one_stays_whole(monkeypatch):
    long = "m: transformers could not build this model (ValidationError: " + "x" * 300 + ")"
    result = _overview(monkeypatch, m={"verdict": "incomplete", "incomplete": [long]})
    assert result.findings[0].text == ("model m: the integrity scan could not check everything: transformers "
                                       "could not build this model")
    assert result.findings[0].hints == ("details: localm scan m",)
    short = "the loader could not read this file (key not found in model: llama.vocab_size)"
    result = _overview(monkeypatch, m={"verdict": "incomplete", "incomplete": [short, "b", "c" * 200, "d", "e"]})
    assert result.findings[0].text.endswith(f"everything: {short}; b; {'c' * 120}...; and 2 more")


def test_only_the_parentheses_that_end_a_long_reason_are_left_out(monkeypatch):
    note = "part (1).safetensors: tensor dtypes are not known (" + "D(1), " * 40 + "(x))"
    result = _overview(monkeypatch, m={"verdict": "incomplete", "incomplete": [note]})
    assert result.findings[0].text.endswith("everything: part (1).safetensors: tensor dtypes are not known")


def test_a_registered_model_whose_file_is_not_there_is_named_as_not_checked(tmp_path, loader_accepts):
    _register("here", write_gguf(tmp_path / "here.gguf", basic_tensors()))
    _register("lost", tmp_path / "lost.gguf")
    result = diagnostics.check_model_integrity()
    assert [f.text for f in result.findings] == [
        "1 model was not checked, because the files were not found: lost", "nothing found in 1 other model."]
    assert result.status == "warn"


def test_what_the_page_shows_under_a_line_is_kept_between_processes():
    line = diagnostics.Finding("ok", "t", hints=("h",), info=True, page={"kind": "models", "box": [{"names": ["a"]}]})
    assert diagnostics.Finding.from_dict(json.loads(json.dumps(line.as_dict()))) == line


# ------------------------------------------------------------------ #
#  Under one model                                                    #
# ------------------------------------------------------------------ #

def _arch(value):
    return (_s("general.architecture") + struct.pack("<I", _STR) + _s(value),)


ACE = "of the ACE-Step music generation model"


@pytest.mark.parametrize("kvs, says", [
    (_arch("clip"), "is a projector (it lets a language model see or hear)"),
    ((_s("general.type") + struct.pack("<I", _STR) + _s("adapter"),), "is an adapter (it changes how another model answers)"),
    (_arch("flux"), "is an image or video generation model"),
    (_arch("acestep-text-enc"), f"is the text encoder {ACE}"),
    (_arch("acestep-lm"), f"is the planner {ACE}"),
    (_arch("acestep-vae"), f"is the VAE {ACE}"),
    (_arch("acestep-dit"), f"is the diffusion model {ACE}"),
])
def test_a_gguf_file_llama_cpp_does_not_load_is_called_what_it_is(tmp_path, kvs, says):
    report = model_scan.scan_model_path(write_gguf(tmp_path / "m.gguf", [], extra_kvs=kvs))
    assert report.not_judged == [f"m.gguf {says}; {unread_tensors.CANNOT_TELL}"]
    assert report.skipped == [SKIP_UNUSED] and report.verdict == "partial"


def test_a_gguf_file_that_names_no_architecture_gets_no_reassuring_guess(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(8))
    report = model_scan.scan_model_path(path)
    assert report.not_judged == [
        f"m.gguf does not say what kind of model it is (no general.architecture); {unread_tensors.CANNOT_TELL}"]


UNRECOGNIZED = unread_tensors.FolderAnswer("failed", reason="ValueError: Unrecognized model in D:/x. Should have a `model_type`")


@pytest.mark.parametrize("config, says", [
    ({"_class_name": "ACEStepTransformer2DModel"}, f"is the diffusion model {ACE}"),
    ({"_class_name": "AutoencoderDC", "in_channels": 2}, f"is the VAE {ACE}"),
    ({"_class_name": "ADaMoSHiFiGANV1"}, f"is the vocoder {ACE}"),
    ({"_class_name": "AutoencoderKL"}, "is the VAE of an image, video or music model"),
])
def test_a_part_of_a_media_model_is_not_called_a_type_transformers_does_not_know_yet(tmp_path, monkeypatch, config, says):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: UNRECOGNIZED)
    write_st(tmp_path / "part" / "diffusion_pytorch_model.safetensors", TENSORS)
    (tmp_path / "part" / "config.json").write_text(json.dumps(config))
    report = model_scan.scan_model_path(tmp_path / "part")
    assert report.not_judged == [f"part {says}; {unread_tensors.CANNOT_TELL}"] and report.skipped == [SKIP_UNUSED]


def test_a_class_name_localm_does_not_know_earns_no_explanation(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: UNRECOGNIZED)
    write_st(tmp_path / "x" / "model.safetensors", TENSORS)
    (tmp_path / "x" / "config.json").write_text('{"_class_name": "Whatever"}')
    report = model_scan.scan_model_path(tmp_path / "x")
    assert "does not know this model type yet" in report.not_judged[0] and report.skipped == [SKIP_OLD_TRANSFORMERS]


def test_a_folder_that_calls_itself_a_media_part_does_not_hide_a_finding(tmp_path):
    write_st(tmp_path / "x" / "model.safetensors", TENSORS, trailing=b"PK\x03\x04" + bytes(32))
    (tmp_path / "x" / "config.json").write_text('{"_class_name": "ADaMoSHiFiGANV1"}')
    report = model_scan.scan_model_path(tmp_path / "x")
    assert report.verdict == "findings" and report.not_judged == []


def test_a_single_weight_file_is_checked_in_part(tmp_path):
    for path in (write_st(tmp_path / "ae.safetensors", TENSORS), write_ckpt(tmp_path / "up.pth")):
        report = model_scan.scan_model_path(path)
        assert report.verdict == "partial" and report.skipped == [SKIP_UNUSED]
        assert report.not_judged == [f"{path.name} is a single weight file; {unread_tensors.CANNOT_TELL}"]


def test_a_gguf_inside_a_model_folder_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: unread_tensors.FolderAnswer("answered"))
    write_st(tmp_path / "x" / "model.safetensors", TENSORS)
    (tmp_path / "x" / "config.json").write_text("{}")
    write_gguf(tmp_path / "x" / "extra.gguf", basic_tensors())
    report = model_scan.scan_model_path(tmp_path / "x")
    assert len(report.not_judged) == 1 and report.not_judged[0].startswith("extra.gguf is a GGUF file inside a model folder; whether it holds")


@pytest.mark.parametrize("identity, code", [(unread_tensors.NO_LLAMA, SKIP_NO_LLAMA), ("llama.cpp cpu/b1/2/3", SKIP_BAD_LLAMA)])
def test_not_installed_is_said_only_when_there_is_no_runtime(tmp_path, monkeypatch, identity, code):
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: identity)
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda path: unread_tensors.LoaderAnswer("unavailable", reason="r"))
    report = model_scan.scan_model_path(write_gguf(tmp_path / "m.gguf", basic_tensors(), extra_kvs=_arch("llama")))
    assert report.skipped == [code]


# ------------------------------------------------------------------ #
#  Results an older localm stored                                     #
# ------------------------------------------------------------------ #

def _store_old(name, path, **changes):
    """Register *path* with the result a localm before the ``skipped`` codes stored for it."""
    _register(name, path)
    (_names, _path, rec), = model_scan.scan_registered([name])
    old = {**rec, "scanned_at": "2026-12-10T10:20:30Z", **changes}
    del old["skipped"]
    update_registry(lambda reg: reg[name].__setitem__(model_scan.INTEGRITY_KEY, old))
    return old


def _no_reading(monkeypatch):
    monkeypatch.setattr(model_scan, "_scan_file", lambda *a: pytest.fail("the bytes were read again"))
    monkeypatch.setattr(model_scan, "scan_model_path", lambda *a, **k: pytest.fail("the model was scanned again"))


def test_an_old_result_gets_the_new_sentence_once_without_reading_the_weights_again(tmp_path, monkeypatch):
    path = write_gguf(tmp_path / "p.gguf", [("w", (128,), 142, bytes(34))], extra_kvs=_arch("clip"))
    kept = f"PQ2_0 (34 B): {gguf_dead_bytes.NO_RULE}"
    old = _store_old("p", path, not_judged=[kept, "p.gguf: this file is a projector; the tensors its loader ..."])
    _no_reading(monkeypatch)
    (_n, _p, rec), = model_scan.scan_registered()
    assert rec["not_judged"][0] == kept and "is a projector (it lets" in rec["not_judged"][1]
    assert rec["skipped"] == [SKIP_FORMAT + "PQ2_0", SKIP_UNUSED] and len(rec["not_judged"]) == 2
    assert (rec["stamp"], rec["scanned_at"]) == (old["stamp"], old["scanned_at"])
    assert load_registry()["p"][model_scan.INTEGRITY_KEY] == rec
    monkeypatch.setattr(model_scan, "_check_unused", lambda *a: pytest.fail("asked a second time"))
    assert model_scan.scan_registered()[0][2] == rec


def test_an_old_clean_result_of_a_single_weight_file_no_longer_claims_every_check(tmp_path, monkeypatch):
    _store_old("ae", write_st(tmp_path / "ae.safetensors", TENSORS), verdict="clean", not_judged=[])
    _no_reading(monkeypatch)
    assert model_scan.scan_registered()[0][2]["verdict"] == "partial"


def test_an_old_clean_result_of_a_folder_with_a_gguf_inside_no_longer_claims_every_check(tmp_path, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: unread_tensors.FolderAnswer("answered"))
    for name in ("both", "plain"):
        write_st(tmp_path / name / "model.safetensors", TENSORS)
        (tmp_path / name / "config.json").write_text("{}")
    write_gguf(tmp_path / "both" / "extra.gguf", basic_tensors())
    for name in ("both", "plain"):
        _store_old(name, tmp_path / name, verdict="clean", not_judged=[])
    _no_reading(monkeypatch)
    assert {n[0]: rec["verdict"] for n, _p, rec in model_scan.scan_registered()} == {"both": "partial", "plain": "clean"}


def test_an_old_result_its_loader_cannot_finish_now_is_asked_about_once(tmp_path, monkeypatch):
    answers = [unread_tensors.FolderAnswer("answered"),
               unread_tensors.FolderAnswer("stopped", reason="it took longer than 300 seconds")]
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: answers.pop(0))
    write_st(tmp_path / "big" / "model.safetensors", TENSORS)
    (tmp_path / "big" / "config.json").write_text("{}")
    _store_old("big", tmp_path / "big", verdict="partial", not_judged=["big: not compared"])
    _no_reading(monkeypatch)
    (_n, _p, rec), = model_scan.scan_registered()
    assert rec["verdict"] == "incomplete" and rec["skipped"] == [] and answers == []
    assert model_scan.scan_registered()[0][2] == rec


@pytest.mark.parametrize("status, skipped, verdict", [("unavailable", [SKIP_BAD_LLAMA], "partial"), ("accepted", [], "clean")])
def test_a_runtime_that_could_not_be_used_is_asked_again_by_the_next_scan(tmp_path, monkeypatch, status, skipped, verdict):
    answers = [unread_tensors.LoaderAnswer("unavailable", reason="r"), unread_tensors.LoaderAnswer(status, reason="r")]
    monkeypatch.setattr(unread_tensors, "loader_identity", lambda: "llama.cpp cpu/b1/2/3")
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda path: answers.pop(0))
    _register("m", write_gguf(tmp_path / "m.gguf", basic_tensors()))
    assert model_scan.scan_registered()[0][2]["skipped"] == [SKIP_BAD_LLAMA]
    _no_reading(monkeypatch)
    (_n, _p, rec), = model_scan.scan_registered()
    assert (rec["skipped"], rec["verdict"], answers) == (skipped, verdict, [])
    assert load_registry()["m"][model_scan.INTEGRITY_KEY] == rec


def test_a_folder_transformers_could_not_be_asked_about_is_asked_again(tmp_path, monkeypatch):
    answers = [unread_tensors.FolderAnswer("unavailable", reason="no torch"), unread_tensors.FolderAnswer("answered")]
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda folder: answers.pop(0))
    write_st(tmp_path / "x" / "model.safetensors", TENSORS)
    (tmp_path / "x" / "config.json").write_text("{}")
    _register("x", tmp_path / "x")
    assert model_scan.scan_registered()[0][2]["skipped"] == [SKIP_NO_TRANSFORMERS]
    _no_reading(monkeypatch)
    assert model_scan.scan_registered()[0][2]["verdict"] == "clean" and answers == []


@pytest.mark.parametrize("newer, shown", [("findings", "findings"), ("incomplete", "incomplete"), ("pending", "partial")])
def test_a_result_another_scan_stored_meanwhile_is_not_overwritten(tmp_path, monkeypatch, newer, shown):
    path = write_st(tmp_path / "ae.safetensors", TENSORS)
    _store_old("ae", path, verdict="clean", not_judged=[])
    stamp = model_scan.file_stamp(path)
    record = {
        "findings": model_scan.result_record(ScanReport(path="x", findings=[Finding("c", "high", "hidden")]), stamp),
        "incomplete": model_scan.result_record(ScanReport(path="x", incomplete=["stopped"]), stamp),
        "pending": model_scan.pending_record(stamp),
    }[newer]
    real = model_scan._with_loader_asked

    def _meanwhile(rec, p):
        model_scan._store(["ae"], load_registry(), record)
        return real(rec, p)
    monkeypatch.setattr(model_scan, "_with_loader_asked", _meanwhile)
    assert model_scan.scan_registered()[0][2]["verdict"] == shown
    assert load_registry()["ae"][model_scan.INTEGRITY_KEY] == record


def test_a_finding_of_the_renewed_result_is_shown_before_an_unfinished_one_under_another_name(tmp_path, monkeypatch):
    path = write_st(tmp_path / "ae.safetensors", TENSORS)
    _store_old("a", path, verdict="clean", not_judged=[])
    _register("b", path)
    stamp = model_scan.file_stamp(path)
    unfinished = model_scan.result_record(ScanReport(path="x", incomplete=["stopped"]), stamp)
    model_scan._store(["b"], load_registry(), unfinished)
    monkeypatch.setattr(model_scan, "_check_unused",
                        lambda path, parts, report: report.findings.append(Finding("c", "medium", "unread")))
    assert model_scan.scan_registered()[0][2]["verdict"] == "findings"
    stored = load_registry()
    assert stored["a"][model_scan.INTEGRITY_KEY]["verdict"] == "findings"
    assert stored["b"][model_scan.INTEGRITY_KEY] == unfinished


def test_a_file_replaced_while_its_old_result_is_renewed_is_scanned_in_full(tmp_path, monkeypatch):
    path = write_st(tmp_path / "ae.safetensors", TENSORS)
    _store_old("ae", path, verdict="clean", not_judged=[])
    real = model_scan._with_loader_asked

    def _replaced(rec, p):
        write_st(path, TENSORS, trailing=b"PK\x03\x04" + bytes(32))
        return real(rec, p)
    monkeypatch.setattr(model_scan, "_with_loader_asked", _replaced)
    assert model_scan.scan_registered()[0][2]["verdict"] == "findings"


def test_an_old_result_with_a_finding_or_a_full_check_is_left_as_it_is(tmp_path, monkeypatch, loader_accepts):
    red = _store_old("red", write_gguf(tmp_path / "r.gguf", basic_tensors(), trailing=b"MZ" + bytes(64)))
    clean = _store_old("clean", write_gguf(tmp_path / "c.gguf", basic_tensors()))
    assert (red["verdict"], clean["verdict"]) == ("findings", "clean")
    _no_reading(monkeypatch)
    monkeypatch.setattr(model_scan, "_check_unused", lambda *a: pytest.fail("the loader was asked again"))
    assert {n[0]: rec for n, _p, rec in model_scan.scan_registered()} == {"red": red, "clean": clean}


# ------------------------------------------------------------------ #
#  localm scan                                                        #
# ------------------------------------------------------------------ #

def test_the_scan_of_all_models_ends_with_the_names_that_need_attention(tmp_path, cli_runner, monkeypatch, loader_accepts):
    from localm import cli
    make_console_wide_and_plain(monkeypatch)
    _register("good", write_gguf(tmp_path / "g.gguf", basic_tensors()))
    assert cli_runner.invoke(cli.main, ["scan"]).output.rstrip().endswith("1 model scanned; none needs attention")
    _register("evil", write_gguf(tmp_path / "e.gguf", basic_tensors(), trailing=b"MZ" + bytes(64)))
    _register("lost", tmp_path / "lost.gguf")
    result = cli_runner.invoke(cli.main, ["scan"])
    assert result.exit_code == 1
    assert result.output.rstrip().endswith("2 models scanned; 1 needs attention: evil\n"
                                           "! not checked, because the files were not found: lost")


# ------------------------------------------------------------------ #
#  What the page shows under a line                                   #
# ------------------------------------------------------------------ #

def _pages(result):
    return [(f.page.get("kind"), f.page.get("box")) for f in result.findings if f.page]


def test_every_finding_of_a_model_folds_out_with_the_serious_ones_first(monkeypatch):
    found = {"verdict": "findings", "severity": "high", "finding_count": 5, "findings": [
        {"severity": "medium", "message": "a web address"}, {"severity": "high", "message": "a program"},
        {"severity": "high", "message": "hidden text"}]}
    monkeypatch.setattr(model_scan, "scan_registered", lambda **k: [
        (["m", "m2"], None, found), (["kept"], None, {**found, "finding_count": 3, "acknowledged": "2026-12-01"})])
    monkeypatch.setattr(model_scan, "not_covered", lambda: [])
    monkeypatch.setattr(model_scan, "not_found", lambda: [])
    result = diagnostics.check_model_integrity()
    lines = ["a program", "hidden text", "a web address"]
    assert result.findings[0].page["text"] == "the integrity scan found 5 problems: a program"
    assert result.findings[0].text.endswith("found 5 problems: a web address")
    assert _pages(result) == [("problem", [{"text": x} for x in [*lines, "and 2 more"]]),
                              ("kept", [{"text": x} for x in lines])]
    assert result.findings[0].page["model"]["names"] == ["m", "m2"]


@pytest.mark.parametrize("record, kind", [
    (_found(), "problem"), (_found("medium"), "check"), ({"verdict": "incomplete", "incomplete": ["m: short"]}, "incomplete")])
def test_a_line_that_says_everything_has_nothing_to_fold_out(monkeypatch, record, kind):
    assert _pages(_overview(monkeypatch, m=record)) == [(kind, [])]


def test_the_whole_reason_of_an_unfinished_check_folds_out(monkeypatch):
    long = "transformers could not build this model (ValidationError: " + "x" * 300 + ")"
    result = _overview(monkeypatch, m={"verdict": "incomplete", "incomplete": ["m: " + long]})
    assert _pages(result) == [("incomplete", [{"text": long}])]


def test_the_models_checked_in_part_stand_under_their_reason_which_is_said_once(tmp_path, monkeypatch):
    def _rec(*lines, codes=(SKIP_UNUSED,)):
        return {"verdict": "partial", "skipped": list(codes), "not_judged": list(lines)}
    tail = f"; {unread_tensors.CANNOT_TELL}"
    monkeypatch.setattr(model_scan, "scan_registered", lambda **k: [
        (["see"], tmp_path / "see.gguf", _rec(f"see.gguf is a projector{tail}")),
        (["odd"], tmp_path / "odd.gguf", _rec("Q9 (1 GiB): no rule", "odd.gguf: its loader is unknown",
                                              codes=(SKIP_FORMAT + "Q9", SKIP_UNUSED))),
        (["ear", "ear2"], tmp_path / "x.gguf", _rec(f"x.gguf is a projector{tail}"))])
    monkeypatch.setattr(model_scan, "not_covered", lambda: [])
    monkeypatch.setattr(model_scan, "not_found", lambda: [])
    assert _pages(diagnostics.check_model_integrity()) == [
        ("models", [{"text": "a projector", "names": ["see", "ear"]}, {"text": "its loader is unknown", "names": ["odd"]}]),
        ("models", [{"text": "Q9", "names": ["odd"]}])]


@pytest.mark.parametrize("which, kind", [("not_found", "missing"), ("not_covered", "models")])
def test_up_to_three_models_are_named_and_more_fold_out(monkeypatch, which, kind):
    def _page(names):
        _overview(monkeypatch, ok=_clean())
        monkeypatch.setattr(model_scan, which, lambda: names)
        return next(f.page for f in diagnostics.check_model_integrity().findings if f.page)
    few, many = _page(["a", "b", "c"]), _page(["a", "b", "c", "d"])
    assert few["kind"] == kind and few["text"].endswith(": a, b, c") and "box" not in few
    assert many["box"] == [{"names": ["a", "b", "c", "d"]}] and "a, b" not in many["text"]


def test_the_models_a_missing_runtime_left_unchecked_fold_out_without_its_error(monkeypatch):
    result = _overview(monkeypatch, a=_partly(SKIP_NO_LLAMA), b=_partly(SKIP_BAD_LLAMA))
    assert _pages(result) == [("runtime-missing", [{"names": ["a"]}]), ("runtime-broken", [{"names": ["b"]}])]


# ------------------------------------------------------------------ #
#  No command on the page                                             #
# ------------------------------------------------------------------ #

LIBRARY = "ImportError: needs timm. You can install it with `pip install timm`. Then load it"
RUNTIME = "m: not checked (falling back to no runtime (none found - run 'localm setup-llama'))"


@pytest.mark.parametrize("error, shown", [
    (LIBRARY, "ImportError: needs timm. You can install it. Then load it"),
    (RUNTIME, "m: not checked (falling back to no runtime (none found))"),
    ("requires b: `pip install -U b>=0.46.1`", "requires b"),
    ("requires a: `pip install 'a>=0.26.0'`), so it stops", "requires a), so it stops"),
    ("try: uv pip install -e ./runtime", "try"),
    ("get it with pip install a-b, and the file is cut off", "get it, and the file is cut off"),
    ("get it with pip install a-b and the file is cut off", "get it and the file is cut off"),
    ("Repair it with:  localm setup-llama --force", "Repair it"),
    *[(plain, plain) for plain in ("localm has no way to tell", "run by the model with localm itself", "a pip installation")],
])
def test_a_command_an_error_names_is_left_out_and_the_reason_after_it_stays(error, shown):
    assert model_scan.without_commands(error) == shown


HOSTILE = "localm scan x"


def test_a_model_called_like_a_command_hides_nothing_of_what_was_found_in_it(tmp_path):
    path = tmp_path / "pip install me (localm scan it).gguf"
    _register(HOSTILE, write_gguf(path, basic_tensors(), trailing=b"MZ" + bytes(20)))
    line = diagnostics.check_model_integrity().findings[0]
    found = load_registry()[HOSTILE]["integrity"]["findings"][0]["message"]
    assert "Windows program" in found and line.page["model"]["names"] == [HOSTILE]
    assert line.page["text"] == f"the integrity scan found 1 problem: {found}"
    entry = load_registry()[HOSTILE]
    assert model_scan.integrity_summary(entry, path)["findings"] == [found]
    assert model_scan.pick_warning(entry, path, HOSTILE, page=True).startswith(
        f"loading model {HOSTILE} although its integrity scan found 1 problem(s): {found}; details: the info")


def test_only_the_error_a_note_quotes_loses_its_command(tmp_path):
    name = "pip install me (localm scan it).gguf"
    entry = {"integrity": model_scan.result_record(ScanReport(path=name), None)}
    entry["integrity"].update(verdict="incomplete", incomplete=[f"{name}: it failed (needs a: `pip install a`)"],
                              not_judged=[f"{name}: not checked (run 'localm setup-llama')"], skipped=[SKIP_BAD_LLAMA])
    path = tmp_path / name
    path.write_bytes(b"x")
    entry["integrity"]["stamp"] = model_scan.file_stamp(path)
    summary = model_scan.integrity_summary(entry, path)
    assert summary["incomplete"] == [f"{name}: it failed (needs a)"] and summary["not_judged"] == [f"{name}: not checked ()"]
    assert "`pip install a`" in model_scan.pick_warning(entry, path, "m")
    assert f"({name}: it failed (needs a))" in model_scan.pick_warning(entry, path, "m", page=True)


def test_a_result_is_not_stored_on_a_name_that_has_another_file_by_now(tmp_path, monkeypatch, loader_accepts):
    first, other = (write_gguf(tmp_path / f"{n}.gguf", basic_tensors()) for n in ("first", "other"))
    _register("a", first)
    model_scan.scan_registered()
    _register("b", first)
    real = model_scan._store_or_warn

    def _moved(names, seen, record):
        _register("b", other)
        real(names, seen, record)
    monkeypatch.setattr(model_scan, "_store_or_warn", _moved)
    model_scan.scan_registered()
    assert load_registry()["b"].get("integrity") is None and load_registry()["a"]["integrity"]["verdict"] == "clean"


def test_a_result_one_name_of_a_file_has_is_stored_for_its_other_names(tmp_path):
    path = write_gguf(tmp_path / "two.gguf", basic_tensors(), trailing=b"MZ" + bytes(20))
    _register("late", path)
    model_scan.scan_registered()
    _register("early", path)
    model_scan.scan_registered(use_stored=True)
    stored = load_registry()
    assert stored["early"]["integrity"]["verdict"] == "findings"
    assert stored["early"]["integrity"] == stored["late"]["integrity"]


def _commands(text):
    from localm.cli import main
    return [c for c in main.commands if re.search(rf"\blocalm {re.escape(c)}\b", text)] + re.findall(r"--[a-z][a-z-]+", text)


def test_no_text_of_the_scan_in_any_language_of_the_page_names_a_command():
    static = Path(diagnostics.__file__).parent / "plugins" / "gui" / "static"
    texts = {"en": dict(re.findall(r'"([\w.-]+)":\s*"((?:[^"\\]|\\.)*)"', (static / "app/i18n-en.js").read_text("utf-8")))}
    texts.update({lang: json.loads((static / f"i18n/{lang}.json").read_text("utf-8")) for lang in ("de", "es", "fr")})
    for lang, catalog in texts.items():
        mine = {k: v for k, v in catalog.items()
                if k.startswith(("models.integrity.", "models.scanPick.", "settings.diagnostics.scan",
                                  "settings.field.modelsShowScanMarks.", "settings.field.modelsShowUnsafeFlag."))}
        assert len(mine) > 50, lang
        assert {k: found for k, v in mine.items() if (found := _commands(v))} == {}, lang
    assert _commands("run localm scan x --sanitize") == ["scan", "--sanitize"]


def test_no_line_of_the_report_as_the_page_reads_it_names_a_command(monkeypatch):
    _overview(monkeypatch, a=_found(), b=_found("medium"), c={**_found(), "acknowledged": "x"},
              d={"verdict": "incomplete", "incomplete": ["x"]}, e=_partly(SKIP_UNUSED), f=_partly(SKIP_NO_LLAMA),
              g=_partly(SKIP_BAD_LLAMA), h=_partly(SKIP_OLD_LLAMA), i=_partly(SKIP_FORMAT + "Q9"))
    monkeypatch.setattr(model_scan, "not_covered", lambda: ["u"])
    monkeypatch.setattr(model_scan, "not_found", lambda: list("wxyz"))
    findings = diagnostics.check_model_integrity().findings
    assert len(findings) == 12 and all(f.page or not (f.hints or f.note) for f in findings)
    assert [f.text for f in findings if _commands(f.text + json.dumps(f.page))] == []


def test_the_log_of_a_download_on_the_page_names_no_command(tmp_path, monkeypatch, capsys):
    make_console_wide_and_plain(monkeypatch)
    monkeypatch.setenv("LOCALM_PROGRESS_JSON", "1")
    model_scan.print_report("m", {"verdict": "findings", "severity": "high", "finding_count": 2, "findings": [
        {"code": "gguf-padding", "severity": "high", "message": "hidden data"},
        {"code": "template-url", "severity": "high", "message": "a web address"}],
        "incomplete": [f"m: it failed ({LIBRARY})"], "not_judged": [RUNTIME]})
    monkeypatch.setattr(model_scan, "scan_registered", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(model_scan, "changed_since", lambda snapshot: ["m"])
    model_scan.scan_after_change({})
    out = capsys.readouterr().out
    assert "remove the model" in out and "click Run model scan in Settings > System" in out
    assert "none found" in out and "needs timm" in out
    assert _commands(out) == [] and "pip install" not in out


# ------------------------------------------------------------------ #
#  One model scanned again                                            #
# ------------------------------------------------------------------ #

def _count_reads(monkeypatch):
    read = []
    real = model_scan.scan_model_path
    monkeypatch.setattr(model_scan, "scan_model_path", lambda p, progress=None: read.append(p.name) or real(p, progress))
    return read


def test_only_the_named_model_is_read_anew_under_all_its_names(tmp_path, monkeypatch, loader_accepts):
    _register("other", write_gguf(tmp_path / "other.gguf", basic_tensors()))
    path = write_gguf(tmp_path / "m.gguf", basic_tensors())
    _register("m", path)
    _register("m2", path)
    model_scan.scan_registered()
    unfinished = model_scan.result_record(ScanReport(path="x", incomplete=["it stopped"]), model_scan.file_stamp(path))
    model_scan._store(["m", "m2"], load_registry(), unfinished)
    assert diagnostics.check_model_integrity().status == "warn"
    read = _count_reads(monkeypatch)
    result = diagnostics.check_model_integrity(again="m2")
    assert read == ["m.gguf"]
    assert [f.text for f in result.findings] == [
        "model m, m2: nothing found", "nothing found in 1 other model. Nothing to do."]
    assert result.findings[0].page["kind"] == "clean" and result.findings[0].page["model"]["again"] is True
    assert {load_registry()[n]["integrity"]["verdict"] for n in ("m", "m2", "other")} == {"clean"}


def test_models_without_a_result_are_named_and_not_read_with_it(tmp_path, monkeypatch, loader_accepts):
    for name in ("m", "new", "flagged"):
        _register(name, write_gguf(tmp_path / f"{name}.gguf", basic_tensors(), **(
            {"trailing": b"MZ" + bytes(20)} if name == "flagged" else {})))
    model_scan.scan_registered(["flagged"])
    # A finding that an older scanner made is still shown.
    update_registry(lambda reg: reg["flagged"]["integrity"].update(loader="an older one"))
    read = _count_reads(monkeypatch)
    result = diagnostics.check_model_integrity(again="m")
    assert read == ["m.gguf"]
    assert result.findings[0].text.startswith("model flagged: the integrity scan found 1 problem")
    assert [f.text for f in result.findings[1:]] == [
        "1 other model has not been checked yet: new", "model m: nothing found"]
    assert "again" not in result.findings[0].page["model"]
    assert "integrity" not in load_registry()["new"]
    assert "outdated" not in load_registry()["flagged"]["integrity"]


def _flagged(tmp_path):
    path = write_gguf(tmp_path / "bad.gguf", basic_tensors(), trailing=b"MZ" + bytes(20))
    _register("bad", path)
    model_scan.scan_registered()
    return path, load_registry()["bad"]["integrity"]


def test_a_finding_stays_when_scanning_again_is_interrupted(tmp_path, monkeypatch, loader_accepts):
    _path, found = _flagged(tmp_path)

    def _stopped(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(model_scan, "scan_model_path", _stopped)
    with pytest.raises(KeyboardInterrupt):
        diagnostics.check_model_integrity(again="bad")
    assert load_registry()["bad"]["integrity"] == found


def test_a_finding_stays_when_the_file_cannot_be_read_again(tmp_path, monkeypatch, loader_accepts):
    path, found = _flagged(tmp_path)
    monkeypatch.setattr(model_scan, "scan_model_path", lambda p, progress=None: ScanReport(
        path=str(p), incomplete=["bad.gguf: the file could not be read (PermissionError)"]))
    line = diagnostics.check_model_integrity(again="bad").findings[0]
    assert line.status == "fail" and line.text.endswith(found["findings"][0]["message"])
    assert line.page["text"].endswith("; not everything could be checked")
    assert [b["text"] for b in line.page["box"]] == [
        found["findings"][0]["message"], "not checked: the file could not be read (PermissionError)"]
    now = load_registry()["bad"]
    assert now["integrity"]["verdict"] == "findings" and model_scan.integrity_state(now, path)[0] == "fresh"


GADGET = "chat_template.jinja: the chat template reaches into Python objects (a template-injection pattern)"


@pytest.mark.parametrize("template, kept", [(b"{% for m in messages %}{{ m }}{% endfor %}", False),
                                            (b"\xff\xfe not text", True)])
def test_an_old_template_finding_stays_only_while_its_template_was_not_read(tmp_path, loader_accepts, template, kept):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    write_st(folder / "model.safetensors", TENSORS)
    (folder / "chat_template.jinja").write_bytes(template)
    (folder / "chat_template.json").write_text("{not json")
    _register("m", folder)
    found = ScanReport(path=str(folder), findings=[Finding("template-python-gadget", "high", GADGET)])
    old = {**model_scan.result_record(found, model_scan.file_stamp(folder)), "scanner": model_scan.SCANNER_VERSION - 1}
    update_registry(lambda reg: reg["m"].__setitem__("integrity", old))
    record = model_scan.scan_registered(["m"], use_stored=False)[0][2]
    assert any(line.startswith("chat_template.json is not valid JSON") for line in record["incomplete"])
    assert (GADGET in [f["message"] for f in record["findings"]]) is kept


@pytest.mark.parametrize("name, error, says", [
    ("nobody", LookupError, "nobody is not in the model list"), ("gone", ValueError, "the file of gone is not there"),
    ("other-kind", ValueError, "no scan for the kind of model other-kind is")])
def test_a_model_that_cannot_be_scanned_again_says_why(tmp_path, name, error, says):
    _register("gone", tmp_path / "gone.gguf")
    (tmp_path / "voice").mkdir()
    (tmp_path / "voice" / "config.txt").write_text("x")
    _register("other-kind", tmp_path / "voice")
    with pytest.raises(error, match=says):
        model_scan.names_to_scan_again(name)
    assert diagnostics.check_model_integrity(again=name).findings[0].page["kind"] == diagnostics.SCAN_FAILED


HIGH = Finding("trailing-data", "high", "a program after the weights")


def _again(monkeypatch, name, **report):
    """The line on *name* after it was scanned again with the result *report*."""
    monkeypatch.setattr(model_scan, "scan_model_path", lambda p, progress=None: ScanReport(path=str(p), **report))
    lines = diagnostics.check_model_integrity(again=name).findings
    return next(f for f in lines if (f.page.get("model") or {}).get("again"))


def test_a_finding_is_shown_when_the_file_changed_while_it_was_read(tmp_path, monkeypatch, loader_accepts):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors())
    _register("m", path)
    model_scan.scan_registered()

    def _changes(p, progress=None):
        path.write_bytes(path.read_bytes() + b"more")
        return ScanReport(path=str(p), findings=[HIGH])
    monkeypatch.setattr(model_scan, "scan_model_path", _changes)
    line = diagnostics.check_model_integrity(again="m").findings[0]
    assert line.status == "fail" and line.text == "model m: the integrity scan found 1 problem: a program after the weights"
    assert line.page["model"]["again"] is True


def test_a_finding_of_the_file_before_is_not_put_on_a_file_that_was_replaced(tmp_path, monkeypatch, loader_accepts):
    path, _found = _flagged(tmp_path)

    def _replaced(p, progress=None):
        write_gguf(path, basic_tensors())
        return ScanReport(path=str(p))
    monkeypatch.setattr(model_scan, "scan_model_path", _replaced)
    line = diagnostics.check_model_integrity(again="bad").findings[0]
    assert line.status == "warn" and line.page["kind"] == "incomplete"
    assert "the file changed while it was scanned" in line.text


def test_a_new_finding_is_shown_when_it_cannot_be_stored(tmp_path, monkeypatch, loader_accepts):
    _register("m", write_gguf(tmp_path / "m.gguf", basic_tensors()))
    model_scan.scan_registered()

    def _fails(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(model_scan, "_store", _fails)
    assert _again(monkeypatch, "m", findings=[HIGH]).status == "fail"


def test_a_finding_of_an_older_scanner_stays_when_not_everything_could_be_checked(tmp_path, monkeypatch, loader_accepts):
    _path, found = _flagged(tmp_path)
    update_registry(lambda reg: reg["bad"]["integrity"].update(loader="an older one"))
    line = _again(monkeypatch, "bad", incomplete=["it stopped"])
    assert line.status == "fail" and found["findings"][0]["message"] in line.text


def test_a_milder_finding_does_not_replace_a_serious_one_that_was_not_checked_again(tmp_path, monkeypatch, loader_accepts):
    path, found = _flagged(tmp_path)
    line = _again(monkeypatch, "bad", findings=[Finding("url", "medium", "a web address")], incomplete=["part 2 is locked"])
    assert line.status == "fail" and "found 2 problems" in line.text
    now = load_registry()["bad"]["integrity"]
    assert now["severity"] == "high" and set(now["codes"]) == {"url", *found["codes"]}
    assert model_scan.integrity_state(load_registry()["bad"], path)[0] == "fresh"
    assert _again(monkeypatch, "bad").page["kind"] == "clean"


@pytest.mark.parametrize("skipped, new, stays", [
    (SKIP_NO_LLAMA, [], True), (SKIP_BAD_LLAMA, [], True), (SKIP_OLD_LLAMA, [], True),
    (SKIP_NO_TRANSFORMERS, [], True), (SKIP_OLD_TRANSFORMERS, [], True),
    (SKIP_UNUSED, [Finding("url", "medium", "a web address")], True), (SKIP_UNUSED, [], False), (None, [], False)])
def test_a_finding_of_the_loader_stays_when_the_loader_was_not_asked(tmp_path, monkeypatch, loader_accepts, skipped, new, stays):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors())
    _register("m", path)
    unread = Finding("gguf-unread-tensors", "high", "tensors nothing uses")
    model_scan._store(["m"], load_registry(), model_scan.result_record(
        ScanReport(path="x", findings=[HIGH, unread]), model_scan.file_stamp(path)))
    _again(monkeypatch, "m", findings=list(new), **({"skipped": [skipped], "not_judged": ["not asked"]} if skipped else {}))
    now = load_registry()["m"]
    codes = {f["code"] for f in now["integrity"]["findings"]}
    assert ("gguf-unread-tensors" in codes) is stays and HIGH.code not in codes
    assert model_scan.integrity_state(now, path)[0] == "fresh"


def test_a_kept_finding_is_named_in_the_terminal(tmp_path, monkeypatch, loader_accepts, capsys):
    _path, found = _flagged(tmp_path)
    monkeypatch.setattr(model_scan, "scan_model_path", lambda p, progress=None: ScanReport(path=str(p), incomplete=["it stopped"]))
    make_console_wide_and_plain(monkeypatch)
    model_scan.scan_registered(["bad"], use_stored=False,
                               on_result=lambda name, p, report, rec: model_scan.print_report(name, rec, report=report))
    out = capsys.readouterr().out
    assert "1 problem(s)" in out and found["findings"][0]["message"] in out


def test_an_unfinished_scan_of_one_name_does_not_lose_the_finding_of_another(tmp_path, monkeypatch, loader_accepts):
    path, found = _flagged(tmp_path)
    update_registry(lambda reg: reg["bad"]["integrity"].update(loader="an older one"))
    _register("b", path)
    unfinished = model_scan.result_record(ScanReport(path="x", incomplete=["it stopped"]), model_scan.file_stamp(path))
    model_scan._store(["b"], load_registry(), unfinished)
    _register("z", write_gguf(tmp_path / "z.gguf", basic_tensors()))
    assert diagnostics.check_model_integrity(again="z").findings[0].status == "fail"

    def _stopped(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(model_scan, "scan_model_path", _stopped)
    with pytest.raises(KeyboardInterrupt):
        diagnostics.check_model_integrity(again="b")
    assert load_registry()["bad"]["integrity"]["findings"] == found["findings"]
    assert _again(monkeypatch, "b", incomplete=["it stopped"]).status == "fail"


def test_kept_findings_keep_their_number(tmp_path, monkeypatch, loader_accepts):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors())
    _register("m", path)
    many = ScanReport(path="x", findings=[Finding(f"c{i:02}", "high", f"thing {i}") for i in range(35)])
    model_scan._store(["m"], load_registry(), model_scan.result_record(many, model_scan.file_stamp(path)))
    line = _again(monkeypatch, "m", incomplete=["it stopped"])
    now = load_registry()["m"]["integrity"]
    assert "found 35 problems" in line.text and "and 15 more" in [b["text"] for b in line.page["box"]]
    assert now["finding_count"] == 35 and len(now["codes"]) == 35
    assert model_scan.integrity_state(load_registry()["m"], path)[0] == "fresh"


def test_a_current_finding_is_shown_before_an_older_result_of_another_name(tmp_path, loader_accepts):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors())
    for name in ("a", "b"):
        _register(name, path)
    _register("z", write_gguf(tmp_path / "z.gguf", basic_tensors()))
    stamp = model_scan.file_stamp(path)
    old = {**model_scan.result_record(ScanReport(path="x", incomplete=["old"]), stamp), "loader": "an older one"}
    model_scan._store(["a"], load_registry(), old)
    model_scan._store(["b"], load_registry(), model_scan.result_record(ScanReport(path="x", findings=[HIGH]), stamp))
    line = diagnostics.check_model_integrity(again="z").findings[0]
    assert line.status == "fail" and line.text.startswith("model a, b: the integrity scan found 1 problem")
