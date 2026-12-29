# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stored integrity record is read as a result only when its parts agree with
its verdict. Every record localm writes agrees; one whose verdict says clean
while it carries findings, notes or a count above zero, and any other mix that
no scan writes, reads as an unreadable record, never as green."""
from __future__ import annotations

import copy

import pytest

from localm.model_manager import model_scan
from localm.model_manager.template_lint import CLEAN_HOLDS_FROM, SEVERITY_HIGH, SEVERITY_MEDIUM, Finding, ScanReport
from tests.test_gguf_integrity_scan import basic_tensors, write_gguf


def _finding(i=0, severity=SEVERITY_HIGH):
    return Finding(code=f"c{i}", severity=severity, message=f"m{i}")


def _record(report):
    return model_scan.result_record(report, None)


REPORTS = {
    "clean": ScanReport(path="x"),
    "incomplete": ScanReport(path="x", incomplete=["a check could not run"]),
    "clean with checks not made": ScanReport(path="x", not_judged=["the tensors it uses were not compared"],
                                             skipped=["unused-weights"]),
    "one finding": ScanReport(path="x", findings=[_finding()]),
    "medium finding": ScanReport(path="x", findings=[_finding(0, SEVERITY_MEDIUM)]),
    "finding and notes": ScanReport(path="x", findings=[_finding()], incomplete=["i"]),
    "exactly the stored maximum": ScanReport(path="x", findings=[_finding(i) for i in range(20)]),
    "more findings than are stored": ScanReport(path="x", findings=[_finding(i) for i in range(35)]),
}


@pytest.mark.parametrize("name", list(REPORTS))
def test_every_record_localm_writes_is_valid_and_reads_back_as_fresh(name):
    rec = _record(REPORTS[name])
    assert model_scan._record_valid(rec), rec
    state, stored = model_scan.integrity_state({model_scan.INTEGRITY_KEY: rec})
    assert state == model_scan.STATE_FRESH and stored == rec


def test_the_record_written_while_a_scan_runs_is_valid_and_pending():
    state, _ = model_scan.integrity_state({model_scan.INTEGRITY_KEY: model_scan.pending_record(None)})
    assert state == model_scan.STATE_PENDING


def _with(base, **changes):
    rec = copy.deepcopy(_record(REPORTS[base]))
    rec.update(changes)
    return rec


F = [{"code": "c", "severity": "high", "message": "m"}]
INCONSISTENT = {
    "clean with a finding": _with("clean", findings=F, finding_count=1),
    "clean with a finding count": _with("clean", finding_count=3),
    "clean with a finding listed and no count": _with("clean", findings=F),
    "clean with an incomplete note": _with("clean", incomplete=["i"]),
    "clean with a severity": _with("clean", severity=SEVERITY_HIGH),
    "clean with a boolean count": _with("clean", finding_count=False),
    "clean with checks not made that are not text": _with("clean", not_judged=[3]),
    "clean with checks not made that are not a list": _with("clean", not_judged="x"),
    "findings with none listed": _with("one finding", findings=[], finding_count=0),
    "findings with a count of 0": _with("one finding", finding_count=0),
    "findings with a count above what is listed": _with("one finding", finding_count=4),
    "findings with a count below what is listed": _with("finding and notes", finding_count=0),
    "findings without a severity": _with("one finding", severity=None),
    "incomplete with no note": _with("incomplete", incomplete=[]),
    "incomplete with a finding": _with("incomplete", findings=F, finding_count=1, severity=SEVERITY_HIGH),
    "incomplete with a count": _with("incomplete", finding_count=2),
    "clean with a check not made": _with("clean", not_judged=["x"]),
    "a check not made without its code": _with("clean with checks not made", skipped=[]),
    "codes that are not text": _with("clean with checks not made", skipped=[3]),
    "partly checked with no check named": _with("clean with checks not made", not_judged=[]),
    "partly checked with a finding": _with("clean with checks not made", findings=F, finding_count=1),
    "pending with a count": _with("clean", verdict=model_scan.VERDICT_PENDING, finding_count=1),
    "pending with a note": _with("clean", verdict=model_scan.VERDICT_PENDING, incomplete=["i"]),
}


@pytest.mark.parametrize("name", list(INCONSISTENT))
def test_a_record_whose_parts_disagree_with_its_verdict_reads_as_unreadable(name, tmp_path):
    rec = INCONSISTENT[name]
    assert not model_scan._record_valid(rec)
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    rec = dict(rec, stamp=model_scan.file_stamp(path))
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: rec}
    state, stored = model_scan.integrity_state(entry, path)
    assert state == model_scan.STATE_UNREADABLE and stored is None
    summary = model_scan.integrity_summary(entry, path)
    assert model_scan.state_words(summary) == ("scan record unreadable", "warn")
    assert model_scan.problem_state(summary)[0] == "unreadable"
    assert model_scan.pick_warning(entry, path, "m"), "a pick warns about it"


def test_a_clean_looking_record_with_a_finding_is_not_green_for_a_real_model(tmp_path, loader_accepts):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    rec = model_scan.result_record(model_scan.scan_model_path(path), model_scan.file_stamp(path))
    assert rec["verdict"] == "clean" and model_scan.state_words(
        model_scan.integrity_summary({"path": str(path), model_scan.INTEGRITY_KEY: rec}, path)) == (
        "checked, nothing found", "ok")
    rec["findings"] = [{"code": "c", "severity": "high", "message": "hidden"}]
    rec["finding_count"] = 1
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: rec}
    assert model_scan.state_words(model_scan.integrity_summary(entry, path)) == ("scan record unreadable", "warn")


def test_a_record_written_before_checks_that_were_not_made_were_stored_still_reads_as_fresh():
    rec = _record(REPORTS["clean"])
    del rec["not_judged"]
    assert model_scan._record_valid(rec)
    pending = model_scan.pending_record(None)
    assert pending["not_judged"] == [] and model_scan._record_valid(pending)


def test_a_record_an_older_scanner_stored_with_the_sampled_verdict_reads_as_not_scanned(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    older = {"scanner": 2, "verdict": "sampled", "severity": None, "findings": [], "finding_count": 0,
             "codes": [], "incomplete": [], "sampled": ["32 MiB of the weight data was read"],
             "stamp": model_scan.file_stamp(path), "scanned_at": "2026-12-10T10:20:30Z"}
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: older}
    state, _ = model_scan.integrity_state(entry, path)
    assert state == model_scan.STATE_STALE
    summary = model_scan.integrity_summary(entry, path)
    assert summary == {"state": "stale"}
    assert model_scan.state_words(summary) == ("not scanned", "dim")
    assert model_scan.problem_state(summary) is None


def test_a_check_that_was_not_made_reads_as_partly_checked_on_every_surface(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    report = ScanReport(path=str(path), not_judged=["the tensors it uses were not compared"], skipped=["unused-weights"])
    rec = model_scan.result_record(report, model_scan.file_stamp(path))
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: rec}
    summary = model_scan.integrity_summary(entry, path)
    assert rec["verdict"] == "partial" and summary["not_judged"] == report.not_judged
    assert model_scan.state_words(summary) == ("partly checked", "dim")
    assert model_scan.problem_state(summary) is None and model_scan.pick_warning(entry, path, "m") is None


@pytest.mark.parametrize("report, stays", [
    (REPORTS["one finding"], True), (REPORTS["incomplete"], True),
    (REPORTS["clean"], False), (REPORTS["clean with checks not made"], False),
])
def test_a_new_scanner_keeps_showing_a_problem_and_forgets_only_that_nothing_was_found(tmp_path, report, stays):
    path = write_gguf(tmp_path / "m.gguf", basic_tensors(), template="{{ messages }}")
    rec = model_scan.result_record(report, model_scan.file_stamp(path))
    rec["scanner"] = CLEAN_HOLDS_FROM - 1
    entry = {"path": str(path), model_scan.INTEGRITY_KEY: rec}
    state, shown = model_scan.integrity_state(entry, path)
    assert state == (model_scan.STATE_FRESH if stays else model_scan.STATE_STALE)
    assert shown.get("outdated", False) is stays
    if stays:
        assert model_scan.load_warning_for(entry, path, "m")
        path.write_bytes(path.read_bytes() + bytes(8))
        assert model_scan.integrity_state(entry, path)[0] == model_scan.STATE_STALE
