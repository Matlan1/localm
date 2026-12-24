# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI diagnostics routes (localm/plugins/gui/routes/doctor.py):

  GET  /api/doctor      - the last report; runs nothing
  POST /api/doctor/run  - starts the five ACTIVE self-checks as a background job

Mirrors test_gui_runtime_update_routes.py's shape: the heavy work is stubbed so
these assert the DISPATCH and REPORTING contract, never re-run the real probes.
The probes themselves are covered by tests/test_diagnostics_core.py (including
one real child-process run) and by the eight test_doctor_*.py files.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import diagnostics as d
from localm.plugins.gui.web import attach_gui


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


@pytest.fixture
def app(home):
    a = FastAPI()
    attach_gui(a, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: {"status": "loaded", "model": name},
               active_model=lambda: "model-a")
    return a


def _report(*statuses):
    checks = []
    for key, status in zip(d.CHECK_KEYS, statuses, strict=True):
        checks.append(d.CheckResult(key=key, label=d.CHECK_LABELS[key],
                                    status=status, summary=f"{key} says {status}",
                                    findings=()))
    return d.build_report(checks)


@pytest.fixture
def stub_run(monkeypatch):
    """Replace the isolated run with a canned report. Patched on localm.
    diagnostics, which is where the route resolves the name from."""
    def _set(report, *, block: threading.Event | None = None,
             progress: list | None = None):
        def _fake(*, timeout=360.0, on_progress=None, scan_models=False,
                  self_checks=True, scan_again="", on_start=None):
            _set.scan_again_seen.append(scan_again)
            _set.scan_models_seen.append(scan_models)
            _set.self_checks_seen.append(self_checks)
            for ev in (progress or []):
                if on_progress:
                    on_progress(*ev)
            if block is not None:
                block.wait(10)
            return report
        monkeypatch.setattr(d, "run_report_isolated", _fake)
    _set.scan_models_seen = []
    _set.self_checks_seen = []
    _set.scan_again_seen = []
    return _set


def _wait_until_idle(client, deadline_s=10.0):
    """Poll the GET until the background job has finished. The work runs in a
    worker thread (JobManager.start_fn), so a test that read once would be
    racing it."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        body = client.get("/api/doctor").json()
        if not body["running"] and body["report"] is not None:
            return body
        time.sleep(0.02)
    pytest.fail(f"the diagnostics job never finished: {client.get('/api/doctor').json()}")


# --------------------------------------------------------------------------- #
#  GET before anything has run                                                #
# --------------------------------------------------------------------------- #

def test_before_any_run_the_report_is_null_and_nothing_is_running(app):
    with TestClient(app) as client:
        body = client.get("/api/doctor").json()
    assert body["running"] is False
    assert body["report"] is None
    assert body["started_at"] is None
    assert body["progress"] is None


def test_the_endpoint_names_the_five_checks_it_covers_before_it_runs_them(app):
    """The card has to be able to say WHICH checks this is, both to render
    placeholder rows and so its verdict is never read as a claim about the whole
    machine. That list has to come from the core, not be retyped in the UI."""
    with TestClient(app) as client:
        body = client.get("/api/doctor").json()
    assert [c["key"] for c in body["covers"]] == list(d.CHECK_KEYS)
    assert [c["label"] for c in body["covers"]] == [
        d.CHECK_LABELS[k] for k in d.CHECK_KEYS]


# --------------------------------------------------------------------------- #
#  Running                                                                     #
# --------------------------------------------------------------------------- #

def test_a_run_stores_the_report_and_reports_the_verdict(app, stub_run):
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.SKIPPED))
    with TestClient(app) as client:
        started = client.post("/api/doctor/run")
        assert started.status_code == 200
        assert started.json()["job_id"]
        body = _wait_until_idle(client)
    assert body["report"]["verdict"] == d.OK
    assert [c["key"] for c in body["report"]["checks"]] == list(d.CHECK_KEYS)
    assert body["finished_at"] is not None
    assert body["job_id"] == started.json()["job_id"]


def test_a_failing_check_makes_the_verdict_fail_without_failing_the_run(app, stub_run):
    """"We could not check" and "we checked and it is broken" are different
    facts. A report that found a real fault is a SUCCESSFUL run, so the job must
    not be marked failed - otherwise the activity list says the diagnostics
    broke when what actually happened is that they worked."""
    stub_run(_report(d.FAIL, d.SKIPPED, d.OK, d.OK, d.SKIPPED))
    with TestClient(app) as client:
        job_id = client.post("/api/doctor/run").json()["job_id"]
        body = _wait_until_idle(client)
        # /api/activity, NOT /api/jobs: that prefix belongs to the
        # scheduled-jobs plugin (recurring task DEFINITIONS, a different id
        # space); the in-flight listing is /api/activity.operations.
        activity = client.get("/api/activity").json()
    assert body["report"]["verdict"] == d.FAIL
    row = next(j for j in activity["operations"] if j["id"] == job_id)
    assert row["status"] == "done", row


def test_a_run_that_could_not_complete_is_reported_as_an_error(app, stub_run):
    """An unrunnable diagnostic must not render as a clean bill of health: the
    verdict must be ERROR, the reason must survive, and the JOB must be marked
    failed."""
    stub_run(d.DiagnosticsReport(checks=(), verdict=d.ERROR,
                                 error="the diagnostics run did not finish within 360s"))
    with TestClient(app) as client:
        job_id = client.post("/api/doctor/run").json()["job_id"]
        body = _wait_until_idle(client)
        activity = client.get("/api/activity").json()
    assert body["report"]["verdict"] == d.ERROR
    assert "did not finish" in body["report"]["error"]
    assert body["report"]["checks"] == []
    row = next(j for j in activity["operations"] if j["id"] == job_id)
    assert row["status"] == "failed", row


def test_a_second_run_is_refused_while_one_is_in_flight(app, stub_run):
    """Two concurrent runs would each build a throwaway venv and each spawn
    workers, to answer one question."""
    gate = threading.Event()
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK), block=gate)
    try:
        with TestClient(app) as client:
            assert client.post("/api/doctor/run").status_code == 200
            # The worker thread is inside the blocked stub by the time
            # has_running() can see it; poll rather than sleep a fixed amount.
            end = time.monotonic() + 5
            while time.monotonic() < end and not client.get("/api/doctor").json()["running"]:
                time.sleep(0.01)
            second = client.post("/api/doctor/run")
            assert second.status_code == 409
            assert "already in progress" in second.json()["detail"]
    finally:
        gate.set()


def test_progress_names_the_check_currently_running(app, stub_run):
    """A run is ~20s on a healthy box and minutes at worst. Reporting which
    check is in flight is the difference between progress and a spinner."""
    gate = threading.Event()
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK), block=gate,
             progress=[("llama_lib", "llama.cpp library", 0, 5),
                       ("venv", "Nested venv creation", 3, 5)])
    try:
        with TestClient(app) as client:
            client.post("/api/doctor/run")
            end = time.monotonic() + 5
            seen = None
            while time.monotonic() < end:
                body = client.get("/api/doctor").json()
                if body["running"] and body["progress"]["done"] == 3:
                    seen = body["progress"]
                    break
                time.sleep(0.01)
            assert seen == {"phase": "Nested venv creation", "done": 3, "total": 5}
    finally:
        gate.set()


def test_progress_is_absent_once_the_run_has_finished(app, stub_run):
    """A phase left over from a finished run reads as a check still going."""
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK),
             progress=[("venv", "Nested venv creation", 3, 5)])
    with TestClient(app) as client:
        client.post("/api/doctor/run")
        body = _wait_until_idle(client)
    assert body["progress"] is None


# --------------------------------------------------------------------------- #
#  The job log line                                                            #
# --------------------------------------------------------------------------- #

def test_the_job_line_names_the_checks_that_need_attention():
    """A job log is often the only thing quoted in a bug report, so "2 problems"
    sends the reader back to a UI they may not have."""
    from localm.plugins.gui.routes import doctor as route

    line = route._job_line(_report(d.FAIL, d.OK, d.OK, d.WARN, d.SKIPPED))
    assert d.CHECK_LABELS["llama_lib"] in line
    assert d.CHECK_LABELS["venv"] in line
    assert d.CHECK_LABELS["worker_spawn"] not in line


def test_the_all_clear_job_line_does_not_claim_more_than_it_checked():
    from localm.plugins.gui.routes import doctor as route

    line = route._job_line(_report(*([d.OK] * 5)))
    assert "active checks passed" in line
    assert "not the whole system" in line


def test_the_all_clear_job_line_counts_only_the_checks_that_ran():
    from localm.plugins.gui.routes import doctor as route

    line = route._job_line(_report(d.OK, d.SKIPPED, d.OK, d.OK, d.OK))
    assert "all 4 active checks passed" in line
    assert f"not run: {d.CHECK_LABELS['native_abi']}" in line


# --------------------------------------------------------------------------- #
#  Gating                                                                      #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("method,path", [
    ("GET", "/api/doctor"),
    ("POST", "/api/doctor/run"),
])
def test_both_routes_are_scope_gated(app, method, path):
    """Starting a run spawns processes and builds a throwaway venv, so neither
    of these may be reachable without a checked key. Walks the live app the way
    test_kernel_routes_scope_contract.py does, so removing the dependency fails
    here rather than in review."""
    route = next(r for r in app.routes
                 if isinstance(r, APIRoute) and r.path == path
                 and method in r.methods)
    quals = {getattr(dep.call, "__qualname__", "")
             for dep in route.dependant.dependencies}
    assert "require_scope.<locals>.dep" in quals, quals


# --------------------------------------------------------------------------- #
#  The model scan is opt-in                                                    #
# --------------------------------------------------------------------------- #

def test_a_plain_run_does_not_scan_the_models(app, stub_run):
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK))
    with TestClient(app) as client:
        assert client.post("/api/doctor/run").status_code == 200
        body = _wait_until_idle(client)
        explicit_off = client.post("/api/doctor/run", json={"scan_models": False})
        assert explicit_off.status_code == 200
        _wait_until_idle(client)
    assert stub_run.scan_models_seen == [False, False]
    assert body["scan_models"] is False
    assert [c["key"] for c in body["covers"]] == list(d.CHECK_KEYS)


def test_scan_models_true_in_the_body_starts_the_run_with_the_scan(app, stub_run):
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK))
    with TestClient(app) as client:
        assert client.post("/api/doctor/run", json={"scan_models": True}).status_code == 200
        body = _wait_until_idle(client)
    assert stub_run.scan_models_seen == [True]
    assert body["scan_models"] is True
    assert [c["key"] for c in body["covers"]] == [*d.CHECK_KEYS, d.MODEL_SCAN_KEY]


@pytest.mark.parametrize("raw", ['{"scan_models": "yes"}', '{"scan_models": 1}',
                                 '{"scan_models": null}', '[true]', 'not json',
                                 "[" * 100000])
def test_a_scan_models_value_that_is_not_a_boolean_is_refused(app, stub_run, raw):
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK))
    with TestClient(app) as client:
        res = client.post("/api/doctor/run", content=raw,
                          headers={"Content-Type": "application/json"})
    assert res.status_code == 400, res.text
    assert stub_run.scan_models_seen == []


# --------------------------------------------------------------------------- #
#  The model scan on its own                                                  #
# --------------------------------------------------------------------------- #

_SCAN_ONLY = {"scan_models": True, "self_checks": False}


def _scan_report(status):
    return d.build_report([d.CheckResult(
        key=d.MODEL_SCAN_KEY, label=d.MODEL_SCAN_LABEL, status=status,
        summary=f"scan says {status}", findings=())])


def _wait_for_scan(client, deadline_s=10.0):
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        body = client.get("/api/doctor").json()
        scan = body["model_scan"]
        if not scan["running"] and scan["report"] is not None:
            return body
        time.sleep(0.02)
    pytest.fail(f"the model scan job never finished: {client.get('/api/doctor').json()}")


def test_before_any_run_the_model_scan_block_is_empty_and_covers_the_scan(app):
    with TestClient(app) as client:
        scan = client.get("/api/doctor").json()["model_scan"]
    assert scan["report"] is None
    assert scan["running"] is False
    assert [c["key"] for c in scan["covers"]] == [d.MODEL_SCAN_KEY]


def test_a_scan_only_run_leaves_out_the_self_checks_and_keeps_their_result(app, stub_run):
    stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK))
    with TestClient(app) as client:
        client.post("/api/doctor/run")
        before = _wait_until_idle(client)
        stub_run(_scan_report(d.WARN))
        job_id = client.post("/api/doctor/run", json=_SCAN_ONLY).json()["job_id"]
        body = _wait_for_scan(client)
        activity = client.get("/api/activity").json()
    assert stub_run.self_checks_seen == [True, False]
    assert stub_run.scan_models_seen == [False, True]
    assert [c["key"] for c in body["model_scan"]["report"]["checks"]] == [d.MODEL_SCAN_KEY]
    assert body["model_scan"]["job_id"] == job_id
    assert body["report"] == before["report"]
    assert body["job_id"] == before["job_id"]
    assert body["scan_models"] is False
    row = next(j for j in activity["operations"] if j["id"] == job_id)
    assert row["label"] == "Model scan", row


def test_a_self_check_run_keeps_the_last_model_scan(app, stub_run):
    stub_run(_scan_report(d.OK))
    with TestClient(app) as client:
        client.post("/api/doctor/run", json=_SCAN_ONLY)
        scanned = _wait_for_scan(client)
        assert scanned["report"] is None
        stub_run(_report(d.OK, d.OK, d.OK, d.OK, d.OK))
        client.post("/api/doctor/run")
        body = _wait_until_idle(client)
    assert body["model_scan"]["report"] == scanned["model_scan"]["report"]


@pytest.mark.parametrize("first,second", [(None, _SCAN_ONLY), (_SCAN_ONLY, None)])
def test_one_run_of_either_kind_at_a_time(app, stub_run, first, second):
    gate = threading.Event()
    stub_run(_scan_report(d.OK), block=gate)
    try:
        with TestClient(app) as client:
            assert client.post("/api/doctor/run", json=first).status_code == 200
            body = client.get("/api/doctor").json()
            assert body["running"] is (first is None)
            assert body["model_scan"]["running"] is (first is not None)
            refused = client.post("/api/doctor/run", json=second)
            assert refused.status_code == 409
            assert "already in progress" in refused.json()["detail"]
    finally:
        gate.set()


@pytest.mark.parametrize("sent", [{"self_checks": False},
                                  {"self_checks": False, "scan_models": False},
                                  {"self_checks": "no", "scan_models": True},
                                  {"self_checks": None, "scan_models": True}])
def test_a_run_with_nothing_to_do_or_a_bad_self_checks_value_is_refused(app, stub_run, sent):
    stub_run(_scan_report(d.OK))
    with TestClient(app) as client:
        res = client.post("/api/doctor/run", json=sent)
    assert res.status_code == 400, res.text
    assert stub_run.self_checks_seen == []


@pytest.mark.parametrize("status,line", [
    (d.OK, "model scan: nothing needs attention"),
    (d.WARN, "model scan: needs attention"),
    (d.FAIL, "model scan: needs attention"),
])
def test_the_model_scan_job_line(status, line):
    from localm.plugins.gui.routes import doctor as route

    assert route._scan_job_line(_scan_report(status)) == line


# --------------------------------------------------------------------------- #
#  The last model scan stays until the next one is made                       #
# --------------------------------------------------------------------------- #

def _made_scan(text="a problem"):
    return d.build_report([d.CheckResult(
        key=d.MODEL_SCAN_KEY, label=d.MODEL_SCAN_LABEL, status=d.FAIL, summary=text,
        findings=(d.Finding(d.FAIL, text, page={"kind": "problem", "box": []}),))])


def _could_not_scan():
    return d.build_report([d.CheckResult(
        key=d.MODEL_SCAN_KEY, label=d.MODEL_SCAN_LABEL, status=d.WARN, summary="could not scan (why)",
        findings=(d.Finding(d.WARN, "could not scan", note="why", page={"kind": d.SCAN_FAILED}),))])


@pytest.mark.parametrize("failed, error", [
    (d.DiagnosticsReport(verdict=d.ERROR, error="no progress for 600s"), "no progress for 600s"),
    (_could_not_scan(), "could not scan (why)"),
])
def test_the_last_scan_stays_while_the_next_runs_and_when_it_fails(app, stub_run, failed, error):
    gate = threading.Event()
    with TestClient(app) as client:
        stub_run(_made_scan())
        client.post("/api/doctor/run", json=_SCAN_ONLY)
        first = _wait_for_scan(client)["model_scan"]["report"]
        stub_run(failed, block=gate)
        try:
            job_id = client.post("/api/doctor/run", json=_SCAN_ONLY).json()["job_id"]
            during = client.get("/api/doctor").json()["model_scan"]
            assert during["running"] and during["report"] == first and during["finished_at"] is None
        finally:
            gate.set()
        after = _wait_for_scan(client)["model_scan"]["report"]
        assert after == {"verdict": d.ERROR, "error": error, "checks": first["checks"]}
        jobs = client.get("/api/activity").json()["operations"]
        assert next(j for j in jobs if j["id"] == job_id)["status"] == "failed"
        stub_run(_made_scan("another"))
        client.post("/api/doctor/run", json=_SCAN_ONLY)
        assert "another" in str(_wait_for_scan(client)["model_scan"]["report"])


def test_a_first_scan_that_fails_has_no_checks_to_show(app, stub_run):
    with TestClient(app) as client:
        stub_run(_could_not_scan())
        client.post("/api/doctor/run", json=_SCAN_ONLY)
        assert _wait_for_scan(client)["model_scan"]["report"] == {
            "verdict": d.ERROR, "checks": [], "error": "could not scan (why)"}


def _show(client, app, report, key=None):
    app.state.model_scan_run["report"] = report.as_dict()
    got = client.get("/api/doctor", headers={"Authorization": f"Bearer {key}"} if key else {})
    assert got.status_code == 200, got.text
    return got.json()["model_scan"]["report"]


def _planted(tmp_path, *names, file="m.gguf"):
    from tests.test_gguf_integrity_scan import _register, basic_tensors, write_gguf
    path = write_gguf(tmp_path / file, basic_tensors(), trailing=b"MZ" + bytes(20))
    for name in names:
        _register(name, path)
    return d.build_report([d.check_model_integrity()])


def test_the_line_follows_its_model_and_says_what_was_done_to_it(app, tmp_path, loader_accepts):
    from localm.config import update_registry
    from localm.model_manager import model_scan
    from tests.test_gguf_integrity_scan import _register, basic_tensors, write_gguf
    report = _planted(tmp_path, "m")
    path = tmp_path / "m.gguf"

    def _line():
        page = _show(client, app, report)["checks"][0]["findings"][0]["page"]
        assert "model" not in page
        return page["names"], page["done"], page["text"].split(":")[0]
    with TestClient(app) as client:
        assert _line() == (["m"], "", "model m")
        assert client.post("/api/models/rename", json={"model": "m", "new_name": "now"}).status_code == 200
        assert _line() == (["now"], "", "model now")
        assert client.post("/api/models/integrity/keep", json={"model": "now"}).status_code == 200
        assert _line() == (["now"], "kept", "model now")
        # Another entry of the file, written another way, its scanned one gone.
        update_registry(lambda reg: (reg.update(other={**reg["now"], "id": "another", "path": path.as_posix()}),
                                     reg.pop("now"), None)[2])
        assert _line() == (["other"], "kept", "model other")
        update_registry(lambda reg: reg.clear())
        assert _line() == (["m"], "removed", "model m")
        # Another entry of the same path, with a file in which nothing is found, is another model.
        _register("m", write_gguf(tmp_path / "m.gguf", basic_tensors()))
        model_scan.scan_registered()
        assert _line() == (["m"], "removed", "model m")


def test_a_line_on_two_names_of_a_file_offers_only_the_ones_left(app, tmp_path):
    from localm.config import update_registry
    report = _planted(tmp_path, "one", "two")
    with TestClient(app) as client:
        update_registry(lambda reg: (reg.pop("one"), None)[1])
        page = _show(client, app, report)["checks"][0]["findings"][0]["page"]
    assert page["names"] == ["two"] and page["done"] == "" and page["text"].startswith("model two: the integrity")


def test_with_an_unreadable_model_list_no_model_is_called_removed(app, home, tmp_path):
    report = _planted(tmp_path, "m")
    for file in home.glob("registry.json*"):
        file.write_text("{broken", encoding="utf-8")
    with TestClient(app) as client:
        page = _show(client, app, report)["checks"][0]["findings"][0]["page"]
    assert page["names"] == ["m"] and page["done"] == ""


def test_a_model_called_like_a_command_keeps_its_line_and_its_buttons(app, tmp_path):
    report = _planted(tmp_path, "localm scan x", file="pip install me.gguf")
    with TestClient(app) as client:
        page = _show(client, app, report)["checks"][0]["findings"][0]["page"]
    assert page["names"] == ["localm scan x"]
    assert page["text"].startswith("model localm scan x: the integrity scan found 1 problem: ") and "Windows program" in page["text"]


def test_a_scan_that_was_stopped_shows_the_scan_before_and_says_so(app):
    app.state.model_scan_run.update(job_id="j2")
    with TestClient(app) as client:
        shown = _show(client, app, _made_scan())
        app.state.model_scan_run.update(report=None)
        first = client.get("/api/doctor").json()["model_scan"]["report"]
    assert shown["verdict"] == d.ERROR and shown["error"] == "it was stopped before it was finished"
    assert shown["checks"][0]["summary"] == "a problem" and first["checks"] == []


def test_the_reason_of_a_failed_scan_names_no_command(app):
    said = "no runtime (none found - run 'localm setup-llama')"
    failed = d.build_report([d.CheckResult(key=d.MODEL_SCAN_KEY, label="x", status=d.WARN, summary="x", findings=(
        d.Finding(d.WARN, "could not scan", note=said, page={"kind": d.SCAN_FAILED, "text": f"could not scan ({said})"}),))])
    with TestClient(app) as client:
        alone = _show(client, app, d.DiagnosticsReport(verdict=d.ERROR, error=said))
        with_the_checks = _show(client, app, failed)
    assert alone["error"] == "no runtime (none found)"
    assert with_the_checks["checks"][0]["findings"][0]["page"]["text"] == "could not scan (no runtime (none found))"


def test_who_may_not_list_models_gets_no_list_of_them_from_either_half(app, home, monkeypatch):
    from localm import auth
    from localm.model_manager import model_scan
    monkeypatch.setattr(model_scan, "not_found", lambda: ["hidden-one", "b", "c", "e"])
    monkeypatch.setattr(model_scan, "not_covered", lambda: ["hidden-two", "b", "c", "e"])
    report = d.build_report([d.check_model_integrity()])
    assert "hidden-one" in report.checks[0].summary
    key = auth.create_key("k", ["config:read"], allow_privileged=True)["key"]
    app.state.diagnostics_run["report"] = report.as_dict()
    with TestClient(app) as client:
        _show(client, app, report, key)
        got = client.get("/api/doctor", headers={"Authorization": f"Bearer {key}"}).text
    assert got.count("4 models were not checked, because the files were not found.") >= 2 and "hidden-" not in got


# --------------------------------------------------------------------------- #
#  One model scanned again                                                    #
# --------------------------------------------------------------------------- #

def test_the_model_to_scan_again_reaches_the_scan(app, tmp_path, stub_run):
    _planted(tmp_path, "one", "two")
    stub_run(_made_scan())
    with TestClient(app) as client:
        assert client.post("/api/doctor/run", json={**_SCAN_ONLY, "scan_again": "two"}).status_code == 200
        _wait_for_scan(client)
        assert client.post("/api/doctor/run", json=_SCAN_ONLY).status_code == 200
        _wait_for_scan(client)
    assert stub_run.scan_again_seen == ["two", ""]


def test_the_line_of_the_model_scanned_again_is_marked_also_after_it_was_renamed(app, tmp_path, loader_accepts):
    _planted(tmp_path, "m")
    _planted(tmp_path, "other", file="other.gguf")
    report = d.build_report([d.check_model_integrity(again="m")])

    def _marks():
        return {line["page"]["names"][0]: line["page"]["again"]
                for line in _show(client, app, report)["checks"][0]["findings"] if line["page"].get("names")}
    with TestClient(app) as client:
        assert _marks() == {"m": True, "other": False}
        assert client.post("/api/models/rename", json={"model": "m", "new_name": "now"}).status_code == 200
        assert _marks() == {"now": True, "other": False}


@pytest.mark.parametrize("sent, status, says", [
    ({**_SCAN_ONLY, "scan_again": "nobody"}, 404, "nobody is not in the model list."),
    ({**_SCAN_ONLY, "scan_again": "gone"}, 409, "the file of gone is not there."),
    ({**_SCAN_ONLY, "scan_again": "voice"}, 409, "localm has no scan for the kind of model voice is."),
    ({**_SCAN_ONLY, "scan_again": 7}, 400, "names one model"),
    ({**_SCAN_ONLY, "scan_again": ["gone"]}, 400, "names one model"),
    ({"scan_models": True, "scan_again": "gone"}, 400, "names one model"),
    ({"scan_again": "gone"}, 400, "names one model"),
])
def test_a_model_that_cannot_be_scanned_again_is_refused_with_the_reason(app, tmp_path, stub_run, sent, status, says):
    from tests.test_gguf_integrity_scan import _register
    _register("gone", tmp_path / "gone.gguf")
    (tmp_path / "voice").mkdir()
    _register("voice", tmp_path / "voice")
    stub_run(_made_scan())
    with TestClient(app) as client:
        res = client.post("/api/doctor/run", json=sent)
        assert res.status_code == status and says in res.json()["detail"]
        assert client.get("/api/doctor").json()["model_scan"]["job_id"] is None
    assert stub_run.scan_again_seen == []


def test_a_model_is_not_scanned_again_while_a_scan_runs(app, tmp_path, stub_run):
    _planted(tmp_path, "m")
    gate = threading.Event()
    stub_run(_made_scan(), block=gate)
    try:
        with TestClient(app) as client:
            assert client.post("/api/doctor/run", json=_SCAN_ONLY).status_code == 200
            assert client.post("/api/doctor/run", json={**_SCAN_ONLY, "scan_again": "m"}).status_code == 409
    finally:
        gate.set()
    assert stub_run.scan_again_seen == [""]


def test_a_stopped_scan_ends_its_process_and_leaves_the_scan_before(app, monkeypatch):
    started = threading.Event()

    class _Child:
        ended = threading.Event()

        def poll(self):
            return 1 if self.ended.is_set() else None

        def terminate(self):
            self.ended.set()
    child = _Child()

    def _run(*, on_start, **kw):
        on_start(child)
        started.set()
        assert child.ended.wait(10)
        return d.DiagnosticsReport(verdict=d.ERROR, error="it printed no result")
    monkeypatch.setattr(d, "run_report_isolated", _run)
    app.state.model_scan_run["report"] = _made_scan().as_dict()
    with TestClient(app) as client:
        job_id = client.post("/api/doctor/run", json=_SCAN_ONLY).json()["job_id"]
        assert started.wait(10)
        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
        assert child.ended.wait(10)
        for _ in range(20):
            scan = client.get("/api/doctor").json()["model_scan"]
            assert not scan["running"] and scan["report"]["error"] == "it was stopped before it was finished"
            time.sleep(0.01)
    assert scan["report"]["checks"][0]["summary"] == "a problem"
