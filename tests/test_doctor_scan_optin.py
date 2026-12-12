# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model integrity scan in doctor is opt-in.

`localm doctor` does not scan the registered models; `--scan-models` does, and
the isolated run the GUI uses takes the same option. `localm pull` and `localm
add` keep scanning what they register (tests/test_gguf_integrity_scan.py)."""

import importlib

import localm.cli as cli
from localm import diagnostics
from localm.model_manager import model_scan

doctor_mod = importlib.import_module("localm.cli.doctor")


def _quiet_checks_but_the_scan(monkeypatch):
    real_scan = doctor_mod._check_model_integrity
    for name in dir(doctor_mod):
        if name.startswith("_check_"):
            monkeypatch.setattr(doctor_mod, name, lambda *a, **k: None)
    monkeypatch.setattr(doctor_mod, "_check_model_integrity", real_scan)
    monkeypatch.setattr(doctor_mod, "_check_llama_lib", lambda *a, **k: True)
    monkeypatch.setattr(doctor_mod, "_check_gpu_driver", lambda *a, **k: False)
    monkeypatch.setattr(doctor_mod, "_check_vram_torch", lambda *a, **k: False)
    monkeypatch.setattr(doctor_mod, "_check_packages", lambda *a, **k: {})


def _spy_on_the_scan(monkeypatch):
    calls = []

    def _scan(*a, **k):
        calls.append((a, k))
        return []

    monkeypatch.setattr(model_scan, "scan_registered", _scan)
    return calls


def test_doctor_by_default_does_not_scan_the_models(cli_runner, monkeypatch):
    _quiet_checks_but_the_scan(monkeypatch)
    calls = _spy_on_the_scan(monkeypatch)

    result = cli_runner.invoke(cli.doctor, [])

    assert result.exit_code == 0, result.output
    assert calls == []
    assert "model integrity" not in result.output


def test_the_scan_models_switch_scans_the_registered_models(cli_runner, monkeypatch):
    _quiet_checks_but_the_scan(monkeypatch)
    calls = _spy_on_the_scan(monkeypatch)

    result = cli_runner.invoke(cli.doctor, ["--scan-models"])

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert "no registered model has files to scan" in result.output


def test_a_serious_finding_fails_doctor_only_when_asked_to_scan(cli_runner, monkeypatch):
    _quiet_checks_but_the_scan(monkeypatch)
    rec = {"verdict": "findings", "severity": "high", "finding_count": 1,
           "findings": [{"message": "a program after the last tensor"}]}
    monkeypatch.setattr(model_scan, "scan_registered",
                        lambda *a, **k: [(["bad"], None, rec)])

    assert cli_runner.invoke(cli.doctor, []).exit_code == 0
    scanned = cli_runner.invoke(cli.doctor, ["--scan-models"])
    assert scanned.exit_code == 1, scanned.output
    assert "model bad" in scanned.output


def test_the_help_names_the_switch(cli_runner):
    result = cli_runner.invoke(cli.doctor, ["--help"])
    assert "--scan-models" in result.output


def test_the_isolated_run_adds_the_scan_only_when_asked(monkeypatch):
    seen = []

    def _fake_run_checks(on_check_start=None, *, scan_models=False):
        seen.append(scan_models)
        return []

    monkeypatch.setattr(diagnostics, "run_checks", _fake_run_checks)
    diagnostics.run_report()
    diagnostics.run_report(scan_models=True)
    assert seen == [False, True]


def test_run_checks_runs_the_scan_as_a_sixth_check_only_when_asked(monkeypatch):
    def ok(key):
        return diagnostics.CheckResult(key=key, label=key, status=diagnostics.OK,
                                       summary="", findings=())
    monkeypatch.setattr(diagnostics, "check_llama_lib", lambda: ok("llama_lib"))
    monkeypatch.setattr(diagnostics, "check_native_abi", lambda: ok("native_abi"))
    monkeypatch.setattr(diagnostics, "check_worker_spawn", lambda: ok("worker_spawn"))
    monkeypatch.setattr(diagnostics, "check_venv_creation", lambda: ok("venv"))
    monkeypatch.setattr(diagnostics, "check_hf_backend", lambda: ok("hf_backend"))
    scans = []
    monkeypatch.setattr(diagnostics, "check_model_integrity",
                        lambda on_progress=None: scans.append(1) or ok(diagnostics.MODEL_SCAN_KEY))
    progress = []

    plain = diagnostics.run_checks(lambda *ev: progress.append(ev))
    assert [r.key for r in plain] == list(diagnostics.CHECK_KEYS)
    assert scans == []
    assert {ev[3] for ev in progress} == {5}

    progress.clear()
    scanned = diagnostics.run_checks(lambda *ev: progress.append(ev), scan_models=True)
    assert [r.key for r in scanned] == [*diagnostics.CHECK_KEYS, diagnostics.MODEL_SCAN_KEY]
    assert scans == [1]
    assert {ev[3] for ev in progress} == {6}
    assert progress[-1][0] == diagnostics.MODEL_SCAN_KEY


def test_the_child_process_gets_the_switch_only_when_asked(monkeypatch):
    commands = []

    class _Done(Exception):
        pass

    def _popen(cmd, **kw):
        commands.append(cmd)
        raise _Done

    monkeypatch.setattr(diagnostics.subprocess, "Popen", _popen)
    for scan in (False, True):
        try:
            diagnostics.run_report_isolated(scan_models=scan)
        except _Done:
            pass
    # run_report_isolated turns a start failure into an ERROR report rather than
    # raising, so the commands are what is compared.
    assert "--scan-models" not in commands[0]
    assert commands[1][-1] == "--scan-models"
