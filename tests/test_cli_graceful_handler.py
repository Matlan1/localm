# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end coverage for the cross-cutting graceful-failure handler
(_GracefulGroup in cli.py).

An unexpected crash in ANY subcommand must become a "sorry X for Y" + bug report
(exit 1), not a raw traceback; a typed LocalmError carries its own summary/reason;
ordinary Click usage errors and Ctrl+C pass through untouched; and a failure
INSIDE reporting must not recurse into the hard crash we are trying to avoid.
"""

from __future__ import annotations

import click
from click.testing import CliRunner

from localm import bugreport
from localm.cli import _GracefulGroup


def _group():
    @click.group(cls=_GracefulGroup)
    def g():
        pass

    @g.command()
    def boom():
        raise RuntimeError("kaboom")

    @g.command()
    def known():
        raise bugreport.LocalmError("known bad thing", reason="because reasons")

    @g.command("usage")
    def usage_cmd():
        raise click.ClickException("you used it wrong")

    @g.command("busy")
    def busy_cmd():
        from localm.storekit import StoreFileBusy
        raise StoreFileBusy(13, "config.json could not be replaced: try again",
                            "/data/config.json")

    return g


def test_unexpected_exception_is_caught_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setenv("LOCALM_KEEP_DIAGNOSTICS", "1")
    res = CliRunner().invoke(_group(), ["boom"])
    assert res.exit_code == 1
    assert "Sorry -" in res.output
    assert "unexpected error" in res.output
    assert list((tmp_path / "bug-reports").glob("*.md"))   # a report was written


def test_unexpected_exception_in_privacy_mode_writes_no_report(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr("localm.config.load_config", lambda *a, **k: {})
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    monkeypatch.delenv("LOCALM_KEEP_DIAGNOSTICS", raising=False)
    res = CliRunner().invoke(_group(), ["boom"])
    assert res.exit_code == 1
    assert "Sorry -" in res.output
    assert "Privacy mode: no bug report was saved." in res.output
    assert not (tmp_path / "bug-reports").exists()


def test_localm_error_uses_summary_and_reason(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    res = CliRunner().invoke(_group(), ["known"])
    assert res.exit_code == 1
    assert "known bad thing" in res.output
    assert "because reasons" in res.output


def test_click_usage_error_passes_through(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    res = CliRunner().invoke(_group(), ["usage"])
    # Rendered by Click as a usage error, NOT routed to the bug reporter.
    assert "Sorry -" not in res.output
    assert "you used it wrong" in res.output


def test_reporting_failure_does_not_recurse(tmp_path, monkeypatch):
    # If report_failure itself blows up, the handler must still exit cleanly (1),
    # not propagate a second exception.
    def boom_reporter(**k):
        raise RuntimeError("reporter itself broke")
    monkeypatch.setattr(bugreport, "report_failure", boom_reporter)
    res = CliRunner().invoke(_group(), ["boom"])
    assert res.exit_code == 1
    assert "localm failed" in res.output


def test_broken_pipe_passes_through_without_reporting(tmp_path, monkeypatch):
    # A closed pipe (localm ... | head) surfaces as BrokenPipeError: no report,
    # no traceback cascade, a clean SIGPIPE-style exit.
    import errno as _errno
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    reported = []
    monkeypatch.setattr(bugreport, "report_failure",
                        lambda **k: reported.append(k))

    @click.group(cls=_GracefulGroup)
    def g():
        pass

    @g.command()
    def bpipe():
        raise BrokenPipeError(_errno.EPIPE, "broken pipe")

    res = CliRunner().invoke(g, ["bpipe"])
    assert res.exit_code == 0               # clean exit, not a crash/exit 1
    assert reported == []                   # NOT reported as a bug
    assert "Sorry -" not in res.output
    assert "localm failed" not in res.output


def test_a_busy_store_file_is_an_error_line_without_a_report(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setenv("LOCALM_KEEP_DIAGNOSTICS", "1")
    res = CliRunner().invoke(_group(), ["busy"])
    assert res.exit_code == 1
    assert "Error: config.json could not be replaced: try again" in res.output
    assert "Sorry -" not in res.output
    assert not list((tmp_path / "bug-reports").glob("*.md"))
