# SPDX-License-Identifier: AGPL-3.0-or-later
"""A bug report attaches the log this process writes (also when it inherited the
file from a parent), names why no log was attached, and carries the running
localm version in its Dependencies list."""

import importlib.metadata
import os

import pytest

from localm import bugreport, debuglog

_ERROR_LINE = "2026-10-09 11:59:03,004 ERROR    localm.engine: load failed for the report"


@pytest.fixture
def logs(monkeypatch, tmp_path):
    folder = tmp_path / "logs"
    folder.mkdir()
    monkeypatch.setattr(debuglog, "logs_dir", lambda: folder)
    monkeypatch.delenv("LOCALM_DEBUG", raising=False)
    return folder


def test_a_log_file_inherited_from_a_parent_is_attached(logs, monkeypatch):
    inherited = logs / f"localm_2026-10-09_115900_{os.getpid() + 1}.log"
    inherited.write_text(_ERROR_LINE + "\n", encoding="utf-8")
    monkeypatch.setenv("LOCALM_DEBUG", str(inherited))
    digest, reason = bugreport._recent_log_tail_result(pid=os.getpid())
    assert reason == ""
    assert "load failed for the report" in digest


def test_a_log_named_for_this_pid_is_still_found_without_the_env_var(logs):
    own = logs / f"localm_2026-10-09_115900_{os.getpid()}.log"
    own.write_text(_ERROR_LINE + "\n", encoding="utf-8")
    digest, reason = bugreport._recent_log_tail_result(pid=os.getpid())
    assert reason == ""
    assert "load failed for the report" in digest


def test_another_runs_log_is_not_taken_for_this_one(logs, monkeypatch):
    other = logs / f"localm_2026-10-09_115900_{os.getpid() + 1}.log"
    other.write_text(_ERROR_LINE + "\n", encoding="utf-8")
    digest, reason = bugreport._recent_log_tail_result(pid=os.getpid())
    assert digest == ""
    assert reason == bugreport._LOG_UNAVAILABLE_NO_FILE


def test_console_only_debug_logging_says_it_writes_no_file(logs, monkeypatch):
    monkeypatch.setenv("LOCALM_DEBUG", "1")
    digest, reason = bugreport._recent_log_tail_result(pid=os.getpid())
    assert digest == ""
    assert reason == bugreport.logs._LOG_UNAVAILABLE_CONSOLE_ONLY
    assert "console only" in reason


def test_the_dependencies_list_names_the_running_localm_version(monkeypatch):
    from localm import _version

    real = importlib.metadata.version
    monkeypatch.setattr(_version, "read_version", lambda *a, **k: "9.8.7")
    monkeypatch.setattr(
        importlib.metadata, "version",
        lambda dist: "0.0.1-stale" if dist == "localm" else real(dist))
    assert bugreport.diagnostics._dependency_versions()["localm"] == "9.8.7"
