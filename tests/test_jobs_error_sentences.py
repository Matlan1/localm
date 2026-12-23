# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a failed job's result says, and what the log says about it."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from localm import debuglog


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    return tmp_path


@pytest.fixture
def no_model(monkeypatch):
    """A run that resolves no engine, with a memory plugin that has work."""
    from localm.plugins import lookup
    from localm.plugins.builtin.jobs import runner
    monkeypatch.setattr(runner, "_served_engine", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_load_engine", lambda model: (None, False))
    memory = SimpleNamespace(synthesis_skip_reason=lambda: None, synthesize_memory=None)
    monkeypatch.setattr(lookup, "plugin_api", lambda *a: memory)


def _job(**kw):
    from localm.plugins.builtin.jobs.store import Job
    fields = dict(id="abc123", name="Digest", task_kind="chat", prompt="hi",
                  schedule_kind="interval", schedule=3600)
    fields.update(kw)
    return Job(**fields)


class _Boom:
    def chat_stream(self, messages, **kw):
        raise KeyError("secret-word")
        yield  # pragma: no cover


@pytest.mark.parametrize("kind", ["chat", "memory"])
def test_a_job_with_no_model_says_what_to_do(home, no_model, kind):
    from localm.plugins.builtin.jobs.runner import run_job
    result = run_job(_job(task_kind=kind), engine=None)
    assert result["status"] == "error", result
    assert result["error"] == ("No model to run this job. Add one on the Models page, "
                               "or with 'localm pull'.")


def test_a_librarys_error_keeps_its_class_name(home):
    from localm.plugins.builtin.jobs.runner import run_job
    result = run_job(_job(), engine=_Boom())
    assert result["error"] == "KeyError: 'secret-word'"


def test_a_refused_job_reads_as_a_sentence(home, monkeypatch):
    from localm.plugins.builtin.jobs import runner
    monkeypatch.setattr(runner, "_creator_refusal", lambda job: "The key was revoked.")
    assert runner.run_job(_job())["error"] == "The key was revoked."


def test_a_missing_collection_says_what_to_do(home):
    from localm.plugins.builtin.jobs.runner import run_job
    result = run_job(_job(task_kind="rag", collection="notes", prompt=""))
    assert result["error"] == ("There is no collection 'notes'. Create it on the Knowledge "
                               "page, or remove this job.")


def test_the_log_holds_the_class_and_text(home, monkeypatch, caplog):
    from localm.plugins.builtin.jobs.runner import run_job
    monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: True)
    with caplog.at_level(logging.WARNING):
        run_job(_job(), engine=_Boom())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "jobs: job abc123 (chat) failed: KeyError" in text
    assert "failure cause: KeyError: 'secret-word'" in text


def test_a_failure_localm_explains_logs_no_warning(home, no_model, monkeypatch, caplog):
    from localm.plugins.builtin.jobs.runner import run_job
    monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: True)
    with caplog.at_level(logging.INFO):
        run_job(_job(), engine=None)
    lines = [r for r in caplog.records if "abc123" in r.getMessage()]
    assert any("failed: JobError" in r.getMessage() for r in lines)
    assert any("failure cause: JobError: No model to run" in r.getMessage() for r in lines)
    assert all(r.levelno < logging.WARNING for r in lines), [r.getMessage() for r in lines]


def test_privacy_mode_keeps_the_text_out_of_the_log(home, monkeypatch, caplog):
    from localm.plugins.builtin.jobs.runner import run_job
    monkeypatch.setattr(debuglog, "debug_content_enabled", lambda: False)
    monkeypatch.setattr(debuglog, "debug_enabled", lambda: True)
    with caplog.at_level(logging.WARNING):
        run_job(_job(), engine=_Boom())
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "failed: KeyError (cause withheld in privacy mode)" in text
    assert "secret-word" not in text
