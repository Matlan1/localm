# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm run` logs the worker exit reason when the model worker dies mid-reply,
so a bug report's log carries it (the backend lowers its own line for this
failure, and the standalone CLI is the one path that does not re-log it)."""

import logging
from unittest.mock import MagicMock

import pytest

from localm.inference.backends.base import WorkerDiedError

REASON = "the model worker exited during the reply (worker exit code 3221225477)"


def _worker_records(caplog):
    """The INFO records carrying the exit reason; asserts none is WARNING or
    above (the console mirror shows WARNING+ and the CLI already prints it)."""
    carrying = [r for r in caplog.records
                if "worker exit code 3221225477" in r.getMessage()]
    assert all(r.levelno == logging.INFO for r in carrying), carrying
    return carrying


def _engine_raising(exc):
    engine = MagicMock(name="EngineInstance")
    engine.__enter__ = MagicMock(return_value=engine)
    engine.__exit__ = MagicMock(return_value=False)
    engine.chat_stream = MagicMock(side_effect=exc)
    return engine


def test_single_prompt_path_logs_the_exit_reason_at_info(
        cli_runner, tmp_path, monkeypatch, caplog):
    model_f = tmp_path / "some-model.gguf"
    model_f.write_bytes(b"GGUF")
    engine_cls = MagicMock(name="Engine",
                           return_value=_engine_raising(WorkerDiedError(REASON + "\ndetail")))
    monkeypatch.setattr("localm.inference.engine.Engine", engine_cls)
    monkeypatch.setattr("localm.instances.attach_target", lambda *a, **k: None)

    from localm.cli.chat import run
    with caplog.at_level(logging.DEBUG, logger="localm"):
        result = cli_runner.invoke(run, [str(model_f), "--no-server", "-p", "hi"])

    assert result.exit_code == 1, result.output
    assert REASON in result.output
    assert len(_worker_records(caplog)) == 1, [r.getMessage() for r in caplog.records]
    assert "detail" not in _worker_records(caplog)[0].getMessage()


def test_interactive_path_logs_the_exit_reason_at_info(monkeypatch, caplog):
    from localm.cli import chat as chat_mod
    engine = _engine_raising(WorkerDiedError(REASON))
    engine.display_name = "m"
    engine.context_capacity.return_value = 4096
    engine.count_tokens.return_value = 3
    answers = iter(["hello"])

    def _input(*a, **kw):
        try:
            return next(answers)
        except StopIteration as e:
            raise EOFError() from e
    monkeypatch.setattr(chat_mod.console, "input", _input)

    with caplog.at_level(logging.DEBUG, logger="localm"):
        chat_mod._interactive(engine, None, {})

    assert len(_worker_records(caplog)) == 1, [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("exc", [RuntimeError("attached server error"),
                                 ValueError("bad")])
def test_other_failures_are_not_logged_as_worker_deaths(exc, caplog):
    from localm.cli.chat import _log_worker_death
    with caplog.at_level(logging.DEBUG, logger="localm"):
        _log_worker_death(exc)
    assert caplog.records == []


import pytest as _pytest_for_listener  # noqa: E402

@_pytest_for_listener.fixture(autouse=True)
def _the_stubbed_instance_listener_is_ours(monkeypatch):
    """The instance these tests fake has no listening socket; the attach
    drops an instance whose listener this OS user does not run."""
    monkeypatch.setattr("localm.peer_routing.peer_listener_is_ours",
                        lambda host, port: True)
