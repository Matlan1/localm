# SPDX-License-Identifier: AGPL-3.0-or-later
"""A scheduled chat job searches the web only for the owner and for a key that may
use the web; the result of another key's job says that it was answered without."""

from __future__ import annotations

import pytest

from localm.plugins.builtin.jobs import runner, webtool
from localm.plugins.builtin.jobs.store import Job
from tests._web_retrieval_fixtures import Transport, allow_public, serve_wikipedia
from tests.test_jobs_web_search import _ANSWER, _TOOL_CALL, ScriptedEngine


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    return tmp_path


@pytest.fixture
def web(home, monkeypatch):
    allow_public(monkeypatch)
    transport = Transport().install(monkeypatch)
    serve_wikipedia(transport, [("Paris", "", "Paris is the capital of France.")])
    return transport


def _key(*scopes):
    from localm import auth
    return auth._hash_key(auth.create_key("k", list(scopes), allow_privileged=True)["key"])


def _job(owner):
    return Job(name="weather", task_kind="chat", prompt="weather in Paris?",
               schedule_kind="interval", schedule=3600, owner=owner)


def test_a_job_of_a_key_without_web_looks_nothing_up_and_says_so(web):
    engine = ScriptedEngine([_TOOL_CALL, _ANSWER])

    result = runner.run_job(_job(_key("jobs", "chat")), engine=engine)

    assert result["status"] == "ok", result
    assert web.urls() == []
    assert result["no_web"] is True
    assert engine.seen[0][0]["content"] == webtool.NO_RIGHT_SYSTEM
    assert "may not use the web" in webtool.NO_RIGHT_SYSTEM


@pytest.mark.parametrize("made_by", ["a key with web", "an admin key", "the owner"])
def test_a_job_that_may_use_the_web_looks_things_up(web, made_by):
    owner = {"a key with web": lambda: _key("jobs", "chat", "web"),
             "an admin key": lambda: _key("admin"),
             "the owner": lambda: None}[made_by]()

    result = runner.run_job(_job(owner), engine=ScriptedEngine([_TOOL_CALL, _ANSWER]))

    assert result["status"] == "ok", result
    assert web.urls()
    assert "no_web" not in result


def test_a_key_without_web_does_not_make_the_job_need_a_model_with_tools(web, monkeypatch):
    from localm.inference import capability_routing as cr
    asked = []
    real = cr.request_needs
    monkeypatch.setattr(cr, "request_needs",
                        lambda messages, required=(): asked.append(list(required)) or real(messages, required=required))

    runner._headless_routed_model(_job(_key("jobs", "chat")))
    runner._headless_routed_model(_job(_key("jobs", "chat", "web")))

    assert asked == [[], ["tool_use"]]


def test_job_run_and_job_results_say_that_there_was_no_web(home, monkeypatch):
    from click.testing import CliRunner

    from localm import instances
    from localm.plugins.builtin.jobs import cli
    from localm.plugins.builtin.jobs.store import JobStore

    store = JobStore(home / "jobs")
    job = store.add(_job(None))
    monkeypatch.setattr(cli, "_store", lambda: store)
    monkeypatch.setattr(instances, "find_attachable", lambda *a, **k: None)
    monkeypatch.setattr(runner, "run_job", lambda j, engine=None: {
        "status": "ok", "output": "sunny", "error": None, "started": 1.0, "finished": 2.0, "no_web": True})

    ran = CliRunner().invoke(cli.main, ["run", job.id])
    shown = CliRunner().invoke(cli.main, ["results", job.id])

    assert ran.exit_code == 0 and shown.exit_code == 0, ran.output + shown.output
    assert cli.NO_WEB_RIGHT in ran.output
    assert cli.NO_WEB_RIGHT in shown.output


def test_a_running_server_does_not_ask_for_tools_for_a_key_without_web(web, monkeypatch):
    from types import SimpleNamespace

    from localm.inference import http_server as hs
    asked = []
    monkeypatch.setattr(hs, "_server_loop", SimpleNamespace(is_running=lambda: True))
    monkeypatch.setattr(hs, "plan_capability_route",
                        lambda model, messages, required, **kw: asked.append(list(required)) or SimpleNamespace(
                            resolved=None, suggested=None, routed=False))
    live = object()

    assert runner._served_engine(_job(_key("jobs", "chat")), live) is live
    assert runner._served_engine(_job(_key("jobs", "chat", "web")), live) is live

    assert asked == [[], ["tool_use"]]
