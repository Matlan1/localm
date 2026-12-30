# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stopping a running scheduled job: the run ends, is recorded as ``stopped``
with the text so far, and the job stays. No model and no network."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.inference.backends.base import stream_stop_requested
from localm.jobmanager import JobManager
from localm.plugins.builtin.jobs import cli, plug, runner
from localm.plugins.builtin.jobs.store import Job, JobStore, RunStopped
from tests._coder_agent import hold_the_real_agent


@pytest.fixture
def home(tmp_path, monkeypatch):
    data = tmp_path / "home"
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", data)
    monkeypatch.setattr(cfg, "MODELS_DIR", data / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", data / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", data / "registry.json")
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    # Loading the jobs plugin sets the tracker; this puts it back after a test.
    monkeypatch.setattr(runner, "_run_tracker", None)
    return data


def _job(**kw) -> Job:
    base = dict(name="nightly", task_kind="chat", prompt="hi",
                schedule_kind="interval", schedule=3600)
    base.update(kw)
    return JobStore().add(Job(**base))


class _Stopping:
    """Yields three tokens, stops the job, then yields more."""

    def __init__(self, job_id):
        self.job_id = job_id
        self.produced = []
        self.closed = False

    def chat_stream(self, messages, **kw):
        try:
            for piece in ("a", "b", "c"):
                self.produced.append(piece)
                yield piece
            assert runner.stop_run(self.job_id) is True
            for piece in ("d", "e"):
                self.produced.append(piece)
                yield piece
        finally:
            self.closed = True


class _Waiting:
    """Produces no token until the published stop check says so, as a model
    reading a long prompt does."""

    def __init__(self):
        self.started = threading.Event()

    def chat_stream(self, messages, **kw):
        self.started.set()
        end = time.monotonic() + 20
        while not stream_stop_requested() and time.monotonic() < end:
            time.sleep(0.02)
        return
        yield  # pragma: no cover


def _run_in_thread(fn):
    result = {}
    thread = threading.Thread(target=lambda: result.update(fn()))
    thread.start()
    return thread, result


def test_a_reply_is_ended_between_tokens_and_kept(home):
    job = _job()
    engine = _Stopping(job.id)
    before = time.time()
    result = runner.run_job(job, engine=engine)
    assert result["status"] == "stopped"
    assert result["output"] == "abcd", "what had arrived is kept"
    assert result["error"] is None
    assert engine.closed and "e" not in engine.produced
    kept = JobStore().get(job.id)
    assert kept.last_run >= before, "the run is not due again at once"
    assert kept.enabled and kept.schedule == 3600


def test_a_stop_reaches_a_model_before_its_first_token(home):
    job = _job()
    engine = _Waiting()
    thread, result = _run_in_thread(lambda: runner.run_job(job, engine=engine))
    assert engine.started.wait(5)
    assert runner.running_runs()[job.id]["stopping"] is False
    assert runner.stop_run(job.id) is True
    thread.join(5)
    assert not thread.is_alive()
    assert result["status"] == "stopped"
    assert job.id not in runner.running_runs()


def test_a_stop_during_the_load_keeps_the_reply_from_starting(home, monkeypatch):
    job = _job()
    engine = _Stopping(job.id)

    def load(model):
        assert runner.stop_run(job.id) is True
        return engine, True

    monkeypatch.setattr(runner, "_load_engine", load)
    result = runner.run_job(job, engine=None)
    assert result["status"] == "stopped"
    assert engine.produced == []


def test_stopping_a_job_that_is_not_running_says_no(home):
    assert runner.stop_run(_job().id) is False


def test_a_background_reply_is_ended_and_its_stream_closed():
    from localm.inference.background_generation import background_complete
    stop = threading.Event()
    seen = []

    class Engine:
        def chat_stream(self, messages, **kw):
            try:
                for piece in "abcdef":
                    seen.append(piece)
                    if piece == "b":
                        stop.set()
                    yield piece
            finally:
                seen.append("closed")

    assert background_complete(Engine(), "p", stop_requested=stop.is_set) == "ab"
    assert seen == ["a", "b", "closed"]


def test_a_coder_run_is_cancelled_and_recorded_as_stopped(home, tmp_path, monkeypatch):
    work = tmp_path / "proj"
    work.mkdir()
    job = _job(task_kind="coder", prompt="x", cwd=str(work))
    seen = {}

    class FakeAgent:
        def __init__(self, backend, cwd, **kw):
            self.cancelled_with = None

        def cancel(self, reason="cancelled"):
            self.cancelled_with = reason

        def run_task(self, prompt):
            seen["stream_unseen"] = self.stream_unseen
            assert runner.stop_run(job.id) is True
            seen["cancel"] = self.cancelled_with
            return "half done"

        def close(self):
            return None

    monkeypatch.setattr(runner, "_coder_backend", lambda j: object())
    import localm.plugins.coder.agent as agent_mod
    hold_the_real_agent()
    monkeypatch.setattr(agent_mod, "Agent", FakeAgent)
    result = runner.run_job(job, engine=None)
    assert result["status"] == "stopped"
    assert result["output"] == "half done"
    assert seen == {"stream_unseen": True, "cancel": "the run was stopped"}


def test_a_coder_run_stopped_before_it_starts_is_still_closed(home, tmp_path, monkeypatch):
    work = tmp_path / "proj"
    work.mkdir()
    job = _job(task_kind="coder", prompt="x", cwd=str(work))
    seen = []

    class FakeAgent:
        def __init__(self, backend, cwd, **kw):
            assert runner.stop_run(job.id) is True

        def cancel(self, reason="cancelled"):
            seen.append("cancel")

        def run_task(self, prompt):
            seen.append("run")
            return "ran"

        def close(self):
            seen.append("close")

    monkeypatch.setattr(runner, "_coder_backend", lambda j: object())
    import localm.plugins.coder.agent as agent_mod
    hold_the_real_agent()
    monkeypatch.setattr(agent_mod, "Agent", FakeAgent)
    assert runner.run_job(job, engine=None)["status"] == "stopped"
    assert "run" not in seen and seen[-1] == "close"


@pytest.mark.parametrize("call", ["extract", "judge"])
def test_a_stop_is_not_taken_for_a_failed_memory_call(call):
    from localm.memory import consolidate

    def complete(prompt):
        raise RunStopped()

    with pytest.raises(RunStopped):
        if call == "extract":
            consolidate.summarize_session(complete, "a session")
        else:
            consolidate.judge_episode(complete, "an episode")


@pytest.mark.parametrize("part", ["prune", "store"])
def test_a_stop_leaves_the_episode_steps_of_a_memory_pass(part, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from localm.plugins.builtin.memory import plug as memory_plug

    def stopped(*args):
        raise RunStopped()

    episode = SimpleNamespace(id="1", kind="episodic", source="synth", meta={},
                              text="an episode")
    with pytest.raises(RunStopped):
        if part == "prune":
            memory_plug._prune_trivial_episodes(
                SimpleNamespace(all=lambda: [episode]), stopped)
        else:
            monkeypatch.setattr(memory_plug, "_home", stopped)
            memory_plug._store_episodes(SimpleNamespace(path=tmp_path / "m.jsonl"), None, embed_fn=None)


def test_a_reply_nobody_sees_is_streamed_when_asked(tmp_path):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.backends.base import BaseLLMBackend

    asked = []

    class Backend(BaseLLMBackend):
        native_tools = False

        @property
        def model_id(self):
            return "stub"

        def chat(self, messages, **kw):
            asked.append("chat")
            return "whole"

        def chat_stream(self, messages, **kw):
            asked.append("stream")
            yield "piece"

    agent = Agent(Backend(), cwd=tmp_path)
    agent.stream_unseen = True
    assert agent._call_llm([{"role": "user", "content": "x"}], interactive=False) == "piece"
    assert asked == ["stream"]
    child = Agent(Backend(), cwd=tmp_path)
    child.parent = agent
    assert child.stream_unseen is True


def test_a_stop_ends_a_reply_that_is_still_only_reasoning(tmp_path):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.backends.base import BaseLLMBackend

    sent = []

    class Thinking(BaseLLMBackend):
        native_tools = False

        @property
        def model_id(self):
            return "stub"

        def chat(self, messages, **kw):
            raise AssertionError("not streamed")

        def chat_stream(self, messages, on_reasoning=None, **kw):
            for number in range(50):
                sent.append(number)
                if number == 3:
                    agent.request_stop()
                try:
                    on_reasoning("hm ")
                except Exception:  # as the HTTP backend does around its sink
                    pass
            yield "answer"

    agent = Agent(Thinking(), cwd=tmp_path)
    agent.stream_unseen = True
    assert agent._call_llm([{"role": "user", "content": "x"}], interactive=False) == ""
    assert sent == [0, 1, 2, 3]


def test_the_operations_list_entry_cancels_the_run_and_ends_with_it(home):
    manager = JobManager()
    stops = []
    entry = manager.track("scheduled-job", owner=None, label="nightly",
                          on_cancel=lambda: stops.append(1))
    row = next(r for r in manager.snapshot() if r["id"] == entry.id)
    assert (row["label"], row["status"], row["cancellable"]) == ("nightly", "running", True)
    entry.cancel()
    assert stops == [1]
    manager.end_tracked(entry, "cancelled")
    row = next(r for r in manager.snapshot() if r["id"] == entry.id)
    assert row["status"] == "cancelled" and row["finished_at"] is not None


def test_an_ownerless_run_is_listed_for_the_owner_key_only_once_keys_exist(home, monkeypatch):
    from localm import auth
    from localm.media import held
    app = _app(home)
    for keys, owner in ((False, None), (True, held.OWNER_ONLY)):
        monkeypatch.setattr(auth, "any_key_configured", lambda keys=keys: keys)
        finished = plug._list_as_operation(_job(), lambda: None)
        [entry] = [r for r in app.state.jobs.snapshot() if r["status"] == "running"]
        assert app.state.jobs.get(entry["id"]).owner == owner
        finished("stopped")


def _app(home):
    from localm.plugins.engine import PluginManager
    app = FastAPI()
    app.state.jobs = JobManager()
    store_root = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin"
    PluginManager(app, store_root=store_root, installed_root=home / "plugins").install("jobs")
    return app


def test_the_stop_route_and_the_operations_list_end_the_same_run(home):
    app = _app(home)
    with TestClient(app) as client:
        job = _job()
        assert client.post(f"/api/jobs/{job.id}/stop").status_code == 409

        for stop in ("route", "entry"):
            engine = _Waiting()
            thread, result = _run_in_thread(
                lambda engine=engine: runner.run_job(JobStore().get(job.id), engine=engine))
            assert engine.started.wait(5)
            [entry] = [r for r in app.state.jobs.snapshot() if r["status"] == "running"]
            assert entry["label"] == "nightly"
            assert client.get(f"/api/jobs/{job.id}").json()["running"]["stopping"] is False
            if stop == "route":
                r = client.post(f"/api/jobs/{job.id}/stop")
                assert r.status_code == 200 and r.json()["status"] == "stopping"
            else:
                app.state.jobs.get(entry["id"]).cancel()
            thread.join(5)
            assert result["status"] == "stopped", stop
            assert client.get(f"/api/jobs/{job.id}").json()["running"] is None
        assert [r for r in app.state.jobs.snapshot() if r["status"] == "running"] == []


def test_cli_stop_asks_every_server_and_says_when_none_runs_it(home, monkeypatch):
    job = _job()
    monkeypatch.setattr(cli, "_all_servers", lambda: [("http://one", {}), ("http://two", {})])
    asked = []

    def answer(job_id, url, entry):
        asked.append(url)
        return "stopping" if url == "http://two" else "not running"

    monkeypatch.setattr(cli, "_stop_on_server", answer)
    monkeypatch.setattr(cli, "_running_there", lambda job_id, url, entry: False)
    done = CliRunner().invoke(cli.main, ["stop", job.id])
    assert done.exit_code == 0, done.output
    assert asked == ["http://one", "http://two"]
    assert "Stopped this run of nightly. Its schedule is unchanged." in done.output

    monkeypatch.setattr(cli, "_all_servers", lambda: [])
    none = CliRunner().invoke(cli.main, ["stop", job.id])
    assert none.exit_code == 1
    assert "No localm server is running this job." in none.output


@pytest.mark.parametrize("answers, said", [
    ([True, True, False], "Stopped this run of nightly."),
    ([True] * 1000, "Stopping nightly. It ends once its current step is finished."),
    ([None], "Stopping nightly. It ends once its current step is finished."),
])
def test_stopped_is_only_said_once_the_run_has_ended(home, monkeypatch, answers, said):
    job = _job()
    monkeypatch.setattr(cli, "_all_servers", lambda: [("http://one", {})])
    monkeypatch.setattr(cli, "_stop_on_server", lambda *a: "stopping")
    monkeypatch.setattr(cli, "_STOP_WAIT_S", 1.2)
    states = list(answers)
    monkeypatch.setattr(cli, "_running_there",
                        lambda *a: states.pop(0) if len(states) > 1 else states[0])
    done = CliRunner().invoke(cli.main, ["stop", job.id])
    assert done.exit_code == 0, done.output
    assert said in done.output
    assert done.output.count("Stopped this run") == (1 if said.startswith("Stopped") else 0)


@pytest.mark.parametrize("status, body, running", [
    (404, None, False),
    (200, {"running": None}, False),
    (200, {"running": {"seconds": 3, "stopping": True}}, True),
    (500, {"detail": "x"}, None),
])
def test_what_a_server_says_about_a_run(monkeypatch, status, body, running):
    from localm import loopback_http

    class Reply:
        status_code = status
        ok = status < 400

        def json(self):
            return body

    monkeypatch.setattr(loopback_http, "local_request", lambda *a, **k: Reply())
    assert cli._running_there("j1", "http://127.0.0.1:1", {"token": "t"}) is running


def test_ctrl_c_says_stopping_while_the_server_still_runs_it(home, monkeypatch):
    job = _job()
    monkeypatch.setattr(cli, "_running_server", lambda: ("http://one", {}))

    def interrupted(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_on_server", interrupted)
    monkeypatch.setattr(cli, "_stop_on_server", lambda *a: "stopping")
    monkeypatch.setattr(cli, "_running_there", lambda *a: True)
    monkeypatch.setattr(cli, "_STOP_WAIT_S", 0.2)
    done = CliRunner().invoke(cli.main, ["run", job.id])
    assert done.exit_code == 0, done.output
    assert "Stopping nightly." in done.output and "Stopped this run" not in done.output


def test_a_run_counts_as_running_until_its_result_is_recorded(home):
    job = _job()
    claimed = JobStore().claim(job.id)
    state = plug._job_dict(claimed)["running"]
    assert state["stopping"] is False and state["seconds"] >= 0
    JobStore().record_result(job.id, {"status": "ok", "output": "", "finished": time.time()})
    assert plug._job_dict(JobStore().get(job.id))["running"] is None


def test_ctrl_c_on_a_run_in_its_own_process_records_it_as_stopped(home, monkeypatch):
    job = _job()

    class Interrupted:
        def chat_stream(self, messages, **kw):
            yield "so far"
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_running_server", lambda: None)
    monkeypatch.setattr(runner, "_load_engine", lambda model: (Interrupted(), True))
    done = CliRunner().invoke(cli.main, ["run", job.id])
    assert done.exit_code == 130, done.output
    assert "so far" in done.output
    [stored] = JobStore().list_results(job.id)
    assert (stored["status"], stored["output"]) == ("stopped", "so far")
    assert JobStore().get(job.id).claim is None


def test_ctrl_c_on_a_run_in_a_server_stops_it_there(home, monkeypatch):
    job = _job()
    monkeypatch.setattr(cli, "_running_server", lambda: ("http://one", {}))

    def interrupted(*a):
        raise KeyboardInterrupt

    stopped = []
    monkeypatch.setattr(cli, "_run_on_server", interrupted)
    monkeypatch.setattr(cli, "_stop_on_server",
                        lambda job_id, url, entry: stopped.append(url) or "stopping")
    monkeypatch.setattr(cli, "_running_there", lambda job_id, url, entry: False)
    done = CliRunner().invoke(cli.main, ["run", job.id])
    assert done.exit_code == 130, done.output
    assert stopped == ["http://one"]


def test_ctrl_c_is_seen_while_the_server_has_not_answered(home):
    """The real request to a server that holds its reply: an interrupt raised
    during the wait arrives at once, not when the reply does."""
    import _thread
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    release = threading.Event()

    class Held(BaseHTTPRequestHandler):
        def do_POST(self):
            release.wait(8)
            body = json.dumps({"status": "ok"}).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Held)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    assert threading.current_thread() is threading.main_thread()
    interrupt = threading.Timer(0.5, _thread.interrupt_main)
    started = time.monotonic()
    try:
        interrupt.start()
        with pytest.raises(KeyboardInterrupt):
            cli._run_on_server("j1", f"http://127.0.0.1:{server.server_port}", {"token": "t"})
        assert time.monotonic() - started < 4
    finally:
        interrupt.cancel()
        release.set()
        server.shutdown()
        server.server_close()


def test_the_list_shows_a_running_job(home):
    job = _job()
    assert "running" not in CliRunner().invoke(cli.main, ["list"]).output
    JobStore().claim(job.id)
    assert "running" in CliRunner().invoke(cli.main, ["list"]).output
    assert "running:     yes" in CliRunner().invoke(cli.main, ["show", job.id]).output


def test_a_stopped_run_is_a_cancel():
    from localm.cancellation import Cancelled
    assert isinstance(RunStopped("x"), Cancelled)


def test_the_stop_route_is_listed_for_the_app_that_loads_the_plugin(home):
    app = _app(home)
    with TestClient(app):
        assert plug._host is not None
        assert runner._run_tracker is plug._list_as_operation
