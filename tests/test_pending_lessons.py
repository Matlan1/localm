# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder lesson's input is kept on disk from the close of the session until the
lesson is stored. A process that ends first leaves it, and the next coder agent
distils it once; an unusable file is set aside, never crashes the start."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.plugins.coder import pending_lessons
from localm.plugins.coder.agent import core as agent_core
from localm.plugins.coder.agent import session as agent_session
from localm.plugins.coder.episodes import Episode, EpisodeStore
from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
from tests.test_coder_sessions_closed_on_exit import _coder_app, _open_session
from tests.test_lessons_shutdown import _LESSON, _Backend, _lessons, _session


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    monkeypatch.setattr(pending_lessons, "_recovery_started", False)
    yield
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    agent_session.abandon_reflections()
    agent_session._abandoning.clear()


def _pending() -> list:
    return sorted(pending_lessons.pending_root().glob("*.json"))


def _bad() -> list:
    return sorted(pending_lessons.pending_root().glob("*.bad"))


def _record(tmp_path, **over) -> dict:
    record = {"version": 1, "task": "make the thing", "diff": "+x", "outcome": "ok",
              "files": ["a.py"], "turns": 3, "errors": "", "cwd": str(tmp_path / "proj"),
              "ts": time.time(), "attempts": 0}
    record.update(over)
    return record


def _put(tmp_path, name: str, **over):
    root = pending_lessons.pending_root()
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(json.dumps(_record(tmp_path, **over)), encoding="utf-8")
    return path


def _mk(path):
    path.mkdir(exist_ok=True)
    return path


def _wait_reflections(timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while agent_session._live_reflections() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not agent_session._live_reflections(), "a reflection never ended"


@pytest.fixture
def home(tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    return app


def test_the_lessons_input_is_on_disk_from_the_close_until_it_is_stored(
        tmp_path, home):
    gate = threading.Event()
    backend = _Backend(gate=gate)
    with TestClient(home) as client:
        _sess, store = _session(client, home, tmp_path, backend)
        _sess.close()
        assert backend.started.wait(10)

        files = _pending()
        assert len(files) == 1, "the lesson's input was not kept while it runs"
        record = json.loads(files[0].read_text(encoding="utf-8"))
        assert record["task"] == "marker task"
        assert record["outcome"] in ("ok", "incomplete")
        assert record["attempts"] == 0
        assert record["cwd"] == str(tmp_path / "proj")
        assert _lessons(store) == []

        gate.set()
        _wait_reflections()
        assert len(_lessons(store)) == 1
        assert _pending() == [], "a stored lesson left its pending file"


def test_a_lesson_cut_by_the_stop_keeps_its_file_and_the_next_start_stores_it_once(
        tmp_path, home, caplog):
    gate = threading.Event()
    backend = _Backend(gate=gate, fail=True)
    with TestClient(home) as client:
        sess, store = _session(client, home, tmp_path, backend)
        sess.close()
        assert backend.started.wait(10)
        agent_session.abandon_reflections()
        gate.set()
        _wait_reflections()

        assert _lessons(store) == []
        assert len(_pending()) == 1, "the cut lesson's input was not kept"

    calls: list = []

    def complete(prompt: str) -> str:
        calls.append(prompt)
        return _LESSON

    episodes_root = tmp_path / "episodes"
    with caplog.at_level(logging.INFO):
        assert pending_lessons.recover(complete, store_root=episodes_root) == 1
    assert any("distilled and stored" in r.getMessage() for r in caplog.records)
    stored = EpisodeStore(tmp_path / "proj", root=episodes_root).all()
    assert [e.lesson for e in stored] == ["write the lesson before the model goes"]
    assert "marker task" in calls[0]
    assert _pending() == []

    assert pending_lessons.recover(complete, store_root=episodes_root) == 0
    assert len(calls) == 1, "the same lesson was handed to the model twice"
    assert len(EpisodeStore(tmp_path / "proj", root=episodes_root).all()) == 1


def test_an_empty_model_reply_discards_the_file_and_logs_its_name(
        tmp_path, home, caplog):
    path = _put(tmp_path, "0001-a.json")
    with caplog.at_level(logging.INFO):
        assert pending_lessons.recover(lambda prompt: "",
                                       store_root=tmp_path / "ep") == 1
    assert not path.exists()
    assert EpisodeStore(tmp_path / "proj", root=tmp_path / "ep").all() == []
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("0001-a.json" in m and "no usable lesson" in m for m in messages)
    assert not any("distilled and stored" in m for m in messages)


def test_a_model_call_that_fails_keeps_the_file_and_counts_the_attempt(
        tmp_path, home):
    path = _put(tmp_path, "0001-a.json")

    def complete(prompt: str) -> str:
        raise RuntimeError("the model is gone")

    assert pending_lessons.recover(complete, store_root=tmp_path / "ep") == 0
    assert json.loads(path.read_text(encoding="utf-8"))["attempts"] == 1
    assert not (tmp_path / "ep").exists() or not list((tmp_path / "ep").glob("*.jsonl"))


def test_a_lesson_is_given_up_after_the_attempt_cap_and_set_aside_with_a_warning(
        tmp_path, home, caplog):
    path = _put(tmp_path, "0001-a.json")
    calls: list = []

    def complete(prompt: str) -> str:
        calls.append(1)
        raise RuntimeError("the model is gone")

    with caplog.at_level(logging.INFO):
        for _ in range(pending_lessons.MAX_ATTEMPTS + 2):
            pending_lessons.recover(complete, store_root=tmp_path / "ep")

    assert len(calls) == pending_lessons.MAX_ATTEMPTS
    assert not path.exists()
    assert [p.name for p in _bad()] == ["0001-a.json.bad"]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING
                and r.pathname.endswith("pending_lessons.py")]
    assert len(warnings) == 1 and "0001-a.json" in warnings[0].getMessage()


def test_unusable_files_are_set_aside_with_a_warning_and_the_valid_one_is_stored(
        tmp_path, home, caplog):
    root = pending_lessons.pending_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "0001-garbage.json").write_text("not json at all {", encoding="utf-8")
    (root / "0002-cut.json").write_text('{"task": "x", "diff"', encoding="utf-8")
    (root / "0003-list.json").write_text("[1, 2]", encoding="utf-8")
    _put(tmp_path, "0004-wrongtype.json", turns="three")
    _put(tmp_path, "0005-flag.json", attempts=True)
    good = _put(tmp_path, "0006-good.json")

    with caplog.at_level(logging.INFO):
        settled = pending_lessons.recover(lambda prompt: _LESSON,
                                          store_root=tmp_path / "ep")

    assert settled == 1
    assert not good.exists()
    assert sorted(p.name for p in _bad()) == [
        "0001-garbage.json.bad", "0002-cut.json.bad", "0003-list.json.bad",
        "0004-wrongtype.json.bad", "0005-flag.json.bad"]
    warned = " ".join(r.getMessage() for r in caplog.records
                      if r.levelno == logging.WARNING)
    for name in ("0001-garbage", "0002-cut", "0003-list", "0004-wrongtype",
                 "0005-flag"):
        assert name in warned
    assert len(EpisodeStore(tmp_path / "proj", root=tmp_path / "ep").all()) == 1


def test_a_file_a_live_process_is_distilling_is_left_alone(tmp_path, home):
    import os
    path = _put(tmp_path, "0001-a.json")
    claim = path.with_name(path.name + ".claim")
    claim.write_text(str(os.getpid()), encoding="utf-8")
    calls: list = []

    assert pending_lessons.recover(lambda p: calls.append(p) or _LESSON,
                                   store_root=tmp_path / "ep") == 0
    assert calls == [] and path.exists() and claim.exists()


def test_a_claim_of_a_process_that_is_gone_is_taken_over(tmp_path, home):
    path = _put(tmp_path, "0001-a.json")
    done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True,
                          creationflags=0x08000000 if sys.platform == "win32" else 0)
    claim = path.with_name(path.name + ".claim")
    claim.write_text(done.stdout.strip(), encoding="utf-8")

    assert pending_lessons.recover(lambda p: _LESSON, store_root=tmp_path / "ep") == 1
    assert not path.exists() and not claim.exists()


@pytest.mark.parametrize("transient, warned", [(True, False), (False, True)])
def test_a_refused_claim_leaves_the_lesson_and_warns_unless_the_refusal_is_transient(
        tmp_path, home, monkeypatch, caplog, transient, warned):
    path = _put(tmp_path, "0001-a.json")

    def refuse(*_a, **_kw):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(pending_lessons.os, "open", refuse)
    monkeypatch.setattr(pending_lessons, "lock_create_refusal_is_transient",
                        lambda e: transient)
    calls: list = []
    with caplog.at_level(logging.INFO):
        assert pending_lessons.recover(lambda prompt: calls.append(1) or _LESSON,
                                       store_root=tmp_path / "ep") == 0
    assert path.exists() and not calls
    assert any(r.levelno == logging.WARNING and "claim" in r.getMessage()
               for r in caplog.records) is warned


def test_a_pending_file_nested_too_deep_to_parse_is_set_aside(tmp_path, home, caplog):
    root = pending_lessons.pending_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "0001-deep.json").write_text("[" * 200000, encoding="utf-8")
    with caplog.at_level(logging.INFO):
        assert pending_lessons.recover(lambda prompt: _LESSON,
                                       store_root=tmp_path / "ep") == 0
    assert [p.name for p in _bad()] == ["0001-deep.json.bad"]


def test_a_pending_file_that_cannot_be_written_is_a_warning_not_a_failure(
        tmp_path, home, monkeypatch, caplog):
    def _refuse(path, data, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(pending_lessons, "atomic_write", _refuse)
    with caplog.at_level(logging.INFO):
        out = pending_lessons.write(cwd=tmp_path, task="t", diff="d", outcome="ok",
                                    files=[], turns=1, errors="", ts=1.0)
    assert out is None
    assert any(r.levelno == logging.WARNING and "disk full" in r.getMessage()
               for r in caplog.records)


def test_privacy_mode_keeps_no_pending_file(tmp_path, home):
    from localm.audit import SessionMode
    with TestClient(home) as client:
        _sess, _store = _session(client, home, tmp_path, _Backend(),
                                 mode=SessionMode.PRIVACY)
        _sess.close()
    assert _pending() == []


def test_the_first_agent_of_a_process_distils_the_lessons_an_earlier_run_left(
        tmp_path, home):
    backend = _Backend()
    with TestClient(home) as client:
        sess = _open_session(client, home, _mk(tmp_path / "other"))
        _put(tmp_path, "0001-a.json")
        agent = sess.agent
        agent.backend = backend
        pending_lessons._recovery_started = False

        agent._start_pending_lessons()
        _wait_reflections()

        assert backend.calls == 1
        assert len(EpisodeStore(tmp_path / "proj").all()) == 1
        assert _pending() == []

        agent._start_pending_lessons()
        assert backend.calls == 1, "a second agent distilled again"


def test_every_new_agent_asks_for_the_recovery_and_a_privacy_agent_does_not(
        tmp_path, home, monkeypatch):
    from localm.audit import SessionMode
    asked: list = []
    monkeypatch.setattr(agent_core.Agent, "_start_pending_lessons",
                        lambda self: asked.append(self.mode), raising=False)
    with TestClient(home) as client:
        _open_session(client, home, _mk(tmp_path / "one"))
        assert asked and all(m != SessionMode.PRIVACY for m in asked)
    n = len(asked)
    from tests.test_coder_sessions_closed_on_exit import _OWNER
    with TestClient(home) as client:
        r = client.post("/api/coder/sessions", headers=_OWNER,
                        json={"cwd": str(_mk(tmp_path / "two")), "mode": "privacy"})
        assert r.status_code == 200, r.text
    assert len(asked) == n, "a privacy-mode agent distilled a lesson"


def test_a_stop_waits_for_the_recovery_like_any_other_lesson(tmp_path, home):
    gate = threading.Event()
    backend = _Backend(gate=gate, fail=True)
    with TestClient(home) as client:
        sess = _open_session(client, home, _mk(tmp_path / "other"))
        _put(tmp_path, "0001-a.json")
        sess.agent.backend = backend
        pending_lessons._recovery_started = False
        sess.agent._start_pending_lessons()
        assert backend.started.wait(10)

        agent_session.abandon_reflections()
        gate.set()
        _wait_reflections()

    assert len(_pending()) == 1, "an abandoned recovery lost the lesson"
    assert json.loads(_pending()[0].read_text(encoding="utf-8"))["attempts"] == 1


# --- erasing all lessons of a project ---


def _files_with(text: str) -> list:
    base = pending_lessons.pending_root().parent
    return [p.name for p in base.rglob("*")
            if p.is_file() and text in p.read_text(encoding="utf-8", errors="replace")]


def test_erasing_takes_the_unfinished_lessons_of_this_project_only(tmp_path, home):
    _put(tmp_path, "0000000000001-a.json", task="SECRET task")
    _put(tmp_path, "0000000000002-b.json.bad", task="SECRET set aside")
    other = _put(tmp_path, "0000000000003-c.json", cwd=str(tmp_path / "other"))
    torn = pending_lessons.pending_root() / "0000000000004-d.json.bad"
    torn.write_text('{"task": "SECRET torn', encoding="utf-8")

    left = _put(tmp_path, "0000000000005-e.json.999999999.1.tmp", task="SECRET half written")
    busy = _put(tmp_path, f"0000000000006-f.json.{os.getpid()}.1.tmp")
    busy.write_text('{"task": "another project, being written', encoding="utf-8")
    store = EpisodeStore(tmp_path / "proj")
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.with_name(store.path.name + ".999999999.1.tmp").write_text("SECRET", encoding="utf-8")

    store.clear()

    assert _files_with("SECRET") == [] and not left.exists()
    assert _pending() == [other] and _bad() == [] and busy.exists()


def test_a_folder_that_cannot_be_listed_is_not_an_empty_one(tmp_path, home, monkeypatch):
    _put(tmp_path, "0000000000001-a.json")

    def refused(_path):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(pending_lessons.os, "listdir", refused)
    with pytest.raises(PermissionError):
        pending_lessons.of_project(tmp_path / "proj")


def test_a_search_does_not_bring_vectors_of_erased_lessons_back(tmp_path, home):
    store = EpisodeStore(tmp_path / "proj")
    store.add(Episode(task="t", lesson="erased while it is read"))

    def embed(texts):
        store.clear()
        return [[1.0] for _ in texts]
    assert store._vectors(["erased while it is read"], embed) == [[1.0]]
    assert not store.path.with_suffix(".vec.json").exists()


def test_a_lesson_still_being_made_is_not_stored_after_the_erase(tmp_path, home):
    gate = threading.Event()
    backend = _Backend(gate=gate)
    with TestClient(home) as client:
        sess, store = _session(client, home, tmp_path, backend)
        sess.close()
        assert backend.started.wait(10)

        store.clear()
        gate.set()
        _wait_reflections()

        assert _lessons(store) == [] and _pending() == []


def test_the_next_start_does_not_bring_an_erased_lesson_back(tmp_path, home):
    ended = time.time()
    store = EpisodeStore(tmp_path / "proj")
    store.clear()
    path = _put(tmp_path, "0000000000001-a.json", ts=ended)
    asked = []

    assert pending_lessons.recover(lambda prompt: asked.append(prompt) or _LESSON) == 0
    assert not asked and not path.exists() and store.all() == []
    assert pending_lessons.write(cwd=tmp_path / "proj", task="t", diff="d", outcome="ok",
                                 files=[], turns=1, errors="", ts=ended) is None
    assert _pending() == []


def test_a_session_after_the_erase_leaves_its_lesson(tmp_path, home):
    store = EpisodeStore(tmp_path / "proj")
    store.clear()
    _put(tmp_path, "0000000000001-a.json", ts=time.time() + 1)
    assert pending_lessons.recover(lambda _prompt: _LESSON) == 1
    assert len(store.all()) == 1


def test_an_erase_time_in_the_future_drops_nothing(tmp_path, home):
    store = EpisodeStore(tmp_path / "proj")
    store.clear()
    store._erased.write_text(repr(time.time() + 9999), encoding="utf-8")
    _put(tmp_path, "0000000000001-a.json")
    assert pending_lessons.recover(lambda _prompt: _LESSON) == 1


def test_an_unfinished_lesson_that_stays_is_never_reported_as_erased(
        tmp_path, home, monkeypatch):
    from pathlib import Path

    from click.testing import CliRunner

    from localm.plugins.coder.cli import main
    from localm.plugins.engine import PluginManager
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: True)
    project = _mk(tmp_path / "proj")
    kept = _put(tmp_path, "0000000000001-a.json")
    real = Path.unlink

    def held(self, *args, **kwargs):
        if self == kept:
            raise PermissionError(13, "in use")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", held)
    result = CliRunner().invoke(main, ["--cwd", str(project), "--forget-episodes"])
    assert result.exit_code == 3 and "Erased all" not in result.output
    assert "in use.\nClose other windows of LocaLM and try again." in result.output

    monkeypatch.setattr(Path, "unlink", real)
    result = CliRunner().invoke(main, ["--cwd", str(project), "--forget-episodes"])
    assert result.exit_code == 0 and "Erased all" in result.output and not kept.exists()
