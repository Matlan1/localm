# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stored file that is being replaced is read, not taken for absent.

On Windows an open during ``os.replace`` of the file is refused. The refusal is
injected here, so the tests run on every platform; one test at the end drives a
real replace loop on Windows.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from localm import auth, config, instances, sessions, storekit
from localm.plugins.builtin.jobs.store import Job, JobStore

_REAL_READ_TEXT = Path.read_text
_REAL_READ_BYTES = Path.read_bytes
_ALWAYS = 10 ** 6


@pytest.fixture
def transient(monkeypatch):
    """Every injected PermissionError counts as the transient Windows kind, and
    the waits between retries take no time."""
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: True)
    monkeypatch.setattr(storekit, "_transient_backoff", lambda attempt: None)
    monkeypatch.setattr(storekit, "_no_wait_until", {})


def _refuse(monkeypatch, target: Path, times: int, *, after: int = 0) -> list:
    """Make reads of *target* raise PermissionError *times* times, after letting
    *after* reads through. Returns the list of refused reads."""
    refused, seen = [], []

    def refusing(real):
        def read(self, *args, **kwargs):
            if self == target:
                seen.append(self)
                if len(seen) > after and len(refused) < times:
                    refused.append(self)
                    raise PermissionError(13, "Permission denied", str(self))
            return real(self, *args, **kwargs)
        return read

    monkeypatch.setattr(Path, "read_text", refusing(_REAL_READ_TEXT))
    monkeypatch.setattr(Path, "read_bytes", refusing(_REAL_READ_BYTES))
    return refused


def _raising(times: int, error: Exception):
    calls = []

    def step():
        calls.append(1)
        if len(calls) <= times:
            raise error
        return "read"

    return step, calls


def test_a_refused_step_is_retried_until_it_answers(transient):
    step, calls = _raising(3, PermissionError(13, "busy"))
    assert storekit.retry_refused(step) == "read"
    assert len(calls) == 4


def test_a_step_that_stays_refused_raises_after_the_bound(transient):
    step, calls = _raising(_ALWAYS, PermissionError(13, "busy"))
    with pytest.raises(PermissionError):
        storekit.retry_refused(step)
    assert len(calls) == storekit._REPLACE_RETRIES


def test_a_lasting_denial_is_not_retried(monkeypatch):
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: False)
    step, calls = _raising(_ALWAYS, PermissionError(13, "denied"))
    with pytest.raises(PermissionError):
        storekit.retry_refused(step)
    assert len(calls) == 1


def test_a_missing_file_is_not_retried(transient):
    step, calls = _raising(_ALWAYS, FileNotFoundError(2, "gone"))
    with pytest.raises(FileNotFoundError):
        storekit.retry_refused(step)
    assert len(calls) == 1


def _limited_key() -> str:
    return auth.create_key("limited", ["models:read"], rag_roots=["/srv/only-this"])["key"]


def test_a_key_is_accepted_with_its_folder_limit_while_the_keystore_is_replaced(monkeypatch, transient):
    key = _limited_key()
    refused = _refuse(monkeypatch, auth.keystore_file(), 3)
    grant = auth.key_grant(key, record_use=False)
    assert len(refused) == 3
    assert grant is not None and grant.rag_roots == ["/srv/only-this"]


def test_a_keystore_that_stays_refused_accepts_no_key(monkeypatch, transient):
    key = _limited_key()
    _refuse(monkeypatch, auth.keystore_file(), _ALWAYS)
    assert auth.key_grant(key, record_use=False) is None


def test_a_file_that_stays_refused_is_waited_for_once_not_on_every_read(monkeypatch, transient):
    key = _limited_key()
    waits = []
    monkeypatch.setattr(storekit, "_transient_backoff", waits.append)
    refused = _refuse(monkeypatch, auth.keystore_file(), _ALWAYS)

    assert auth.key_grant(key, record_use=False) is None
    assert len(waits) == storekit._REPLACE_RETRIES - 1
    assert auth.key_grant(key, record_use=False) is None
    assert len(waits) == storekit._REPLACE_RETRIES - 1, "the second read waited again"
    assert len(refused) == storekit._REPLACE_RETRIES + 1

    storekit._no_wait_until[str(auth.keystore_file())] = 0.0    # the pause is over
    assert auth.key_grant(key, record_use=False) is None
    assert len(waits) == 2 * (storekit._REPLACE_RETRIES - 1)


def test_a_read_that_succeeds_ends_the_pause(monkeypatch, transient):
    target = config.HOME_DIR / "some.json"
    step, _ = _raising(storekit._REPLACE_RETRIES, PermissionError(13, "busy"))
    with pytest.raises(PermissionError):
        storekit.retry_refused(step, path=target)
    assert storekit.retry_refused(step, path=target) == "read"
    assert str(target) not in storekit._no_wait_until


def test_scopes_and_folder_limit_come_from_one_read(monkeypatch, transient):
    key = _limited_key()
    _refuse(monkeypatch, auth.keystore_file(), _ALWAYS, after=1)
    grant = auth.key_grant(key, record_use=False)
    assert grant is not None and grant.rag_roots == ["/srv/only-this"]


def test_a_session_is_found_while_the_session_file_is_replaced(monkeypatch, transient):
    sid = sessions.create(scopes={"models:read"}, key_hash="a" * 64)
    monkeypatch.setitem(sessions._CACHE, "mtime", None)
    refused = _refuse(monkeypatch, sessions.sessions_file(), 3)
    assert sessions.lookup(sid) is not None
    assert len(refused) == 3


def test_a_session_file_that_stays_refused_is_waited_for_once(monkeypatch, transient):
    sid = sessions.create(scopes={"models:read"}, key_hash="a" * 64)
    monkeypatch.setitem(sessions._CACHE, "mtime", None)
    waits = []
    monkeypatch.setattr(storekit, "_transient_backoff", waits.append)
    _refuse(monkeypatch, sessions.sessions_file(), _ALWAYS)

    assert sessions.lookup(sid) is None
    assert sessions.lookup(sid) is None
    assert len(waits) == storekit._REPLACE_RETRIES - 1, "the second lookup waited again"


def _entry(name: str, text: str) -> Path:
    folder = instances.run_dir(config.HOME_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name,sweep", [
    ("abc.json", lambda: instances.reap_stale(config.HOME_DIR, is_alive=lambda e: True)),
    ("abc.hold", lambda: instances.list_hold_markers(config.HOME_DIR)),
], ids=["registry entry", "hold marker"])
def test_an_entry_that_cannot_be_read_is_not_deleted(monkeypatch, transient, name, sweep):
    path = _entry(name, json.dumps({"instance_id": "abc", "pid": os.getpid()}))
    _refuse(monkeypatch, path, _ALWAYS)
    sweep()
    assert path.exists()


@pytest.mark.parametrize("name,sweep", [
    ("0123456789abcdef.json",
     lambda: instances.reap_stale(config.HOME_DIR, is_alive=lambda e: True)),
    ("abc.hold", lambda: instances.list_hold_markers(config.HOME_DIR)),
], ids=["registry entry", "hold marker"])
def test_an_entry_with_unusable_content_is_still_deleted(name, sweep):
    path = _entry(name, "{not json")
    sweep()
    assert not path.exists()


def test_a_job_is_read_and_saved_while_the_jobs_file_is_replaced(tmp_path, monkeypatch, transient):
    store = JobStore(tmp_path / "jobs")
    job = store.add(Job(id="j1", name="n", prompt="p"))
    _refuse(monkeypatch, store._defs_file, 3)
    assert store.get(job.id) is not None

    real_replace, tries = os.replace, []

    def replace(src, dst):
        if Path(dst) == store._defs_file and not tries:
            tries.append(dst)
            raise PermissionError(13, "Permission denied", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    store.update(job.id, name="renamed")
    assert tries and store.get(job.id).name == "renamed"


def test_the_kept_files_list_is_read_while_it_is_replaced(monkeypatch, transient):
    from localm import integrity
    path = integrity._updates(True) / integrity.KEPT
    path.write_text(json.dumps({"a.py": "0" * 64}), encoding="utf-8")
    _refuse(monkeypatch, path, 3)
    assert integrity.kept() == {"a.py": "0" * 64}


def test_the_install_manifest_is_read_while_it_is_replaced(tmp_path, monkeypatch, transient):
    from localm import install_manifest
    path = install_manifest.manifest_path(tmp_path)
    path.write_text(json.dumps({"venv": "x"}), encoding="utf-8")
    _refuse(monkeypatch, path, 3)
    assert install_manifest.load(tmp_path) == {"venv": "x"}


def test_archiving_episodes_keeps_earlier_ones_while_the_archive_is_replaced(
        tmp_path, monkeypatch, transient):
    from localm.plugins.coder.episodes import Episode, EpisodeStore
    store = EpisodeStore(tmp_path)
    store.archive_path.parent.mkdir(parents=True, exist_ok=True)
    store.archive_path.write_text('{"id": "earlier"}\n', encoding="utf-8")
    _refuse(monkeypatch, store.archive_path, 3)
    store._archive([Episode(task="later")], "test")
    text = _REAL_READ_TEXT(store.archive_path, encoding="utf-8")
    assert "earlier" in text and "later" in text


def test_the_archive_listing_is_read_while_it_is_replaced(tmp_path, monkeypatch, transient):
    from localm.plugins.coder.episodes import EpisodeStore
    store = EpisodeStore(tmp_path)
    store.archive_path.parent.mkdir(parents=True, exist_ok=True)
    store.archive_path.write_text("", encoding="utf-8")
    refused = _refuse(monkeypatch, store.archive_path, 3)
    assert store.forgotten() == [] and store.last_forgotten_ok is True
    assert len(refused) == 3


def test_the_temp_location_is_read_while_the_config_is_replaced(monkeypatch, transient):
    path = config.HOME_DIR / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({config.TEMP_LOCATION_KEY: "data"}), encoding="utf-8")
    _refuse(monkeypatch, path, 3)
    assert config._stored_temp_location(config.HOME_DIR) == "data"


def test_a_comfyui_launch_record_is_read_while_it_is_replaced(monkeypatch, transient):
    from localm.media import comfy_launch_record as records
    path = records.record_path("http://127.0.0.1:8188")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    refused = _refuse(monkeypatch, path, 3)
    records.read_record("http://127.0.0.1:8188")
    assert len(refused) == 3


def test_a_workflows_model_ids_are_read_while_they_are_replaced(tmp_path, monkeypatch, transient):
    from localm.media import native_workflows
    workflow = tmp_path / "w.json"
    path = native_workflows._refs_path(workflow)
    path.write_text("{}", encoding="utf-8")
    refused = _refuse(monkeypatch, path, 3)
    native_workflows._names_to_current({"models": {}, "loras": []}, workflow)
    assert len(refused) == 3


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses a read during a replace")
def test_a_real_replace_loop_never_refuses_a_key_or_drops_its_limit():
    key = _limited_key()
    path = auth.keystore_file()
    body = path.read_text(encoding="utf-8")
    stop = threading.Event()
    writes, failures = [], []

    def rewrite():
        try:
            while not stop.is_set():
                storekit.atomic_write_private(path, body, retrying=True)
                writes.append(1)
        except Exception as e:
            failures.append(e)

    writer = threading.Thread(target=rewrite)
    writer.start()
    wrong, checked = [], 0
    try:
        end = time.monotonic() + 4
        while time.monotonic() < end:
            grant = auth.key_grant(key, record_use=False)
            checked += 1
            if grant is None or grant.rag_roots != ["/srv/only-this"]:
                wrong.append(grant)
    finally:
        stop.set()
        writer.join()
    assert failures == []
    assert len(writes) > 10
    assert checked > 100
    assert wrong == []
