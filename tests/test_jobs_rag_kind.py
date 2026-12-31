# SPDX-License-Identifier: AGPL-3.0-or-later
"""The `rag` scheduled-job kind: a folder re-sync you can put on a schedule.

Covers the job DEFINITION side (it is expressible, validated, persisted, and
survives a scheduler round-trip) and the RUNNER side (it drives the real
Collection.resync against a real folder, with the confinement policy applied and
no chat model loaded).

Everything that touches disk points LOCALM_HOME at a tmp dir and patches the
config module, so nothing touches the user's real data.
"""

from __future__ import annotations

from pathlib import Path

import pytest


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
def docs(tmp_path, home):
    """An indexable folder, plus a config that allows indexing it.

    The default policy is whitelist (home folder + cwd + configured roots), and
    a pytest tmp dir is under neither on most boxes - so without this every
    runner test would be asserting against a BLOCKED root by accident. The two
    policy tests below set their own config explicitly.
    """
    d = tmp_path / "papers"
    d.mkdir()
    (d / "one.txt").write_text("the first paper is about turbines", encoding="utf-8")
    _write_config(home, {"rag_indexing_mode": "blacklist", "rag_denied_roots": []})
    return d


def _write_config(home, data: dict) -> None:
    import json
    (home / "config.json").write_text(json.dumps(data), encoding="utf-8")


def _rag_job(**kw):
    from localm.plugins.builtin.jobs.store import Job
    base = dict(name="sync-kb", task_kind="rag", collection="kb",
                schedule_kind="interval", schedule=3600)
    base.update(kw)
    return Job(**base)


# --------------------------------------------------------------------------- #
#  The job definition                                                          #
# --------------------------------------------------------------------------- #

def test_rag_is_an_accepted_task_kind(home):
    from localm.plugins.builtin.jobs.store import TASK_KINDS
    assert "rag" in TASK_KINDS
    job = _rag_job()
    assert job.task_kind == "rag" and job.collection == "kb"


def test_a_rag_job_needs_no_prompt(home):
    """It re-syncs a named collection against folders it already knows, so it is
    fully specified without one (same as the memory kind)."""
    job = _rag_job(prompt="")
    assert job.prompt == ""


def test_a_rag_job_without_a_collection_is_refused(home):
    with pytest.raises(ValueError, match="collection"):
        _rag_job(collection=None)
    with pytest.raises(ValueError, match="collection"):
        _rag_job(collection="   ")


def test_a_bad_collection_name_is_refused_at_definition_time(home):
    """A typo must fail when the job is CREATED, not silently on every
    unattended tick."""
    with pytest.raises(ValueError):
        _rag_job(collection="../escape")
    with pytest.raises(ValueError):
        _rag_job(collection="kb.backup")


def test_other_kinds_still_require_a_prompt(home):
    """Negative control: relaxing the prompt rule for rag must not relax it for
    chat/coder."""
    from localm.plugins.builtin.jobs.store import Job
    with pytest.raises(ValueError, match="prompt"):
        Job(name="x", task_kind="chat", prompt="")
    with pytest.raises(ValueError, match="prompt"):
        Job(name="x", task_kind="coder", prompt="", cwd=".")


def test_a_rag_job_round_trips_through_the_store(home):
    from localm.plugins.builtin.jobs.store import JobStore
    store = JobStore()
    job = store.add(_rag_job(name="nightly-kb", collection="manuals"))

    # A fresh store instance reads it back off disk.
    got = JobStore().get(job.id)
    assert got is not None
    assert got.task_kind == "rag"
    assert got.collection == "manuals"
    assert got.prompt == ""


def test_a_rag_job_survives_a_scheduler_round_trip(home):
    """Persisted -> listed -> found due -> run -> result recorded."""
    from localm.plugins.builtin.jobs.scheduler import JobScheduler
    from localm.plugins.builtin.jobs.store import JobStore

    store = JobStore()
    job = store.add(_rag_job(schedule_kind="interval", schedule=60))
    seen: list = []

    def fake_run(j, *, engine=None):
        seen.append((j.task_kind, j.collection))
        return {"status": "ok", "output": "re-synced", "error": None,
                "started": 0.0, "finished": 1.0}

    sched = JobScheduler(store, run_job=fake_run)
    assert sched.due(job, now=1000.0) is True          # never run -> due
    assert sched.tick(now=1000.0) == [job.id]
    assert seen == [("rag", "kb")]

    after = JobStore().get(job.id)
    assert after.last_status == "ok"
    assert sched.due(after, now=after.last_run + 5) is False    # not due again
    assert sched.due(after, now=after.last_run + 61) is True


def test_a_rag_job_is_creatable_over_the_api(home, monkeypatch):
    """Through the real plugin engine (open mode, no key), mirroring the jobs
    plugin's own route test."""
    from pathlib import Path

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm.plugins.engine import PluginManager

    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)

    store_root = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin"
    app = FastAPI()
    PluginManager(app, store_root=store_root,
                  installed_root=home / "plugins").install("jobs")

    with TestClient(app) as client:
        r = client.post("/api/jobs", json={
            "name": "kb-sync", "task_kind": "rag", "collection": "kb",
            "schedule_kind": "cron", "schedule": "0 3 * * *"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["task_kind"] == "rag" and body["collection"] == "kb"
        # No prompt was sent at all: a rag job must not need one.
        assert body["prompt"] == ""

        # It is really persisted, not just echoed.
        from localm.plugins.builtin.jobs.store import JobStore
        stored = JobStore().get(body["id"])
        assert stored is not None and stored.collection == "kb"

        # And the collection is required, with a 400.
        bad = client.post("/api/jobs", json={
            "name": "kb-sync-2", "task_kind": "rag",
            "schedule_kind": "interval", "schedule": 3600})
        assert bad.status_code == 400
        assert "collection" in bad.json()["detail"]


def test_the_cli_can_add_a_rag_job(home):
    from click.testing import CliRunner
    from localm.plugins.builtin.jobs.cli import main
    from localm.plugins.builtin.jobs.store import JobStore

    res = CliRunner().invoke(
        main, ["add", "kb-sync", "--rag", "--collection", "kb",
               "--cron", "0 3 * * *"])
    assert res.exit_code == 0, res.output
    jobs = JobStore().list()
    assert len(jobs) == 1
    assert (jobs[0].task_kind, jobs[0].collection) == ("rag", "kb")

    # Mutually exclusive with the other kind flags.
    clash = CliRunner().invoke(
        main, ["add", "x", "--rag", "--coder", "--collection", "kb",
               "--cwd", "."])
    assert clash.exit_code == 1
    assert "only one of" in clash.output.lower()


# --------------------------------------------------------------------------- #
#  The runner: it really re-syncs                                              #
# --------------------------------------------------------------------------- #

@pytest.fixture(autouse=True)
def no_shared_embedder(monkeypatch):
    """Keep the runner tests off the process-wide embedder singleton.

    ``localm.inference.embedder`` caches its embedder (and its load-failure and
    download-attempt latches) in module globals for the whole pytest process, so
    whether a resync here indexes with vectors would depend on what an unrelated
    test did earlier. Default every test in this module to lexical-only; the
    embedding-specific tests below set their own. The real resolution path is
    covered by ``test_rag_embed_fn_is_none_without_an_embedding_model``.

    Yields the ORIGINAL function so that one test can still drive it."""
    from localm.plugins.builtin.jobs import runner
    original = runner._rag_embed_fn
    monkeypatch.setattr(runner, "_rag_embed_fn", lambda: None)
    return original


def test_rag_embed_fn_is_none_without_an_embedding_model(home, monkeypatch,
                                                         no_shared_embedder):
    """No embedding model available -> lexical-only, not a crash. It must not
    hand back ``embed_texts``, whose None return ``add_paths`` cannot consume."""
    from localm.inference import embedder
    monkeypatch.setattr(embedder, "get_embedder", lambda: None)
    assert no_shared_embedder() is None


def _collection_with(home, folder, name="kb"):
    from localm.rag import Collection
    coll = Collection(name)
    coll.create()
    coll.add_paths([folder])
    return coll


def test_run_job_picks_up_a_file_added_since_the_index(home, docs):
    """The end-to-end point of the feature, through run_job itself."""
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection

    _collection_with(home, docs)
    (docs / "two.txt").write_text("the second paper is about gearboxes",
                                  encoding="utf-8")

    result = run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "ok", result.get("error")
    assert "1 added" in result["output"]
    hits = Collection("kb").query("gearboxes", k=3)
    assert hits and "gearboxes" in hits[0]["text"]


def test_run_job_reports_a_deleted_file_without_removing_it(home, docs):
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection

    _collection_with(home, docs)
    (docs / "one.txt").unlink()
    (docs / "stays.txt").write_text("a list of harbours", encoding="utf-8")

    result = run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "ok", result.get("error")
    assert "no longer on disk" in result["output"]
    assert "FLAGGED, not removed" in result["output"]
    coll = Collection("kb")
    assert coll.stats()["n_missing"] == 1
    assert coll.query("turbines", k=3)          # still searchable


def test_run_job_reports_an_unreachable_folder_instead_of_deleting(home, docs):
    import shutil
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection

    _collection_with(home, docs)
    shutil.rmtree(docs)

    result = run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "error"
    assert "Nothing was synced" in result["error"]
    assert 'localm removes them under "info" in the row of the collection on the Knowledge page' in result["error"]
    assert "nothing under it was indexed or flagged" in result["error"]
    assert Collection("kb").stats()["n_missing"] == 0


def test_run_job_applies_the_indexing_policy(home, docs):
    """A scheduled run must never index what an interactive API add would
    refuse. The folder was legal when it was indexed; the owner has since put it
    on the deny list, so the re-sync must skip it and SAY so - not index it
    because it used to be allowed."""
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection

    _collection_with(home, docs)
    _write_config(home, {"rag_indexing_mode": "blacklist",
                         "rag_denied_roots": [str(docs)]})
    (docs / "two.txt").write_text("a second paper about gearboxes",
                                  encoding="utf-8")

    result = run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "error"
    assert "Nothing was synced" in result["error"]
    assert "denied list" in result["error"] and "gone for good" not in result["error"]
    coll = Collection("kb")
    assert not any(s.endswith("two.txt") for s in coll.documents())
    assert coll.stats()["n_missing"] == 0      # blocked is not a delete verdict


def test_the_same_run_indexes_once_the_folder_is_allowed(home, docs):
    """Negative control for the policy test: with the deny lifted, the identical
    run picks the new file up - so the skip really was the policy."""
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection

    _collection_with(home, docs)
    _write_config(home, {"rag_indexing_mode": "blacklist", "rag_denied_roots": []})
    (docs / "two.txt").write_text("a second paper about gearboxes",
                                  encoding="utf-8")

    result = run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "ok", result.get("error")
    assert "skipped folder" not in result["output"]
    assert "1 added" in result["output"]
    assert any(s.endswith("two.txt") for s in Collection("kb").documents())


def test_run_job_errors_cleanly_on_an_unknown_collection(home):
    from localm.plugins.builtin.jobs.runner import run_job
    result = run_job(_rag_job(collection="nope"), engine=None)
    assert result["status"] == "error"
    assert "There is no collection" in result["error"]


def test_a_rag_job_never_loads_a_chat_engine(home, docs, monkeypatch):
    """A folder re-sync needs no chat model; loading one would evict the user's
    live model for nothing."""
    from localm.plugins.builtin.jobs import runner

    _collection_with(home, docs)
    called: list = []

    def _boom(model):
        called.append(model)
        raise AssertionError("a rag job must not load a chat engine")

    monkeypatch.setattr(runner, "_load_engine", _boom)
    result = runner.run_job(_rag_job(collection="kb"), engine=None)
    assert result["status"] == "ok", result.get("error")
    assert called == []


def test_run_job_flags_lost_embedding_coverage(home, docs, monkeypatch):
    """A re-sync that indexes new documents lexical-only into a collection that
    HAS vectors degrades semantic search. That must be said, not implied."""
    from localm.plugins.builtin.jobs import runner
    from localm.rag import Collection

    coll = Collection("kb")
    coll.create()
    coll.add_paths([docs], embed_fn=lambda texts: [[1.0, 0.0] for _ in texts])
    assert coll.stats()["has_vectors"]

    (docs / "two.txt").write_text("a second paper about gearboxes",
                                  encoding="utf-8")
    monkeypatch.setattr(runner, "_rag_embed_fn", lambda: None)

    result = runner.run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "ok", result.get("error")
    assert "no embedding model was available" in result["output"]
    assert "localm setup-embeddings" in result["output"]


def test_no_embedding_note_when_the_collection_never_had_vectors(home, docs,
                                                                 monkeypatch):
    """Negative control: a lexical-only collection loses nothing, so the warning
    must not fire (a warning that always fires teaches people to ignore it)."""
    from localm.plugins.builtin.jobs import runner

    _collection_with(home, docs)
    (docs / "two.txt").write_text("a second paper", encoding="utf-8")
    monkeypatch.setattr(runner, "_rag_embed_fn", lambda: None)

    result = runner.run_job(_rag_job(collection="kb"), engine=None)

    assert result["status"] == "ok", result.get("error")
    assert "no embedding model was available" not in result["output"]


# --------------------------------------------------------------------------- #
#  A key with folders of its own                                              #
# --------------------------------------------------------------------------- #

def _keyed_job(key, **kw):
    from localm.auth import _hash_key
    return _rag_job(owner=_hash_key(key), **kw)


def test_a_job_of_a_key_with_folders_reads_only_files_in_them(home, docs, tmp_path):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    own = tmp_path / "own"
    own.mkdir()
    (own / "mine.txt").write_text("pears", encoding="utf-8")
    key = auth.create_key("folders", ["jobs", "rag"], rag_roots=[str(own)])["key"]
    _collection_with(home, docs)
    Collection("kb").add_paths([own])
    before = {d["path"]: d for d in Collection("kb").docs()}
    gone = next(docs.glob("*"))
    (docs / "two.txt").write_text("a second paper about gearboxes", encoding="utf-8")
    (own / "more.txt").write_text("plums", encoding="utf-8")
    gone.unlink()

    result = run_job(_keyed_job(key), engine=None)

    assert result["status"] == "ok", result.get("error")
    now = {d["path"]: d for d in Collection("kb").docs()}
    assert {Path(p).name for p in now} - {Path(p).name for p in before} == {"more.txt"}
    assert now[str(gone.resolve())] == before[str(gone.resolve())]
    assert tmp_path.name not in result["output"]


def test_its_own_folder_inside_an_indexed_one_is_read_again(home, docs, tmp_path):
    """Also by a job made before the key got this folder."""
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    mine = docs / "mine"
    mine.mkdir()
    (mine / "a.txt").write_text("pears", encoding="utf-8")
    made = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(tmp_path / "elsewhere")])
    _collection_with(home, docs)
    job = _keyed_job(made["key"])
    assert "Nothing was synced" in run_job(job, engine=None)["error"]
    auth.change_key(made["id"], rag_roots=[str(mine)])
    other = next(p for p in docs.glob("*.txt"))
    for path in (mine / "a.txt", other):
        path.write_text("changed to plums", encoding="utf-8")

    result = run_job(job, engine=None)

    assert result["status"] == "ok", result.get("error")
    changed = {Path(c["source"]).name for c in Collection("kb")._chunks if c["text"] == "changed to plums"}
    assert changed == {"a.txt"}
    assert tmp_path.name not in result["output"]
    assert "1 updated" in result["output"] and "only the folders of this key in it were looked at; 1 other document in it not" in result["output"]
    assert "nothing under it was indexed" not in result["output"]
    (mine / "a.txt").write_text("", encoding="utf-8")
    emptied = run_job(job, engine=None)
    assert emptied["status"] == "ok" and "1 skipped (nothing to index)" in emptied["output"], emptied


def _by_name(coll="kb"):
    from localm.rag import Collection
    found = Collection(coll)
    texts = {Path(c["source"]).name: c["text"] for c in found._chunks}
    return {Path(d["path"]).name: (texts.get(Path(d["path"]).name), bool(d.get("missing"))) for d in found.docs()}


def test_in_its_own_folder_a_key_takes_in_what_is_new_and_is_told_what_is_gone(home, docs, tmp_path):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    mine, beside, away = docs / "mine", docs / "beside", tmp_path / "away"
    for folder in (mine / "deep", beside, away):
        folder.mkdir(parents=True)
    for folder in (mine, beside):
        for name in ("changed", "gone", "stays"):
            (folder / f"{folder.name} {name}.txt").write_text("before", encoding="utf-8")
        (folder / f"{folder.name}.env").write_text("TOKEN=standin", encoding="utf-8")
    _collection_with(home, docs)
    meta = Collection("kb")._meta
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine)])["key"]
    for folder in (mine, beside):
        (folder / f"{folder.name} changed.txt").write_text("after", encoding="utf-8")
        (folder / f"{folder.name} gone.txt").unlink()
        (folder / f"{folder.name} new.txt").write_text("new", encoding="utf-8")
    (mine / "deep" / "mine deep.txt").write_text("deep", encoding="utf-8")
    (away / "leads out.txt").write_text("not yours", encoding="utf-8")
    try:
        (mine / "leads out.txt").symlink_to(away / "leads out.txt")
        (mine / "leads beside.txt").symlink_to(beside / "beside new.txt")
    except OSError:
        pass
    before = _by_name()

    result = run_job(_keyed_job(key), engine=None)

    assert result["status"] == "ok", result
    now = _by_name()
    assert {n: v for n, v in now.items() if v != before.get(n)} == {
        "mine changed.txt": ("after", False), "mine gone.txt": ("before", True),
        "mine new.txt": ("new", False), "mine deep.txt": ("deep", False)}
    after = Collection("kb")._meta
    assert after["roots"] == meta["roots"] and after["left_out"] == meta["left_out"], "what the owner chose and is told stays"
    said = result["output"]
    assert "2 added, 1 updated" in said and "1 document(s) are no longer on disk (1 flagged" in said
    assert "only the folders of this key in it were looked at; 4 other documents in it not" in said
    assert "beside" not in said and str(tmp_path) not in said

    (mine / "mine gone.txt").write_text("before", encoding="utf-8")
    assert "1 previously missing document(s) are back" in run_job(_keyed_job(key), engine=None)["output"]


def test_a_folder_of_the_key_that_is_gone_changes_nothing(home, docs, tmp_path):
    import shutil

    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    mine = docs / "mine"
    mine.mkdir()
    (mine / "a.txt").write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine)])["key"]
    before = _by_name()
    shutil.rmtree(mine)
    result = run_job(_keyed_job(key), engine=None)
    assert result["status"] == "error" and "papers/mine: the indexed folder is not available" in result["error"], result
    assert _by_name() == before


def test_a_drive_that_is_gone_inside_the_keys_folder_stays_as_it_is(home, docs):
    import shutil

    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    mine, drive = docs / "mine", docs / "mine" / "drive"
    drive.mkdir(parents=True)
    (drive / "x.txt").write_text("on the drive", encoding="utf-8")
    (drive / "empty.pem").write_text("", encoding="utf-8")
    for name in ("a.txt", "gone.txt"):
        (mine / name).write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([drive, drive / "empty.pem"])
    chosen = Collection("kb")._meta["chosen_keys"]
    assert chosen
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine), str(drive)])["key"]
    shutil.rmtree(drive)
    (mine / "gone.txt").unlink()
    result = run_job(_keyed_job(key), engine=None)
    assert result["status"] == "ok", result
    now = _by_name()
    assert now["x.txt"][1] is False and now["gone.txt"][1] is True and Collection("kb")._meta["chosen_keys"] == chosen
    assert "x.txt" not in result["output"] and "1 document(s) are no longer on disk" in result["output"]
    assert "2 other documents in it not" in result["output"], "one.txt and the one on the drive"


def test_what_is_read_through_another_folder_is_not_said_to_be_left_out(home, docs):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    mine = docs / "mine"
    (mine / "deep").mkdir(parents=True)
    for path in (mine / "a.txt", mine / "deep" / "b.txt"):
        path.write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([mine])
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine), str(mine / "deep")])["key"]
    said = run_job(_keyed_job(key), engine=None)["output"]
    assert "2 unchanged" in said and "1 document in it not looked at" in said, said
    Collection("kb").add_paths([mine / "deep"])
    import shutil
    shutil.rmtree(mine / "deep")
    said = run_job(_keyed_job(key), engine=None)["output"]
    assert "2 documents in it not looked at" in said and "no longer on disk" not in said, said


def test_nothing_is_said_differently_to_the_owner_and_a_key_without_folders(home, docs, tmp_path):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.txt").write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([other])
    _write_config(home, {"rag_indexing_mode": "blacklist", "rag_denied_roots": [str(docs)]})
    for job in (_rag_job(), _keyed_job(auth.create_key("plain", ["jobs", "rag"])["key"])):
        result = run_job(job, engine=None)
        assert result["status"] == "ok" and "(no new file was taken from it)" in result["output"], result


def test_a_run_of_the_owner_ends_as_it_did_when_only_a_file_is_gone(home, docs, tmp_path):
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    single = tmp_path / "single.txt"
    single.write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([single])
    _write_config(home, {"rag_indexing_mode": "blacklist", "rag_denied_roots": [str(docs)]})
    single.unlink()
    assert run_job(_rag_job(), engine=None)["status"] == "error"


def test_an_own_folder_the_walk_of_another_does_not_enter_is_walked(home, docs):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    mine, inner = docs / "mine", docs / "mine" / "build" / "x"
    inner.mkdir(parents=True)
    (mine / "a.txt").write_text("pears", encoding="utf-8")
    (mine / "deep").mkdir()
    (mine / "deep" / "film.mp4").write_bytes(b"film")
    _collection_with(home, docs)
    (inner / "b.txt").write_text("plums", encoding="utf-8")
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine), str(inner), str(mine / "deep")])["key"]
    said = run_job(_keyed_job(key), engine=None)["output"]
    assert "b.txt" in _by_name() and "1 added" in said and "1 binary or unsupported format (.mp4)" in said, said


def test_a_file_in_an_own_folder_that_cannot_be_walked_is_still_read_again(home, docs, monkeypatch):
    """A folder on a mapped drive, whose own path names the share: stood in for by a refusal of
    the folder alone."""
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import store
    mine = docs / "mine"
    mine.mkdir()
    (mine / "a.txt").write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine)])["key"]
    (mine / "a.txt").write_text("plums", encoding="utf-8")
    real = store.confine_index_path

    def refuse(p, policy=None):
        if Path(p) == mine.resolve():
            raise store.ConfinementError("Refusing to index a UNC or device path", path=Path(p), reason="unc")
        return real(p, policy)
    monkeypatch.setattr(store, "confine_index_path", refuse)
    result = run_job(_keyed_job(key), engine=None)
    assert result["status"] == "ok" and _by_name()["a.txt"] == ("plums", False), result
    assert "papers/mine: Refusing to index a UNC or device path" in result["output"]
    assert "1 document in it not looked at" in result["output"], "the one that was read is not counted"


def test_what_a_key_is_not_shown_does_not_change_how_its_run_ends(home, docs, tmp_path):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    secret = tmp_path / "else" / "secret.env"
    secret.parent.mkdir()
    secret.write_text("TOKEN=standin", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([secret])
    key = auth.create_key("elsewhere", ["jobs", "rag"], rag_roots=[str(tmp_path / "nothing")])["key"]
    ends = []
    for there in (True, False, False, True):
        secret.write_text("TOKEN=standin", encoding="utf-8") if there else secret.unlink(missing_ok=True)
        ends.append(run_job(_keyed_job(key), engine=None)["status"])
    assert ends == ["error"] * 4


def test_a_folder_of_the_key_in_one_it_is_not_told_of_is_not_named(home, docs, tmp_path):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "secret.env").write_text("TOKEN=standin", encoding="utf-8")
    _collection_with(home, docs)
    Collection("kb").add_paths([hidden], key_files=True)
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(docs), str(hidden / "not there")])["key"]
    result = run_job(_keyed_job(key), engine=None)
    assert result["status"] == "ok" and "not there" not in result["output"] and "hidden" not in result["output"], result


def test_a_file_a_link_once_called_a_key_file_goes_in_as_what_it_is(home, docs):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    from localm.rag import Collection
    mine = docs / "mine"
    mine.mkdir()
    (mine / "plain.txt").write_text("pears", encoding="utf-8")
    try:
        (mine / "l.env").symlink_to(mine / "plain.txt")
    except OSError:
        pytest.skip("no right to make links here")
    _collection_with(home, docs)
    assert "plain.txt" not in _by_name()
    (mine / "l.env").unlink()
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine)])["key"]
    assert run_job(_keyed_job(key), engine=None)["status"] == "ok"
    entry = next(e for p, e in Collection("kb")._meta["docs"].items() if p.endswith("plain.txt"))
    assert not entry.get("key_file")


def test_when_only_a_file_went_away_the_run_says_so(home, docs):
    from localm import auth
    from localm.plugins.builtin.jobs.runner import run_job
    mine = docs / "mine"
    mine.mkdir()
    (mine / "a.txt").write_text("pears", encoding="utf-8")
    _collection_with(home, docs)
    key = auth.create_key("inside", ["jobs", "rag"], rag_roots=[str(mine)])["key"]
    (mine / "an empty folder").mkdir()
    (mine / "a.txt").unlink()
    result = run_job(_keyed_job(key), engine=None)
    assert result["status"] == "ok" and "papers/mine/a.txt" in result["output"], result


def _jobs_app(home, monkeypatch):
    from pathlib import Path

    from fastapi import FastAPI
    from localm.plugins.engine import PluginManager
    monkeypatch.setenv("LOCALM_API_KEY", "owner-key-xyz")
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    store_root = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin"
    app = FastAPI()
    PluginManager(app, store_root=store_root,
                  installed_root=home / "plugins").install("jobs")
    return app


_RAG_JOB_BODY = {"name": "kb-sync", "task_kind": "rag", "collection": "kb",
                 "schedule_kind": "interval", "schedule": 3600}


def test_api_create_by_the_owner_is_unaffected(home, docs, monkeypatch):
    from fastapi.testclient import TestClient
    app = _jobs_app(home, monkeypatch)
    _collection_with(home, docs)
    with TestClient(app) as client:
        r = client.post("/api/jobs", json=_RAG_JOB_BODY,
                        headers={"Authorization": "Bearer owner-key-xyz"})
        assert r.status_code == 200, r.text
