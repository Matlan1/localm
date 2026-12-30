# SPDX-License-Identifier: AGPL-3.0-or-later
"""A key other than the owner's is given documents and indexed folders by name, the indexed
folder's own name and the path inside it, never by their path on the disk."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from localm import auth
from localm.config import update_config
from localm.rag.store import Collection, indexing_policy
from localm.rag._store.shown import names_in, namer, plain_name, sendable, shown_names, told_a_key
from tests import test_rag_limited_keys as limited

SECRET = "zqprivate"
kb = limited.kb


def _joined(*parts: str) -> str:
    return os.path.join(os.sep, *parts)


def test_a_path_is_named_from_the_indexed_folder():
    home = _joined("home", "jane")
    root = _joined("data", "work", "notes")

    assert plain_name(os.path.join(root, "sub", "a.md"), [root], home) == "notes/sub/a.md"
    assert plain_name(root, [root], home) == "notes"
    assert plain_name(_joined("data", "other", "b.md"), [root], home) == "b.md"
    assert plain_name("upload:c.md", [root], home) == "upload:c.md"


@pytest.mark.parametrize("root", [("home", "jane"), ("home",)])
def test_the_home_folder_and_what_holds_it_stay_out_of_the_name(root):
    home = _joined("home", "jane")

    name = plain_name(os.path.join(home, "Documents", "a.md"), [_joined(*root)], home)

    assert name == "Documents/a.md"


def test_two_alike_names_are_told_apart_by_the_folder_every_time():
    home = _joined("home", "jane")
    roots = [_joined("one", "docs"), _joined("two", "docs")]
    paths = [os.path.join(r, "a.md") for r in roots]

    first, again = shown_names(paths, roots, home), shown_names(list(reversed(paths)), roots, home)

    assert first == again and len(set(first.values())) == 2
    assert all(name.endswith("/docs/a.md") and "one" not in name and "two" not in name for name in first.values())


def test_a_line_names_known_and_new_files_of_a_folder():
    root = _joined("data", SECRET, "notes")
    names = shown_names([os.path.join(root, "a.md")], [root], _joined("home", "jane"))
    names[root] = "notes"

    said = names_in(f"gone: {os.path.join(root, 'a.md')} new: {os.path.join(root, 'b.md')}", names)

    assert SECRET not in said and "notes/a.md" in said and f"notes{os.sep}b.md" in said


@pytest.fixture
def shared(kb, tmp_path_factory):
    """A collection the owner filled from a folder below a private one."""
    root = tmp_path_factory.mktemp(SECRET) / "notes"
    (root / "sub").mkdir(parents=True)
    (root / "sub" / "plan.md").write_text("The harbour plan is ready.", encoding="utf-8")
    (root / "old.md").write_text("The quay is closed.", encoding="utf-8")
    update_config(lambda c: c.__setitem__("rag_allowed_roots", [str(root.parent)]))
    assert kb.ask("owner", "POST", "", name="shared").status_code == 200
    started = kb.ask("owner", "POST", "/shared/add", paths=[str(root)], embed=False)
    assert started.status_code == 200, started.text
    lines = kb.client.get(f"/api/jobs/{started.json()['job_id']}/events", headers=kb.header("owner")).text
    assert "2 added" in lines, lines
    return kb, root


def _paths(kb, who):
    return sorted(d["path"] for d in kb.ask(who, "GET", "/shared").json()["docs"])


def test_details_and_search_name_documents_to_a_key_and_keep_the_owners_paths(shared):
    kb, root = shared

    for who in ("full", "finds"):
        details = kb.ask(who, "GET", "/shared")
        hits = kb.ask(who, "POST", "/shared/query", query="harbour plan")
        assert SECRET not in details.text + hits.text, (who, details.text, hits.text)
        assert _paths(kb, who) == ["notes/old.md", "notes/sub/plan.md"]
        assert hits.json()["hits"][0]["source"] == "notes/sub/plan.md"
    assert _paths(kb, "owner") == sorted(str((root / p).resolve()) for p in ("old.md", "sub/plan.md"))


def test_a_key_removes_by_the_name_and_not_by_the_path_of_anothers_document(shared):
    kb, root = shared
    path = str((root / "old.md").resolve())

    assert kb.ask("full", "POST", "/shared/remove-doc", path=path).status_code == 404
    assert kb.ask("full", "POST", "/shared/remove-doc", path="notes/old.md").status_code == 200
    assert _paths(kb, "full") == ["notes/sub/plan.md"]


def test_gone_documents_are_named_and_removed_by_name(shared):
    kb, root = shared
    (root / "old.md").unlink()
    repaired = kb.ask("full", "POST", "/shared/repair", embed=False, confirm=True)
    assert repaired.status_code == 200, repaired.text
    lines = kb.client.get(f"/api/jobs/{repaired.json()['job_id']}/events", headers=kb.header("full")).text
    assert "gone:" in lines and SECRET not in lines, lines
    (root / "sub" / "plan.md").unlink()
    (root / "sub").rmdir()
    root.rmdir()

    gone = kb.ask("full", "GET", "/shared/gone")

    assert gone.status_code == 200 and SECRET not in gone.text, gone.text
    assert gone.json()["drives"] == []
    named = [name for entry in gone.json()["folders"] + gone.json()["empty"] for name in entry["docs"]]
    assert sorted(named + gone.json()["docs"]) == ["notes/old.md", "notes/sub/plan.md"], gone.text
    removed = kb.ask("full", "POST", "/shared/remove-gone", docs=["notes/old.md"], folders=[])
    assert removed.status_code == 200 and removed.json()["removed"] == 1, removed.text


def test_the_coders_search_with_a_key_names_documents(shared, tmp_path):
    from localm.plugins.coder.tools.rag import tool_rag_search
    kb, _root = shared

    theirs = tool_rag_search(tmp_path, "shared", "harbour plan", _key=kb.hash_of("full"))
    owners = tool_rag_search(tmp_path, "shared", "harbour plan")

    assert "notes/sub/plan.md" in theirs.output and SECRET not in theirs.output, theirs.output
    assert SECRET in owners.output


def test_a_scheduled_re_sync_of_a_key_names_documents(shared):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    kb, root = shared
    (root / "old.md").unlink()
    job = Job(name="j", task_kind="rag", collection="shared", schedule_kind="interval", schedule=60,
              owner=kb.hash_of("full"))

    said = runner._run_rag(job)

    assert "old.md" in said and SECRET not in said, said
    assert str(Path(root)) not in said


def test_an_emptied_folder_of_a_single_file_is_not_named(shared, tmp_path_factory):
    kb, _root = shared
    folder = tmp_path_factory.mktemp(SECRET) / "memos"
    folder.mkdir()
    (folder / "one.md").write_text("A single memo.", encoding="utf-8")
    update_config(lambda c: c.__setitem__("rag_allowed_roots", [str(folder)]))
    assert kb.ask("owner", "POST", "", name="memos").status_code == 200
    started = kb.ask("owner", "POST", "/memos/add", paths=[str(folder / "one.md")], embed=False)
    kb.client.get(f"/api/jobs/{started.json()['job_id']}/events", headers=kb.header("owner"))
    (folder / "one.md").unlink()
    Collection("memos").resync(policy=indexing_policy(owner=True))

    gone = kb.ask("full", "GET", "/memos/gone")

    assert gone.status_code == 200 and SECRET not in gone.text, gone.text
    assert (gone.json()["empty"], gone.json()["docs"]) == ([], ["one.md"]), gone.text


def test_the_summary_of_an_add_names_a_file_below_the_home_folder():
    from localm.plugins.builtin.rag import plug
    home = _joined("people", SECRET)
    lines = []
    job = type("Job", (), {"push": staticmethod(lambda event: lines.append(event.get("text", "")))})
    result = {"added": 0, "updated": 0, "skipped": 0, "chunks": 0,
              "failed": [{"path": os.path.join(home, "Documents", "tax.pdf"), "error": "unreadable"}]}

    plug._push_index_summary(job, result, False, namer([_joined("people")], home))

    assert "  failed: Documents/tax.pdf: unreadable" in lines, lines


def test_a_refused_folder_is_said_to_a_key_without_the_account(shared, tmp_path_factory, monkeypatch):
    kb, _root = shared
    account = tmp_path_factory.mktemp(SECRET)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(account))

    r = kb.ask("full", "POST", "/shared/add", paths=["~/.ssh/id_rsa"], embed=False)

    assert r.status_code == 400 and "credential" in r.json()["detail"] and SECRET not in r.text, r.text


@pytest.mark.parametrize("text", [
    "no such file:{path}", "[{path}]",
    "[Errno 13] Permission denied: {quoted}", "Refusing to index a credential directory: {path}",
    "the file at {path} could not be read", "cannot open ~/{secret}/notes"])
def test_what_is_left_of_a_path_in_a_text_is_cut_off(text):
    path = _joined("data", SECRET, "notes", "locked.md")

    said = told_a_key(text.format(path=path, quoted=repr(path), secret=SECRET), {})

    assert SECRET not in said and "locked" not in said and said.strip(), said


def test_a_text_without_a_path_is_kept():
    said = "3/4 files: no embedding model at http://127.0.0.1:8080/v1 - 24/7 and/or later (a)/b"

    assert told_a_key(said, {}) == said


def test_the_folder_that_holds_the_home_folder_does_not_name_the_account():
    home = _joined("people", SECRET)
    root = _joined("people")
    names = {root: plain_name(root, [root], home)}

    said = told_a_key(f"skipping {os.path.join(home, 'Documents', 'tax.pdf')}: unreadable", names)

    assert names[root] == "." and SECRET not in said, said


def test_a_folder_named_like_another_one_but_longer_is_not_named():
    root = _joined("data", "notes")

    said = told_a_key(f"gone: {root}-{SECRET}", {root: "notes"})

    assert SECRET not in said, said


def test_a_coded_name_still_means_its_document_once_the_other_is_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    roots = [_joined("one", "docs"), _joined("two", "docs")]
    paths = [os.path.join(r, "a.md") for r in roots]
    listed = shown_names(paths, roots, _joined("home", "jane"))

    alone = sendable(paths[:1], roots[:1], _joined("home", "jane"))

    assert alone[listed[paths[0]]] == paths[0] == alone["docs/a.md"]
    assert listed[paths[1]] not in alone


def test_a_scheduled_re_sync_of_a_key_says_no_path_of_a_file_that_failed(shared):
    from localm.plugins.builtin.jobs import runner
    kb, root = shared
    name_of, said = Collection("shared").told_for(kb.hash_of("full"))
    path = str((root / "sub" / "plan.md").resolve())
    result = {"added": 0, "updated": 0, "skipped": 0, "chunks": 0, "roots": [str(root.resolve())], "missing": [],
              "restored": [], "pruned": [], "unavailable_roots": [], "blocked_roots": [],
              "failed": [{"path": path, "error": str(PermissionError(13, "Permission denied", path))}]}

    text = runner._format_rag_result("shared", result, [], embedded=True, had_vectors=False,
                                     name_of=name_of, said=said)

    assert "notes/sub/plan.md: [Errno 13] Permission denied" in text and SECRET not in text, text


def test_a_key_removes_its_own_document_by_another_spelling_of_its_path(shared):
    kb, root = shared
    path = root.parent / "mine" / "own.md"
    path.parent.mkdir()
    path.write_text("A memo of the key.", encoding="utf-8")
    Collection("shared").add_paths([path], sender=kb.hash_of("full"), policy=indexing_policy(owner=True))
    spelled = os.path.join(str(path.parent.resolve()), ".", "own.md")

    assert kb.ask("full", "POST", "/shared/remove-doc", path=spelled).status_code == 200


def test_a_name_two_documents_have_is_kept_and_one_that_names_none_is_not_reported(shared):
    kb, root = shared
    other = root.parent / "second" / "notes"
    other.mkdir(parents=True)
    (other / "old.md").write_text("Another old note.", encoding="utf-8")
    Collection("shared").add_paths([other], policy=indexing_policy(owner=True))

    done = kb.ask("full", "POST", "/shared/remove-gone", docs=["notes/old.md", "notes/never.md"], folders=[])

    assert done.json() == {"removed": 0, "kept": ["notes/old.md"]}, done.text


def test_what_add_says_to_a_key_about_a_missing_file_holds_no_folder(shared):
    kb, root = shared

    r = kb.ask("full", "POST", "/shared/add", paths=[str(root / "never.md")], embed=False)

    assert r.status_code in (400, 403) and SECRET not in r.text, r.text


def _refused_by_the_disk(path):
    def fail(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied", path)
    return fail


def test_a_job_that_breaks_tells_a_key_no_path(shared, monkeypatch):
    kb, root = shared
    path = str((root / "old.md").resolve())
    monkeypatch.setattr(Collection, "add_paths", _refused_by_the_disk(path))

    started = kb.ask("full", "POST", "/shared/add", paths=[str(root)], embed=False)
    lines = kb.client.get(f"/api/jobs/{started.json()['job_id']}/events", headers=kb.header("full")).text

    assert "job error: [Errno 13] Permission denied" in lines and SECRET not in lines, lines


def test_a_scheduled_re_sync_that_breaks_tells_a_key_no_path(shared, monkeypatch):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    _kb, root = shared
    monkeypatch.setattr(Collection, "resync", _refused_by_the_disk(str((root / "old.md").resolve())))
    scheduler = auth.create_key("scheduler", ["rag", "jobs"])["key"]
    job = Job(name="j", task_kind="rag", collection="shared", schedule_kind="interval", schedule=60,
              owner=auth._hash_key(scheduler))

    record = runner.run_job(job)

    assert record["status"] == "error" and "PermissionError" in record["error"], record
    assert SECRET not in str(record), record


def test_a_locked_collection_names_its_lock_file_to_the_owner_only(shared, monkeypatch):
    from localm.rag.collection_lock import lock_path_for
    from localm.rag.store import collection_dir
    kb, _root = shared
    monkeypatch.setenv("LOCALM_RAG_LOCK_WAIT", "0.3")
    lock_path_for(collection_dir("shared")).write_text("not a lock record", encoding="utf-8")

    owner = kb.ask("owner", "POST", "/shared/remove-doc", path="nothing")
    other = kb.ask("full", "POST", "/shared/remove-doc", path="notes/old.md")

    assert owner.status_code == other.status_code == 409, (owner.text, other.text)
    assert "Its lock file is" in owner.json()["detail"], owner.text
    said = other.json()["detail"]
    assert "lock file" not in said and "is being written by" in said, said


@pytest.mark.parametrize("who", ["owner", "a memory key"])
def test_a_locked_memory_names_its_lock_file_to_the_owner_only(kb, monkeypatch, who):
    from localm.rag import collection_lock
    update_config(lambda c: c.__setitem__("mode", "log"))
    kb.client.app.state.plugin_manager.install("memory")
    headers = kb.header("owner") if who == "owner" else {
        "Authorization": f"Bearer {auth.create_key('remembers', ['memory'])['key']}"}

    def locked(lockpath, **_kwargs):
        raise collection_lock.CollectionLockedError("chat", None, 1.0, lockpath=lockpath)

    monkeypatch.setattr(collection_lock, "collection_write_lock", locked)

    r = kb.client.post("/api/memory/append", json={"text": "The boat is blue."}, headers=headers)

    assert r.status_code == 409 and ("lock file" in r.json()["detail"]) is (who == "owner"), r.text


def test_a_scheduled_job_of_a_key_says_no_path_when_a_lock_refuses_it(kb, monkeypatch, tmp_path):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    from localm.rag.collection_lock import CollectionLockedError

    def locked(*_args):
        raise CollectionLockedError("chat", None, 1.0, lockpath=tmp_path / SECRET / "chat.jsonl.lock")

    monkeypatch.setattr(runner, "_skip_memory_before_loading", locked)
    key = auth.create_key("scheduler", ["memory", "jobs"])["key"]
    job = Job(name="j", task_kind="memory", schedule_kind="interval", schedule=60, owner=auth._hash_key(key))

    record = runner.run_job(job)

    assert record["status"] == "error" and "is being written by" in record["error"], record
    assert SECRET not in str(record) and "lock file" not in record["error"], record
