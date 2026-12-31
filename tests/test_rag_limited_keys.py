# SPDX-License-Identifier: AGPL-3.0-or-later
"""Knowledge with a key that may only search, one that may add, and one without a limit:
over the API, as the page and other programs ask."""
from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from localm import auth, scopes
from localm.rag import Collection
from localm.rag.store import rag_dir

OWNER = "owner-key-knowledge-0123456789"
WORDS = {"owner": "marmalade", "adds": "bicycles", "full": "tandems"}


@pytest.fixture
def kb(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER)
    from localm.inference.http_server import create_app
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui
    app = create_app(None)
    app.state.plugin_manager = PluginManager(app, external_root=tmp_path / "none")
    app.state.plugin_manager.install("rag")

    async def switch(name):
        pass
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch, active_model=lambda: "")
    keys = {"owner": OWNER}
    for name, held in (("full", ["rag"]), ("adds", ["rag:add"]), ("finds", ["rag:search"]),
                       ("other", ["rag:add"]), ("none", ["chat"])):
        keys[name] = auth.create_key(name, held)["key"]

    class Kb:
        client = TestClient(app)

        def ask(self, who, method, at="", **body):
            return self.client.request(method, f"/api/rag/collections{at}", json=body or None,
                                       headers={"Authorization": f"Bearer {keys[who]}"})

        def upload(self, who, name, text, coll="kb", same_name="replace"):
            """The status, or the lines of the job."""
            content = base64.b64encode(text.encode()).decode()
            r = self.ask(who, "POST", f"/{coll}/upload", embed=False, same_name=same_name,
                         files=[{"filename": name, "content_b64": content}])
            if r.status_code != 200:
                return r.status_code
            events = self.client.get(f"/api/jobs/{r.json()['job_id']}/events",
                                     headers={"Authorization": f"Bearer {keys[who]}"}).text
            assert "error:" not in events, events
            return events

        def docs(self, who, coll="kb"):
            r = self.ask(who, "GET", f"/{coll}")
            return {d["path"].removeprefix("upload:"): d.get("own") for d in r.json()["docs"]} \
                if r.status_code == 200 else r.status_code

        def found(self, who, word, coll="kb"):
            r = self.ask(who, "POST", f"/{coll}/query", query=word, k=20)
            return {h["source"].removeprefix("upload:") for h in r.json()["hits"]} \
                if r.status_code == 200 else r.status_code

        def remove(self, who, name, coll="kb"):
            return self.ask(who, "POST", f"/{coll}/remove-doc", path=f"upload:{name}")

        def names(self, who):
            return [c["name"] for c in self.ask(who, "GET").json()["collections"]]

        header = staticmethod(lambda who: {"Authorization": f"Bearer {keys[who]}"})
        hash_of = staticmethod(lambda who: auth._hash_key(keys[who]))

    kb = Kb()
    assert kb.ask("owner", "POST", name="kb").status_code == 200
    kb.upload("owner", "plan.md", "the owner writes marmalade")
    kb.upload("owner", "prod.env", "API_TOKEN=standin-zebra")
    return kb


def test_the_smaller_rights_are_part_of_the_wider_one_and_never_the_other_way_round():
    held = {name: [s for s in ("rag", "rag:add", "rag:search") if scopes.grants({name}, s)]
            for name in ("rag", "rag:add", "rag:search", "chat", "coder:full")}
    assert held == {"rag": ["rag", "rag:add", "rag:search"], "rag:add": ["rag:add", "rag:search"],
                    "rag:search": ["rag:search"], "chat": [], "coder:full": []}


def test_each_route_lets_in_only_who_may(kb):
    from localm.plugins.builtin.rag import plug
    levels = {"search": plug._search_router, "add": plug._add_router, "all": plug._router}
    routes = {level: {(m, r.path) for r in router.routes for m in r.methods} for level, router in levels.items()}
    assert len(routes["all"]) >= 5, "re-index, repair, look and the embedding model need the whole right"
    for level, let_in in (("search", {"finds", "adds", "full", "owner"}), ("add", {"adds", "full", "owner"}),
                          ("all", {"full", "owner"})):
        for method, path in routes[level]:
            for who in ("none", "finds", "adds", "full"):
                r = kb.client.request(method, path.replace("{name}", "gone"), headers=kb.header(who))
                refused = r.status_code == 403 and "required scope" in r.text
                assert refused is (who not in let_in), (method, path, who, r.status_code, r.text)


def test_capabilities_say_what_a_key_may(kb):
    def may(who):
        d = kb.client.get("/api/capabilities", headers=kb.header(who)).json()
        return d["knowledge"], any(p["name"] == "rag" for p in d["plugins"])
    assert {w: may(w) for w in ("owner", "full", "adds", "finds", "none")} == {
        "owner": ("all", True), "full": ("all", True), "adds": ("add", True), "finds": ("search", True), "none": ("", False)}


def test_a_key_that_adds_never_replaces_what_it_did_not_send(kb):
    said = kb.upload("adds", "plan.md", "a guest writes bicycles")
    assert '"name": "plan.md", "saved": "plan (2).md", "taken": true' in said
    assert "1 updated" in kb.upload("adds", "plan.md", "a guest writes tricycles")
    assert kb.docs("adds") == {"plan.md": False, "plan (2).md": True}
    assert kb.found("finds", "marmalade") == {"plan.md"} and kb.found("owner", "tricycles") == {"plan (2).md"}
    kb.upload("other", "plan.md", "another guest writes unicycles")
    assert kb.docs("other") == {"plan.md": False, "plan (2).md": False, "plan (3).md": True}
    kb.upload("full", "plan.md", "the key without a limit writes tandems")
    assert kb.found("owner", "marmalade") == set() and kb.docs("full")["plan.md"] is True


def test_what_a_key_brought_is_its_own_until_somebody_else_writes_it(kb):
    kb.upload("adds", "notes.md", "a guest writes bicycles")
    kb.upload("owner", "notes.md", "a guest writes bicycles")
    assert kb.docs("adds")["notes.md"] is True, "the same content stays whose it is"
    kb.upload("owner", "notes.md", "the owner writes tulips")
    assert kb.docs("adds")["notes.md"] is False
    assert kb.remove("adds", "notes.md").status_code == 403 and kb.found("owner", "tulips") == {"notes.md"}


def test_a_key_that_adds_removes_only_its_own(kb):
    kb.upload("adds", "mine.md", "bicycles")
    for who, name, status in (("adds", "plan.md", 403), ("other", "mine.md", 403), ("finds", "mine.md", 403),
                              ("adds", "none.md", 404), ("adds", "mine.md", 200)):
        assert kb.remove(who, name).status_code == status, (who, name)
    assert set(kb.docs("owner")) == {"plan.md", "prod.env"}
    assert kb.ask("adds", "DELETE", "/kb").status_code == 403


@pytest.mark.parametrize("who", ["full", "adds", "finds"])
def test_a_hidden_file_is_told_to_no_key(kb, who):
    listed = kb.ask(who, "GET").json()["collections"][0]
    assert (listed["n_docs"], listed["n_chunks"]) == (1, 1) and "prod.env" not in kb.docs(who)
    assert kb.found(who, "zebra") == set()
    if who == "finds":
        return
    there, not_there = kb.remove(who, "prod.env"), kb.remove(who, "none.env")
    assert (there.status_code, there.text) == (404, not_there.text.replace("none", "prod"))
    said = [kb.upload(who, name, "API_TOKEN=standin") for name in ("prod.env", "dev.env")]
    for name, text in zip(("prod", "dev"), said, strict=True):
        assert f'"name": "{name}.env", "saved": "{name} (' in text and '"taken": false' in text
    assert kb.found("owner", "zebra") == {"prod.env"}
    gone = kb.ask(who, "POST", "/kb/remove-gone", docs=["upload:prod.env", "upload:none.env"]).json()
    assert gone == {"removed": 0, "kept": []}


def test_who_sends_the_hidden_content_itself_may_find_it_as_before(kb):
    kb.upload("adds", "prod.env", "API_TOKEN=standin-zebra")
    assert kb.found("adds", "zebra") == {"prod.env"} and kb.found("full", "zebra") == set()


def test_deleting_a_collection_leaves_what_the_key_is_not_shown(kb):
    assert kb.ask("full", "DELETE", "/kb").json() == {"status": "deleted", "name": "kb"}
    assert kb.names("full") == kb.names("adds") == [] and kb.docs("full") == 404 and kb.found("adds", "zebra") == 404
    assert kb.ask("full", "DELETE", "/kb").status_code == 404
    assert kb.names("owner") == ["kb"] and kb.found("owner", "zebra") == {"prod.env"}
    for path in ("/kb/gone", ):
        assert kb.ask("full", "GET", path).status_code == 404
    made = kb.ask("adds", "POST", name="kb")
    assert made.status_code == 200 and (made.json()["n_docs"], made.json()["n_chunks"], made.json()["own"]) == (0, 0, True)
    assert kb.names("adds") == kb.names("other") == ["kb"] and kb.docs("adds") == {}
    kb.upload("adds", "tulips.md", "tulips")
    assert set(kb.docs("owner")) == {"prod.env", "tulips.md"} and set(kb.docs("other")) == {"tulips.md"}
    assert kb.ask("adds", "DELETE", "/kb").status_code == 200
    assert kb.docs("adds") == 404 and set(kb.docs("owner")) == {"prod.env"}


def test_a_collection_of_its_own_goes_as_a_whole_unless_another_added_something(kb):
    for name in ("one", "two"):
        assert kb.ask("adds", "POST", name=name).status_code == 200
        kb.upload("adds", "a.md", "bicycles", name)
    kb.upload("full", "b.md", "tandems", "two")
    assert kb.ask("other", "DELETE", "/one").status_code == 403
    assert kb.ask("adds", "DELETE", "/one").status_code == 200 and not (rag_dir() / "one").exists()
    assert kb.ask("adds", "DELETE", "/two").status_code == 403 and set(kb.docs("adds", "two")) == {"a.md", "b.md"}


def test_folders_only_with_folders_of_its_own_and_only_its_own_documents(kb, tmp_path):
    folder = tmp_path / "shared"
    folder.mkdir()
    (folder / "old.md").write_text("the owner indexed this", encoding="utf-8")
    assert kb.ask("adds", "POST", "/kb/add", paths=[str(folder)]).status_code == 403
    coll = Collection("kb")
    coll.add_paths([folder])
    (folder / "old.md").write_text("changed since", encoding="utf-8")
    (folder / "new.md").write_text("new here", encoding="utf-8")
    me = kb.hash_of("adds")
    policy = {"mode": "blacklist", "allowed": [], "denied": [], "owner": False}
    done = coll.add_paths([folder], sender=me, limited=True, policy=policy)
    assert (done["added"], done["updated"], done["skipped"]) == (1, 0, 1)
    by = {d["path"].rpartition("\\")[2].rpartition("/")[2]: d.get("by") for d in Collection("kb").docs()}
    assert by["old.md"] is None and by["new.md"] == me
    assert coll.remove_doc(str(folder / "new.md"), sender=me, limited=True)
    assert Collection("kb").left_out()["removed"] == []
    assert Collection("kb").add_paths([folder], sender=me, limited=True, policy=policy)["added"] == 0
    assert Collection("kb").add_paths([folder])["added"] == 1, "the owner's walk takes it in"


def test_reindex_is_not_for_a_key_that_adds(kb):
    content = base64.b64encode(b"x").decode()
    r = kb.ask("adds", "POST", "/kb/upload", reindex=True, files=[{"filename": "a.md", "content_b64": content}])
    assert r.status_code == 403


def test_the_owner_is_not_sent_the_hash_of_a_key(kb):
    kb.upload("adds", "mine.md", "bicycles")
    said = kb.ask("owner", "GET", "/kb").text
    assert kb.hash_of("adds") not in said and '"limited"' not in said


def test_a_scheduled_job_does_not_tell_of_a_collection_its_key_is_not_shown(kb):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    kb.ask("full", "DELETE", "/kb")
    job = Job(name="j", task_kind="rag", collection="kb", schedule_kind="interval", schedule=60, owner=kb.hash_of("full"))
    with pytest.raises(runner.JobError, match="There is no collection"):
        runner._run_rag(job)


def test_a_router_takes_only_a_variant_of_the_plugins_own_right(kb):
    from fastapi import APIRouter

    from localm.plugins.engine import PluginHost
    host = PluginHost.__new__(PluginHost)
    host._app, host._spec = None, type("Spec", (), {"scope": "rag", "name": "rag"})()
    host.audit = lambda *a: None
    host.mount_router(APIRouter(), "rag:add")
    for scope in ("chat", "ragged", "admin", "rag:other"):
        with pytest.raises(ValueError, match="no variant"):
            host.mount_router(APIRouter(), scope)


def _zip(**members):
    import io
    import zipfile
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, text in members.items():
            z.writestr(name.replace("_", "."), text)
    return out.getvalue()


def test_the_same_content_is_not_stored_again_and_opens_nothing(kb):
    kb.upload("adds", "plan.md", "the owner writes marmalade")
    assert kb.docs("adds") == {"plan.md": False}
    data = _zip(a_md="harmless", prod_env="API_TOKEN=standin-giraffe")
    coll, me = Collection("kb"), kb.hash_of("adds")
    coll.add_uploads([{"filename": "b.zip", "data": data}], key_files=True)
    coll.add_uploads([{"filename": "b.zip", "data": data}], owner=False, sender=me, limited=True)
    assert [d for d in kb.docs("owner") if d.startswith("b")] == ["b.zip"]
    assert kb.found("finds", "giraffe") == set() and kb.found("owner", "giraffe") == {"b.zip"}


@pytest.mark.parametrize("who", ["adds", "full"])
def test_a_file_really_named_like_a_numbered_one_replaces_nothing(kb, who):
    coll, me = Collection("kb"), kb.hash_of(who)
    coll.add_uploads([{"filename": "plan.md", "data": b"first bicycles"}], owner=False, sender=me, limited=True)
    kb.upload(who, "plan (2).md", "second tulips")
    assert kb.found(who, "bicycles") == {"plan (2).md"}
    assert kb.found(who, "tulips") == {"plan (2) (2).md"}


@pytest.fixture
def hidden_only(kb, tmp_path):
    """The collection "vault" of the owner: a folder, a removed file and one hidden file."""
    folder = tmp_path / "vault"
    folder.mkdir()
    (folder / "old.md").write_text("removed by the owner", encoding="utf-8")
    coll = Collection("vault").create()
    coll.add_paths([folder])
    coll.remove_doc(str(folder / "old.md"))
    coll.add_uploads([{"filename": "prod.env", "data": b"API_TOKEN=standin-lion"}])
    return folder


def test_opening_and_deleting_leaves_the_owners_folders_and_removals(kb, hidden_only):
    before = Collection("vault")
    for who, status in (("adds", 200), ("other", 409)):
        assert kb.ask(who, "POST", name="vault").status_code == status, "as with a new one"
    assert kb.docs("other", "vault") == {} and kb.ask("other", "DELETE", "/vault").status_code == 403
    assert kb.ask("adds", "DELETE", "/vault").status_code == 200
    assert kb.docs("adds", "vault") == kb.docs("other", "vault") == 404
    after = Collection("vault")
    assert after.roots() == before.roots() != []
    assert after.left_out()["removed"] == before.left_out()["removed"] != []
    assert set(kb.docs("owner", "vault")) == {"prod.env"}


def test_a_refused_delete_changes_nothing(kb, hidden_only):
    for who in ("adds", "full"):
        kb.ask(who, "POST", name="vault")
    assert "1 added" in kb.upload("full", "b.md", "tandems", "vault")
    stored = (rag_dir() / "vault" / "meta.json").read_bytes()
    assert kb.ask("adds", "DELETE", "/vault").status_code == 403
    assert kb.docs("adds", "vault") == {"b.md": False}
    assert (rag_dir() / "vault" / "meta.json").read_bytes() == stored


def test_an_opened_collection_looks_like_a_new_one(kb, hidden_only):
    coll = Collection("vault")
    coll._vectors, coll._vec_dim = [[1.0, 0.0, 0.0]] * len(coll._chunks), 3
    coll._meta["created"] = 1000.0
    coll._save()
    for name in ("vault", "truly new"):
        assert kb.ask("adds", "POST", name=name).status_code == 200
        kb.upload("adds", "a.md", "bicycles", name)
    for who in ("adds", "finds", "full"):
        one, two = (kb.ask(who, "GET", f"/{n}").json() for n in ("vault", "truly new"))
        assert one.pop("created") > 1000 and two.pop("created")
        assert (one.pop("name"), two.pop("name")) == ("vault", "truly new")
        assert kb.names(who) == ["kb", "truly new", "vault"]
        assert one == two, who


def test_vectors_of_another_model_that_are_all_hidden_stop_no_upload(kb, hidden_only):
    coll = Collection("vault")
    coll._vectors, coll._vec_dim = [[1.0, 0.0, 0.0]] * len(coll._chunks), 3
    coll._save()
    me = kb.hash_of("adds")
    Collection("vault").create(me)
    now = Collection("vault")
    done = now.add_uploads([{"filename": "a.md", "data": b"bicycles"}], owner=False, sender=me,
                           limited=True, embed_fn=lambda texts: [[1.0, 0.0]] * len(texts))
    assert done["added"] == 1 and Collection("vault").vector_dim() == 2


def test_documents_of_a_key_without_vectors_leave_the_search_by_meaning_on(kb):
    embed = lambda texts: [[1.0, 0.0]] * len(texts)  # noqa: E731
    coll = Collection("kb")
    coll.reembed(embed_fn=embed)
    for n in range(5):
        coll.add_uploads([{"filename": f"{n}.md", "data": b"bicycles %d" % n}], owner=False,
                         sender=kb.hash_of("adds"), limited=True)
    assert Collection("kb").stats()["has_vectors"] is True
    assert kb.found("finds", "bicycles") == {f"{n}.md" for n in range(5)}, "found by their words"
    now = Collection("kb")
    assert now.query("marmalade", embed_fn=embed) and now.vector_degrade_reason is None
    coll.add_uploads([{"filename": f"full {n}.md", "data": b"tulips %d" % n} for n in range(5)],
                     owner=False, sender=kb.hash_of("full"))
    assert Collection("kb").stats()["has_vectors"] is False, "those of a key without a limit count"


def test_what_the_owner_removed_stays_out_also_when_a_limited_key_names_it(kb, hidden_only):
    me, file = kb.hash_of("adds"), hidden_only / "old.md"
    policy = {"mode": "blacklist", "allowed": [], "denied": [], "owner": False}
    done = Collection("vault").add_paths([file], sender=me, limited=True, policy=policy)
    assert done["added"] == 0 and Collection("vault").left_out()["removed"] != []
    done = Collection("vault").add_paths([hidden_only, file], sender=me, limited=True, policy=policy)
    assert done["stay_out"] == [str(file)]
    assert Collection("vault").add_paths([file])["added"] == 1, "the owner takes it in again"


def test_a_scheduled_resync_marks_what_it_brings_in(kb, hidden_only):
    me = kb.hash_of("full")
    (hidden_only / "new.md").write_text("tandems", encoding="utf-8")
    Collection("vault").resync(sender=me, policy={"mode": "blacklist", "allowed": [], "denied": [], "owner": False})
    assert {d.get("by") for d in Collection("vault").docs() if d["path"].endswith("new.md")} == {me}


def test_what_one_limited_key_removed_another_may_bring_in(kb, hidden_only):
    policy = {"mode": "blacklist", "allowed": [], "denied": [], "owner": False}
    file = hidden_only / "new.md"
    file.write_text("bicycles", encoding="utf-8")
    one, two = kb.hash_of("adds"), kb.hash_of("other")
    coll = Collection("vault")
    assert coll.add_paths([file], sender=one, limited=True, policy=policy)["added"] == 1
    assert coll.remove_doc(str(file), sender=one, limited=True)
    assert coll.add_paths([hidden_only], sender=one, limited=True, policy=policy)["added"] == 0
    assert coll.add_paths([file], sender=two, limited=True, policy=policy)["added"] == 1


def test_a_deleted_collection_stays_deleted_when_the_owner_removes_the_hidden_file(kb, hidden_only):
    kb.ask("adds", "POST", name="vault")
    assert kb.remove("owner", "prod.env", "vault").status_code == 200
    for who in ("adds", "full"):
        assert kb.ask(who, "POST", name="vault").status_code == (409 if who == "adds" else 200)
        assert kb.ask(who, "DELETE", "/vault").status_code == 200
        assert kb.docs(who, "vault") == 404 and "vault" not in kb.names(who)
    assert Collection("vault").roots() != [] and "vault" in kb.names("owner")
    assert kb.ask("adds", "POST", name="vault").status_code == 200 and kb.docs("adds", "vault") == {}
    assert kb.ask("owner", "DELETE", "/vault").status_code == 200 and not (rag_dir() / "vault").exists()


def test_hidden_documents_outside_the_folders_of_a_key_do_not_shut_it_out(kb, tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / ".env").write_text("API_TOKEN=standin-panda", encoding="utf-8")
    Collection("den").create().add_paths([folder / ".env"], key_files=True, named_keys=[str(folder / ".env")])
    me, roots = kb.hash_of("adds"), [str(tmp_path / "of the key")]
    Collection("den").create(me)
    assert Collection.confined_to("den", roots, sender=me) is True and Collection.confined_to("den", roots) is False
    coll = Collection("den")
    assert coll.is_confined_to(roots, me) is True and coll.is_confined_to(roots) is False


def test_the_list_and_the_details_count_no_hidden_vectors(kb):
    coll = Collection("kb")
    coll._vectors = [[1.0, 0.0, 0.0] if c["source"].endswith("prod.env") else None for c in coll._chunks]
    coll._vec_dim = 3
    coll._save()
    me = kb.hash_of("full")
    listed, loaded = Collection.peek_detail("kb", sender=me), Collection("kb").detail(sender=me)
    assert listed == loaded and (listed["has_vectors"], listed["vector_dim"]) == (False, None)


@pytest.mark.parametrize("bad", [7, "x", [], {"by": "x"}, {"by": [], "at": "x", "name": "n"}, {"by": ["k"]}])
def test_a_damaged_mark_of_an_opened_collection_stops_nothing(kb, bad):
    coll = Collection("kb")
    coll._meta["opened"] = bad
    coll._save()
    assert kb.names("full") == ["kb"] and kb.docs("full") == {"plan.md": False}


def test_a_job_of_a_key_finds_the_first_file_of_an_empty_folder(kb, tmp_path):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    folder = tmp_path / "later"
    folder.mkdir()
    Collection("later").create(kb.hash_of("full")).add_paths([folder])
    job = Job(name="j", task_kind="rag", collection="later", schedule_kind="interval", schedule=60, owner=kb.hash_of("full"))
    assert "nothing to re-sync" not in _run(runner, job)


def _run(runner, job):
    try:
        return runner._run_rag(job)
    except runner.JobError as e:
        return str(e)


def test_the_owners_folder_stays_in_a_collection_a_key_made(kb, tmp_path):
    theirs, mine = tmp_path / "of the key", tmp_path / "of the owner"
    for folder, names in ((theirs, ["a.md"]), (mine, [".env", "old.md"])):
        folder.mkdir()
        for name in names:
            (folder / name).write_text(f"text of {name}", encoding="utf-8")
    me = kb.hash_of("full")
    policy = {"mode": "blacklist", "allowed": [], "denied": [], "owner": False}
    coll = Collection("mixed").create(me)
    coll.add_paths([theirs], sender=me, policy=policy)
    coll.add_paths([mine], key_files=True)
    coll.remove_doc(str(mine / "old.md"))
    assert kb.ask("full", "DELETE", "/mixed").status_code == 200
    left = Collection("mixed")
    assert left.roots() == [str(mine)] and left.documents() == [str(mine / ".env")]
    assert left.left_out()["removed"] == [str(mine / "old.md")]


def test_a_job_of_another_key_names_no_folder_of_hidden_files(kb, tmp_path):
    import shutil

    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    folder = tmp_path / "secret place"
    folder.mkdir()
    (folder / ".env").write_text("API_TOKEN=standin-otter", encoding="utf-8")
    Collection("den").create().add_paths([folder], key_files=True)
    shutil.rmtree(folder)
    assert kb.ask("full", "POST", name="den").status_code == 200
    kb.upload("full", "a.md", "tandems", "den")
    said = _run(runner, Job(name="j", task_kind="rag", collection="den", schedule_kind="interval",
                            schedule=60, owner=kb.hash_of("full")))
    assert "secret place" not in said and "every indexed folder" not in said
    assert Collection("den").folders_for(None) == [str(folder)] and Collection("den").folders_for(kb.hash_of("full")) == []
