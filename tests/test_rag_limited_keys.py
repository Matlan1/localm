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

        def ask(self, who, method, path="", **body):
            return self.client.request(method, f"/api/rag/collections{path}", json=body or None,
                                       headers={"Authorization": f"Bearer {keys[who]}"})

        def upload(self, who, name, text, coll="kb"):
            """The status, or the lines of the job."""
            content = base64.b64encode(text.encode()).decode()
            r = self.ask(who, "POST", f"/{coll}/upload", embed=False,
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
            r = self.ask(who, "POST", f"/{coll}/query", query=word)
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
    assert "plan.md is there already. Yours was saved as plan (2).md." in said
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
        assert f"{name}.env was saved as {name} (" in text and "already" not in text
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
    assert kb.names("adds") == ["kb"] and kb.names("other") == [] and kb.docs("adds") == {}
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
    assert kb.hash_of("adds") not in kb.ask("owner", "GET", "/kb").text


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
    for scope in ("chat", "ragged", "admin"):
        with pytest.raises(ValueError, match="no variant"):
            host.mount_router(APIRouter(), scope)
