# SPDX-License-Identifier: AGPL-3.0-or-later
"""Who may use a Knowledge collection: every key, only the owner, or some keys."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from fastapi import APIRouter, Request
from fastapi.testclient import TestClient

from localm import auth
from localm.rag import Collection, NotThere, collection_names, set_access
from localm.rag import store
from localm.rag.store import only_keys, rag_dir

OWNER = "owner-key-who-may-use-0123456789"
RIGHTS = {"full": ["rag"], "adds": ["rag:add"], "finds": ["rag:search"]}


class Install:
    """A server of its own in *home*, with the owner and one key per right to Knowledge."""

    def __init__(self, home, monkeypatch):
        import localm.config as cfg
        home.mkdir()
        monkeypatch.setenv("LOCALM_HOME", str(home))
        monkeypatch.setattr(cfg, "HOME_DIR", home)
        monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
        monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
        monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
        monkeypatch.setenv("LOCALM_API_KEY", OWNER)
        from localm.inference.http_server import create_app
        from localm.plugins.engine import PluginManager
        from localm.plugins.gui.web import attach_gui
        app = create_app(None)
        app.state.plugin_manager = PluginManager(app, external_root=home / "none")
        app.state.plugin_manager.install("rag")

        async def switch(name):
            pass
        attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch, active_model=lambda: "")
        self.client, self.keys, self.ids = TestClient(app), {"owner": OWNER}, {}

    def key(self, name, scopes, **more):
        made = auth.create_key(name, scopes, **more)
        self.keys[name], self.ids[name] = made["key"], made["id"]
        return self

    def hash_of(self, who):
        return auth._hash_key(self.keys[who])

    def call(self, who, method, path, /, **body):
        return self.client.request(method, path, json=body or None, headers={"Authorization": f"Bearer {self.keys[who]}"})

    def ask(self, who, method, at="", /, **body):
        return self.call(who, method, f"/api/rag/collections{at}", **body)

    def upload(self, who, name, text, coll="kb"):
        """The lines of the job, which has to start."""
        r = self.ask(who, "POST", f"/{coll}/upload", embed=False, files=[
            {"filename": name, "content_b64": base64.b64encode(text.encode()).decode()}])
        assert r.status_code == 200, r.text
        return self.events(who, r.json()["job_id"])

    def events(self, who, job):
        said = self.client.get(f"/api/jobs/{job}/events", headers={"Authorization": f"Bearer {self.keys[who]}"}).text
        return [json.loads(line[5:]) for line in said.splitlines() if line.startswith("data:")]

    def access(self, who, *names, coll="kb"):
        """Let the owner choose; *who* "all", "owner" or "keys" with *names*."""
        r = self.ask("owner", "PUT", f"/{coll}/access", who=who, keys=[self.ids[n] for n in names])
        assert r.status_code == 200, r.text
        return r.json()["access"]

    def names(self, who):
        return [c["name"] for c in self.ask(who, "GET").json()["collections"]]

    def found(self, who, words, coll="kb"):
        r = self.ask(who, "POST", f"/{coll}/query", query=words)
        return len(r.json()["hits"]) if r.status_code == 200 else r.status_code


@pytest.fixture
def kb(tmp_path, monkeypatch):
    kb = Install(tmp_path / "home", monkeypatch)
    for name, scopes in RIGHTS.items():
        kb.key(name, scopes)
    assert kb.ask("owner", "POST", name="kb").status_code == 200
    kb.upload("owner", "a.md", "the owner writes marmalade")
    return kb


# --------------------------------------------------------------------------- #
#  A key without access, compared with an install without these collections      #
# --------------------------------------------------------------------------- #

def _routes() -> set:
    """Every route of the plugin, from every router it has."""
    from localm.plugins.builtin.rag import plug
    routers = [v for v in vars(plug).values() if isinstance(v, APIRouter)]
    assert len(routers) >= 3
    return {(m, r.path) for router in routers for r in router.routes for m in r.methods}


def _everything_a_key_can_ask(kb, shared) -> list:
    """What the key "it" is answered to calls of every route, with closed and own names."""
    said: list = []
    files = [{"filename": "x.md", "content_b64": base64.b64encode(b"my own pears").decode()}]
    bodies = {"/add": {"paths": [str(shared)], "embed": False}, "/upload": {"files": files, "embed": False},
              "/query": {"query": "marmalade pears", "k": 20}, "/remove-doc": {"path": "upload:x.md"},
              "/remove-gone": {"docs": ["upload:a.md", str(shared / "b.md")]}, "/access": {"who": "all", "keys": []},
              "/repair": {"embed": False}}

    def step(method, route, name=""):
        r = kb.call("it", method, route.replace("{name}", name), **BODIES.get(route, bodies.get(route.partition("{name}")[2], {})))
        answer = r.json()
        if isinstance(answer, dict) and "job_id" in answer:
            answer = kb.events("it", answer["job_id"])
        said.append((method, route, name, r.status_code, _without_times(answer)))

    BODIES = {"/api/rag/collections": {"name": "mine"}, "/api/rag/extract": {"filename": "a.md", "content_b64": files[0]["content_b64"]},
              "/api/rag/embedding": {"model": "bge-small-en-v1.5"}}
    routes = sorted(_routes(), key=lambda r: (r[0] == "DELETE", r[1], r[0]))
    for _round in range(2):
        for method, route in routes:
            for name in ("only me", "others", "nowhere", "mine") if "{name}" in route else ("",):
                step(method, route, name)
    step("GET", "/api/rag/collections")
    return said


def _without_times(answer):
    if isinstance(answer, dict):
        return {k: "when" if k in ("created", "ts", "time", "at", "started", "finished") else _without_times(v)
                for k, v in answer.items() if k not in ("job_id", "id")}
    if isinstance(answer, list):
        return [_without_times(v) for v in answer]
    return re.sub(r"\d+(\.\d+)? ?m?s\b", "N s", answer) if isinstance(answer, str) else answer


@pytest.mark.parametrize("roots", [False, True], ids=["no folders", "own folders"])
@pytest.mark.parametrize("right", RIGHTS)
def test_every_route_answers_a_key_without_access_as_if_there_were_nothing(tmp_path, monkeypatch, right, roots):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "b.md").write_text("bicycles for two", encoding="utf-8")
    own = {"rag_roots": [str(shared)]} if roots else {}
    beside = Install(tmp_path / "beside", monkeypatch).key("it", RIGHTS[right], **own).key("other", ["rag"])
    for name in ("only me", "others"):
        beside.ask("owner", "POST", name=name)
        beside.upload("owner", "a.md", "the owner writes marmalade", name)
        Collection(name).add_paths([shared])
        Collection(name).reembed(embed_fn=lambda texts: [[1.0, 0.0, 0.0]] * len(texts))
    if right == "finds":
        beside.ask("owner", "POST", name="mine")
        beside.upload("owner", "x.md", "pears", "mine")
    beside.access("owner", coll="only me")
    beside.access("keys", "other", coll="others")
    one = _everything_a_key_can_ask(beside, shared)
    assert {"only me", "others"} <= set(beside.names("owner")) and beside.found("owner", "marmalade", "only me") == 1
    alone = Install(tmp_path / "alone", monkeypatch).key("it", RIGHTS[right], **own).key("other", ["rag"])
    if right == "finds":
        alone.ask("owner", "POST", name="mine")
        alone.upload("owner", "x.md", "pears", "mine")
    two = _everything_a_key_can_ask(alone, shared)
    assert len(one) == len(two) > 80 and {(m, r) for m, r, *_ in one} == _routes()
    told = [(a, b) for a, b in zip(one, two, strict=True) if a != b]
    assert not told, f"{len(told)} differ, first: {told[0]}"
    assert len({r for _m, r, _n, status, _a in two if status == 200}) >= (5 if right == "finds" else 8)


# --------------------------------------------------------------------------- #
#  The choice                                                                   #
# --------------------------------------------------------------------------- #

def test_only_the_ticked_keys_use_it_and_what_their_right_says(kb):
    assert kb.found("adds", "marmalade") == kb.found("full", "marmalade") == 1
    said = kb.access("keys", "adds")
    assert said["who"] == "keys" and {k["name"]: k["may"] for k in said["keys"]} == {"full": False, "adds": True, "finds": False}
    assert [kb.found(who, "marmalade") for who in ("owner", "adds", "full", "finds")] == [1, 1, 404, 404]
    kb.upload("adds", "mine.md", "pears")
    assert kb.ask("adds", "POST", "/kb/remove-doc", path="upload:a.md").status_code == 403
    assert kb.access("owner")["who"] == "owner" and kb.names("adds") == [] and kb.names("owner") == ["kb"]
    assert kb.access("all")["who"] == "all" and [kb.names(w) for w in RIGHTS] == [["kb"]] * 3
    assert Collection("kb").dir == rag_dir() / "kb" and only_keys("kb") is None


def test_the_list_and_the_details_tell_only_the_owner(kb):
    kb.access("keys", "adds")
    assert kb.ask("owner", "GET").json()["collections"][0]["access"]["who"] == "keys"
    assert kb.ask("owner", "GET", "/kb").json()["access"]["who"] == "keys"
    for body in (kb.ask("adds", "GET").text, kb.ask("adds", "GET", "/kb").text,
                 kb.ask("owner", "GET").text, kb.ask("owner", "GET", "/kb").text):
        assert "only_keys" not in body and kb.hash_of("adds") not in body
    assert "access" not in kb.ask("adds", "GET").json()["collections"][0] and "access" not in kb.ask("adds", "GET", "/kb").json()


def test_no_key_no_question_and_closed_stays_closed(kb):
    kb.access("owner")
    for name in RIGHTS:
        assert auth.revoke_key(kb.ids[name])
    assert kb.ask("owner", "GET", "/kb").json().get("access") is None
    kb.key("later", ["rag"])
    assert kb.names("later") == [] and kb.ask("owner", "GET", "/kb").json()["access"]["who"] == "owner"


def test_removed_new_and_admin_keys(kb):
    kb.key("boss", ["admin"], allow_privileged=True)
    said = kb.access("keys", "adds")
    assert "boss" not in {k["name"] for k in said["keys"]} and kb.found("boss", "marmalade") == 1
    auth.revoke_key(kb.ids["adds"])
    assert kb.ask("owner", "GET", "/kb").json()["access"]["who"] == "owner"
    assert kb.key("new", ["rag"]).found("new", "marmalade") == 404
    kb.access("keys", "finds")
    auth.change_key(kb.ids["finds"], scopes=["chat"])
    told = kb.ask("owner", "GET", "/kb").json()["access"]
    assert told["who"] == "keys" and {"id": kb.ids["finds"], "name": "finds", "may": True} in told["keys"], "still ticked"
    assert kb.ask("boss", "PUT", "/kb/access", who="all").status_code == 200 and kb.found("new", "marmalade") == 1


def test_only_the_owner_sets_it_and_only_with_keys_there_are(kb):
    for who in RIGHTS:
        assert kb.ask(who, "PUT", "/kb/access", who="owner").status_code == 403
    assert kb.ask("owner", "PUT", "/kb/access", who="keys", keys=["no such id"]).status_code == 400
    assert kb.ask("owner", "PUT", "/nowhere/access", who="owner").status_code == 404
    assert kb.names("finds") == ["kb"]


def test_a_name_that_is_taken(kb):
    kb.access("owner")
    for who in ("full", "adds"):
        r = kb.ask(who, "POST", name="kb")
        assert (r.status_code, r.json()["detail"]) == (409, "This name is not available.")
    assert "opened" not in Collection("kb")._meta


def test_a_name_that_is_taken_waits_for_nothing(kb, monkeypatch):
    monkeypatch.setenv("LOCALM_RAG_LOCK_WAIT", "2")
    kb.access("owner")
    with Collection("kb", load=False)._write_lock("an index"):
        r = kb.ask("full", "POST", name="kb")
    assert (r.status_code, r.json()["detail"]) == (409, "This name is not available.")


def test_a_ticked_key_gets_its_name_when_only_files_it_is_not_shown_are_in_it(kb):
    kb.ask("owner", "POST", name="proj")
    kb.upload("owner", "prod.env", "API_TOKEN=standin", "proj")
    kb.access("keys", "full", coll="proj")
    assert "proj" not in kb.names("full")
    assert kb.ask("full", "POST", name="proj").status_code == 200 and "proj" in kb.names("full")
    assert kb.ask("adds", "POST", name="proj").status_code == 409


def test_a_delete_that_waits_while_the_owner_closes_deletes_nothing(kb):
    waiting = threading.Thread(target=lambda: said.append(kb.ask("full", "DELETE", "/kb").status_code))
    said: list = []
    with Collection("kb", load=False)._write_lock("an index"), store._collection_lock("kb"):
        waiting.start()
        time.sleep(1)
        assert kb.access("owner")["who"] == "owner", "the owner waits for nobody"
    waiting.join(60)
    assert said == [404] and kb.found("owner", "marmalade") == 1


def test_the_last_choice_holds(kb):
    with Collection("kb", load=False)._write_lock("an index"):
        kb.access("owner")
        kb.access("keys", "adds")
        assert [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404]
        assert (rag_dir() / "kb").is_dir()
    assert _seen_by_0_3_7() == [] and [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404]


def test_a_new_one_after_a_delete_is_open(kb):
    kb.access("owner")
    assert kb.ask("owner", "DELETE", "/kb").status_code == 200 and not list(rag_dir().glob("*.keys"))
    assert kb.ask("full", "POST", name="kb").status_code == 200 and kb.names("finds") == ["kb"]


def test_a_delete_that_fails_leaves_it_closed(kb, monkeypatch):
    def refused(*a, **k):
        raise PermissionError(13, "in use")
    with monkeypatch.context() as m:
        m.setattr(store.os, "rename", refused)
        m.setattr("shutil.rmtree", refused)
        kb.access("keys", "adds")
        with pytest.raises(PermissionError):
            store.delete_collection("kb")
        assert (rag_dir() / "kb").is_dir() and [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404]
    assert [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404]


def test_a_list_without_a_collection_is_gone_with_the_next_look(kb):
    kb.access("owner")
    left = (rag_dir() / "kb.keys").read_text(encoding="utf-8")
    assert kb.ask("owner", "DELETE", "/kb").status_code == 200
    (rag_dir() / "kb.keys").write_text(left, encoding="utf-8")
    assert kb.names("full") == [] and not (rag_dir() / "kb.keys").exists()
    (rag_dir() / "kb.keys").write_text(left, encoding="utf-8")
    assert kb.ask("owner", "POST", name="kb").status_code == 200 and only_keys("kb") is None


def test_a_create_that_waits_while_the_owner_closes_gets_nothing(kb):
    kb.access("owner")
    kb.ask("owner", "POST", name="mine")
    kb.upload("owner", "id_rsa", "secret pears", "mine")
    waiting = threading.Thread(target=lambda: said.append(kb.ask("full", "POST", name="mine")))
    said: list = []
    with Collection("mine", load=False)._write_lock("an index"), store._collection_lock("mine"):
        waiting.start()
        time.sleep(1)
        assert not said, "it waits"
        kb.access("owner", coll="mine")
    waiting.join(60)
    assert said[0].status_code == 409 and said[0].json()["detail"] == "This name is not available."
    assert "opened" not in Collection("mine", cache=False)._meta


def test_the_choice_is_told_as_made_when_only_the_move_fails(kb, monkeypatch):
    def full(*a, **k):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(store, "collection_write_lock", full)
        assert kb.access("owner")["who"] == "owner" and kb.names("owner") == ["kb"] and kb.names("full") == []


def test_a_list_read_while_it_moves_has_it_once_and_with_its_name(kb, monkeypatch):
    real, moves = store._lies_closed, []

    def meanwhile(name, base):
        if moves:
            set_access("kb", moves.pop())
        return real(name, base)
    for keys, there in (([], True), (None, False)):
        moves.append(keys)
        with monkeypatch.context() as m:
            m.setattr(store, "_lies_closed", meanwhile)
            assert collection_names() == ["kb"]
        assert real("kb", None) is there
    for keys in (None, []):
        set_access("kb", keys)
        assert store._name_apart("kb", rag_dir()) is None and collection_names() == ["kb"], "one alone keeps its name"


@pytest.mark.skipif(sys.platform != "win32", reason="elsewhere KB and kb are two collections")
def test_in_other_letters_it_keeps_its_name(kb):
    kb.access("owner", coll="KB")
    assert collection_names() == ["kb"] and [p.name for p in rag_dir().glob("*.keys")] == ["kb.keys"]
    assert [p.name for p in (rag_dir() / "closed.d").iterdir()] == ["kb"] and kb.names("full") == []


# --------------------------------------------------------------------------- #
#  Where it lies                                                                #
# --------------------------------------------------------------------------- #

def _seen_by_0_3_7():
    """What ``collection_names`` of 0.3.7 lists."""
    return sorted(p.name for p in rag_dir().iterdir() if p.is_dir() and (p / "meta.json").is_file())


def test_an_older_version_does_not_see_it_and_a_second_one_of_that_name_gets_another(kb):
    kb.access("owner")
    assert _seen_by_0_3_7() == [] and collection_names() == ["kb"]
    old = rag_dir() / "kb"
    old.mkdir()
    (old / "meta.json").write_text(json.dumps({"name": "kb", "docs": {}}), encoding="utf-8")
    assert kb.names("owner") == ["kb", "kb (2)"] and kb.names("full") == ["kb (2)"]
    assert kb.found("owner", "marmalade") == 1
    other = rag_dir() / "KB"
    other.mkdir()
    (other / "meta.json").write_text(json.dumps({"name": "KB", "docs": {}}), encoding="utf-8")
    same = (rag_dir() / "kb").exists()
    assert kb.names("owner") == sorted(["KB (3)" if same else "KB", "kb", "kb (2)"])


@pytest.mark.parametrize("damage", ["no json", "7", "{}", "[{}]", "", "[" * 100000, None])
def test_with_a_damaged_list_it_is_only_for_the_owner(kb, damage):
    kb.access("keys", "adds")
    listed = rag_dir() / "kb.keys"
    listed.unlink() if damage is None else listed.write_text(damage, encoding="utf-8")
    for who in RIGHTS:
        assert kb.names(who) == [] and kb.found(who, "marmalade") == 404
        assert kb.ask(who, "GET", "/kb").status_code == kb.ask(who, "GET", "/kb/gone").status_code == 404
    assert kb.names("owner") == ["kb"] and kb.found("owner", "marmalade") == 1


@pytest.mark.parametrize("damage", ["no json", "[]", '{"docs": 7}', None])
def test_with_a_damaged_meta_the_list_still_holds(kb, damage):
    kb.access("keys", "adds")
    meta = rag_dir() / "closed.d" / "kb" / "meta.json"
    meta.unlink() if damage is None else meta.write_text(damage, encoding="utf-8")
    for who in ("full", "finds"):
        assert kb.ask(who, "GET", "/kb").status_code == kb.found(who, "marmalade") == kb.ask(who, "GET", "/kb/gone").status_code == 404
        assert kb.names(who) == []
    assert kb.ask("full", "POST", name="kb").status_code == 409 and not (rag_dir() / "kb").exists()


def test_while_the_folder_cannot_be_moved_the_choice_holds_all_the_same(kb, monkeypatch):
    def refused(src, dst):
        raise PermissionError(13, "in use")
    with monkeypatch.context() as m:
        m.setattr(store.os, "rename", refused)
        assert kb.access("keys", "adds")["who"] == "keys" and (rag_dir() / "kb").is_dir()
        assert [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404] and kb.names("full") == []
    assert kb.names("owner") == ["kb"] and _seen_by_0_3_7() == [], "moved as soon as it can be"
    with monkeypatch.context() as m:
        m.setattr(store.os, "rename", refused)
        assert kb.access("all")["who"] == "all" and kb.found("finds", "marmalade") == 1
    assert kb.names("owner") == ["kb"] == _seen_by_0_3_7()


def test_a_choice_that_cannot_be_saved_changes_nothing(kb, monkeypatch):
    kb.access("keys", "adds")

    def full(path, text):
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(store, "_storekit_atomic_write", full)
        r = kb.ask("owner", "PUT", "/kb/access", who="all")
        assert r.status_code == 409 and "Nothing was changed" in r.json()["detail"]
    assert [kb.found(who, "marmalade") for who in RIGHTS] == [404, 1, 404]
    assert kb.ask("owner", "GET", "/kb").json()["access"]["who"] == "keys"


def test_a_name_no_collection_can_have_gets_the_same_answer_beside_a_closed_one(kb):
    kb.access("owner")
    for at in ("", "/gone"):
        for end in ("%20", ".", "%20%20"):
            assert kb.ask("full", "GET", f"/kb{end}{at}").status_code == kb.ask("full", "GET", f"/nothing{end}{at}").status_code


def test_a_folder_that_is_a_link_keeps_its_name(kb, tmp_path):
    target = tmp_path / "a.b"
    Collection("notes~2").create()
    os.rename(rag_dir() / "notes~2", target)
    try:
        os.symlink(target, rag_dir() / "notes~2", target_is_directory=True)
    except OSError:
        pytest.skip("no right to make links here")
    assert Collection("notes~2").name == "notes~2" and "notes~2" in kb.names("owner")


def test_nothing_is_loaded_for_a_key_without_access(kb, monkeypatch):
    kb.access("owner")
    loaded = []
    monkeypatch.setattr(Collection, "_load", lambda self, **k: loaded.append(self.name))
    for method, at, body in (("GET", "", {}), ("GET", "/gone", {}), ("POST", "/query", {"query": "x"}), ("POST", "/reembed", {}),
                             ("POST", "/repair", {"embed": False}), ("POST", "/remove-doc", {"path": "x"}), ("POST", "/remove-gone", {"docs": []}), ("DELETE", "", {})):
        assert kb.ask("full", method, "/kb" + at, **body).status_code == 404, at
    assert loaded == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows gives folders a second, short name")
def test_the_short_name_windows_gives_a_folder_is_no_way_around(kb):
    import ctypes

    def short(folder):
        room = ctypes.create_unicode_buffer(600)
        ctypes.windll.kernel32.GetShortPathNameW(str(folder), room, 600)
        return Path(room.value).name
    kb.ask("owner", "POST", name="holiday photos")
    kb.upload("owner", "a.txt", "marmalade", "holiday photos")
    alias = short(rag_dir() / "holiday photos")
    if "~" not in alias:
        pytest.skip("this drive gives no short names")
    assert Collection(alias).name == "holiday photos" and kb.found("full", "marmalade", alias) == 1
    kb.access("owner", coll="holiday photos")
    assert short(rag_dir() / "closed.d").lower() == "closed.d", "no second name a collection could have"
    assert kb.found("full", "marmalade", alias) == 404 and kb.ask("full", "POST", name=alias).status_code == 409


# --------------------------------------------------------------------------- #
#  A key in use                                                                 #
# --------------------------------------------------------------------------- #

class _Elsewhere:
    """``set_access(name, [])`` in a process of its own, with what the test uses of a thread."""

    ident = None

    def start(self):
        self.ident = 1
        self.run = subprocess.run([sys.executable, "-c", "from localm.rag import set_access; set_access('kb', [])"],
                                  cwd=Path(store.__file__).parents[2], check=True, timeout=90)

    def join(self, seconds):
        assert self.run.returncode == 0


@pytest.mark.parametrize("elsewhere", [False, True], ids=["in the server", "in the terminal"])
def test_a_run_of_a_key_ends_when_it_is_closed_to_it(kb, elsewhere):
    from localm.jobmanager import JobCancelled
    from localm.plugins.builtin.rag.plug import _job_progress
    coll = Collection("kb", load=False)
    coll.for_key = kb.hash_of("adds")
    job = SimpleNamespace(stopped=False, push=lambda e: None, progress=lambda **k: None)
    job.cancel = lambda: setattr(job, "stopped", True)
    job.raise_if_cancelled = lambda: (_ for _ in ()).throw(JobCancelled()) if job.stopped else None
    told = _job_progress(job, coll)
    closing = _Elsewhere() if elsewhere else threading.Thread(target=set_access, args=("kb", []))

    def progress(*args, **more):
        told(*args, **more)
        if not closing.ident:
            closing.start()
            closing.join(60)
            assert kb.found("adds", "marmalade") == 404, "not there from the moment on in which the choice was made"
            assert kb.ask("adds", "GET", "/kb").status_code == 404 and kb.names("adds") == []
    with pytest.raises(JobCancelled):
        coll.add_uploads([{"filename": f"{n}.md", "data": b"pears %d" % n} for n in range(3)],
                         owner=False, sender=coll.for_key, limited=True, on_progress=progress)
    assert list(Collection("kb")._meta["docs"]) == ["upload:a.md"] and kb.found("adds", "marmalade") == 404
    assert _seen_by_0_3_7() == [], "the run that held the folder has moved it"


def test_who_waited_for_the_lock_writes_nothing_to_the_old_place(kb):
    waiting = Collection("kb", load=False)
    waiting.for_key = kb.hash_of("adds")
    kb.access("owner")
    for write in (lambda: waiting.add_uploads([{"filename": "b.md", "data": b"pears"}], owner=False, sender=waiting.for_key),
                  lambda: waiting.remove_doc("upload:a.md", sender=waiting.for_key),
                  lambda: waiting.reembed(embed_fn=lambda t: [[1.0]] * len(t))):
        with pytest.raises(NotThere):
            write()
    assert not (rag_dir() / "kb").exists()
    owners = Collection("kb", load=False)
    kb.access("all")
    owners.add_uploads([{"filename": "b.md", "data": b"pears"}])
    assert kb.found("finds", "pears") == 1 and not (rag_dir() / "closed.d" / "kb").exists()


def test_a_scheduled_job_of_a_key_without_access(kb):
    from localm.plugins.builtin.jobs.runner import JobError, _run_rag
    from localm.plugins.builtin.jobs.store import Job
    job = Job(name="sync", task_kind="rag", prompt="", collection="kb", owner=kb.hash_of("full"))
    assert "nothing to re-sync" not in _run_rag(job)
    kb.access("keys", "adds")
    with pytest.raises(JobError, match="There is no collection 'kb'"):
        _run_rag(job)


def test_making_a_job_on_it_tells_nothing(kb, tmp_path):
    from fastapi import HTTPException

    from localm.plugins.builtin.jobs.plug import _check_rag_job_confinement
    outside, inside = tmp_path / "outside", tmp_path / "inside"
    for folder in (outside, inside):
        folder.mkdir()
    (outside / "x.md").write_text("tandems", encoding="utf-8")
    Collection("kb").add_paths([outside])
    kb.key("jobs", ["rag", "jobs"], rag_roots=[str(inside)])
    asked = Request({"type": "http", "method": "POST", "path": "/api/jobs", "query_string": b"", "app": kb.client.app,
                     "headers": [(b"authorization", f"Bearer {kb.keys['jobs']}".encode())], "client": ("127.0.0.1", 1)})
    with pytest.raises(HTTPException):
        _check_rag_job_confinement("rag", "kb", asked)
    kb.access("owner")
    assert _check_rag_job_confinement("rag", "kb", asked) is _check_rag_job_confinement("rag", "nowhere", asked) is None


# --------------------------------------------------------------------------- #
#  Coder and terminal                                                           #
# --------------------------------------------------------------------------- #

def _tools(key):
    from localm.plugins.coder.tools.rag import tool_rag_list_collections, tool_rag_search
    return tool_rag_list_collections(Path("."), _key=key).output, tool_rag_search(Path("."), "kb", "marmalade", _key=key).output


def test_the_coders_tools_ask_the_key(kb):
    kb.key("none", ["coder:full", "chat"], allow_privileged=True)
    before = _tools(None)
    assert "marmalade" in before[1] and _tools(kb.hash_of("full"))[1] == before[1]
    kb.access("keys", "adds")
    assert _tools(None) == before and "marmalade" in _tools(kb.hash_of("adds"))[1]
    from localm.plugins.coder.tools.rag import tool_rag_search
    if (rag_dir() / "closed.d" / "KB").exists():
        assert "marmalade" in tool_rag_search(Path("."), "KB", "marmalade", _key=kb.hash_of("adds")).output
    for who in ("full", "none"):
        listed, found = _tools(kb.hash_of(who))
        assert "No RAG collections" in listed and "No RAG collection named 'kb'. No collections" in found, who


def test_the_model_names_no_key(kb, tmp_path):
    from localm.plugins.coder.parser import ToolCall
    from tests.plugins.coder.test_rag_tools import _agent
    kb.access("owner")
    agent = _agent(tmp_path, auto_approve=True)
    call = lambda run: run._execute_tool_body(ToolCall("rag_list_collections", {"_key": None}, "", 0, 0), False).output  # noqa: E731
    assert "kb" in call(agent)
    agent.knowledge_key = kb.hash_of("full")
    assert "No RAG collections" in call(agent) and "No RAG collections" in call(_agent(tmp_path, auto_approve=True, parent=agent))


def test_the_terminal(kb):
    from localm.cli.rag import rag_group

    def run(*args):
        r = CliRunner().invoke(rag_group, args)
        return r.exit_code, " ".join(r.output.split())
    assert run("access", "kb") == (0, "kb: every key with Knowledge")
    assert run("access", "kb", "--key", "adds", "--key", "finds")[1].startswith("kb: only you, key '")
    assert kb.names("finds") == ["kb"] and kb.names("full") == [] and "only you, key" in run("list")[1]
    assert run("access", "kb", "--only-me") == (0, "kb: only you") and kb.names("finds") == []
    assert "marmalade" in run("query", "kb", "marmalade")[1]
    assert run("access", "kb", "--everyone")[0] == 0 and kb.names("full") == ["kb"]
    assert run("access", "kb", "--key", "nobody")[0] == run("access", "kb", "--everyone", "--only-me")[0] == 2
    assert run("access", "nowhere", "--only-me")[0] == 1
    second = auth.create_key("adds", ["rag"])
    code, said = run("access", "kb", "--key", "adds")
    assert code == 2 and "2 keys are called 'adds'" in said and second["id"] in said
    assert run("access", "kb", "--key", second["id"])[0] == 0 and kb.names("adds") == []
