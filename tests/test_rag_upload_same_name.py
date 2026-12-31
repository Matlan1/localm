# SPDX-License-Identifier: AGPL-3.0-or-later
"""An upload replaces the text of a document with its name only when that was asked for;
else both stay."""

from __future__ import annotations

import base64
import json
import threading

import pytest
from fastapi.testclient import TestClient

from localm import auth
from localm.rag.store import Collection

OWNER = "owner-key-same-name-0123456789"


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
    keys = {"owner": OWNER, "full": auth.create_key("full", ["rag"])["key"],
            "adds": auth.create_key("adds", ["rag:add"])["key"]}

    class Kb:
        client = TestClient(app)

        def send(self, who, *files, **body):
            """The answer of the upload of (name, text) *files*, with the lines of its job
            in ``lines`` when one ran."""
            r = self.client.post("/api/rag/collections/kb/upload", headers=self.header(who), json={
                "embed": False, **body, "files": [
                    {"filename": n, "content_b64": base64.b64encode(t.encode()).decode()} for n, t in files]})
            out = {"code": r.status_code, **r.json()}
            if "job_id" in out:
                out["lines"] = self.client.get(f"/api/jobs/{out['job_id']}/events", headers=self.header(who)).text
            return out

        header = staticmethod(lambda who: {"Authorization": f"Bearer {keys[who]}"})

        @staticmethod
        def texts():
            """{document: its text} of the collection."""
            return {c["source"].removeprefix("upload:"): c["text"] for c in Collection("kb")._chunks}

    kb = Kb()
    assert kb.client.post("/api/rag/collections", json={"name": "kb"}, headers=kb.header("owner")).status_code == 200
    assert kb.send("owner", ("note.txt", "zebras"))["code"] == 200
    return kb


@pytest.mark.parametrize("who", ["owner", "full"])
def test_another_text_under_the_name_is_asked_about_and_nothing_changes(kb, who):
    asked = kb.send(who, ("note.txt", "lions"), ("new.txt", "bears"))
    assert (asked["code"], asked["needs_confirm"], asked["reason"], asked["names"]) == (
        409, True, "same_name", ["note.txt"])
    assert '"same_name": "replace"' in asked["detail"] and '"keep"' in asked["detail"]
    assert kb.texts() == {"note.txt": "zebras"}


@pytest.mark.parametrize("who", ["owner", "full"])
def test_replace_and_keep_do_what_they_say(kb, who):
    kept = kb.send(who, ("note.txt", "lions"), same_name="keep")
    assert '"name": "note.txt", "saved": "note (2).txt", "taken": true' in kept["lines"]
    assert kb.texts() == {"note.txt": "zebras", "note (2).txt": "lions"}
    assert kb.send("owner", ("note.txt", "bears"), same_name="replace")["code"] == 200
    assert kb.texts() == {"note.txt": "bears", "note (2).txt": "lions"}


def test_the_same_text_is_never_asked_about(kb):
    assert "1 unchanged" in kb.send("owner", ("note.txt", "zebras"))["lines"]
    kb.send("owner", ("note.txt", "lions"), same_name="keep")
    assert "1 unchanged" in kb.send("owner", ("note.txt", "lions"))["lines"], "the text of note (2).txt"
    assert kb.texts() == {"note.txt": "zebras", "note (2).txt": "lions"}


def test_two_files_of_one_name_in_one_upload_both_go_in(kb):
    for same_name in (None, "replace"):
        kb.send("owner", ("readme.md", "one"), ("readme.md", "two"), same_name=same_name)
        assert {kb.texts()["readme.md"], kb.texts()["readme (2).md"]} == {"one", "two"}


def test_a_text_that_changed_since_the_question_is_asked_about_again(kb):
    seen = kb.send("owner", ("note.txt", "lions"))["seen"]
    kb.send("full", ("note.txt", "tigers"), same_name="replace")
    again = kb.send("owner", ("note.txt", "lions"), same_name="replace", seen=seen)
    assert again["code"] == 409 and again["seen"] != seen
    assert kb.texts() == {"note.txt": "tigers"}
    assert kb.send("owner", ("note.txt", "lions"), same_name="replace", seen=again["seen"])["code"] == 200
    assert kb.texts() == {"note.txt": "lions"}


def test_a_text_that_changes_before_the_upload_is_written_stays(kb):
    coll = Collection("kb")
    upload = {"filename": "note.txt", "data": b"lions"}
    seen = coll.upload_conflicts([upload])
    Collection("kb").add_uploads([{"filename": "note.txt", "data": b"tigers"}])
    result = Collection("kb").add_uploads([upload], may_replace=seen)
    assert result["saved_as"] == [{"name": "note.txt", "saved": "note (2).txt", "taken": True}]
    assert kb.texts() == {"note.txt": "tigers", "note (2).txt": "lions"}


def test_two_that_replace_at_once_lose_neither_new_text(kb):
    uploads = [[{"filename": "note.txt", "data": word}] for word in (b"lions", b"tigers")]
    seen = [Collection("kb").upload_conflicts(up) for up in uploads]
    threads = [threading.Thread(target=lambda u=u, s=s: Collection("kb").add_uploads(u, may_replace=s))
               for u, s in zip(uploads, seen, strict=True)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert set(kb.texts().values()) == {"lions", "tigers"}


def test_a_key_that_may_only_add_is_asked_about_its_own_upload_only(kb):
    first = kb.send("adds", ("note.txt", "bikes"))
    assert first["code"] == 200 and kb.texts()["note (2).txt"] == "bikes"
    asked = kb.send("adds", ("note.txt", "trikes"))
    assert (asked["code"], asked["names"]) == (409, ["note (2).txt"])
    kb.send("adds", ("note.txt", "trikes"), same_name="keep")
    assert kb.texts() == {"note.txt": "zebras", "note (2).txt": "bikes", "note (3).txt": "trikes"}


def test_after_keep_both_the_question_is_about_the_document_of_that_name(kb):
    kb.send("full", ("plan.txt", "first"))
    kb.send("full", ("plan.txt", "second"), same_name="keep")
    asked = kb.send("full", ("plan.txt", "third"))
    assert (asked["code"], asked["names"]) == (409, ["plan.txt"])
    for text in ("first", "second"):
        assert kb.send("full", ("plan.txt", text))["code"] == 200
    kb.send("full", ("plan.txt", "third"), same_name="replace", seen=asked["seen"])
    assert kb.texts() == {"note.txt": "zebras", "plan.txt": "third", "plan (2).txt": "second"}


def test_the_text_that_is_there_already_is_not_asked_about(kb):
    assert kb.send("full", ("note.txt", "lions"), same_name="keep")["code"] == 200
    assert kb.send("full", ("note.txt", "zebras"))["code"] == 200
    assert kb.texts() == {"note.txt": "zebras", "note (2).txt": "lions"}


def test_an_archive_kept_beside_is_told_with_the_name_it_was_sent_under(kb):
    import io
    import zipfile

    def pack(text):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("a.md", text)
            z.writestr("server.pem", "standin " + text)
        return base64.b64encode(out.getvalue()).decode()

    for text, how in (("one", {}), ("two", {"same_name": "keep"})):
        r = kb.client.post("/api/rag/collections/kb/upload", headers=kb.header("owner"), json={
            "embed": False, "files": [{"filename": "x.zip", "content_b64": pack(text)}], **how})
        assert r.status_code == 200
        kb.client.get(f"/api/jobs/{r.json()['job_id']}/events", headers=kb.header("owner"))
    keys = kb.client.get("/api/rag/collections/kb", headers=kb.header("owner")).json()["left_out"]["keys"]
    assert [(k["path"], k.get("sent_as")) for k in keys] == [
        ("upload:x (2).zip", "x.zip"), ("upload:x.zip", None)]


@pytest.fixture
def two(kb):
    """x.zip and x (2).zip, each with its own text and a file with credentials that was left out."""
    import io
    import zipfile

    class Two:
        names = {"first": "x.zip", "second": "x (2).zip"}

        def pack(self, text):
            out = io.BytesIO()
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("a.md", "text " + text)
                z.writestr("server.pem", "standin " + text)
            return base64.b64encode(out.getvalue()).decode()

        def __init__(self):
            self.files = {name: self.pack(name) for name in self.names}

        def send(self, content, who="owner", **body):
            r = kb.client.post("/api/rag/collections/kb/upload", headers=kb.header(who), json={
                "embed": False, "files": [{"filename": "x.zip", "content_b64": content}], **body})
            if r.status_code == 200:
                self.said = kb.client.get(f"/api/jobs/{r.json()['job_id']}/events", headers=kb.header(who)).text
            return r.status_code, r.json()

        def add(self, content, meant, **body):
            """"Add" beside the document *meant*, with the file *content* picked for it."""
            return self.send(content, key_files=True, into=f"upload:{meant}", **body)

        def left(self):
            detail = kb.client.get("/api/rag/collections/kb", headers=kb.header("owner")).json()
            return sorted(k["path"].removeprefix("upload:") for k in detail["left_out"]["keys"])

        def text(self, name):
            return " ".join(c["text"] for c in Collection("kb")._chunks if c["source"] == f"upload:{name}")
    two = Two()
    assert two.send(two.files["first"])[0] == two.send(two.files["second"], same_name="keep")[0] == 200
    assert two.left() == sorted(two.names.values())
    return two


@pytest.mark.parametrize("which", ["first", "second"])
def test_the_credentials_of_an_archive_go_to_the_document_they_were_asked_for(two, which):
    name, other = two.names[which], two.names["second" if which == "first" else "first"]
    assert two.add(two.files[which], name)[0] == 200
    assert two.left() == [other] and f"standin {which}" in two.text(name) and "standin" not in two.text(other)


def test_an_upload_tells_which_file_the_left_out_ones_came_from(two):
    two.send(two.pack("third"), same_name="keep")
    said = [json.loads(line[5:]) for line in two.said.splitlines() if line.startswith("data:")]
    assert [e["keys"] for e in said if e["type"] == "left_out"] == [
        [{"path": "upload:x (3).zip", "members": ["server.pem"], "sent_as": "x.zip"}]]


@pytest.mark.parametrize("which", ["first", "second"])
def test_the_file_of_the_other_document_is_refused_and_nothing_changes(two, which):
    before = {n: two.text(n) for n in two.names.values()}
    code, said = two.add(two.files["second" if which == "first" else "first"], two.names[which])
    assert (code, said["reason"]) == (409, "other_document") and f'"{two.names[which]}"' in said["detail"]
    assert {n: two.text(n) for n in two.names.values()} == before and two.left() == sorted(two.names.values())


def test_a_file_that_changed_since_is_asked_about_for_the_document_that_was_meant(two):
    changed = two.pack("second, changed")
    code, asked = two.add(changed, "x (2).zip")
    assert (code, asked["reason"], asked["names"]) == (409, "same_name", ["x (2).zip"])
    assert two.add(changed, "x (2).zip", same_name="replace", seen=asked["seen"])[0] == 200
    assert "standin second, changed" in two.text("x (2).zip") and two.text("x.zip") == "[file: a.md]\ntext first"
    assert two.left() == ["x.zip"]
    again = two.pack("third")
    assert two.add(again, "x (2).zip", same_name="keep")[0] == 200
    assert "standin third" in two.text("x (3).zip") and "standin second, changed" in two.text("x (2).zip")


def test_a_document_that_is_gone_or_no_name_leaves_it_to_the_name_of_the_file(two, kb):
    assert kb.client.post("/api/rag/collections/kb/remove-doc", json={"path": "upload:x (2).zip"}, headers=kb.header("owner")).status_code == 200
    assert two.add(two.pack("new"), "x (2).zip")[1]["names"] == ["x.zip"]


def test_only_the_owner_says_what_a_file_is_meant_for_and_for_one_file(two, kb):
    for who in ("full", "adds"):
        assert two.send(two.files["first"], who=who, into="upload:x.zip")[0] == 403
    assert two.send(two.files["first"], into="C:\\docs\\x.zip")[0] == 400
    assert kb.send("owner", ("a.txt", "1"), ("b.txt", "2"), into="upload:x.zip")["code"] == 400


def test_a_name_the_key_is_not_shown_is_not_in_the_question(kb):
    kb.send("owner", ("prod.env", "API_TOKEN=standin"))
    answer = kb.send("full", ("prod.env", "API_TOKEN=another"))
    assert answer["code"] == 200
    assert kb.texts()["prod.env"] == "API_TOKEN=standin"


@pytest.mark.parametrize("name", [".env", "id_rsa", "passwords.txt"])
def test_a_key_file_kept_beside_stays_the_owner_s_alone(kb, name):
    kb.send("owner", (name, "secret standin one"))
    kb.send("owner", (name, "secret standin two"), same_name="keep")
    assert len([t for t in kb.texts().values() if t.startswith("secret standin")]) == 2
    hits = kb.client.post("/api/rag/collections/kb/query", headers=kb.header("full"),
                          json={"query": "secret standin", "k": 9}).json()["hits"]
    assert hits == []
    shown = kb.client.get("/api/rag/collections/kb", headers=kb.header("full")).json()["docs"]
    assert [d["path"] for d in shown] == ["upload:note.txt"]


def test_another_word_is_refused(kb):
    assert kb.send("owner", ("note.txt", "lions"), same_name="yes")["code"] == 422
