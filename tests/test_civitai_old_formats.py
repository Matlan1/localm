# SPDX-License-Identifier: AGPL-3.0-or-later
"""A CivitAI file in an older format (a pickled PyTorch file) is downloaded only when asked
for, and only a file the check finds nothing in goes into the models by itself. One with a
finding, or that could not be read to its end, stays an interrupted download until the owner
keeps it or deletes it."""

import hashlib
import io
import zipfile

import pytest

from localm import model_manager as mm
from localm.config import load_registry
from localm.model_manager import pending_pulls, sources
from tests.test_pull_civitai import _RangeServer
from tests.test_weight_integrity_scan import _HONEST_PICKLE, write_ckpt

RUNS_CODE = b"\x80\x02cos\nsystem\nX\x04\x00\x00\x00echo\x85R."
UNKNOWN = b"\x80\x02cmypkg\nThing\n)R."
SPEC = "civitai:7:70"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """CivitAI with one version that holds one old file; ``serve(bytes)`` sets its content.
    Everything after the site's answers is the real code: resolver, transfer, check, registry."""
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(mm, "MODELS_DIR", models)
    monkeypatch.setattr(mm, "can_prompt", lambda: False)
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    monkeypatch.setattr("localm.media.managed_comfy.comfy_models_dest_dir", lambda *a, **k: None)
    monkeypatch.setattr("localm.model_manager.pull._ssrf_resolve_final_url", lambda url: url)
    file = {"id": 70, "name": "old.ckpt", "primary": True, "metadata": {"format": "PickleTensor"},
            "downloadUrl": "https://civitai.com/api/download/models/7"}

    def answer(path, *a, **k):
        if "model-versions" in path:
            return {"modelId": 3, "model": {"type": "Checkpoint"}, "files": [file]}
        return {"id": 3, "type": "Checkpoint"}
    monkeypatch.setattr(sources, "_civitai_get", answer)
    state = {}

    def serve(data: bytes, name="old.ckpt", fmt="PickleTensor"):
        file.update(name=name, metadata={"format": fmt})
        file["hashes"] = {"SHA256": hashlib.sha256(data).hexdigest()}
        file["sizeKB"] = len(data) / 1024
        state["server"] = _RangeServer(data)
        monkeypatch.setattr("localm.netpolicy.pinned_request", state["server"])
        return models / name
    return serve


def _plain_weights() -> bytes:
    header = b'{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}'
    return len(header).to_bytes(8, "little") + header + bytes(8)


def _folder_archive() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("model/model_index.json", "{}")
        z.writestr("model/unet/weights.safetensors", _plain_weights())
    return out.getvalue()


def _ckpt(tmp_path, pickled=_HONEST_PICKLE) -> bytes:
    return write_ckpt(tmp_path / "made.ckpt", pickled).read_bytes()


def _held():
    (view,) = pending_pulls.list_interrupted()
    return view


def test_without_the_switch_nothing_is_fetched(site, tmp_path, capsys):
    dest = site(_ckpt(tmp_path))
    assert mm.pull_model(SPEC) is False
    out = " ".join(capsys.readouterr().out.split())
    assert "old.ckpt is in an older format" in out and "--legacy-formats" in out
    assert not dest.exists() and pending_pulls.list_interrupted() == []


def test_the_page_is_told_the_page_s_way(site, tmp_path, capsys, monkeypatch):
    site(_ckpt(tmp_path))
    monkeypatch.setenv("LOCALM_PROGRESS_JSON", "1")
    assert mm.pull_model(SPEC) is False
    out = " ".join(capsys.readouterr().out.split())
    assert "tick Legacy formats" in out and "--legacy-formats" not in out


def test_a_harmless_file_goes_in(site, tmp_path):
    dest = site(_ckpt(tmp_path))
    assert mm.pull_model(SPEC, legacy_formats=True) is True
    assert dest.is_file() and pending_pulls.list_interrupted() == []
    assert load_registry()["old"]["source"] == "civitai:7"


@pytest.mark.parametrize("content,says", [
    (RUNS_CODE, "os.system"), (UNKNOWN, "mypkg"), (None, "not a zip-format")])
def test_a_file_with_a_finding_or_not_fully_read_stays_out(site, tmp_path, capsys, content, says):
    dest = site(_ckpt(tmp_path, content) if content else _HONEST_PICKLE)
    assert mm.pull_model(SPEC, name="mine", legacy_formats=True) is False
    assert not dest.exists() and "mine" not in load_registry()
    view = _held()
    assert says in " ".join(view["held"]) and ".part" not in " ".join(view["held"])
    assert view["options"]["name"] == "mine" and view["resumable"]
    out = " ".join(capsys.readouterr().out.split())
    assert "stays outside your models" in out and f"--resume {view['id'][:8]} --keep-anyway" in out


@pytest.mark.parametrize("name", ["old.safetensors", "old.gguf", "old.CKPT", "old.sft"])
@pytest.mark.parametrize("fmt", ["PickleTensor", "SafeTensor"])
def test_the_content_decides_not_the_name_or_the_stated_format(site, tmp_path, name, fmt):
    dest = site(_ckpt(tmp_path, RUNS_CODE), name, fmt)
    assert mm.pull_model(SPEC, legacy_formats=True) is False
    assert not dest.exists() and "os.system" in " ".join(_held()["held"])


@pytest.mark.parametrize("lead", [
    b"GGUF" + bytes(5) + b"0",             # a number the pickle drops again
    b"U\x07" + bytes(6) + b"{0"])          # a string and a dict it drops again
@pytest.mark.parametrize("fmt", ["PickleTensor", "SafeTensor"])
@pytest.mark.parametrize("name", ["old.ckpt", "old.pt", "old.bin", "old"])
def test_a_pickle_that_begins_like_plain_weights_is_checked(site, lead, fmt, name):
    dest = site(lead + RUNS_CODE[2:] + bytes(4096), name, fmt)
    assert mm.pull_model(SPEC, legacy_formats=True) is False
    assert not dest.exists() and _held()["held"]


def test_a_bare_pickle_that_is_called_weights_is_checked(site):
    dest = site(RUNS_CODE, "old.safetensors", "SafeTensor")
    assert mm.pull_model(SPEC) is False and not dest.exists()


@pytest.mark.parametrize("data,name,fmt", [
    (_plain_weights(), "new.sft", "SafeTensor"), (_plain_weights(), "new.safetensors", "SafeTensor"),
    (_folder_archive(), "new.zip", "Diffusers"), (b"no known content", "new.safetensors", "SafeTensor")])
def test_safe_formats_go_in_without_the_switch(site, data, name, fmt):
    dest = site(data, name, fmt)
    mm.pull_model(SPEC)
    assert dest.read_bytes() == data and pending_pulls.list_interrupted() == []


def test_an_archive_in_an_older_format_that_is_no_checkpoint_stays_out(site):
    dest = site(_folder_archive(), "old.zip", "Other")
    assert mm.pull_model(SPEC, legacy_formats=True) is False
    assert not dest.exists() and "holds no pickle" in " ".join(_held()["held"])


def test_continuing_checks_again_and_keeping_takes_it_in_without_a_second_download(site, tmp_path):
    from click.testing import CliRunner

    from localm.cli import main
    dest = site(_ckpt(tmp_path, UNKNOWN))
    assert mm.pull_model(SPEC, legacy_formats=True) is False
    first = _held()["id"]
    assert CliRunner().invoke(main, ["pull", "--resume", first[:8]]).exit_code == 1
    assert not dest.exists()
    r = CliRunner().invoke(main, ["pull", "--resume", _held()["id"][:8], "--keep-anyway"])
    assert r.exit_code == 0, r.output
    assert dest.is_file() and pending_pulls.list_interrupted() == []
    record = load_registry()["old"]["integrity"]
    assert record.get("acknowledged") or "kept as it is" in r.output


def test_a_broken_off_download_goes_on_with_the_switch(site, tmp_path, monkeypatch):
    from tests.test_pull_civitai import _DroppedStream
    data = _ckpt(tmp_path)
    dest = site(data)
    whole = _RangeServer(data)
    monkeypatch.setattr("localm.netpolicy.pinned_request", lambda *a, **k: _DroppedStream(data, 40))
    assert mm.pull_model(SPEC, legacy_formats=True) is False
    rec = pending_pulls.get_interrupted(_held()["id"])
    assert _held()["held"] == [] and "--legacy-formats" in pending_pulls.resume_args(rec)
    monkeypatch.setattr("localm.netpolicy.pinned_request", whole)
    assert mm.pull_model(SPEC, legacy_formats=True) is True
    assert whole.gets[0].get("Range") == "bytes=40-" and dest.read_bytes() == data


def test_the_answer_at_the_terminal_decides_once(site, tmp_path, monkeypatch):
    dest = site(_ckpt(tmp_path, UNKNOWN))
    asked = []
    monkeypatch.setattr(mm, "can_prompt", lambda: True)
    monkeypatch.setattr("click.confirm", lambda text, **k: asked.append(text) or True)
    assert mm.pull_model(SPEC, legacy_formats=True) is True
    assert dest.is_file() and len(asked) == 1 and "old.ckpt" in asked[0]


@pytest.mark.parametrize("keep", [True, False])
def test_an_mcp_program_cannot_keep_a_file_the_check_held(site, tmp_path, monkeypatch, keep):
    from localm.plugins.mcpserver.tools import models as tools
    from tests.test_mcpserver import _req, _server
    dest = site(_ckpt(tmp_path, RUNS_CODE), fmt="SafeTensor")
    monkeypatch.setattr(tools, "_known_pull_repo", lambda repo: True)
    monkeypatch.setattr(mm, "can_prompt", lambda: True)
    monkeypatch.setattr("click.confirm", lambda *a, **k: True)
    server, _engines = _server()
    result = _req(server, "tools/call", {"name": "pull_model", "arguments": {
        "repo": SPEC, "name": "mine", "load": False, "keep_anyway": keep}})["result"]
    assert result["isError"] is True and "Models page" in result["content"][0]["text"]
    assert not dest.exists() and "mine" not in load_registry() and _held()["held"]


def test_records_of_other_downloads_keep_their_shape():
    with pending_pulls.tracking({"spec": "a/b", "legacy_formats": False}):
        assert "legacy_formats" not in pending_pulls.current_request()


class TestPage:
    @pytest.fixture
    def page(self, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from localm.plugins.gui.web import attach_gui
        app, started = FastAPI(), []

        async def switch_model(name):
            return {"status": "loaded", "model": name}
        attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch_model,
                   active_model=lambda: "m")

        class Job:
            id = "job-1"
        monkeypatch.setattr("localm.jobmanager.JobManager.start_cli",
                            lambda self, kind, args, **k: started.append(list(args)) or Job())
        return TestClient(app), started

    @staticmethod
    def _writer():
        from localm import auth, scopes
        key = auth.create_key("writer", [scopes.MODELS_WRITE], fs_access="host")["key"]
        return {"Authorization": f"Bearer {key}"}

    def test_only_the_owner_starts_or_continues_one(self, page, site, tmp_path):
        client, started = page
        site(_ckpt(tmp_path, UNKNOWN))
        assert mm.pull_model(SPEC, legacy_formats=True) is False
        ask = {"spec": SPEC, "legacy_formats": True}
        resume = f"/api/models/pulls/interrupted/{_held()['id']}/resume"
        assert client.post("/api/models/pull", json=ask).status_code == 200
        assert started.pop() == ["pull", "--legacy-formats", "--", SPEC]
        assert client.post(resume, json={"keep_anyway": True}).status_code == 200
        args = started.pop()
        assert "--keep-anyway" in args and "--legacy-formats" in args and args[-2:] == ["--", SPEC]
        limited = self._writer()
        assert client.post("/api/models/pull", json=ask, headers=limited).status_code == 403
        assert client.post(resume, json={"keep_anyway": True}, headers=limited).status_code == 403
        assert started == []

    def test_a_limited_key_cannot_keep_a_file_that_came_without_the_switch(self, page, site, tmp_path):
        client, started = page
        site(_ckpt(tmp_path, RUNS_CODE), fmt="SafeTensor")
        assert mm.pull_model(SPEC) is False
        resume = f"/api/models/pulls/interrupted/{_held()['id']}/resume"
        limited = self._writer()
        assert client.post(resume, json={"keep_anyway": True}, headers=limited).status_code == 403
        assert started == []
        assert client.post(resume, json={}, headers=limited).status_code == 200


    def test_only_the_owner_sees_the_folder_in_what_the_check_said(self, page, site, tmp_path, monkeypatch):
        from localm.model_manager import weight_scan
        client, _started = page
        site(_ckpt(tmp_path, UNKNOWN))

        def refuse(path, *a):
            raise PermissionError(13, "Permission denied", str(path))
        monkeypatch.setattr(weight_scan, "_stray_bytes", refuse)
        assert mm.pull_model(SPEC, legacy_formats=True) is False

        def said(headers):
            (one,) = client.get("/api/models/pulls/interrupted", headers=headers).json()["downloads"]
            assert "Permission denied" in " ".join(one["held"])
            return " ".join(one["held"])
        assert tmp_path.name in said({})
        assert tmp_path.name not in said(self._writer())

    def test_a_held_file_can_be_deleted(self, page, site, tmp_path):
        client, _started = page
        data = _ckpt(tmp_path, UNKNOWN)
        dest = site(data)
        assert mm.pull_model(SPEC, legacy_formats=True) is False

        def files():
            return [p for p in dest.parent.rglob("*") if p.is_file() and p.stat().st_size == len(data)]
        assert len(files()) == 1
        r = client.post(f"/api/models/pulls/interrupted/{_held()['id']}/delete")
        assert r.status_code == 200 and r.json()["removed_bytes"] == len(data)
        assert files() == [] and pending_pulls.list_interrupted(True) == []


def test_the_list_of_files_says_which_are_in_an_older_format(monkeypatch):
    monkeypatch.setattr(sources, "_civitai_get", lambda *a, **k: {"files": [
        {"id": i, "metadata": {"format": f}} for i, f in enumerate(
            ("SafeTensor", "GGUF", "Diffusers", "PickleTensor", None))]})
    files = sources.civitai_list_files(7, include_legacy_formats=True, api_key="")
    assert [f["legacy"] for f in files] == [False, False, False, True, True]
