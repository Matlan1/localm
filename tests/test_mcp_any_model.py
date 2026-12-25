# SPDX-License-Identifier: AGPL-3.0-or-later
"""A program connected over MCP downloads any Hugging Face repository and any CivitAI version,
and finds the CivitAI files first. Paths of this PC and other addresses stay out."""

import json

import pytest

from localm.config import load_registry
from localm.model_manager import pending_pulls, sources
from localm.plugins.mcpserver.server import EngineCache, build_tools
from tests.test_civitai_old_formats import RUNS_CODE, _ckpt, _plain_weights, site  # noqa: F401


@pytest.fixture
def call():
    loaded = []

    def load(name):
        loaded.append(name)
        raise RuntimeError("no model is loaded in this test")
    tools = build_tools(EngineCache(default_model=None, engine_factory=load))

    def _call(tool, **args):
        result = tools[tool]["handler"](args)
        return bool(result.get("isError")), result["content"][0]["text"]
    _call.loaded = loaded
    return _call


def test_any_hugging_face_repository_reaches_the_download(call, monkeypatch):
    seen = []
    monkeypatch.setattr("localm.model_manager.pull.pull_model",
                        lambda spec, **k: seen.append((spec, k["allow_local"])) or True)
    for repo in ("someone/some-model-GGUF", "a-b.c/D_e.f-1", "o/r@refs/pr/3"):
        assert call("pull_model", repo=repo, file="m.gguf", name="m", load=False)[0] is False
    assert seen == [("someone/some-model-GGUF:m.gguf", False), ("a-b.c/D_e.f-1:m.gguf", False),
                    ("o/r@refs/pr/3:m.gguf", False)]


@pytest.mark.parametrize("repo", [
    "https://example.com/m.gguf", "http://127.0.0.1/a/b", "file:///etc/passwd", "civitai:7/../../x", "civitai:x",
    "../models", "name-alone", "a/b/c", "a/b:c", "a/ b", "-x/y"])
def test_everything_else_is_refused_before_a_download(call, monkeypatch, repo):
    monkeypatch.setattr("localm.model_manager.pull.pull_model", lambda *a, **k: pytest.fail("downloaded"))
    error, text = call("pull_model", repo=repo, name="m")
    assert error and ("must be a HuggingFace repository" in text or "is a path on this machine" in text)


def test_a_civitai_file_is_added_and_a_picture_model_is_not_loaded(call, site):  # noqa: F811
    dest = site(_plain_weights(), "new.safetensors", "SafeTensor")
    error, text = call("pull_model", repo="civitai:7", file="70", name="mine")
    assert error is False and "It is not a chat model" in text and call.loaded == []
    assert dest.is_file() and load_registry()["mine"]["source"] == "civitai:7"


def test_the_named_civitai_file_is_the_one_that_is_asked_for(call, site):  # noqa: F811
    dest = site(_plain_weights(), "new.safetensors", "SafeTensor")
    error, _text = call("pull_model", repo="civitai:7", file="71", name="mine")
    assert error is True and not dest.exists()


def test_an_older_format_needs_the_word_and_is_checked_like_everywhere(call, site, tmp_path):  # noqa: F811
    dest = site(_ckpt(tmp_path))
    error, text = call("pull_model", repo="civitai:7", name="mine")
    assert error and "needs legacy_formats: true" in text and not dest.exists()
    error, _text = call("pull_model", repo="civitai:7", name="mine", legacy_formats=True)
    assert error is False and dest.is_file() and "mine" in load_registry()


def test_a_held_file_says_why_and_goes_in_only_when_the_program_keeps_it(call, site, tmp_path):  # noqa: F811
    dest = site(_ckpt(tmp_path, RUNS_CODE))
    ask = {"repo": "civitai:7", "name": "mine", "legacy_formats": True, "load": False}
    error, text = call("pull_model", **ask)
    assert error and "os.system" in text and "keep_anyway" in text
    assert not dest.exists() and "mine" not in load_registry()
    assert "os.system" in call("pull_model", **ask)[1]
    error, text = call("pull_model", **{**ask, "legacy_formats": False, "keep_anyway": True})
    assert error and "legacy_formats: true" in text and "os.system" not in text and not dest.exists()
    error, _text = call("pull_model", **ask, keep_anyway=True)
    assert error is False and dest.is_file() and pending_pulls.list_interrupted() == []


def test_a_file_another_download_left_out_is_not_named(call, site, tmp_path, monkeypatch):  # noqa: F811
    from localm.model_manager import pull
    site(_ckpt(tmp_path, RUNS_CODE))
    real = pull.pull_model

    def beside(spec, **k):
        assert real("civitai:7:70", legacy_formats=True) is False
        return False
    monkeypatch.setattr(pull, "pull_model", beside)
    error, text = call("pull_model", repo="civitai:7", name="mine")
    assert len(pending_pulls.list_interrupted()) == 1
    assert error and "os.system" not in text and "keep_anyway" not in text


@pytest.mark.parametrize("bad", [{"limit": "abc"}, {"limit": 2.5}, {"query": ["x"]}])
def test_a_wrong_argument_is_not_blamed_on_civitai(call, monkeypatch, bad):
    monkeypatch.setattr(sources, "_civitai_get", lambda *a, **k: pytest.fail("asked"))
    error, text = call("search_models", source="civitai", **bad)
    assert error and "whole number" in text


def test_network_access_off_refuses_the_download_and_the_search(call, site, monkeypatch):  # noqa: F811
    dest = site(_plain_weights(), "new.safetensors", "SafeTensor")
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    monkeypatch.setattr("localm.netpolicy.downloads_allowed_when_off", lambda: False)
    assert call("pull_model", repo="civitai:7", name="mine")[0] is True and not dest.exists()


def test_the_search_gives_what_the_download_takes(call, monkeypatch):
    asked = []

    def answer(path, params=None, **k):
        asked.append((path, params))
        return {"items": [
            {"id": 3, "name": "Style", "type": "LORA", "nsfw": False, "description": "<p>long</p>",
             "stats": {"downloadCount": 9},
             "modelVersions": [{"id": 7, "name": "v1", "baseModel": "SDXL 1.0", "images": [{"url": "x"}]}]},
            {"id": 4, "name": "Hidden", "type": "LORA", "minor": True, "modelVersions": []}]}
    monkeypatch.setattr(sources, "_civitai_get", answer)
    error, text = call("search_models", query="style", source="civitai", limit=5)
    assert error is False and json.loads(text) == [
        {"name": "Style", "type": "LORA", "nsfw": False, "downloads": 9, "more_versions": 0,
         "versions": [{"repo": "civitai:7", "name": "v1", "base_model": "SDXL 1.0"}]}]
    assert asked[0][1]["nsfw"] == "false"
    call("search_models", source="civitai", nsfw=True)
    assert asked[1][1]["nsfw"] == "true"
    assert call("search_models", source="elsewhere")[0] is True and len(asked) == 2


def test_the_search_answer_stays_short(call, monkeypatch):
    asked = []
    many = [{"id": n, "name": str(n)} for n in range(30)]
    monkeypatch.setattr(sources, "_civitai_get", lambda path, params=None, **k: asked.append(params) or {
        "items": [{"name": "A", "type": "LORA", "modelVersions": many}]})
    (row,) = json.loads(call("search_models", source="civitai", limit=100)[1])
    assert asked[0]["limit"] == 50 and len(row["versions"]) == 10 and row["more_versions"] == 20


@pytest.mark.parametrize("answer", [
    {"items": None}, {"items": [{"type": "LORA", "stats": [1]}]}, {"items": [{"type": "LORA", "modelVersions": 3}]}])
def test_an_answer_of_another_shape_is_an_error_not_a_crash(call, monkeypatch, answer):
    monkeypatch.setattr(sources, "_civitai_get", lambda *a, **k: answer)
    error, text = call("search_models", source="civitai")
    assert error and "cannot read what CivitAI answered" in text


def test_the_file_list_marks_older_formats_and_names_the_download(call, monkeypatch):
    monkeypatch.setattr(sources, "_civitai_get", lambda path, *a, **k: {"files": [
        {"id": 70, "name": "new.safetensors", "sizeKB": 2, "metadata": {"format": "SafeTensor"},
         "virusScanResult": "Success", "pickleScanResult": "Success", "hashes": {"SHA256": "x"}},
        {"id": 71, "name": "old.ckpt", "sizeKB": 1, "metadata": {"format": "PickleTensor"},
         "pickleScanResult": "Danger"}]} if path.endswith("/7") else pytest.fail(path))
    new, old = json.loads(call("list_model_files", repo="civitai:7")[1])
    assert new == {"name": "new.safetensors", "size_bytes": 2048, "format": "SafeTensor", "older_format": False,
                   "civitai_virus_scan": "Success", "civitai_code_scan": "Success",
                   "pull": {"repo": "civitai:7", "file": "70"}}
    assert old["older_format"] is True and old["civitai_code_scan"] == "Danger"
    assert old["pull"] == {"repo": "civitai:7", "file": "71", "legacy_formats": True}
