# SPDX-License-Identifier: AGPL-3.0-or-later
"""The two new GUI routes for the ComfyUI missing-model auto-download offer:
POST /api/media/{kind}/preflight (read-only pre-check) and
POST /api/models/pull-comfy-source (curated-only pull trigger, never a
client-supplied repo/path). Fixture mirrors test_key_scope_gui.py's scoped_app."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm import scopes as S


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)



@pytest.fixture(autouse=True)
def _comfyui_is_set_up(monkeypatch):
    """The image plugin's ``auto`` backend resolves to ComfyUI in these tests."""
    monkeypatch.setattr("localm.media.backend_choice.comfy_is_set_up",
                        lambda *a, **k: True)


@pytest.fixture
def scoped_app(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import attach_engine
    from localm.plugins.gui.web import attach_gui
    app = FastAPI()
    attach_engine(app)
    switched = []

    async def switch_model(name):
        switched.append(name)

    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model,
               active_model=lambda: switched[-1] if switched else "model-a")
    return app


def _hdr(key):
    return {"Authorization": f"Bearer {key}"}


class TestPreflightRoute:
    def test_unknown_kind_is_404(self, scoped_app):
        with TestClient(scoped_app) as c:
            r = c.post("/api/media/bogus/preflight", json={})
        assert r.status_code == 404

    def test_no_comfy_running_reports_nothing_missing(self, scoped_app):
        # Best-effort, matching preflight_models: an unreachable ComfyUI never
        # surfaces a false "missing" list. Mocks comfy_object_info directly rather
        # than relying on nothing answering the real ComfyUI default port. The
        # workflow itself still built fine here, so this is the genuine
        # verified-empty state, distinct from status="unavailable" below.
        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=None):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})
        assert r.status_code == 200
        assert r.json() == {"status": "verified", "missing": [], "warning": ""}

    def test_asks_the_comfyui_at_the_plugins_own_address(self, scoped_app):
        import localm.config as _cfg
        from localm.media import comfy_client as cc
        cfg = _cfg.load_config()
        cfg["comfy_api_url"] = "http://127.0.0.1:18111"
        cfg["plugins"] = {"image": {"comfy": {"api_url": "http://127.0.0.1:18222"}}}
        _cfg.save_config(cfg)
        with patch.object(cc, "comfy_object_info", return_value=None) as asked:
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})
        assert r.status_code == 200, r.text
        assert [call.args[0] for call in asked.call_args_list] == ["http://127.0.0.1:18222"]

    @pytest.mark.parametrize("kind,module_path", [
        ("image", "localm.image_gen.comfy"),
        ("video", "localm.video_gen.comfy"),
        ("music", "localm.music_gen.comfy"),
    ])
    def test_workflow_build_failure_reports_unavailable(
            self, scoped_app, tmp_path, kind, module_path):
        """When _build_check_workflow() itself raises (here: its workflow
        template does not exist), the route must report status="unavailable"
        rather than collapse into the same {"missing": []} shape the genuine
        verified-empty case above uses - those two are otherwise
        indistinguishable to a caller. Covers all three media kinds since
        each imports its own workflow_path()."""
        import importlib
        mod = importlib.import_module(module_path)
        missing_wf = tmp_path / "does-not-exist.json"
        with patch.object(mod, "workflow_path", return_value=missing_wf):
            with TestClient(scoped_app) as c:
                r = c.post(f"/api/media/{kind}/preflight", json={})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "unavailable", body
        assert body["missing"] == []
        assert body["warning"], "an unavailable check must say so, not report an empty warning"

    def test_reports_missing_curated_file_with_source_and_dest(self, scoped_app, tmp_path):
        import localm.config as _cfg
        cfg = _cfg.load_config()
        cfg["comfy_workdir"] = str(tmp_path / "external-comfy")
        _cfg.save_config(cfg)

        fake_info = {
            "UnetLoaderGGUF": {
                "input": {"required": {"unet_name": [["other.gguf"], {}]}}
            }
        }
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({
            "1": {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": "flux1-dev-Q8_0.gguf"}}
        }))

        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=fake_info), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})

        assert r.status_code == 200
        missing = r.json()["missing"]
        assert len(missing) == 1
        entry = missing[0]
        assert entry["filename"] == "flux1-dev-Q8_0.gguf"
        assert entry["source"]["repo"] == "city96/FLUX.1-dev-gguf"
        assert entry["source"]["file"] == "flux1-dev-Q8_0.gguf"
        assert entry["source"]["size_bytes"] == 12_708_281_504
        assert entry["dest_dir"] == str(tmp_path / ".localm" / "comfyui-models" / "unet")

    def test_dest_dir_resolves_via_plugin_only_workdir(self, scoped_app, tmp_path):
        """NEW-COMFY-DOWNLOAD-DEST-IGNORES-PLUGIN-WORKDIR: media_preflight
        already has `kind` in scope and now passes it through to
        comfy_models_dest_dir(), so a workdir set ONLY per-plugin (the shape
        the modern Settings UI actually produces - no global comfy_workdir at
        all) resolves correctly here too, not just at the download route."""
        import localm.config as _cfg
        cfg = _cfg.load_config()
        cfg["plugins"] = {"image": {"comfy": {"workdir": str(tmp_path / "per-plugin-comfy")}}}
        cfg["comfy_downloads"] = "comfyui"
        _cfg.save_config(cfg)

        fake_info = {
            "UnetLoaderGGUF": {
                "input": {"required": {"unet_name": [["other.gguf"], {}]}}
            }
        }
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({
            "1": {"class_type": "UnetLoaderGGUF",
                  "inputs": {"unet_name": "flux1-dev-Q8_0.gguf"}}
        }))

        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=fake_info), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})

        assert r.status_code == 200
        missing = r.json()["missing"]
        assert len(missing) == 1
        assert missing[0]["dest_dir"] == str(
            Path(str(tmp_path / "per-plugin-comfy")) / "models" / "unet")

    @pytest.mark.parametrize("bad_name", [
        "../secrets.safetensors", "..\\secrets.safetensors",
        "sub/dir.safetensors", "sub\\dir.safetensors",
        "C:evil.safetensors", "..",
    ])
    def test_lora_name_traversal_rejected(self, scoped_app, bad_name):
        """Mirrors plug.py's identical test for the real /api/imagine route -
        the preflight route reuses the same is_safe_lora_name() predicate (see
        image_gen/comfy.py) rather than re-implementing the check, so a
        traversal/absolute/UNC-shaped value must be rejected here too, before
        it ever reaches _build_check_workflow's LoraLoader injection."""
        with TestClient(scoped_app) as c:
            r = c.post("/api/media/image/preflight", json={"lora_name": bad_name})
        assert r.status_code == 400

    def test_lora_name_whitespace_is_trimmed_before_use(self, scoped_app, tmp_path):
        """A safe lora_name with incidental leading/trailing whitespace must not
        be rejected, and the TRIMMED value (not the raw one) is what reaches
        _build_image_workflow. Asserts the exact kwarg _build_image_workflow is
        called with directly (rather than checking describe_missing_models's
        output) because _pick_variant's precision/quant-insensitive matching
        tokenizes on any non-alphanumeric character - including whitespace - so
        a padded and unpadded filename normalize to the SAME base and an
        untrimmed value would still resolve as "not missing" even without the
        strip, so the value itself is asserted."""
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({}))
        captured = {}

        def fake_build(workflow, **kwargs):
            captured.update(kwargs)
            return True, "", None

        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=None), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf), \
             patch("localm.image_gen.comfy._build_image_workflow", side_effect=fake_build):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight",
                           json={"lora_name": "  my_style.safetensors  "})
        assert r.status_code == 200, r.text
        assert captured.get("lora_name") == "my_style.safetensors"

    def test_reports_uncurated_missing_file_with_null_source(self, scoped_app, tmp_path, no_hf):
        fake_info = {
            "CheckpointLoaderSimple": {
                "input": {"required": {"ckpt_name": [["other.safetensors"], {}]}}
            }
        }
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({
            "1": {"class_type": "CheckpointLoaderSimple",
                  "inputs": {"ckpt_name": "totally-custom-model.safetensors"}}
        }))
        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=fake_info), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})
        assert r.status_code == 200
        missing = r.json()["missing"]
        assert len(missing) == 1
        assert missing[0]["source"] is None
        assert missing[0]["dest_dir"] is None
        assert missing[0]["searchable"] is True
        assert missing[0]["reason"] == ""

    def test_reports_why_an_unsearchable_file_cannot_be_downloaded(
            self, scoped_app, tmp_path, no_hf):
        fake_info = {
            "UpscaleModelLoader": {
                "input": {"required": {"model_name": [["other.pth"], {}]}}
            }
        }
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({
            "1": {"class_type": "UpscaleModelLoader",
                  "inputs": {"model_name": "RealESRGAN_x4plus.pth"}}
        }))
        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=fake_info), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf):
            with TestClient(scoped_app) as c:
                r = c.post("/api/media/image/preflight", json={})
        [entry] = r.json()["missing"]
        assert no_hf.calls == [], "preflight made a network request"
        assert (entry["source"], entry["searchable"], entry["reason"]) == (None, False, "format")
        assert ".safetensors" in entry["detail"]


WAN = "wan2.1_t2v_1.3B_fp16.safetensors"
WAN_PATH = f"split_files/diffusion_models/{WAN}"


class RecordingHF:
    """Stands in for discover._get: records calls, answers the Comfy-Org
    listing with *org* and every search with nothing."""

    def __init__(self, org=()):
        self.org = list(org)
        self.calls = []

    def __call__(self, url, params=None, *, token=None):
        self.calls.append((url, dict(params or {})))
        if url.endswith("/api/models"):
            return self.org if (params or {}).get("author") == "Comfy-Org" else []
        return []


@pytest.fixture
def no_hf(monkeypatch):
    from localm import discover
    from localm.model_manager import comfy_resolve as cr
    cr.clear_lookup_cache()
    fake = RecordingHF()
    monkeypatch.setattr(discover, "_get", fake)
    monkeypatch.setattr(discover, "_ensure_online", lambda: None)
    yield fake
    cr.clear_lookup_cache()


@pytest.fixture
def wan_on_hf(no_hf):
    no_hf.org = [{"id": "Comfy-Org/Wan-2.1", "downloads": 5,
                  "siblings": [{"rfilename": WAN_PATH}]}]
    return no_hf


def _workdir(tmp_path, downloads="comfyui"):
    import localm.config as _cfg
    cfg = _cfg.load_config()
    cfg["comfy_workdir"] = str(tmp_path / "external-comfy")
    cfg["comfy_downloads"] = downloads
    _cfg.save_config(cfg)
    return tmp_path / "external-comfy"


LOOKUP = {"filename": WAN, "class_type": "UNETLoader", "input_name": "unet_name",
          "plugin": "video"}


class TestSourceLookupRoute:
    def test_finds_a_file_and_names_its_destination(self, scoped_app, tmp_path, wan_on_hf):
        workdir = _workdir(tmp_path)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/comfy-source/lookup", json=LOOKUP)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "found"
        assert body["source"] == {
            "repo": "Comfy-Org/Wan-2.1", "file": WAN_PATH,
            "size_bytes": None, "model_type": "diffusion-unet", "sha256": None,
            "origin": "huggingface"}
        assert body["dest_dir"] == str(workdir / "models" / "unet")

    def test_a_miss_is_not_found(self, scoped_app, no_hf):
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/comfy-source/lookup", json=LOOKUP)
        assert r.json()["status"] == "not_found"
        assert r.json()["source"] is None

    def test_an_unsupported_file_makes_no_request(self, scoped_app, no_hf):
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/comfy-source/lookup",
                       json={**LOOKUP, "filename": "RealESRGAN_x4plus.pth"})
        assert no_hf.calls == []
        assert (r.json()["status"], r.json()["reason"]) == ("unsupported", "format")

    def test_an_overlong_field_is_400_before_any_request(self, scoped_app, no_hf):
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/comfy-source/lookup",
                       json={**LOOKUP, "class_type": "x" * 256})
        assert no_hf.calls == []
        assert r.status_code == 400

    def test_a_found_file_is_then_offered_by_preflight(self, scoped_app, tmp_path, wan_on_hf):
        _workdir(tmp_path)
        fake_info = {"UNETLoader": {"input": {"required": {"unet_name": [["x.safetensors"], {}]}}}}
        fake_wf = tmp_path / "wf.json"
        fake_wf.write_text(json.dumps({
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": WAN}}}))
        from localm.media import comfy_client as cc
        with patch.object(cc, "comfy_object_info", return_value=fake_info), \
             patch("localm.image_gen.comfy.workflow_path", return_value=fake_wf):
            with TestClient(scoped_app) as c:
                before = c.post("/api/media/image/preflight", json={}).json()["missing"][0]
                c.post("/api/models/comfy-source/lookup", json=LOOKUP)
                n = len(wan_on_hf.calls)
                after = c.post("/api/media/image/preflight", json={}).json()["missing"][0]
        assert before["source"] is None and before["searchable"] is True
        assert after["source"]["file"] == WAN_PATH
        assert len(wan_on_hf.calls) == n, "preflight made a network request"


def _capture_start_cli(monkeypatch):
    captured = {}

    class _FakeJob:
        id = "job-test"

    def fake_start_cli(self, kind, cli_args, **kw):
        captured["args"] = list(cli_args)
        return _FakeJob()

    monkeypatch.setattr("localm.jobmanager.JobManager.start_cli", fake_start_cli)
    return captured


class TestPullComfySourceFromASearch:
    def test_pulls_the_file_the_server_found_for_that_slot(
            self, scoped_app, tmp_path, monkeypatch, wan_on_hf):
        workdir = _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source", json={
                "filename": WAN, "plugin": "video",
                "class_type": "UNETLoader", "input_name": "unet_name"})
        assert captured.get("args") == [
            "pull", "--type", "diffusion-unet", "--comfy-dest-dir",
            str(workdir / "models" / "unet"), "--no-register", "--",
            f"Comfy-Org/Wan-2.1:{WAN_PATH}"]
        assert "--sha256" not in captured["args"]
        assert r.status_code == 200, r.text

    def test_a_file_for_localms_folder_goes_on_the_model_list_under_a_free_name(
            self, scoped_app, tmp_path, monkeypatch, wan_on_hf):
        import localm.config as _cfg
        _workdir(tmp_path, "localm")
        stem = WAN.removesuffix(".safetensors")
        _cfg.save_registry({stem: {"path": str(tmp_path / "elsewhere.safetensors"),
                                   "source": "local"}})
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source", json={
                "filename": WAN, "plugin": "video",
                "class_type": "UNETLoader", "input_name": "unet_name"})
        assert r.status_code == 200, r.text
        assert captured["args"] == [
            "pull", "--type", "diffusion-unet", "--comfy-dest-dir",
            str(tmp_path / ".localm" / "comfyui-models" / "unet"), "--type-hint",
            "--name", f"{stem}-2", "--comfy-plugin", "video", "--",
            f"Comfy-Org/Wan-2.1:{WAN_PATH}"]

    def test_without_the_slot_an_unknown_file_is_still_400(
            self, scoped_app, tmp_path, monkeypatch, wan_on_hf):
        _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source", json={"filename": WAN})
        assert captured == {}
        assert wan_on_hf.calls == []
        assert r.status_code == 400

    def test_a_file_hf_does_not_have_is_400_and_nothing_starts(
            self, scoped_app, tmp_path, monkeypatch, no_hf):
        _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source", json={
                "filename": WAN, "class_type": "UNETLoader", "input_name": "unet_name"})
        assert captured == {}
        assert r.status_code == 400

    def test_a_source_that_changed_since_it_was_shown_is_409_and_nothing_starts(
            self, scoped_app, tmp_path, monkeypatch, wan_on_hf):
        _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        body = {"filename": WAN, "class_type": "UNETLoader", "input_name": "unet_name"}
        with TestClient(scoped_app) as c:
            stale = c.post("/api/models/pull-comfy-source", json={
                **body, "repo": "someone/older-copy", "file": WAN})
            same = c.post("/api/models/pull-comfy-source", json={
                **body, "repo": "Comfy-Org/Wan-2.1", "file": WAN_PATH})
        assert stale.status_code == 409
        assert "Comfy-Org/Wan-2.1" in stale.json()["detail"]
        assert same.status_code == 200, same.text
        assert captured["args"][-1] == f"Comfy-Org/Wan-2.1:{WAN_PATH}"

    def test_a_file_in_a_workflow_subfolder_goes_into_that_subfolder(
            self, scoped_app, tmp_path, monkeypatch, wan_on_hf):
        workdir = _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            found = c.post("/api/models/comfy-source/lookup",
                           json={**LOOKUP, "filename": f"wan\\{WAN}"}).json()
            r = c.post("/api/models/pull-comfy-source", json={
                "filename": f"wan\\{WAN}", "plugin": "video",
                "class_type": "UNETLoader", "input_name": "unet_name"})
        assert found["dest_dir"] == str(workdir / "models" / "unet" / "wan")
        assert captured["args"][4] == str(workdir / "models" / "unet" / "wan")
        assert r.status_code == 200, r.text

    def test_a_curated_file_needs_no_search(self, scoped_app, tmp_path, monkeypatch, no_hf):
        workdir = _workdir(tmp_path)
        captured = _capture_start_cli(monkeypatch)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source", json={
                "filename": "ace_step_v1_3.5b.safetensors", "plugin": "music",
                "class_type": "CheckpointLoaderSimple", "input_name": "ckpt_name"})
        assert no_hf.calls == []
        assert captured["args"][-1] == (
            "Comfy-Org/ACE-Step:all_in_one/ace_step_v1_3.5b.safetensors")
        assert captured["args"][4] == str(workdir / "models" / "checkpoints")
        assert captured["args"][-4:-2] == [
            "--sha256", "f07cad74c4adce52ca14ca1bdf74cf3c14cbafb0823b95eca4459467fa369f40"]
        assert r.status_code == 200, r.text


class TestPullComfySourceRoute:
    def test_uncurated_filename_is_400(self, scoped_app):
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "not-a-curated-model.gguf"})
        assert r.status_code == 400

    def test_curated_filename_with_no_routable_comfy_is_400(self, scoped_app):
        # No comfy_workdir configured and no managed instance installed -> no
        # known destination -> a clear 400, never a silent MODELS_DIR fallback.
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "flux1-dev-Q8_0.gguf"})
        assert r.status_code == 400

    def test_curated_filename_with_workdir_starts_a_job(self, scoped_app, tmp_path, monkeypatch):
        import localm.config as _cfg
        captured = _capture_start_cli(monkeypatch)
        cfg = _cfg.load_config()
        cfg["comfy_workdir"] = str(tmp_path / "external-comfy")
        _cfg.save_config(cfg)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "ae.safetensors"})
        assert r.status_code == 200
        assert "job_id" in r.json()
        assert captured["args"][0] == "pull"

    def test_curated_filename_with_plugin_only_workdir_and_plugin_hint_starts_a_job(
            self, scoped_app, tmp_path, monkeypatch):
        """End to end through the real route and request model: a workdir set
        ONLY via the per-plugin comfy.workdir field (no global comfy_workdir at
        all, the shape the Settings UI produces) resolves correctly when the
        request names which plugin is asking, which is what the browser flow
        sends (helpers.js's checkModelsBeforeGenerate ->
        _offerModelDownload)."""
        import localm.config as _cfg
        captured = _capture_start_cli(monkeypatch)
        cfg = _cfg.load_config()
        cfg["plugins"] = {"image": {"comfy": {"workdir": str(tmp_path / "per-plugin-comfy")}}}
        cfg["comfy_downloads"] = "comfyui"
        _cfg.save_config(cfg)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "ae.safetensors", "plugin": "image"})
        assert r.status_code == 200, r.text
        assert "job_id" in r.json()
        assert str(tmp_path / "per-plugin-comfy" / "models" / "vae") in captured["args"]

    def test_curated_filename_with_plugin_only_workdir_and_no_plugin_hint_is_400(
            self, scoped_app, tmp_path):
        """Without a plugin hint (an older/direct API caller), resolution
        still falls back to the legacy global key only - documented,
        unchanged behavior; the real browser flow always sends `plugin` now,
        so this is not a regression this fix needs to close."""
        import localm.config as _cfg
        cfg = _cfg.load_config()
        cfg["plugins"] = {"image": {"comfy": {"workdir": str(tmp_path / "per-plugin-comfy")}}}
        _cfg.save_config(cfg)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "ae.safetensors"})
        assert r.status_code == 400

    def test_unrecognized_plugin_value_falls_back_gracefully(self, scoped_app, tmp_path,
                                                             monkeypatch):
        """req.plugin is a SELECTOR into trusted server config, validated
        against MEDIA_PLUGINS (web.py's own contract comment) - an
        unrecognized value must not error, just fall back to no plugin
        context, same as omitting it entirely."""
        import localm.config as _cfg
        captured = _capture_start_cli(monkeypatch)
        cfg = _cfg.load_config()
        cfg["comfy_workdir"] = str(tmp_path / "external-comfy")
        cfg["comfy_downloads"] = "comfyui"
        _cfg.save_config(cfg)
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "ae.safetensors", "plugin": "not-a-real-plugin"})
        assert r.status_code == 200, r.text
        assert str(tmp_path / "external-comfy" / "models" / "vae") in captured["args"]


class TestComfyPlaceRoute:
    """POST /api/models/comfy-place: what the page asks before a download."""

    BODY = {"filename": "ae.safetensors", "plugin": "image"}

    @pytest.fixture(autouse=True)
    def _comfyui_is_down(self, monkeypatch):
        monkeypatch.setattr("localm.media.comfy_client._comfy_alive", lambda *a, **k: False)

    @pytest.fixture
    def lora(self, monkeypatch):
        """CivitAI has the LoRA x.safetensors of 4 bytes; the list gets what is asked of it."""
        from types import SimpleNamespace
        asked = []

        def _resolve(self, version, file_id=None, **kw):
            asked.append((version, file_id, kw))
            return SimpleNamespace(comfy_subfolder="loras", filename="x.safetensors", size_bytes=4)
        monkeypatch.setattr("localm.model_manager.sources.CivitAISource.resolve_download", _resolve)
        return asked

    def _ask(self, app, body, **kw):
        with TestClient(app) as c:
            r = c.post("/api/models/comfy-place", json=body, **kw)
        assert r.status_code == 200, r.text
        return r.json()

    def test_asks_with_size_and_both_folders(self, scoped_app, tmp_path):
        workdir = _workdir(tmp_path, "localm")
        assert self._ask(scoped_app, self.BODY) == {
            "ask": True, "exists": False, "ways": ["link", "comfyui", "localm"],
            "filename": "ae.safetensors", "size_bytes": 335_304_388,
            "localm_dir": str(tmp_path / ".localm" / "comfyui-models" / "vae"),
            "comfyui_dir": str(workdir / "models" / "vae")}

    def test_whoever_chose_their_comfyui_is_never_asked(self, scoped_app, tmp_path, lora):
        import localm.config as _cfg
        _workdir(tmp_path, "comfyui")
        for body in (self.BODY, {"spec": "civitai:12"}):
            assert self._ask(scoped_app, body) == {"ask": False}
        assert _cfg.load_config()["comfy_downloads"] == "comfyui"

    def test_does_not_ask_without_a_comfyui_folder_or_a_source(self, scoped_app, tmp_path, monkeypatch):
        from localm.model_manager.sources import ModelSourceError
        assert self._ask(scoped_app, self.BODY) == {"ask": False}
        _workdir(tmp_path, "localm")
        assert self._ask(scoped_app, {"filename": "nobody-has-it.bin"}) == {"ask": False}

        def _unknown(*a, **kw):
            raise ModelSourceError("no such version")
        monkeypatch.setattr("localm.model_manager.sources.CivitAISource.resolve_download", _unknown)
        assert self._ask(scoped_app, {"spec": "civitai:12"}) == {"ask": False}

    def test_a_workflow_file_in_a_subfolder_is_asked_about_there(self, scoped_app, tmp_path, wan_on_hf):
        workdir = _workdir(tmp_path, "localm")
        out = self._ask(scoped_app, {**LOOKUP, "filename": f"wan\\{WAN}"})
        assert out["filename"] == WAN
        assert out["comfyui_dir"] == str(workdir / "models" / "unet" / "wan")

    def test_a_civitai_download_is_asked_about_with_its_own_size(self, scoped_app, tmp_path, lora):
        _workdir(tmp_path, "localm")
        out = self._ask(scoped_app, {"spec": "civitai:12:34", "legacy_formats": True})
        assert lora == [("12", "34", {"include_legacy_formats": True})]
        assert (out["filename"], out["size_bytes"]) == ("x.safetensors", 4)
        assert out["localm_dir"].endswith("loras")

    @pytest.mark.parametrize("folder, asks", [("theirs", False), ("ours", True)])
    def test_a_file_that_is_there_already(self, scoped_app, tmp_path, lora, folder, asks):
        theirs = _workdir(tmp_path, "localm") / "models" / "loras"
        there = theirs if folder == "theirs" else tmp_path / ".localm" / "comfyui-models" / "loras"
        there.mkdir(parents=True)
        (there / "x.safetensors").write_bytes(b"1234")
        out = self._ask(scoped_app, {"spec": "civitai:12"})
        assert out["ask"] is asks
        if asks:
            assert (out["exists"], out["ways"]) == (True, ["link", "comfyui"])

    def test_a_civitai_download_follows_the_image_plugins_start_command(self, scoped_app, tmp_path, lora):
        import localm.config as _cfg
        _workdir(tmp_path, "localm")
        _cfg.update_config(lambda c: c.update(
            comfy_launch_cmd="docker start comfyui",
            plugins={"image": {"comfy": {"launch_cmd": "python main.py"}}}))
        assert self._ask(scoped_app, {"spec": "civitai:12", "plugin": "video"}) == {"ask": False}
        assert self._ask(scoped_app, {**self.BODY, "plugin": "video"})["ask"] is True

    def test_a_key_that_is_not_the_owners_gets_no_paths_and_no_choice(
            self, scoped_app, tmp_path, monkeypatch):
        from localm import auth
        _workdir(tmp_path, "localm")
        writer = _hdr(auth.create_key("writer", [S.MODELS_WRITE], fs_access="host")["key"])
        there = tmp_path / ".localm" / "comfyui-models" / "vae" / "ae.safetensors"
        out = self._ask(scoped_app, self.BODY, headers=writer)
        assert out["ask"] is True and out["ways"] == ["localm"]
        assert out["localm_dir"] is None and out["comfyui_dir"] is None
        assert str(tmp_path) not in json.dumps(out)
        # It could choose nothing for a file that is there already.
        there.parent.mkdir(parents=True)
        there.write_bytes(b"x")
        real = os.path.getsize
        monkeypatch.setattr(os.path, "getsize",
                            lambda f: 335_304_388 if Path(f).name == there.name else real(f))
        assert self._ask(scoped_app, self.BODY, headers=writer) == {"ask": False}

    def test_the_lookup_and_the_check_name_no_folder_to_such_a_key(
            self, scoped_app, tmp_path, wan_on_hf):
        from localm import auth
        from localm.media import comfy_client as cc
        _workdir(tmp_path, "localm")
        writer = _hdr(auth.create_key("writer", [S.MODELS_WRITE], fs_access="host")["key"])
        workflow = tmp_path / "wf.json"
        workflow.write_text(json.dumps({"1": {"class_type": "VAELoader",
                                              "inputs": {"vae_name": "ae.safetensors"}}}), encoding="utf-8")
        info = {"VAELoader": {"input": {"required": {"vae_name": [["other.safetensors"], {}]}}}}
        with TestClient(scoped_app) as c, patch.object(cc, "comfy_object_info", return_value=info), \
                patch("localm.image_gen.comfy.workflow_path", return_value=workflow):
            found = c.post("/api/models/comfy-source/lookup", json=LOOKUP, headers=writer).json()
            [missing] = c.post("/api/media/image/preflight", json={}, headers=writer).json()["missing"]
        assert found["status"] == "found" and found["dest_dir"] is None
        assert missing["source"] and missing["dest_dir"] is None


class TestComfyRoutesAreScoped:
    def test_underscoped_key_is_403(self, scoped_app):
        from localm import auth
        narrow = auth.create_key("narrow", [S.MCP])["key"]
        with TestClient(scoped_app) as c:
            r1 = c.post("/api/media/image/preflight", json={}, headers=_hdr(narrow))
            r2 = c.post("/api/models/pull-comfy-source",
                       json={"filename": "ae.safetensors"}, headers=_hdr(narrow))
        assert r1.status_code == 403
        assert r2.status_code == 403

    def test_underscoped_key_cannot_search(self, scoped_app, no_hf):
        from localm import auth
        narrow = auth.create_key("narrow", [S.MODELS_READ])["key"]
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/comfy-source/lookup", json=LOOKUP, headers=_hdr(narrow))
        assert no_hf.calls == []
        assert r.status_code == 403

    def test_models_write_key_reaches_preflight(self, scoped_app):
        """preflight is READ-ONLY (it reports which models ComfyUI is missing), so
        models:write alone still reaches it."""
        from localm import auth
        writer = auth.create_key("writer", [S.MODELS_WRITE])["key"]
        with TestClient(scoped_app) as c:
            r1 = c.post("/api/media/image/preflight", json={}, headers=_hdr(writer))
        assert r1.status_code != 403

    def test_pull_comfy_source_now_needs_host_fs_access(self, scoped_app):
        """A plain models:write key does NOT reach this route.

        The route downloads into comfy_models_dest_dir(), which resolves through
        `comfy_workdir` whenever the managed ComfyUI instance is not active, the
        default on a fresh install. `comfy_workdir` is admin_only, but an admin
        may have configured it already and this route's own caller only needs
        MODELS_WRITE, so without its own gate any MODELS_WRITE key could stream
        a multi-gigabyte download into that host directory. Picking the
        directory the server writes gigabytes into is host filesystem reach, and
        a UNC value there draws outbound SMB authentication from the server.

        models:write governs WHICH MODELS may be added, not WHERE ON THE DISK
        the server may write."""
        from localm import auth
        writer = auth.create_key("writer", [S.MODELS_WRITE])["key"]
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "not-curated.gguf"}, headers=_hdr(writer))
        assert r.status_code == 403

    def test_pull_comfy_source_reaches_the_route_with_host_fs_access(self, scoped_app):
        """The control for the test above: with host filesystem access the
        request gets PAST the gate and is answered on its merits (400 for an
        uncurated name). The 403 above would otherwise also pass against a route
        that had become unreachable for everyone."""
        from localm import auth
        writer = auth.create_key("hostwriter", [S.MODELS_WRITE], fs_access="host")["key"]
        with TestClient(scoped_app) as c:
            r = c.post("/api/models/pull-comfy-source",
                       json={"filename": "not-curated.gguf"}, headers=_hdr(writer))
        assert r.status_code == 400, r.text
