# SPDX-License-Identifier: AGPL-3.0-or-later
"""An ACE-Step 1.5 song without steps, CFG or shift of its own gets those of its model:
8 / 1 / 3 for a turbo model, 50 / 7 / 3 for a base or SFT model."""

import json
import struct
from types import SimpleNamespace

import pytest

from localm.media import native_models
from localm.media.koboldcpp import music, sampling, server
from localm.plugins.builtin.music.backends import native

TURBO, FULL = [8, 1.0, 3.0], [50, 7.0, 3.0]
CONFIG = "acestep.config_json"


def _gguf(path, **meta):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta) + 1)
    out += text("general.architecture") + struct.pack("<I", 8) + text("acestep-dit")
    for key, value in meta.items():
        out += text(key) + (struct.pack("<I?", 7, value) if isinstance(value, bool)
                            else struct.pack("<I", 8) + text(value))
    path.write_bytes(out + b"\0" * 64)
    return path


# file name, metadata -> what the file is
FILES = {
    "marked": ("a.gguf", {"acestep.is_turbo": True}, True),
    "base-config": ("turbo-named.gguf", {CONFIG: '{"is_turbo": false}'}, False),
    "turbo-config": ("base-named.gguf", {CONFIG: '{"is_turbo": true}'}, True),
    "base-name": ("acestep-v15-base-Q4.gguf", {}, False),
    "sft-name": ("My_SFT_mix.gguf", {CONFIG: "not json"}, False),
    "turbo-name": ("acestep_v15_Turbo.gguf", {CONFIG: "{}"}, True),
    "nothing-says": ("mix.gguf", {}, None),
}


@pytest.fixture
def song(tmp_path, monkeypatch):
    """Runs a song on a model file through the real backend; the engine is a stand-in that
    keeps the request. Returns ``(request, job lines, sidecar)``."""
    sent = []
    monkeypatch.setattr(music, "backend_order", lambda choice: ["vulkan"])
    monkeypatch.setattr(music, "_ensure_runtime", lambda *a: None)
    monkeypatch.setattr(music, "broken_reason", lambda data: None)
    monkeypatch.setattr(music.runtime, "backend_worked", lambda b: True)
    monkeypatch.setattr(music, "runtime_paths", lambda models: models)
    monkeypatch.setattr(music, "write_wav", lambda data, out: out.write_bytes(data) and 2.0)
    monkeypatch.setattr(server, "device_for", lambda *a: None)
    monkeypatch.setattr(server, "run", lambda *a, **k: sent.append(dict(k["request"])) or b"wav")

    def run(dit, **given):
        monkeypatch.setattr(music, "resolve_models", lambda *a, **k: server.ModelSet(
            text_encoder="t", dit=str(dit), vae="v"))
        lines, out = [], tmp_path / "song.wav"
        ok, msg = native.generate({"native": {"dit": str(dit)}, "plan": False}, "calm piano", out,
                                  duration_seconds=2, on_progress=lines.append, **given)
        assert ok, msg
        sidecar = json.loads(out.with_suffix(".wav.json").read_text(encoding="utf-8"))
        return sent[-1], " ".join(lines), sidecar
    return run


def _values(request):
    return [request["inference_steps"], request["guidance_scale"], request["shift"]]


@pytest.mark.parametrize("case", sorted(FILES))
def test_the_engine_gets_the_values_of_the_model(song, tmp_path, case):
    name, meta, turbo = FILES[case]
    request, lines, sidecar = song(_gguf(tmp_path / name, **meta))
    want = FULL if turbo is False else TURBO
    assert _values(request) == want
    assert f"{want[0]} steps, CFG {want[1]:g}, shift 3" in lines
    assert ("does not say" in lines) is (turbo is None)
    assert sidecar["model"] == name
    assert sidecar["used"] == dict(zip(("steps", "cfg", "shift"), want, strict=True))
    assert not {"steps", "cfg", "shift"} & set(sidecar)


@pytest.mark.parametrize("given", [{"steps": 20}, {"cfg": 3.0}, {"shift": 1.0}])
def test_each_value_the_person_sets_wins_alone(song, tmp_path, given):
    request, _lines, sidecar = song(_gguf(tmp_path / "base.gguf"), **given)
    want = {"steps": 50, "cfg": 7.0, "shift": 3.0, **given}
    assert _values(request) == list(want.values())
    assert {k: sidecar[k] for k in ("steps", "cfg", "shift") if k in sidecar} == given


def test_a_damaged_file_goes_by_its_name(tmp_path):
    (tmp_path / "x-sft.gguf").write_bytes(b"GGUF")
    assert sampling.is_turbo(tmp_path / "x-sft.gguf") is False
    assert sampling.is_turbo(tmp_path / "missing.gguf") is None


@pytest.mark.parametrize("variant,config,turbo", [
    ("base", None, False), ("turbo", None, True), ("", False, False), ("", True, True), ("", None, None)])
@pytest.mark.parametrize("as_folder", [False, True])
def test_a_safetensors_model_given_as_a_path_shows_its_kind(tmp_path, variant, config, turbo,
                                                            as_folder):
    from tests.test_acestep15_convert import _official
    folder = tmp_path / "song-model"
    _official(folder)
    (folder / "config.json").unlink(missing_ok=True)
    if config is not None:
        (folder / "config.json").write_text(json.dumps(
            {"model_type": "acestep", "hidden_size": 2048, "is_turbo": config}), encoding="utf-8")
    value = folder if as_folder else next(folder.glob("*.safetensors"))
    assert native_models._is_turbo(str(value), variant) is turbo


@pytest.mark.parametrize("dit,turbo", [("", True), ("mybase", False), ("myturbo", True)])
def test_the_page_gets_the_values_and_the_kind_of_each_model(tmp_path, dit, turbo):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from localm.config import REGISTRY_FILE
    reg = {name: {"path": str(_gguf(tmp_path / f"{name}.gguf", **{"acestep.is_turbo": kind})),
                  "model_type": "diffusion-unet", "architecture": "acestep-dit"}
           for name, kind in (("mybase", False), ("myturbo", True))}
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps(reg), encoding="utf-8")
    app = FastAPI()
    app.include_router(native_models.make_music_router(
        SimpleNamespace(settings=lambda cfg: {"native": {"dit": dit}})))
    data = TestClient(app).get("/api/music/native-models").json()
    assert {r["name"]: r["turbo"] for r in data["components"]["dit"]} == {
        "mybase": False, "myturbo": True}
    assert data["current_turbo"] is turbo
    assert data["values"] == {"turbo": sampling.TURBO, "base": sampling.FULL}
