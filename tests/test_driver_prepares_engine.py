# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/backend?loading=<model> says whether the NVIDIA driver compiles the installed engine
for this machine's card, which is what makes a first load take longer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import localm.setup_llama as sl
from localm import config, hwdetect
from localm.plugins.gui.web import attach_gui
from localm.setup_llama import pins, runtime_dir


@pytest.fixture
def ask(monkeypatch, tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    (tmp_path / "hf").mkdir()
    monkeypatch.setattr(config, "load_registry", lambda: {
        "gguf": {"path": str(tmp_path / "m.gguf")}, "hf": {"path": str(tmp_path / "hf")}})
    monkeypatch.setattr(sl, "_platform_key", lambda: "win32")
    monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "detect", lambda: hwdetect.Detection(vendors=["nvidia"]))

    def make(line, caps, driver="13.5", backend="cuda", loading="gguf"):
        (tmp_path / runtime_dir._BACKEND_MARKER).write_text(
            f"{backend} {pins._PINNED_TAG}" + (f" for={line}" if line else ""), encoding="utf-8")
        monkeypatch.setattr(sl, "runtime_in_use", lambda: {
            "dir": str(tmp_path), "source": "provisioned", "backend": backend})
        asked = []

        def preflight():
            asked.append(1)
            return sl.NvidiaInfo(present=True, cuda_capability=driver, capabilities=list(caps))
        monkeypatch.setattr(sl, "nvidia_preflight", preflight)
        app = FastAPI()
        attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=None, active_model=lambda: "")
        with TestClient(app) as client:
            r = client.get("/api/backend", params={"loading": loading} if loading else {})
        assert r.status_code == 200
        return SimpleNamespace(says=r.json()["driver_prepares_engine"], asked=len(asked))
    return make


@pytest.mark.parametrize("line, caps, says", [
    ("cuda-12", ["12.0"], True),              # also with a driver that would now get cuda-13
    ("cuda-13", ["12.0"], False), ("cuda-12", ["8.6"], False), ("cuda-12", ["7.5"], True),
    ("cuda-12", ["8.6", "7.5"], True), ("cuda-12", [], False), (None, ["12.0"], False),
    ("unheard-of", ["12.0"], False)])
def test_the_installed_build_and_the_card_decide(ask, line, caps, says):
    assert ask(line, caps).says is says


@pytest.mark.parametrize("over", [{"loading": ""}, {"loading": "hf"}, {"loading": "unknown"},
                                  {"backend": "vulkan"}])
def test_for_any_other_load_it_is_no_and_the_driver_is_not_asked(ask, over):
    got = ask("cuda-12", ["12.0"], **over)
    assert (got.says, got.asked) == (False, 0)
