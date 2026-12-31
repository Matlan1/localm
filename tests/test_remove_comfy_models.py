# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing a model that lies in the models folder of localm's ComfyUI
(``<data dir>/comfyui-models``) deletes its file, as in localm's models folder."""

from pathlib import Path

import pytest

import localm.model_manager as mm
from localm import models_folder
from localm.config import update_registry


@pytest.fixture
def data(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    (folder / "models").mkdir(parents=True)
    monkeypatch.setattr(mm, "MODELS_DIR", folder / "models")
    return folder


def _listed(name: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights")
    update_registry(lambda reg: reg.update(
        {name: {"path": str(path.resolve()), "source": "civitai:1", "model_type": "lora"}}))
    return path


def test_removing_a_model_in_the_comfyui_models_folder_deletes_its_file(data):
    path = _listed("l", data / "comfyui-models" / "loras" / "l.safetensors")
    assert [item.deletes for item in mm.plan_removal(["l"])] == [True]
    mm.remove_models(["l"])
    assert not path.exists()


def test_a_comfyui_models_folder_that_is_a_link_keeps_its_files(data, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    try:
        (data / "comfyui-models").symlink_to(elsewhere, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"links cannot be made here ({exc})")
    path = _listed("l", data / "comfyui-models" / "loras" / "l.safetensors")
    mm.remove_models(["l"])
    assert path.exists()


def test_it_stays_localms_when_the_models_folder_became_a_link(data, monkeypatch):
    monkeypatch.setattr(models_folder, "became_link", lambda home: True)
    path = _listed("l", data / "comfyui-models" / "loras" / "l.safetensors")
    mm.remove_models(["l"])
    assert not path.exists()


def test_a_folder_beside_it_is_still_not_localms(data):
    path = _listed("l", data / "comfyui-models-old" / "l.safetensors")
    mm.remove_models(["l"])
    assert path.exists()


def test_a_folder_mounted_below_it_keeps_its_files(data, monkeypatch):
    path = _listed("l", data / "comfyui-models" / "loras" / "l.safetensors")
    mounted = path.parent.resolve()
    real = models_folder.is_link
    monkeypatch.setattr(models_folder, "is_link",
                        lambda folder: Path(folder) == mounted or real(folder))
    mm.remove_models(["l"])
    assert path.exists()
