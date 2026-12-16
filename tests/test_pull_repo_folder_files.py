# SPDX-License-Identifier: AGPL-3.0-or-later
"""A file pulled from a folder of a Hugging Face repository never replaces another file
of the same name: a file of a layout name (``config.json``, ``model.safetensors``, ...)
keeps its repository folder, and so does any file whose name in the models folder holds
another file. Each gets its own registry entry. The hub is a fake; the pull, the
hashing and the registry are the real code."""

from __future__ import annotations

import hashlib

from localm import model_manager as mm
from tests import test_pull_file_safety as _safety

home, hub = _safety.home, _safety.hub

REPO = "ACE-Step/ACE-Step-v1-3.5B"
FOLDER = "ACE-Step__ACE-Step-v1-3.5B"
VOCODER_CFG = b'{"_class_name": "ADaMoSHiFiGANV1"}'
DCAE_CFG = b'{"_class_name": "AutoencoderDC", "in_channels": 2}'


def _pull(remote: str, name=None, **kw):
    kw.setdefault("model_type", "vae")
    return mm._pull_gguf_file(f"{REPO}:{remote}", name, **kw)


def _entries() -> dict:
    return {n: e["path"] for n, e in mm.load_registry().items()}


def test_two_files_of_one_name_from_two_folders_both_stay_with_their_own_entries(hub):
    hub.files["music_vocoder/config.json"] = VOCODER_CFG
    hub.files["music_dcae_f8c8/config.json"] = DCAE_CFG
    hub.undigested.update({"music_vocoder/config.json", "music_dcae_f8c8/config.json"})
    assert _pull("music_vocoder/config.json") is True
    assert _pull("music_dcae_f8c8/config.json") is True
    vocoder = hub.models / FOLDER / "music_vocoder" / "config.json"
    dcae = hub.models / FOLDER / "music_dcae_f8c8" / "config.json"
    assert vocoder.read_bytes() == VOCODER_CFG and dcae.read_bytes() == DCAE_CFG
    assert not (hub.models / "config.json").exists()
    assert _entries() == {"music_vocoder-config": str(vocoder),
                          "music_dcae_f8c8-config": str(dcae)}
    assert _pull("music_vocoder/config.json") is True
    assert vocoder.read_bytes() == VOCODER_CFG and len(_entries()) == 2


def test_a_weights_file_keeps_its_folder_and_takes_the_folder_name(hub):
    data = b"weights" * 100
    hub.files["music_vocoder/diffusion_pytorch_model.safetensors"] = data
    assert _pull("music_vocoder/diffusion_pytorch_model.safetensors") is True
    path = hub.models / FOLDER / "music_vocoder" / "diffusion_pytorch_model.safetensors"
    assert path.read_bytes() == data
    assert mm.load_registry()["music_vocoder"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert _pull("music_vocoder/diffusion_pytorch_model.safetensors") is True
    assert hub.calls == 1


def test_a_free_distinct_name_still_lands_in_the_models_folder(hub):
    hub.files["all_in_one/ace_step_v1_3.5b.safetensors"] = b"aio" * 50
    assert _pull("all_in_one/ace_step_v1_3.5b.safetensors") is True
    assert _entries() == {"ace_step_v1_3.5b.safetensors":
                          str(hub.models / "ace_step_v1_3.5b.safetensors")}
    assert _pull("all_in_one/ace_step_v1_3.5b.safetensors") is True and hub.calls == 1


def test_a_distinct_name_held_by_another_file_goes_to_the_repo_folder_and_leaves_it(hub):
    theirs = hub.models / "umt5.safetensors"
    theirs.write_bytes(b"someone else's file")
    mm._register("theirs", theirs, "local", model_type="text-encoder")
    hub.files["text/umt5.safetensors"] = b"the repo's file" * 20
    assert _pull("text/umt5.safetensors") is True
    mine = hub.models / FOLDER / "text" / "umt5.safetensors"
    assert theirs.read_bytes() == b"someone else's file"
    assert mine.read_bytes() == b"the repo's file" * 20
    assert _entries() == {"theirs": str(theirs), "text-umt5": str(mine)}
