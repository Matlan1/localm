# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ComfyUI of the person's own and the models LocaLM downloads for it: the file
that names the folders, the link in its custom_nodes, the start command and LocaLM's
start script, that every place that saves these settings keeps the link
where they say, and what is asked before a download that ComfyUI would not find
(localm.media.comfy_own, localm.model_manager.comfy_place)."""

import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import comfy_link
from localm.media import comfy_client, comfy_own
from localm.media import managed_comfy as mc

URL = "http://127.0.0.1:8188"


@pytest.fixture(autouse=True)
def _nothing_runs(monkeypatch):
    """No ComfyUI answers and none is remembered, whatever runs on this machine."""
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda *a, **k: None)
    monkeypatch.delenv("FLUX_API_URL", raising=False)
    held = (comfy_client._spawned_procs, comfy_client._confirmed_alive)
    for store in held:
        store.clear()
    yield
    for store in held:
        store.clear()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "data"
    h.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


def _comfy(folder: Path, nodes: bool = True) -> Path:
    """A stand-in ComfyUI checkout in *folder*."""
    folder.mkdir(parents=True)
    (folder / "main.py").write_text("", encoding="utf-8")
    if nodes:
        (folder / "custom_nodes").mkdir()
    return folder


def _link(comfy: Path) -> Path:
    return comfy / "custom_nodes" / "localm_model_paths"


def _save(**values) -> dict:
    cfg.update_config(lambda c: c.update(values))
    return cfg.load_config()


def _managed() -> None:
    """Make LocaLM's own ComfyUI count as installed."""
    from localm.media.managed_comfy_provision import MARKER_FILENAME
    paths = mc.managed_comfy_paths()
    paths.venv_python.parent.mkdir(parents=True)
    for file in (paths.main_py, paths.venv_python, paths.root / MARKER_FILENAME):
        file.write_text("{}", encoding="utf-8")
    assert mc.is_managed_comfy_installed()


# ------------------------------ the paths file ------------------------------ #

def test_the_paths_file_names_localms_folders_and_not_their_own(home, tmp_path):
    import yaml
    comfy = _comfy(tmp_path / "it's ComfyUI")
    mine, theirs = tmp_path / "my loras", comfy / "models" / "loras"
    for folder in (mine, theirs):
        folder.mkdir(parents=True)
        (folder / "x.safetensors").write_bytes(b"x")
    cfg.save_registry({
        "a": {"path": str(mine / "x.safetensors"), "model_type": "lora", "source": "local"},
        "b": {"path": str(theirs / "x.safetensors"), "model_type": "lora", "source": "local"}})

    file = comfy_own.write_paths_file(_save(comfy_workdir=str(comfy)))

    assert file == home / "localm_model_paths.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    assert data["localm_models"]["base_path"] == str(home / "comfyui-models")
    assert set(mc._MODEL_FOLDER_TYPES) <= set(data["localm_models"])
    assert data["localm_registered"]["loras"].splitlines() == [str(mine)]


def test_with_two_comfyuis_each_is_told_about_the_others_models(home, tmp_path):
    import yaml
    first, second = _comfy(tmp_path / "one"), _comfy(tmp_path / "two")
    kept = first / "models" / "loras"
    kept.mkdir(parents=True)
    (kept / "x.safetensors").write_bytes(b"x")
    cfg.save_registry({"a": {"path": str(kept / "x.safetensors"), "model_type": "lora", "source": "local"}})
    settings = _save(comfy_workdir=str(first), plugins={"music": {"comfy": {"workdir": str(second)}}})

    data = yaml.safe_load(comfy_own.write_paths_file(settings).read_text(encoding="utf-8"))

    assert data["localm_registered"]["loras"].splitlines() == [str(kept)]


def test_a_write_that_breaks_off_leaves_the_whole_earlier_file(home, tmp_path, monkeypatch):
    settings = _save(comfy_workdir=str(_comfy(tmp_path / "c")))
    file = home / "localm_model_paths.yaml"
    before = b"earlier: whole\n"
    file.write_bytes(before)

    def _breaks_off(self, target):
        raise OSError("no space")
    with monkeypatch.context() as m:
        m.setattr(Path, "replace", _breaks_off)
        with pytest.raises(OSError, match="no space"):
            comfy_own.write_paths_file(settings)
    assert file.read_bytes() == before
    assert not list(home.glob("*.tmp"))


# --------------------------------- the link --------------------------------- #

def test_choosing_changing_back_and_changing_the_folder_moves_the_link(home, tmp_path):
    first, second = _comfy(tmp_path / "one"), _comfy(tmp_path / "two" / "ComfyUI")
    _save(comfy_workdir=str(first), comfy_downloads="link")
    assert comfy_own.sync_link().added
    assert {p.name for p in _link(first).iterdir()} == {"__init__.py", "prestartup_script.py"}
    assert (home / "localm_model_paths.yaml").is_file()

    again = comfy_own.sync_link()
    assert (again.added, again.linked, again.problems) == (False, True, [])

    # The portable package: the folder set is the one above ComfyUI's own.
    _save(comfy_workdir=str(second.parent))
    assert comfy_own.sync_link().added
    assert not _link(first).exists() and _link(second).is_dir()

    _save(comfy_downloads="comfyui")
    assert comfy_own.sync_link().problems == []
    assert not _link(second).exists() and (second / "custom_nodes").is_dir()

    _save(comfy_downloads="link")
    comfy_own.sync_link()
    assert _link(second).is_dir()
    _save(comfy_workdir=None)
    comfy_own.sync_link()
    assert not _link(second).exists()


def test_a_plugins_own_comfyui_gets_a_link_too(home, tmp_path):
    shared, music = _comfy(tmp_path / "shared"), _comfy(tmp_path / "music")
    _save(comfy_workdir=str(shared), comfy_downloads="link",
          plugins={"music": {"comfy": {"workdir": str(music)}}})
    comfy_own.sync_link()
    assert _link(shared).is_dir() and _link(music).is_dir()


def _run_start_file(comfy: Path, monkeypatch) -> list:
    """What the link's start file hands to ComfyUI's own loader."""
    loaded: list = []
    extra = types.ModuleType("utils.extra_config")
    extra.load_extra_path_config = loaded.append
    monkeypatch.setitem(sys.modules, "utils", types.ModuleType("utils"))
    monkeypatch.setitem(sys.modules, "utils.extra_config", extra)
    runpy.run_path(str(_link(comfy) / "prestartup_script.py"))
    assert runpy.run_path(str(_link(comfy) / "__init__.py"))["NODE_CLASS_MAPPINGS"] == {}
    return loaded


def test_the_link_loads_the_paths_file_and_nothing_once_localm_is_gone(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_downloads="link")
    comfy_own.sync_link()
    assert _run_start_file(comfy, monkeypatch) == [str(home / "localm_model_paths.yaml")]
    (home / "localm_model_paths.yaml").unlink()
    assert _run_start_file(comfy, monkeypatch) == []


def test_removing_the_link_keeps_what_others_put_there(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_downloads="link")
    comfy_own.sync_link()
    cache = _link(comfy) / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-312.pyc").write_bytes(b"")
    (_link(comfy) / "note.txt").write_text("mine", encoding="utf-8")
    assert comfy_own.remove_link(comfy, home) is True
    assert [p.name for p in _link(comfy).iterdir()] == ["note.txt"]


def test_a_link_of_another_data_folder_stays_while_that_folder_is_there(home, tmp_path):
    comfy, other = _comfy(tmp_path / "c"), tmp_path / "other data"
    other.mkdir()
    comfy_own.write_link(comfy, other)
    text = (_link(comfy) / "prestartup_script.py").read_text(encoding="utf-8")
    before = _save(comfy_workdir=str(comfy))

    refusal, _result = comfy_own.try_choice(before, {**before, "comfy_downloads": "link"})
    assert "another LocaLM" in refusal and str(other) in refusal
    comfy_own.sync_link({**before, "comfy_downloads": "localm"})
    assert (_link(comfy) / "prestartup_script.py").read_text(encoding="utf-8") == text

    other.rmdir()
    refusal, result = comfy_own.try_choice(before, {**before, "comfy_downloads": "link"})
    assert refusal == "" and result.added
    assert comfy_own.link_owner(comfy) == str(home)


def test_a_write_that_breaks_off_leaves_no_half_link(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "c")
    before = _save(comfy_workdir=str(comfy))
    real = comfy_link.atomic_write

    def _second_fails(path, data, **kw):
        if Path(path).name == "prestartup_script.py":
            raise PermissionError("access denied")
        real(path, data, **kw)
    monkeypatch.setattr(comfy_link, "atomic_write", _second_fails)
    refusal, _result = comfy_own.try_choice(before, {**before, "comfy_downloads": "link"})
    assert refusal.startswith("The setting was not saved: ") and "access denied" in refusal
    assert not _link(comfy).exists()


def test_a_link_that_cannot_be_removed_is_said_and_tried_again(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_downloads="link")
    comfy_own.sync_link()
    settings = _save(comfy_downloads="localm", comfy_workdir=None)

    def _in_use(*a):
        raise PermissionError("in use")
    with monkeypatch.context() as m:
        m.setattr(comfy_own, "remove_link", _in_use)
        [problem] = comfy_own.sync_link(settings).problems
        assert "could not be removed" in problem and "in use" in problem
    assert comfy_own.sync_link(settings).problems == []
    assert not _link(comfy).exists()


def test_while_localms_own_comfyui_is_in_use_none_of_it_applies(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _managed()
    settings = _save(comfy_workdir=str(comfy), comfy_downloads="link")
    comfy_own.sync_link()
    assert not _link(comfy).exists()
    assert mc.comfy_models_dest_dir("vae", {**settings, "comfy_downloads": "comfyui"}) == (
        home / "comfyui-models" / "vae")
    assert "localm_model_paths" not in mc.managed_comfy_launch_cmd()


def test_localms_own_comfyui_reads_a_portable_ones_models(home, tmp_path):
    comfy = _comfy(tmp_path / "portable" / "ComfyUI")
    (comfy / "extra_model_paths.yaml").write_text("more:\n  loras: L\n", encoding="utf-8")
    settings = _save(comfy_workdir=str(comfy.parent))
    text = mc.render_extra_model_paths(settings)
    assert f"base_path: '{comfy / 'models'}'" in text
    assert "user_extra_more:" in text


def test_a_scan_finds_the_models_of_a_portable_comfyui(home, tmp_path):
    from localm.model_manager.scan import _resolve_scan_models_paths
    comfy = _comfy(tmp_path / "portable" / "ComfyUI")
    (comfy / "models").mkdir()
    _save(comfy_workdir=str(comfy.parent))
    assert _resolve_scan_models_paths(None) == [comfy / "models"]


def _models_beside(tmp_path: Path) -> Path:
    """A folder with ComfyUI in ``ComfyUI`` and models both in there and in ``models``."""
    comfy = _comfy(tmp_path / "AI" / "ComfyUI")
    for file in (comfy / "models" / "vae" / "inside.safetensors", comfy.parent / "models" / "loras" / "beside.safetensors"):
        file.parent.mkdir(parents=True)
        file.write_bytes(b"x")
    return comfy.parent


def test_an_import_finds_the_models_in_comfyui_and_beside_it(home, tmp_path, monkeypatch):
    from localm.model_manager import scan
    monkeypatch.setattr(scan, "comfy_object_info", lambda url: {
        "LoraLoader": {"input": {"required": {"lora_name": [["beside.safetensors", "inside.safetensors"]]}}}})
    monkeypatch.setattr(scan, "model_type_for_node", lambda node: "controlnet")
    top = _models_beside(tmp_path)
    assert scan.preview_comfy_models(workdir=str(top)).counts == {"controlnet": 2}
    assert scan.scan_comfy_models(workdir=str(top)).added == 2
    assert sorted(Path(e["path"]).name for e in cfg.load_registry().values()) == [
        "beside.safetensors", "inside.safetensors"]
    # ComfyUI's own folder without models: those beside it are still found.
    shutil.rmtree(top / "ComfyUI" / "models")
    assert scan._resolve_scan_models_paths(str(top)) == [top / "models"]


def _alias(target: Path, link: Path) -> Path:
    """A second way, *link*, to the folder *target*."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)
    return link


def test_an_import_takes_a_shared_models_folder_once(home, tmp_path, monkeypatch):
    from localm.model_manager import scan
    monkeypatch.setattr(scan, "comfy_object_info", lambda url: None)
    top = _models_beside(tmp_path)
    shutil.rmtree(top / "ComfyUI" / "models")
    _alias(top / "models", top / "ComfyUI" / "models")
    assert scan.scan_comfy_models(workdir=str(top)).added == 1


def test_models_beside_comfyui_are_named_to_localms_own_and_to_theirs(home, tmp_path):
    import yaml
    top = _models_beside(tmp_path)
    cfg.save_registry({"a": {"path": str(top / "models" / "loras" / "beside.safetensors"), "model_type": "lora",
                             "source": "local"}})
    settings = _save(comfy_workdir=str(top))
    text = mc.render_extra_model_paths(settings)
    data = yaml.safe_load(text)
    assert data["user_comfyui"]["base_path"] == str(top / "ComfyUI" / "models")
    assert data["user_comfyui_beside"]["base_path"] == str(top / "models")
    assert mc._hand_added_sections(text) == []
    theirs = yaml.safe_load(comfy_own.write_paths_file(settings).read_text(encoding="utf-8"))
    assert theirs["localm_registered"]["loras"].splitlines() == [str(top / "models" / "loras")]
    # Downloads into it go where that ComfyUI always looks.
    assert mc.comfy_models_dest_dir("vae", {**settings, "comfy_downloads": "comfyui"}) == top / "ComfyUI" / "models" / "vae"


def test_a_link_for_a_comfyui_on_the_network_is_refused(home, tmp_path):
    far = r"\\192.0.2.7\comfy"
    before = _save(comfy_workdir=far)
    refusal, _result = comfy_own.try_choice(before, {**before, "comfy_downloads": "link"})
    assert refusal == ("The setting was not saved: The ComfyUI folder " + far
                       + " is on the network, so no link was added there.")
    # Beside one that takes the link it is said.
    near = _comfy(tmp_path / "near")
    plugins = {"music": {"comfy": {"workdir": str(near)}}}
    refusal, result = comfy_own.try_choice(before, {**before, "comfy_downloads": "link", "plugins": plugins})
    assert refusal == "" and result.added and "on the network" in " ".join(result.problems)
    assert comfy_own.sync_link({**before, "comfy_downloads": "localm"}).problems == []


@pytest.mark.parametrize("line", [r'DATA_FOLDER = "C:\Users\me"', 'DATA_FOLDER = "a", "b"', 'DATA_FOLDER = "a" + "b"'])
def test_a_link_changed_by_hand_is_said_and_stops_nothing(home, tmp_path, line):
    comfy = _comfy(tmp_path / "c")
    _link(comfy).mkdir()
    (_link(comfy) / "prestartup_script.py").write_text(line + "\n", encoding="utf-8")
    settings = _save(comfy_workdir=str(comfy), comfy_downloads="link")
    said: list = []
    assert comfy_client._prepare_own_comfy("docker start comfyui", str(comfy), settings, said.append) == (
        "docker start comfyui")
    assert "cannot be read" in " ".join(map(str, said))
    with pytest.raises(OSError, match="cannot be read"):
        comfy_own.remove_link(comfy, home)


def test_the_same_comfyui_by_another_path_keeps_its_link(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    alias = _alias(comfy, tmp_path / "alias")
    _save(comfy_workdir=str(comfy), comfy_downloads="link")
    assert comfy_own.sync_link().added
    _save(comfy_workdir=str(alias))
    again = comfy_own.sync_link()
    assert (again.linked, again.problems) == (True, []) and _link(comfy).is_dir()
    assert comfy_link.read_state(home)["links"] == [str(alias)]
    assert comfy_own.own_folders({**cfg.load_config(), "plugins": {"music": {"comfy": {"workdir": str(comfy)}}}}) == [
        str(alias)]


def test_the_same_data_folder_by_another_path_owns_the_link(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    comfy_link.write_link(comfy, _alias(home, tmp_path / "data alias"))
    assert comfy_own.sync_link(_save(comfy_workdir=str(comfy), comfy_downloads="link")).problems == []
    comfy_link.write_link(comfy, tmp_path / "data alias")
    assert comfy_link.remove_link(comfy, home) is True


# --------------------------- every way it is saved --------------------------- #

def _cli(*args):
    from localm.cli import main
    return CliRunner().invoke(main, list(args))


def test_the_config_command_adds_the_link_and_says_from_when(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy))
    result = _cli("config", "comfy_downloads", "link")
    assert result.exit_code == 0 and "from its next start" in " ".join(result.output.split())
    assert _link(comfy).is_dir()


def test_without_custom_nodes_the_link_is_refused_and_not_saved(home, tmp_path):
    comfy = _comfy(tmp_path / "c", nodes=False)
    _save(comfy_workdir=str(comfy))
    result = _cli("config", "comfy_downloads", "link")
    assert result.exit_code != 0
    assert "There is no custom_nodes folder in" in " ".join(result.output.split())
    assert cfg.load_config()["comfy_downloads"] == "localm"
    assert not (comfy / "custom_nodes").exists()


def test_the_plugin_config_command_moves_the_link(home, tmp_path):
    first, second = _comfy(tmp_path / "one"), _comfy(tmp_path / "two")
    _save(comfy_downloads="link", plugins={"image": {"comfy": {"workdir": str(first)}}})
    comfy_own.sync_link()
    assert _cli("plugin", "config", "image", "workdir", str(second)).exit_code == 0
    assert not _link(first).exists() and _link(second).is_dir()


@pytest.fixture
def client(home):
    from localm.inference.http_server import create_app
    app = create_app(None)
    with TestClient(app) as c:
        c.headers["Authorization"] = f"Bearer {app.state.shell_token}"
        yield c


def test_the_settings_page_adds_moves_and_removes_the_link(client, tmp_path):
    first, second = _comfy(tmp_path / "one"), _comfy(tmp_path / "two")
    _save(comfy_workdir=str(first))
    r = client.patch("/v1/config", json={"comfy_downloads": "link"})
    assert r.status_code == 200 and r.json()["comfy_link_added"] is True
    assert _link(first).is_dir()

    r = client.post("/v1/media/config/image", json={"workdir": str(second)})
    assert r.status_code == 200 and r.json()["comfy_link_added"] is True
    assert _link(second).is_dir()

    r = client.patch("/v1/config", json={"comfy_downloads": "localm"})
    assert r.status_code == 200 and "comfy_link_added" not in r.json()
    assert not _link(first).exists() and not _link(second).exists()


def test_a_choice_that_cannot_be_carried_out_is_not_saved_on_the_page(client, tmp_path):
    _save(comfy_workdir=str(_comfy(tmp_path / "c", nodes=False)))
    r = client.patch("/v1/config", json={"comfy_downloads": "link", "max_tokens": 321})
    assert r.status_code == 400 and "custom_nodes" in r.json()["detail"]
    stored = cfg.load_config()
    assert stored["comfy_downloads"] == "localm" and stored["max_tokens"] != 321


def test_a_new_comfyui_folder_that_takes_no_link_is_saved_and_said(client, tmp_path):
    first, bare = _comfy(tmp_path / "one"), _comfy(tmp_path / "bare", nodes=False)
    _save(comfy_workdir=str(first))
    client.patch("/v1/config", json={"comfy_downloads": "link"})
    r = client.patch("/v1/config", json={"comfy_workdir": str(bare)})
    assert r.status_code == 200 and "custom_nodes" in " ".join(r.json()["warnings"])
    assert not _link(first).exists()


def test_the_page_learns_which_own_comfyui_is_used_for_what(client, tmp_path):
    shared, music = _comfy(tmp_path / "shared"), _comfy(tmp_path / "music")

    def asked():
        return client.get("/v1/media/config").json()["own_comfy"]
    assert asked() == []
    _save(comfy_workdir=str(shared), plugins={"music": {"comfy": {"workdir": str(music)}}})
    assert asked() == [{"folder": str(shared), "plugins": ["image", "video"], "can_be_told": False,
                        "elsewhere": False},
                       {"folder": str(music), "plugins": ["music"], "can_be_told": False, "elsewhere": False}]
    r = client.post("/v1/media/config/music", json={"launch_cmd": "python main.py"})
    assert [own["can_be_told"] for own in r.json()["own_comfy"]] == [False, True]
    assert r.json()["own_comfy"] == asked()
    r = client.post("/v1/media/config/music", json={"workdir": ""})
    # One of the three starts it in a way that takes no folder.
    assert r.json()["own_comfy"] == [
        {"folder": str(shared), "plugins": ["image", "music", "video"], "can_be_told": False, "elsewhere": False}]
    # One of them on another computer stands apart.
    r = client.post("/v1/media/config/music", json={"api_url": FAR})
    assert [(own["plugins"], own["elsewhere"]) for own in r.json()["own_comfy"]] == [
        (["image", "video"], False), (["music"], True)]
    client.post("/v1/media/config/music", json={"api_url": ""})
    _managed()
    assert asked() == []


def test_a_folder_on_the_network_is_not_looked_into_for_the_page(home, monkeypatch):
    from localm.media import comfy_client
    looked = []
    monkeypatch.setattr(comfy_client, "discover_launch_cmd", lambda folder: looked.append(folder))
    cfg = _save(comfy_workdir=r"\\192.0.2.7\comfy")
    assert [own["can_be_told"] for own in comfy_own.own_comfys(cfg)] == [True] and not looked


def test_a_key_that_is_not_the_owners_is_not_told_the_folder(client, tmp_path):
    from localm import auth, scopes
    _save(comfy_workdir=str(_comfy(tmp_path / "c")))
    auth.set_api_key("owner-secret-own-comfy-1")
    reader = auth.create_key("reader", [scopes.CONFIG_READ])["key"]
    r = client.get("/v1/media/config", headers={"Authorization": f"Bearer {reader}"})
    assert r.status_code == 200 and r.json()["own_comfy"] == []


CANNOT = "cannot tell the ComfyUI in"
FAR = "http://192.0.2.7:8188"


def _elsewhere(comfy: Path) -> str:
    return f"The ComfyUI in {comfy} runs on another computer and does not find files in LocaLM's folder."


def test_a_comfyui_on_another_computer_is_said_to_be_one_and_gets_no_link(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    before = _save(comfy_workdir=str(comfy), comfy_api_url=FAR, comfy_downloads="comfyui")
    assert comfy_own.after_save(before, {**before, "comfy_downloads": "localm"}).not_told == [_elsewhere(comfy)]
    assert comfy_own.save_choice("link") == ("The setting was not saved: " + _elsewhere(comfy), [])
    assert not _link(comfy).exists() and cfg.load_config()["comfy_downloads"] == "comfyui"

    # A link from before it moved there goes, and one that is still there does not count.
    here = _save(comfy_api_url=URL, comfy_downloads="link")
    assert comfy_own.sync_link().added
    result = comfy_own.after_save(here, _save(comfy_api_url=FAR))
    assert result.problems == [_elsewhere(comfy)] and not _link(comfy).exists()
    comfy_link.write_link(comfy, home)
    assert comfy_own.will_offer(cfg.load_config()) is False


def test_a_folder_used_here_and_from_another_computer_keeps_its_link(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_downloads="link", plugins={"video": {"comfy": {"api_url": FAR}}})
    result = comfy_own.sync_link()
    assert result.added and result.problems == []
    assert comfy_own.will_offer(cfg.load_config(), "image") is True
    assert comfy_own.will_offer(cfg.load_config(), "video") is False


@pytest.mark.parametrize("settings, told", [
    ({"comfy_launch_cmd": "python main.py"}, True),
    ({"comfy_launch_cmd": "docker start comfyui"}, False),
    ({}, False),
    ({"comfy_launch_cmd": 'python "main.py'}, os.name == "nt"),
    ({"comfy_launch_cmd": "python main.py",
      "plugins": {"video": {"comfy": {"launch_cmd": "docker start comfyui"}}}}, False),
    ({"comfy_launch_cmd": "python main.py",
      "plugins": {"image": {"comfy": {"launch_cmd": "docker start comfyui"}}}}, False),
    ({"comfy_launch_cmd": "docker start comfyui",
      "plugins": {p: {"comfy": {"launch_cmd": "python main.py"}} for p in ("image", "music", "video")}}, True),
], ids=["python", "docker", "no start command", "open quote", "last plugin", "first plugin",
        "each plugin"])
def test_choosing_localms_folder_says_when_comfyui_cannot_be_told(home, tmp_path, settings, told):
    comfy = _comfy(tmp_path / "c")
    before = _save(comfy_workdir=str(comfy), comfy_downloads="comfyui", **settings)
    result = comfy_own.after_save(before, {**before, "comfy_downloads": "localm"})
    assert [str(comfy) in line and CANNOT in line for line in result.not_told] == ([] if told else [True])


@pytest.mark.parametrize("earlier", [True, False])
def test_the_start_script_in_the_folder_counts_as_it_is_at_the_start(home, tmp_path, earlier):
    comfy = _comfy(tmp_path / "c")
    if earlier:
        _earlier_launcher(comfy)
    else:
        (comfy / comfy_own.LAUNCHER_NAME).write_text("python main.py\n", encoding="utf-8")
    before = _save(comfy_workdir=str(comfy), comfy_downloads="comfyui")
    result = comfy_own.after_save(before, {**before, "comfy_downloads": "localm"})
    assert bool(result.not_told) is not earlier


def test_it_is_said_again_only_when_the_start_or_the_folder_changes(home, tmp_path):
    settings = _save(comfy_workdir=str(_comfy(tmp_path / "c")), comfy_downloads="localm",
                     comfy_launch_cmd="python main.py")
    for change, said in (({"max_tokens": 77}, False), ({"plugins": {"tts": {"voice": "x"}}}, False),
                         ({"comfy_launch_cmd": "docker start comfyui"}, True),
                         ({"comfy_api_url": "http://192.0.2.7:8188"}, True)):
        assert bool(comfy_own.after_save(settings, {**settings, **change}).not_told) is said, change
    docker = {**settings, "comfy_launch_cmd": "docker start comfyui"}
    assert comfy_own.after_save(docker, {**docker, "max_tokens": 77}).not_told == []
    assert comfy_own.after_save(docker, {**docker, "comfy_workdir": str(_comfy(tmp_path / "d"))}).not_told
    assert comfy_own.after_save(docker, {**docker, "comfy_downloads": "comfyui"}).not_told == []


def test_the_page_and_the_command_say_it(client, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_launch_cmd="docker start comfyui", comfy_downloads="comfyui")
    r = client.patch("/v1/config", json={"comfy_downloads": "localm"})
    assert r.status_code == 200 and CANNOT in " ".join(r.json()["warnings"])
    result = _cli("config", "comfy_launch_cmd", "podman start comfyui")
    assert result.exit_code == 0 and CANNOT in " ".join(result.output.split())


def test_only_the_owner_may_change_it():
    from localm.settings_schema import admin_only_keys
    assert "comfy_downloads" in admin_only_keys()


def test_uninstalling_takes_the_link_out_of_their_comfyui(tmp_path, monkeypatch):
    from localm import install_manifest as im
    monkeypatch.setattr(im, "running_from", lambda *a, **k: [])
    clone, comfy = tmp_path / "clone", _comfy(tmp_path / "c")
    clone.mkdir()
    data = im.prepare_data(clone, data_dir=str(tmp_path / "kept data"))
    comfy_own.write_link(comfy, data)
    (data / "comfy-own.json").write_text(json.dumps({"links": [str(comfy)]}), encoding="utf-8")

    planned = im.uninstall(clone, dry_run=True)
    assert str(_link(comfy)) in planned["removed"] and _link(comfy).is_dir()
    report = im.uninstall(clone)
    assert str(_link(comfy)) in report["removed"]
    assert not _link(comfy).exists() and (comfy / "custom_nodes").is_dir()
    assert data.is_dir()


def test_the_uninstaller_reads_the_links_with_the_standard_library_only():
    code = ("import sys, localm.comfy_link as c; c.read_state('nowhere'); "
            "print([m for m in ('requests', 'fastapi', 'localm.config', 'localm.media') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "[]", out.stderr


# ------------------------------ the start command ------------------------------ #

def _script(folder: Path, body: str) -> Path:
    name = "start.bat" if os.name == "nt" else "start.sh"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(body, encoding="utf-8")
    return folder / name


ALL = "%*" if os.name == "nt" else '"$@"'
COMMENT = "rem " if os.name == "nt" else "# "


@pytest.mark.parametrize("body, passes", [
    (f"python main.py {ALL}\n", True),
    ("python main.py\n", False),
    (f"{COMMENT}python main.py {ALL}\npython main.py\n", False),
], ids=["passes them on", "drops them", "only in a comment"])
def test_a_script_passes_arguments_on_only_when_it_says_so(tmp_path, body, passes):
    script = _script(tmp_path / "a b", body)
    assert comfy_own.passes_arguments(f'"{script}" --port 8188') is passes
    assert comfy_own.passes_arguments(script.name, str(script.parent)) is passes


_BATCH_BODIES = [("echo %*\npython main.py\n", False), ("python main.py ^\n  --port 1 ^\n  %*\n", True),
                 ("python main.py & echo %*\n", False)]
_SHELL_BODIES = [('echo "$@"\npython main.py\n', False), ('python main.py \\\n  --port 1 \\\n  "$@"\n', True),
                 ("python main.py $@\n", False), ('python main.py "${@}"\n', True),
                 ('python main.py  # "$@"\n', False)]


@pytest.mark.parametrize("name, body, passes",
                         [("s.bat", *case) for case in _BATCH_BODIES] + [("s.sh", *case) for case in _SHELL_BODIES])
def test_only_the_command_that_starts_main_py_counts_and_only_quoted(tmp_path, name, body, passes):
    (tmp_path / name).write_text(body, encoding="utf-8")
    assert comfy_own._script_passes_on(tmp_path / name) is passes


def _earlier_launcher(comfy: Path) -> Path:
    """The start script LocaLM 0.3.8 wrote into *comfy*, byte for byte."""
    script = comfy / comfy_own.LAUNCHER_NAME
    if os.name == "nt":
        script.write_bytes(b'@echo off\r\r\ncd /d "%~dp0"\r\r\nif exist venv\\Scripts\\activate '
                           b'(call venv\\Scripts\\activate)\r\r\npython main.py\r\r\npause\r\r\n')
    else:
        script.write_bytes(b'#!/bin/bash\ncd "$(dirname "$0")"\n[ -f venv/bin/activate ] && '
                           b'source venv/bin/activate\npython3 main.py\n')
        script.chmod(0o750)
    return script


def test_a_start_script_of_an_earlier_localm_is_renewed_before_the_start(home, tmp_path):
    comfy = _comfy(tmp_path / "my comfy")
    script = _earlier_launcher(comfy)
    mode = script.stat().st_mode
    settings = _save(comfy_workdir=str(comfy), comfy_downloads="localm")

    command = comfy_client._prepare_own_comfy(f'"{script}"', str(comfy), settings, lambda line: None)

    assert "--extra-model-paths-config" in command
    assert comfy_own._script_passes_on(script) and script.stat().st_mode == mode
    assert b"\r\r" not in script.read_bytes()


def test_a_start_script_the_person_changed_stays(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    script = _earlier_launcher(comfy)
    script.write_bytes(script.read_bytes().replace(b"main.py", b"main.py --lowvram"))
    before = script.read_bytes()
    settings = _save(comfy_workdir=str(comfy), comfy_downloads="localm")
    command = f'"{script}"'
    assert comfy_client._prepare_own_comfy(command, str(comfy), settings, lambda line: None) == command
    assert script.read_bytes() == before


def test_a_start_script_that_cannot_be_renewed_is_said_and_gets_no_argument(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "c")
    script = _earlier_launcher(comfy)

    def _denied(*a):
        raise PermissionError("read-only")
    monkeypatch.setattr(comfy_own, "replace_file", _denied)
    said: list = []
    command = f'"{script}"'
    settings = _save(comfy_workdir=str(comfy), comfy_downloads="localm")
    assert comfy_client._prepare_own_comfy(command, str(comfy), settings, said.append) == command
    assert any("brought up to date" in line and "read-only" in line for line in said)


@pytest.mark.parametrize("command, passes", [
    ("python main.py", True),
    ('"python3.12" -s -X utf8 ComfyUI/main.py --port 8188', True),
    ("   ", False),
    ("docker start comfyui", False),
    ("docker run image python main.py", False),
    ("python -m comfy main.py", False),
    ("python -c pass main.py", False),
    ("python launch.py", False),
])
def test_only_a_known_command_takes_an_argument(command, passes):
    assert comfy_own.passes_arguments(command) is passes


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe reads these signs")
def test_an_argument_is_not_added_behind_a_second_command():
    assert comfy_own.passes_arguments("python main.py & echo done") is False


def _start(tmp_path: Path, **settings) -> list:
    """Start a stand-in ComfyUI whose main.py writes down its arguments, and return them."""
    comfy = _comfy(tmp_path / "my comfy")
    (comfy / "main.py").write_text(
        "import json, sys\njson.dump(sys.argv[1:], open('argv.json', 'w'))\nsys.exit(3)\n",
        encoding="utf-8")
    _save(comfy_workdir=str(comfy), comfy_launch_cmd=f'"{sys.executable}" main.py --port 8188',
          **settings)
    comfy_client.ensure_comfy(URL, wait_seconds=60)
    return json.loads((comfy / "argv.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("downloads", [None, "localm", "link"])
def test_a_started_comfyui_is_told_where_the_models_are(tmp_path, home, downloads):
    argv = _start(tmp_path, **({"comfy_downloads": downloads} if downloads else {}))
    assert argv == ["--port", "8188", "--extra-model-paths-config",
                    str(home / "localm_model_paths.yaml")]
    assert (home / "localm_model_paths.yaml").is_file()
    assert _link(tmp_path / "my comfy").exists() is (downloads == "link")


def test_with_their_own_folder_chosen_the_start_is_as_before(tmp_path, home):
    assert _start(tmp_path, comfy_downloads="comfyui") == ["--port", "8188"]
    assert not (home / "localm_model_paths.yaml").exists()


def test_a_paths_file_that_cannot_be_written_is_said_and_comfyui_still_starts(
        tmp_path, home, monkeypatch):
    def _denied(settings):
        raise PermissionError("denied")
    monkeypatch.setattr(comfy_own, "write_paths_file", _denied)
    said: list = []
    real = comfy_client._prepare_own_comfy
    monkeypatch.setattr(comfy_client, "_prepare_own_comfy",
                        lambda command, workdir, settings, say: real(command, workdir, settings, said.append))
    assert _start(tmp_path, comfy_downloads="localm") == ["--port", "8188"]
    assert any("could not be written" in line and "denied" in line for line in said)


# ------------------------------ what was downloaded ------------------------------ #

def _kept(home: Path) -> Path:
    file = home / "comfyui-models" / "loras" / "mine.safetensors"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"x")
    comfy_own.note_download(file)
    return file


def test_removing_the_models_folder_names_the_downloads_for_their_comfyui(home, tmp_path):
    kept = _kept(home)
    comfy_own.note_download(tmp_path / "elsewhere.safetensors")
    comfy_own.note_download(kept.with_name("gone.safetensors"))
    assert comfy_own.own_downloads() == ["loras/mine.safetensors"]

    said = " ".join(_cli("comfy", "remove", "--models", "--yes").output.split())
    assert "1 model file(s) downloaded for your own ComfyUI" in said
    assert "loras/mine.safetensors" in said and not kept.exists()


def test_a_removal_that_keeps_the_models_names_none(home):
    kept = _kept(home)
    _managed()
    result = _cli("comfy", "remove", "--yes")
    assert result.exit_code == 0 and "your own ComfyUI:" not in result.output and kept.exists()


def test_a_download_for_localms_own_comfyui_is_not_named(home):
    _managed()
    _kept(home)
    assert comfy_own.own_downloads() == []


@pytest.mark.parametrize("command, note", [("docker start comfyui", "NOT_FOUND_THERE"),
                                           ("python main.py", "FOUND_WHEN_STARTED")])
def test_a_workflow_download_is_remembered_and_said_not_to_be_found(home, tmp_path, monkeypatch, capsys,
                                                                    command, note):
    import huggingface_hub

    from localm import model_manager as mm
    ours = home / "comfyui-models" / "vae"
    _save(comfy_workdir=str(_comfy(tmp_path / "c")), comfy_launch_cmd=command)
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    monkeypatch.setattr("localm.model_manager.pull._hf_endpoint_refusal", lambda: None)
    monkeypatch.setattr("localm.model_manager.pull._published_digest", lambda *a: None)
    monkeypatch.setattr("localm.model_manager.pull._policy_head",
                        lambda *a, **k: types.SimpleNamespace(headers={"content-length": "1"}))
    monkeypatch.setattr(mm, "_check_disk_space", lambda *a, **k: True)
    monkeypatch.setattr(mm, "MODELS_DIR", home / "models")

    def _download(repo_id, filename, local_dir, **kw):
        file = Path(local_dir) / filename
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x")
        return str(file)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)
    assert mm.pull_model("owner/repo:ae.safetensors", model_type="vae", dest_dir=ours, register=False,
                         comfy_plugin="video") is True
    assert comfy_own.own_downloads() == ["vae/ae.safetensors"]
    assert getattr(comfy_own, note) in " ".join(capsys.readouterr().out.split())


def test_only_the_owner_is_told_the_folder(tmp_path):
    result = comfy_own.LinkResult(problems=[f"The link could not be written to {tmp_path}: denied"])
    assert str(tmp_path) in result.answer(True)["warnings"][0]
    result.not_told = ["LocaLM cannot tell the ComfyUI in D"]
    assert len(result.answer(True)["warnings"]) == 2
    assert result.answer(False) == {"warnings": ["The link in the ComfyUI folder could not be changed."]}


# ------------------------------ does it find a download ------------------------------ #

DOCKER = "docker start comfyui"


def test_it_finds_a_download_only_when_it_is_told_about_the_folder(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "c")
    settings = _save(comfy_workdir=str(comfy), comfy_launch_cmd=DOCKER)
    assert comfy_own.will_offer(settings) is False
    assert comfy_own.will_offer({**settings, "comfy_downloads": "comfyui"}) is True

    # LocaLM starts it with the argument.
    direct = {**settings, "comfy_launch_cmd": "python main.py"}
    assert comfy_own.will_offer(direct) is True
    assert comfy_own.will_offer({**direct, "comfy_api_url": "http://192.0.2.7:8188"}) is False
    # It runs: how it was started counts, not how LocaLM would start it.
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: True)
    for given in (False, True):
        monkeypatch.setattr(comfy_client, "started_with_paths_file", lambda url, given=given: given)
        assert comfy_own.will_offer(direct) is given
    monkeypatch.setattr(comfy_client, "started_with_paths_file", lambda url: False)
    comfy_own.write_link(comfy, home)
    assert comfy_own.will_offer(settings) is True


def test_the_plugins_own_start_command_counts(home, tmp_path):
    settings = _save(comfy_workdir=str(_comfy(tmp_path / "c")), comfy_launch_cmd=DOCKER,
                     plugins={"image": {"comfy": {"launch_cmd": "python main.py"}}})
    assert comfy_own.will_offer(settings, "video") is False
    assert comfy_own.will_offer(settings, comfy_own.CIVITAI_PLUGIN) is True


def test_a_start_with_the_folders_is_known_from_its_record(monkeypatch):
    from localm.media import comfy_launch_record as rec
    record = {"cmdline": ["cmd", "/c", 'x.bat --extra-model-paths-config "D:\\localm_model_paths.yaml"']}
    monkeypatch.setattr(rec, "read_record", lambda url: record)
    monkeypatch.setattr(rec, "adopt", lambda r: (rec.MATCH, None))
    assert comfy_client.started_with_paths_file(URL) is True
    monkeypatch.setattr(rec, "adopt", lambda r: (rec.GONE, None))
    assert comfy_client.started_with_paths_file(URL) is False
    monkeypatch.setattr(rec, "adopt", lambda r: (rec.MATCH, None))
    record["cmdline"] = ["python", "main.py"]
    assert comfy_client.started_with_paths_file(URL) is False


def test_a_download_says_that_only_a_start_by_localm_shows_it_until_localm_has_started_it(home, tmp_path, monkeypatch):
    comfy = _comfy(tmp_path / "portable" / "ComfyUI")
    (comfy / "main.py").write_text("import time\nopen('up', 'w').close()\ntime.sleep(5)\n", encoding="utf-8")
    file = home / "comfyui-models" / "loras" / "x.safetensors"

    def said(**values) -> str:
        _save(**values)
        return comfy_own.not_found_note(file, "image")
    command = f'"{sys.executable}" ComfyUI/main.py'
    assert said(comfy_workdir=str(comfy.parent), comfy_launch_cmd=command) == comfy_own.FOUND_WHEN_STARTED
    assert said(comfy_launch_cmd=DOCKER) == comfy_own.NOT_FOUND_THERE
    assert said(comfy_launch_cmd=command, comfy_downloads="comfyui") == ""
    assert said(comfy_downloads="localm") == comfy_own.FOUND_WHEN_STARTED
    with monkeypatch.context() as m:
        m.setattr(comfy_client, "_comfy_alive", lambda *a, **k: True)
        m.setattr(comfy_client, "started_with_paths_file", lambda url: True)
        assert said() == ""
    comfy_link.write_link(comfy, home)
    assert said() == ""
    assert comfy_link.remove_link(comfy, home)

    # A start that hands the folders over and comes up, and it is not said again, for this one.
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: (comfy.parent / "up").exists())
    try:
        assert comfy_client.ensure_comfy(URL, wait_seconds=60) == (True, "ComfyUI is up.")
    finally:
        comfy_client.stop_comfy(URL)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    assert comfy_link.read_state(home)["started"] == [str(comfy)]
    assert said() == ""
    assert said(comfy_workdir=str(_comfy(tmp_path / "other")), comfy_launch_cmd="python main.py") == (
        comfy_own.FOUND_WHEN_STARTED)


def test_a_start_that_does_not_come_up_or_takes_no_folder_is_not_remembered(home, tmp_path):
    _start(tmp_path)
    assert comfy_link.read_state(home)["started"] == []


def test_that_sentence_is_the_one_of_the_setting():
    page = (Path(comfy_own.__file__).parents[1] / "plugins" / "gui" / "static" / "app" / "i18n-en.js").read_text(
        encoding="utf-8")
    assert f'"settings.field.comfyDownloads.option.localm.says": "{comfy_own.FOUND_WHEN_STARTED}"' in page


def _ask(name="x.safetensors", size=4, **kw):
    return comfy_own.place_question("loras", name, size, "image", **kw)


def test_what_is_asked_depends_on_where_the_file_lies(home, tmp_path):
    comfy = _comfy(tmp_path / "portable" / "ComfyUI")
    _save(comfy_workdir=str(comfy.parent), comfy_launch_cmd=DOCKER)
    ours, theirs = home / "comfyui-models" / "loras", comfy / "models" / "loras"
    question = _ask()
    assert (question.exists, question.ways) == (False, ["link", "comfyui", "localm"])
    assert (question.ours, question.theirs) == (ours, theirs)

    ours.mkdir(parents=True)
    (ours / "x.safetensors").write_bytes(b"1234")
    assert (_ask().exists, _ask().ways) == (True, ["link", "comfyui"])
    assert _ask(size=5).exists is False
    _save(comfy_api_url=FAR)
    assert _ask().ways == ["comfyui"] and _ask(again=True).ways == ["comfyui", "localm"]
    assert comfy_own.not_found_note(ours / "x.safetensors", "image") == comfy_own.NOT_FOUND_ELSEWHERE
    _save(comfy_api_url=URL)
    assert comfy_own.not_found_note(ours / "x.safetensors", "image") == comfy_own.NOT_FOUND_THERE
    assert _ask(again=True).ways == ["link", "comfyui", "localm"]

    for folder in (theirs, theirs / "SDXL" / "style"):
        folder.mkdir(parents=True)
        (folder / "x.safetensors").write_bytes(b"1234")
        assert _ask() is None and _ask(size=5) is not None
        (folder / "x.safetensors").unlink()
    assert _ask() is not None
    _managed()
    assert _ask() is None


def test_a_file_of_their_comfyui_is_found_once_in_folders_that_lead_in_a_circle(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy))
    top = comfy / "models" / "loras"
    (top / "sub").mkdir(parents=True)
    (top / "sub" / "x.safetensors").write_bytes(b"1234")
    _alias(top, top / "sub" / "round")
    # A workflow's own subfolder is looked for in the whole folder of the type.
    for folder in ("loras", "loras/other"):
        assert comfy_own.their_files(home / "comfyui-models" / folder, "x.safetensors", 4) == [
            top / "sub" / "x.safetensors"]


def test_a_link_that_is_gone_is_put_back_and_only_else_asked_about(home, tmp_path):
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_launch_cmd=DOCKER, comfy_downloads="link")
    assert _ask() is None and _link(comfy).is_dir()
    shutil.rmtree(comfy / "custom_nodes")
    assert _ask().ways == ["comfyui", "localm"]


# --------------------------- a download from CivitAI --------------------------- #

LORA = b"lora weights"
LORA_SHA256 = hashlib.sha256(LORA).hexdigest()


def _civitai(monkeypatch, sha256=LORA_SHA256) -> list:
    """CivitAI has the LoRA x.safetensors and lists *sha256* for it. Returns the list of what is
    downloaded from it."""
    from localm.model_manager.sources import CivitAISource, ResolvedDownload
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    monkeypatch.setattr(CivitAISource, "resolve_download", lambda self, ref, file=None, **kw: ResolvedDownload(
        url="https://civitai.com/api/download/models/7", filename="x.safetensors", source_tag=f"civitai:{ref}",
        model_type="lora", size_bytes=len(LORA), sha256=sha256,
        comfy_subfolder="loras", file_id="70"))
    fetched: list = []

    def _get(method, url, **kw):
        fetched.append(url)
        return types.SimpleNamespace(status_code=200, headers={"content-length": str(len(LORA))},
                                     raise_for_status=lambda: None, iter_content=lambda size: iter([LORA]))
    monkeypatch.setattr("localm.model_manager.pull._ssrf_resolve_final_url", lambda url: url)
    monkeypatch.setattr("localm.netpolicy.check_url", lambda *a, **k: None)
    monkeypatch.setattr("localm.netpolicy.pinned_request", _get)
    return fetched


@pytest.fixture
def lora(home, tmp_path, monkeypatch):
    """``(where it goes in LocaLM's folder, where in their ComfyUI, what was downloaded)`` for a
    ComfyUI that finds nothing in LocaLM's folder."""
    from localm import model_manager as mm
    monkeypatch.setattr(mm, "MODELS_DIR", home / "models")
    comfy = _comfy(tmp_path / "c")
    _save(comfy_workdir=str(comfy), comfy_launch_cmd=DOCKER)
    file = Path("loras") / "x.safetensors"
    return home / "comfyui-models" / file, comfy / "models" / file, _civitai(monkeypatch)


def _pull_at_terminal(monkeypatch, typed: str):
    """``localm pull civitai:7`` with a person at the terminal who types *typed*."""
    from localm.cli import main
    from localm.model_manager import comfy_place
    monkeypatch.setattr(comfy_place, "person_at_terminal", lambda: True)
    result = CliRunner().invoke(main, ["pull", "civitai:7"], input=typed)
    return result.exit_code, " ".join(result.output.split())


@pytest.mark.parametrize("typed, choice, where", [
    ("1\n", "link", "ours"), ("2\n", "comfyui", "theirs"), ("3\n", "localm", "ours"),
    ("4\n", "localm", None), ("\n\n3\n", "localm", "ours"), ("", "localm", None),
], ids=["link", "comfyui", "anyway", "cancel", "enter is no answer", "input ends"])
def test_the_terminal_asks_and_does_what_was_chosen(lora, monkeypatch, typed, choice, where):
    ours, theirs, fetched = lora
    code, said = _pull_at_terminal(monkeypatch, typed)
    assert "Where should x.safetensors go?" in said and "4. Cancel" in said
    assert cfg.load_config()["comfy_downloads"] == choice
    assert (ours.exists(), theirs.exists()) == (where == "ours", where == "theirs")
    assert len(fetched) == (where is not None) and (code == 0) is (where is not None)
    assert _link(theirs.parents[2]).exists() is (choice == "link")
    assert ("from its next start." in said.split("Your choice")[-1]) is (choice == "link")


@pytest.mark.parametrize("typed, choice, downloads", [
    ("1\n", "link", 0), ("2\n", "comfyui", 1), ("3\n", "localm", 0)], ids=["link", "comfyui", "cancel"])
def test_the_terminal_offers_no_second_download_into_the_same_folder(lora, monkeypatch, typed, choice, downloads):
    ours, theirs, fetched = lora
    ours.parent.mkdir(parents=True)
    ours.write_bytes(LORA)
    code, said = _pull_at_terminal(monkeypatch, typed)
    assert code == 0 and "x.safetensors is already downloaded" in said and "Download anyway" not in said
    assert "Nothing was downloaded" not in said
    assert ("Cancelled. The file stays as it is." in said) is (choice == "localm")
    assert cfg.load_config()["comfy_downloads"] == choice
    assert len(fetched) == downloads and theirs.exists() is bool(downloads) and ours.read_bytes() == LORA


@pytest.mark.parametrize("deep", [(), ("SDXL",)], ids=["in the folder", "below it"])
@pytest.mark.parametrize("sha256", ["listed", None], ids=["checksum", "no checksum"])
def test_what_their_comfyui_has_is_not_downloaded_and_said(lora, monkeypatch, sha256, deep):
    ours, theirs, fetched = lora
    if not sha256:
        fetched = _civitai(monkeypatch, None)
    file = theirs.parent.joinpath(*deep, theirs.name)
    file.parent.mkdir(parents=True)
    file.write_bytes(LORA)
    code, said = _pull_at_terminal(monkeypatch, "")
    assert code == 0 and fetched == [] and not ours.exists() and "Your choice" not in said
    assert f"Already downloaded: x.safetensors is in {file.parent}." in said
    assert ("recognised by its name and size only" in said) is (sha256 is None)
    assert [e["path"] for e in cfg.load_registry().values()] == ([str(file)] if sha256 else [])


def test_a_file_of_another_size_is_not_recognised(lora, monkeypatch):
    ours, theirs, _fetched = lora
    fetched = _civitai(monkeypatch, None)
    theirs.parent.mkdir(parents=True)
    theirs.write_bytes(LORA + b"more")
    code, said = _pull_at_terminal(monkeypatch, "3\n")
    assert code == 0 and "Your choice" in said and len(fetched) == 1 and ours.read_bytes() == LORA


def test_a_link_that_cannot_be_made_downloads_nothing(lora, monkeypatch):
    ours, theirs, fetched = lora
    (theirs.parents[2] / "custom_nodes").rmdir()
    code, said = _pull_at_terminal(monkeypatch, "1\n")
    assert code != 0 and "The setting was not saved: There is no custom_nodes folder" in said
    assert fetched == [] and cfg.load_config()["comfy_downloads"] == "localm"


def test_whoever_chose_their_comfyui_is_never_asked_and_keeps_it(lora, monkeypatch):
    ours, theirs, fetched = lora
    _save(comfy_downloads="comfyui")
    ours.parent.mkdir(parents=True)
    ours.write_bytes(LORA)
    code, said = _pull_at_terminal(monkeypatch, "")
    assert code == 0 and "Your choice" not in said and comfy_own.NOT_FOUND_THERE not in said
    assert theirs.read_bytes() == LORA and len(fetched) == 1
    assert cfg.load_config()["comfy_downloads"] == "comfyui"


def test_without_a_terminal_to_read_the_question_nothing_is_asked(lora, monkeypatch):
    from localm import model_manager as mm
    from localm.model_manager import comfy_place
    monkeypatch.setattr(mm, "can_prompt", lambda: True)
    assert comfy_place.person_at_terminal() is False        # stdout goes to a file
    monkeypatch.setattr(sys, "stdout", types.SimpleNamespace(isatty=lambda: True))
    assert comfy_place.person_at_terminal() is True
    monkeypatch.setenv("LOCALM_PROGRESS_JSON", "1")
    assert comfy_place.person_at_terminal() is False


@pytest.mark.parametrize("there", [False, True], ids=["downloaded", "there already"])
def test_a_run_nobody_watches_asks_nothing_and_says_what_happened(lora, there):
    ours, theirs, _fetched = lora
    if there:
        ours.parent.mkdir(parents=True)
        ours.write_bytes(LORA)
    code = ("import pytest, tests.test_comfy_own as t\nfrom localm.cli import main\n"
            "patch = pytest.MonkeyPatch()\nt._civitai(patch)\n"
            "patch.setattr(t.comfy_client, '_comfy_alive', lambda *a, **k: False)\n"
            "main(['pull', 'civitai:7'])\n")
    run = subprocess.run([sys.executable, "-c", code], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=300, cwd=Path(__file__).parents[1],
                         env={**os.environ, "COLUMNS": "2000", "PYTHONIOENCODING": "utf-8"})
    said = " ".join(run.stdout.split())
    assert run.returncode == 0, run.stderr
    assert comfy_own.NOT_FOUND_THERE in said and "Your choice" not in said
    assert ("Already downloaded" in said) is there
    assert ours.read_bytes() == LORA and not theirs.exists()
    assert cfg.load_config()["comfy_downloads"] == "localm"


def test_every_way_says_once_that_only_a_start_by_localm_shows_it(lora, monkeypatch, capsys):
    from localm.plugins.mcpserver.server import EngineCache, build_tools
    monkeypatch.setattr("localm.model_manager.model_scan.load_check", lambda *a, **k: (None, ""))
    _save(comfy_launch_cmd="python main.py")
    tools = build_tools(EngineCache(default_model=None, engine_factory=lambda n: None))

    def ways() -> list:
        lora[0].unlink(missing_ok=True)
        code, terminal = _pull_at_terminal(monkeypatch, "")
        assert code == 0 and "Your choice" not in terminal and "where your ComfyUI" not in terminal
        mcp = tools["pull_model"]["handler"](
            {"repo": "civitai:7", "name": "x", "load": False})["content"][0]["text"]
        return [text.count(comfy_own.FOUND_WHEN_STARTED) for text in (terminal, mcp)]
    assert ways() == [1, 1]
    comfy_own.note_start(lora[1].parents[2])
    assert ways() == [0, 0]


def test_over_mcp_the_result_says_that_comfyui_does_not_find_it(lora, monkeypatch):
    from localm.plugins.mcpserver.server import EngineCache, build_tools
    monkeypatch.setattr("localm.model_manager.model_scan.load_check", lambda *a, **k: (None, ""))
    tools = build_tools(EngineCache(default_model=None, engine_factory=lambda n: None))

    def _said(name: str) -> str:
        return tools["pull_model"]["handler"](
            {"repo": "civitai:7", "name": name, "load": False})["content"][0]["text"]
    assert comfy_own.NOT_FOUND_THERE in _said("x")
    comfy_own.write_link(lora[1].parents[2], cfg.HOME_DIR)
    assert comfy_own.NOT_FOUND_THERE not in _said("x")
    # What their ComfyUI has, known by name and size only, is not on the list.
    lora[0].unlink()
    _civitai(monkeypatch, None)
    lora[1].parent.mkdir(parents=True)
    lora[1].write_bytes(LORA)
    assert _said("y") == "Nothing was added as 'y': this computer has the file already."


# ------------------------------ a workflow download ------------------------------ #

def test_a_workflow_file_their_comfyui_has_is_not_downloaded_again(home, tmp_path, monkeypatch, capsys):
    import huggingface_hub

    from localm import model_manager as mm
    comfy = _comfy(tmp_path / "portable" / "ComfyUI")
    _save(comfy_workdir=str(comfy.parent))
    ours, theirs = home / "comfyui-models" / "vae" / "sub", comfy / "models" / "vae" / "sub"
    theirs.mkdir(parents=True)
    (theirs / "ae.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    monkeypatch.setattr("localm.model_manager.pull._hf_endpoint_refusal", lambda: None)
    monkeypatch.setattr("localm.model_manager.pull._published_digest",
                        lambda *a: hashlib.sha256(b"weights").hexdigest())
    monkeypatch.setattr(mm, "MODELS_DIR", home / "models")
    asked: list = []

    def _download(**kw):
        asked.append(kw["filename"])
        raise OSError("not needed")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _download)

    def pull() -> bool:
        return mm.pull_model("owner/repo:ae.safetensors", model_type="vae", dest_dir=ours, comfy_plugin="image",
                             register=True, type_is_hint=True)
    assert pull() is True
    assert asked == [] and not ours.exists() and cfg.load_registry() == {}
    assert f"ae.safetensors is in {theirs}." in " ".join(capsys.readouterr().out.split())
    # Another file of that name is not it.
    (theirs / "ae.safetensors").write_bytes(b"another")
    monkeypatch.setattr("localm.model_manager.pull._policy_head",
                        lambda *a, **k: types.SimpleNamespace(headers={"content-length": "7"}))
    assert pull() is False and asked == ["ae.safetensors"]


def test_a_resumed_download_still_knows_whose_comfyui_it_is_for(monkeypatch):
    from localm.model_manager import pending_pulls
    args = pending_pulls.resume_args({"request": {
        "spec": "o/r:f", "dest_dir": "D", "comfy_plugin": "video", "register": True}})
    assert args == ["--comfy-dest-dir", "D", "--comfy-plugin", "video", "--", "o/r:f"]
    asked: list = []
    monkeypatch.setattr("localm.cli.models.pull_model", lambda spec, name, **kw: asked.append(kw) or True)
    assert _cli("pull", *args).exit_code == 0
    assert asked[0]["comfy_plugin"] == "video"
