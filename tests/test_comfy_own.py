# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ComfyUI of the person's own and the models LocaLM downloads for it: the file
that names the folders, the link in its custom_nodes, the start command and LocaLM's
start script, and that every place that saves these settings keeps the link
where they say (localm.media.comfy_own)."""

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
    # Downloads go where that ComfyUI always looks.
    assert mc.comfy_models_dest_dir("vae", settings) == top / "ComfyUI" / "models" / "vae"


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
    assert cfg.load_config()["comfy_downloads"] == "comfyui"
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
    assert stored["comfy_downloads"] == "comfyui" and stored["max_tokens"] != 321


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
    assert asked() == [{"folder": str(shared), "plugins": ["image", "video"], "can_be_told": False},
                       {"folder": str(music), "plugins": ["music"], "can_be_told": False}]
    r = client.post("/v1/media/config/music", json={"launch_cmd": "python main.py"})
    assert [own["can_be_told"] for own in r.json()["own_comfy"]] == [False, True]
    assert r.json()["own_comfy"] == asked()
    r = client.post("/v1/media/config/music", json={"workdir": ""})
    # One of the three starts it in a way that takes no folder.
    assert r.json()["own_comfy"] == [
        {"folder": str(shared), "plugins": ["image", "music", "video"], "can_be_told": False}]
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


@pytest.mark.parametrize("settings, told", [
    ({"comfy_launch_cmd": "python main.py"}, True),
    ({"comfy_launch_cmd": "docker start comfyui"}, False),
    ({"comfy_launch_cmd": "python main.py", "comfy_api_url": "http://192.0.2.7:8188"}, False),
    ({}, False),
    ({"comfy_launch_cmd": 'python "main.py'}, os.name == "nt"),
    ({"comfy_launch_cmd": "python main.py",
      "plugins": {"video": {"comfy": {"launch_cmd": "docker start comfyui"}}}}, False),
    ({"comfy_launch_cmd": "python main.py",
      "plugins": {"image": {"comfy": {"launch_cmd": "docker start comfyui"}}}}, False),
    ({"comfy_launch_cmd": "docker start comfyui",
      "plugins": {p: {"comfy": {"launch_cmd": "python main.py"}} for p in ("image", "music", "video")}}, True),
], ids=["python", "docker", "other computer", "no start command", "open quote", "last plugin", "first plugin",
        "each plugin"])
def test_choosing_localms_folder_says_when_comfyui_cannot_be_told(home, tmp_path, settings, told):
    comfy = _comfy(tmp_path / "c")
    before = _save(comfy_workdir=str(comfy), **settings)
    result = comfy_own.after_save(before, {**before, "comfy_downloads": "localm"})
    assert [str(comfy) in line and CANNOT in line for line in result.not_told] == ([] if told else [True])


@pytest.mark.parametrize("earlier", [True, False])
def test_the_start_script_in_the_folder_counts_as_it_is_at_the_start(home, tmp_path, earlier):
    comfy = _comfy(tmp_path / "c")
    if earlier:
        _earlier_launcher(comfy)
    else:
        (comfy / comfy_own.LAUNCHER_NAME).write_text("python main.py\n", encoding="utf-8")
    before = _save(comfy_workdir=str(comfy))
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
    _save(comfy_workdir=str(comfy), comfy_launch_cmd="docker start comfyui")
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


@pytest.mark.parametrize("downloads", ["localm", "link"])
def test_a_started_comfyui_is_told_where_the_models_are(tmp_path, home, downloads):
    argv = _start(tmp_path, comfy_downloads=downloads)
    assert argv == ["--port", "8188", "--extra-model-paths-config",
                    str(home / "localm_model_paths.yaml")]
    assert (home / "localm_model_paths.yaml").is_file()
    assert _link(tmp_path / "my comfy").exists() is (downloads == "link")


@pytest.mark.parametrize("chosen", [{}, {"comfy_downloads": "comfyui"}])
def test_with_their_own_folder_chosen_the_start_is_as_before(tmp_path, home, chosen):
    assert _start(tmp_path, **chosen) == ["--port", "8188"]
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


def test_a_workflow_download_is_remembered(home, monkeypatch):
    import huggingface_hub

    from localm import model_manager as mm
    ours = home / "comfyui-models" / "vae"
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
    assert mm.pull_model("owner/repo:ae.safetensors", model_type="vae", dest_dir=ours, register=False) is True
    assert comfy_own.own_downloads() == ["vae/ae.safetensors"]


def test_only_the_owner_is_told_the_folder(tmp_path):
    result = comfy_own.LinkResult(problems=[f"The link could not be written to {tmp_path}: denied"])
    assert str(tmp_path) in result.answer(True)["warnings"][0]
    result.not_told = ["LocaLM cannot tell the ComfyUI in D"]
    assert len(result.answer(True)["warnings"]) == 2
    assert result.answer(False) == {"warnings": ["The link in the ComfyUI folder could not be changed."]}
