# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing models: without --delete-files every file stays and the model stays off the
list; with it exactly the model's own files go, and only from localm's own folder."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

import localm.config as config
from localm import instances
from localm import model_manager as mm
from localm.cli import main as cli_main
from localm.model_manager import model_files, model_store, placing, removal

WINDOWS = sys.platform == "win32"


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "data"
    (h / "models").mkdir(parents=True)
    monkeypatch.setattr(mm, "MODELS_DIR", h / "models")
    for name, value in (("HOME_DIR", h), ("MODELS_DIR", h / "models"),
                        ("CONFIG_FILE", h / "config.json"), ("REGISTRY_FILE", h / "registry.json")):
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "home_dir", lambda: h)
    monkeypatch.setattr(instances, "snapshot", lambda *a, **k: [])
    monkeypatch.setattr(instances, "list_hold_markers", lambda *a, **k: [])
    return h


def gguf(path: Path, arch: str = "llama") -> Path:
    def s(x: str) -> bytes:
        return struct.pack("<Q", len(x)) + x.encode()
    head = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 1, 1) + s("general.architecture")
            + struct.pack("<I", 8) + s(arch) + s("token_embd.weight") + struct.pack("<I", 1)
            + struct.pack("<Q", 256) + struct.pack("<IQ", 0, 0))
    head += b"\0" * (-len(head) % 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + hashlib.sha256(str(path).encode()).digest() * 32 + b"\0" * 4096)
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def hf(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text('{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}')
    (folder / "tokenizer.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"\x02\0\0\0\0\0\0\0{}" + b"x" * 3000)
    return folder


def link_folder(at: Path, to: Path) -> None:
    if WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(to), str(at))
    else:
        at.symlink_to(to, target_is_directory=True)


def everything(*roots: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for r in roots for p in r.rglob("*") if p.is_file()
            and p.name not in ("registry.json", "registry.json.bak", "model-files.json",
                               "model-files.json.bak", "config.json.bak") and ".lock" not in p.name}


def names() -> set:
    return set(mm.load_registry())


def rm(*args: str, yes: bool = True, answer: str = ""):
    return CliRunner().invoke(cli_main, ["rm", *(["--yes"] if yes else []), *args], input=answer)


# ------------------------------------------------------------------- remove keeps files

@pytest.mark.parametrize("kind", ["foreign", "folder", "outside", "split", "comfy"])
def test_remove_keeps_every_file_and_the_model_does_not_come_back(home, tmp_path, kind):
    if kind == "foreign":
        path = gguf(home / "models" / "other-app" / "Repo" / "Foreign-Q4.gguf")
    elif kind == "folder":
        path = hf(home / "models" / "Folder")
        (path / "my-notes.txt").write_text("mine")
    elif kind == "outside":
        path = gguf(tmp_path / "elsewhere" / "Out.gguf")
    elif kind == "comfy":
        path = gguf(home / "comfyui-models" / "unet" / "Flux.gguf")
    else:
        path = gguf(home / "models" / "S-00001-of-00002.gguf")
        gguf(home / "models" / "S-00002-of-00002.gguf")
    if kind in ("outside", "comfy"):
        mm._register("m", path)
    else:
        mm.sync_models_dir(backfill_mmproj=False)
    before = everything(tmp_path)
    [name] = names()

    result = rm(name)

    assert everything(tmp_path) == before
    assert result.exit_code == 0 and names() == set()
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()
    assert "files stay" in result.output


def test_a_model_behind_a_link_in_the_models_folder_stays_off_the_list(home, tmp_path):
    gguf(tmp_path / "library" / "Linked.gguf")
    link_folder(home / "models" / "lib", tmp_path / "library")
    mm.sync_models_dir(backfill_mmproj=False)
    before = everything(tmp_path / "library")
    assert names() == {"Linked"}
    assert rm("Linked", "--delete-files").exit_code == 0
    assert everything(tmp_path / "library") == before
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()


def test_a_kept_folder_without_config_does_not_come_back_file_by_file(home):
    repo = home / "models" / "Repo-GGUF"
    gguf(repo / "a.gguf")
    gguf(repo / "b.gguf")
    mm._register("Repo", repo)
    assert rm("Repo").exit_code == 0
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()


def test_another_file_under_a_kept_name_is_listed(home):
    path = gguf(home / "models" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    rm("m")
    path.unlink()
    with open(gguf(path, "qwen2"), "ab") as f:
        f.write(b"\0" * 64)
    old = time.time() - 900
    os.utime(path, (old, old))
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == {"m"}


def test_put_back_restores_the_whole_entry(home):
    mm._register("m", gguf(home / "models" / "Repo-Name" / "M-Q4.gguf"), "hf:o/r", sha256="ab" * 32,
                 model_type="embedding", type_user_set=True)
    entry = mm.load_registry()["m"]
    rm("m")
    assert [k["name"] for k in removal.kept_list()] == ["m"]
    assert removal.put_back("m") == "m"
    assert mm.load_registry()["m"] == entry
    assert removal.kept_list() == []


def test_adding_a_kept_model_again_ends_it(home):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)
    rm("m")
    mm._register("again", path)
    assert removal.kept_list() == []
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == {"again"} and model_store.read()["kept"] == {}


def test_a_kept_model_survives_a_moved_data_folder_and_an_absent_file(home, monkeypatch, tmp_path):
    path = gguf(home / "models" / "sub" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    rm("m")
    moved = tmp_path / "moved"
    home.rename(moved)
    monkeypatch.setattr(mm, "MODELS_DIR", moved / "models")
    monkeypatch.setattr(config, "REGISTRY_FILE", moved / "registry.json")
    here = moved / "models" / path.relative_to(home / "models")
    aside = here.with_name("aside")
    here.rename(aside)
    mm.sync_models_dir(backfill_mmproj=False)
    aside.rename(here)
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()


def test_an_unreadable_memory_is_kept_aside_and_never_overwritten(home):
    gguf(home / "models" / "m.gguf")
    model_store.store_path().write_text("{broken")
    mm.sync_models_dir(backfill_mmproj=False)
    assert rm("m").exit_code == 0
    [aside] = home.glob("model-files.json.unreadable-*")
    assert aside.read_text() == "{broken"
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()


# ------------------------------------------------------------------- deleting files

def test_delete_files_deletes_exactly_the_files_of_the_model(home):
    folder = hf(home / "models" / "Folder")
    for extra in ("my-notes.txt", "tax.json", "script.py", "my-lora.safetensors"):
        (folder / extra).write_text("mine")
    near = gguf(home / "models" / "app" / "near.gguf")
    gguf(home / "models" / "app" / "gone.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    result = rm("Folder", "gone", "--delete-files")
    assert result.exit_code == 0, result.output
    assert {p.name for p in folder.iterdir()} == {"my-notes.txt", "tax.json", "script.py",
                                                 "my-lora.safetensors"}
    assert near.exists() and not (home / "models" / "app" / "gone.gguf").exists()
    assert names() == {"near"}


def test_an_empty_model_folder_goes_and_localms_own_folders_stay(home):
    hf(home / "models" / "Folder")
    gguf(home / "models" / "repo" / "a.gguf")
    gguf(home / "models" / "embeddings" / "e.gguf")
    lora = gguf(home / "comfyui-models" / "loras" / "l.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    mm._register("l", lora)
    assert rm("Folder", "a", "e", "l", "--delete-files").exit_code == 0
    assert names() == set()
    assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*") if p.is_dir()
                  and p.name not in ("locks",) and "cache" not in p.parts) == [
        "comfyui-models", "comfyui-models/loras", "models", "models/embeddings"]


@pytest.mark.parametrize("as_folder", [False, True])
def test_a_model_outside_only_leaves_the_list(home, tmp_path, as_folder):
    path = hf(tmp_path / "x" / "Out") if as_folder else gguf(tmp_path / "x" / "Out.gguf")
    mm._register("out", path)
    before = everything(tmp_path / "x")
    result = rm("out", "--delete-files")
    assert everything(tmp_path / "x") == before
    assert result.exit_code == 0 and names() == set()


def test_files_stay_while_a_name_outside_the_selection_uses_them(home):
    path = gguf(home / "models" / "m.gguf")
    mm._register("a", path)
    mm.alias_model("a", "b")
    assert rm("a", "--delete-files").exit_code == 0
    assert path.exists() and names() == {"b"}
    mm.alias_model("b", "c")
    assert rm("b", "c", "--delete-files").exit_code == 0
    assert not path.exists() and names() == set()


def test_split_parts_go_together(home):
    parts = [gguf(home / "models" / f"S-0000{i}-of-00002.gguf") for i in (1, 2)]
    mm.sync_models_dir(backfill_mmproj=False)
    assert rm("S", "--delete-files").exit_code == 0
    assert not any(p.exists() for p in parts)


@pytest.mark.skipif(not WINDOWS, reason="only Windows refuses to delete a file in use")
def test_nothing_is_deleted_while_one_part_is_in_use(home):
    parts = [gguf(home / "models" / f"S-0000{i}-of-00003.gguf") for i in (1, 2, 3)]
    mm.sync_models_dir(backfill_mmproj=False)
    code = f"import sys; f = open({str(parts[1])!r}, 'rb'); print('open', flush=True); sys.stdin.read()"
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        assert p.stdout.readline().strip() == b"open"
        result = rm("S", "--delete-files")
    finally:
        p.communicate()
    assert all(x.exists() for x in parts) and names() == {"S"}
    assert result.exit_code == 1 and parts[1].name in result.output.replace("\n", "")


@pytest.mark.skipif(not WINDOWS, reason="only Windows refuses to delete a file in use")
def test_no_program_can_open_a_file_between_the_check_and_the_delete(tmp_path):
    files = [gguf(tmp_path / n) for n in ("a", "b")]
    with placing.HeldForDelete(files) as held:
        with pytest.raises(OSError):
            open(files[1], "rb")
        assert held.delete() == (files, [])
    assert not any(f.exists() for f in files)


def _map_only(path: Path):
    """Map *path* into memory and close the file; returns what ends the mapping."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = k.CreateFileMappingW.restype = wintypes.HANDLE
    k.MapViewOfFile.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k.CreateFileMappingW.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                                     wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR]
    k.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                                ctypes.c_size_t]
    k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    file = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
    mapping = k.CreateFileMappingW(file, None, 2, 0, 0, None)
    view = k.MapViewOfFile(mapping, 4, 0, 0, 0)
    assert view, ctypes.get_last_error()
    assert k.CloseHandle(mapping) and k.CloseHandle(file)
    return lambda: k.UnmapViewOfFile(view)


@pytest.mark.skipif(not WINDOWS, reason="only Windows refuses to delete a file in use")
def test_a_file_that_is_only_mapped_counts_as_in_use(tmp_path):
    files = [gguf(tmp_path / n) for n in ("a", "b")]
    unmap = _map_only(files[1])
    with pytest.raises(placing.FileInUse) as caught, placing.HeldForDelete(files):
        pass
    assert all(f.exists() for f in files) and caught.value.filename == str(files[1])
    unmap()
    with placing.HeldForDelete(files) as held:
        assert held.delete() == (files, [])


def test_a_read_only_file_is_deleted(home):
    path = gguf(home / "models" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    path.chmod(0o444)
    assert rm("m", "--delete-files").exit_code == 0
    assert not path.exists()


def test_a_link_among_the_files_is_removed_and_its_target_stays(home, tmp_path):
    folder = hf(home / "models" / "Folder")
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "x.bin").write_text("x")
    link_folder(folder / "onnx", tmp_path / "keep")
    mm._register("Folder", folder)
    mm.update_registry(lambda r: r["Folder"]["files"].append("onnx"))
    rm("Folder", "--delete-files")
    assert (tmp_path / "keep" / "x.bin").exists()
    assert not os.path.lexists(folder / "onnx")
    assert not (folder / "model.safetensors").exists()


def test_what_changed_since_it_was_shown_is_not_deleted(home):
    a, b = gguf(home / "models" / "a.gguf"), gguf(home / "models" / "b.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    shown = removal.plan(["a"]).id
    mm.update_registry(lambda r: r["a"].__setitem__("path", str(b)))
    with pytest.raises(removal.PlanChanged):
        removal.remove(["a"], delete_files=True, expect=shown)
    assert a.exists() and b.exists() and names() == {"a", "b"}


def test_a_name_added_at_the_last_moment_keeps_the_files(home, monkeypatch):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)
    real = placing.HeldForDelete.__enter__

    def enter(self):
        mm.alias_model("m", "late")
        return real(self)
    monkeypatch.setattr(placing.HeldForDelete, "__enter__", enter)
    done = removal.remove(["m"], delete_files=True)
    assert path.exists() and done.failed and names() == {"m", "late"}


def test_localms_own_files_are_never_a_model(home):
    (home / "auth.key").write_text("secret")
    mm.update_registry(lambda r: r.__setitem__("x", {"path": str(home / "auth.key"), "source": "local"}))
    rm("x", "--delete-files")
    assert (home / "auth.key").read_text() == "secret"


def test_a_kept_model_can_be_deleted_later(home):
    path = gguf(home / "models" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    rm("m")
    assert "m" in CliRunner().invoke(cli_main, ["list"]).output
    assert rm("m").exit_code == 1 and path.exists()
    assert rm("m", "--delete-files").exit_code == 0
    assert not path.exists() and removal.kept_list() == []


def test_the_prompt_says_what_happens_and_no_changes_nothing(home, tmp_path):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)
    mm._register("out", gguf(tmp_path / "x" / "o.gguf"))
    before = everything(tmp_path)
    result = rm("m", "out", "--delete-files", yes=False, answer="n\n")
    text = result.output.replace("\n", "")
    assert everything(tmp_path) == before and names() == {"m", "out"}
    assert str(path) in text and "deleted for good" in text and "outside localm's folder" in text


# ------------------------------------------------------------------- one name, two models

def _kept_and_listed(home) -> tuple:
    old = gguf(home / "models" / "old" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    assert rm("m").exit_code == 0
    new = gguf(home / "models" / "new" / "m.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == {"m"}
    return old, new


def test_a_kept_model_gets_a_name_of_its_own_when_its_name_is_used_again(home):
    old, new = _kept_and_listed(home)
    [kept] = removal.kept_list()
    assert kept["name"] == "m-2" and kept["path"] == old
    assert rm("m-2", "--delete-files").exit_code == 0
    assert not old.exists() and new.exists() and names() == {"m"}


def test_the_name_of_a_kept_model_never_moves_to_another_one(home):
    old, new = _kept_and_listed(home)
    assert rm("m").exit_code == 0
    assert {k["name"]: k["path"] for k in removal.kept_list()} == {"m-2": old, "m": new}
    assert rm("m", "--delete-files").exit_code == 0
    assert old.exists() and not new.exists()
    assert rm("m", "--delete-files").exit_code == 1
    assert old.exists() and [k["name"] for k in removal.kept_list()] == ["m-2"]


def test_a_model_kept_under_another_name_says_so(home):
    first = gguf(home / "models" / "z" / "m.gguf")
    mm._register("m", first)
    rm("m")
    first.write_bytes(first.read_bytes() + b"other")
    second = gguf(home / "models" / "a" / "x.gguf")
    mm._register("m", second)
    result = rm("m")
    [kept] = [k for k in removal.kept_list() if k["path"] == second]
    assert kept["name"] == "m-2"
    assert "kept under the name m-2" in " ".join(result.output.split())


def test_a_busy_memory_is_said_when_a_kept_name_has_to_be_written_down(home, monkeypatch):
    _old, new = _kept_and_listed(home)
    model_store.update(lambda d: d["kept"].update(
        {k: {**r, "name": "m"} for k, r in d["kept"].items()}))

    def refuse(_change):
        raise TimeoutError("model-files.json is locked")
    monkeypatch.setattr(model_store, "update", refuse)
    result = rm("m")
    assert result.exit_code == 1 and "Not removed: m. model-files.json is locked" in result.output
    assert "unexpected error" not in result.output
    assert new.exists() and names() == {"m"}


def test_two_kept_models_of_one_name_are_both_reachable(home):
    old, new = _kept_and_listed(home)
    assert rm("m").exit_code == 0
    by_name = {k["name"]: k["path"] for k in removal.kept_list()}
    assert sorted(by_name) == ["m", "m-2"] and set(by_name.values()) == {old, new}
    assert rm("m-2", "--delete-files").exit_code == 0
    assert not by_name["m-2"].exists() and by_name["m"].exists()
    assert removal.put_back("m") == "m"
    assert mm.load_registry()["m"]["path"] == str(by_name["m"])


def test_a_listed_and_a_kept_model_of_one_name_are_deleted_together(home):
    old, new = _kept_and_listed(home)
    result = rm("m", "m-2", "--delete-files")
    assert result.exit_code == 0, result.output
    assert not old.exists() and not new.exists() and names() == set()


def test_a_kept_model_of_the_same_name_still_protects_its_projector(home):
    proj = gguf(home / "models" / "v" / "mmproj-v.gguf", "clip")
    mm._register("m", gguf(home / "models" / "v" / "old.gguf"), mmproj=proj)
    rm("m")
    mm._register("m", gguf(home / "models" / "v" / "new.gguf"), mmproj=proj)
    assert rm("m", "--delete-files").exit_code == 0
    assert proj.exists() and not (home / "models" / "v" / "new.gguf").exists()


# ------------------------------------------------------------------- what else could go wrong

def test_a_folder_model_leaves_the_projector_another_model_uses(home, tmp_path):
    repo = hf(home / "models" / "Repo")
    proj = gguf(repo / "mmproj-v.gguf", "clip")
    mm._register("Repo", repo)
    mm.record_files(repo, ["config.json", "tokenizer.json", "model.safetensors", "mmproj-v.gguf"])
    mm._register("m", gguf(tmp_path / "x" / "m.gguf"), mmproj=proj)
    [what] = removal.plan(["Repo"]).models
    assert what.projector_used_by == ["m"]
    assert rm("Repo", "--delete-files").exit_code == 0
    assert [p.name for p in repo.iterdir()] == ["mmproj-v.gguf"]


def test_other_data_in_a_cache_folder_beside_the_model_stays(home):
    gguf(home / "models" / "app" / "a.gguf")
    other = home / "models" / "app" / ".cache" / "other" / "data.bin"
    other.parent.mkdir(parents=True)
    other.write_text("x")
    mm.sync_models_dir(backfill_mmproj=False)
    assert rm("a", "--delete-files").exit_code == 0
    assert other.exists() and not (home / "models" / "app" / "a.gguf").exists()


def test_the_result_names_deleted_files_when_the_list_cannot_be_saved(home, monkeypatch):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)
    real = config._atomic_write_json

    def write(p, data, *a, **kw):
        if Path(p).name == "registry.json":
            raise PermissionError(13, "Permission denied")
        return real(p, data, *a, **kw)
    monkeypatch.setattr(config, "_atomic_write_json", write)
    done = removal.remove(["m"], delete_files=True)
    assert not path.exists() and done.deleted == [path]
    [(name, why)] = done.failed
    assert name == "m" and why.startswith("The files were deleted, but")


@pytest.mark.parametrize("delete", [True, False])
def test_nothing_happens_when_the_memory_cannot_be_written(home, monkeypatch, delete):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)

    def refuse(_change):
        raise TimeoutError("model-files.json is locked")
    monkeypatch.setattr(model_store, "update", refuse)
    result = rm("m", *(["--delete-files"] if delete else []))
    assert path.exists() and names() == {"m"}
    assert result.exit_code == 1 and "Not removed" in result.output


def test_a_kept_model_that_cannot_be_deleted_stays_kept(home, monkeypatch):
    path = gguf(home / "models" / "m.gguf")
    mm._register("m", path)
    rm("m")
    monkeypatch.setattr(placing.HeldForDelete, "delete", lambda self: ([], [(path, "no")]))
    assert rm("m", "--delete-files").exit_code == 1
    assert [k["name"] for k in removal.kept_list()] == ["m"]


@pytest.mark.parametrize("folder, listed", [("tls", "server.key"), ("sessions", "chat1.json"),
                                            ("models", "note.txt"), ("run/x", "secret.json"),
                                            ("models/embeddings", "k.bin")])
def test_an_entry_on_one_of_localms_folders_deletes_nothing(home, folder, listed):
    target = home / folder / listed
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("keep")
    mm.update_registry(lambda r: r.__setitem__("x", {
        "path": str(home / folder), "source": "local", "files": [listed]}))
    rm("x", "--delete-files")
    assert target.read_text() == "keep" and names() == set()


# ------------------------------------------------------------------- projectors

def _vision(home, *models: str) -> Path:
    proj = gguf(home / "models" / "v" / "mmproj-v.gguf", "clip")
    for m in models:
        mm._register(m, gguf(home / "models" / "v" / f"{m}.gguf"), mmproj=proj)
    mm._register("proj", proj, model_type="mmproj")
    return proj


def test_the_projector_goes_with_the_last_model_that_uses_it(home):
    proj = _vision(home, "q4", "q8")
    assert rm("q4", "--delete-files").exit_code == 0
    assert proj.exists() and names() == {"q8", "proj"}
    assert rm("q8", "--delete-files").exit_code == 0
    assert not proj.exists() and names() == set()


def test_two_models_removed_together_take_their_projector(home):
    proj = _vision(home, "q4", "q8")
    assert rm("q4", "q8", "--delete-files").exit_code == 0
    assert not proj.exists() and names() == set()


def test_a_selection_with_the_projector_itself_takes_everything(home):
    proj = _vision(home, "q4", "q8")
    result = rm("proj", "q4", "q8", "--delete-files")
    assert result.exit_code == 0, result.output
    assert not proj.exists() and names() == set() and not (home / "models" / "v").exists()


def test_a_folder_and_a_file_in_it_are_deleted_together(home):
    repo = home / "models" / "Repo-GGUF"
    gguf(repo / "a.gguf")
    mm._register("Repo", repo)
    mm._register("a", repo / "a.gguf")
    for order in (("Repo", "a"), ("a", "Repo")):
        plan = removal.plan(order)
        assert sum(len(m.files) for m in plan.models) == 1
    result = rm("Repo", "a", "--delete-files")
    assert result.exit_code == 0, result.output
    assert not repo.exists() and names() == set()


def test_a_kept_model_still_needs_its_projector(home):
    proj = _vision(home, "q4", "q8")
    rm("q8")
    rm("q4", "--delete-files")
    assert proj.exists()


# ------------------------------------------------------------------- a linked models folder

@pytest.fixture
def linked(home, tmp_path):
    (tmp_path / "drive").mkdir()
    (home / "models").rmdir()
    link_folder(home / "models", tmp_path / "drive")
    return tmp_path / "drive"


@pytest.mark.parametrize("setting, own_goes, found_goes", [
    (None, True, False), ("placed", True, False), ("all", True, True), ("none", False, False)])
def test_the_setting_decides_what_goes_from_a_linked_folder(linked, tmp_path, setting, own_goes,
                                                            found_goes):
    if setting:
        config.update_config(lambda c: c.update({removal.LINKED_KEY: setting}))
    found = gguf(linked / "app" / "found.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    source = gguf(tmp_path / "src" / "own.gguf")
    assert mm.add_local(str(source), store="copy")
    own = linked / "own.gguf"
    assert own.exists()
    rm("found", "own", "--delete-files")
    assert (own.exists(), found.exists()) == (not own_goes, not found_goes)
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == set()


@pytest.mark.parametrize("source, goes", [
    ("hf:o/r", True), ("civitai:1", True), ("https://example.org/m.gguf", True),
    ("setup-embeddings", True), ("local", False), ("local-scanned", False), ("hf", False)])
def test_a_download_named_in_the_list_is_localms_own(linked, source, goes):
    path = gguf(linked / "m.gguf")
    mm._register("m", path, source)
    rm("m", "--delete-files")
    assert path.exists() is not goes and names() == set()


@pytest.mark.parametrize("store", ["copy", "move"])
@pytest.mark.parametrize("folder", [False, True])
def test_what_localm_brings_into_a_linked_folder_says_so_in_its_entry(linked, tmp_path, store, folder):
    src = hf(tmp_path / "src" / "Own") if folder else gguf(tmp_path / "src" / "Own.gguf")
    assert mm.add_local(str(src), store=store)
    [(name, entry)] = mm.load_registry().items()
    assert entry["placed"] is True
    mm.alias_model(name, "second")
    mm.rename_model(name, "renamed")
    rm("renamed")
    rm("second", "--delete-files")
    assert [p.name for p in linked.iterdir() if p.name != ".cache"] == []


def test_adding_an_own_model_again_keeps_it_localms_own(linked, tmp_path):
    assert mm.add_local(str(gguf(tmp_path / "src" / "own.gguf")), store="copy")
    rm("own")
    assert mm.add_local(str(linked / "own.gguf"))
    rm("own", "--delete-files")
    assert not (linked / "own.gguf").exists()


def test_a_fetched_projector_goes_and_a_found_one_stays(linked):
    from localm.model_manager import pull
    for name, fetched in (("a", True), ("b", False)):
        proj = gguf(linked / name / f"mmproj-{name}.gguf", "clip")
        if fetched:
            pull._record_mmproj_origin(proj, "o/r", proj.name, "0" * 64)
        mm._register(name, gguf(linked / name / f"{name}.gguf"), "hf:o/r", mmproj=proj)
        rm(name, "--delete-files")
        assert proj.exists() is not fetched and not (linked / name / f"{name}.gguf").exists()


def test_a_found_file_in_a_linked_folder_is_not_rewritten_in_place(linked):
    assert removal.may_rewrite(gguf(linked / "found.gguf")) is False


# ------------------------------------------------------------------- what belongs to a model

def test_the_recorded_file_list_of_a_download_counts(home):
    folder = hf(home / "models" / "Repo")
    (folder / "odd-name.weights").write_text("w")
    mm._register("Repo", folder)
    mm.record_files(folder, ["config.json", "tokenizer.json", "model.safetensors", "odd-name.weights"])
    rm("Repo", "--delete-files")
    assert not folder.exists()


def test_files_that_arrive_after_a_folder_was_listed_belong_to_the_model(home):
    folder = hf(home / "models" / "Copied")
    (folder / "model.safetensors").rename(folder / "model-00001-of-00002.safetensors")
    mm.sync_models_dir(backfill_mmproj=False)
    assert names() == {"Copied"}
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"x" * 3000)
    (folder / "model.safetensors.index.json").write_text("{}")
    assert rm("Copied", "--delete-files").exit_code == 0
    assert not folder.exists()


@pytest.mark.parametrize("found", [True, False])
def test_files_of_an_earlier_download_stay_on_the_list_of_a_download(home, found):
    folder = hf(home / "models" / "Repo")
    (folder / "old.weights").write_bytes(b"x")
    mm._register("Repo", folder, "hf:o/r")
    mm.update_registry(lambda r: r["Repo"].update(
        {"files": ["config.json", "old.weights", "gone.bin"], **({"placed": False} if found else {})}))
    mm.record_files(folder, ["config.json", "model.safetensors", "tokenizer.json"])
    assert mm.load_registry()["Repo"]["files"] == sorted(
        ["config.json", "model.safetensors", "tokenizer.json", *([] if found else ["old.weights"])])


def test_a_file_added_to_a_download_is_not_part_of_it(home):
    folder = hf(home / "models" / "Repo")
    mm._register("Repo", folder, "hf:o/r")
    mm.record_files(folder, ["config.json", "model.safetensors", "tokenizer.json"])
    (folder / "adapter_model.safetensors").write_bytes(b"mine")
    rm("Repo", "--delete-files")
    assert [p.name for p in folder.iterdir()] == ["adapter_model.safetensors"]


def test_originals_a_cut_off_replacement_set_aside_are_not_the_models(tmp_path):
    folder = hf(tmp_path / "m")
    (folder / ".localm-old-1").mkdir()
    (folder / ".localm-old-1" / "0").write_text("original")
    assert not any("old" in f for f in model_files.model_files(folder))


def test_code_files_are_found_through_the_config(tmp_path):
    folder = hf(tmp_path / "m")
    (folder / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling_x.X"}}))
    (folder / "modeling_x.py").write_text("from .helper_x import y\nimport other\n")
    for n in ("helper_x.py", "other.py"):
        (folder / n).write_text("")
    assert {f for f in model_files.by_name(folder) if f.endswith(".py")} == {"modeling_x.py", "helper_x.py"}


# ------------------------------------------------------------------- other ways to lose a file

def test_an_ollama_blob_is_not_moved_out_of_its_store(home, tmp_path):
    store = tmp_path / "ollama"
    (store / "manifests").mkdir(parents=True)
    blob = gguf(store / "blobs" / ("sha256-" + "a" * 64))
    with pytest.raises(RuntimeError, match="Ollama"):
        mm._store_with_projector(blob, "move")
    assert blob.exists() and mm._store_with_projector(blob, "copy").path.exists()


def test_the_projector_of_an_outside_model_is_saved_in_the_models_folder(home, tmp_path, monkeypatch):
    model = gguf(tmp_path / "x" / "Vis.gguf")
    mm._register("vis", model, "hf:o/r")

    def fetch(repo, name, base_dir, model_path, announce, wait=True):
        assert model_path == model
        return gguf(base_dir / "mmproj-Vis.gguf", "clip")
    from localm.model_manager import pull
    monkeypatch.setattr(pull, "_hf_repo_files", lambda r: ["Vis.gguf", "mmproj-Vis.gguf"])
    monkeypatch.setattr(pull, "_fetch_projector", fetch)
    monkeypatch.setattr(mm, "gguf_is_mmproj", lambda p: True)
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    mm.sync_models_dir()
    assert {p.name for p in (tmp_path / "x").iterdir()} == {"Vis.gguf"}
    assert mm.load_registry()["vis"]["mmproj"] == str(home / "models" / "mmproj-Vis.gguf")


def test_another_file_in_place_of_a_kept_download_is_not_localms_own(linked):
    path = gguf(linked / "m.gguf")
    mm._register("m", path, "hf:o/r")
    rm("m")
    with open(gguf(path, "qwen2"), "ab") as f:
        f.write(b"\0" * 64)
    os.utime(path, (time.time() - 900, time.time() - 900))
    mm.sync_models_dir(backfill_mmproj=False)
    rm("m", "--delete-files")
    assert path.exists() and "placed" not in model_store.read()["kept"]["m.gguf"]["entry"]


@pytest.mark.parametrize("there", [True, False])
def test_a_llamafile_marks_only_what_it_wrote(linked, tmp_path, there):
    import zipfile
    source = gguf(tmp_path / "model.gguf")
    if there:
        (linked / "model.gguf").write_bytes(source.read_bytes())
    with zipfile.ZipFile(tmp_path / "x.llamafile", "w") as z:
        z.write(source, "model.gguf")
    assert mm.add_local(str(tmp_path / "x.llamafile"))
    [entry] = mm.load_registry().values()
    assert entry.get("placed") is (None if there else True)


def test_a_projector_brought_in_with_its_model_goes_with_it(linked, tmp_path):
    gguf(tmp_path / "src" / "mmproj-v.gguf", "clip")
    gguf(tmp_path / "src" / "v.gguf")
    assert mm.add_local(str(tmp_path / "src"), store="copy")
    assert {p.name for p in linked.rglob("*.gguf")} == {"v.gguf", "mmproj-v.gguf"}
    assert rm("v", "--delete-files").exit_code == 0
    assert list(linked.rglob("*.gguf")) == []


@pytest.mark.parametrize("how", ["attach", "attach_and_back"])
def test_another_projector_attached_later_is_not_localms_own(linked, tmp_path, how):
    gguf(tmp_path / "src" / "mmproj-v.gguf", "clip")
    gguf(tmp_path / "src" / "v.gguf")
    assert mm.add_local(str(tmp_path / "src"), store="copy")
    [own] = linked.rglob("mmproj-v.gguf")
    other = gguf(linked / "app" / "mmproj-user.gguf", "clip")
    for proj in (other, own) if how == "attach_and_back" else (other,):
        ok, said = mm.attach_mmproj("v", str(proj))
        assert ok, said
    assert rm("v", "--delete-files").exit_code == 0
    assert not list(linked.rglob("v.gguf")) and other.exists()
    assert own.exists() is (how == "attach")


@pytest.mark.parametrize("source", ["hf:o/r", "copied"])
def test_a_model_pointed_at_another_file_does_not_make_that_localms_own(linked, tmp_path, source):
    other = gguf(linked / "app" / "other.gguf")
    if source == "copied":
        assert mm.add_local(str(gguf(tmp_path / "src" / "m.gguf")), store="copy")
    else:
        mm._register("m", gguf(linked / "m.gguf"), source)
    mm.alias_model("m", "second")
    assert mm.relocate_model("m", str(other))
    rm("m", "second", "--delete-files")
    assert other.exists() and names() == set()


def test_a_model_pointed_at_its_own_file_again_stays_localms_own(linked):
    path = gguf(linked / "m.gguf")
    mm._register("m", path, "hf:o/r")
    assert mm.relocate_model("m", str(path))
    assert rm("m", "--delete-files").exit_code == 0 and not path.exists()


def test_a_moved_model_whose_file_was_there_already_is_not_localms_own(linked, tmp_path):
    outside = gguf(tmp_path / "src" / "m.gguf")
    there = linked / "m.gguf"
    there.write_bytes(outside.read_bytes())
    mm._register("m", outside, "hf:o/r")
    assert mm.add_local(str(outside), store="move")
    assert mm.load_registry()["m"]["path"] == str(there)
    rm("m", "--delete-files")
    assert there.exists()


def _hub(monkeypatch) -> list:
    from tests.test_cached_download_reverify import _snapshot_hub
    downloaded: list = []
    _snapshot_hub(monkeypatch, downloaded)
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    return downloaded


def _found_repo(linked) -> Path:
    from tests.test_cached_download_reverify import CONFIG, GOOD_WEIGHTS
    folder = linked / "snap"
    folder.mkdir()
    (folder / "config.json").write_bytes(CONFIG)
    (folder / "model.safetensors").write_bytes(GOOD_WEIGHTS)
    return folder


def test_a_key_that_is_not_the_owners_cannot_make_a_found_model_deletable(linked, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm import auth, scopes
    from localm.plugins.gui.web import attach_gui
    folder = _found_repo(linked)
    downloaded = _hub(monkeypatch)
    mm._register("snap", folder)
    before = everything(linked)
    ran = []

    def start_cli(_self, _kind, args, **_kw):
        result = CliRunner().invoke(cli_main, list(args))
        ran.append((args[0], result.exit_code, result.output))
        return type("Job", (), {"id": "j"})()
    monkeypatch.setattr("localm.jobmanager.JobManager.start_cli", start_cli)

    async def switch(_name):
        return {}
    auth.set_api_key(auth.generate_key())
    key = auth.create_key("scoped", [scopes.MODELS_READ, scopes.MODELS_WRITE],
                          allow_privileged=True)["key"]
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch, active_model=lambda: "")
    with TestClient(app, headers={"Authorization": f"Bearer {key}"}) as c:
        for url, body in (("remove", {"model": "snap"}), ("pull", {"spec": "o/r", "name": "snap"}),
                          ("remove", {"model": "snap", "delete_files": True})):
            assert c.post(f"/api/models/{url}", json=body).status_code == 200
    assert everything(linked) == before and downloaded == []
    assert [(what, code) for what, code, _out in ran] == [("rm", 0), ("pull", 0), ("rm", 0)], ran
    assert model_store.read()["kept"]["snap"]["entry"]["source"] == "hf:o/r"


def test_a_model_localm_downloaded_stays_its_own_when_it_is_pulled_again(linked, monkeypatch):
    downloaded = _hub(monkeypatch)
    assert mm._pull_hf_snapshot("o/r", "snap") and downloaded == ["o/r"]
    assert rm("snap").exit_code == 0
    assert mm._pull_hf_snapshot("o/r", "snap") and downloaded == ["o/r"]
    assert rm("snap", "--delete-files").exit_code == 0
    assert not (linked / "snap").exists()


def test_a_pull_that_wrote_only_some_of_the_files_does_not_own_the_model(linked, monkeypatch):
    from tests.test_cached_download_reverify import DAMAGED_WEIGHTS, GOOD_WEIGHTS
    folder = _found_repo(linked)
    downloaded = _hub(monkeypatch)
    (folder / "model.safetensors").write_bytes(DAMAGED_WEIGHTS)
    assert mm._pull_hf_snapshot("o/r", "snap") and downloaded == ["o/r"]
    assert (folder / "model.safetensors").read_bytes() == GOOD_WEIGHTS
    assert mm.load_registry()["snap"]["placed"] is False
    rm("snap", "--delete-files")
    assert (folder / "config.json").exists() and (folder / "model.safetensors").exists()


def test_a_found_model_is_never_listed_as_a_download_without_saying_so(linked, monkeypatch):
    _found_repo(linked)
    _hub(monkeypatch)
    seen = []
    real = mm.update_registry

    def watch(change):
        real(change)
        seen.append(dict(mm.load_registry().get("snap") or {}))
    monkeypatch.setattr(mm, "update_registry", watch)
    assert mm._pull_hf_snapshot("o/r", "snap")
    downloads = [e for e in seen if str(e.get("source", "")).startswith("hf:")]
    assert downloads and all(e.get("placed") is False for e in downloads), seen


@pytest.mark.parametrize("before, goes", [("hf:o/r", True), ("local", False)])
def test_a_model_found_again_under_a_new_source_stays_what_it_was(linked, before, goes):
    path = gguf(linked / "m.gguf")
    mm._register("m", path, before)
    with mm.registering_found(path):
        assert mm._register_with_dedup("m", path, "hf:o/other", refresh=True)
    assert mm.load_registry()["m"]["source"] == "hf:o/other"
    rm("m", "--delete-files")
    assert path.exists() is not goes


@pytest.mark.parametrize("before", [None, "local", "hf:o/k"])
def test_an_embedding_model_set_up_from_a_file_already_there(linked, monkeypatch, before):
    from localm.inference import embedder
    path = gguf(linked / "embeddings" / "k.gguf", "bert")
    if before:
        mm._register("k", path, before, model_type="embedding")
        rm("k")
    monkeypatch.setitem(embedder.KNOWN_EMBEDDING_MODELS, "kk", ("o/k", "k.gguf"))
    monkeypatch.setitem(embedder._EMBEDDING_PINS, ("o/k", "k.gguf"),
                        ("a" * 40, hashlib.sha256(path.read_bytes()).hexdigest()))
    monkeypatch.setattr(embedder, "probe_embedding_model", lambda _p: 384)

    def refuse(*_a, **_k):
        raise AssertionError("downloaded")
    monkeypatch.setattr(embedder, "_download_known", refuse)
    result = CliRunner().invoke(cli_main, ["setup-embeddings", "--model", "kk", "--yes"])
    assert result.exit_code == 0 and names() == {"embedding-kk"}, result.output
    rm("embedding-kk", "--delete-files")
    assert path.exists() is (before != "hf:o/k")


def test_marking_all_models_covers_what_is_there_now_and_nothing_later(linked):
    listed, kept = gguf(linked / "a" / "listed.gguf"), gguf(linked / "b" / "kept.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    rm("kept")
    unlisted = gguf(linked / "c" / "unlisted.gguf")
    before = everything(linked)
    result = CliRunner().invoke(cli_main, ["own-models", "--yes"])
    assert result.exit_code == 0 and "Marked 3 model(s)" in result.output
    assert everything(linked) == before
    later = gguf(linked / "d" / "later.gguf")
    mm.sync_models_dir(backfill_mmproj=False)
    rm("listed", "kept", "unlisted", "later", "--delete-files")
    assert not listed.exists() and not kept.exists() and not unlisted.exists()
    assert later.exists()


def test_a_model_elsewhere_is_never_marked(linked, tmp_path):
    out = gguf(tmp_path / "x" / "out.gguf")
    mm._register("out", out)
    assert removal.mark_all_ours() == (0, 0)
    assert "placed" not in mm.load_registry()["out"]


# ------------------------------------------------------------------- the owner's setting

def test_only_the_owner_sees_and_sets_what_a_linked_folder_allows(linked):
    from fastapi.testclient import TestClient
    from localm import auth, scopes
    from localm.inference.http_server import create_app
    owner = auth.generate_key()
    auth.set_api_key(owner)
    scoped = auth.create_key("scoped", [scopes.CONFIG_READ, scopes.CONFIG_WRITE],
                             allow_privileged=True)["key"]
    with TestClient(create_app(None)) as c:
        def ask(key, method, url, **kw):
            return c.request(method, url, headers={"Authorization": f"Bearer {key}"}, **kw)
        fields = {f["key"]: f for f in ask(owner, "GET", "/v1/config/schema").json()["fields"]}
        assert fields[removal.LINKED_KEY]["linked_folder"] == str(linked)
        assert removal.LINKED_KEY not in ask(scoped, "GET", "/v1/config/schema").text
        body = {removal.LINKED_KEY: "all"}
        assert ask(scoped, "PATCH", "/v1/config", json=body).status_code == 403
        assert removal.linked_setting() == "placed"
        assert ask(owner, "PATCH", "/v1/config", json={removal.LINKED_KEY: "yes"}).status_code == 400
        assert ask(owner, "PATCH", "/v1/config", json=body).status_code == 200
        assert removal.linked_setting() == "all"
