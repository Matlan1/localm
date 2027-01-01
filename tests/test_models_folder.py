# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose the files in the models folder are, on real folders: who owns what in a new, a
shared and an existing data folder, what the scan lists, and what removing deletes on
each surface."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import localm.config as config
import localm.install_manifest as im
import localm.model_manager as mm
from localm import models_folder as mf
from localm.model_manager import placing, registry as reg_mod
from tests.test_url_pull_resume import _RangeServer


def gguf(path: Path) -> Path:
    """A small GGUF the scan accepts, last written an hour ago."""
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s)) + s.encode()
    head = (b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 1, 1)
            + text("general.architecture") + struct.pack("<I", 8) + text("llama")
            + text("token_embd.weight") + struct.pack("<I", 1) + struct.pack("<Q", 256)
            + struct.pack("<IQ", 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + b"\0" * (-len(head) % 32) + os.urandom(4096))
    old = time.time() - 3600
    os.utime(path, (old, old))
    return path


def link(place: Path, target: Path) -> None:
    """*place* leads to *target*: a junction on Windows, a symbolic link elsewhere."""
    target.mkdir(parents=True, exist_ok=True)
    place.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(place))
    else:
        place.symlink_to(target, target_is_directory=True)


@pytest.fixture
def use(tmp_path, monkeypatch):
    """``use(home)`` makes *home* the data folder, as a start of localm would."""
    from localm import instances
    monkeypatch.setattr(instances, "snapshot", lambda *a, **kw: [])

    def _use(home: Path) -> Path:
        own = mf.own_folder(home)
        for mod in (config, mm):
            monkeypatch.setattr(mod, "HOME_DIR", home)
            monkeypatch.setattr(mod, "MODELS_DIR", own)
            monkeypatch.setattr(mod, "REGISTRY_FILE", home / "registry.json")
        monkeypatch.setattr(reg_mod, "REGISTRY_FILE", home / "registry.json")
        monkeypatch.setattr(config, "CONFIG_FILE", home / "config.json")
        config._dirs_made.clear()
        config.ensure_dirs()
        return own
    return _use


def scan() -> dict:
    mm.sync_models_dir(backfill_mmproj=False)
    return {n: Path(e["path"]).resolve() for n, e in config.load_registry().items()}


# ---------------------------------------------------------------- whose folder

def _files(home: Path, *names: str) -> Path:
    for n in names:
        (home / n).parent.mkdir(parents=True, exist_ok=True)
        (home / n).write_text("{}", encoding="utf-8")
    return home


@pytest.mark.parametrize("names, shared", [
    ([], False),
    (["config.json", "logs/a.log", "tmp/x", "locks/y", "pending-pulls/z"], False),
    (["desktop.ini", "lost+found/x", "$RECYCLE.BIN/x"], False),
    (["settings.json", "bin/lms.exe"], True),
    (["Llama-Q4.gguf"], True),
    (["models/pub/repo/T.gguf"], True),
    ([".localm-data", "Llama.gguf", "models/T.gguf"], False),
    (["registry.json", "notes.txt", "models/T.gguf"], False),
    (["registry.json.bak", "notes.txt", "models/T.gguf"], False),
])
def test_what_a_first_start_makes_of_a_data_folder(tmp_path, use, names, shared):
    home = _files(tmp_path / "home", *names)
    own = use(home)
    assert own == (home / "models" / "localm" if shared else home / "models")
    kept = json.loads((home / mf.FILE).read_text(encoding="utf-8"))
    assert kept == {"shared": shared, "link": False}
    # The answer stays when the signs it was read from are gone, or others appear.
    _files(home, "registry.json", ".localm-data", "of-somebody-else.txt")
    assert mf.own_folder(home) == own


def test_an_empty_models_folder_is_localms_and_a_link_to_an_empty_one_is_not(tmp_path, use):
    (tmp_path / "a" / "models").mkdir(parents=True)
    assert use(tmp_path / "a") == tmp_path / "a" / "models"
    link(tmp_path / "b" / "models", tmp_path / "drive")
    assert use(tmp_path / "b") == tmp_path / "b" / "models" / "localm"
    assert (tmp_path / "drive" / "localm").is_dir()


def _refuse(monkeypatch, times: float) -> list:
    """Make the next *times* reads of the kept answer fail as they do while another
    process is replacing the file. Returns the refused reads."""
    import builtins

    import localm.storekit as storekit
    real, refused = builtins.open, []

    def _open(path, *a, **kw):
        if str(path).endswith(mf.FILE) and len(refused) < times:
            refused.append(path)
            raise PermissionError(13, "The process cannot access the file", str(path))
        return real(path, *a, **kw)
    read_bytes = Path.read_bytes

    def _read_bytes(self):
        if self.name == mf.FILE and len(refused) < times:
            refused.append(self)
            raise PermissionError(13, "The process cannot access the file", str(self))
        return read_bytes(self)
    monkeypatch.setattr(Path, "read_bytes", _read_bytes)
    monkeypatch.setattr(storekit, "open", _open, raising=False)
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: True)
    monkeypatch.setattr(storekit, "_transient_backoff", lambda attempt: None)
    return refused


@pytest.mark.parametrize("shared", [True, False])
def test_a_read_refused_for_a_moment_changes_nothing(tmp_path, use, monkeypatch, shared):
    home = _files(tmp_path / "home", *(["models/T.gguf"] if shared else []))
    own = use(home)
    mf.set_always(home, True)
    kept = (home / mf.FILE).read_bytes()
    for ask in (lambda: mf.own_folder(home) == own, lambda: mf.always(home),
                lambda: mf.remember(home, own) is None):
        with monkeypatch.context() as m:
            refused = _refuse(m, 3)
            assert ask()
            assert len(refused) == 3
    assert (home / mf.FILE).read_bytes() == kept
    with monkeypatch.context() as m:
        _refuse(m, 3)
        mf.set_always(home, False)
    after = json.loads((home / mf.FILE).read_text(encoding="utf-8"))
    assert after == {**json.loads(kept), "always": None}


def test_what_cannot_be_read_is_never_written_over(tmp_path, use, monkeypatch):
    home = tmp_path / "home"
    own = use(home)
    gguf(own / "A-Q4.gguf")
    scan()
    kept = (home / mf.FILE).read_bytes()
    assert (home / (mf.FILE + ".bak")).is_file()
    with monkeypatch.context() as m:
        _refuse(m, 10**6)
        for change in (lambda: mf.set_always(home, True),
                       lambda: mf.take_off(home, own / "A-Q4.gguf", "A-Q4", {})):
            with pytest.raises(OSError, match="cannot be read"):
                change()
        mf.remember(home, own)
        mf.note(home, [own / "A-Q4.gguf"])
        config._dirs_made.clear()
        config.ensure_dirs()
    assert (home / mf.FILE).read_bytes() == kept


@pytest.mark.parametrize("shared", [True, False])
def test_while_unreadable_localm_keeps_its_folder_and_deletes_nothing_unasked(
        tmp_path, use, monkeypatch, shared):
    home = tmp_path / "home"
    gguf(home / "models" / "Theirs-Q4.gguf") if shared else None
    own = use(home)
    gguf(own / "Mine-Q4.gguf")
    listed = set(scan())
    _refuse(monkeypatch, 10**6)
    assert use(home) == own and set(scan()) == listed
    before = files(home)
    name = "Theirs-Q4" if shared else "Mine-Q4"
    assert mm.remove_models([name])[0].error == (
        f"'{name}' will be listed again: {home / mf.FILE} cannot be changed. "
        "Restart LocaLM, then remove it again.")
    assert files(home) == before


@pytest.mark.parametrize("damage", [
    b"", b"\0" * 300, b"{broken", b"[]", '{"shared": false}'.encode("utf-16")])
@pytest.mark.parametrize("backup", [True, False])
def test_a_damaged_file_does_not_lose_the_folder_or_a_removal(tmp_path, use, backup, damage):
    home = tmp_path / "home"
    theirs = gguf(home / "models" / "Theirs-Q4.gguf")
    own = use(home)
    mine = gguf(own / "Mine-Q4.gguf")
    scan()
    mm.remove_models(["Theirs-Q4"])
    mf.set_always(home, True)
    (home / mf.FILE).write_bytes(damage)
    if not backup:
        (home / (mf.FILE + ".bak")).unlink()
    assert use(home) == own
    assert set(scan()) == ({"Mine-Q4"} if backup else {"Mine-Q4", "Theirs-Q4"})
    done = mm.remove_models(["Theirs-Q4", "Mine-Q4"])
    assert not any(m.error for m in done) and set(scan()) == set()
    assert theirs.is_file() and not mine.exists()
    mf.set_always(home, True)
    assert mf.always(home)
    for name in (mf.FILE, mf.FILE + ".bak"):
        assert json.loads((home / name).read_bytes())["shared"] is True


def test_the_file_is_never_missing_and_a_refused_write_leaves_it(tmp_path, use, monkeypatch):
    home = _files(tmp_path / "home", "models/T.gguf")
    use(home)
    real, there = mf.atomic_write, []

    def _write(path, text):
        there.append((home / mf.FILE).is_file())
        real(path, text)
        there.append((home / mf.FILE).is_file())
    with monkeypatch.context() as m:
        m.setattr(mf, "atomic_write", _write)
        mf.set_always(home, True)
    assert there == [True] * 4
    kept = [(home / n).read_bytes() for n in (mf.FILE, mf.FILE + ".bak")]
    assert kept[0] == kept[1]

    def _full(path, text):
        raise OSError(28, "No space left on device", str(path))
    with monkeypatch.context() as m:
        m.setattr(mf, "atomic_write", _full)
        with pytest.raises(OSError):
            mf.set_always(home, False)
    assert [(home / n).read_bytes() for n in (mf.FILE, mf.FILE + ".bak")] == kept


@pytest.mark.parametrize("wrong", [{"notes": []}, {"notes": None}, {"off_list": None}])
def test_values_of_the_wrong_kind_stop_nothing(tmp_path, use, wrong):
    home = tmp_path / "home"
    if "off_list" in wrong:
        gguf(home / "models" / "A-Q4.gguf")
    own = use(home)
    if "notes" in wrong:
        gguf(own / "A-Q4.gguf")
    (home / mf.FILE).write_text(json.dumps(
        {**json.loads((home / mf.FILE).read_bytes()), **wrong}), encoding="utf-8")
    assert set(scan()) == {"A-Q4"}
    assert not mm.remove_models(["A-Q4"])[0].error and set(scan()) == set()


@pytest.mark.parametrize("linked", [True, False])
def test_a_damaged_file_of_localms_own_folder(tmp_path, use, linked):
    """Nothing says whose the files are, so none goes unasked, and the list still works."""
    home = tmp_path / "home"
    own = use(home)
    gguf(own / "A-Q4.gguf")
    scan()
    if linked:
        shutil.move(own, tmp_path / "big")
        link(home / "models", tmp_path / "big")
    (home / mf.FILE).write_bytes(b"\0" * 300)
    (home / (mf.FILE + ".bak")).unlink()
    use(home)
    scan()
    assert deletes("A-Q4") == {"A-Q4": (False, True)}
    mm.remove_models(["A-Q4"])
    assert set(scan()) == set() and (own / "A-Q4.gguf").is_file()
    assert mm.add_local(str(gguf(tmp_path / "dl" / "New-Q4.gguf")), store="copy")
    assert deletes("New-Q4") == {"New-Q4": (True, False)}


def test_a_copied_data_folder_keeps_the_answer(tmp_path, use):
    home = _files(tmp_path / "home", "models/T.gguf")
    use(home)
    config.update_registry(lambda r: None)
    shutil.copytree(home, tmp_path / "copy")
    assert mf.is_shared(mf.own_folder(tmp_path / "copy"))


@pytest.mark.parametrize("command", [["info"], ["list"], ["config", "update_url", ""]])
def test_every_first_command_leaves_the_right_answer(tmp_path, command):
    home = _files(tmp_path / "home", "models/pub/repo/T.gguf")
    env = {**os.environ, "LOCALM_HOME": str(home), "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, "-m", "localm", *command], env=env, capture_output=True,
                   timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert mf.own_folder(home) == home / "models" / "localm"
    _files(home, "registry.json")
    assert mf.own_folder(home) == home / "models" / "localm"


def test_setup_keeps_the_answer_before_it_writes_its_own_note(tmp_path, capsys):
    shared, empty = _files(tmp_path / "AI", "models/T.gguf"), tmp_path / "new"
    for clone, folder in (("one", shared), ("two", empty)):
        (tmp_path / clone).mkdir()
        assert im.main(["prepare-data", "--root", str(tmp_path / clone),
                        "--data-dir", str(folder)]) == 0
    out = capsys.readouterr().out
    assert mf.is_shared(mf.own_folder(shared)) and not mf.is_shared(mf.own_folder(empty))
    assert out.count("Models in this folder stay where they are.") == 1


def test_locks_and_records_stay_in_the_data_folder(tmp_path, use):
    from localm.model_manager import pending_pulls, pull
    from localm.inference import embedder
    home = _files(tmp_path / "home", "models/T.gguf")
    own = use(home)
    for path in (pull._part_lock_dir("x"), pull._snapshot_lock_path("x"),
                 pending_pulls.records_dir(), reg_mod.replacement_records()):
        assert home in path.parents and home / "models" not in path.parents
    assert embedder._embeddings_dir() == mf.own_folder(config.home_dir()) / "embeddings"
    assert own.is_dir()


# ---------------------------------------------------------------- the scan

@pytest.fixture
def shared(tmp_path, use):
    """A shared data folder: another program's model in ``models``, one directly in the
    data folder, a folder model with the user's notes, and one localm copied in."""
    home = tmp_path / "home"
    gguf(home / "models" / "pub" / "repo" / "Theirs-Q4.gguf")
    gguf(home / "Loose-Q4.gguf")
    fine = home / "models" / "Finetune"
    _files(fine, "config.json", "tokenizer.json", "notes.txt")
    (fine / "config.json").write_text('{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}')
    (fine / "model.safetensors").write_bytes(b"\x02\0\0\0\0\0\0\0{}" + b"x" * 999)
    use(home)
    assert mm.add_local(str(gguf(tmp_path / "dl" / "Mine-Q4.gguf")), store="copy")
    assert set(scan()) == {"Theirs-Q4", "Loose-Q4", "Finetune", "Mine-Q4"}
    return home


def test_a_shared_folder_is_listed_and_new_models_appear(shared):
    listed = scan()
    assert listed["Mine-Q4"].parent == (shared / "models" / "localm").resolve()
    gguf(shared / "models" / "other" / "New-Q4.gguf")
    gguf(shared / "comfyui-models" / "unet" / "Flux-Q4.gguf")
    assert set(scan()) - set(listed) == {"New-Q4"}


def test_off_the_list_stays_off_until_it_changes_or_is_put_back(shared):
    entry = config.load_registry()["Theirs-Q4"]
    mm.remove_models(["Theirs-Q4", "Loose-Q4"])
    assert set(scan()) == {"Finetune", "Mine-Q4"}
    rows = mf.off_list(shared)
    assert set(rows) == {"models/pub/repo/Theirs-Q4.gguf", "Loose-Q4.gguf"}
    assert mm.put_back_on_list("models/pub/repo/Theirs-Q4.gguf") == "Theirs-Q4"
    assert config.load_registry()["Theirs-Q4"] == entry
    gguf(shared / "Loose-Q4.gguf").write_bytes(
        (shared / "Loose-Q4.gguf").read_bytes() + b"more")
    os.utime(shared / "Loose-Q4.gguf", (1.7e9, 1.7e9))
    assert "Loose-Q4" in scan()


def test_adding_a_model_that_is_off_the_list_brings_it_back(shared):
    mm.remove_models(["Theirs-Q4"])
    assert mm.add_local(str(shared / "models" / "pub" / "repo" / "Theirs-Q4.gguf"))
    assert mf.off_list(shared) == {} and "Theirs-Q4" in scan()


def test_a_link_that_leads_nowhere_is_named_and_no_folder_is_made(tmp_path, use, capsys):
    home = tmp_path / "home"
    link(home / "models", tmp_path / "drive")
    use(home)
    shutil.rmtree(tmp_path / "drive")
    config._dirs_made.clear()
    config.ensure_dirs()
    assert not (home / "models").exists()
    said = f"Your models folder is not connected: {os.path.realpath(home / 'models')}"
    assert mm.sync_models_dir(backfill_mmproj=False).note.startswith(said)
    assert mm.pull_model("owner/repo:file.gguf") is False
    assert mm.add_local(str(gguf(tmp_path / "x.gguf")), store="copy") is False
    assert not (tmp_path / "drive").exists()


# ---------------------------------------------------------------- removing

def files(root: Path) -> set:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")
            if p.is_file() and p.suffix in (".gguf", ".safetensors", ".txt")}


@pytest.mark.parametrize("delete_file, gone", [
    (None, {"models/localm/Mine-Q4.gguf"}),
    (False, set()),
    (True, {"models/localm/Mine-Q4.gguf", "models/pub/repo/Theirs-Q4.gguf",
            "models/Finetune/model.safetensors", "models/Finetune/notes.txt"}),
])
def test_what_removing_deletes_in_a_shared_folder(shared, delete_file, gone):
    names = ["Theirs-Q4", "Loose-Q4", "Finetune", "Mine-Q4"]
    before = files(shared)
    plan = mm.plan_removal(names, delete_file)
    assert files(shared) == before
    done = mm.remove_models(names, delete_file)
    assert before - files(shared) == gone
    assert [(m.name, m.deletes) for m in done] == [(m.name, m.deletes) for m in plan]
    assert {m.name for m in plan if m.choice} == {"Theirs-Q4", "Finetune"}
    assert config.load_registry() == {} and scan() == {}


def test_a_dropped_model_in_localms_own_folder_goes(tmp_path, use):
    own = use(tmp_path / "home")
    gguf(own / "Dropped-Q4.gguf")
    assert set(scan()) == {"Dropped-Q4"}
    assert mm.remove_models(["Dropped-Q4"])[0].deletes
    assert files(own) == set()


def test_an_existing_shared_folder_deletes_as_before(tmp_path, use):
    home = tmp_path / "home"
    link(home / "models", tmp_path / "drive")
    _files(home, "registry.json")
    gguf(tmp_path / "drive" / "Theirs-Q4.gguf")
    use(home)
    scan()
    assert mm.remove_models(["Theirs-Q4"])[0].deletes
    assert files(tmp_path / "drive") == set()


def test_two_names_of_one_file_removed_together_delete_it(tmp_path, use):
    own = use(tmp_path / "home")
    gguf(own / "A-Q4.gguf")
    scan()
    assert mm.alias_model("A-Q4", "second")
    assert [m.deletes for m in mm.plan_removal(["A-Q4"])] == [False]
    assert [m.deletes for m in mm.plan_removal(["A-Q4", "second"])] == [True, True]
    mm.remove_models(["A-Q4"])
    assert files(own) == {"A-Q4.gguf"} and mf.off_list(tmp_path / "home") == {}
    mm.remove_models(["second"])
    assert files(own) == set()


def test_a_loaded_model_is_held_when_all_its_names_go(tmp_path, use):
    own = use(tmp_path / "home")
    path = gguf(own / "A-Q4.gguf")
    scan()
    mm.alias_model("A-Q4", "second")
    reg, loaded = config.load_registry(), [("A-Q4", str(path))]
    hold = reg_mod.engine_holding_model_file
    assert hold("A-Q4", reg, loaded) is None
    assert hold("A-Q4", reg, loaded, going=["A-Q4", "second"]) is not None


def test_a_loaded_model_in_a_shared_folder_is_held_when_its_file_is_to_go(shared):
    reg = config.load_registry()
    loaded = [("Theirs-Q4", reg["Theirs-Q4"]["path"])]
    hold = reg_mod.engine_holding_model_file
    assert hold("Theirs-Q4", reg, loaded) is None
    assert hold("Theirs-Q4", reg, loaded, delete_file=True) is not None


def test_a_split_model_goes_whole_or_not_at_all(tmp_path, use, monkeypatch):
    own = use(tmp_path / "home")
    parts = {gguf(own / f"Big-Q4-0000{i}-of-00002.gguf").name for i in (1, 2)}
    name = next(iter(scan()))
    real = placing.move_new

    def _second_is_open(src, dest):
        if src.name.startswith("Big-Q4-00002"):
            raise PermissionError(13, "in use", str(src))
        return real(src, dest)
    with monkeypatch.context() as m:
        m.setattr(placing, "move_new", _second_is_open)
        done = mm.remove_models([name])
    assert done[0].error.startswith("Nothing deleted, the file is in use: ")
    assert done[0].error.endswith("Big-Q4-00002-of-00002.gguf")
    assert files(own) == parts and name in config.load_registry()
    mm.remove_models([name])
    assert files(own) == set()


def test_a_file_that_cannot_get_its_name_back_is_named(tmp_path, use, monkeypatch):
    own = use(tmp_path / "home")
    for i in (1, 2):
        gguf(own / f"Big-Q4-0000{i}-of-00002.gguf")
    name, real = next(iter(scan())), placing.move_new

    def _stuck(src, dest):
        if src.suffix == ".rm" or src.name.startswith("Big-Q4-00002"):
            raise PermissionError(13, "in use", str(src))
        return real(src, dest)
    with monkeypatch.context() as m:
        m.setattr(placing, "move_new", _stuck)
        said = mm.remove_models([name])[0].error
    left = next(own.glob(".*.rm"))
    assert said.startswith("Nothing deleted, the file is in use: ")
    assert said.endswith(f". A file could not get its name back: {left}")
    assert name in config.load_registry()
    assert f"Left from removing a model: {left}" in mm.sync_models_dir(backfill_mmproj=False).note


def test_a_file_left_after_others_were_deleted_is_said(tmp_path, use, monkeypatch):
    own = use(tmp_path / "home")
    for i in (1, 2):
        gguf(own / f"Big-Q4-0000{i}-of-00002.gguf")
    name, real, calls = next(iter(scan())), Path.unlink, []

    def _second_stays(self, *a, **kw):
        if self.suffix == ".rm":
            calls.append(self)
            if self != calls[0]:
                raise PermissionError(13, "denied", str(self))
        return real(self, *a, **kw)
    monkeypatch.setattr(Path, "unlink", _second_stays)
    said = mm.remove_models([name])[0].error
    assert said == f"Not all files could be deleted: {calls[-1]}" and calls[-1].exists()
    assert config.load_registry() == {}


def test_a_list_that_cannot_be_written_does_not_hide_what_was_done(tmp_path, use, monkeypatch):
    own = use(tmp_path / "home")
    for n in ("A", "B"):
        gguf(own / f"{n}-Q4.gguf")
    scan()
    real = mm.update_registry

    def _first_fails(change):
        monkeypatch.setattr(mm, "update_registry", real)
        raise TimeoutError("busy")
    monkeypatch.setattr(mm, "update_registry", _first_fails)
    done = mm.remove_models(["A-Q4", "B-Q4"])
    assert done[0].error == "'A-Q4' is still on the list: busy" and not done[1].error
    assert files(own) == set() and set(config.load_registry()) == {"A-Q4"}


def test_two_threads_keep_what_each_wrote(tmp_path, use):
    from concurrent.futures import ThreadPoolExecutor
    home = tmp_path / "home"
    own = use(home)
    paths = [gguf(own / f"M{i}-Q4.gguf") for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda p: mf._change(home, lambda d: d.setdefault("notes", {}).update(
            {p.name: 1})), paths))
    assert set(mf._read(home)["notes"]) == {p.name for p in paths}


def test_an_answer_that_could_not_be_written_does_not_make_a_shared_folder_localms(
        tmp_path, use, monkeypatch):
    home = _files(tmp_path / "home", "models/T.gguf")
    with monkeypatch.context() as m:
        m.setattr(mf, "remember", lambda *a: (_ for _ in ()).throw(OSError("full")))
        own = use(home)
    _files(home, "registry.json")
    assert not (home / mf.FILE).exists() and mf.own_folder(home) == own
    assert mf.is_shared(own)


def test_a_drive_root_behind_the_link_is_written_through_models(tmp_path, monkeypatch):
    root = "D:\\" if sys.platform == "win32" else "/mnt/d/"
    monkeypatch.setattr(mf, "is_link", lambda p: True)
    monkeypatch.setattr(mf.os.path, "realpath", lambda p: root)
    write = mf.through(tmp_path / "models")
    assert write(root + "a.gguf") == str(tmp_path / "models") + root[-1] + "a.gguf"
    assert write(str(tmp_path / "b.gguf")) == str(tmp_path / "b.gguf") or root == "D:\\"


@pytest.mark.skipif(sys.platform != "win32", reason="an open file can be renamed elsewhere")
def test_a_part_another_program_holds_open_stops_everything(tmp_path, use):
    own = use(tmp_path / "home")
    parts = [gguf(own / f"Big-Q4-0000{i}-of-00002.gguf") for i in (1, 2)]
    name = next(iter(scan()))
    with open(parts[1], "rb"):
        assert mm.remove_models([name])[0].error.endswith(parts[1].name)
    assert files(own) == {p.name for p in parts}


def test_always_belongs_to_the_folder_the_link_leads_to(tmp_path, use):
    home = tmp_path / "home"
    link(home / "models", tmp_path / "one")
    use(home)
    mf.set_always(home, True)
    assert mf.always(home)
    os.rmdir(home / "models") if sys.platform == "win32" else (home / "models").unlink()
    link(home / "models", tmp_path / "two")
    assert not mf.always(home)


# ---------------------------------------------------------------- a link made later

def unlink(place: Path) -> None:
    os.rmdir(place) if sys.platform == "win32" else place.unlink()


@pytest.fixture
def moved(tmp_path, use):
    """An own models folder with two models, moved to another drive and linked."""
    home = tmp_path / "home"
    own = use(home)
    gguf(own / "Old-Q4.gguf")
    fine = _files(own / "Folder", "config.json", "tokenizer.json", "read.txt")
    (fine / "config.json").write_text('{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}')
    (fine / "model.safetensors").write_bytes(b"\x02\0\0\0\0\0\0\0{}" + b"x" * 999)
    assert set(scan()) == {"Old-Q4", "Folder"}
    shutil.move(own, tmp_path / "big")
    link(home / "models", tmp_path / "big")
    assert use(home) == own
    return home


def deletes(*names: str) -> dict:
    return {m.name: (m.deletes, m.choice) for m in mm.plan_removal(names)}


def test_nothing_changes_for_localms_own_models_after_a_later_link(moved, tmp_path):
    assert deletes("Old-Q4", "Folder") == {"Old-Q4": (True, False), "Folder": (True, False)}
    assert mm.add_local(str(gguf(tmp_path / "dl" / "New-Q4.gguf")), store="copy")
    assert deletes("New-Q4") == {"New-Q4": (True, False)}
    assert all(m.deletes for m in mm.remove_models(["Old-Q4", "Folder", "New-Q4"]))
    assert files(tmp_path / "big") == set()


def test_what_another_program_puts_there_after_the_link_stays(moved, tmp_path):
    gguf(tmp_path / "big" / "Theirs-Q4.gguf")
    assert "Theirs-Q4" in scan()
    scan()
    assert deletes("Theirs-Q4") == {"Theirs-Q4": (False, True)}
    mm.remove_models(["Theirs-Q4"])
    assert (tmp_path / "big" / "Theirs-Q4.gguf").exists() and "Theirs-Q4" not in scan()


def test_models_listed_by_an_older_version_are_noted_after_the_update(tmp_path, use):
    home = tmp_path / "home"
    old = gguf(home / "models" / "Old-Q4.gguf")
    _files(home, ".localm-data")
    (home / "registry.json").write_text(
        '{"Old-Q4": {"path": "%s", "source": "hf:o/r"}}' % old.as_posix())
    use(home)
    scan()
    shutil.move(home / "models", tmp_path / "big")
    link(home / "models", tmp_path / "big")
    use(home)
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


@pytest.mark.parametrize("change", ["size", "time", "extra file", "never noted"])
def test_a_model_that_is_not_as_noted_is_not_localms(moved, tmp_path, change):
    name, big = ("Folder" if change == "extra file" else "Old-Q4"), tmp_path / "big"
    if change == "size":
        (big / "Old-Q4.gguf").write_bytes((big / "Old-Q4.gguf").read_bytes() + b"x")
        os.utime(big / "Old-Q4.gguf", (time.time() - 3600,) * 2)
    elif change == "time":
        os.utime(big / "Old-Q4.gguf", (1.7e9, 1.7e9))
    elif change == "extra file":
        _files(big / "Folder", "sub/theirs.txt")
    else:
        mf._change(moved, lambda d: d.pop("notes"))
    assert deletes(name) == {name: (False, True)}


def test_an_original_once_copied_in_is_not_localms(tmp_path, use):
    home, theirs = tmp_path / "home", tmp_path / "MyModels"
    original = gguf(theirs / "Qwen-Q4.gguf")
    time.sleep(2.5)
    own = use(home)
    shutil.copy2(original, own / "Qwen-Q4.gguf")
    scan()
    shutil.rmtree(own)
    link(home / "models", theirs)
    use(home)
    assert deletes("Qwen-Q4") == {"Qwen-Q4": (False, True)}


@pytest.mark.parametrize("how", ["second name", "copied over"])
def test_another_programs_file_under_a_noted_name_is_not_localms(tmp_path, use, how):
    """A hard link to its file, or a copy of it over localm's older one of the same name."""
    home, theirs = tmp_path / "home", tmp_path / "lms"
    own = use(home)
    if how == "copied over":
        gguf(own / "Qwen-Q4.gguf")
        scan()
        time.sleep(2.5)
    original = gguf(theirs / "Qwen-Q4.gguf")
    if how == "copied over":
        os.utime(original, (time.time() - 60,) * 2)
        time.sleep(2.5)
        shutil.copyfile(original, own / "Qwen-Q4.gguf")
        shutil.copystat(original, own / "Qwen-Q4.gguf")
    else:
        os.link(original, own / "Qwen-Q4.gguf")
    scan()
    scan()
    shutil.rmtree(own)
    link(home / "models", theirs)
    use(home)
    assert deletes("Qwen-Q4") == {"Qwen-Q4": (False, True)}


def test_a_copy_on_a_bigger_disk_stays_localms(tmp_path, use):
    home = tmp_path / "home"
    own = use(home)
    gguf(own / "Old-Q4.gguf")
    scan()
    shutil.copytree(own, tmp_path / "big")
    shutil.rmtree(own)
    link(home / "models", tmp_path / "big")
    use(home)
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


@pytest.mark.parametrize("unknown", ["when noted", "now"])
def test_without_a_creation_time_a_model_is_not_localms_after_a_link(
        tmp_path, use, monkeypatch, unknown):
    home = tmp_path / "home"
    own = use(home)
    gguf(own / "Old-Q4.gguf")
    with monkeypatch.context() as m:
        if unknown == "when noted":
            m.setattr(mf, "_born", lambda path, st: 0)
        scan()
    shutil.move(own, tmp_path / "big")
    link(home / "models", tmp_path / "big")
    use(home)
    if unknown == "now":
        monkeypatch.setattr(mf, "_born", lambda path, st: 0)
    assert deletes("Old-Q4") == {"Old-Q4": (False, True)}


@pytest.mark.parametrize("then", ["used", "empty", "empty while localm runs"])
def test_a_link_from_before_the_update_is_followed_when_it_goes(tmp_path, use, then):
    """Linked at the update, a normal folder again, later linked to another program's."""
    start, used = use if then != "empty while localm runs" else (lambda home: None), then == "used"
    home = _files(tmp_path / "home", "registry.json")
    gguf(tmp_path / "ext" / "Old-Q4.gguf")
    link(home / "models", tmp_path / "ext")
    own = use(home)
    scan()
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}
    unlink(home / "models")
    own.mkdir()
    start(home)
    if then != "empty":
        scan()
    if used:
        gguf(own / "Mine-Q4.gguf")
        scan()
        shutil.move(own, tmp_path / "lms")
    else:
        own.rmdir()
    gguf(tmp_path / "lms" / "Theirs-Q4.gguf")
    link(home / "models", tmp_path / "lms")
    start(home)
    scan()
    assert deletes("Theirs-Q4") == {"Theirs-Q4": (False, True)}
    if used:
        assert deletes("Mine-Q4") == {"Mine-Q4": (True, False)}


@pytest.mark.parametrize("then", ["files", "a link"])
def test_a_mounted_folder_that_is_away_is_still_the_mounted_one(
        tmp_path, use, monkeypatch, then):
    home = _files(tmp_path / "home", "registry.json")
    (home / "models").mkdir()
    with monkeypatch.context() as m:
        m.setattr(mf, "_mounted", lambda path: Path(path) == home / "models")
        own = use(home)

    def kept():
        return json.loads((home / mf.FILE).read_text(encoding="utf-8"))["link"]
    assert kept() == "mount"
    use(home)
    scan()
    assert kept() == "mount"
    if then == "files":
        gguf(own / "Mine-Q4.gguf")
        scan()
    else:
        own.rmdir()
        gguf(tmp_path / "lms" / "Theirs-Q4.gguf")
        link(home / "models", tmp_path / "lms")
        use(home)
        scan()
        assert deletes("Theirs-Q4") == {"Theirs-Q4": (False, True)}
    assert kept() is False


def test_a_link_made_while_localm_runs_counts(tmp_path, use):
    home = tmp_path / "home"
    own = use(home)
    own.rmdir()
    link(home / "models", tmp_path / "lms")
    gguf(tmp_path / "lms" / "Theirs-Q4.gguf")
    scan()
    assert deletes("Theirs-Q4") == {"Theirs-Q4": (False, True)}


def test_removing_the_link_and_making_it_again_changes_nothing(moved, tmp_path, use):
    unlink(moved / "models")
    use(moved)
    scan()
    (moved / "models").rmdir()
    link(moved / "models", tmp_path / "big")
    use(moved)
    scan()
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


def test_paths_are_kept_through_models_and_survive_a_move_of_the_target(moved, tmp_path, use):
    assert mm.add_local(str(gguf(tmp_path / "dl" / "New-Q4.gguf")), store="copy")
    kept = {n: e["path"] for n, e in config.load_registry().items()}
    assert all(Path(p).is_relative_to(moved / "models") for p in kept.values()), kept
    unlink(moved / "models")
    shutil.move(tmp_path / "big", tmp_path / "bigger")
    link(moved / "models", tmp_path / "bigger")
    use(moved)
    assert set(scan()) == set(kept) and all(Path(p).exists() for p in kept.values())


def test_localm_replaces_only_its_own_files_after_a_link(moved, tmp_path):
    big = tmp_path / "big"
    theirs = gguf(big / "Theirs-Q4.gguf")
    for dest, mine in ((big / "Old-Q4.gguf", True), (theirs, False)):
        new, before = gguf(tmp_path / "new.gguf"), dest.read_bytes()
        try:
            placing.put_over(new, moved / "models" / dest.name, placing.stamp(dest))
        except FileExistsError:
            assert not mine
        assert (dest.read_bytes() == before) is not mine
        assert mm.may_delete(moved / "models" / dest.name) is mine


@pytest.mark.parametrize("marked", [True, False])
def test_deleting_an_unfinished_download_spares_another_programs_folder(moved, tmp_path, marked):
    from localm.model_manager import pending_pulls
    folder = _files(tmp_path / "big" / "Repo", "config.json", "part.bin")
    if marked:
        (folder / reg_mod.SNAPSHOT_CLAIM).write_text('{"repo": "o/Repo"}', encoding="utf-8")
    pending_pulls._delete_partials({"request": {}, "files": [], "parts": [], "snapshot": {
        "dir": str(moved / "models" / "Repo"), "name": "Repo", "created": True, "size": 10**9}})
    assert folder.is_dir() is not marked


def test_a_model_is_not_pruned_while_its_drive_is_away(moved, tmp_path, monkeypatch):
    mm.remove_models(["Folder"])
    shutil.move(tmp_path / "big", tmp_path / "away")
    config._dirs_made.clear()
    mm.sync_models_dir(prune=True, backfill_mmproj=False)
    assert set(config.load_registry()) == {"Old-Q4"}


@pytest.mark.parametrize("complete", [True, False])
def test_a_repository_pull_takes_no_other_programs_folder(moved, tmp_path, monkeypatch, complete):
    """A complete copy is listed as it is; it is never replaced, and never becomes localm's."""
    import hashlib

    import huggingface_hub
    folder = tmp_path / "big" / "Repo"
    folder.mkdir()
    body = {"config.json": b'{"model_type": "llama"}', "tokenizer.json": b"{}",
            "model.safetensors": b"\x02\0\0\0\0\0\0\0{}"}
    for name, data in body.items():
        (folder / name).write_bytes(data)
    if not complete:
        (folder / "tokenizer.json").write_bytes(b"[1]")
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    listing = [SimpleNamespace(rfilename=n, size=len(d), lfs={
        "sha256": hashlib.sha256(d).hexdigest(), "size": len(d)}) for n, d in body.items()]

    class Api:
        def __init__(self, *a, **kw):
            pass

        def model_info(self, repo_id, **kw):
            return SimpleNamespace(siblings=listing, sha="0" * 40, gated=False)
    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kw: pytest.fail("fetched into another program's folder"))
    assert mm._pull_hf_snapshot("owner/Repo", "Repo") is complete
    assert mm._pull_hf_snapshot("owner/Repo", "Repo", redownload=True) is False
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert mm.is_shared_model_path(moved / "models" / "Repo")


def test_repair_in_place_only_of_localms_own_files(moved, tmp_path, monkeypatch):
    from localm.model_manager import gguf_scale_repair as repair
    theirs = gguf(tmp_path / "big" / "Theirs-Q4.gguf")
    asked = []
    monkeypatch.setattr(repair, "repair_in_place", lambda src, *a: (
        asked.append(Path(src).name), repair.RepairedCopy(Path(src), 0, True, True, 1))[1])
    monkeypatch.setattr(repair, "ensure_repaired_copy", lambda src, *a:
                        repair.RepairedCopy(Path(src), 0, True, True, 1))
    for path in (tmp_path / "big" / "Old-Q4.gguf", theirs):
        repair.repair_model_file(moved / "models" / path.name)
    assert asked == ["Old-Q4.gguf"]


# ---------------------------------------------------------------- the surfaces

def _rm(*args: str, answer: str = "y\n"):
    from localm.cli import main
    done = CliRunner().invoke(main, ["rm", *args], input=answer)
    return done.exit_code, " ".join(done.output.split())


def test_the_command_says_what_happens_and_does_it(shared):
    before = files(shared)
    code, out = _rm("Theirs-Q4", "Mine-Q4", answer="n\n")
    assert code == 1 and files(shared) == before
    assert "Remove 2 models?" in out
    assert out.index("Mine-Q4: Deleted from your disk:") < out.index(
        "Theirs-Q4: Only taken off the list, the file stays:")
    code, out = _rm("Theirs-Q4", "Mine-Q4")
    assert code == 0 and before - files(shared) == {"models/localm/Mine-Q4.gguf"}
    assert "Removed 'Theirs-Q4'. The file stays:" in out and "Removed 'Mine-Q4'. Deleted:" in out


def test_the_command_deletes_in_a_shared_folder_only_when_told(shared):
    mf.set_always(shared, True)
    before = files(shared)
    assert _rm("Theirs-Q4", "--yes")[0] == 0 and files(shared) == before
    assert _rm("Finetune", "--yes", "--delete-files")[0] == 0
    assert before - files(shared) == {"models/Finetune/model.safetensors",
                                      "models/Finetune/notes.txt"}


def test_an_unknown_name_stops_the_command_before_anything_goes(shared):
    before = files(shared)
    code, out = _rm("Mine-Q4", "nobody", "--yes")
    assert code == 1 and "Not found: nobody" in out and files(shared) == before


def test_the_mcp_tool_deletes_in_a_shared_folder_only_when_told(shared):
    from localm.plugins.mcpserver.server import BadArgument, EngineCache, build_tools
    remove = build_tools(EngineCache(default_model=None), enable_images=False,
                         enable_coder=False)["remove_model"]["handler"]
    before = files(shared)
    said = remove({"model": "Theirs-Q4"})["content"][0]["text"]
    assert said.startswith("Removed 'Theirs-Q4'. The file stays: ") and files(shared) == before
    with pytest.raises(BadArgument, match="'delete_file' must be true or false"):
        remove({"model": "Finetune", "delete_file": "yes"})
    said = remove({"model": "Finetune", "delete_file": True})["content"][0]["text"]
    assert said.startswith("Removed 'Finetune'. Deleted: ")
    assert not (shared / "models" / "Finetune").exists()


@pytest.fixture
def web(shared, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import localm.inference.http_server as hs
    from localm.plugins.gui.routes.models import mutation
    app, calls = FastAPI(), []
    jobs = SimpleNamespace(start_cli=lambda kind, args, **kw: (
        calls.append(args), SimpleNamespace(id="j"))[1])
    mutation.register(app, SimpleNamespace(active_model=lambda: None, jobs=jobs))
    owner = SimpleNamespace(yes=True)
    monkeypatch.setattr(hs, "caller_is_operator", lambda request: owner.yes)
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, calls=calls, owner=owner, home=shared)


def test_the_route_previews_and_passes_the_choice_on(web):
    names = ["Theirs-Q4", "Mine-Q4"]
    r = web.client.post("/api/models/remove", json={"models": names, "preview": True}).json()
    assert [(m["name"], m["deletes"], m["choice"]) for m in r["models"]] == [
        ("Theirs-Q4", False, True), ("Mine-Q4", True, False)]
    assert r["always"] is False and web.calls == []
    for sent, args in ((None, []), (True, ["--delete-files"]), (False, ["--keep-files"])):
        assert web.client.post("/api/models/remove", json={
            "models": names, "delete_file": sent}).status_code == 200
        assert web.calls[-1] == ["rm", *names, "--yes", *args]
    web.client.post("/api/models/remove", json={"model": "Mine-Q4", "always": True})
    assert web.calls[-1] == ["rm", "Mine-Q4", "--yes"] and mf.always(web.home)


def test_only_the_owner_can_delete_in_a_shared_folder(web):
    web.owner.yes = False
    ask = {"model": "Theirs-Q4"}
    r = web.client.post("/api/models/remove", json={**ask, "preview": True}).json()
    assert r["models"][0]["path"] is None and r["models"][0]["choice"] is False
    for more in ({"delete_file": True}, {"always": True}):
        assert web.client.post("/api/models/remove", json={**ask, **more}).status_code == 403
    assert web.client.post("/api/models/remove", json=ask).status_code == 200


def test_the_route_puts_a_model_back_on_the_list(web):
    mm.remove_models(["Theirs-Q4"])
    rows = web.client.get("/api/models/off-list").json()["models"]
    assert rows == [{"key": "models/pub/repo/Theirs-Q4.gguf", "name": "Theirs-Q4"}]
    assert web.client.post("/api/models/put-back", json={"key": rows[0]["key"]}).json() == {
        "model": "Theirs-Q4"}
    assert web.client.post("/api/models/put-back", json={"key": "models/no"}).status_code == 404


# ---------------------------------------------------------------- uninstall

@pytest.mark.parametrize("portable", [True, False])
@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("only_backup", [True, False])
def test_uninstall_leaves_what_is_not_localms_in_a_shared_folder(
        tmp_path, portable, linked, only_backup):
    clone = tmp_path / "clone"
    clone.mkdir()
    home = clone / "home" if portable else tmp_path / "AI"
    models = home / "models"
    if linked:
        link(models, tmp_path / "drive")
    gguf(models / "Theirs-Q4.gguf")
    im.prepare_data(clone, data_dir="" if portable else str(home), portable=portable)
    gguf(mf.own_folder(home) / "Mine-Q4.gguf")
    _files(home, "config.json", "tmp/x", "locks/y")
    if only_backup:
        (home / mf.FILE).unlink()

    im.uninstall(clone, purge_data=True, force=True)

    assert (models / "Theirs-Q4.gguf").exists() and not (models / "localm").exists()
    for gone in ("config.json", mf.FILE, mf.FILE + ".bak", "tmp", "locks"):
        assert not (home / gone).exists(), gone


# ---------------------------------------------------------------- a link of an older install, pointed elsewhere

@pytest.fixture
def linked_at_first(tmp_path, use):
    """An install of before the record whose models folder was a link, with one model in it."""
    home = _files(tmp_path / "home", "registry.json")
    gguf(tmp_path / "ext" / "Old-Q4.gguf")
    link(home / "models", tmp_path / "ext")
    use(home)
    scan()
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}
    return home


def _point(home: Path, target: Path) -> None:
    unlink(home / "models")
    link(home / "models", target)


def test_a_link_pointed_elsewhere_deletes_nothing_unasked(linked_at_first, tmp_path, use):
    theirs = gguf(tmp_path / "lms" / "Old-Q4.gguf")
    _point(linked_at_first, tmp_path / "lms")
    use(linked_at_first)
    assert deletes("Old-Q4") == {"Old-Q4": (False, True)}
    mm.remove_models(["Old-Q4"])
    assert theirs.exists() and (tmp_path / "ext" / "Old-Q4.gguf").exists()


def test_a_link_pointed_back_is_localms_again(linked_at_first, tmp_path, use):
    gguf(tmp_path / "lms" / "Old-Q4.gguf")
    _point(linked_at_first, tmp_path / "lms")
    use(linked_at_first)
    _point(linked_at_first, tmp_path / "ext")
    use(linked_at_first)
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


def test_what_localm_puts_there_after_the_repoint_is_its_own(linked_at_first, tmp_path, use):
    (tmp_path / "lms").mkdir()
    _point(linked_at_first, tmp_path / "lms")
    use(linked_at_first)
    assert mm.add_local(str(gguf(tmp_path / "dl" / "New-Q4.gguf")), store="copy")
    assert deletes("New-Q4") == {"New-Q4": (True, False)}


def test_a_record_without_the_place_gets_it_and_changes_nothing(linked_at_first, use):
    file = linked_at_first / mf.FILE
    kept = json.loads(file.read_text(encoding="utf-8"))
    assert kept.pop("target")
    for name in (file, file.with_name(mf.FILE + ".bak")):
        name.write_text(json.dumps(kept), encoding="utf-8")
    use(linked_at_first)
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}
    assert json.loads(file.read_text(encoding="utf-8"))["target"]


def test_a_place_that_is_away_for_a_while_changes_nothing(linked_at_first, tmp_path, use):
    before = json.loads((linked_at_first / mf.FILE).read_text(encoding="utf-8"))
    os.rename(tmp_path / "ext", tmp_path / "away")
    use(linked_at_first)
    assert json.loads((linked_at_first / mf.FILE).read_text(encoding="utf-8")) == before
    os.rename(tmp_path / "away", tmp_path / "ext")
    use(linked_at_first)
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


def test_no_place_is_written_down_while_the_link_leads_nowhere(linked_at_first, tmp_path, use):
    file = linked_at_first / mf.FILE
    kept = json.loads(file.read_text(encoding="utf-8"))
    del kept["target"]
    for name in (file, file.with_name(mf.FILE + ".bak")):
        name.write_text(json.dumps(kept), encoding="utf-8")
    os.rename(tmp_path / "ext", tmp_path / "away")
    use(linked_at_first)
    assert "target" not in json.loads(file.read_text(encoding="utf-8"))
    os.rename(tmp_path / "away", tmp_path / "ext")
    use(linked_at_first)
    assert json.loads(file.read_text(encoding="utf-8"))["target"]
    assert deletes("Old-Q4") == {"Old-Q4": (True, False)}


# ---------------------------------------------------------------- unfinished downloads of others

def _part(folder: Path, name: str, record: bool) -> Path:
    """An unfinished download *name*.part in *folder*, with localm's record beside it or not."""
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / (name + ".part")
    part.write_bytes(b"x" * 100)
    if record:
        part.with_name(part.name + ".json").write_text('{"url": "u"}', encoding="utf-8")
    return part


@pytest.mark.parametrize("ours", [True, False])
def test_a_download_replaces_only_its_own_unfinished_file(moved, ours):
    from localm.model_manager import pull
    part = _part(moved / "models", "tiny.gguf", ours)
    if ours:
        pull._start_part(part, {"url": "v"}).close()
        assert part.read_bytes() == b""
    else:
        with pytest.raises(FileExistsError, match="is not LocaLM's unfinished download"):
            pull._start_part(part, {"url": "v"})
        assert part.read_bytes() == b"x" * 100


@pytest.mark.parametrize("ours", [True, False])
def test_discarding_a_url_download_spares_another_programs_unfinished_file(moved, ours):
    from localm.model_manager import pull
    part = _part(moved / "models", "tiny.gguf", ours)
    assert pull.discard_partial_download("https://example.invalid/tiny.gguf") == (100 if ours else 0)
    assert part.exists() is not ours


@pytest.mark.parametrize("ours", [True, False])
def test_another_programs_temp_files_are_neither_deleted_nor_taken_over(moved, ours):
    from huggingface_hub._local_folder import _short_hash, get_local_download_paths
    from localm.model_manager import pull
    paths = get_local_download_paths(moved / "models", "tiny.gguf")
    folder = paths.metadata_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / (_short_hash(paths.metadata_path.name) + ".abc.incomplete")
    temp.write_bytes(b"x" * 100)
    if ours:
        pull._write_partial_owner(temp)
    stage = moved / "models" / pull._REPO_FOLDER_STAGING
    pull._take_over_partials(moved / "models", stage, "tiny.gguf")
    if not ours:
        assert temp.exists()
    assert pull.discard_partial_download("o/r:tiny.gguf") == (100 if ours else 0)
    assert temp.exists() is not ours


@pytest.mark.parametrize("ours", [True, False])
def test_deleting_an_unfinished_download_spares_another_programs_part(moved, ours):
    from localm.model_manager import pending_pulls
    part = _part(moved / "models", "tiny.gguf", ours)
    pending_pulls._delete_partials({"request": {}, "files": [], "snapshot": None,
                                    "parts": [{"path": str(part), "lock": "tiny.gguf"}]})
    assert part.exists() is not ours


def test_in_localms_own_folder_an_unfinished_file_without_a_record_still_goes(tmp_path, use):
    from localm.model_manager import pull
    own = use(tmp_path / "home")
    part = _part(own, "tiny.gguf", record=False)
    pull._start_part(part, {"url": "v"}).close()
    assert part.read_bytes() == b""


def test_another_programs_temp_file_is_not_offered_for_deletion(moved):
    from huggingface_hub._local_folder import _short_hash
    from localm.model_manager import pending_pulls, pull
    folder = moved / "models" / "repo" / ".cache" / "huggingface" / "download"
    folder.mkdir(parents=True)
    temp = folder / (_short_hash("tiny.gguf.metadata") + ".abc.incomplete")
    temp.write_bytes(b"x" * 100)
    (folder / "tiny.gguf.lock").write_bytes(b"")
    assert [o for o in pending_pulls._scan_orphans() if o["path"].name == temp.name] == []
    pull._write_partial_owner(temp)
    pull._partial_owner_path(temp).write_text('{"pid": 999999999}', encoding="utf-8")
    assert [o["path"].name for o in pending_pulls._scan_orphans()] == [temp.name]


def _serve(monkeypatch, body: bytes) -> None:
    """Every request of a URL pull is answered with *body*, with no name lookup."""
    monkeypatch.setattr("socket.getaddrinfo",
                        lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    monkeypatch.setattr("localm.netpolicy.pinned_request", _RangeServer(body))


def test_a_refused_url_download_is_not_kept_as_an_interrupted_one(moved, monkeypatch):
    from localm.model_manager import pending_pulls
    part = _part(moved / "models", "tiny.gguf", record=False)
    noted = []
    monkeypatch.setattr(pending_pulls, "note_part", lambda *a, **kw: noted.append(a))
    _serve(monkeypatch, b"0123456789")
    assert mm._pull_url("http://example.com/tiny.gguf", "tiny") is False
    assert part.read_bytes() == b"x" * 100 and noted == []


def test_the_record_of_an_unfinished_file_stays_when_the_finished_one_is_there(moved):
    part = _part(moved / "models", "tiny.gguf", record=True)
    dest = gguf(moved / "models" / "tiny.gguf")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    assert mm._pull_url("http://example.com/tiny.gguf", "tiny", expected_sha256=sha)
    assert part.with_name(part.name + ".json").exists()


def test_localms_unfinished_file_that_cannot_be_removed_keeps_a_record(moved, monkeypatch):
    from localm.model_manager import pull
    part = _part(moved / "models", "tiny.gguf", record=True)
    real = Path.unlink

    def held(path, *a, **kw):
        if path == part:
            raise PermissionError(13, "in use", str(path))
        return real(path, *a, **kw)
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", held)
        with pytest.raises(PermissionError):
            pull._start_part(part, {"url": "v"})
        pull._discard_part(part)
    assert not pull._anothers_partial(part, pull._part_record_path(part))
    pull._start_part(part, {"url": "v"}).close()


def test_a_file_without_a_record_that_cannot_be_removed_gets_none(moved, monkeypatch):
    from localm.model_manager import pull
    part = _part(moved / "models", "tiny.gguf", record=False)
    part.write_bytes(b"")
    real = Path.unlink

    def held(path, *a, **kw):
        if path == part:
            raise PermissionError(13, "in use", str(path))
        return real(path, *a, **kw)
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", held)
        with pytest.raises(PermissionError):
            pull._start_part(part, {"url": "v"})
        pull._discard_part(part)
    assert not part.with_name(part.name + ".json").exists()
