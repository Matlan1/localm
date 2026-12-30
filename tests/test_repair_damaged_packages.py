# SPDX-License-Identifier: AGPL-3.0-or-later
"""``update --repair`` names a package with lost files and installs it again with the real uv;
a repair that fails leaves everything as it was, and the user's own packages are left alone."""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest

from localm import updater, updater_components, updater_parts, updater_runtime
from localm.bugreport import LocalmError
from localm.update_mechanism import steps_packages
from tests import test_update_steps_packages as steps_world
from tests._update_mechanism import REPO
from tests.test_update_mechanism_packages import tree

world = steps_world.world
INFO = "alpha-1.0.dist-info"


@pytest.fixture
def install(world, tmp_path, monkeypatch):
    """An install with alpha, beta and extra of its lock, whose files are the ones in uv's
    store, and the user's own ``mine``, whose file is gone."""
    world.env["UV_LINK_MODE"] = "hardlink"
    root = steps_world._install(world, tmp_path)
    shutil.rmtree(root / ".localm-update")
    (root / "scripts").mkdir()
    shutil.copy2(REPO / "scripts" / "setup_failure.py", root / "scripts")
    site = updater_components.site_packages(root / ".venv")
    assert (site / "alpha/v1.py").stat().st_nlink > 1
    _leftover(site, "mine-1.0", "mine", "1.0")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(updater, "_uv_for_deps", lambda target: world.uv)
    monkeypatch.setattr(updater, "_require_deps_source", lambda target: None)
    monkeypatch.setattr(updater, "_deps_env", lambda target: dict(world.env))
    monkeypatch.setattr(updater_parts, "_FOUND", {})
    return root, site


def _leftover(site: Path, folder: str, name: str, version: str) -> None:
    info = site / f"{folder}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
    (info / "RECORD").write_text(f"{name}_gone.py,,3\n", encoding="utf-8")


DAMAGE = {
    "a file is gone": lambda s: (s / "alpha/v1.py").unlink(),
    "a file is emptied": lambda s: (s / "alpha/v1.py").write_bytes(b""),
    "one is emptied, one cut": lambda s: ((s / "alpha/v1.py").write_bytes(b""),
                                          (s / "alpha/__init__.py").write_bytes(b"V = ")),
    "RECORD is gone": lambda s: (s / INFO / "RECORD").unlink(),
    "RECORD is empty": lambda s: (s / INFO / "RECORD").write_bytes(b""),
    "RECORD is zeros": lambda s: (s / INFO / "RECORD").write_bytes(b"\0" * 300),
    "RECORD is no text": lambda s: (s / INFO / "RECORD").write_bytes(b"\xff\xfe\0alpha"),
    "METADATA is gone": lambda s: (s / INFO / "METADATA").unlink(),
    "METADATA is empty": lambda s: (s / INFO / "METADATA").write_bytes(b""),
    "an old folder is left": lambda s: _leftover(s, "alpha-0.9", "alpha", "0.9"),
}


def _again(root, found):
    return updater_parts._reinstall_deps(root, runner=None, say=lambda _m: None, found=found)


def _content(site: Path) -> dict:
    return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


@pytest.mark.parametrize("damage", DAMAGE)
def test_a_damaged_package_is_found_and_whole_again_after_the_repair(install, world, damage):
    root, site = install
    good, mine = (site / "alpha/v1.py").read_bytes(), _content(site / "mine-1.0.dist-info")
    init = (site / "alpha/__init__.py").read_bytes()
    DAMAGE[damage](site)
    found = updater_parts.damaged(root, updater_components)
    assert (found["names"], found["foreign"]) == (["alpha"], ["mine"])
    assert _again(root, found) == "reinstalled alpha"
    assert updater_parts.damaged(root, updater_components)["names"] == []
    assert (site / "alpha/v1.py").read_bytes() == good and (site / "alpha/__init__.py").read_bytes() == init
    world.run(root, "venv", "--python", sys.executable, "another")
    world.run(root, "pip", "install", "--python", "another", "--index-url", world.index.url, "alpha==1.0")
    new = updater_components.site_packages(root / "another") / "alpha"
    assert ((new / "v1.py").read_bytes(), (new / "__init__.py").read_bytes()) == (good, init)
    assert [p.name for p in site.glob("alpha-*.dist-info")] == [INFO]
    assert _content(site / "mine-1.0.dist-info") == mine
    assert not list(root.glob(".venv?*")) and not (root / ".localm-update/job.json").exists()


@pytest.mark.parametrize("damage", ["a file is gone", "RECORD is zeros"])   # uv writes a RECORD of its own
def test_a_whole_package_in_uvs_store_is_not_fetched_from_the_network(install, world, damage):
    root, site = install
    world.index.stop()
    DAMAGE[damage](site)
    assert _again(root, updater_parts.damaged(root, updater_components)) == "reinstalled alpha"


@pytest.mark.parametrize("damage", ["a file is emptied", "METADATA is empty"])
def test_without_network_a_package_damaged_in_uvs_store_stays_as_it_was(install, world, damage):
    root, site = install
    DAMAGE[damage](site)
    world.index.stop()
    before, found, said = tree(root), updater_parts.damaged(root, updater_components), []
    with pytest.raises(LocalmError, match="previous ones were put back"):
        updater_parts._reinstall_deps(root, runner=None, say=said.append, found=found)
    assert "uv's own copy of alpha is damaged too or not there; fetching from the network..." in said
    assert tree(root) == before


@pytest.mark.parametrize("other", ["0.9", "9.0"])
def test_of_two_damaged_folders_the_version_of_the_lock_is_fetched(install, other):
    root, site = install
    _leftover(site, f"alpha-{other}", "alpha", other)
    DAMAGE["a file is gone"](site)
    found = updater_parts.damaged(root, updater_components)
    assert (found["packages"], found["clear"]) == ([("alpha", "1.0")], [f"alpha-{other}.dist-info"])
    _again(root, found)
    assert [p.name for p in site.glob("alpha-*.dist-info")] == [INFO]


@pytest.mark.parametrize("damage, moved", [*((d, True) for d in DAMAGE), ("a file is gone", False)])
def test_a_repair_that_fails_leaves_the_damaged_package_as_it_was(install, monkeypatch, damage, moved):
    root, site = install
    if not moved:   # as off Windows, where no file is moved aside first
        monkeypatch.setattr(updater_components, "move_replaced_aside", lambda *_a: [])
    DAMAGE[damage](site)
    if damage == "an old folder is left":
        DAMAGE["a file is gone"](site)
    before = tree(root)
    found = updater_parts.damaged(root, updater_components)

    def half(*_a, **_k):
        # What uv has already changed when it ends in the middle.
        if found["partial"]:
            (site / "alpha/__init__.py").unlink(missing_ok=True)
            (site / "alpha/__init__.py").write_text("V = 'half'\n", encoding="utf-8")
        raise OSError("the connection was lost")
    monkeypatch.setattr(steps_packages, "reinstall", half)
    with pytest.raises(LocalmError, match="previous ones were put back") as failed:
        _again(root, found)
    assert "the connection was lost" in failed.value.reason
    assert tree(root) == before
    assert updater_parts.damaged(root, updater_components) == found


def test_the_users_own_packages_are_never_fetched(install):
    root, site = install
    (site / "beta/v1.py").unlink()
    (site / "beta-1.0.dist-info/direct_url.json").write_text('{"url": "file:///x"}', encoding="utf-8")
    _leftover(site, "torch-2.9.0+cu126", "torch", "2.9.0+cu126")
    _leftover(site, "rocm_sdk_core-7.13.0", "rocm-sdk-core", "7.13.0")
    found = updater_parts.damaged(root, updater_components)
    assert found["foreign"] == ["beta", "mine"]
    assert found["packages"] == [("rocm-sdk-core", "7.13.0"), ("torch", "2.9.0+cu126")]


def test_the_files_are_looked_for_in_a_process_of_its_own_and_once(install, monkeypatch):
    root, site = install
    ran, real = [], updater_parts.subprocess.run
    monkeypatch.setattr(updater_parts.subprocess, "run", lambda argv, **kw: ran.append(argv) or real(argv, **kw))
    assert updater_parts.damaged(root, updater_components) == updater_parts.damaged(root, updater_components, kept=True)
    assert [argv[-3:] for argv in ran] == [["packages", "--site", str(site)]]


def test_without_the_script_of_setup_nothing_is_looked_for(install):
    root, _site = install
    (root / "scripts/setup_failure.py").unlink()
    assert not any(updater_parts.damaged(root, updater_components).values())


@pytest.fixture
def parts(install, monkeypatch):
    """The install whose other parts all match."""
    monkeypatch.setattr(updater_runtime, "plan", lambda *a, **k: {})
    monkeypatch.setattr(updater_components, "plan", lambda *a, **k: [])
    monkeypatch.setattr(updater_parts, "venv_part", lambda root, app: {
        "install_record": app, "install_record_matches": True, "install_record_problem": False,
        "deps_problems": [], "problems": []})
    return install


def test_lost_files_are_a_difference_only_where_they_were_asked_for(parts):
    root, site = parts
    assert updater_parts.installed_parts(root, files="known")["damaged"] is None
    assert updater_parts.installed_parts(root, files="now")["consistent"] is True
    (site / "alpha/v1.py").unlink()
    first = updater_parts.installed_parts(root)
    assert first["consistent"] is True and first["damaged"] is None
    assert updater_parts.installed_parts(root, files="kept")["consistent"] is True
    now = updater_parts.installed_parts(root, files="now")
    assert now["problems"] == ["files of these packages are missing: alpha"]
    assert updater_parts.installed_parts(root, files="known")["problems"] == now["problems"]
    res = updater_parts.repair(installed=root)
    assert res["notes"] == ["reinstalled alpha"] and res["restart_needed"] is True
    assert updater_parts.installed_parts(root, files="kept")["consistent"] is True


def test_a_file_that_differs_is_kept_and_named_as_the_users_or_damaged(parts):
    root, site = parts
    (site / "alpha/v1.py").unlink()
    (site / "alpha/__init__.py").write_text("V = 'mine'\n", encoding="utf-8")
    (site / "beta/v1.py").write_bytes(b"")
    whole = (site / "beta/__init__.py").read_bytes()
    (site / "beta/__init__.py").write_bytes(whole[:4])   # cut off by the damage
    updater_parts.repair(installed=root)
    kept = sorted((root / ".venv/.localm-kept").rglob("*.py"))
    assert [(p.parent.name, p.read_bytes()) for p in kept] == [("alpha", b"V = 'mine'" + os.linesep.encode()),
                                                              ("beta", whole[:4])]
    assert (site / "beta/__init__.py").read_bytes() == whole
    assert "mine" not in (site / "alpha/__init__.py").read_text(encoding="utf-8")
    [said] = updater_parts.installed_parts(root)["last_steps"]
    assert said["part"] == "repair" and said["note"].startswith(
        "alpha/__init__.py, beta/__init__.py: not as in the package. If you changed these files, ")
    assert Path(said["note"].partition("are in ")[2]) in kept[0].parents


def test_a_look_that_fails_is_no_problem_of_the_install(parts, monkeypatch, capsys, caplog):
    from localm.cli import maintenance
    root, _site = parts
    (root / "scripts/setup_failure.py").write_text("raise PermissionError('denied')", encoding="utf-8")
    now = updater_parts.installed_parts(root, files="now")
    assert (now["consistent"], now["problems"], now["damaged"]["failed"]) == (
        True, [], "PermissionError: denied")
    assert "could not look for damaged packages: PermissionError: denied" in caplog.text
    monkeypatch.setattr(updater, "repo_root", lambda: root)
    for show in (maintenance._update_repair, importlib.import_module("localm.cli.doctor")._check_installed_parts):
        show()
        assert "could not look for packages with lost files: PermissionError: denied" in " ".join(capsys.readouterr().out.split())


def test_the_terminal_names_the_users_own_package_without_offering_the_repair(parts, monkeypatch, capsys):
    from localm.cli import maintenance
    doctor = importlib.import_module("localm.cli.doctor")
    root, _site = parts
    monkeypatch.setattr(updater, "repo_root", lambda: root)
    for show in (maintenance._update_repair, doctor._check_installed_parts):
        show()
        said = " ".join(capsys.readouterr().out.split()).lower()
        assert "not from localm: files of these packages are missing: mine" in said
        assert "parts that differ" not in said and "repair:" not in said


def test_a_repair_stands_when_its_note_cannot_be_written(install, monkeypatch):
    root, site = install
    DAMAGE["a file is gone"](site)
    found = updater_parts.damaged(root, updater_components)
    monkeypatch.setattr(updater_parts, "_keep_different", lambda *_a: "alpha is another file now")
    real = updater._write_json_atomic

    def refused(path, obj):
        if path.name == updater_parts.REPAIR_STATUS:
            raise PermissionError("held by another program")
        real(path, obj)

    monkeypatch.setattr(updater, "_write_json_atomic", refused)
    said = []

    result = updater_parts._reinstall_deps(root, runner=None, say=said.append, found=found)

    assert result == "reinstalled alpha"
    assert "alpha is another file now" in said
