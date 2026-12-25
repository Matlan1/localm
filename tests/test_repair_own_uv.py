# SPDX-License-Identifier: AGPL-3.0-or-later
"""``update --repair`` whose uv is the one inside the venv it repairs, also when the
repair replaces that uv."""

from __future__ import annotations

import errno
from pathlib import Path

import pytest

from localm import _apply_update as au
from localm import updater, updater_parts
from localm.bugreport import LocalmError
from tests import test_update_mechanism_packages as tp
from tests.test_update_mechanism_packages import tree, versions, windows_only

pytestmark = windows_only
SYNC = [*tp.SYNC, "--offline", "--no-install-project"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Local wheels of two ``uv`` versions, each holding this interpreter's uv.exe."""
    w = tp.World(tmp_path_factory.mktemp("world"))
    program = Path(w.uv).read_bytes()
    for version, extra in (("1.0", b""), ("2.0", b"\0" * 64)):
        tp.wheel(w.wheels, "uv", version, {"uv_marker.py": f"V = {version!r}\n"},
                 {"uv.exe": program + extra})
        tp.wheel(w.wheels, "alpha", version, {"alpha/__init__.py": f"V = {version!r}\n"})
    return w


@pytest.fixture
def own(world, tmp_path, monkeypatch):
    """An install with uv 1.0 and alpha 1.0 in its venv whose lock wants 2.0 of both,
    repaired with the venv's own uv."""
    world.env["UV_LINK_MODE"] = "copy"
    root = world.install(tmp_path / "inst", ["uv==1.0", "alpha==1.0"])
    world.lock(root, ["uv==2.0", "alpha==2.0"])
    program = root / ".venv" / "Scripts" / "uv.exe"
    assert program.is_file()
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(au, "post_swap_command", lambda klass, backend=None, uv=None: [uv, *SYNC])
    monkeypatch.setattr(updater, "_uv_for_deps", lambda target: str(program))
    monkeypatch.setattr(updater, "_require_deps_source", lambda tree: None)
    monkeypatch.setattr(updater, "_deps_env", lambda target: dict(world.env))
    yield root
    world.env.pop("UV_LINK_MODE", None)


def _copy_folder() -> Path:
    return updater._updates_dir() / updater_parts.REPAIR_UV


def test_the_repair_replaces_the_uv_it_runs(own):
    note = updater_parts._reinstall_deps(own, runner=None, say=lambda _m: None)
    assert note == "reinstalled localm and its dependencies"
    assert versions(own)["uv"] == "2.0" and versions(own)["alpha"] == "2.0"
    assert (own / ".venv" / "Scripts" / "uv.exe").is_file()
    assert not _copy_folder().exists()


@pytest.mark.parametrize("end", ["failure", "stop"])
def test_the_copy_runs_outside_the_venv_and_is_deleted_in_every_end(own, end):
    ran: list = []

    def runner(cmd):
        program = Path(cmd[0])
        ran.append((program, program.is_file()))
        if end == "stop":
            raise KeyboardInterrupt
        return 1

    with pytest.raises(KeyboardInterrupt if end == "stop" else LocalmError):
        updater_parts._reinstall_deps(own, runner=runner, say=lambda _m: None)
    (program, was_there), = ran
    assert was_there and program.parent == _copy_folder()
    assert not _copy_folder().exists()


def test_a_copy_that_cannot_be_made_changes_nothing(own, monkeypatch):
    def full(src, dst, **_kw):
        Path(dst).write_bytes(b"part")
        raise OSError(errno.ENOSPC, "No space left on device")

    before = tree(own)
    ran: list = []
    with monkeypatch.context() as patch, pytest.raises(LocalmError) as failed:
        patch.setattr(updater_parts.shutil, "copy2", full)
        updater_parts._reinstall_deps(own, runner=ran.append, say=lambda _m: None)
    assert "nothing was repaired" in str(failed.value) and "No space left" in failed.value.reason
    assert ran == [] and tree(own) == before
    assert not (own / ".venv.localm-replaced").exists()
    assert not _copy_folder().exists()


def test_the_next_repair_deletes_a_copy_a_killed_run_left(own, monkeypatch):
    left = _copy_folder()
    left.mkdir(parents=True)
    (left / "uv.exe").write_bytes(b"left over")
    monkeypatch.setattr(updater_parts, "installed_parts",
                        lambda root, **_k: {"install_record_matches": True, "deps_problems": [], "damaged": None})
    monkeypatch.setattr(updater, "is_site_packages_install", lambda root: False)
    from localm import updater_components, updater_runtime
    monkeypatch.setattr(updater_runtime, "plan", lambda *a, **k: {})
    monkeypatch.setattr(updater_components, "plan", lambda *a, **k: [])
    updater_parts.repair(installed=own)
    assert not left.exists()


def test_a_copy_that_cannot_be_deleted_is_said_and_logged(own, monkeypatch, caplog):
    def busy(path, *_a, **_kw):
        raise PermissionError("in use")

    said: list = []
    with monkeypatch.context() as patch:
        patch.setattr(updater_parts.shutil, "rmtree", busy)
        updater_parts._drop_uv_copy(said.append)
    assert len(said) == 1 and "could not be deleted: in use" in said[0]
    assert said[0] in [r.getMessage() for r in caplog.records]


def test_a_uv_outside_the_venv_runs_as_it_is(own, tmp_path):
    outside = tmp_path / "elsewhere" / "uv.exe"
    with updater_parts._uv_outside([str(outside), "sync"], own / ".venv",
                                   lambda _m: None) as cmd:
        assert cmd == [str(outside), "sync"]
    assert not _copy_folder().exists()
