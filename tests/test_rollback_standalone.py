# SPDX-License-Identifier: AGPL-3.0-or-later
"""The standalone rollback (scripts/rollback_update.py): restore the previous build
after a bad update WITHOUT importing the (possibly broken) localm package. Every test
runs against a THROWAWAY install + home, never the real repo, and fails loud paths
must return non-zero and keep the backup (do-not-hide-problems)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_rb():
    spec = importlib.util.spec_from_file_location(
        "rollback_update", REPO / "scripts" / "rollback_update.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stage(tmp_path, monkeypatch, *, manifest, with_helper=True):
    """A fake install (existing.txt replaced by the update, brand_new/ added) and a
    fake home whose updates/backup holds the pre-apply existing.txt."""
    inst = tmp_path / "install"
    inst.mkdir()
    if with_helper:   # the stdlib-only restore helper, loaded by file path
        (inst / "localm").mkdir()
        shutil.copy2(REPO / "localm" / "_apply_update.py",
                     inst / "localm" / "_apply_update.py")
    home = tmp_path / "home"
    (home / "updates" / "backup").mkdir(parents=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    (inst / "existing.txt").write_text("NEW-from-update", encoding="utf-8")
    (home / "updates" / "backup" / "existing.txt").write_text("OLD-preapply", encoding="utf-8")
    (inst / "brand_new").mkdir()
    (inst / "brand_new" / "f.txt").write_text("added by update", encoding="utf-8")
    if manifest is not None:
        (home / "updates" / "applied_names.json").write_text(
            json.dumps(manifest), encoding="utf-8")
    return inst, home


def test_rollback_restores_and_removes_added(tmp_path, monkeypatch):
    rb = _load_rb()
    inst, _ = _stage(tmp_path, monkeypatch, manifest=["existing.txt", "brand_new"])
    assert rb.main(["--yes"], install_root=inst) == 0
    assert (inst / "existing.txt").read_text(encoding="utf-8") == "OLD-preapply"  # restored
    assert not (inst / "brand_new").exists()   # added entry removed -> pre-apply state


def test_rollback_fallback_without_manifest(tmp_path, monkeypatch):
    rb = _load_rb()
    inst, _ = _stage(tmp_path, monkeypatch, manifest=None)
    assert rb.main(["--yes"], install_root=inst) == 0
    assert (inst / "existing.txt").read_text(encoding="utf-8") == "OLD-preapply"  # restored
    assert (inst / "brand_new").exists()   # no manifest -> unrecorded new entry survives


def test_rollback_no_backup_exits_1(tmp_path, monkeypatch):
    rb = _load_rb()
    home = tmp_path / "home"
    (home / "updates").mkdir(parents=True)      # updates dir but no backup
    monkeypatch.setenv("LOCALM_HOME", str(home))
    inst = tmp_path / "install"
    inst.mkdir()
    assert rb.main(["--yes"], install_root=inst) == 1


def test_rollback_missing_helper_exits_2_and_keeps_backup(tmp_path, monkeypatch):
    """A build so broken the restore helper cannot even load must fail loud (exit 2),
    keep the backup, and NOT touch the install - never a false success."""
    rb = _load_rb()
    inst, home = _stage(tmp_path, monkeypatch, manifest=["existing.txt"], with_helper=False)
    assert rb.main(["--yes"], install_root=inst) == 2
    assert (home / "updates" / "backup" / "existing.txt").exists()          # backup kept
    assert (inst / "existing.txt").read_text(encoding="utf-8") == "NEW-from-update"  # untouched


def test_rollback_restore_failure_exits_2_and_keeps_backup(tmp_path, monkeypatch):
    """If a restore step fails mid-way, fail loud (exit 2) and keep the backup - never
    report a clean rollback over a still-broken install."""
    rb = _load_rb()
    inst, home = _stage(tmp_path, monkeypatch, manifest=["existing.txt"])

    class _BoomAu:
        @staticmethod
        def rollback(backup, installed, names):
            raise RuntimeError("disk full mid-restore")

    monkeypatch.setattr(rb, "_load_apply_update", lambda *_a: _BoomAu)
    assert rb.main(["--yes"], install_root=inst) == 2
    assert (home / "updates" / "backup" / "existing.txt").exists()   # backup kept


def test_read_names_warns_on_corrupt_manifest(tmp_path, capsys):
    """A corrupt applied_names.json is surfaced (stderr), not silently collapsed to the
    backup-dir listing, so the user knows brand-new entries will not be removed."""
    rb = _load_rb()
    updates = tmp_path / "updates"
    backup = updates / "backup"
    backup.mkdir(parents=True)
    (backup / "existing.txt").write_text("OLD", encoding="utf-8")
    (updates / "applied_names.json").write_text("not json {", encoding="utf-8")

    names = rb._read_names(updates, backup)
    assert names == ["existing.txt"]                 # fell back to the backup listing
    assert "unreadable" in capsys.readouterr().err   # ... but said so


def test_read_names_treats_a_hostile_manifest_as_unreadable(tmp_path, capsys):
    rb = _load_rb()
    updates = tmp_path / "updates"
    backup = updates / "backup"
    backup.mkdir(parents=True)
    (backup / "existing.txt").write_text("OLD", encoding="utf-8")
    (updates / "applied_names.json").write_text("[" * 100_000, encoding="utf-8")

    assert rb._read_names(updates, backup) == ["existing.txt"]
    assert "unreadable" in capsys.readouterr().err


def test_detect_home_honors_localm_home(tmp_path, monkeypatch):
    rb = _load_rb()
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "custom"))
    assert rb._detect_home(tmp_path / "install") == tmp_path / "custom"


def _clone_with_cfg(tmp_path, raw: bytes, *, with_reader=True) -> Path:
    install = tmp_path / "install"
    install.mkdir()
    (install / "pyproject.toml").write_text("", encoding="utf-8")
    (install / "localm-home.cfg").write_bytes(raw)
    if with_reader:
        (install / "localm").mkdir()
        shutil.copy(REPO / "localm" / "_home_cfg.py", install / "localm" / "_home_cfg.py")
    return install


def test_detect_home_takes_a_relative_cfg_line_relative_to_the_install(
        tmp_path, monkeypatch):
    rb = _load_rb()
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    install = _clone_with_cfg(tmp_path, b"data\n")
    assert rb._detect_home(install) == install / "data"


def test_detect_home_says_so_when_the_cfg_reader_cannot_be_loaded(
        tmp_path, monkeypatch, capsys):
    rb = _load_rb()
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    install = _clone_with_cfg(tmp_path, str(tmp_path / "elsewhere").encode("utf-8"),
                              with_reader=False)
    assert rb._detect_home(install) == install / "home"
    assert "_home_cfg.py could not be loaded" in capsys.readouterr().err


def test_detect_home_reads_a_cfg_saved_with_a_byte_order_mark(tmp_path, monkeypatch):
    rb = _load_rb()
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    target = tmp_path / "my data"
    install = _clone_with_cfg(tmp_path, (str(target) + "\r\n").encode("utf-8-sig"))
    assert rb._detect_home(install) == target


@pytest.mark.skipif(sys.platform != "win32", reason="the console code page is Windows-only")
def test_detect_home_reads_a_cfg_written_in_the_console_code_page(tmp_path, monkeypatch):
    """An older setup.bat wrote localm-home.cfg with cmd's echo, in the OEM
    code page, so a non-ASCII folder name is not valid UTF-8 there."""
    import ctypes
    rb = _load_rb()
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    target = tmp_path / "données"
    raw = (str(target) + "\r\n").encode(f"cp{ctypes.windll.kernel32.GetOEMCP()}")
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")
    assert rb._detect_home(_clone_with_cfg(tmp_path, raw)) == target


def test_detect_home_falls_back_when_the_cfg_cannot_be_decoded(tmp_path, monkeypatch,
                                                                capsys):
    rb = _load_rb()
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    install = _clone_with_cfg(tmp_path, b"/data/\xff\xfe\n")
    assert rb._detect_home(install) == install / "home"
    assert "Cannot read" in capsys.readouterr().err


def test_shims_invoke_the_rollback_script():
    """The root shims must actually run scripts/rollback_update.py (else the recovery
    entry points are dead)."""
    bat = (REPO / "rollback.bat").read_text(encoding="utf-8")
    sh = (REPO / "rollback.sh").read_text(encoding="utf-8")
    assert "scripts\\rollback_update.py" in bat
    assert "scripts/rollback_update.py" in sh


def test_a_record_marked_lost_is_an_error_for_the_packages(tmp_path):
    rb = _load_rb()
    snap = tmp_path / "backup-components"
    snap.mkdir()
    (snap / "state.json").write_text(json.dumps({"components": {}, "lost_earlier": True}),
                                     encoding="utf-8")
    errors, undo = rb._restore_venv(tmp_path / "inst", tmp_path)
    assert errors and "could not be read earlier" in errors[0]
    assert undo is None
