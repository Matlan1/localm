# SPDX-License-Identifier: AGPL-3.0-or-later
"""The records an update keeps: a write cut short leaves the earlier record, and a write the system
refuses is passed over, never an error that would end the update."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import signal
from pathlib import Path

import pytest

from localm import updater, updater_components, updater_old_clients, updater_runtime
from localm.media import source_archive

ROOT = Path(__file__).resolve().parents[1]
posix = pytest.mark.skipif(os.name == "nt", reason="needs the POSIX file-size limit and folder rights")


def _rollback_script():
    spec = importlib.util.spec_from_file_location("rollback_update_records",
                                                  ROOT / "scripts" / "rollback_update.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def cut_after(size):
    import resource
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    was = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (size, old[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old)
        signal.signal(signal.SIGXFSZ, was)


@pytest.fixture
def writers(tmp_path, monkeypatch):
    """Each record writer as ``(file, write)``, the file holding an earlier record."""
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    updates = updater._updates_dir(create=True)
    install = tmp_path / "install"
    install.mkdir()
    (install / "VERSION").write_text("0.3.7", encoding="utf-8")
    tree = tmp_path / "tree"
    tree.mkdir()
    script = _rollback_script()
    state = {"state": "failed", "note": "n" * 200}
    made = [
        (updates / updater_runtime.STATUS_FILE, lambda: updater_runtime._write_status(dict(state))),
        (updates / updater_components.STATUS_FILE, lambda: updater_components._write_status(dict(state))),
        (updates / "components-update.json",
         lambda: updater_old_clients._tell_old_version(updates.parent, install, old="0.3.4", note="n" * 200)),
        (updates / "runtime-update.json", lambda: script._record_rollback(updates, install, [], "n" * 200)),
        (tree / source_archive.SOURCE_RECORD,
         lambda: source_archive.write_record(tree, "owner/repo", "a" * 40, ["x.py"])),
    ]
    for path, _write in made:
        path.write_text(json.dumps({"earlier": True}), encoding="utf-8")
    return made


@posix
def test_a_cut_write_leaves_the_earlier_record(writers):
    for path, write in writers:
        path.write_text('{"earlier": true}', encoding="utf-8")
        with contextlib.suppress(OSError), cut_after(20):
            write()
        assert path.read_text(encoding="utf-8") == '{"earlier": true}', path.name
        assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")], path.name


def test_a_swap_that_is_always_refused_is_passed_over(writers, monkeypatch):
    def refused(src, dst):
        raise PermissionError("held by a scanner")

    monkeypatch.setattr(os, "replace", refused)
    for path, write in writers[:-1]:
        path.write_text('{"earlier": true}', encoding="utf-8")
        write()
        assert path.read_text(encoding="utf-8") == '{"earlier": true}', path.name


def test_a_swap_refused_for_a_moment_is_done_in_the_end(writers, monkeypatch):
    real = os.replace
    for path, write in writers:
        refusals = []

        def once(src, dst, refusals=refusals):
            if not refusals:
                refusals.append(1)
                raise PermissionError("held by a scanner")
            real(src, dst)

        monkeypatch.setattr(os, "replace", once)
        path.write_text('{"earlier": true}', encoding="utf-8")
        write()
        assert refusals and "earlier" not in path.read_text(encoding="utf-8"), path.name


@posix
def test_a_folder_that_takes_no_new_file_does_not_end_the_update(writers):
    for path, write in writers[:-1]:
        path.parent.chmod(0o500)
        try:
            write()
        finally:
            path.parent.chmod(0o700)


def test_the_rollback_of_an_update_records_both_results(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    updates = updater._updates_dir(create=True)

    updater._record_rollback(tmp_path, tmp_path)

    for name in (updater_runtime.STATUS_FILE, updater_components.STATUS_FILE):
        assert json.loads((updates / name).read_text(encoding="utf-8"))["state"] == "rolled_back"


@pytest.mark.parametrize("refused_by", ["a scanner holding it", "a folder that takes no new file"])
def test_the_source_record_is_written_where_no_swap_or_new_file_is_allowed(writers, monkeypatch, refused_by):
    path, write = writers[-1]

    def refused(*_args, **_kwargs):
        raise PermissionError(refused_by)

    if refused_by == "a scanner holding it":
        monkeypatch.setattr(os, "replace", refused)
    else:
        monkeypatch.setattr(updater, "_write_json_atomic", refused)
    write()

    assert source_archive.read_record(path.parent)["commit"] == "a" * 40
