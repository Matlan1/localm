# SPDX-License-Identifier: AGPL-3.0-or-later
"""A link that stays on this computer, or on the drive the project itself lies on, is followed as before:
the check for links to another computer takes none of them for one."""

import glob
import os
import subprocess

import pytest
from localm import pathsafe
from localm.plugins.coder import data_guard, shell_guard
from localm.plugins.coder.tools import files


def _link(path, target, is_dir=False):
    try:
        os.symlink(target, path, target_is_directory=is_dir)
    except OSError:
        pytest.skip("this system makes no symbolic links")


def _project(tmp_path):
    proj, beside = tmp_path / "proj", tmp_path / "beside"
    proj.mkdir()
    beside.mkdir()
    (beside / "near.txt").write_text("near words\\n", encoding="utf-8")
    (proj / "real").mkdir()
    (proj / "real" / "inside.txt").write_text("inside words\\n", encoding="utf-8")
    return proj, beside


def _reads(proj, name, words):
    near = data_guard.near_path(proj)
    assert data_guard.far_share(proj / name, proj) is None
    shown = files.tool_read_file(near, name)
    # A link inside the project is answered as before: read, or refused as another name of a file.
    assert words in shown.output or "under another name" in shown.output, shown.output
    assert "another computer" not in shown.output, shown.output
    listed = files.tool_grep(near, "words", ".").output
    assert words in listed and "another computer" not in listed, listed


def test_a_link_to_a_file_inside_the_project(tmp_path):
    proj, _beside = _project(tmp_path)
    _link(proj / "shortcut.txt", proj / "real" / "inside.txt")

    _reads(proj, "shortcut.txt", "inside words")


@pytest.mark.skipif(os.name != "nt", reason="a junction is a Windows thing")
def test_a_junction_inside_the_project(tmp_path):
    proj, _beside = _project(tmp_path)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(proj / "joined"), str(proj / "real")], check=True, capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)

    _reads(proj, "joined/inside.txt", "inside words")


def test_a_link_beside_the_project_is_no_link_to_another_computer(tmp_path):
    proj, beside = _project(tmp_path)
    _link(proj / "out.txt", beside / "near.txt")

    assert data_guard.far_share(proj / "out.txt", proj) is None
    assert data_guard.far_note([]) == ""


@pytest.mark.skipif(os.name != "nt", reason="drive letters are a Windows thing")
def test_a_link_to_another_drive_of_this_computer(tmp_path):
    other = next((f"{letter}:\\\\" for letter in "CD" if os.path.isdir(f"{letter}:\\\\")
                  and not str(tmp_path).upper().startswith(letter)), None)
    if other is None:
        pytest.skip("this computer has one drive")
    proj, _beside = _project(tmp_path)
    _link(proj / "drive", other, is_dir=True)

    assert data_guard.far_share(proj / "drive", proj) is None
    assert "another computer" not in files.tool_list_dir(data_guard.near_path(proj), ".").output


@pytest.mark.skipif(os.name != "nt", reason="drive letters are a Windows thing")
def test_links_within_a_mapped_drive_the_project_lies_on(tmp_path, monkeypatch):
    """The drive of the test folder is made to count as a mapped network drive."""
    proj, _beside = _project(tmp_path)
    _link(proj / "shortcut.txt", proj / "real" / "inside.txt")
    drive = os.path.splitdrive(str(proj))[0].lower()
    monkeypatch.setattr(pathsafe, "is_mapped_network_drive", lambda raw: os.path.splitdrive(os.path.abspath(raw))[0].lower() == drive)

    _reads(proj, "shortcut.txt", "inside words")


def test_a_cloud_placeholder_is_no_link(tmp_path, monkeypatch):
    """A file the system marks as a reparse point that names no target, as a placeholder of a synced folder does: it is
    neither a symlink nor a junction to Python, so nothing is judged about it."""
    proj, _beside = _project(tmp_path)

    def no_target(path):
        raise OSError("not a symbolic link")

    monkeypatch.setattr(os, "readlink", no_target)

    _reads(proj, "real/inside.txt", "inside words")


def test_a_command_through_a_link_inside_the_project_is_still_judged_read_only(tmp_path):
    proj, _beside = _project(tmp_path)
    _link(proj / "folder", proj / "real", is_dir=True)
    command = "type folder\\\\inside.txt" if os.name == "nt" else "cat folder/inside.txt"

    assert shell_guard.is_read_only(command, data_guard.near_path(proj))


@pytest.mark.parametrize("pattern", ["**", "**/*.py", "sub/**", "*", "*/*", "s*/**/*.py"])
def test_a_shell_glob_matches_as_glob_does_without_recursion(tmp_path, pattern):
    for name in ("a.py", "sub/b.py", "sub/deeper/c.py", "sub/deeper/more/d.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x\n", encoding="utf-8")

    walked = data_guard.near_glob(tmp_path, pattern, tmp_path, set(), recursive=False)

    assert sorted(map(os.path.normpath, walked)) == sorted(map(os.path.normpath, glob.glob(str(tmp_path / pattern))))


def test_a_match_is_listed_once(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("x\n", encoding="utf-8")

    assert len(data_guard.near_glob(tmp_path, "**/**/*.py", tmp_path, set(), like_pathlib=True)) == 1


@pytest.mark.parametrize("pattern", ["**/", "sub/*/"])
def test_a_separator_at_the_end_of_a_search_still_finds_files(tmp_path, pattern):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("x\n", encoding="utf-8")

    assert "b.py" in files.tool_search_files(data_guard.near_path(tmp_path), pattern).output
