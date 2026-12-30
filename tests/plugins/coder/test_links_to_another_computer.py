# SPDX-License-Identifier: AGPL-3.0-or-later
"""The readers of project files nobody named follow no link to another computer.

A folder beside the project stands for the other computer: ``_leads_away`` is
told that paths in it are on one, so the tests run on every system.
"""

import os
from pathlib import Path

import pytest

from localm.plugins.coder import data_guard, langdetect, memory, project_config, verify
from localm.plugins.coder.tools import shell

FILES = {
    "package.json": '{"scripts": {"test": "jest"}, "packageManager": "pnpm@9"}',
    "pyproject.toml": "[project]\nrequires-python = '>=3.11'\n",
    "Makefile": "test:\n\techo\n",
    "LOCALCODER.md": "a fact\n",
    ".localcoder/config.toml": 'verify = "echo from-the-link"\n',
    ".localcoder/memory.md": "a fact\n",
}


def _link(link, target, is_dir=False):
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except OSError as e:
        pytest.skip(f"no symlinks here: {e}")


@pytest.fixture()
def project(tmp_path):
    """A project whose files, and its src folder, are links into ``elsewhere``."""
    elsewhere, proj = tmp_path / "elsewhere", tmp_path / "proj"
    (elsewhere / "src" / "main" / "kotlin").mkdir(parents=True)
    (elsewhere / "pom.xml").write_text("<project/>", encoding="utf-8")
    proj.mkdir()
    (proj / ".localcoder").mkdir()
    for name, text in FILES.items():
        target = elsewhere / name.replace("/", "_")
        target.write_text(text, encoding="utf-8")
        _link(proj / name, target)
    _link(proj / "src", elsewhere / "src", is_dir=True)
    langdetect._cache.clear()
    return proj


@pytest.fixture()
def far(monkeypatch, tmp_path):
    away = os.path.normcase(str(tmp_path / "elsewhere"))
    monkeypatch.setattr(data_guard, "_leads_away",
                        lambda path, near, mapped: os.path.normcase(os.path.abspath(path)).startswith(away))


def test_near_links_are_read_as_before(project):
    assert {lang.name for lang in langdetect.detect_languages(project)} >= {"javascript", "python"}
    # LOCALCODER.md waits: a link that leaves an untrusted project is passed over.
    assert memory.find_memory_file(project) == project / ".localcoder" / "memory.md"
    assert project_config.find_project_config(project) is not None
    assert langdetect.package_manager(project) == "pnpm"


def test_nothing_is_read_through_a_link_to_another_computer(project, far):
    assert langdetect.detect_languages(project) == ()
    assert not langdetect.has_build_file(project)
    assert langdetect.package_manager(project) == "npm"
    assert memory.find_memory_file(project) is None
    assert project_config.find_project_config(project) is None
    assert verify.detect_verify_command(project) is None
    with pytest.raises(project_config.ProjectConfigUnreadable):
        project_config.read_project_config_file(project / ".localcoder" / "config.toml")


def test_the_test_detection_reads_nothing_through_such_a_link(project, far):
    kind, _value = shell._detect_test(project)

    assert kind == "none", kind


def test_such_a_link_reads_as_not_there(project, far):
    near = data_guard.near_path(project)

    assert not (near / "package.json").is_file()
    assert not (near / "package.json").exists()
    assert not (near / "src" / "main" / "kotlin").is_dir()
    assert list((near / "src").glob("*")) == []
    assert list(near.glob("*/main")) == []
    assert (near / "src").resolve() == (project / "src").absolute()
    with pytest.raises(FileNotFoundError):
        (near / "Makefile").read_text(encoding="utf-8")


def test_an_ordinary_file_is_read_as_before(project, far):
    (project / "plain.txt").write_text("here", encoding="utf-8")
    near = data_guard.near_path(project)

    assert (near / "plain.txt").read_text(encoding="utf-8") == "here"
    assert [p.name for p in near.glob("plain*")] == ["plain.txt"]


def test_a_project_with_links_of_its_own_is_read_as_before(tmp_path, far):
    proj, beside = tmp_path / "proj", tmp_path / "beside"
    (proj / "real" / "src").mkdir(parents=True)
    beside.mkdir()
    (proj / "real" / "package.json").write_text(FILES["package.json"], encoding="utf-8")
    (beside / "pyproject.toml").write_text(FILES["pyproject.toml"], encoding="utf-8")
    _link(proj / "package.json", proj / "real" / "package.json")
    _link(proj / "pyproject.toml", beside / "pyproject.toml")
    _link(proj / "src", proj / "real" / "src", is_dir=True)
    langdetect._cache.clear()

    assert {lang.name for lang in langdetect.detect_languages(proj)} >= {"javascript", "python"}
    assert langdetect.package_manager(proj) == "pnpm"
    near = data_guard.near_path(proj)
    assert (near / "src").is_dir()
    assert (near / "package.json").read_text(encoding="utf-8") == FILES["package.json"]


@pytest.mark.skipif(os.name != "nt", reason="a drive has a share path on Windows only")
def test_a_project_on_a_share_is_detected_as_on_its_drive(tmp_path):
    drive, rest = os.path.splitdrive(str(tmp_path))
    shared = Path(f"\\\\localhost\\{drive[0]}$" + rest)
    if not shared.is_dir():
        pytest.skip("the drive has no share here")
    (tmp_path / "pyproject.toml").write_text("[project]\nrequires-python = '>=3.11'\n", encoding="utf-8")
    langdetect._cache.clear()

    on_drive = [(lang.name, lang.version) for lang in langdetect.detect_languages(tmp_path)]
    on_share = [(lang.name, lang.version) for lang in langdetect.detect_languages(shared)]

    assert on_drive and on_share == on_drive
