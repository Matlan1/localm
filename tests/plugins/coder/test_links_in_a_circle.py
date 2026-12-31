# SPDX-License-Identifier: AGPL-3.0-or-later
"""Links of a project that lead back to a folder above them or to each other: a look at the project ends at once and
names each file one time."""

import os

import pytest
from localm.plugins.coder import data_guard
from localm.plugins.coder.tools import files


def _link(path, target):
    """A link to a folder that needs no right to make symbolic links: a junction on Windows."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(path))
    else:
        os.symlink(target, path, target_is_directory=True)


def _link_to_come(path, target):
    """A link to a folder that is not there (any more)."""
    target.mkdir(parents=True)
    _link(path, target)
    target.rmdir()


@pytest.fixture()
def few_calls(monkeypatch):
    """Stop the walk of a folder or a way of links that does not end."""
    calls = {"scandir": 0, "readlink": 0}

    def counted(name, most):
        real = getattr(os, name)

        def call(*args, **kwargs):
            calls[name] += 1
            assert calls[name] <= most, f"more than {most} calls of os.{name}"
            return real(*args, **kwargs)
        monkeypatch.setattr(os, name, call)

    counted("scandir", 300)
    counted("readlink", 300)
    return calls


def _packages(tmp_path, names="abcd"):
    """Packages of one repository that each need all others, linked as npm and pnpm do."""
    for name in names:
        (tmp_path / "packages" / name / "node_modules").mkdir(parents=True)
        (tmp_path / "packages" / name / "index.js").write_text("needle\n", encoding="utf-8")
    for name in names:
        for other in names.replace(name, ""):
            _link(tmp_path / "packages" / name / "node_modules" / other, tmp_path / "packages" / other)


def _found(tmp_path, pattern, **more):
    said = files.tool_search_files(data_guard.near_path(tmp_path), pattern, **more)
    assert said.ok, said.output
    return said.output.replace("\\", "/").split("\n")


def test_a_search_in_packages_that_need_each_other_names_each_file_once(tmp_path, few_calls):
    _packages(tmp_path)

    assert _found(tmp_path, "index.js") == [f"packages/{name}/index.js" for name in "abcd"]


def test_a_folder_with_links_to_itself_is_searched_once(tmp_path, few_calls):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "one.py").write_text("needle = 1\n", encoding="utf-8")
    for name in ("again", "self"):
        _link(proj / name, proj)

    assert _found(proj, "*.py") == ["one.py"]
    assert files.tool_grep(data_guard.near_path(proj), "needle").output.count("needle") == 1
    done = files.tool_search_replace(data_guard.near_path(proj), "needle", "needle_1")
    assert "Replaced 1 match(es) in 1 file(s)" in done.output
    assert [names for _, _, names in data_guard.walk_near(proj, followlinks=True)] == [["one.py"]]


def test_a_walk_enters_each_folder_once(tmp_path, few_calls):
    _packages(tmp_path)

    walked = [folder for folder, _, _ in data_guard.walk_near(tmp_path, followlinks=True)]

    assert len(walked) == len({os.path.realpath(folder) for folder in walked}) == 10
    assert not [folder for folder in walked if folder.count("node_modules") > 1]


def test_a_file_is_named_by_its_own_path_before_that_of_a_link(tmp_path):
    (tmp_path / "z").mkdir()
    (tmp_path / "z" / "f.txt").write_text("x\n", encoding="utf-8")
    # The system lists the entries of a folder in any order: with many links one comes before the folder.
    for name in "abcdefghijklmnop":
        _link(tmp_path / name, tmp_path / "z")

    assert _found(tmp_path, "f.txt") == ["z/f.txt"]
    assert _found(tmp_path, "a/*.txt") == ["a/f.txt"]
    assert set(_found(tmp_path, "**")) >= {"a", "z", "z/f.txt"}


def test_what_only_a_link_leads_to_is_found(tmp_path):
    (tmp_path / ".kept").mkdir()
    (tmp_path / ".kept" / "f.txt").write_text("x\n", encoding="utf-8")
    for name in ("a", "b"):
        _link(tmp_path / name, tmp_path / ".kept")

    assert _found(tmp_path, "f.txt") == ["a/f.txt"]


def test_a_link_in_the_scope_shows_a_folder_outside_it(tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "f.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    _link(tmp_path / "src" / "lib", tmp_path / "other")

    def allowed(name, folder=False):
        return name.replace("\\", "/").startswith("src") or folder and name in ("", ".")

    assert _found(tmp_path, "f.txt", _allowed=allowed)[0] == "src/lib/f.txt"


@pytest.mark.parametrize("shape", ["to itself", "to each other", "below itself"])
def test_a_link_that_leads_back_to_itself_ends_at_once(tmp_path, few_calls, shape):
    if shape == "below itself":
        _link_to_come(tmp_path / "tmp", tmp_path / "a" / "x")
        (tmp_path / "a").rmdir()
        os.rename(tmp_path / "tmp", tmp_path / "a")
    else:
        other = tmp_path / ("a" if shape == "to itself" else "b")
        _link_to_come(tmp_path / "tmp", other)
        if other.name == "b":
            _link_to_come(tmp_path / "b", tmp_path / "a")
        os.rename(tmp_path / "tmp", tmp_path / "a")
    few_calls["readlink"] = 0

    assert data_guard.follow_links(str(tmp_path / "a" / "f.txt"), str(tmp_path)) == (None, None)
    assert data_guard.far_share(tmp_path / "a", tmp_path) == ""

    assert few_calls["readlink"] <= 9


def test_a_link_met_again_on_a_way_that_ends_is_followed(tmp_path):
    (tmp_path / "real" / "deep").mkdir(parents=True)
    (tmp_path / "real" / "deep" / "f.txt").write_text("x\n", encoding="utf-8")
    _link(tmp_path / "same", tmp_path)
    _link(tmp_path / "way", tmp_path / "real")
    _link(tmp_path / "real" / "back", tmp_path / "way" / "deep")
    root = str(tmp_path)

    for way in ("same/same/same/real/deep/f.txt", "way/back/f.txt", "same/way/back/f.txt"):
        real, away = data_guard.follow_links(str(tmp_path / way), root)
        assert away is None and real is not None and os.path.samefile(real, tmp_path / "real" / "deep" / "f.txt"), way
