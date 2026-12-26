"""A filter for files with many stars is tried in a moment, and fits exactly the paths it fitted.

The earlier form, the parts of the pattern one behind the other, is the measure."""
from __future__ import annotations

import random
import re

import pytest

from localm.plugins.coder import marks, patch_overlay
from localm.plugins.coder.agent import scope
from tests.test_coder_reads_marks_once import quick

FILTERS = ["*", "*", "**", "**/", "**/", "**/a/", "*a/", "/", "?", "a", "b", "A", "\u00e4", "\u540d", "\u00e9", ".py", "[ab]", "[!a]", "..", "../", "\\", "{a,b}", " ", "-", "."]
PATHS = ["a", "b", "A", "\u00e4", "\u540d", "\u00e9", "/", "/", "/", ".py", "..", "\\", "[ab]", " ", "-", ".", "//", "ab", "aa", "\n", "a\u0301"]


def _both(monkeypatch, module, build, glob: str) -> tuple[re.Pattern, re.Pattern]:
    now = build(glob)
    with monkeypatch.context() as patch:
        patch.setattr(module, "stars_once", "".join)
        return re.compile(build(glob).pattern, re.DOTALL), now


@pytest.mark.parametrize("module, build", [(scope, scope._glob_to_regex), (patch_overlay, patch_overlay._glob_regex)], ids=["scope", "overlay"])
def test_a_filter_fits_the_paths_it_fitted(monkeypatch, module, build):
    chance, fitted = random.Random(5), 0
    for _ in range(6000):
        glob = chance.choice(["", "", "", "/"]) + "".join(chance.choices(FILTERS, k=chance.randint(1, 10))) + chance.choice(["", "", "", "/"])
        before, now = _both(monkeypatch, module, build, glob)
        for _ in range(12):
            path = "".join(chance.choices(PATHS, k=chance.randint(0, 12))) if chance.random() < 0.5 else re.sub(
                r"\*\*/|\*+|\?", lambda _: "".join(chance.choices(PATHS, k=chance.randint(0, 3))), glob)
            was = bool(before.fullmatch(path))
            assert bool(now.fullmatch(path)) == was, (glob, path)
            fitted += was
    assert fitted > 5000


@pytest.mark.parametrize("glob, path, fits", [
    ("src/*.py", "src/a.py", True), ("src/*.py", "src/a/b.py", False), ("**/*.py", "a.py", True), ("**/*.py", "a/b/c.py", True), ("src/**", "src/a/b", True),
    ("src/**", "srcs/a", False), ("**/a/**/b", "x/a/y/a/b", True), ("**/a/**/b", "x/ya/b", False), ("**a**/b", "aab", True), ("*a*b*", "xbxaxbx", True), ("*a*b", "ab/b", False),
    ("**/test_*_*.py", "tests/x/test_a_b_c.py", True), ("**/test_*_*.py", "tests/test_a.py", False), ("*\u00fc*\u00df.py", "gr\u00fc\u00dfe\u00df.py", True), ("A*", "a.py", False)])
def test_a_scope_keeps_its_files(glob, path, fits):
    assert bool(scope._scope_pattern(glob).match(path)) is fits


@pytest.mark.parametrize("build", [scope._glob_to_regex, patch_overlay._glob_regex], ids=["scope", "overlay"])
@pytest.mark.parametrize("glob, path", [
    ("*a" * 5 + "*b", "a" * 120), ("**a" * 5 + "**b", "a" * 120), ("*a**" * 3 + "b", "a" * 120), ("*?" * 5 + "b", "a" * 120), ("**/a/" * 6 + "b", "a/" * 60 + "c"),
    ("**/*a/" * 6 + "b", "a/" * 60 + "c"), ("**/" * 6 + "b", "a/" * 60 + "c"), ("**/*" * 3 + "b", "a/" * 60 + "c"), ("**/a**" * 4 + "b", "a/" * 30 + "c")],
    ids=["star", "stars", "both", "one", "folders", "folders_star", "folders_only", "folders_files", "folders_stars"])
def test_many_stars_are_tried_in_a_moment(build, glob, path):
    pattern = build(glob)
    quick(lambda: pattern.fullmatch(path), 0.5)


def test_a_new_file_with_a_line_end_in_its_name_is_listed():
    assert patch_overlay._glob_regex("**/*.py").fullmatch("a\nb/c\nd.py")


def test_what_counts_as_whole_folders():
    assert marks._whole_folders([]) and marks._whole_folders(["a", "/", "[^/]*", "b", "/"])
    assert not marks._whole_folders(["[^/]*", "/"]) and not marks._whole_folders(["a", "/", "b"]) and not marks._whole_folders(["/"])
