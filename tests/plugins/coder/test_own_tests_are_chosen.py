# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which test files count as the tests of a change: those of the project itself, and with many of them first the ones that
name what changed."""

import subprocess

import pytest

from localm.plugins.coder.session_tests import (
    _MAX_COVERING_PER_FILE, SessionTests, changed_names, covering_tests)

_MOD = "def total(cart):\n    return sum(cart)\n\n\ndef discount(cart):\n    return 0\n"


def _git(folder, *args):
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.invalid", *args], cwd=folder, check=True,
                   capture_output=True)


def _put(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8", newline="\n")
    return root


def _needed_after(root, rel, text, by_tool=True):
    """The tests the record asks for when a task changes the file *rel* to *text*, with a write tool or by a command."""
    tests = SessionTests(root)
    tests.begin()
    if by_tool:
        tests.keep(rel)
    (root / rel).write_text(text, encoding="utf-8", newline="\n")
    tests.look()
    return tests._needed(tests.changed())


@pytest.mark.parametrize("ignored", [True, False])
def test_tests_of_other_working_copies_are_not_chosen(tmp_path, ignored):
    root = _put(tmp_path / "p", {"cart.py": _MOD, "tests/test_cart.py": "from cart import total\n"})
    if ignored:
        _put(root, {".gitignore": ".claude/\n"})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    for name in ("one", "two"):
        _git(root, "worktree", "add", "-q", "--detach", f".claude/worktrees/{name}")
    assert _needed_after(root, "cart.py", _MOD.replace("0", "1")) == ["tests/test_cart.py"]


def test_tests_in_a_folder_that_git_ignores_are_not_chosen(tmp_path):
    root = _put(tmp_path, {"cart.py": _MOD, "tests/test_cart.py": "from cart import total\n", "old/test_cart.py": "import cart\n",
                           ".gitignore": "old/\n"})
    _git(root, "init", "-q")
    assert _needed_after(root, "cart.py", _MOD.replace("0", "1")) == ["tests/test_cart.py"]


def test_a_project_without_git_still_finds_its_tests(tmp_path):
    root = _put(tmp_path, {"cart.py": _MOD, "tests/test_cart.py": "from cart import total\n"})
    assert _needed_after(root, "cart.py", _MOD.replace("0", "1")) == ["tests/test_cart.py"]


def test_a_file_in_another_working_copy_gets_the_tests_of_that_copy(tmp_path):
    root = _put(tmp_path / "p", {"cart.py": _MOD, "tests/test_cart.py": "from cart import total\n"})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    _git(root, "worktree", "add", "-q", "--detach", "wt/one")
    assert _needed_after(root, "wt/one/cart.py", _MOD.replace("0", "1")) == ["wt/one/tests/test_cart.py"]


def test_a_single_test_file_that_git_ignores_still_counts(tmp_path):
    root = _put(tmp_path, {"cart.py": _MOD, "tests/test_cart.py": "from cart import total\n", ".gitignore": "tests/test_cart.py\n"})
    _git(root, "init", "-q")
    assert _needed_after(root, "cart.py", _MOD.replace("0", "1")) == ["tests/test_cart.py"]


def test_tests_in_a_folder_with_a_dot_count_without_git(tmp_path):
    root = _put(tmp_path, {"cart.py": _MOD, ".ci/test_cart.py": "from cart import total\n"})
    assert _needed_after(root, "cart.py", _MOD.replace("0", "1")) == [".ci/test_cart.py"]


@pytest.mark.parametrize("by_tool", [True, False])
def test_with_many_tests_those_that_name_what_changed_come_first(tmp_path, by_tool):
    many = {f"tests/test_a{n:02}.py": "from shop import cart\ncart.total([])\n" for n in range(_MAX_COVERING_PER_FILE + 5)}
    root = _put(tmp_path, {"shop/__init__.py": "", "shop/cart.py": _MOD, **many,
                           "tests/test_cart.py": "# starts the program\n",
                           "tests/test_cart_colour.py": "# only named like it\n",
                           "tests/test_z.py": "from shop import cart\ncart.discount([])\n"})
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    chosen = _needed_after(root, "shop/cart.py", _MOD.replace("return 0", "return 1"), by_tool)
    assert len(chosen) == _MAX_COVERING_PER_FILE
    assert {"tests/test_cart.py", "tests/test_z.py"} <= set(chosen)
    assert "tests/test_cart_colour.py" not in chosen


def test_with_few_tests_all_of_them_are_chosen(tmp_path):
    root = _put(tmp_path, {"shop/cart.py": _MOD, "tests/test_cart_colour.py": "", "tests/test_z.py": "from shop import cart\n"})
    assert covering_tests(root, ["shop/cart.py"]) == (
        ["tests/test_cart_colour.py", "tests/test_z.py"], [])


@pytest.mark.parametrize("rel, before, after, names", [
    ("a.py", _MOD, _MOD.replace("0", "1"), {"discount"}),
    ("a.py", "class Cart:\n    def total(self):\n        return 0\n\n    def size(self):\n        return 1\n",
     "class Cart:\n    def total(self):\n        return 2\n\n    def size(self):\n        return 1\n", {"total"}),
    ("a.py", _MOD, _MOD.split("\n\n\n")[0] + "\n", {"discount"}),
    ("a.py", "", _MOD, {"total", "discount"}),
    ("a.py", _MOD, _MOD + "\nRATE = 3\n", set()),
    ("a.js", "function total(c) {\n  return 0;\n}\n", "function total(c) {\n  return 1;\n}\n", {"total"}),
    ("a.go", "package a\n\nfunc Total() int {\n\treturn 0\n}\n", "package a\n\nfunc Total() int {\n\treturn 1\n}\n", {"Total"}),
    ("a.rs", "fn total() -> i32 {\n    0\n}\n", "fn total() -> i32 {\n    1\n}\n", {"total"}),
])
def test_the_names_of_what_changed(rel, before, after, names):
    assert changed_names(after, before, rel) == names
