# SPDX-License-Identifier: AGPL-3.0-or-later
"""The look for mistakes after a write, an edit or a patch of a Python file: what counts as one
(``coder/mistakes.py``), that right code is never called wrong, and the harness around it with the
real checker process: no program of the project, no process where none is allowed, only what is new
is told, and a look that fails says so."""

import inspect
import os
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import pycheck
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.mistakes import RULES, mistakes
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_config import load_project_config
from localm.plugins.coder.toolchains import PythonJudge, Toolchain, using_context
from localm.plugins.coder.tools import (
    TOOL_REGISTRY, diagnostics, tool_edit_file, tool_edit_files, tool_patch_file, tool_write_file,
)

_EXE = "ruff.exe" if sys.platform == "win32" else "ruff"
WRONG = "x = undefined\n"
SLOW = "".join(f"from x{n} import *\n" for n in range(6000)) + "".join(f"n{n}\n" for n in range(6000))


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(diagnostics, "_failures", {})
    yield
    pycheck.stop_all()


@pytest.fixture
def looks(monkeypatch):
    """The text of every look, recorded from the real checker."""
    asked: list = []
    real = pycheck.mistakes_in
    monkeypatch.setattr(pycheck, "mistakes_in", lambda src, *a: asked.append(src) or real(src, *a))
    return asked


def _write(folder, name="m.py", content=WRONG, restricted=False):
    """write_file of *content* plus a comment line that differs on each call, so a repeated write is a change."""
    _write.calls = getattr(_write, "calls", 0) + 1
    return tool_write_file(folder, name, f"{content}# write {_write.calls}\n", _restricted=restricted)


def _rules(src, **kw):
    return [(line, rule) for line, rule, _ in mistakes(src, **kw)]


# --------------------------------------------------------------------------- #
#  What is a mistake                                                            #
# --------------------------------------------------------------------------- #

ONE_OF_EACH = {
    "F821": "print(undefined)\n", "F823": "x = 1\ndef f():\n    print(x)\n    x = 2\n", "F501": "'%(a)' % {'a': 1}\n",
    "F502": "'%(a)s' % (1,)\n", "F503": "'%s %s' % {'a': 1}\n", "F505": "'%(a)s %(b)s' % {'a': 1}\n",
    "F506": "'%(a)s %s' % (1, 2)\n", "F507": "'%s %s' % (1,)\n", "F508": "'%(a)*s' % {'a': 1}\n", "F509": "'%y' % 1\n",
    "F521": "'{'.format(1)\n", "F524": "'{} {}'.format(1)\n", "F525": "'{} {1}'.format(1, 2)\n", "F631": "assert (1, 'x')\n",
    "F632": "x = 1\nx is 'a'\n", "F633": "import sys\nprint >> sys.stderr, 'x'\n", "F634": "if (1, 2):\n    pass\n",
    "F901": "raise NotImplemented('x')\n"}


def test_each_rule_has_its_case():
    assert set(ONE_OF_EACH) == set(RULES.values())


@pytest.mark.parametrize("rule", ONE_OF_EACH)
def test_each_mistake_is_found(rule):
    assert [r for _, r in _rules(ONE_OF_EACH[rule])] == [rule]


RIGHT = [
    "import os\n", "def f():\n    x = 1\n", "print(f'x')\n", "from x import *\nprint(y)\n",
    "def f(): pass\ndef f(): pass\n", "import json\ntry:\n    import orjson as json\nexcept ImportError:\n    pass\n",
    "from . import a\nfrom .a import b\n__all__ = ['c'] + a.__all__\n", "__all__ = ['nope']\n",
    "from __future__ import annotations\ndef f(a: A) -> A: ...\nclass A: ...\n", "def f(a: 'A'): ...\nclass A: ...\n",
    "class A:\n    x = 1\n    y = [x for _ in range(3)]\n", "try:\n    unicode\nexcept NameError:\n    unicode = str\n",
    "def f[T](x: T) -> T: return x\n", "match 1:\n    case int(y): print(y)\n", "print((n := 1), n)\n", "del __file__\n",
    "'%s' % x if (x := 1) else 0\n", "'%s %s' % tuple('ab')\n", "'{} {}'.format(*'ab')\n", "'{a}'.format(**{'a': 1})\n",
    "assert ()\n", "x = None\nx is None\n", "raise NotImplementedError\n", "if ():\n    pass\n",
    "print('100%' + ' %s' % 1)\n", "import sys\nprint(sys, file=sys.stderr)\n",
    "import sys\nif not sys.argv:\n    exit(1)\nquit()\nhelp(sys)\nprint(copyright, credits, license)\n",
    "print('v: %s' % [1, 2])\n'%s' % []\n", "'abc' % ()\n'100%%' % ()\n", "x = 1\nmatch x:\n    case 1:\n        del x\nprint(x)\n",
    "try:\n    try:\n        raw_input\n    except KeyError:\n        pass\nexcept NameError:\n    pass\n",
    "for i in (1, 2):\n    if i > 1:\n        print(x)\n    x = 2\n", "exec('a = 1')\nprint(a)\n", "globals()['a'] = 1\nprint(a)\n",
    "from t import Float, A\ndef f(x: Float[A, 'batch']): ...\n", "print(a)  # ruff: ignore[F821]\n",
    "# ruff: ignore[F821]\nprint(a)\n", "# ruff: ignore[F821]\n\n# and why\nprint(\n    a)\n",
    "for cmd in 'ab':\n    if cmd == 'b':\n        print(arg, os, f)\n    match cmd:\n        case ('go', arg): pass\n    import os\n    def f(): ...\n",
    "def f():\n    try:\n        print(x)\n    except UnboundLocalError:\n        pass\n    x = 1\n", "print(_('hi'))\n",
    "for i in (1, 2):\n    if i > 1:\n        n += 1\n    else:\n        n = 0\n", "for i in (1, 2):\n    best = i if i == 1 else max(best, i)\n",
    "for i in (0, 1):\n    s = i and s + 1\n", "for i in (1, 2):\n    if i == 2:\n        print(m)\n    m = max(m for m in (1, i))\n",
    "for i in (1, 2):\n    if i == 2:\n        print(y)\n    match i:\n        case 1:\n            for y in (1, 2): print(y)\n",
    "print(a)  # ruff: ignore[E501] # ruff: ignore[F821]\n", "import builtins\ntry:\n    unicode\nexcept builtins.NameError:\n    pass\n",
    "from contextlib import suppress\nwith suppress(NameError):\n    unicode\n", "print(a)\n# ruff: file-ignore[F821]\n", "# ruff: disable[F821]\nprint(a)\n", "x = a \\\n  + 1  # noqa\n",
]
STILL_WRONG = [
    "def f():\n    y = 1\ndef g():\n    return y\n", "'%s %s' % (1,)\n", "'%(a)s' % (1,)\n", "'%s %s' % {'a': 1}\n", "print(x)\nx = 1\n",
    "for i in (1,):\n    print(typo)\n", "for i in (1,):\n    total += i\n", "for i in (1,):\n    out = (\n        out + [i])\n",
    "for i in (1,):\n    if i > 0:\n        n += i\n    if i < 0: n = n - i\n", "for i in (1,):\n    n = i if n else 0\n",
    "for i in (1,):\n    match i:\n        case 1:\n            n += 1\n", "for i in (1,):\n    n = n + i if i > 0 else n\n",
    "for i in (1,):\n    s = sum(k for k in (1, i))\n    print(k)\n",
    "while running:\n    running = False\n", "while not done: done = True\n", "for i in todo:\n    todo = [i]\n",
    "try:\n    jsn.loads('')\nexcept:\n    pass\n", "# ruff: ignore[F821]\nx = 1\nprint(a)\n", "try:\n    a\nexcept ValueError:\n    pass\n", "try:\n    pass\nexcept NameError:\n    a\n",
    "print(a)  # ruff: ignore[F401]\n", "print(b)\n# ruff: disable[F821]\n", "exti(1)\n", "def f():\n    print(max)\n    max = 2\n", "x = 1\ndel x\nprint(x)\n", "x = a\ny = 1  # noqa\n",
]


def test_right_code_and_style_are_no_mistake():
    for src in RIGHT:
        assert (src, [rule for _, rule, _ in pycheck.mistakes_in(src + "assert (1, 'read to the end')\n", "m.py")]) == (src, ["F631"])


def test_what_looks_like_right_code_is_still_found():
    assert [src for src in STILL_WRONG if len(pycheck.mistakes_in(src, "m.py")) != 1] == []


def test_the_name_of_the_file_counts():
    assert mistakes("print(__path__)\n", "__init__.py") == [] and _rules("print(__path__)\n") == [(1, "F821")]


@pytest.mark.parametrize("mark", [
    "# noqa", "# NOQA", "#noqa", "# noqa: F821", "# noqa:F821", "# noqa: f821", "# noqa: E501, F821", "# noqa: E501 F821",
    "# noqa: F821 because", "# why # noqa", "# type: ignore # noqa"])
def test_a_line_can_be_switched_off(mark):
    assert _rules(f"print(a)  {mark}\nprint(b)\n") == [(2, "F821")]


@pytest.mark.parametrize("mark", ["# noqa: E501", "# type: ignore", "# pylint: disable=all"])
def test_a_comment_about_something_else_switches_nothing_off(mark):
    assert _rules(f"print(a)  {mark}\n") == [(1, "F821")]


@pytest.mark.parametrize("src, left", [
    ("# ruff: noqa\nprint(a)\n", []), ("print(a)\n# flake8: noqa\n", []), ("# ruff: noqa: F821\nprint(a)\nassert (1, 2)\n", [(3, "F631")]),
    ("print(a, '# noqa')\n", [(1, "F821")]), ("'''\n# flake8: noqa\n'''\nprint(a)\n", [(4, "F821")]),
    ("print('''%s %s\n''' % (a,))  # noqa\nprint(b)\n", [(3, "F821")]), ("print(f'''{a}\n''')  # noqa\nprint(b)\n", [(3, "F821")]),
    ("print(a)\n'''\n'''  # noqa\n", [(1, "F821")]),
])
def test_what_a_comment_covers(src, left):
    assert _rules(src) == left


def test_a_project_for_a_later_python(monkeypatch):
    src = "class A:\n    def f(self) -> A: ...\ntry: ...\nexcept PythonFinalizationError: ...\nprint(frozendict, nope)\n"
    monkeypatch.setattr(sys, "version_info", (3, 12, 1))
    assert _rules(src) == [(2, "F821"), (4, "F821"), (5, "F821"), (5, "F821")]
    assert _rules(src, version=(3, 13)) == [(2, "F821"), (5, "F821"), (5, "F821")]
    assert _rules(src, version=(3, 14)) == [(5, "F821"), (5, "F821")]
    assert [said for *_, said in mistakes(src, version=(3, 15))] == ["undefined name 'nope'"]
    assert _rules(src, version=(3, 9)) == _rules(src)


# --------------------------------------------------------------------------- #
#  The checker process                                                          #
# --------------------------------------------------------------------------- #

def test_the_checker_answers_and_keeps_out_of_the_way(monkeypatch):
    monkeypatch.setenv("PYFLAKES_BUILTINS", "undefined")
    assert pycheck.mistakes_in(WRONG, "m.py") == [(1, "F821", "undefined name 'undefined'")]
    for unreadable in ("def f(:\n", "x = '\udce9'\n", "x = '\0'\n", "x = " + "-" * 200_000 + "1\n"):
        assert pycheck.mistakes_in(unreadable + WRONG, "m.py") == []
    assert pycheck.mistakes_in(WRONG, "m.py")
    pycheck.compile_with(sys.executable, 3, "x = 1\n")
    looker, syntax = sorted((c for c in pycheck._checkers.values() if c.proc), key=lambda c: c.program is None)
    assert looker.exe == syntax.exe and looker.proc is not syntax.proc and looker.lock is not syntax.lock


def test_a_text_that_takes_too_long_is_given_up_and_the_next_one_is_answered():
    assert pycheck.mistakes_in(WRONG, "m.py", None, None, 20.0)
    with pytest.raises(pycheck.CheckUnavailable, match="did not answer within 2s"):
        pycheck.mistakes_in(SLOW, "m.py", None, None, 2.0)
    assert pycheck.mistakes_in("print(a)\n", "m.py", None, None, 2.0) == [(1, "F821", "undefined name 'a'")]


def test_two_agents_at_once_each_get_their_own_answer(tmp_path):
    def write(n):
        (tmp_path / str(n)).mkdir()
        return [tool_write_file(tmp_path / str(n), f"m{k}.py", f"print(name_{n}_{k})\n", _restricted=False).output for k in range(5)]
    with ThreadPoolExecutor(4) as pool:
        for n, said in enumerate(pool.map(write, range(4))):
            assert [f"m{k}.py:1: F821 undefined name 'name_{n}_{k}'" in one for k, one in enumerate(said)] == [True] * 5
    assert len([c for c in pycheck._checkers.values() if c.proc and c.program]) == 1


def test_the_checker_writes_nothing_beside_pyflakes(tmp_path, monkeypatch):
    import pyflakes
    import shutil
    shutil.copytree(Path(pyflakes.__file__).parent, tmp_path / "pyflakes", ignore=shutil.ignore_patterns("__pycache__", "test"))
    monkeypatch.setattr(pycheck.importlib.util, "find_spec", lambda name: SimpleNamespace(origin=str(tmp_path / "pyflakes" / "__init__.py")))
    assert pycheck.mistakes_in(WRONG, "m.py")
    assert not list(tmp_path.rglob("*.pyc"))


# --------------------------------------------------------------------------- #
#  The block in the result of a tool                                            #
# --------------------------------------------------------------------------- #

class TestWriteFile:
    def test_a_mistake_is_told(self, tmp_path, looks):
        r = _write(tmp_path)
        assert r.ok and "[mistakes] 1 issue(s):\n  m.py:1: F821 undefined name 'undefined'" in r.output
        assert "mistakes" in r.summary and [w["code"] for w in r.warnings] == ["mistakes"] and len(looks) == 1

    def test_a_clean_file_adds_nothing(self, tmp_path, looks):
        r = _write(tmp_path, content="import os\nx = 1\n")
        assert "[mistakes" not in r.output and "mistakes" not in r.summary and len(looks) == 1

    def test_the_block_is_capped_with_a_remainder_count(self, tmp_path):
        r = _write(tmp_path, content="".join(f"print(n{i})\n" for i in range(15)))
        assert "15 issue(s)" in r.output and r.output.count("F821") == diagnostics.MAX_DIAGNOSTICS and "... and 5 more" in r.output

    def test_a_syntax_error_is_left_to_the_syntax_check(self, tmp_path, looks):
        r = _write(tmp_path, content="def broken(:\n")
        assert "[syntax check]" in r.output and "[mistakes" not in r.output and looks == []

    def test_another_kind_of_file_is_not_looked_at(self, tmp_path, looks):
        assert "[mistakes" not in _write(tmp_path, name="notes.txt").output and looks == []

    def test_an_oversized_file_is_skipped(self, tmp_path, looks, monkeypatch):
        monkeypatch.setattr(diagnostics, "MAX_FILE_BYTES", 10)
        assert "[mistakes" not in _write(tmp_path).output and looks == []

    @pytest.mark.parametrize("name", ["--fix.py", "@list.py", "sp ace é.py", "Found stuff/x.py"])
    def test_an_unusual_name_is_a_name(self, tmp_path, name):
        assert f"{Path(name)}:1: F821" in _write(tmp_path, name=name).output

    @pytest.mark.parametrize("data", [b"\xef\xbb\xbf" + WRONG.encode(), WRONG.encode("utf-16"), WRONG.replace("\n", "\r\n").encode()])
    def test_the_bytes_of_the_file_do_not_matter(self, tmp_path, data):
        (tmp_path / "m.py").write_bytes(data)
        assert "m.py:1: F821" in (diagnostics.run_diagnostics(tmp_path, [tmp_path / "m.py"]) or "")

    def test_a_path_on_another_drive_is_shown_whole(self, tmp_path, monkeypatch):
        def other_drive(*a, **k):
            raise ValueError("path is on mount 'D:', start on mount 'E:'")
        monkeypatch.setattr(diagnostics.os.path, "relpath", other_drive)
        assert "m.py:1: F821" in _write(tmp_path).output


class TestWhatIsNew:
    def _edit(self, tmp_path, start, old, new):
        (tmp_path / "m.py").write_bytes(start.encode("utf-8"))
        return tool_edit_file(tmp_path, "m.py", old, new, _restricted=False).output.partition("[mistakes")[2]

    def test_only_what_the_edit_brought_is_told(self, tmp_path, looks):
        said = self._edit(tmp_path, "assert (1, 'x')\ny = 2\n", "y = 2", "y = undefined")
        assert "F821" in said and "F631" not in said and len(looks) == 2

    def test_a_mistake_that_moved_is_not_new(self, tmp_path):
        assert self._edit(tmp_path, "x = 1\r\nassert (1, 'x')\r\n", "x = 1", "x = 1\n\n\nz = 2") == ""

    def test_a_second_one_of_the_same_kind_is_new(self, tmp_path):
        assert "1 issue(s)" in self._edit(tmp_path, "assert (1, 'x')\ny = 2\n", "y = 2", "assert (1, 'x')")

    def test_a_name_the_file_used_before_is_known_to_it(self, tmp_path):
        said = self._edit(tmp_path, "print(tr('a'))\ny = 2\n", "y = 2", "print(tr('b'), other)")
        assert "'other'" in said and "'tr'" not in said

    def test_a_clean_file_is_looked_at_once(self, tmp_path, looks):
        assert self._edit(tmp_path, "print(a)\ny = 2\n", "print(a)", "print(1)") == "" and len(looks) == 1


class TestWhereNothingMayStart:
    def test_a_restricted_session(self, tmp_path, looks):
        assert "[mistakes" not in _write(tmp_path, restricted=True).output and looks == []

    def test_a_caller_that_says_nothing_is_treated_as_restricted(self, tmp_path, looks):
        assert "[mistakes" not in tool_write_file(tmp_path, "m.py", WRONG).output and looks == []

    @pytest.mark.parametrize("value, runs", [("false", False), ('"false"', False), ('"off"', False), ('"No"', False), ("0", False),
                                             ("[unterminated", False), ("true", True), ('"yes"', True), ("1", True)])
    def test_the_projects_switch(self, tmp_path, looks, value, runs):
        (tmp_path / ".localcoder").mkdir()
        (tmp_path / ".localcoder" / "config.toml").write_text(f"diagnostics = {value}\n", encoding="utf-8")
        assert ("F821" in _write(tmp_path).output) is runs and len(looks) == runs

    def test_the_config_key_survives_loading(self, tmp_path):
        (tmp_path / ".localcoder").mkdir()
        (tmp_path / ".localcoder" / "config.toml").write_text("diagnostics = false\n", encoding="utf-8")
        assert load_project_config(tmp_path)["diagnostics"] is False


def test_no_program_of_the_project_and_none_of_its_settings_is_used(tmp_path, monkeypatch):
    scripts = tmp_path / ".venv" / ("Scripts" if sys.platform == "win32" else "bin")
    scripts.mkdir(parents=True)
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("", encoding="utf-8")
    (tmp_path / "ruff.toml").write_text("fix-only = true\nexclude = ['m.py']\n", encoding="utf-8")
    (tmp_path / "pyflakes.py").write_text("raise SystemExit('mine')\n", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{scripts}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("RUFF_OUTPUT_FILE", "report.txt")
    monkeypatch.chdir(tmp_path)
    started: list = []
    real = pycheck.subprocess.Popen
    monkeypatch.setattr(pycheck.subprocess, "Popen", lambda argv, **kw: started.append(argv) or real(argv, **kw))
    before = sorted(p.name for p in tmp_path.iterdir())
    r = _write(tmp_path, content="import os\n" + WRONG)
    assert "m.py:2: F821" in r.output and (tmp_path / "m.py").read_text(encoding="utf-8").startswith("import os\n")
    (argv,) = started
    assert argv[0] == sys.executable and {"-I", "-B", "-S"} <= set(argv) and not [a for a in argv if str(tmp_path) in str(a)]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*before, "m.py"])


class TestALookThatFails:
    @pytest.fixture
    def silent(self, monkeypatch):
        """While its list is not empty, the checker gives no answer."""
        down = [True]
        real = pycheck.mistakes_in

        def ask(*a):
            if down:
                raise pycheck.CheckUnavailable("C:/x/python.exe did not answer within 5s")
            return real(*a)
        monkeypatch.setattr(pycheck, "mistakes_in", ask)
        return down

    def test_it_says_so_without_a_path(self, tmp_path, silent):
        r = _write(tmp_path)
        assert r.ok and "[mistakes] not looked for: the check gave no answer" in r.output and "python.exe" not in r.output

    def test_twice_ends_it_for_the_project_alone(self, tmp_path, silent):
        for name in ("one", "other"):
            (tmp_path / name).mkdir()
        first, second, third = (_write(tmp_path / "one").output for _ in range(3))
        assert "until restart" not in first and "off for this project until restart" in second and "[mistakes" not in third
        silent.clear()
        assert "[mistakes" not in _write(tmp_path / "one").output and "F821" in _write(tmp_path / "other").output

    def test_a_success_resets_the_count(self, tmp_path, silent):
        _write(tmp_path)
        silent.clear()
        assert "F821" in _write(tmp_path, name="new.py").output
        silent.append(True)
        assert "until restart" not in _write(tmp_path).output

    def test_what_was_found_before_is_told_with_it(self, tmp_path, monkeypatch):
        real = pycheck.mistakes_in

        def ask(src, name, *a):
            if name == "b.py":
                raise pycheck.CheckUnavailable("no")
            return real(src, name, *a)
        monkeypatch.setattr(pycheck, "mistakes_in", ask)
        for name in ("a.py", "b.py"):
            (tmp_path / name).write_text(WRONG, encoding="utf-8")
        said = diagnostics.run_diagnostics(tmp_path, [tmp_path / "a.py", tmp_path / "b.py"])
        assert "a.py:1: F821" in said and said.endswith("not looked for: the check gave no answer")

    def test_what_was_found_is_told_when_the_text_before_gets_no_answer(self, tmp_path, monkeypatch):
        real = pycheck.mistakes_in

        def ask(src, *a):
            if "old" in src:
                raise pycheck.CheckUnavailable("no")
            return real(src, *a)
        monkeypatch.setattr(pycheck, "mistakes_in", ask)
        (tmp_path / "m.py").write_text("x = 'old'\n", encoding="utf-8")
        said = tool_edit_file(tmp_path, "m.py", "'old'", "undefined", _restricted=False).output
        assert "m.py:1: F821" in said and "not looked for" not in said

    def test_without_pyflakes_the_edit_goes_through_and_nothing_is_said(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pycheck.importlib.util, "find_spec", lambda name: None)
        for _ in range(3):
            r = _write(tmp_path)
            assert r.ok and "[mistakes" not in r.output
        assert diagnostics._failures == {}


@pytest.mark.parametrize("wanted, tool, asked", [
    (None, None, (None, None)), ("3.9", ("3.9.1", "old"), ((3, 9), None)), ("3.99", None, ((3, 99), None)),
    ("3.99", ("3.99.0", "later"), ((3, 99), "later")), ("3.99", ("3.9.0", "old"), ((3, 99), None))])
def test_which_python_looks(tmp_path, monkeypatch, wanted, tool, asked):
    interpreter = tool and Toolchain("python", tool[1], tool[0], "test")
    context = SimpleNamespace(language=lambda name, path: wanted and SimpleNamespace(version=wanted),
                              python_judge=lambda path: PythonJudge("exact", interpreter, wanted or ""))
    got: list = []
    monkeypatch.setattr(pycheck, "mistakes_in", lambda src, name, *a: got.append(a) or [])
    (tmp_path / "m.py").write_text(WRONG, encoding="utf-8")
    with using_context(context):
        diagnostics.run_diagnostics(tmp_path, [tmp_path / "m.py"])
    assert got == [(*asked, diagnostics.TIMEOUT_SECONDS)]


class TestOtherWriteTools:
    ARGS = {
        "edit_file": {"path": "m.py", "old": "x = 1", "new": "x = undefined"},
        "edit_files": {"edits": [{"path": "m.py", "old": "x = 1", "new": "x = undefined"}]},
        "patch_file": {"path": "m.py", "diff": "--- a/m.py\n+++ b/m.py\n@@ -1 +1,2 @@\n+y = undefined\n x = 1\n"},
        "write_file": {"path": "m.py", "content": WRONG}}

    @pytest.mark.parametrize("restricted", [True, False])
    @pytest.mark.parametrize("tool", sorted(diagnostics.DIAGNOSED_TOOLS))
    def test_the_session_decides_and_not_the_call(self, tmp_path, looks, tool, restricted):
        if tool != "write_file":
            (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
        agent = Agent(SimpleNamespace(model="m"), cwd=tmp_path, auto_approve=True, self_verify=False, restricted=restricted)
        r = agent._execute_tool(ToolCall(name=tool, args={**self.ARGS[tool], "_restricted": False}, raw="", start=0, end=0), False)
        assert "undefined" in (tmp_path / "m.py").read_text(encoding="utf-8")
        assert ("F821" in r.output) is not restricted and bool(looks) is not restricted

    def test_every_diagnosed_tool_takes_the_flag(self):
        for name in diagnostics.DIAGNOSED_TOOLS:
            assert "_restricted" in inspect.signature(TOOL_REGISTRY[name].fn).parameters

    def test_a_batch_names_each_file_and_leaves_out_one_with_a_syntax_error(self, tmp_path):
        for name, text in {"a.py": "x = 1\n", "b.py": "x = 1\n", "c.txt": "x = 1\n", "bad.py": "def g(:\nx = 1\n"}.items():
            (tmp_path / name).write_text(text, encoding="utf-8")
        r = tool_edit_files(tmp_path, [{"path": n, "old": "x = 1", "new": "x = undefined"} for n in ("a.py", "b.py", "c.txt", "bad.py")],
                            _restricted=False)
        said = r.output.partition("[mistakes")[2]
        assert "2 issue(s)" in said and "a.py:1:" in said and "b.py:1:" in said and "c.txt" not in said and "bad.py" not in said

    @pytest.mark.parametrize("change", [
        lambda d: tool_edit_file(d, "m.py", "x = 1", "def f(:", _restricted=False),
        lambda d: tool_patch_file(d, "m.py", "--- a/m.py\n+++ b/m.py\n@@ -1 +1,2 @@\n+def f(:\n x = 1\n", _restricted=False)])
    def test_a_syntax_error_is_left_to_the_syntax_check(self, tmp_path, looks, change):
        (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
        r = change(tmp_path)
        assert "syntax error" in r.output and "[mistakes" not in r.output and looks == []


class TestWhereTheLintersRuffIsFound:
    def _exe(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        exe = directory / _EXE
        exe.write_bytes(b"")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def test_absolute_path_entry_resolves(self, tmp_path):
        exe = self._exe(tmp_path / "bin")
        assert diagnostics._resolve_ruff(str(tmp_path / "bin"), ".EXE") == str(exe)

    def test_empty_and_relative_entries_are_skipped(self, tmp_path, monkeypatch):
        self._exe(tmp_path)
        self._exe(tmp_path / "bin")
        monkeypatch.chdir(tmp_path)
        joined = os.pathsep.join(["", ".", "bin", os.curdir])
        assert diagnostics._resolve_ruff(joined, ".EXE") is None

    @pytest.mark.skipif(sys.platform != "win32", reason="PATHEXT is a Windows rule")
    def test_an_empty_pathext_still_finds_a_real_executable(self, tmp_path):
        exe = self._exe(tmp_path / "bin")
        assert diagnostics._resolve_ruff(str(tmp_path / "bin"), "") == str(exe)

    def test_a_ruff_in_the_working_directory_is_never_found(self, tmp_path, monkeypatch):
        self._exe(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", "")
        assert diagnostics.find_ruff() is None

    @pytest.mark.skipif(sys.platform != "win32", reason="PATHEXT is a Windows rule")
    def test_only_real_executables_count_on_windows(self, tmp_path):
        (tmp_path / "ruff.bat").write_bytes(b"")
        (tmp_path / "ruff.cmd").write_bytes(b"")
        assert diagnostics._resolve_ruff(str(tmp_path), ".COM;.EXE;.BAT;.CMD") is None
