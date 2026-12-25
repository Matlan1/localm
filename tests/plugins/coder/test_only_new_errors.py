# SPDX-License-Identifier: AGPL-3.0-or-later
"""After an edit the coder is told the errors the edit brought in, not those the
file had before: by the grammar, by gofmt and rustfmt, by the project's compiler
and by ruff, through every tool that writes a file."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import syntaxcheck, versioncheck
from localm.plugins.coder.syntaxcheck import other_syntax_note
from localm.plugins.coder.tools import diagnostics
from localm.plugins.coder.tools.files import (
    tool_edit_file, tool_edit_files, tool_patch_file, tool_search_replace, tool_write_file)
from tests.plugins.coder.test_version_check import _java_project

# File: code that is right and code with an error, both with a name to fill in.
_CODE = {
    "A.java": ("class {0} {{ int f() {{ return 1; }} }}\n", "class {0} {{ void f() {{ int x = 1 }} }}\n"),
    "a.kt": ("fun {0}(): Int {{ return 1 }}\n", "fun {0}() {{ val x = }}\n"),
    "P.cs": ("class {0} {{ int F() {{ return 1; }} }}\n", "class {0} {{ void M() {{ var x = ; }} }}\n"),
    "a.ts": ("function {0}(): number {{ return 1; }}\n", "let {0}: number = ;\n"),
    "a.js": ("function {0}() {{ return 1; }}\n", "let {0} = ;\n"),
    "a.go": ("func {0}() int {{ return 1 }}\n", "func {0}() {{ x := }}\n"),
    "a.rs": ("fn {0}() -> i32 {{ 1 }}\n", "fn {0}() {{ let x = ; }}\n"),
    "a.c": ("int {0}(void) {{ return 1; }}\n", "int {0}(void) {{ return 0 }}\n"),
    "a.cc": ("int {0}() {{ return 1; }}\n", "int {0}() {{ return 0 }}\n"),
}
_FILES = pytest.mark.parametrize("name", _CODE)


def _start(name: str) -> str:
    good, bad = _CODE[name]
    return bad.format("Old") + good.format("One") + good.format("Two")


@_FILES
def test_an_error_that_was_there_is_not_told_again(tmp_path, name):
    good, _bad = _CODE[name]
    assert "[syntax check]" in tool_write_file(tmp_path, name, _start(name)).output
    done = tool_edit_file(tmp_path, name, good.format("Two"), good.format("Two") + good.format("Three"))
    assert done.ok and "[syntax check]" not in done.output


@_FILES
def test_a_new_error_is_told_and_the_old_one_is_not(tmp_path, name):
    good, bad = _CODE[name]
    (tmp_path / name).write_text(_start(name), encoding="utf-8")
    done = tool_edit_file(tmp_path, name, good.format("Two"), good.format("Two") + bad.format("Three"))
    note = done.output.partition("[syntax check]")[2]
    assert bad.format("Three").strip() in note and bad.format("Old").strip() not in note


# The same with an error that is repaired, and with functions over several lines.
_BLOCKS = {
    "A.java": ("class Q {{ int q = {}; }}\n", "class A {\n  int a() { return 1; }\n}\n", "class B {\n  int b() { return 2; }\n}\n"),
    "a.kt": ("val q = {}\n", "fun a(): Int {\n  return 1\n}\n", "fun b(): Int {\n  return 2\n}\n"),
    "P.cs": ("class Q {{ int q = {}; }}\n", "class A {\n  int a() { return 1; }\n}\n", "class B {\n  int b() { return 2; }\n}\n"),
    "A.fs": ("let q = {}\n", "let a =\n  (1 + 1)\n", "let b =\n  (2 + 2)\n"),
    "a.ts": ("let q = {};\n", "function a(): number {\n  return 1;\n}\n", "function b(): number {\n  return 2;\n}\n"),
    "a.js": ("let q = {};\n", "function a() {\n  return 1;\n}\n", "function b() {\n  return 2;\n}\n"),
    "a.go": ("var q = {}\n", "func a() int {\n  return 1\n}\n", "func b() int {\n  return 2\n}\n"),
    "a.rs": ("const Q: i32 = {};\n", "fn a() -> i32 {\n  1\n}\n", "fn b() -> i32 {\n  2\n}\n"),
    "a.c": ("int q = {};\n", "int a(void) {\n  return 1;\n}\n", "int b(void) {\n  return 2;\n}\n"),
}


@pytest.mark.parametrize("name", _BLOCKS)
def test_an_edit_that_repairs_one_error_and_drops_a_brace_is_told(name):
    line, one, two = _BLOCKS[name]
    before = line.format("") + one + two
    assert other_syntax_note(Path(name), line.format("1") + one[:-2].rstrip() + "\n" + two, before=before)
    assert other_syntax_note(Path(name), line.format("1") + one + two, before=before) is None


@pytest.mark.parametrize("name, before, line", [
    ("a.c", "FOO(a, int b) BAR\nint a(void) { return 1; }\n", "int z(void) { f(1) g(2); }"), ("A.java", "class Q { int q = ;\n}\n", "class Z { void f() { g(1) h(2); } }"),
    ("a.js", "let q = ;\n", "function z() { f(1) g(2); }"), ("a.ts", "let q = ;\n", "function z() { f(1) g(2); }"),
    ("P.cs", "class Q { int q = ; }\n", "class Z { void F() { G(1) H(2); } }"), ("a.go", "var q = \n", "func z() { f(1) g(2) }"),
    ("a.rs", "const Q: i32 = ;\n", "fn z() { f(1) g(2); }"), ("a.fsx", "let q = 1\n", 'printfn "%d" (1 + 2')])
def test_a_new_line_with_an_error_is_told_whatever_stood_before(name, before, line):
    assert line in (other_syntax_note(Path(name), before + line + "\n", before=before) or "")


_WRITES = {
    "write_file": lambda cwd, start, old, new: tool_write_file(cwd, "a.c", start.replace(old, new)),
    "edit_file": lambda cwd, start, old, new: tool_edit_file(cwd, "a.c", old, new),
    "edit_files": lambda cwd, start, old, new: tool_edit_files(cwd, [{"path": "a.c", "old": old, "new": new}]),
    "patch_file": lambda cwd, start, old, new: tool_patch_file(
        cwd, "a.c", f"@@ -3,1 +3,1 @@\n-{old}+{new}"),
    "search_replace": lambda cwd, start, old, new: tool_search_replace(
        cwd, r"int Two\(void\) \{ return 1; \}", new.strip(), glob="a.c"),
}


@pytest.mark.parametrize("tool", _WRITES)
def test_every_tool_that_writes_knows_the_text_before(tmp_path, tool):
    good, bad = _CODE["a.c"]
    for new, told in ((good.format("Three"), False), (bad.format("Three"), True)):
        (tmp_path / "a.c").write_text(_start("a.c"), encoding="utf-8")
        done = _WRITES[tool](tmp_path, _start("a.c"), good.format("Two"), new)
        assert done.ok and ("[syntax check]" in done.output) is told, done.output
        assert bad.format("Old").strip() not in done.output.partition("[syntax check]")[2]


@pytest.mark.parametrize("before, after, told", [
    ("fun q( {{ return 1 }}\n{0}", "{0}fun q( {{ return 1 }}\n", False),      # the old error moved
    ("{0}fun q( {{ return 1 }}\n", "{0}fun q( {{ return 1 }}\n{0}", False),   # what was the end is the middle
    ("fun q( {{ return 1 }}\n{0}", "{0}", False),                             # the old error is repaired
    ("{0}", "{0}fun q( {{ return 1 }}\n", True),
])
def test_where_an_old_error_stands_does_not_matter(before, after, told):
    fine = "fun a(): Int { return 1 }\nfun b(): Int { return 2 }\n"
    note = other_syntax_note(Path("a.kt"), after.format(fine), before=before.format(fine))
    assert bool(note) is told


def _formatter(monkeypatch, *outputs: str):
    """A formatter that prints one of *outputs* in turn; returns what it was started with."""
    started, left = [], list(outputs)

    def run(argv, **kwargs):
        started.append((argv, Path(argv[-1]).read_text(encoding="utf-8") if argv[-1].endswith(".go") else kwargs["input"].decode()))
        text = left.pop(0)
        return SimpleNamespace(returncode=2 if text else 0, stderr=text.encode(), stdout=b"")
    monkeypatch.setattr(syntaxcheck.subprocess, "run", run)
    return started


def _context(program: str):
    return SimpleNamespace(tool=lambda language, name, path=None: f"/bin/{program}" if name == program else None,
                           language=lambda name, path=None: None)


_GOFMT = "{0}/check.go:{1}:1: expected declaration, found {2}\n"


def test_gofmt_reads_a_file_and_tells_only_what_is_new(monkeypatch):
    old, new = "package a\n\nbad\n", "package a\n\nbad\n\nworse\n"
    started = _formatter(monkeypatch, _GOFMT.format("/t", 3, "bad") + _GOFMT.format("/t", 5, "worse"),
                         _GOFMT.format("/t", 3, "bad"))
    note = other_syntax_note(Path("a.go"), new, _context("gofmt"), old)
    assert note == "[syntax check] gofmt reports a syntax error in a.go: line 5: expected declaration, found worse"
    assert [text for _argv, text in started] == [new, old]
    assert all(argv[1] == "-e" and argv[2].endswith("check.go") for argv, _text in started)


def test_gofmt_says_nothing_about_an_old_error(monkeypatch):
    _formatter(monkeypatch, _GOFMT.format("C:\\t", 4, "bad"), _GOFMT.format("C:\\t", 3, "bad"))
    assert other_syntax_note(Path("a.go"), "package a\n\n\nbad\n\n", _context("gofmt"), "package a\n\nbad\n") is None


def test_every_error_of_rustfmt_is_read_with_its_words(monkeypatch):
    text = ("error: expected one of `!` or `::`, found `q`\n --> <stdin>:1:5\n  |\n1 | bad q\n\n"
            "error: this file contains an unclosed delimiter\n --> <stdin>:3:3\n")
    _formatter(monkeypatch, text)
    assert syntaxcheck._run_formatter(["/bin/rustfmt", "--emit", "stdout"], "bad q\n\n{") == [
        (1, "expected one of `!` or `::`, found `q`"), (3, "this file contains an unclosed delimiter")]


@pytest.mark.parametrize("errors, before, had, new", [
    ([(1, "m")], None, [(1, "m")], [(1, "m")]), ([(1, "m")], " \n", [(1, "m")], [(1, "m")]),
    ([(2, "m")], "b\nz", [(1, "m")], []), ([(2, "m")], "b\nz", [(1, "other")], [(2, "m")]),
    ([(2, "m"), (3, "m")], "b\nz", [(1, "m")], [(3, "m")]), ([(2, "m"), (2, "m")], "b\nz", [(1, "m")], [(2, "m")]),
    ([(4, "open")], "a\nlast", [(2, "open")], []), ([(9, "open")], "a\nlast", [(2, "open")], []),
    ([(2, "open")], "a\nlast", [(2, "open")], [(2, "open")]), ([(2, "found 5")], "b\nz", [(1, "found 4")], [(2, "found 5")]),
    ([(1, "m")], "z\nb\nc\na", [(4, "m")], [(1, "m")]), ([(1, "m")], "b\na\nz\nc\nend", [(2, "m")], []), ([(4, "m")], "a\nb\nc\nend\nlast", [(5, "m")], []),
    ([(3, "m x"), (4, "m y")], "import y\na\nb\nc\nend", [(4, "m x")], [(4, "m y")])])
def test_which_errors_are_new(errors, before, had, new):
    assert versioncheck.new_errors(errors, "a\nb\nc\nend", before, lambda old: had) == new


def test_the_compiler_of_the_project_tells_only_what_is_new(tmp_path, monkeypatch):
    from localm.plugins.coder.toolchains import LanguageContext
    said = "records are not supported in -source 8"
    ctx = _java_project(tmp_path, "8")
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None: "/fake/javac-of-this-test" if name == "javac" else None)

    def run(argv, *, cwd, stdin=None):
        if "-version" in argv:
            return 0, "javac 21.0.2\n"
        lines = (Path(cwd) / "Check.java").read_text(encoding="utf-8").split("\n")
        return 1, "".join(f"Check.java:{n}: error: {said}\n" for n, line in enumerate(lines, 1)
                          if "record" in line and argv[argv.index("--release") + 1] == "8")
    monkeypatch.setattr(versioncheck, "_run", run)
    old = "class A {\n  record P(int x) {}\n}\n"
    new = old.replace("}\n}", "}\n  record Q(int y) {}\n}")
    assert said in (other_syntax_note(tmp_path / "A.java", old, ctx) or "")
    note = other_syntax_note(tmp_path / "A.java", new, ctx, old) or ""
    assert f"line 3: {said} (`record Q(int y) {{}}`)" in note and "line 2" not in note
    assert other_syntax_note(tmp_path / "A.java", old + "\n", ctx, old) is None


def test_gcc_tells_only_what_is_new(tmp_path, monkeypatch):
    from localm.plugins.coder.toolchains import LanguageContext, session_context
    (tmp_path / "CMakeLists.txt").write_text("project(p C)\nset(CMAKE_C_STANDARD 99)\n")
    monkeypatch.setattr(LanguageContext, "tool", lambda self, language, name, path=None: "/fake/gcc" if name == "gcc" else None)

    def run(argv, *, cwd, stdin=None):
        lines = stdin.decode().split("\n") if "-std=c99" in argv else []
        text = "".join(f"<stdin>:{n}:1: error: unknown type name 'constexpr'\n" for n, line in enumerate(lines, 1) if "constexpr" in line)
        return (1 if text else 0), text
    monkeypatch.setattr(versioncheck, "_run", run)
    ctx, old = session_context(tmp_path), "constexpr int a = 1;\nint b;\n"
    note = versioncheck.version_note("c", tmp_path / "a.c", old + "constexpr int c = 1;\n", ctx, old) or ""
    assert "line 3: " in note and "line 1: " not in note
    assert versioncheck.version_note("c", tmp_path / "a.c", "\n" + old, ctx, old) is None


_RUFF = Path(sys.executable).parent / ("ruff.exe" if sys.platform == "win32" else "ruff")


@pytest.mark.skipif(not _RUFF.is_file(), reason="ruff is not installed beside the interpreter")
def test_ruff_tells_only_what_is_new(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(_RUFF.parent) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr(diagnostics, "_failures", {})
    seen, real = [], subprocess.run
    monkeypatch.setattr(diagnostics.subprocess, "run", lambda argv, **k: seen.append(argv) or real(argv, **k))
    (tmp_path / "pkg").mkdir()
    start = "import os\n\n\ndef f():\n    return nope\n"
    (tmp_path / "pkg" / "m.py").write_text(start, encoding="utf-8")
    done = tool_edit_file(tmp_path, "pkg/m.py", "import os\n", "import os\nimport sys\n", _restricted=False)
    assert "[ruff F,E9] 1 issue(s):" in done.output and "`sys` imported but unused" in done.output
    assert "`os`" not in done.output.partition("[ruff")[2] and len(seen) == 2
    done = tool_edit_file(tmp_path, "pkg/m.py", "import sys\n", "# a comment\n", _restricted=False)
    assert "[ruff" not in done.output and "ruff" not in done.summary
    done = tool_edit_file(tmp_path, "pkg/m.py", "return nope\n", "return nope, nope\n", _restricted=False)
    assert "Undefined name `nope`" in done.output


@pytest.fixture
def ruff(monkeypatch):
    """Stands for ruff: ``nope`` in a line is a finding. Returns what it was started with on stdin."""
    asked = []

    def run(argv, **kwargs):
        text, files = kwargs.get("input"), argv[argv.index("--") + 1:] if "--" in argv else [argv[-2]]
        if text is not None:
            asked.append(text)
        said = "".join(f"{file}:{n}:1: F821 Undefined name `nope`\n" for file in files for n, line in enumerate(
            (Path(kwargs["cwd"]) / file).read_text(encoding="utf-8").split("\n") if text is None else text.split("\n"), 1) if "nope" in line)
        return SimpleNamespace(returncode=1 if said else 0, stdout=said, stderr="")
    monkeypatch.setattr(diagnostics, "find_ruff", lambda: "/bin/ruff")
    monkeypatch.setattr(diagnostics, "_failures", {})
    monkeypatch.setattr(diagnostics.subprocess, "run", run)
    return asked


def test_line_ends_of_windows_do_not_make_an_old_finding_new(tmp_path, ruff):
    (tmp_path / "m.py").write_bytes(b"x = 1\r\ny = 2\r\n\r\nz = nope\r\n")
    done = tool_edit_files(tmp_path, [{"path": "m.py", "old": "x = 1", "new": "x = 3"}], _restricted=False)
    assert done.ok and "[ruff" not in done.output and len(ruff) == 1 and "\r" not in ruff[0]


def test_only_a_file_with_a_finding_is_looked_at_again(tmp_path, ruff):
    before = {}
    for n in range(5):
        (tmp_path / f"m{n}.py").write_text("import os\n" + ("nope\n" if n == 3 else ""), encoding="utf-8")
        before[tmp_path / f"m{n}.py"] = "import os\nnope\n"
    assert diagnostics.run_diagnostics(tmp_path, list(before), before) is None and len(ruff) == 1


def test_a_second_look_that_takes_too_long_keeps_the_findings(tmp_path, ruff, monkeypatch):
    real = diagnostics.subprocess.run

    def slow(argv, **kwargs):
        if "input" in kwargs:
            raise subprocess.TimeoutExpired(argv, 5)
        return real(argv, **kwargs)
    monkeypatch.setattr(diagnostics.subprocess, "run", slow)
    (tmp_path / "m.py").write_text("nope\n", encoding="utf-8")
    assert "1 issue(s)" in (diagnostics.run_diagnostics(tmp_path, [tmp_path / "m.py"], {tmp_path / "m.py": "nope\n"}) or "")


def test_a_python_file_that_cannot_be_judged_gets_no_note_about_an_old_error(tmp_path):
    judge = SimpleNamespace(target="3.99", reason="Python 3.99 is not installed here")
    old, new = "def f(:\n    pass\n", "def f(:\n    pass\n\n\nx = 1\n"
    assert "could not be checked here" in (syntaxcheck.python_fallback_note(tmp_path / "m.py", old, judge) or "")
    assert syntaxcheck.python_fallback_note(tmp_path / "m.py", new, judge, old) is None


_STRAY = "function one() {\n  return 1;\n}\n\n}\n"
_SUMS = "module M\n\nlet add a b =\n    let sum = {0}\n    sum\n\nlet twice a =\n    let two = {1}\n    two\n"
_GO = "package m\n\nfunc add(a, b int) int {{\n\tsum := {0}\n\treturn sum\n}}\n\nfunc twice(a int) int {{\n\ttwo := {1}\n\treturn two\n}}\n"
_RUST_ROWS = "static T: &[i32] = &[\n" + "".join(f"  {n},\n" for n in range(9)) + "};\nfn f() {}\n"
_TS_ROWS = "export const T = {\n" + "".join(f"  k{n}: 'word',\n" for n in range(9)) + "];\nlet q = 1;\n"


_BEFORE = "this file had a syntax error before this edit ("
_CAUSE = "); if that one is repaired, this edit is the cause: "


@pytest.mark.parametrize("name, before, after, said", [
    *((name, _STRAY, _STRAY.replace(*change), "") for name in ("a.js", "a.ts", "a.tsx") for change in (
        ("1;", "5;"), ("}\n\n}", "}\nfunction two() {\n  return 2;\n}\n\n}"))),
    ("A.java", "class One {\n  int a = 1;\n}\n\n}\n", "class One {\n  int a = 5;\n}\n\n}\n", ""),
    ("A.fs", _SUMS.format("", ""), _SUMS.format("a + b", ""), ""), ("A.fs", _SUMS.format("", "a * 2"), _SUMS.format("a + b", ""), "reported at line 5 now"),
    ("a.go", _GO.format("", "a * 2"), _GO.format("a + b", ""), "reported at line 5 now"),
    ("m.rs", _RUST_ROWS, _RUST_ROWS.replace("  5,", "  55555,"), ""), ("m.rs", _RUST_ROWS, _RUST_ROWS.replace("  5,", "  5,\n  77,"), ""),
    ("w.ts", _TS_ROWS, _TS_ROWS.replace("k5:", "k55555:"), ""), ("w.ts", _TS_ROWS, _TS_ROWS.replace("  k5:", "  k77: 'word',\n  k5:"), ""),
    ("m.rs", _RUST_ROWS.partition("}")[0], _RUST_ROWS.partition("}")[0] + "  77,\n", ""),
    ("A.fsi", "module A\nval q: (int\nval b: int\n", "module A\nval q: (int\nval b: string\n", ""), ("A.fsi", "module A\nval q: int\n", "module A\nval q: (int\n", "new"),
    ("a.js", "let q = ;\nf();\n", "f(1);\nf(2);\nlet q = ;\nf();\n", ""), ("m.rs", "fn one() -> i32 {\n  1\n}\nfn two() {\n  if a > {\n  x\n}\nfn three() {}\n", "fn two() {\n  if a > {\n  x\n}\nfn three() {}\n", "its line was changed"),
    ("a.js", "function a() {\n  return 1;\n}\nlet q = ;\n", "function a() {\n  return 1 +;\n}\n", "its line was changed"),
    ("a.kt", "fun one(a: Int): Int {\n  foo(1\n  return a\n}\n", "fun one(a: Int): Int {\n  foo(1\n  return a + 1\n}\n", "its line was changed"),
    *((name, f"{head} one() {{\n  return 1{end}\n\n{head} two() {{\n  return 2{end}\n}}\n", f"{head} one() {{\n  return 1{end}\n}}\n{head} two() {{\n  return 2 +{end}\n}}\n", f"reported at line {row} now")
      for name, head, end, row in (("a.js", "function", ";", 6), ("a.go", "func", "", 4))),
    ("a.js", "function a() {\n  let q = ;\n  return 1;\n}\n", "function a() {\n  if (b) {\n    let q = ;\n  }\n  return 1;\n}\n", ""),
    ("a.js", "function a() {\n  let q = ;\n  return 1;\n}\n", "function a() {\n    let q = ;\n    return 1;\n}\n", "")])
def test_a_note_says_when_an_old_error_can_be_the_cause(name, before, after, said):
    note = other_syntax_note(Path(name), after, before=before)
    assert (note is None) is (not said) and (said in ("", "new") or f"{_BEFORE}{said}{_CAUSE}" in note) and (said != "new" or _BEFORE not in note)


# A function with one line between its head and its end, by language.
_ONE_LINE = {"a.js": "function {n}(a) {{\n  return a;\n}}\n", "a.ts": "function {n}(a) {{\n  return a;\n}}\n", "a.c": "int {n}(int a) {{\n  return a;\n}}\n",
             "a.go": "func {n}(a int) int {{\n  return a\n}}\n", "a.rs": "fn {n}(a: i32) -> i32 {{\n  a\n}}\n", "a.kt": "fun {n}(a: Int): Int {{\n  return a\n}}\n",
             "A.java": "class {n} {{\n  int a;\n}}\n"}


@pytest.mark.parametrize("name", _ONE_LINE)
def test_a_right_function_behind_an_old_bracket_is_never_called_a_new_error(name):
    one, two, three, more = (_ONE_LINE[name].format(n=n) for n in ("One", "Two", "Three", "More"))
    bad = two.replace("\n", "\n  foo(1\n", 1)
    before = one + bad + three
    for after in (one + bad, three + bad + one, one + bad + more + three, before + more, more + before):
        assert _BEFORE in (other_syntax_note(Path(name), after, before=before) or _BEFORE)


@pytest.mark.parametrize("name, word, let", [("r.js", "function", "let"), ("r.ts", "function", "let"), ("r.c", "int", "int"), ("r.cc", "int", "int")])
def test_an_edit_that_repairs_the_old_error_and_writes_another_is_told(name, word, let):
    text = f"{word} a() {{\n  {let} z = 1;\n%s  use(z);\n}}\n{word} two() {{\n  {let} q = %s;\n}}\n"
    for repaired in ("1", ""):
        note = other_syntax_note(Path(name), text % ("  }\n", repaired), before=text % ("", "")) or ""
        assert f"({'its line was changed' if repaired else 'reported at line 7 now'}{_CAUSE}" in note and "at line 5 (`}`)" in note


def test_an_old_error_between_two_far_edits_is_still_old():
    old = "let one = 1;\n" + "".join(f"let a{n} = {n};\n" if n != 2000 else "let q = ;\n" for n in range(4000)) + "let last = 1;\n"
    new = old.replace("one = 1", "one = 2").replace("last = 1", "last = 2")
    assert other_syntax_note(Path("a.js"), new, before=old) is None
    assert versioncheck.new_errors([(2002, "m")], new, old, lambda text: [(2002, "m")]) == []


@pytest.mark.parametrize("rows", [150, 199, 1400, 1500, 2300])
def test_an_edit_before_many_equal_lines_makes_none_of_their_errors_new(rows):
    old = "let one = 1;\nlet t = [\n" + "  [1 = = 2],\n" * rows
    had = [(n, "m") for n in range(3, rows + 3)]
    assert versioncheck.new_errors(had, old.replace("one = 1", "one = 2"), old, lambda text: had) == []


_THREE = "{0} one() {{\n  return 1;\n}}\n{0} two() {{\n  return 2;\n}}\n{0} three() {{\n  return 3;\n}}\n"


@pytest.mark.parametrize("name, word, broken", [
    ("a.js", "function", "let q = ;\n"), ("a.ts", "function", "let q = ;\n"), ("a.c", "int", "int q = ;\n"), ("a.go", "func", "var q = \n"),
    ("a.rs", "fn", "const Q: i32 = ;\n"), ("a.kt", "fun", "val q = \n")])
def test_a_closing_bracket_that_is_deleted_is_told(name, word, broken):
    for start in ("", broken):
        before = start + _THREE.format(word)
        assert other_syntax_note(Path(name), before.replace("  return 2;\n}\n", "  return 2;\n"), before=before)
        assert other_syntax_note(Path(name), before.replace("  return 2;\n", ""), before=before) is None


def test_an_old_error_of_the_compiler_of_python_is_not_told_again(tmp_path):
    judge = SimpleNamespace(target="3.99", reason="Python 3.99 is not installed here")
    old = "x = 1\nreturn x\n\n\ndef f():\n    return 1\n"
    assert "'return' outside function" in (syntaxcheck.python_fallback_note(tmp_path / "m.py", old, judge) or "")
    for new in (old.replace("return 1", "return 2"), "import os\n" + old):
        assert syntaxcheck.python_fallback_note(tmp_path / "m.py", new, judge, old) is None
    fine = old.replace("return x\n", "", 1)
    assert "'return' outside function" in (syntaxcheck.python_fallback_note(tmp_path / "m.py", old, judge, fine) or "")
    assert "'break' outside loop" in (syntaxcheck.python_fallback_note(tmp_path / "m.py", old.replace("return x", "break"), judge, old) or "")


def test_a_changed_map_of_equal_lines_is_made_in_no_time():
    for old in (["x"] * 1500, ["a", "b"] * 750):
        began = time.process_time()
        same = versioncheck.line_map(old, [*old[:700], "new", *old[701:]])
        assert len(same) > 1400 and time.process_time() - began < 3


def test_equal_lines_between_two_edits_are_the_same_lines():
    assert len(versioncheck.line_map(["one", *["w"] * 900, "end"], ["two", *["w"] * 900, "stop"])) == 900


def test_a_deleted_import_is_told_at_the_call_far_below(monkeypatch):
    old = "package a\n\nimport x\n\nbad\n" + "\n// text\n" * 30 + "\nx.Call()\n\n// end\n"
    new = old.replace("import x\n", "")
    row = new.split("\n").index("x.Call()") + 1
    _formatter(monkeypatch, _GOFMT.format("/t", 4, "bad") + _GOFMT.format("/t", row, "x"), _GOFMT.format("/t", 5, "bad"))
    note = other_syntax_note(Path("a.go"), new, _context("gofmt"), old) or ""
    assert f"line {row}: " in note and "line 4:" not in note


def test_a_long_file_with_an_old_error_is_compared_quickly():
    old = "export const T = {\n" + "".join(f"  k{n}: 'word',\n" for n in range(20_000)) + "];\nlet q = 1;\n"
    began = time.process_time()
    assert other_syntax_note(Path("w.ts"), old.replace("k5:", "k55555:"), before=old) is None
    rows = old.splitlines(keepends=True)
    assert other_syntax_note(Path("w.ts"), "".join([rows[0], *rows[1:-2:2], *rows[-2:]]), before=old) is None
    assert time.process_time() - began < 5


