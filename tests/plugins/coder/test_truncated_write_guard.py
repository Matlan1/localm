# SPDX-License-Identifier: AGPL-3.0-or-later
"""A write, edit, edit_files, patch or search_replace whose new text ends cut off
(an unclosed bracket, brace, string or block comment) is an error result and
leaves the file as it was; a correct file of any language the check reads, and
every file type it cannot read, is never refused."""

from __future__ import annotations

from pathlib import Path

import pytest

from localm.plugins.coder.tools.files import (
    tool_edit_file, tool_edit_files, tool_patch_file, tool_search_replace,
    tool_write_file)

# The content the grammar-cut write_file call carried: the model's own quote closed
# the JSON string right after `{`.
SEED2_CUT = (
    "from http.server import BaseHTTPRequestHandler\nimport json\n"
    "import urllib.parse\n\nclass HabitHandler(BaseHTTPRequestHandler):\n"
    "    # In-memory storage for habits\n    habits = [\n        {")

CUT = {
    "js": ("a.js", "function f(a) {\n  const o = {\n    a: 1,\n"),
    "ts": ("a.ts", "export class A {\n  m(): number {\n    return [1, 2"),
    "tsx": ("a.tsx", "export const A = () => (\n  <div>\n"),
    "go": ("a.go", "package main\n\nfunc main() {\n\tx := []int{1, 2,\n"),
    "java": ("A.java", "class A {\n  void f() {\n    int x = (1 + \n"),
    "c": ("a.c", "int main(void) {\n  printf(\"hi\");\n"),
    "cpp": ("a.cpp", "namespace n {\nstruct S {\n  int x;\n"),
    "rs": ("a.rs", "fn main() {\n    let v = vec![1, 2,\n"),
    "cs": ("A.cs", "class A {\n  void F() {\n"),
    "kt": ("a.kt", "fun f() {\n  val x = listOf(1,\n"),
    "swift": ("a.swift", "func f() {\n  let a = [1,\n"),
    "php": ("a.php", "<?php\nfunction f() {\n  $a = array(1,\n"),
    "css": ("a.css", "a {\n  color: red;\n"),
    "css_comment": ("a.css", "a { color: red; }\n/* note"),
    "scss": ("a.scss", "$a: 1;\n.b {\n  .c {\n"),
    "html_tag": ("a.html", "<html><body><div class=\"a"),
    "html_script": ("a.html", "<html><script>var x = 1;"),
    "html_comment": ("a.html", "<p>hi</p><!-- note"),
    "xml": ("a.xml", "<a>\n  <b>text</b>\n"),
    "svg": ("a.svg", "<svg xmlns=\"http://www.w3.org/2000/svg\"><g>"),
    "sh": ("a.sh", "echo \"hello\nworld"),
    "sh_group": ("a.sh", "f() {\n  echo hi\n"),
    "yaml_flow": ("a.yaml", "items: [a, b,\n"),
    "yaml_quote": ("a.yml", "name: \"abc\nkey: v\n"),
    "json": ("a.json", "{\"a\": [1, 2"),
    "js_string": ("a.js", "const s = \"abc"),
    "js_comment": ("a.js", "const a = 1;\n/* unfinished"),
    "js_template": ("a.js", "const t = `a ${x}"),
    "go_raw": ("a.go", "var s = `abc\n"),
    "java_block": ("A.java", "class A { String s = \"\"\"\n abc\n"),
    "rs_nested_comment": ("a.rs", "/* a /* b */ c\nfn f() {}\n"),
}

GOOD = {
    "js": ("a.js", (
        "// don't {\nconst re = /[(){}\"']+/g;\nconst s = \"it's {\";\n"
        "const t = `a ${ `b ${c}` } (`;\nconst o = { a: [1, 2], f(x) { return x / 2 / 3; } };\n"
        "/* it's } */\nconst d = a / b; const e = (c) / 2;\n"
        "const u = x => /[)]/.test(x);\n")),
    "ts": ("a.ts", (
        "export interface A<T> { a: T[]; b?: (x: number) => string }\n"
        "const f = <T,>(x: T): T => x;\nconst s: string = 'a\\'b';\n")),
    "tsx": ("a.tsx", (
        "export const A = () => (\n  <p>don't panic, it's {x} fine</p>\n);\n")),
    "go": ("a.go", (
        "package main\n\nvar s = `raw { ( \"`\nvar r = '{'\nvar q = '\\''\n"
        "func main() {\n\tx := []int{1, 2}\n\t_ = x // it's\n}\n")),
    "java": ("A.java", (
        "class A {\n  char c = '(';\n  char q = '\\'';\n"
        "  String t = \"\"\"\n    { ( [\n    \"\"\";\n  void f() { int x = (1 + 2); }\n}\n")),
    "c": ("a.c", (
        "#ifndef A_H\n#define A_H\n#define BEGIN {\n#define LONG(x) \\\n  ((x) + 1)\n"
        "int f(void) {\n  char c = '{';\n  const char *s = \"}\";\n  return 0;\n}\n#endif\n")),
    "c_ifdef_branches": ("a.c", (
        "#ifdef X\nint f(void) {\n#else\nint f(int a) {\n#endif\n  return 0;\n}\n")),
    "cpp": ("a.cpp", (
        "int n = 1'000'000;\nconst char *r = R\"x({ ( [)x\";\n"
        "namespace n { struct S { int x; }; }\n")),
    "rs": ("a.rs", (
        "/* a /* nested { */ still */\nfn f<'a>(x: &'a str) -> &'a str { x }\n"
        "fn main() {\n    let c = '{';\n    let r = r#\"{ ( \"#;\n    let q = '\\'';\n}\n")),
    "cs": ("A.cs", (
        "#region x\nclass A {\n  string p = @\"C:\\\";\n  void F() { var c = '{'; }\n}\n#endregion\n")),
    "kt": ("a.kt", (
        "fun f(m: Map<String, Int>): String {\n  return \"${m[\"k\"]} {\"\n}\n"
        "val t = \"\"\"\n  { (\n\"\"\"\n/* a /* b */ c */\n")),
    "swift": ("a.swift", (
        "func f() -> String {\n  let a = \"\\(g(\"b\")) {\"\n  return a\n}\n")),
    "php": ("a.php", (
        "<?php\n# comment it's {\n#[Attr]\nfunction f() {\n  $a = array(1, 2);\n"
        "  return 'it\\'s {';\n}\n")),
    "css": ("a.css", (
        "@import url(//cdn.example/x.css);\na::after { content: \"{\"; background: url(//x/y.png) }\n"
        "/* it's { */\n")),
    "scss": ("a.scss", (
        "// it's {\n$a: 1;\n.b { background: url(//x/y.png); .c { color: #{$a}; } }\n")),
    "html": ("a.html", (
        "<!DOCTYPE html>\n<html><head><title>a<b</title>\n<script>if (a<b) { x = \"<\"; }</script>\n"
        "<style>a > b { color: red }</style></head>\n<body><p>one<br><img src=a.png alt=\"x>y\">\n"
        "<ul><li>a<li>b</ul><!-- it's --></body></html>\n")),
    "html_template": ("a.html", "{% if a < b %}<p>{{ x }}</p>{% endif %}\n<div class=\"x"),
    "xml": ("a.xml", (
        "<?xml version=\"1.0\"?>\n<a x=\"1>2\">\n  <b/>\n  <![CDATA[ < { ]]>\n"
        "  <!-- it's -->\n  <c:d xmlns:c=\"u\">t</c:d>\n</a>\n")),
    "sh": ("a.sh", (
        "#!/bin/sh\n# it's a comment {\nf() {\n  echo \"it's ${x:-a} $(date)\"\n}\n"
        "case $1 in\n  a) echo $'it\\'s';;\n  b|c) echo \\' ;;\nesac\n")),
    "yaml": ("a.yaml", (
        "name: 'it''s'\nrun: |\n  echo \"unclosed\n  [ {\nitems: [a, \"b\", {c: 1}]\n"
        "msg: \"a: b\"\nenv: ${{ secrets.X }}\n- not: a list\n# it's [\n")),
    "sh_heredoc": ("a.sh", "cat <<EOF\nit's { ( \"\nEOF\n"),
    "json": ("a.json", "{\"a\": [1, 2, {\"b\": \"}\"}]}\n"),
    "jsonc_quote_in_comment": ("a.json", "{\n  // say \"hi\n  \"a\": 1\n}\n"),
    "jsonc": ("tsconfig.json", "{\n  // comment\n  \"a\": 1,\n}\n"),
    "py": ("a.py", "def f(x):\n    return [x, {'a': (1, 2)}]\n"),
    "toml": ("a.toml", "[a]\nb = [1, 2]\n"),
    "md": ("a.md", "# Title\n\nSome (unbalanced [text { and a \"quote and `tick\n"),
    "txt": ("a.txt", "plain ( text { with \"quote\n"),
    "unknown": ("a.zzz", "((( {{{ [[[ \"\"\" /* ```\n"),
    "noext": ("Makefile", "all:\n\techo \"( {\n"),
    "bat": ("a.bat", "echo ( { \"\n"),
}


@pytest.mark.parametrize("name", sorted(CUT))
def test_cut_off_new_file_is_refused_and_not_created(tmp_path: Path, name: str) -> None:
    fname, text = CUT[name]
    result = tool_write_file(tmp_path, fname, text)
    assert not result.ok, result.output
    assert "NOT applied" in result.output
    assert "cut-off ending" in result.output
    assert "was not created" in result.output
    assert not (tmp_path / fname).exists()


def test_seed2_cut_write_is_refused(tmp_path: Path) -> None:
    result = tool_write_file(tmp_path, "server.py", SEED2_CUT)
    assert not result.ok
    assert "NOT applied" in result.output and "never closed" in result.output
    assert not (tmp_path / "server.py").exists()


def test_cut_overwrite_keeps_the_old_file(tmp_path: Path) -> None:
    p = tmp_path / "a.js"
    p.write_text("function f() {\n  return 1;\n}\n", encoding="utf-8")
    result = tool_write_file(tmp_path, "a.js", "function f() {\n  const o = {\n")
    assert not result.ok and "is unchanged" in result.output
    assert p.read_text(encoding="utf-8") == "function f() {\n  return 1;\n}\n"


def test_refusal_tells_the_model_how_to_repair(tmp_path: Path) -> None:
    result = tool_write_file(tmp_path, "a.js", "function f() {\n")
    assert "must be written as" in result.output
    assert "Send the whole file again" in result.output


@pytest.mark.parametrize("name", sorted(GOOD))
def test_correct_file_is_written_never_refused(tmp_path: Path, name: str) -> None:
    fname, text = GOOD[name]
    result = tool_write_file(tmp_path, fname, text)
    assert result.ok, result.output
    assert (tmp_path / fname).read_text(encoding="utf-8") == text


@pytest.mark.parametrize("fname,text", [
    ("a.py", "x = foo(1,\n"),
    ("a.py", "s = 'abc\n"),
    ("a.py", "def f():\n"),
    ("a.py", "s = '''abc\n"),
    ("a.toml", "a = \"\"\"abc\n"),
    ("a.toml", "a = [1, 2,\n"),
])
def test_python_or_toml_text_that_ends_open_on_write_is_refused(
        tmp_path: Path, fname: str, text: str) -> None:
    result = tool_write_file(tmp_path, fname, text)
    assert not result.ok and "NOT applied" in result.output
    assert not (tmp_path / fname).exists()


@pytest.mark.parametrize("fname,text", [
    ("a.py", "print \"x\"\n"),
    ("a.py", "def f(:\n    pass\n"),
    ("a.py", "x = = 1\n"),
    ("a.toml", "a = = 1\n"),
])
def test_complete_but_invalid_python_or_toml_is_written_with_an_error_note(
        tmp_path: Path, fname: str, text: str) -> None:
    result = tool_write_file(tmp_path, fname, text)
    assert result.ok, result.output
    assert (tmp_path / fname).read_text(encoding="utf-8") == text
    assert result.output.startswith("[syntax check] ERROR")
    assert "was written but does not parse" in result.output
    assert "syntax error" in result.summary


def test_write_over_a_file_already_broken_is_allowed_with_the_soft_note(tmp_path: Path) -> None:
    p = tmp_path / "a.py"
    p.write_text("def f(:\n", encoding="utf-8")
    result = tool_write_file(tmp_path, "a.py", "def g(:\n    pass\n")
    assert result.ok and "[syntax check]" in result.output


def test_already_cut_off_file_stays_editable_and_says_so(tmp_path: Path) -> None:
    p = tmp_path / "a.js"
    p.write_text("function f() {\n  return 1;\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "a.js", "return 1;", "return 2;")
    assert result.ok, result.output
    assert "[cut off]" in result.output and "already ended cut off" in result.output
    again = tool_write_file(tmp_path, "a.js", "function g() {\n  return 3;\n")
    assert again.ok and "[cut off]" in again.output


def test_balanced_edit_of_a_cut_off_file_is_not_noted(tmp_path: Path) -> None:
    p = tmp_path / "a.js"
    p.write_text("function f() {\n  return 1;\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "a.js", "return 1;\n", "return 1;\n}\n")
    assert result.ok and "[cut off]" not in result.output


def test_edit_file_that_leaves_the_text_cut_off_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "a.go"
    src = "package main\n\nfunc main() {\n\tprintln(1)\n}\n"
    p.write_text(src, encoding="utf-8")
    result = tool_edit_file(tmp_path, "a.go", "println(1)", "println(1)\n\tx := []int{1,")
    assert not result.ok and "NOT applied" in result.output
    assert "cut-off ending" in result.output
    assert p.read_text(encoding="utf-8") == src


def test_edit_files_that_leaves_one_file_cut_off_changes_none(tmp_path: Path) -> None:
    a, b = tmp_path / "a.js", tmp_path / "b.css"
    a.write_text("const a = 1;\n", encoding="utf-8")
    b.write_text("a { color: red; }\n", encoding="utf-8")
    result = tool_edit_files(tmp_path, [
        {"path": "a.js", "old": "const a = 1;", "new": "const a = 2;"},
        {"path": "b.css", "old": "color: red; }", "new": "color: blue;"},
    ])
    assert not result.ok and "no file was changed" in result.output
    assert a.read_text(encoding="utf-8") == "const a = 1;\n"
    assert b.read_text(encoding="utf-8") == "a { color: red; }\n"


def test_patch_file_that_leaves_the_text_cut_off_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "a.rs"
    src = "fn main() {\n    let a = 1;\n}\n"
    p.write_text(src, encoding="utf-8")
    diff = ("--- a/a.rs\n+++ b/a.rs\n@@ -1,3 +1,3 @@\n fn main() {\n"
            "-    let a = 1;\n+    if a {\n }\n")
    result = tool_patch_file(tmp_path, "a.rs", diff)
    assert not result.ok and "Patch NOT applied" in result.output
    assert p.read_text(encoding="utf-8") == src


def test_search_replace_that_cuts_a_file_off_changes_none(tmp_path: Path) -> None:
    a = tmp_path / "a.js"
    src = "function f() {\n  return 1;\n}\n"
    a.write_text(src, encoding="utf-8")
    result = tool_search_replace(tmp_path, r"return 1;", "if (a) {", glob="*.js")
    assert not result.ok and "NOT applied" in result.output
    assert a.read_text(encoding="utf-8") == src


def test_search_replace_balanced_still_applies(tmp_path: Path) -> None:
    a = tmp_path / "a.js"
    a.write_text("function f() {\n  return 1;\n}\n", encoding="utf-8")
    result = tool_search_replace(tmp_path, r"return 1;", "return [1];", glob="*.js")
    assert result.ok
    assert "return [1];" in a.read_text(encoding="utf-8")


def test_test_count_note_still_fires_on_a_write(tmp_path: Path) -> None:
    p = tmp_path / "test_a.py"
    p.write_text("".join(f"def test_{i}():\n    pass\n\n" for i in range(6)),
                 encoding="utf-8")
    result = tool_write_file(tmp_path, "test_a.py", "def test_0():\n    pass\n")
    assert result.ok and "[test count]" in result.output
