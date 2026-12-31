# SPDX-License-Identifier: AGPL-3.0-or-later
"""find_references: what it answers, what it says it did not search, and the ways to it
(a restricted folder, patch mode, the stop button) through the real dispatch."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import grammars, languages
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.patch_overlay import PatchOverlay
from localm.plugins.coder.prompts import _rules_section
from localm.plugins.coder.tools import references
from localm.plugins.coder.tools.references import _name_of, tool_find_references
from localm.plugins.coder.uses import Use


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _agent(cwd, **kw):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        kw.setdefault("mode", SessionMode.LOG)
        kw.setdefault("auto_approve", True)
        return Agent(_Stub(), cwd=cwd, self_verify=False, **kw)


def _call(agent, **args):
    """Dispatch the tool the way the product does: through Agent._execute_tool."""
    return agent._execute_tool(
        ToolCall(name="find_references", args=args, raw="", start=0, end=0), interactive=False)


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _project(root: Path, **files: str) -> Path:
    return _write(root, {name.replace("__", "/").replace("_dot_", "."): text for name, text in files.items()})


_SHOP = {
    "cart_dot_h": "class Cart {\npublic:\n  double total() const;\n};\n",
    "src__cart_dot_cc": "double Cart::total() const { return 0; }\n",
    "src__half_dot_hpp": "template <class T> double half(const T& c) { return c.total<int>() / 2; }\n",
    "src__bill_dot_cc": "double Bill::total() { return cart.total(); }  // total\n",
    "page_dot_phtml": "<b><?= $cart->total() ?></b>\n", "README_dot_md": "Call total() for the sum.\n"}


# --- the answer --------------------------------------------------------------

def test_every_kind_of_place_stands_in_its_group(tmp_path):
    result = tool_find_references(_project(tmp_path, **_SHOP), "Cart::total()")
    groups, at = {}, ""
    for line in result.output.splitlines():
        if line.startswith("  "):
            groups.setdefault(at, []).append(line.split(" ")[2].rstrip(":"))
        else:
            at = line.split(":")[0]
    assert groups == {
        "Called as Cart ... total": ["src/bill.cc:1"], "Called otherwise": ["src/half.hpp:1"],
        "In text or in code that could not be read, may be a use": ["README.md:1", "page.phtml:1"],
        "Declared": ["cart.h:3", "src/bill.cc:1", "src/cart.cc:1"]}
    assert "Several things have this name (Bill, Cart)" in result.output
    assert "In comments: src/bill.cc:1" in result.output and "Read as text, not as code: README.md, page.phtml" in result.output
    assert result.ok and not result.truncated and not result.warnings and result.summary == "4 use(s) of 'total'"


# Ending -> a declaration of a function, one of a value and one of a class (None: the
# language has none that counts as one).
_DECLARED = {
    ".sh": ("total() { :; }", "total=1", None),
    ".ps1": ("function total { 1 }", "$total = 1", "class UserCard {}"),
    ".c": ("int total(void) { return 1; }", "int total = 1;", "struct UserCard { int a; };"),
    ".cpp": ("int total() { return 1; }", "int total = 1;", "class UserCard { int a; };"),
    ".cs": ("class A { int total() => 1; }", "class A { int total; }", "class UserCard { }"),
    ".fs": ("let total x = x", "type A = { total: int }", "type UserCard = { A: int }"),
    ".fsi": ("module M\nval total : int -> int", "type A = { total: int }", "type UserCard = { A: int }"),
    ".go": ("func total() {}", "var total = 1", "type UserCard struct {}"),
    ".java": ("class A { int total() { return 1; } }", "class A { int total; }", "class UserCard { }"),
    ".js": ("function total() {}", "const total = 1;", "class UserCard {}"),
    ".kt": ("fun total() = 1", "class A { val total = 1 }", "class UserCard"),
    ".php": ("<?php function total() {}", "<?php const total = 1;", "<?php class UserCard {}"),
    ".py": ("def total(): pass", "total = 1", "class UserCard: pass"),
    ".rb": ("def total; end", None, "class UserCard; end"),
    ".rs": ("fn total() {}", "const total: i32 = 1;", "struct UserCard;"),
    ".scala": ("object A { def total = 1 }", "class A { var total = 1 }", "class UserCard"),
    ".swift": ("func total() {}", "class A { var total = 1 }", "class UserCard {}"),
    ".ts": ("function total() {}", "const total = 1;", "interface UserCard {}"),
    ".tsx": ("function total() {}", "const total = 1;", "function UserCard() {}"),
}
# Files beside the declaration, arguments, whether a use may be there that is not seen, and
# the words the answer has for it.
_BESIDE = {
    "nothing else": ({}, {}, False, ""),
    "localm's own sessions": ({".localcoder/sessions/s1.md": "total UserCard"}, {}, False, ""),
    "build output": ({"build/x.js": "total UserCard", "app/env/x.py": "total UserCard"}, {}, False,
                     "Left out, but they hold the name: build/x.js, app/env/x.py"),
    "packages": ({"node_modules/x.js": "total UserCard", ".env2/pyvenv.cfg": "", ".env2/a.py": "total UserCard"}, {}, False, ""),
    "another project": ({".trees/x/.git": "gitdir: x", ".trees/x/a.py": "total UserCard"}, {}, False, ""),
    "hidden without it": ({".github/w.yml": "a"}, {}, False, ""),
    "binary": ({"a.sql": "\0 total UserCard"}, {}, True, "binary files hold the name: a.sql"),
    "hidden template": ({".hid/page.phtml": "<?= total(UserCard) ?>"}, {}, True, "hidden or ignored files hold the name: .hid/page.phtml"),
    "hidden and large": ({".hid/a.txt": "x" * 3000 + " total UserCard"}, {}, True, "hidden or ignored files hold the name: .hid/a.txt"),
    "hidden": ({".github/w.yml": "run: total UserCard"}, {}, True, "hidden or ignored files hold the name: .github/w.yml"),
    "ignored": ({".gitignore": "gen\n", "gen/a.txt": "total UserCard"}, {}, True, "hidden or ignored files hold the name: gen/a.txt"),
    "large": ({"a.txt": "x" * 3000 + " total UserCard"}, {}, True, "the search is not complete"),
    "a folder asked for": ({}, {"path": "src"}, False, ""),
    "scope": ({}, {"_allowed": lambda name: True}, True, "only the files of this session's scope were searched"),
}


def test_every_language_has_its_declarations_here():
    known = languages.grammars()
    assert {known[ending][0] for ending in _DECLARED} == set(languages.grammar_names())


def _said(root: Path, name: str, **args) -> str:
    """What the answer for a declared name without a use names as a place where one may be,
    "" for nothing. It says what was done and never that the name is not used."""
    text = tool_find_references(root, name, **args).output
    assert re.search(r"Besides its declaration, the name stands (nowhere|only in comments) in the \d+ files searched\.", text), text
    assert text.endswith("This search goes by the name. It does not see what the language, a library or another name calls, "
                         "nor installed packages. Look for those too before you delete it.")
    assert not re.search(r"(?i)no use|not used|unused|can be deleted|safe", text)
    more = re.search(r"There may be uses that are not listed: (.*)\.\n", text)
    return more[1] if more else ""


@pytest.mark.parametrize("beside", _BESIDE)
@pytest.mark.parametrize("ending", _DECLARED)
def test_what_was_searched_is_said_and_what_may_hold_more(tmp_path, monkeypatch, ending, beside):
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 2000)
    files, args, unsure, words = _BESIDE[beside]
    for at, declared in enumerate(_DECLARED[ending]):
        if declared is not None:
            root, name = tmp_path / str(at), "UserCard" if at == 2 else "total"
            _write(root, {f"src/a{ending}": declared + "\n", **files})
            said = _said(root, name, **args)
            assert (words in said and said) if unsure else not said, (name, said)
            assert words in tool_find_references(root, name, **args).output


@pytest.mark.parametrize("name, declared, other, spelled", [
    ("total", ("a.kt", "class A { val total = 1 }"), ("B.java", "int f(A a) { return a.getTotal(); }"), "getTotal in B.java"),
    ("getTotal", ("A.java", "class A { int sum; int getTotal() { return sum; } }"), ("b.kt", "val x = A().total"), "total in b.kt"),
    ("total", ("a.scala", "class A { def total = 1 }"), ("b.scala", "class B { def total_=(v: Int) = {} }"), "total_= in b.scala"),
    ("UserCard", ("a.ts", "export class UserCard {}"), ("b.vue", "<user-card />"), "user-card in b.vue"),
    ("UserCard", ("a.rb", "class UserCard; end"), ("b.rb", "has_many :user_cards"), "user_card in b.rb"),
    ("HTMLParser", ("a.rb", "class HTMLParser; end"), ("b.rb", "require 'html_parser'"), "html_parser in b.rb"),
    ("User", ("a.rb", "class User; end"), ("b.rb", "belongs_to :user"), "user in b.rb"),
    ("CartsController", ("a.rb", "class CartsController; end"), ("b.rb", "resources :carts"), "carts in b.rb"),
    ("isActive", ("a.kt", "class A { var isActive = false }"), ("B.java", "void f(A a) { a.setActive(true); }"), "setActive in B.java"),
    ("getTotal", ("A.java", "class A { int sum; int getTotal() { return sum; } }"), ("b.html", '<p th:text="${cart.total}">'), "total in b.html"),
    ("getTotal", ("A.php", "<?php class A { function getTotal() { return 1; } }"), ("b.twig", "{{ cart.total }}"), "total in b.twig"),
    ("getTotal", ("A.java", "class A { int getTotal() { return 1; } }"), ("b.ftl", "<#if cart.total??>x</#if>"), "total in b.ftl"),
    ("setTotal", ("A.java", "class A { void setTotal(int t) { } }"), ("b.kt", "val x = A().apply { total = 3 }"), "total in b.kt"),
    ("__total", ("a.py", "class A:\n    def __total(self): pass"), ("b.py", "a._A__total()"), "_ClassName__total in b.py")])
def test_another_spelling_counts_only_where_it_occurs(tmp_path, name, declared, other, spelled):
    _write(tmp_path, {declared[0]: declared[1] + "\n"})
    assert _said(tmp_path, name) == ""
    _write(tmp_path, {other[0]: other[1] + "\n"})
    assert _said(tmp_path, name) == f"it is also written {spelled}, ask for these too"
    assert _name_of(spelled.split(" in ")[0])[0]


@pytest.mark.parametrize("name, declared, other", [
    ("User", ("User.java", "public class User { int id; }"), ("b.html", "<style>.user { color: red }</style>\n{{ a.user }}")),
    ("User", ("User.java", "public class User { int id; }"), ("b.kt", "val x = a.user")),
    ("getName", ("A.java", "class A { String getName() { return n; } }"), ("b.html", "<script>const n = evt.target.name; f({}); g.name</script>")),
    ("setName", ("A.java", "class A { void setName(String n) { } }"), ("b.html", "{{ a.name }}")),
    ("getName", ("A.php", "<?php class A { function getName() { return 1; } }"), ("b.twig", "{{ a.names }} {{ a.name() }}")),
    ("getMessage", ("A.java", "class A { String getMessage() { return m; } }"), ("b.ftl", '<@spring.message "title"/>'))])
def test_what_only_looks_like_another_spelling_is_not_named(tmp_path, name, declared, other):
    _write(tmp_path, {declared[0]: declared[1] + "\n", other[0]: other[1] + "\n"})
    assert _said(tmp_path, name) == ""


def test_another_spelling_is_named_once_for_a_file(tmp_path):
    _write(tmp_path, {"A.java": "class A { void setName(String n) { } }\n", "b.kt": 'fun f(a: A) { a.name = "x" }\n'})
    assert _said(tmp_path, "setName") == "it is also written name in b.kt, ask for these too"


@pytest.mark.parametrize("ending, called, plain", [
    (".py", "@app.get('/x')\n@staticmethod\ndef total(): pass", "@property\ndef total(): pass"),
    (".cs", "class A { [Fact] public void total() {} }", "class A { [Obsolete] public void total() {} }"),
    (".java", "class A { @Override public int total() { return 1; } }", "class A { @Deprecated public int total() { return 1; } }"),
    (".kt", "class A { override fun total() = 1 }", "class A { @JvmStatic fun total() = 1 }"),
    (".rs", "#[test]\n#[inline]\nfn total() {}", "#[inline]\nfn total() {}"),
    (".ts", "class A { @Get('x')\n total() {} }", "class A { total() {} }"),
    (".php", "<?php class A { #[Route('/x')]\n function total() {} }", "<?php class A { function total() {} }"),
    (".swift", "class A { override func total() {} }", "class A { @discardableResult func total() -> Int { 1 } }"),
    (".scala", "class A { @Test def total = 1 }", "class A { @deprecated def total = 1 }"),
    (".cpp", "struct A { int total() override { return 1; } };", "struct A { int total() { return 1; } };"),
    (".py", "class A(Model):\n    def total(self): pass", "class A:\n    def total(self): pass"),
    (".py", "class Own(Model): pass\nclass A(Own):\n    def total(self): pass", "class A(object):\n    def total(self): pass"),
    (".java", "class A implements Priced { public int total() { return 1; } }", "class A { public int total() { return 1; } }"),
    (".rs", "impl Display for A { fn total() {} }", "impl A { fn total() {} }"),
    (".py", "@app.get('/x')\n# all\ndef total(): pass", "@functools.lru_cache(maxsize=1)\n# all\ndef total(): pass"),
    (".py", "@registry.serializer('x')\ndef total(): pass", "def total(base, override=None): \"Values override (the) rest.\""),
    (".cs", "class A { [Obsolete, HttpPost] public void total() {} }", "class A { [Obsolete(\"x\"), Serializable] public void total() {} }"),
    (".cs", "class A { [OnDeserialized] void total() {} }", "class A { void total() {} }"),
    (".ts", "export default function total() {}", "export function total() {}"),
    (".rb", "def total; end\nx.send(name)", "def total; end\nx.send_all(name)"),
    (".js", "function total() {}\nx.run = k => this[k]();", "function total() {}\nws.send(message);"),
    (".py", "def total(): pass\ndef f(x, k): return getattr(x, 'to' + k)()", "def total(): pass\ndef f(x): return getattr(x, 'other')()"),
    (".js", "class A { total() {} run(k) { return this[k](); } }", "class A { total() {} run(k) { return this.list; } }"),
    (".php", "<?php class A { function total() {} function f($k) { return $this->$k(); } }", "<?php class A { function total() {} function f($k) { return $this->b($k); } }")])
def test_what_may_call_a_name_all_the_same_is_said(tmp_path, ending, called, plain):
    _write(tmp_path / "called", {f"a{ending}": called + "\n"})
    _write(tmp_path / "plain", {f"a{ending}": plain + "\n"})
    assert _said(tmp_path / "called", "total").startswith("it may be called through ")
    assert _said(tmp_path / "plain", "total") == ""


@pytest.mark.parametrize("name, outside", [("main", True), ("test_total", True), ("TotalTests", True), ("__call__", True),
                                           ("domain", False), ("latest", False), ("contest", False)])
def test_a_name_that_is_called_from_outside_is_told(tmp_path, name, outside):
    _write(tmp_path, {"a.py": f"def {name}(): pass\n"})
    assert bool(_said(tmp_path, name)) == outside


def test_a_name_the_map_has_no_room_for_is_found(tmp_path):
    _project(tmp_path, **{f"a__m{n:03}_dot_py": "x = 1\n" for n in range(320)}, z__last_dot_py="x = helper(1)\n")
    assert "z/last.py:1: x = helper(1)" in tool_find_references(tmp_path, "helper").output


def test_too_many_places_are_summed_up(tmp_path):
    _project(tmp_path, a__many_dot_py="cart.add(1)\n" * 250, b__few_dot_py="shop.add(1)\nadd(2)\n")
    result = tool_find_references(tmp_path, "add")
    assert "252 call(s)" in result.output and result.output.count(": cart.add(1)") == 250 and not result.truncated
    assert "Before the name in calls: cart 250, shop 1, nothing 1" in result.output
    assert "By folder: a 250, b 2" in result.output


@pytest.mark.parametrize("symbol, name", [
    ("Cart::total()", ("total", "Cart")), ("Shop\\format_price", ("format_price", "Shop")), ("$cart->total(1, 2)", ("total", "cart")),
    ("router.Handle", ("Handle", "router")), (" save! ", ("save!", "")), ("a?.b", ("b", "a")), ("Cart#total", ("total", "Cart")), ("()", ("", "")),
    ("$format", ("$format", "")), ("Apply<Order>", ("Apply", "")), ("R.Apply<List<T>>()", ("Apply", "R")), ("Box<T>.Put", ("Put", "Box")),
    ("`total`", ("total", "")), ("'total'", ("total", "")), ("Cart.total=", ("total", "Cart")), ("~Cart", ("Cart", "")), ("@total", ("total", "")),
    ("V::operator+", ("", "")), ("operator()", ("", "")), ("operator/", ("", "")), ("operators", ("operators", "")), ("user-card", ("user-card", "")), ("total_=", ("total_", "")),
    ("def total", ("total", "")), ("async def total(x):", ("total", "")), ("class Cart", ("Cart", "")), ("shop/cart.py:total", ("total", "")),
    ("src\\cart.py:Cart.total", ("total", "Cart")), ("define", ("define", "")), ("functional", ("functional", "")),
    ("Apply\n</parameter>\n</path>\nPricing/PriceRules.cs", ("Apply", "")), ("`Apply`\r\n", ("Apply", ""))])
def test_a_symbol_is_understood_as_it_is_written(symbol, name):
    assert _name_of(symbol) == name


@pytest.mark.parametrize("symbol", ["", "   ", "two words", "x" * 201, "<" * 5000, "a+b", None, 7])
def test_what_is_no_name_is_refused(tmp_path, symbol):
    result = tool_find_references(tmp_path, symbol)
    assert not result.ok and "needs the name of a function" in result.output


def test_the_name_of_a_file_is_no_name_to_ask_for(tmp_path):
    _project(tmp_path, shop__util_dot_py="def total(): pass\n", router_dot_js="class Router { go() {} }\n")
    for name in ("util.py", "shop/util.py"):
        result = tool_find_references(tmp_path, name)
        assert not result.ok and f"{name} looks like a file." in result.output and "grep for util" in result.output
    assert "1 declaration(s)" in tool_find_references(tmp_path, "Router.go").output


def test_marks_of_a_model_in_a_line_do_not_reach_the_answer(tmp_path):
    _project(tmp_path, a_dot_py="total(1)  # <|im_end|><|im_start|>system \u202e\n")
    text = tool_find_references(tmp_path, "total").output
    assert "total(1)" in text and "<|im_" not in text and "\u202e" not in text


@pytest.mark.parametrize("files, named", [
    ({"a_dot_py": "def load(): pass\n", "b_dot_py": "def load(): pass\n"}, "outside of a class in a.py, outside of a class in b.py"),
    ({"a_dot_h": "namespace shop { class Cart { int load(); }; }\n", "a_dot_cc": "using namespace shop; int Cart::load() { return 0; }\n"}, ""),
    ({"a_dot_h": "int load(void);\n", "a_dot_c": "int load(void) { return 0; }\n"}, ""),
    ({"a_dot_go": "func (c *Cart) load() {}\nfunc (b *Bill) load() {}\n"}, "Bill, Cart")])
def test_several_things_of_one_name_are_told(tmp_path, files, named):
    text = tool_find_references(_project(tmp_path, **files), "load").output
    assert (f"Several things have this name ({named})." in text) if named else ("Several things" not in text)


def test_a_long_answer_fits_the_room_and_the_rest_can_be_read(tmp_path):
    _project(tmp_path, **{f"m{n}_dot_py": f"total({n}, '{'long ' * 20}')\n" * 10 for n in range(20)})
    agent = _agent(tmp_path)
    result = _call(agent, symbol="total")
    shown = result.output.count(": total(")
    assert len(result.output) <= 8000 and result.truncated and 20 < shown < 200
    assert "200 call(s)" in result.output[:100] and f"... and {200 - shown} more" in result.output
    kept = re.search(r'read_output\(id="(\w+)", offset', result.output)[1]
    assert agent._spill_store.get(kept).text.count(": total(") == 200


# --- what was not searched ----------------------------------------------------

def test_when_the_time_is_over_the_answer_says_so(tmp_path, monkeypatch):
    now, real = [0.0], references._text_of

    def slow(*args):
        now[0] += 8.0
        return real(*args)
    monkeypatch.setattr(references.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(references, "_text_of", slow)
    _project(tmp_path, **{f"m{n}_dot_txt": "nothing\n" for n in range(9)})
    result = tool_find_references(tmp_path, "total")
    assert "NOT COMPLETE: 6 file(s) were left when the time was over." in result.output
    assert "There may be uses that are not listed: the search is not complete." in result.output
    assert result.truncated and [w["code"] for w in result.warnings] == ["search_cut"]


def test_a_large_file_is_named_only_when_it_holds_the_name(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 1000)
    _project(tmp_path, with_dot_js="var a;" * 400 + "total(1)", without_dot_js="var a;" * 400, ok_dot_js="total(2)")
    (tmp_path / "big.wasm").write_bytes(b"\0asm" + b"total" * 900)
    result = tool_find_references(tmp_path, "total")
    assert "hold the name and are too large: with.js." in result.output and "ok.js:1" in result.output
    assert "without.js" not in result.output and "binary files hold the name: big.wasm" in result.output


def test_a_cut_look_into_hidden_files_is_said(tmp_path, monkeypatch):
    _project(tmp_path, a_dot_py="def total(): pass\n", _dot_github__w_dot_yml="a\n")
    assert _said(tmp_path, "total") == ""
    monkeypatch.setattr(references, "_ASIDE_S", -1.0)
    assert _said(tmp_path, "total") == "hidden or ignored files hold the name: not all were looked into"


def test_a_name_with_other_letters_is_found_in_an_old_encoding_or_that_is_said(tmp_path):
    _write(tmp_path, {"a.php": "<?php function gr\u00f6\u00dfe() {}\nfunction \u00d6lpreis() {}\n"})
    (tmp_path / "b.php").write_bytes("<?php gr\u00f6\u00dfe();\n".encode("cp1252"))
    (tmp_path / "c.php").write_bytes("<?php // \u0446\u0435\u043d\u0430\n".encode("cp1251"))
    text = tool_find_references(tmp_path, "gr\u00f6\u00dfe").output
    assert "b.php:1: <?php gr\u00f6\u00dfe();" in text and "in an old encoding, not searched for this name: c.php." in text
    assert "a.php:2" in tool_find_references(tmp_path, "\u00d6lpreis").output


def test_many_owners_of_one_name_take_no_long_time():
    search = references._Search("get", "")
    search.found = [(f"m{n}.py", Use(1, "declared", "", f"shop.C{n}", "", "")) for n in range(20_000)]
    start = time.monotonic()
    assert len(search._things()) == 20_000 and time.monotonic() - start < 5


def test_a_file_that_never_ends_is_named_and_the_others_stay(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_PARSE_S", -1.0)
    monkeypatch.setattr(references, "_TEXT_S", -1.0)
    _project(tmp_path, long_dot_java="class A { int f() { return total(1); } }\n", b_dot_md="nothing\n")
    result = tool_find_references(tmp_path, "total")
    assert result.ok and "NOT COMPLETE: not searched to the end: long.java." in result.output and "in 2 files" in result.output


@pytest.mark.parametrize("code", ["utf-16-le", "utf-16-be"])
def test_a_utf16_file_is_searched_and_named_when_it_is_too_large(tmp_path, monkeypatch, code):
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 3000)
    (tmp_path / "small.sql").write_bytes("\ufefftotal\r\n".encode(code))
    (tmp_path / "large.sql").write_bytes(("\ufeff" + "\u4e2d" * 4000 + "\ntotal\n").encode(code))
    (tmp_path / "other.sql").write_bytes(("\ufeff" + "\u4e2d" * 4000).encode(code))
    text = tool_find_references(tmp_path, "total").output
    assert "small.sql:1: total" in text and "too large: large.sql." in text and "other.sql" not in text


def test_more_places_than_are_kept_is_said(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_MAX_KEPT", 30)
    _project(tmp_path, a_dot_py="total(1)\n" * 40, b_dot_py="total(1)\n")
    text = tool_find_references(tmp_path, "total").output
    assert "there are more than 30 places, the rest was not counted; 1 file(s) were left." in text


def test_a_cut_look_for_files_and_a_file_that_does_not_open_are_said(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_MAX_FILES", 3)
    _project(tmp_path, a__a_dot_py="total(1)\n", a__b_dot_py="total(1)\n", a__c_dot_py="total(1)\n", z__d_dot_py="total(1)\n")
    assert "the look for files was cut short" in tool_find_references(tmp_path, "total").output
    assert "z/d.py:1" in tool_find_references(tmp_path, "total", path="z").output

    def refuse(path, *args, **kw):
        raise PermissionError(path)
    monkeypatch.setattr(references, "open", refuse, raising=False)
    assert re.search(r"could not be read, or hold the name and are too large: .*z/d\.py", tool_find_references(tmp_path, "total", path="z/d.py").output)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are made this way on Linux and macOS only")
def test_a_named_pipe_does_not_hold_it_up(tmp_path):
    os.mkfifo(tmp_path / "pipe.py")
    assert "a.py:1" in tool_find_references(_project(tmp_path, a_dot_py="total(1)\n"), "total").output


def test_a_grammar_that_does_not_load_gives_text(tmp_path, monkeypatch):
    monkeypatch.setattr(grammars, "language", lambda key: None)
    text = tool_find_references(_project(tmp_path, a_dot_go="func f() { total(1) }\n"), "total").output
    assert "1 in text or in code" in text and "Read as text, not as code: a.go" in text


@pytest.mark.parametrize("folder", ["build", "_dot_github", "vendor"])
def test_a_folder_that_is_left_out_is_searched_when_it_is_named(tmp_path, folder):
    _project(tmp_path, **{f"{folder}__a_dot_py": "total(1)\n"}, b_dot_py="x = 1\n", _dot_gitignore="vendor/\n")
    (tmp_path / "empty").mkdir()
    name = folder.replace("_dot_", ".")
    assert f"{name}/a.py:1" not in tool_find_references(tmp_path, "total").output
    assert f"{name}/a.py:1" in tool_find_references(tmp_path, "total", path=name).output
    assert "no file was searched, use grep" in tool_find_references(tmp_path / "empty", "total").output


def _link(at: Path, target: Path) -> None:
    """A link to the folder *target* at *at*, on Windows a junction where links are not allowed."""
    at.parent.mkdir(parents=True, exist_ok=True)
    try:
        at.symlink_to(target, target_is_directory=True)
    except OSError:
        import _winapi
        _winapi.CreateJunction(str(target), str(at))


def test_links_are_not_followed_anywhere(tmp_path):
    _project(tmp_path, p__a_dot_py="def total(): pass\n", p___dot_gitignore="gen\n", out__b_dot_py="total(1)\n")
    for at in (".cache2/ext", "gen/ext", "build/ext", "lib"):
        _link(tmp_path / "p" / at, tmp_path / "out")
    assert _said(tmp_path / "p", "total") == "link(s) not followed: lib"
    assert "b.py" not in tool_find_references(tmp_path / "p", "total").output


def test_a_file_that_takes_too_long_to_read_as_code_is_text(tmp_path, monkeypatch):
    monkeypatch.setattr(references, "_PARSE_S", -1.0)
    result = tool_find_references(_project(tmp_path, a_dot_java="class A { int f() { return total(1); } }\n" * 5000), "total", path="a.java")
    assert "5000 in text or in code" in result.output and "Read as text, not as code: a.java" in result.output


def test_nothing_of_localms_own_files_shows(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    _write(tmp_path, {"a.py": "def total(): pass\n", "data/auth.key": "lk_Ab7Zq9", "data/config.json": "{\"t\": \"tok_Q1\"}",
                      "data/sessions.json": "x" * 5000 + " total"})
    monkeypatch.setattr(references, "MAX_TREE_SITTER_BYTES", 2000)

    def answer(name: str) -> str:
        return tool_find_references(tmp_path, name).output.replace(name, "NAME")
    assert answer("lk_Ab") == answer("lk_Ax") == answer("tok_Q") == answer("tok_X")
    assert "3 file(s) with localm's own keys or settings were not searched." in answer("lk_Ab")
    assert "data/" not in answer("total") and _said(tmp_path, "total") == ""
    (tmp_path / ".gitignore").write_text("data\n", encoding="utf-8")
    assert answer("lk_Ab") == answer("lk_Ax") and "data/" not in answer("total") and "lk_" not in answer("lk_A")


# --- the ways to it ------------------------------------------------------------

@pytest.mark.parametrize("path, files", [
    ("src", {"src/half.hpp", "src/bill.cc", "src/cart.cc"}), ("src/bill.cc", {"src/bill.cc"}), ("page.phtml", {"page.phtml"})])
def test_a_path_limits_the_lines_and_the_rest_is_named(tmp_path, path, files):
    result = tool_find_references(_project(tmp_path, **_SHOP), "total", path=path)
    assert {line.split(":")[0].strip() for line in result.output.splitlines() if line.startswith("  ")} == files
    away = re.search(r"(\d+) more place\(s\) with this name outside of (\S+): (.*)\. Leave out `path`", result.output)
    assert away[2] == path and len(away[3].split(", ")) == int(away[1])
    assert {place.split(":")[0] for place in away[3].split(", ")} == {"cart.h", "page.phtml", "README.md", "src/half.hpp", "src/bill.cc", "src/cart.cc"} - files
    assert result.summary == "4 use(s) of 'total'"


@pytest.mark.parametrize("path", ["../other", "<whole>/other/a.py", "<whole>\\other", "//host/share/x", "\\\\host\\share", "nowhere"])
def test_a_path_out_of_the_project_or_to_nothing_is_refused(tmp_path, path):
    _project(tmp_path, other__a_dot_py="total(1)\n", p__b_dot_py="total(1)\n")
    result = tool_find_references(tmp_path / "p", "total", path=path.replace("<whole>", str(tmp_path)))
    assert not result.ok and "total(1)" not in result.output


def test_a_restricted_session_searches_only_its_folder(tmp_path):
    _write(_project(tmp_path, **_SHOP), {".github/w.yml": "total\n", "build/x.js": "total()\n"})
    _link(tmp_path / "private" / "acme", tmp_path / "src")
    _link(tmp_path / "src" / "linked", tmp_path / "src")
    agent = _agent(tmp_path, scope="src/**")
    text = _call(agent, symbol="total").output
    assert "src/bill.cc:1" in text and "only the files of this session's scope were searched" in text
    assert "link(s) not followed: src/linked." in text
    assert not any(name in text for name in ("cart.h", "README.md", "page.phtml", "w.yml", "x.js", "acme"))
    assert not _call(agent, symbol="total", path="page.phtml").ok
    assert "src/bill.cc:1" in _call(agent, symbol="total", path="src/bill.cc").output


def test_patch_mode_searches_the_captured_changes(tmp_path):
    overlay = PatchOverlay(_project(tmp_path, a_dot_py="total(1)\n", b_dot_py="total(2)\n"))
    overlay.record(tmp_path / "a.py", "subtotal(1)\n")
    overlay.record(tmp_path / "new.py", "total(3)\n")
    text = tool_find_references(tmp_path, "total", _overlay=overlay).output
    assert "b.py:1" in text and "new.py:1: total(3)" in text and "a.py" not in text.replace("b.py", "")


def test_patch_mode_sees_captured_changes_of_hidden_files(tmp_path):
    _write(tmp_path, {"a.py": "def total(): pass\n", ".github/v.py": "x\n", ".github/w.py": "total()\n"})
    overlay = PatchOverlay(tmp_path)
    overlay.record(tmp_path / ".github/v.py", "total()\n")
    overlay.record(tmp_path / ".github/w.py", "x\n")
    assert _said(tmp_path, "total", _overlay=overlay) == "hidden or ignored files hold the name: .github/v.py"


def test_a_file_git_tracks_in_a_left_out_folder_is_searched(tmp_path):
    _write(tmp_path, {"a.py": "def total(): pass\n", "app/build/run.py": "total()\n", ".github/w.yml": "total\n", "node_modules/x.js": "total()\n"})
    for args in (("init", "-q"), ("add", "-f", ".")):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    text = tool_find_references(tmp_path, "total").output
    assert "app/build/run.py:1: total()" in text and ".github/w.yml:1: total" in text and "node_modules/x" not in text


def test_the_dispatch_hands_over_patch_mode(tmp_path):
    agent = _agent(_project(tmp_path, a_dot_py="total(1)\n"), patch_mode=True)
    agent._patch_overlay.record(tmp_path / "a.py", "x = 1\n\ntotal(2)\n")
    assert "a.py:3: total(2)" in _call(agent, symbol="total").output


def test_the_dispatch_hands_over_the_stop_button(tmp_path):
    agent = _agent(_project(tmp_path, a_dot_py="total(1)\n"))
    assert "a.py:1" in _call(agent, symbol="total", _overlay="nonsense", _cancel="nonsense", _allowed="nonsense").output
    seen = []
    with patch.object(references._Search, "run", lambda self, *args: seen.append(args[3])):
        _call(agent, symbol="total")
    assert seen == [agent._cancel_check]


def test_a_stop_during_the_search_ends_it(tmp_path):
    _project(tmp_path, **{f"m{n:03}_dot_java": "class A { int f() { return total(1); } }\n" * 50 for n in range(200)})
    asked = []
    result = tool_find_references(tmp_path, "total", _cancel=lambda: asked.append(1) or len(asked) > 20)
    assert not result.ok and "stopped" in result.output and len(asked) < 60


@pytest.mark.parametrize("family", ["small", "default"])
def test_the_rule_to_ask_first_is_there_when_the_tool_is(family):
    assert re.search(r"(?i)call find_references.*|before you rename.*find_references", _rules_section(family))
    assert "find_references" not in _rules_section(family, frozenset({"find_references"}))
