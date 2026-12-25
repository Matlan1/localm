# SPDX-License-Identifier: AGPL-3.0-or-later
"""Names an edit took away: where the project still means them, said after each edit."""

import time

import pytest

from localm.plugins.coder import left_behind
from localm.plugins.coder.left_behind import MAY, NAMES, LeftBehind

RULES = "namespace Shop;\npublic class PriceRules {\n    public decimal Apply(decimal x) { return x; }\n}\n"
TAX = "namespace Shop;\npublic class Tax {\n    public decimal Rate() { return 1; }\n}\n"
BOTH = RULES + TAX.split("\n", 1)[1]
CART = "namespace Shop;\npublic class Cart {\n    PriceRules rules = new PriceRules();\n    decimal Total() { return rules.Apply(3); }\n}\n"


class Project:
    """Files in a folder that are edited step by step, as the coder's tools do it."""

    def __init__(self, root, files, allowed=None):
        self.root, self.allowed, self.left = root, allowed, LeftBehind()
        for name, text in files.items():
            self._write(name, text)

    def _write(self, name, text):
        file = self.root / name
        before = file.read_text(encoding="utf-8") if file.exists() else ""
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8", newline="\n")
        return name, before, text

    def edit(self, stopped=lambda: False, **files):
        changes = [self._write(name if "." in name else name.replace("__", "/").replace("_dot_", "."), text) for name, text in files.items()]
        return self.left.after(self.root, changes, self.allowed, stopped)

    def places(self, means):
        return sorted((spot.path, spot.line) for spot in self.left.places(self.root, means, self.allowed))


def test_a_renamed_method_is_followed_until_nothing_is_left(tmp_path):
    at = Project(tmp_path, {"Rules.cs": RULES, "Cart.cs": CART, "Log.cs": "class Log { string S() => nameof(PriceRules.Apply); }\n",
                            "Theme.cs": "class Theme { void Apply(string n) { } void Dark() { this.Apply(\"x\"); } }\n",
                            "Window.cs": "class Window { Theme theme; void Dark() { theme.Apply(\"dark\"); } }\n"})
    said = at.edit(Rules_dot_cs=RULES.replace("Apply", "Discount"))
    assert "`Apply` is no longer declared in Rules.cs (new there: `Discount`)" in said
    assert "still named at: Cart.cs:4, Log.cs:1." in said
    assert "Theme" not in said.split("Something else")[0] and "Window" not in said
    assert at.edit(Log_dot_cs="class Log { string S() => nameof(PriceRules.Discount); }\n") == "[left behind] `Apply`: still named at: Cart.cs:4."
    assert at.edit(Other_dot_cs="class Other { }\n") == ""
    assert at.edit(Cart_dot_cs=CART.replace("Apply", "Discount")) == "[left behind] `Apply`: none left."
    assert at.places(NAMES) == at.places(MAY) == []


def test_another_thing_with_the_name_is_named_as_one_to_leave_alone(tmp_path):
    at = Project(tmp_path, {"cart.py": "class Cart:\n    def total(self): pass\n", "bill.py": "from cart import Cart\nclass Bill:\n"
                            "    def total(self): return self.total() + Cart().total()\n"})
    said = at.edit(cart_dot_py="class Cart:\n    def subtotal(self): pass\n")
    assert "Something else is called `total` too, in bill.py: leave that as it is." in said and "bill.py:3" in said


@pytest.mark.parametrize("steps", [
    [{"PriceRules_dot_cs": RULES}, {"All_dot_cs": TAX}], [{"PriceRules_dot_cs": RULES, "All_dot_cs": TAX}]])
def test_a_class_that_moved_leaves_nothing_behind(tmp_path, steps):
    at = Project(tmp_path, {"All.cs": BOTH, "Cart.cs": CART})
    assert [at.edit(**step) for step in steps] == [""] * len(steps)
    assert at.places(NAMES) == at.places(MAY) == []


def test_a_class_that_is_put_elsewhere_later_is_taken_back(tmp_path):
    at = Project(tmp_path, {"All.cs": BOTH, "Cart.cs": CART})
    assert "Cart.cs:4" in at.edit(All_dot_cs=TAX)
    said = at.edit(PriceRules_dot_cs=RULES)
    assert "`PriceRules`: none left." in said and "`Apply`: none left." in said
    assert at.places(NAMES) == at.places(MAY) == []


def test_of_a_moved_python_class_only_the_import_of_the_old_place_is_left(tmp_path):
    rules, tax = "class PriceRules:\n    def apply(self, x):\n        return x\n", "class Tax:\n    def rate(self):\n        return 1\n"
    user = "from shop.{} import PriceRules\n\n\ndef total():\n    return PriceRules().apply(3)\n"
    at = Project(tmp_path, {"shop/all.py": rules + tax, "shop/cart.py": user.format("all")})
    assert at.edit(shop__rules_dot_py=rules) == ""
    assert at.edit(shop__all_dot_py=tax) == ("[left behind] `PriceRules` moved from shop/all.py to shop/rules.py, but its old place is "
                                             "still named at: shop/cart.py:1.")
    assert at.edit(shop__cart_dot_py=user.format("rules")) == "[left behind] `PriceRules`: none left."


def test_a_method_that_moves_between_the_files_of_one_class_is_not_gone(tmp_path):
    a, b = "public partial class Rules { public int One() { return 1; } }\n", "public partial class Rules { public int Two() { return One(); } }\n"
    at = Project(tmp_path, {"A.cs": a, "B.cs": b})
    assert at.edit(A_dot_cs="public partial class Rules { }\n", B_dot_cs=b.replace("{ public", "{ public int One() { return 1; } public", 1)) == ""


@pytest.mark.parametrize("files,edit,named,may", [
    ({"Rules.cs": RULES.replace("Apply", "ApplyDiscount"), "Run.cs": "class Run { void All(Shelf s) { foreach (var r in s.Items) r.ApplyDiscount(3); } }\n"},
     {"Rules_dot_cs": RULES.replace("Apply", "Reduce")}, [], [("Run.cs", 1)]),
    ({"rules.js": "function applyDiscount(x) { return x; }\n", "page.js": "function show() { return applyDiscount(3); }\n",
      "index.html": "<button onclick='applyDiscount(1)'>x</button>\n", "NOTES.md": "applyDiscount is old\n"},
     {"rules_dot_js": "function reducePrice(x) { return x; }\n"}, [], [("index.html", 1), ("page.js", 1)]),
    ({"rules.c": "int apply_discount(int x) { return x; }\n", "shop.h": "int apply_discount(int x);\n",
      "main.c": "#include \"shop.h\"\nint main(void) { return apply_discount(3); }\n"},
     {"rules_dot_c": "int reduce_price(int x) { return x; }\n"}, [("shop.h", 1)], [("main.c", 2)])],
    ids=["C#", "JavaScript", "C"])
def test_a_name_of_several_words_counts_without_its_class_being_named(tmp_path, files, edit, named, may):
    at = Project(tmp_path, files)
    assert "[left behind]" in at.edit(**edit)
    assert at.places(NAMES) == named and at.places(MAY) == may


HEIRS = {
    "cs": ("abstract class Rule { public abstract int ApplyAll(); }\n", "class Half : Rule {\n public override int ApplyAll() { return 1; }\n}\nclass Other {\n int ApplyAll() { return 2; }\n}\n"),
    "java": ("interface Rule { int applyAll(); }\n", "class Half implements Rule {\n @Override public int applyAll() { return 1; }\n}\nclass Other {\n int applyAll() { return 2; }\n}\n"),
    "kt": ("interface Rule { fun applyAll(): Int }\n", "class Half : Rule {\n override fun applyAll(): Int = 1\n}\nclass Other {\n fun applyAll(): Int = 2\n}\n"),
    "swift": ("protocol Rule { func applyAll() -> Int }\n", "class Half: Rule {\n func applyAll() -> Int { return 1 }\n}\nclass Other {\n func applyAll() -> Int { return 2 }\n}\n"),
    "ts": ("export interface Rule { applyAll(): number; }\n", "class Half implements Rule {\n applyAll() { return 1; }\n}\nclass Other {\n applyAll() { return 2; }\n}\n"),
    "js": ("export class Rule { applyAll() {} }\n", "class Half extends Rule {\n applyAll() { return 1; }\n}\nclass Other {\n applyAll() { return 2; }\n}\n"),
    "php": ("<?php interface Rule { function applyAll(); }\n", "<?php class Half implements Rule {\n function applyAll() { return 1; }\n}\nclass Other {\n function applyAll() { return 2; }\n}\n"),
    "scala": ("trait Rule { def applyAll(): Int }\n", "class Half extends Rule {\n def applyAll(): Int = 1\n}\nclass Other {\n def applyAll(): Int = 2\n}\n"),
    "cpp": ("struct Rule { virtual int applyAll() = 0; };\n", "struct Half : public Rule {\n int applyAll() override { return 1; }\n};\nstruct Other {\n int applyAll() { return 2; }\n};\n"),
    "py": ("class Rule:\n    def applyAll(self): pass\n", "class Half(Rule):\n    def applyAll(self): return 1\n\nclass Other:\n    def applyAll(self): return 2\n"),
    "rb": ("class Rule\n  def applyAll; end\nend\n", "class Half < Rule\n  def applyAll; 1; end\nend\nclass Other\n  def applyAll; 2; end\nend\n"),
    "rs": ("pub trait Rule { fn applyAll(&self) -> i32; }\n", "impl Rule for Half {\n    fn applyAll(&self) -> i32 { 1 }\n}\nimpl Other {\n    fn applyAll(&self) -> i32 { 2 }\n}\n")}


@pytest.mark.parametrize("ending", sorted(HEIRS))
def test_the_class_that_extends_the_changed_one_is_named_and_another_is_not(tmp_path, ending):
    rule, users = HEIRS[ending]
    word = "ApplyAll" if ending == "cs" else "applyAll"
    at = Project(tmp_path, {f"rule.{ending}": rule, f"users.{ending}": users})
    assert f"users.{ending}:2" in at.edit(**{f"rule_dot_{ending}": rule.replace(word, "runAll")})
    assert at.places(MAY) == [(f"users.{ending}", 2)] and at.places(NAMES) == []


def test_a_name_that_goes_in_two_classes_is_said_once(tmp_path):
    rule, half = "export interface Rule { applyAll(): number; }\n", "class Half implements Rule { applyAll() { return 1; } }\n"
    at = Project(tmp_path, {"rule.ts": rule, "half.ts": half, "use.ts": "function f(x: any) { return x.applyAll(); }\n"})
    at.edit(rule_dot_ts=rule.replace("applyAll", "run"))
    assert at.edit(half_dot_ts=half.replace("applyAll", "run")).count("use.ts:1") == 1
    assert at.edit(use_dot_ts="function f(x: any) { return x.run(); }\n") == "[left behind] `applyAll`: none left."


@pytest.mark.parametrize("files,edit", [
    # a word that many things use, in a file that never names the class
    ({"a.py": "class Web:\n    def search(self): pass\n", "b.py": "import re\nre.search('a', 'b')\n"}, {"a_dot_py": "class Web:\n    pass\n"}),
    # the file passes the name on
    ({"a.py": "def pay_now(): pass\n", "b.py": "from a import pay_now\npay_now()\n"}, {"c_dot_py": "def pay_now(): pass\n", "a_dot_py": "from c import pay_now\n"}),
    # a file with a function of its own, and one of another module
    ({"a.py": "def _git(): pass\n", "b.py": "# a\nimport a\ndef _git(): pass\n_git()\n", "c.py": "import a, tools\ntools._git()\n"}, {"a_dot_py": "x = 1\n"}),
    # a function inside a function
    ({"a.py": "def outer():\n    def send_it(): pass\n    send_it()\n", "b.py": "import a\nsend_it()\n"}, {"a_dot_py": "def outer():\n    pass\n"}),
    # a parameter, a comment, prose
    ({"a.py": "def backend_label(): pass\n", "b.py": "def f(backend_label: str): return 1\n# backend_label\n", "c.md": "backend_label\n"}, {"a_dot_py": "x = 1\n"}),
    # one of two versions, a renamed class with its method, a text that cannot be read any more
    ({"a.cs": "class A { void Go(int x) { } void Go(string x) { } }\n", "b.cs": "class B { void F(A a) { a.Go(1); } }\n"}, {"a_dot_cs": "class A { void Go(int x) { } }\n"}),
    ({"a.py": "class Cart:\n    def total(self): pass\n", "b.py": "# Cart\nx.total()\n"}, {"a_dot_py": "class Basket:\n    def total(self): pass\n"}),
    ({"a.py": "def pay_now(): pass\n", "b.py": "from a import pay_now\n"}, {"a_dot_py": "def pay_no(((\n"}),
    ({"a.txt": "pay_now\n", "b.py": "pay_now()\n"}, {"a_dot_txt": "x\n"})])
def test_nothing_is_said_when_nothing_that_was_removed_is_meant(tmp_path, files, edit):
    at = Project(tmp_path, files)
    said = at.edit(**edit)
    assert said == "" or "nothing in the project uses it" in said or "No place was found that means it" in said
    assert at.places(NAMES) == at.places(MAY) == []


def test_places_outside_of_the_scope_are_only_counted(tmp_path):
    files = {"src/a.py": "class Cart:\n    def total(self): pass\n", "src/b.py": "from a import Cart\nCart.total\n", "private/c.py": "from a import Cart\nCart.total\n"}
    at = Project(tmp_path, files, allowed=lambda path: path.startswith("src/"))
    said = at.edit(src__a_dot_py="class Cart:\n    pass\n")
    assert "src/b.py:2; 1 more outside of this session's scope." in said and "private" not in said
    assert at.places(NAMES) == [("src/b.py", 2)]


def test_the_time_is_kept_and_a_look_that_was_cut_says_so(tmp_path, monkeypatch):
    files = {"a.py": "class Cart:\n    def total(self): pass\n", **{f"b{i}.py": "from a import Cart\nCart.total\n" for i in range(9)}}
    at = Project(tmp_path, files)
    looked = []
    real = left_behind.uses.find
    monkeypatch.setattr(left_behind.uses, "find", lambda *a, **k: looked.append(1) or real(*a, **k))
    said = at.edit(stopped=lambda: len(looked) > 6, a_dot_py="class Cart:\n    pass\n")
    assert "Not every file was looked at." in said and len(looked) < 20


def test_many_places_are_shown_in_short(tmp_path):
    at = Project(tmp_path, {"a.py": "class Cart:\n    def total(self): pass\n", "b.py": "from a import Cart\n" + "Cart.total\n" * 20})
    assert "b.py:2,3,4,5,6,7,8,9,10,11,12,13 and 8 more" in at.edit(a_dot_py="class Cart:\n    pass\n")


def test_localms_own_files_are_not_named(tmp_path, monkeypatch):
    at = Project(tmp_path, {"a.py": "class Cart:\n    def total(self): pass\n", "own.py": "from a import Cart\nCart.total\n", "b.py": "from a import Cart\nCart.total\n"})
    real = left_behind.data_guard.protected_file
    monkeypatch.setattr(left_behind.data_guard, "protected_file", lambda file, **k: "own" if file.name == "own.py" else real(file, **k))
    said = at.edit(a_dot_py="class Cart:\n    pass\n")
    assert "b.py:2" in said and "own.py" not in said


GONE = "def gone():\n    return 1\n\n\n"


def test_an_import_and_a_use_in_the_file_itself_are_named(tmp_path):
    at = Project(tmp_path, {"pkg/git.py": "WORKTREE_SUBDIR = 'wt'\n\n\ndef path():\n    return WORKTREE_SUBDIR\n",
                            "pkg/parallel.py": "from pkg.git import WORKTREE_SUBDIR\n\nprint(WORKTREE_SUBDIR)\n", "pkg/other.py": "X = 1\n"})
    said = at.edit(pkg__git_dot_py="PRIVATE_PATHS = ('a',)\n\n\ndef path():\n    return WORKTREE_SUBDIR\n")
    assert "`WORKTREE_SUBDIR` is no longer declared in pkg/git.py" in said and "other.py" not in said
    assert at.places(NAMES) == [("pkg/git.py", 5), ("pkg/parallel.py", 1), ("pkg/parallel.py", 3)] and at.places(MAY) == []


def test_every_way_to_reach_a_python_module_counts(tmp_path):
    ways = {"a.py": "import pkg.m\npkg.m.gone()\n", "b.py": "import pkg.m as mod\nmod.gone()\n", "c.py": "from pkg import m\nm.gone()\n",
            "d.py": "from pkg.m import *\ngone()\n", "g.py": "from pkg import m as mm\nmm.gone()\n"}
    at = Project(tmp_path, {"pkg/__init__.py": "", "pkg/m.py": GONE + "K = 1\n", "pkg/e.py": "from .m import gone\n",
                            "h.py": "from pkg.m import (\n    K,\n    gone,\n)\n", "f.py": "import pkg.m\nprint(pkg.m.K)\n", **ways})
    at.edit(pkg__m_dot_py="K = 1\n")
    assert sorted(at.places(NAMES) + at.places(MAY)) == [*((name, 2) for name in sorted(ways)), ("h.py", 3), ("pkg/e.py", 1)]


@pytest.mark.parametrize("path,before,after", [
    ("m.py", GONE + "def kept():\n    return 2\n", "def kept():\n    return 2\n"), ("m.js", "function gone() {}\nlet k = 1;\n", "let k = 1;\n"),
    ("m.cs", "class A { void gone() { } void Kept() { } }\n", "class A { void Kept() { } }\n"), ("m.go", "package m\nfunc gone() {}\nfunc kept() {}\n", "package m\nfunc kept() {}\n")])
def test_a_removal_that_nothing_uses_is_said_in_every_language(tmp_path, path, before, after):
    at = Project(tmp_path, {path: before, "other.py": "x = 1\n"})
    assert at.edit(**{path.replace(".", "_dot_"): after}) == f"[left behind] `gone` is no longer in {path}; nothing in the project uses it."


def test_nothing_uses_it_is_not_said_alone_when_a_file_has_the_word(tmp_path):
    at = Project(tmp_path, {"m.py": "def path():\n    return 1\n\n\nX = 2\n", "q.py": "import os\n# path is gone\nS = 'from m import path'\nos.path.join('a')\n",
                            "r.py": "import m\ngetattr(m, 'path')\n"})
    said = at.edit(m_dot_py="X = 2\n")
    assert said == "[left behind] `path` is no longer in m.py. No place was found that means it, but 2 more file(s) have the word: q.py, r.py."


@pytest.mark.parametrize("path,before,after", [
    ("m.py", "ALPHA = 1\nBETA = 2\n", "BETA = 2\nALPHA = 1\n"), ("m.py", GONE, "if True:\n    def gone():\n        return 1\n"),
    ("test_x.py", "def test_one():\n    assert True\n\n\ndef helper():\n    return 1\n", "def helper():\n    return 1\n")], ids=["moved in its file", "in an if", "a test"])
def test_what_is_no_removal_is_not_said(tmp_path, path, before, after):
    at = Project(tmp_path, {path: before})
    assert at.edit(**{path.replace(".", "_dot_"): after}) == ""


def test_a_look_that_was_cut_and_found_nothing_says_so(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import references
    at = Project(tmp_path, {"m.py": GONE + "K = 1\n", "u.py": "X = 1\n"})
    over, real = [], references._files
    monkeypatch.setattr(references, "_files", lambda *a: over.append(1) or real(*a[:3], lambda: False))
    assert at.edit(stopped=lambda: bool(over), m_dot_py="K = 1\n") == (
        "[left behind] `gone` is no longer in m.py. Not every file was looked at, so it may still be used.")


def test_of_a_very_short_name_only_the_removal_is_said(tmp_path):
    at = Project(tmp_path, {"m.py": "def g():\n    return 2\n\n\nKEPT = 1\n", "u.py": "from m import g\ng()\n"})
    assert at.edit(m_dot_py="KEPT = 1\n") == "[left behind] `g` is no longer in m.py."
    assert at.places(NAMES) == at.places(MAY) == []


JAVA = "class Cart {\n  private int total;\n  Cart(int total) { this.total = total; }\n  int get() { return this.total; }\n}\n"
PYTHON = "class Cart(Base):\n    def total(self): pass\n    def twice(self): return self.total()\n"
HEADER = "#pragma once\nclass Cart {\npublic:\n  int total() { return 1; }\n};\n"


@pytest.mark.parametrize("files,edit", [
    ({"Cart.java": JAVA}, {"Cart_dot_java": JAVA.replace("private int total", "private int sum").replace("this.total", "this.sum")}),
    ({"cart.py": "class Cart:\n    def total(self): pass\n    def add(self, total): return dict(total=total)\n"},
     {"cart_dot_py": "class Cart:\n    def subtotal(self): pass\n    def add(self, total): return dict(total=total)\n"}),
    ({"m.py": "def total(): pass\ndef make(**k): pass\nmake(total=1)\n"}, {"m_dot_py": "def whole(): pass\ndef make(**k): pass\nmake(total=1)\n"}),
    ({"api.ts": "export function userName() {}\n", "form.ts": "const row = { userName: 'Ann' };\nshow(row.userName);\n"}, {"api_dot_ts": "export function shownName() {}\n"}),
    ({"cart.ts": "class Cart {\n  total = 1;\n}\n", "u.ts": "new Cart().total;\n"}, {"cart_dot_ts": "class Cart {\n  constructor(public total: number) {}\n}\n"}),
    ({"cart.js": "class Cart {\n  total = 1;\n}\n", "u.js": "new Cart().total;\n"}, {"cart_dot_js": "class Cart {\n  constructor() { this.total = 1; }\n}\n"}),
    ({"cart.py": PYTHON, "base.py": "class Base:\n    def total(self): pass\n", "u.py": "from cart import Cart\nCart().total()\n"},
     {"cart_dot_py": "class Cart(Base):\n    def twice(self): return self.total()\n"}),
    ({"utils.py": "def slug(): pass\nK = 1\n", "lib/string_utils.py": "", "page.py": "from lib.string_utils import slug\nslug()\n"}, {"utils_dot_py": "K = 1\n"}),
    ({"db/utils.py": "def slug(): pass\nK = 1\n", "utils.py": "def slug(): pass\n", "page.py": "from utils import slug\nslug()\n"}, {"db__utils_dot_py": "K = 1\n"}),
    ({"a.py": "def slug(): pass\nK = 1\n", "old/a.py": "def slug(): pass\n", "page.py": "from old.a import slug\nslug()\n"}, {"a_dot_py": "K = 1\n"}),
    ({"utils.js": "export function price() {}\n", "page.js": "import { price } from './utils.js';\nprice();\n"},
     {"price_dot_js": "export function price() {}\n", "utils_dot_js": "export { price } from './price.js';\n"}),
    ({"m.py": "MARK = 1\n", "u.py": "import m\nfrom m import MARK\nm.MARK\n"},
     {"new_dot_py": "MARK = 1\n", "m_dot_py": "from new import (  # noqa: F401  (handed on)\n    MARK)\n"}),
    ({"m.ts": "export const MARK = 1;\n", "u.ts": "import { MARK } from './m';\n"},
     {"new_dot_ts": "export const MARK = 1;\n", "m_dot_ts": "export {\n  MARK, // handed on\n} from './new';\n"}),
    ({"cart.py": "class Cart:\n    @property\n    def total(self): return 1\n", "u.py": "from cart import Cart\nCart().total\n"},
     {"cart_dot_py": "class Cart:\n    def __init__(self): self.total = 1\n"}),
    ({"cart.rb": "class Cart\n  def total; 1; end\n  def sum; 1; end\nend\n", "u.rb": "Cart.new.total\n"},
     {"cart_dot_rb": "class Cart\n  def sum; 1; end\n  alias_method :total, :sum\nend\n"}),
    ({"a.js": "export function tax() {}\n", "b.js": "import * as a from './a';\na.tax(1);\n"}, {"a_dot_js": "export const { tax } = make();\n"}),
], ids=["a parameter with the name", "the name of an argument", "the name of an argument outside of a function", "a key of an object", "a parameter that is a field now", "a field set in the constructor now", "the class above has it", "the end of another module's name", "a shorter module",
        "a longer module", "handed on from the old place", "handed on, with a comment", "handed on in TypeScript, with a comment", "an attribute now", "an alias now", "taken out of an object now"])
def test_a_place_that_is_right_is_never_named(tmp_path, files, edit):
    at = Project(tmp_path, files)
    said = at.edit(**edit)
    assert at.places(NAMES) == at.places(MAY) == [] and "named at" not in said and "meant at" not in said


def test_a_text_that_spells_out_the_old_place_is_named_after_a_move(tmp_path):
    at = Project(tmp_path, {"m.py": "MARK = 1\nK = 2\n", "u.py": "import m\nS = 'drop it from m.MARK'\nT = 'MARK'\n"})
    at.edit(new_dot_py="MARK = 1\n", m_dot_py="K = 2\n")
    assert at.places(NAMES) == [("u.py", 2)] and at.places(MAY) == []


@pytest.mark.parametrize("path,before,use", [
    ("api.ts", "export interface User {\n  userName: string;\n  k: number;\n}\n", "import { User } from './api';\nfunction f(u: User) { show(u.userName); }\n"),
    ("api.tsx", "export class User {\n  userName = 'x';\n  k = 1;\n}\n", "import { User } from './api';\nshow(new User().userName);\n"),
    ("api.js", "export class User {\n  userName = 'x';\n  k = 1;\n}\n", "import { User } from './api.js';\nshow(new User().userName);\n"),
    ("api.ts", "export enum User {\n  userName,\n  k = 1,\n}\n", "import { User } from './api';\nshow(User.userName);\n")])
def test_a_field_of_an_interface_a_class_or_an_enum_is_followed(tmp_path, path, before, use):
    at = Project(tmp_path, {path: before, "u" + path[3:]: use})
    assert "`userName` is no longer declared" in at.edit(**{path: before.replace("userName", "shownName")})
    assert at.places(NAMES) + at.places(MAY) == [("u" + path[3:], 2)]


def test_a_module_that_became_a_package_leaves_its_imports_right(tmp_path):
    at = Project(tmp_path, {"utils.py": "def price(): pass\n", "u.py": "from utils import price\nprice()\n"})
    at.edit(**{"utils/__init__.py": "from .price import price\n", "utils/price.py": "def price(): pass\n"})
    assert at.edit(utils_dot_py="") == "" and at.places(NAMES) == []


def test_a_method_that_every_object_has_is_only_said_to_be_gone(tmp_path):
    at = Project(tmp_path, {"A.java": "class A {\n  public String toString() { return \"\"; }\n  int k;\n}\n", "B.java": "class B { String s(A a) { return a.toString(); } }\n"})
    assert at.edit(A_dot_java="class A {\n  int k;\n}\n") == "[left behind] `toString` is no longer in A.java." and at.places(MAY) == []


@pytest.mark.parametrize("ending", ["h", "hpp"])
def test_a_class_in_a_header_is_read_as_cpp(tmp_path, ending):
    at = Project(tmp_path, {f"a.{ending}": HEADER, "m.cpp": "int main() { Cart cart; return cart.total(); }\n"})
    assert "`total` is no longer declared" in at.edit(**{f"a_dot_{ending}": HEADER.replace("total", "sum")}) and at.places(NAMES) == [("m.cpp", 1)]


def test_a_call_is_kept_when_only_the_class_was_corrected(tmp_path):
    at = Project(tmp_path, {"Rules.cs": RULES, "Cart.cs": CART})
    assert "`Apply` is no longer declared" in at.edit(Rules_dot_cs=RULES.replace("Apply", "Discount"))
    assert "`PriceRules` is no longer declared" in at.edit(Rules_dot_cs=RULES.replace("PriceRules", "Pricing").replace("Apply", "Discount"))
    assert "`PriceRules`: none left." in at.edit(Cart_dot_cs=CART.replace("PriceRules", "Pricing"))
    assert at.places(NAMES) + at.places(MAY) == [("Cart.cs", 4)]


def test_a_name_that_went_with_a_broken_edit_is_said_after_the_repair(tmp_path):
    at = Project(tmp_path, {"a.py": "def apply_tax(): pass\n", "b.py": "from a import apply_tax\n"})
    assert at.edit(a_dot_py="def reduce_tax(:\n    pass\n") == ""
    assert "`apply_tax` is no longer declared in a.py" in at.edit(a_dot_py="def reduce_tax(): pass\n") and at.places(NAMES) == [("b.py", 1)]


def test_the_place_of_a_line_that_moved_is_the_new_one(tmp_path):
    at = Project(tmp_path, {"cart.py": "class Cart:\n    def total(self): pass\n", "u.py": "from cart import Cart\nCart.total\n"})
    at.edit(cart_dot_py="class Cart:\n    def sum(self): pass\n")
    assert at.edit(u_dot_py="import os\nimport re\nfrom cart import Cart\nCart.total\n") == "" and at.places(NAMES) == [("u.py", 4)]
    (tmp_path / "u.py").write_text("x = 1\nfrom cart import Cart\nCart.total\n", encoding="utf-8")
    assert at.places(NAMES) == [("u.py", 3)]
    (tmp_path / "u.py").write_text("from cart import Cart\nmyCart.total\n", encoding="utf-8")
    assert at.places(NAMES) == []


def test_a_name_put_back_by_other_means_is_no_longer_gone(tmp_path):
    old = "class Cart:\n    def total(self): pass\n"
    at = Project(tmp_path, {"cart.py": old, "u.py": "from cart import Cart\nCart.total\n"})
    at.edit(cart_dot_py=old.replace("total", "sum"))
    assert at.places(NAMES) == [("u.py", 2)]
    (tmp_path / "cart.py").write_text(old, encoding="utf-8")
    assert at.places(NAMES) == []


def test_a_file_that_cannot_be_read_any_more_breaks_nothing(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import references
    at = Project(tmp_path, {"cart.py": "class Cart:\n    def total(self): pass\n", "u.py": "from cart import Cart\nCart.total\n"})
    at.edit(cart_dot_py="class Cart:\n    def sum(self): pass\n")

    def refuse(*_args):
        raise PermissionError("in use")
    monkeypatch.setattr(references, "_text_of", refuse)
    assert at.places(NAMES) == []


@pytest.mark.parametrize("text", ["cart = Cart(total)\nX = '" + "a1" * 1_100_000 + "'\n"])
def test_a_file_too_large_to_be_read_is_said(tmp_path, text):
    at = Project(tmp_path, {"m.py": GONE + "K = 1\n", "big.py": text + "gone()\n"})
    assert "Not every file was looked at" in at.edit(m_dot_py="K = 1\n")


def test_a_list_of_files_that_was_cut_is_said(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import references
    monkeypatch.setattr(references, "_MAX_FILES", 2)
    at = Project(tmp_path, {"a.py": GONE + "K = 1\n", **{f"u{i}.py": "X = 1\n" for i in range(5)}})
    assert at.edit(a_dot_py="K = 1\n") == "[left behind] `gone` is no longer in a.py. Not every file was looked at, so it may still be used."


def test_a_long_run_of_letters_takes_no_time(tmp_path):
    at = Project(tmp_path, {"cart.py": "class Cart:\n    def total(self): pass\n",
                            "u.py": "from cart import Cart\nCart.total\nX = '" + "a1" * 200_000 + "'\n"})
    assert "u.py:2" in at.edit(cart_dot_py="class Cart:\n    def sum(self): pass\n")


def test_of_many_names_a_few_are_spoken_of(tmp_path):
    defs = "".join(f"def old_{i}(): pass\n" for i in range(100))
    at = Project(tmp_path, {"lib.py": defs, "u.py": "import lib\n" + "".join(f"lib.old_{i}()\n" for i in range(100))})
    said = at.edit(lib_dot_py=defs.replace("old_", "new_"))
    assert said.count("is no longer") == 8 and "92 more names went or changed" in said and len(said) < 2500


def test_a_name_with_other_letters_and_a_file_without_letters(tmp_path):
    at = Project(tmp_path, {"b.py": "class Bericht:\n    def \u00dcbersicht(self): pass\n", "u.py": "from b import Bericht\nBericht.\u00dcbersicht\n",
                            "_.js": "export function row() {}\n", "v.js": "import { row } from './_';\n"})
    at.edit(**{"b.py": "class Bericht:\n    def Liste(self): pass\n", "_.js": "export function line() {}\n"})
    assert at.places(NAMES) == [("u.py", 2), ("v.js", 1)]


PYCART = {"cart.py": "class Cart:\n    def add_item(self, x): pass\n    k = 1\n"}
LESS = "class Cart:\n    k = 1\n"
JCART = "class Cart {\n  int k;\n  void addItem(int x) { }\n}\n"
GO = "package shop\ntype Cart struct { k int }\nfunc (c *Cart) TotalPrice() int { return 1 }\n"


@pytest.mark.parametrize("files,edit,names,may", [
    # what a file proves
    ({**PYCART, "u.py": "from cart import Cart\nc = Cart()\nc.add_item(1)\n"}, {"cart.py": LESS}, [("u.py", 3)], []),
    ({"Cart.java": JCART, "U.java": "class U { void f(Cart basket) { basket.addItem(1); } }\n"}, {"Cart.java": "class Cart {\n  int k;\n}\n"}, [("U.java", 1)], []),
    ({"cart.go": GO, "u.go": "package shop\nfunc f(c *Cart) int {\n  return c.TotalPrice()\n}\n"}, {"cart.go": GO.split("func")[0]}, [("u.go", 3)], []),
    ({"c.cs": "class Cat {\n  public void Speak() { }\n}\nclass Dog {\n  public void Speak() { }\n}\n", "u.cs": "class U { void F(Cat c, Dog d) {\n  c.Speak();\n  d.Speak();\n } }\n"},
     {"c.cs": "class Cat {\n  public void Meow() { }\n}\nclass Dog {\n  public void Speak() { }\n}\n"}, [("u.cs", 2)], []),
    # a variable that is only spelled like the class
    ({**PYCART, "t.py": "class FakeCart:\n    def add_item(self, x): pass\n\ncart = FakeCart()\ncart.add_item(1)\n"}, {"cart.py": LESS}, [], []),
    ({**PYCART, "u.py": "def f(cart):\n    cart.add_item(1)\n"}, {"cart.py": LESS}, [], [("u.py", 2)]),
    ({"cart.h": "struct cart { int item_count; int k; };\n", "m.c": "struct basket { int item_count; };\nint f(struct basket *cart) { return cart->item_count; }\n"},
     {"cart.h": "struct cart { int k; };\n"}, [], []),
    ({**PYCART, "u.py": "from cart import Cart\ndef f(cart: Cart):\n    cart.add_item(1)\ndef g(cart):\n    cart.add_item(2)\n"}, {"cart.py": LESS}, [], [("u.py", 3), ("u.py", 5)]),
    ({"c.hpp": "class Cart {\npublic:\n  void addItem();\n  int k;\n};\n", "u.cpp": "void f(other::Cart cart) { cart.addItem(); }\n"}, {"c.hpp": "class Cart {\npublic:\n  int k;\n};\n"}, [], [("u.cpp", 1)]),
    ({**PYCART, "b/cart.py": "class Cart(Base):\n    def f(self): self.add_item(1)\n"}, {"cart.py": LESS}, [], [("b/cart.py", 2)]),
    ({**PYCART, "b/cart.py": "class Cart:\n    def add_item(self): pass\n", "u.py": "from cart import Cart\nCart().add_item(1)\n"}, {"cart.py": LESS}, [], [("u.py", 2)]),
    # the class gets it from elsewhere now
    ({**PYCART, "u.py": "from cart import Cart\nCart().add_item(1)\n"}, {"base.py": "class Base:\n    def add_item(self, x): pass\n", "cart.py": "from base import Base\nclass Cart(Base):\n    k = 1\n"}, [], []),
    ({"cart.rb": "class Cart\n  def total_price; 1; end\n  def k; 1; end\nend\n", "u.rb": "Cart.new.total_price\n"},
     {"priced.rb": "module Priced\n  def total_price; 1; end\nend\n", "cart.rb": "class Cart\n  include Priced\n  def k; 1; end\nend\n"}, [], []),
    ({"cart.kt": "class Cart {\n  fun totalPrice(): Int = 1\n  fun k(): Int = 1\n}\n", "u.kt": "fun f(cart: Cart) = cart.totalPrice()\n"},
     {"ext.kt": "fun Cart.totalPrice(): Int = 1\n", "cart.kt": "class Cart {\n  fun k(): Int = 1\n}\n"}, [], [("u.kt", 1)]),
    # the file still gives the name
    ({"api.js": "export function fetchUser() {}\n", "u.js": "import { fetchUser } from './api';\nfetchUser();\n"},
     {"api.js": "function fetchById() {}\nexport { fetchById as fetchUser };\n"}, [], []),
    ({"Card.jsx": "export default function UserCard() { return 1; }\n", "u.jsx": "import UserCard from './Card';\nconst a = <UserCard />;\n"},
     {"Card.jsx": "export default function CardView() { return 1; }\n"}, [], []),
    ({"cart.rs": "pub struct Cart;\nimpl Cart { pub fn total_price(&self) {} }\n", "u.rs": "fn f(cart: &Cart) { cart.total_price(); }\n"},
     {"cart.rs": "pub struct Cart;\nmake_getter!(Cart, total_price);\n"}, [], [("u.rs", 1)]),
    ({"cart.py": PYCART["cart.py"], "u.py": "from cart import Cart\nCart().add_item(1)\n"}, {"cart.py": LESS + "    def __getattr__(self, name): pass\n"}, [], [("u.py", 2)]),
    # self.x is not the function x, a closure over a parameter, a lambda, a pattern
    ({"u.py": "def load_it(): pass\n", "a.py": "from u import load_it\nclass App:\n    def load_it(self): return load_it()\n    def run(self): return self.load_it()\n"},
     {"u.py": "x = 1\n"}, [("a.py", 1)], [("a.py", 3)]),
    ({"u.py": "def load_it(): pass\n", "a.py": "from u import load_it\ndef f(load_it):\n    def g(): return load_it()\n    return g\n"}, {"u.py": "x = 1\n"}, [("a.py", 1)], []),
    ({"C.cs": "class C {\n  int itemCount;\n  int k;\n  void F(object o) { G(itemCount => itemCount); if (o is int itemCount) { } H(out var itemCount); }\n}\n"},
     {"C.cs": "class C {\n  int k;\n  void F(object o) { G(itemCount => itemCount); if (o is int itemCount) { } H(out var itemCount); }\n}\n"}, [], []),
    ({"u.ts": "export function formatDate() {}\n", "a.tsx": "import { formatDate } from './u';\ninterface P { formatDate: string }\nconst x = <Row formatDate={1} />;\n"}, {"u.ts": "let k = 1;\n"}, [("a.tsx", 1)], []),
    # an import or a text that means another file
    ({"core/logging.py": "def getLogger(): pass\n", "a.py": "import logging\nlogging.getLogger(1)\n"}, {"core/logging.py": "x = 1\n"}, [], []),
    ({"a/utils.py": "def load_it(): pass\n", "b/conf.py": "def load_it(): pass\n", "m.py": "from a.utils import *\nfrom b.conf import load_it\nload_it()\n"}, {"a/utils.py": "x = 1\n"}, [], []),
    ({"a/utils.py": "def load_it(): pass\n", "b/utils.py": "def load_it(): pass\n", "t.py": "S = 'b.utils.load_it'\nT = 'a.utils.load_it'\n"}, {"a/utils.py": "x = 1\n"}, [("t.py", 2)], []),
    ({"a/Utils.java": "package a;\nclass Utils { static int loadIt() { return 1; } int k; }\n", "M.java": "import b.Utils;\nclass M { int x = Utils.loadIt(); }\n"},
     {"a/Utils.java": "package a;\nclass Utils { int k; }\n"}, [], []),
    # where the class is made with the name
    ({"cart.go": "package shop\ntype Cart struct { ItemCount int; K int }\n", "u.go": "package shop\nvar c = Cart{ItemCount: 3}\n"}, {"cart.go": "package shop\ntype Cart struct { K int }\n"}, [], [("u.go", 2)]),
    ({"r.js": "function applyIt() {}\n", "p.js": "applyIt();\n"}, {"r.js": "function useIt() {}\n"}, [], [("p.js", 1)]),
], ids=["a variable made from the class", "a parameter with the class", "a method in Go", "two classes with the name", "a fake for a test", "a parameter without a class", "a struct with the name", "typed in one function only", "a class of another namespace", "a class with the name that has a base", "a second class that has it",
        "a new base", "a module taken in", "an extension", "exported under the old name", "a default export", "a macro", "any name through __getattr__", "a method that is called like the function",
        "a closure", "a lambda and a pattern", "an attribute in TSX", "a module of Python itself", "two imports", "the text for another file", "another package", "a literal in Go", "a script of the same page"])
def test_surely_is_only_said_for_what_a_file_proves(tmp_path, files, edit, names, may):
    at = Project(tmp_path, files)
    at.edit(**edit)
    assert (at.places(NAMES), at.places(MAY)) == (names, may)


@pytest.mark.parametrize("path,before,use", [
    ("conftest.py", "def db_conn(): pass\n", "def test_x(db_conn): db_conn.go()\n"), ("Color.java", "enum Color { DARK_RED, BLUE }\n", "class M { void f(Color c) { switch (c) { case DARK_RED: break; } } }\n"),
    ("c.rb", "class C\n  def add_item; 1; end\nend\n", "class D\n  before_action :add_item\nend\n")])
def test_after_a_rename_the_files_with_the_word_are_said_when_no_place_is_sure(tmp_path, path, before, use):
    old = next(name for name in ("db_conn", "DARK_RED", "add_item") if name in before)
    at = Project(tmp_path, {path: before, "u" + path[path.rindex("."):]: use})
    said = at.edit(**{path: before.replace(old, "otherName")})
    assert said == f"[left behind] `{old}` is no longer in {path} (new there: `otherName`). No place was found that means it, but 1 more file(s) have the word: u{path[path.rindex('.'):]}."


def test_a_changelog_is_no_place_to_change(tmp_path):
    at = Project(tmp_path, {**PYCART, "CHANGELOG.md": "- Added `Cart.add_item`\n", "guide.md": "Call `Cart.add_item` first.\n"})
    at.edit(**{"cart.py": LESS})
    assert at.places(NAMES) == [] and at.places(MAY) == [("guide.md", 1)]


def test_many_blank_lines_take_no_time(tmp_path):
    at = Project(tmp_path, {"a.h": "int total(void);\n" + "\n" * 100_000 + "int k;\n", "m.c": "int f(void) { return total(); }\n"})
    began = time.monotonic()
    at.edit(**{"a.h": "\n" * 100_000 + "int k;\n"})
    assert time.monotonic() - began < 30


def test_a_packed_file_takes_no_time(tmp_path):
    at = Project(tmp_path, {"cart.js": "class Cart {\n  addItem() {}\n  k() {}\n}\n", "dist2/p.js": "function a(b){return c(b,1)};" * 20_000 + "cart.addItem();\n"})
    began = time.monotonic()
    at.edit(**{"cart.js": "class Cart {\n  k() {}\n}\n"})
    assert time.monotonic() - began < 30


def test_a_function_that_moved_to_another_package_leaves_its_old_place(tmp_path):
    at = Project(tmp_path, {"config/c.go": "package config\nfunc LoadAll() {}\nfunc K() {}\n", "main.go": "package main\nfunc main() {\n  config.LoadAll()\n}\n"})
    at.edit(**{"config/c.go": "package config\nfunc K() {}\n"})
    assert at.edit(**{"store/s.go": "package store\nfunc LoadAll() {}\n"}) == "" and at.places(NAMES) == [("main.go", 3)]
