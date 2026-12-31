# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every place of a name in a file, sorted: one written text for each grammar, the cases
where the parser says nothing or the wrong thing, and texts made to hold it up."""

from __future__ import annotations

import time

import pytest

from localm.plugins.coder import grammars, languages, uses
from localm.plugins.coder.languages.queries import QUERIES

# Ending -> its lines, each with what the places of ``total`` (``Total`` in .tsx) in it are,
# from left to right: a kind, or the word for another use.
WRITTEN = {
    ".sh": [
        ('', 'rate=2'),
        ('declared', 'function total {'),
        ('', '  echo $((rate * $1))'),
        ('', '}'),
        ('', 'basket() {'),
        ('called', '  total 3'),
        ('', '}'),
        ('comment', '# total of the basket'),
        ('text', 'echo "total"'),
        ('declared', 'total=$(basket)'),
        ('read', 'echo $total'),
    ],
    ".ps1": [
        ('', '$rate = 2'),
        ('declared', 'function total($count) {'),
        ('', '  $rate * $count'),
        ('', '}'),
        ('called', 'Total 3'),
        ('comment', '# total of the cart'),
        ('text', '$x = "total"'),
        ('called', '& total 1'),
        ('called', '$cart.total()'),
    ],
    ".c": [
        ('declared', 'int total(struct cart *c);'),
        ('macro', '#define TWICE(c) (2 * total(c))'),
        ('declared', 'int total(struct cart *c) { return c->sum; }'),
        ('', 'int main(void) {'),
        ('read comment', '  int (*read)(struct cart *) = total;  /* total */'),
        ('text called', '  printf("total %d", total(&cart));'),
        ('read', '  return cart.total;'),
        ('', '}'),
    ],
    ".cpp": [
        ('declared', 'struct Cart { double total() const; };'),
        ('declared', 'double Cart::total() const { return 0; }'),
        ('called', 'template <class T> double half(const T& c) { return c.total() / 2; }'),
        ('called called', 'double other(Cart* c) { return c->template total<int>() + ns::total<int>(3); }'),
        ('read comment', 'auto read = std::mem_fn(&Cart::total);  // total'),
    ],
    ".cs": [
        ('', 'class Rules {'),
        ('declared', '  public T total<T>(T x) => x;'),
        ('called called', '  int A(Rules r) => r.total<int>(1) + r?.total(2) ?? 0;'),
        ('passed_on text', '  string B() => nameof(total) + "total";'),
        ('passed_on comment', '  object C(List<int> l) => l.Select(total);  // total'),
        ('', '}'),
    ],
    ".fs": [
        ('import', 'open Shop.total'),
        ('declared', 'let total x = x'),
        ('called called', 'let half c = total c / total<int> 2'),
        ('read comment', 'let read = [1] |> List.map total  // total'),
        ('called', 'let piped = 1 |> total'),
        ('', 'type Cart() ='),
        ('declared called', '    member this.total() = total 1'),
        ('declared', 'type Bill = { total: int }'),
        ('text', 'let s = "total"'),
    ],
    ".fsi": [
        ('', 'module Shop'),
        ('declared', 'val total : int -> int'),
        ('', 'type Cart ='),
        ('declared comment', '    member total : unit -> int  // total'),
        ('declared', 'type Bill = { total: int }'),
    ],
    ".go": [
        ('', 'package main'),
        ('declared', 'func (c *Cart) total() int { return 0 }'),
        ('declared', 'type Sum interface { total() int }'),
        ('', 'func main() {'),
        ('called', '\tc.total()'),
        ('read comment', '\tf := c.total // total'),
        ('text', '\tfmt.Println("total", f)'),
        ('', '}'),
    ],
    ".java": [
        ('import', 'import static shop.Cart.total;'),
        ('', 'class Cart {'),
        ('declared', '  int total(int x) { return x; }'),
        ('called called', '  int half() { return this.total(1) + Cart.<String>total(2); }'),
        ('read comment', '  Object read = (F) this::total; // total'),
        ('text', '  String s = "total";'),
        ('', '}'),
    ],
    ".js": [
        ('import', 'import { total } from "./cart";'),
        ('called', 'const half = () => total(1) / 2;'),
        ('declared called', 'class Cart { total() { return this.total?.(2); } }'),
        ('declared', 'module.exports.total = function () {};'),
        ('declared', 'class Bill { total = 1; }'),
        ('passed_on comment', 'run(total); // total'),
        ('text read', 'const $total = `total ${total}`;'),
    ],
    ".kt": [
        ('import', 'import shop.total'),
        ('declared', 'fun total(x: Int): Int = x'),
        ('called called', 'class Cart { fun half() = this.total(1) / total<Int>(2) }'),
        ('read comment', 'val read = ::total // total'),
        ('text', 'val s = "total"'),
    ],
    ".php": [
        ('', '<?php'),
        ('import', 'use function Shop\\total;'),
        ('declared', 'function total(int $x) { return $x; }'),
        ('called called called', 'echo $cart->total(1) . Cart::total(2) . \\Shop\\total(3);'),
        ('text comment', "array_map('total', $x); // total"),
        ('read text', "$total = [$cart, 'total'];"),
    ],
    ".py": [
        ('import', 'from cart import total'),
        ('declared', 'def total(x): return x'),
        ('', 'class Cart:'),
        ('declared called called', '    def total(self): return total(1) + self.total(2)'),
        ('passed_on comment', 'read = map(total, x)  # total'),
        ('text', 's = "total"'),
    ],
    ".rb": [
        ('', 'class Cart'),
        ('declared', '  def total(x) = x'),
        ('called called', '  def half; total(1) / self.total(2); end'),
        ('passed_on', '  alias_method :sum, :total'),
        ('declared comment', '  attr_reader :total # total'),
        ('text', '  S = "total"'),
        ('', 'end'),
    ],
    ".rs": [
        ('import', 'use cart::total;'),
        ('declared', 'fn total(x: i32) -> i32 { x }'),
        ('called called', 'impl Cart { fn half(&self) -> i32 { self.total(1) + total::<i32>(2) } }'),
        ('text called read comment', 'fn main() { println!("total {}", total(3)); let f = total; } // total'),
    ],
    ".scala": [
        ('import', 'import cart.total'),
        ('declared', 'object Cart { def total(x: Int): Int = x'),
        ('called called', '  def half = this.total(1) + total[Int](2)'),
        ('read comment', '  val read = total _ // total'),
        ('text', '  val s = "total"'),
        ('', '}'),
    ],
    ".swift": [
        ('declared', 'func total(_ x: Int) -> Int { x }'),
        ('called called', 'class Cart { func half() -> Int { self.total(1) + total(2) } }'),
        ('read comment', 'let read = total // total'),
        ('text', 'let s = "total"'),
    ],
    ".ts": [
        ('import', 'import { total } from "./cart";'),
        ('declared', 'interface Sum { total(x: number): number }'),
        ('declared', 'interface Bill { total: number }'),
        ('declared', 'class Note { private total = 1; }'),
        ('declared', 'enum Kind { total, other = 2 }'),
        ('declared called', 'class Cart { total<T>(x: T) { return this.total<number>(1); } }'),
        ('type read comment', 'const f: typeof total = total; // total'),
        ('text', 'const s = "total";'),
    ],
    ".tsx": [
        ('import', 'import { Total } from "./total";'),
        ('declared', 'function Total(p: Props) { return <b>{p.x}</b>; }'),
        ('called called text read', 'const a = <div><Total x={1} /><Total x={2}>Total</Total></div>;'),
        ('passed_on comment', 'const b = render(Total); // Total'),
    ],
}


def _find(text: str | bytes, ending: str, name: str = "total", seconds: float = 20.0) -> list[uses.Use]:
    data = text.encode("utf-8") if isinstance(text, str) else text
    found, code = uses.find(data, ending, name, lambda: False, seconds)
    assert code
    return found


def _kinds(found: list[uses.Use]) -> list[tuple[int, str]]:
    return [(use.line, use.kind) for use in found]


@pytest.mark.parametrize("ending", sorted(WRITTEN))
def test_every_place_in_a_text_of_each_grammar(ending):
    text = "".join(line + "\n" for _said, line in WRITTEN[ending])
    found = _find(text, ending, "Total" if ending == ".tsx" else "total")
    said = [" ".join(use.word.replace(" ", "_") if use.kind == "other" else use.kind for use in found if use.line == at)
            for at in range(1, len(WRITTEN[ending]) + 1)]
    assert said == [said_there for said_there, _line in WRITTEN[ending]]


def test_every_grammar_has_its_written_text_and_queries_that_load():
    known = languages.grammars()
    assert {known[ending][0] for ending in WRITTEN} == set(languages.grammar_names()) == set(QUERIES)
    for key in QUERIES:
        for which in ("definitions", "values", "calls", "owners", "listed"):
            assert grammars.query(key, which) is not None, (key, which)


def test_where_a_place_stands_and_what_is_before_the_name():
    text = "class Cart {\n  int half() {\n    return this.shop\n      .total(1) + rules?.total(2);\n  }\n  int total(int x) { return x; }\n}\n"
    first, second, declared = _find(text.replace("?.", "."), ".java")
    assert (first.where, second.where, declared.where) == ("Cart.half", "Cart.half", "Cart")
    assert (second.before, second.line_text) == ("rules", ".total(1) + rules.total(2);")


# --- the parser says nothing, or the wrong thing ----------------------------

def test_both_sides_of_a_condition_in_csharp_are_found():
    text = "class A {\n#if NET\n  int x() => total(1);\n#else\n  int x() => total(2);\n#endif\n  int y() => total(3);\n}\n"
    assert _kinds(_find(text, ".cs")) == [(3, "called"), (5, "unread"), (7, "called")]


def test_code_after_an_error_in_kotlin_is_no_text():
    text = "fun a(x: Any) = when (x) {\n  is Int if x > 3 -> total(1)\n  else -> \"a $x\"\n}\n" + "val s = \"x\"\nfun c() = total(3)\n" * 60
    found = _find(text, ".kt")
    assert len(found) == 61 and all(use.kind in ("unread", "called") for use in found[1:])


@pytest.mark.parametrize("text, kinds", [
    ("template <class T>\nT total(const T& x);\n", [(2, "declared")]),
    ("struct Cart : Base {\n  virtual double total() const = 0;\n  auto sum() -> double { return this->total<int>(); }\n};\n",
     [(2, "declared"), (3, "called")]),
    ("int total(struct cart *new);\nstatic int half(struct cart *class) { return total(class) / 2; }\n",
     [(1, "declared"), (2, "called")])])
def test_a_header_is_read_as_c_or_as_cpp_whichever_reads_more(text, kinds):
    assert _kinds(_find(text, ".h")) == kinds


@pytest.mark.parametrize("ending, text, kinds", [
    (".cpp", "void S::set(int v) {\n emit total(v);\n Q_EMIT total(v);\n}\n", [(2, "other"), (3, "other")]),
    (".c", "int total(int a) { return a; }\nvoid f(int a) {\n  BEGIN\n  total(a);\n  END\n}\n", [(1, "declared"), (4, "other")]),
    (".c", "#define total(p, h) for (;;)\nint f() { int n;\n total(p, h) {\n n++; }\n}\n", [(1, "declared"), (3, "other")]),
    (".cpp", "total(Cart, one) { x(); }\n", [(1, "other")]),
    (".cpp", "struct total {\n total() {}\n template <class U> total(U u) {} };\n", [(1, "declared"), (2, "declared"), (3, "declared")]),
    (".cpp", "#ifdef X\nint total(int a);\n#endif\nint total(int a) { return a; }\n", [(2, "declared"), (4, "declared")]),
    (".h", "class S { signals: void total(int v); };\n", [(1, "declared")])])
def test_a_macro_before_a_call_or_a_block_is_no_declaration(ending, text, kinds):
    found = _find(text, ending)
    assert [(use.line, use.kind == "declared") for use in found] == [(line, kind == "declared") for line, kind in kinds]


def test_a_default_export_says_so():
    found = _find("export default function total() {}\n", ".js") + _find("function total() {}\nexport default total;\n", ".ts")
    assert [use.word for use in found] == ["default export", "", "default export"]


# --- lines and names --------------------------------------------------------

@pytest.mark.parametrize("text, line", [
    ("a = 1\n\x0cb = 2\ntotal(1)\n", 3), ("\ufeffa = 1\r\ntotal(1)\r\n", 2),
    (b"s = '\xe4\xf6'\ntotal(1)  # \xff\n", 2), ("a = 1\u2028b = 2\ntotal(1)\n", 2)])
def test_a_line_has_the_number_read_file_gives_it(text, line):
    shown = (text.encode("utf-8") if isinstance(text, str) else text).decode("utf-8", "replace").split("\n")
    assert _kinds(_find(text, ".py")) == [(line, "called")] and "total(1)" in shown[line - 1]


@pytest.mark.parametrize("text, ending, name, lines", [
    ("gr\u00f6\u00dfe = 1\n\u00fcbergr\u00f6\u00dfe = 2\ngr\u00f6\u00dfen = 3\nprint(gr\u00f6\u00dfe)\n", ".py", "gr\u00f6\u00dfe", [1, 4]),
    ("r.save!\nr.save\n", ".rb", "save!", [1]), ("r.empty?\nempty = 1\n", ".rb", "empty?", [1]),
    ("f($a);\nf(a);\nf(a$);\n", ".js", "a", [2]),
    ("<?php\nclass A { private $prices;\nfunction f() { return $this->prices; } }\n", ".php", "prices", [2, 3]),
    ("subtotal(1)\ntotal_of(1)\ntotal(1)\n", ".py", "total", [3]),
    ("$format(1);\nformat(1);\n", ".js", "$format", [1]), ("r.save!\nr.save\nr.save!=1\n", ".rb", "save", [2, 3]),
    ("<?php\n$c->gettotal();\n$c->getTotals();\n", ".php", "getTotal", [2]), ("getTotal(1)\ngettotal(1)\n", ".py", "getTotal", [1]),
    ("total(1)\n\u5408\u8ba1total = 1\ntotal\u6570 = 2\n# \u8c03\u7528total\u51fd\u6570\ns = '\u8c03\u7528total\u51fd\u6570'\n", ".py", "total", [1, 4, 5]),
    ("s = 'a\\ntotal'\ns = 'a\\\\ntotal'\ns = '\\ttotal'\nntotal = 1\n", ".py", "total", [1, 3])])
def test_only_the_whole_name_counts(text, ending, name, lines):
    assert [use.line for use in _find(text, ending, name)] == lines


@pytest.mark.parametrize("text, ending, name, lines", [
    ("SELECT TOTAL(1);\nselect subtotal(1);\n", ".sql", "total", [1]),
    ("say \u201ctotal\u201d\n\u2192total()\n\u8c03\u7528total\u51fd\u6570\ntotal\uc744\n\u00dctotal\ntotalit\u00e4t\ntotal\u0301\n", ".txt", "total", [1, 2, 3, 4]),
    ("B\u1ea3ng\nHi\u1ec3ng\n\u10d0ng\n\u0e01ng\n\u30abng\nng\n", ".txt", "ng", [4, 5, 6]),
    ("\u8c03\u7528\u5408\u8ba1\n\u5408\u8ba1\n", ".md", "\u5408\u8ba1", [1, 2])])
def test_only_the_whole_name_counts_in_a_file_read_as_text(text, ending, name, lines):
    found, code = uses.find(text.encode("utf-8"), ending, name, lambda: False, 5)
    assert not code and [use.line for use in found] == lines


@pytest.mark.parametrize("text, ending, name, places", [
    ("Get-Item -Path .\nRemove-Item x\n", ".ps1", "Item", []),
    ("apt-get install x\ngrand-total() { :; }\n.venv/bin/python run\n", ".sh", "get", []),
    ("apt-get install x\ngrand-total() { :; }\n.venv/bin/python run\n", ".sh", "total", []),
    ("apt-get install x\ngrand-total() { :; }\n.venv/bin/python run\n", ".sh", "venv", [(3, "other")]),
    ("echo $((total-1))\n", ".sh", "total", [(1, "other")]),
    ("Get-Item x\n", ".ps1", "Get", []),
    ("bin/venv/python run\n", ".sh", "venv", [(1, "other")]),
    ("x-dir arg\necho foo-dir\nx-dir() { :; }\n", ".sh", "dir", []),
    ("mv \"$dir-old\" x\na=$dir-new\n", ".sh", "dir", [(1, "other"), (2, "other")]),
    ("echo $((end-start))\n", ".sh", "end", [(1, "other")]),
    ("\"$name-backup\"\n", ".ps1", "name", [(1, "other")]),
    ("$h[$key] = 1\n$obj.Name = 2\n", ".ps1", "key", [(1, "other")]),
    ("$h[$key] = 1\n$obj.Name = 2\n", ".ps1", "Name", [(2, "other")]),
    ("[int]$typed = 1\n", ".ps1", "typed", [(1, "declared")]),
    (".\\Build\\Build.ps1\n", ".ps1", "Build", [(1, "other"), (1, "called")]),
    ("function global:Get-Total { 1 }\nMyModule\\Get-Total\n", ".ps1", "Get-Total", [(1, "declared"), (2, "called")]),
    (".\\bin\\total.ps1\n", ".ps1", "total", [(1, "called")]),
    ("$rate = 1\n$Script:rate = 2\nWrite-Output \"$rate items\"\n", ".ps1", "rate", [(1, "declared"), (2, "declared"), (3, "other")]),
])
def test_only_a_whole_name_of_a_script_counts(text, ending, name, places):
    found, code = uses.find(text.encode("utf-8"), ending, name, lambda: False, 5)
    assert code and _kinds(found) == places


@pytest.mark.parametrize("text, ending", [("get-total\nGet-Totals\n", ".ps1"), ("GET-TOTAL\n", ".psm1")])
def test_a_powershell_name_counts_in_capital_and_small_letters(text, ending):
    found, code = uses.find(text.encode("utf-8"), ending, "Get-Total", lambda: False, 5)
    assert code and [(use.line, use.kind) for use in found] == [(1, "called")]


def test_places_that_do_not_count_never_hide_that_there_are_too_many(monkeypatch):
    monkeypatch.setattr(uses, "MOST", 5)
    data = ("\u8c03total = 1\n" * 6 + "total(1)\n").encode("utf-8")
    with pytest.raises(TimeoutError):
        uses.find(data, ".py", "total", lambda: False, 5)
    assert len(uses.find(data, ".py", "total", lambda: False, 5, as_code=False)[0]) == 6


def test_a_file_without_a_grammar_gives_text():
    found, code = uses.find(b"<li><?= total(1) ?></li>\n", ".phtml", "total", lambda: False, 5)
    assert not code and [(use.kind, use.line_text) for use in found] == [("text", "<li><?= total(1) ?></li>")]


def test_an_attribute_of_csharp_is_found_in_its_short_form():
    found = _find("[Audit]\nclass A { [Audit(1), Other] int x;\n  void f() { var Audit = 1; } }\n[AuditAttribute] class B { }\n", ".cs", "AuditAttribute")
    assert [(use.line, use.word) for use in found] == [(1, "attribute"), (2, "attribute"), (4, "attribute")]


@pytest.mark.parametrize("ending, text, owners", [
    (".go", "package a\nfunc (c *Cart) total() int { return 0 }\nfunc (b *Bill[T]) total() int { return 0 }\n", ["Cart", "Bill"]),
    (".rs", "impl Cart { fn total(&self) {} }\nimpl<T> Sum for Bill<T> { fn total(&self) {} }\n", ["Cart", "Bill"]),
    (".java", "class Out { int total;\nclass In { int total; } }\n", ["Out", "Out.In"]),
    (".py", "class Cart:\n    total = 1\ntotal = 2\n", ["Cart", ""])])
def test_a_declaration_says_what_it_belongs_to(ending, text, owners):
    assert [use.where for use in _find(text, ending) if use.kind == "declared"] == owners


@pytest.mark.parametrize("ending, text, before", [
    (".php", "<?php\n$cart->total();\n", "cart"), (".cpp", "int Cart<T>::total() { return 0; }\n", "Cart"),
    (".kt", "fun f(x: Any) = when (x) { is Cart -> total(); else -> 1 }\n", ""), (".kt", "val a = cart?.total()\n", "cart")])
def test_what_stands_before_the_name(ending, text, before):
    assert [use.before for use in _find(text, ending)] == [before]


def test_a_declaration_without_a_body_and_a_value_are_told_apart():
    found = _find("int total(void);\nint total(void) { return 1; }\n", ".c") + _find("class A { int total; }\n", ".java")
    assert [use.word for use in found] == ["no body", "", "value"]


# --- texts made to hold it up ------------------------------------------------

def test_deeply_nested_brackets_do_not_hold_it_up():
    for ending, text in ((".js", "f(" * 100_000 + "total(1)" + ")" * 100_000),
                         (".c", "int x = " + "(" * 100_000 + "total(1)" + ")" * 100_000 + ";\n")):
        start = time.monotonic()
        try:
            uses.find(text.encode(), ending, "total", lambda: False, 1.0)
        except TimeoutError:
            pass
        assert time.monotonic() - start < 10


@pytest.mark.parametrize("ending, text", [
    (".js", "function a(){" * 20_000 + "total(1)" + "}" * 20_000),
    (".json", "\u00e9" + "total(1);" + ("x" * 50 + ";total(1);") * 15_000)])
def test_the_clock_is_asked_all_the_time(ending, text):
    asked = [time.monotonic()]
    uses.find(text.encode(), ending, "total", lambda: bool(asked.append(time.monotonic())), 60)
    assert len(asked) > 10_000


def test_a_name_declared_in_thousands_of_classes_takes_no_long_time():
    text = "".join(f"class C{n}(Base):\n    def total(self): pass\n" for n in range(6000)) + "x.total()\n"
    start = time.monotonic()
    found = _find(text, ".py")
    assert len(found) == 6001 and found[-1].kind == "called" and found[0].word == "base Base" and time.monotonic() - start < 6


def test_of_too_many_places_one_more_than_the_most_comes_back():
    assert len(_find("total\n" * (uses.MOST + 500), ".py")) == uses.MOST + 1


def test_of_a_very_long_line_only_the_place_is_shown():
    (use,) = _find("var a=1;" * 20_000 + "total(1);" + "var b=2;" * 20_000, ".js")
    assert use.kind == "called" and "total(1);" in use.line_text and len(use.line_text) < 200


@pytest.mark.parametrize("ending", [".java", ".txt"])
def test_a_search_that_has_to_stop_stops(ending):
    asked = []
    with pytest.raises(TimeoutError):
        uses.find(b"total(1);\n" * 2000, ending, "total", lambda: asked.append(1) or len(asked) > 5, 60)
    assert len(asked) < 50
