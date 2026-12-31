"""A prepared file of a project cannot make the coder stand still, and a normal one gives what it always gave.

Each place gets 400,000 characters of start marks without an end, or of the letters its pattern looks for. The comparisons keep the
earlier patterns here as the measure and try both on random mixtures of their own marks."""
from __future__ import annotations

import random
import re
import sys
import threading
import time
from pathlib import Path

import pytest

from localm.plugins.coder import left_behind, marks, own_run, predone_checks, session_tests, testcalls, testresults, testrunners, uses
from localm.plugins.coder.languages import queries

LONG = 400_000


def many(part: str) -> str:
    return (part * (LONG // len(part) + 1))[:LONG]


def quick(call, most: float = 1) -> None:
    """Fails when *call* keeps the processor busy for *most* seconds or longer, in the best of three tries. What
    measures the coverage of a run stands still meanwhile, in every thread: one that it watches makes each call of the process many times slower."""
    took: list[float] = []
    while len(took) < 3 and (not took or took[-1] < 5):
        watching, for_new_threads = sys.gettrace(), threading.gettrace()
        threading.settrace_all_threads(None)
        try:
            began = time.process_time()
            call()
            took.append(time.process_time() - began)
        finally:
            threading.settrace(for_new_threads)
            sys.settrace(watching)
        if took[-1] < most:
            return
    pytest.fail(f"took {min(took):.1f} s")


def _in_file(name: str, call):
    def of(folder, text: str):
        path = folder / name
        path.write_text(text, encoding="utf-8", newline="\n")
        return lambda: call(folder, path)
    return of


def _text(call):
    return lambda folder, text: lambda: call(text)


def _assets(folder, path):
    (folder / "obj").mkdir(exist_ok=True)
    (folder / "obj" / "project.assets.json").write_text("{}", encoding="utf-8")
    return own_run._not_restored(folder)


BARE_XML = _in_file("pom.xml", lambda folder, path: predone_checks._bare(path))
BARE_GRADLE = _in_file("build.gradle", lambda folder, path: predone_checks._bare(path))
POMS = _in_file("pom.xml", lambda folder, path: predone_checks._poms(folder))
MODULE = _in_file("pom.xml", lambda folder, path: predone_checks._module(folder, "maven", "A.java"))
LINTERS = _in_file("pom.xml", lambda folder, path: predone_checks.configured_linters(folder))
PLUGINS = _text(lambda text: re.search(predone_checks._BY_NAME["ktlint"].says["build.gradle"], text, re.MULTILINE))
REPORT = _text(lambda text: predone_checks._writes_a_report(Path("no-such-folder"), predone_checks._BY_NAME["checkstyle"], text))
PROJECT = _in_file("a.csproj", _assets)
DENO = _in_file("deno.json", lambda folder, path: own_run._deno_test(folder))
SETTINGS = _in_file("settings.gradle", lambda folder, path: testrunners.gradle_projects(folder))
CMAKE = _in_file("CMakeLists.txt", lambda folder, path: testrunners._cmake_subdirs(folder, folder))
MAVEN = _in_file("pom.xml", lambda folder, path: testrunners._not_a_module(folder, "maven", "sub"))
TS = _text(lambda text: list(left_behind._imported(text, "a.ts")))
PY = _text(lambda text: list(left_behind._imported(text, "a.py")))
TYPES = _text(lambda text: left_behind._types(text.encode(), "foo", "a.ts"))
MIXED = _text(lambda text: uses._MIXED.findall(text.encode()))
SUITE = _text(testresults._GRADLE_SUITE.search)


def _lines(ending: str, what: str):
    return _text(lambda text: session_tests._matching(text, f"tests/a{ending}", what))


def _gives(key: str):
    pattern = queries.QUERIES[key].gives.replace("@@", "@foo").replace("@", "foo")
    return _text(lambda text: re.search(pattern, text, re.MULTILINE))


@pytest.mark.parametrize("read, part", [
    pytest.param(read, part, id=f"{name.replace(' ', '_')}-{n}") for name, read, parts in (
        ("bare_xml", BARE_XML, ("<!--", "<!--a--")), ("bare_gradle", BARE_GRADLE, ("/*a", '\\"', "'\"", "//")),
        ("poms", POMS, ("<parent>",)), ("module", MODULE, ("<parent>",)),
        ("linters", LINTERS, ("<artifactId>maven-checkstyle-plugin<", "<artifactId>spotless-maven-plugin<", "<reporting>")),
        ("plugins", PLUGINS, ("plugins.", "a.plugins.")), ("report", REPORT, ("a", "a.")),
        ("project", PROJECT, ("<ItemGroup", "<ProjectReference", "<PackageReference", "<Sdk ")),
        ("deno", DENO, ("/*a", '\\"')), ("settings", SETTINGS, ("/*a",)), ("cmake", CMAKE, ("#[=[", "#[[")),
        ("maven", MAVEN, ("<module> ", "<module>" + " " * 3000)),
        ("ts", TS, ("import type ", "import ", "import " + " " * 3000, "const {", "const import ", "import a\n", "const {}")),
        ("py", PY, ("from a import (#\n", "from a import (")),
        ("types", TYPES, ("Foo ", "Foo" + " " * 3000, "(foo,", ",foo", "def ", "for ")), ("mixed", MIXED, ("include A" + " " * 3000,)),
        ("suite", SUITE, ("<testsuite ",)),
        ("cpp", _lines(".cpp", "asserts"), ("assert",)), ("rust", _lines(".rs", "asserts"), ("assert",)),
        ("rust off", _lines(".rs", "switches_off"), ("#[cfg_attr(",)), ("java off", _lines(".java", "switches_off"), ("@a(",)),
        ("cs off", _lines(".cs", "switches_off"), ("[",)), ("js off", _lines(".js", "switches_off"), ("it(",)),
        ("cs gives", _gives("csharp"), ("class a(", "class a(foo ", "class b " * 60 + "class a(", "class b x(foo ", "class a" + "a" * 190 + "(" + "foo " * 400)),
        ("js gives", _gives("javascript"), ("const {foo,foo,foo,foo,", "module.exports={")), ("php gives", _gives("php"), ("public ",)),
        ("python gives", _gives("python"), ("foo, ", "self.foo:")),
    ) for n, part in enumerate(parts)])
def test_a_prepared_text_is_read_in_a_moment(read, part, tmp_path):
    for length, most in ((2_000, 0.3), (25_000, 0.5), (LONG, 1)):
        quick(read(tmp_path, many(part)[:length]), most)


def test_other_prepared_texts_are_read_in_a_moment(tmp_path):
    (tmp_path / "obj").mkdir()
    (tmp_path / "obj" / "project.assets.json").write_text("{}", encoding="utf-8")
    for size, most in ((2_000, 0.3), (12_000, 0.5), (190_000, 1)):
        (tmp_path / "a.csproj").write_text(f'<PackageReference Include="a" Version="1{".0" * size}x"/>', encoding="utf-8")
        quick(lambda: own_run._not_restored(tmp_path), most)
        quick(lambda size=size: own_run._missing_sdk(f"<Sdk {'a' * 2 * size}>", tmp_path), most)
        quick(lambda size=size: list(left_behind._imported(f"import {{a{' ' * 2 * size}b}} from 'x'", "a.ts")), most)
        quick(lambda size=size: list(left_behind._imported("import " * (size // 3) + "'x", "a.ts")), most)
        (tmp_path / "a.xml").write_text(f"<a><b><artifactId>{'checkstyle' * (size // 5)}</artifactId></b></a>", encoding="utf-8")
        quick(lambda: list(predone_checks._named_files(tmp_path / "a.xml", predone_checks._BY_NAME["checkstyle"])), most)
    for pairs in (18, 20, 22, 4000):
        quick(lambda pairs=pairs: testcalls.speaks_of_tests("docker" + " -.yml -!" * pairs + " test"), 0.5)


def _mixtures(parts: str, count: int = 4000):
    chance = random.Random(parts)
    for _ in range(count):
        yield "".join(chance.choices(parts.split("|"), k=chance.randint(1, 14)))


STRINGS = {'"': re.compile(r'(?:[^"\\]|\\.)*+')}


@pytest.mark.parametrize("before, now, parts", [
    (lambda t: re.sub(r"<!--[\s\S]*?-->", "", t), lambda t: marks.without(t, "<!--", "-->"), "<!--|-->|-|>|<|a|\n|<!-->"),
    (lambda t: re.sub(r"<parent>[\s\S]*?</parent>", "", t), lambda t: marks.without(t, "<parent>", "</parent>"), "<parent>|</parent>|a|\n|<"),
    (lambda t: re.sub(r"#\[(=*)\[.*?\]\1\]", "", t, flags=re.S), lambda t: marks.without(t, r"#\[(=*)\[", r"]\1]"),
     "#[|[|=|]|]]|]=]|#[=[|a|\n"),
    (lambda t: re.sub(r"(\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')|//.*|/\*[\s\S]*?\*/", lambda m: m[1] or "", t),
     lambda t: marks.without_comments(t, marks.IN_LINE), "\"|'|\\|/|*|//|/*|*/|\n|a|\\\""),
    (lambda t: re.sub(r'("(?:[^"\\]|\\.)*")|//[^\n]*|/\*[\s\S]*?\*/', r"\1", t),
     lambda t: marks.without_comments(t, STRINGS), "\"|'|\\|/|*|//|/*|*/|\n|a|\\\""),
    (lambda t: re.sub(r"//[^\n]*|/\*.*?\*/", "", t, flags=re.S), lambda t: marks.without_comments(t, {}), "\"|/|*|//|/*|*/|\n|a"),
], ids=("xml", "parent", "cmake", "gradle", "deno", "settings"))
def test_the_marks_take_away_what_the_patterns_took(before, now, parts):
    for text in _mixtures(parts):
        assert now(text) == before(text), repr(text)


def _said(text: str, name: str) -> list:
    return [(one.module, one.names, one.whole, list(one.lines), one.plain) for one in left_behind._imported(text, name)]


def test_imports_of_javascript_stay_what_they_were():
    before = re.compile(r"\b(?:import|export)\s+(?:type\s+)?(?P<what>[\w$*{},\s]{1,4000}?)\s*from\s*['\"](?P<of>[^'\"\n]+)")
    seen = 0
    for text in _mixtures("import a|import {b as c, d}|import * as e|import f, {g}|import type {h}|export {i}|export *|const j = 1|, k| from 'm'"
                          "| from \"./n\"|'o'|;|\n|\nfrom |//\n"):
        bare = re.sub(r"(?m)(?:^|(?<=[\s,{]))//[^\n]*", "", text)
        found = [one[0] for one in _said(text, "a.ts")]
        assert found == [one["of"] for one in before.finditer(bare)], repr(text)
        seen += len(found)
    assert seen > 500
    assert _said("import a, {b as c} from './x'\nexport * as d from \"y\"\nconst {e, f: g} = require('z')\n", "a.ts") == [
        ("./x", {"b": "c", "default": "a"}, "", [1], False), ("y", {}, "d", [2], True), ("z", {"e": "e", "f": "g"}, "", [3], False)]
    names = ", ".join(f"a_long_name_{n}" for n in range(400))
    for listed in ("a, b", names):
        for text, taken in (("import b from './x'", {"default": "b"}), ("export * from './x'", {"*": "*"}), ("import {\n  c\n} from './x'", {"c": "c"})):
            assert [one[:2] for one in _said(f"export {{ {listed} }}\n{text}\n", "a.ts")] == [("./x", taken)]
    for text in ("const {sep = '{'} = require('./x')", "const {\n  a, /* like { this */ sep\n} = require('./x')", "let {a = {}, sep} = require('./x')"):
        assert [one[0] for one in _said(text, "a.js")] == [found["of"] for found in re.finditer(
            r"\b(?:const|let|var)\s+(?:[\w$]+|\{[^}]*\})\s*=\s*require\(\s*['\"](?P<of>[^'\"\n]+)", text)]
    long = "import {" + ", ".join(f"name{n}" for n in range(1000)) + "} from './all'"
    assert len(_said(long, "a.ts")[0][1]) == 1000


def test_imports_of_python_stay_what_they_were():
    text = "from .a import (b as c,  # why)\n    d,\n)\nfrom e import f, g\nimport h.i as j\nfrom k import (\nfrom l import m\n"
    assert [(one[0], one[1]) for one in _said(text, "a.py") if one[1]] == [
        (".a", {"b": "c", "d": "d"}), ("e", {"f": "f", "g": "g"}), ("l", {"m": "m"})]


def test_a_parameter_given_to_an_arrow_function_is_still_seen():
    # The second half: foo is given a value.
    before = re.compile(rb"[(,]\s*foo\s*(?:,[^()]*)?\)?\s*=>|(?:^|[;{}(),])[ \t]*foo\s*=(?!=)", re.MULTILINE)
    for text in _mixtures("(|)|,|foo|=>| |\n|x|bar"):
        assert (None in left_behind._types(text.encode(), "foo", "a.ts")) == bool(before.search(text.encode())), repr(text)


@pytest.mark.parametrize("language, what, right, wrong", [
    (".cpp", "asserts", ["  my_assert_eq (a, b);", "ASSERT_TRUE(x);"], ["assertion failed", "int assert_count;"]),
    (".rs", "asserts", ["  assert_eq!(a, b);", "debug_assert!(x);"], ["let assert_x = 1;"]),
    (".rs", "switches_off", ['#[cfg_attr(windows, ignore)]', "#[cfg_attr(a, b)] #[cfg_attr(c, ignore)]"], ["#[cfg_attr(a, b)]", "ignore"]),
    (".java", "switches_off", ['@Test(description = "a ( b", enabled = false)', "@A(1) @Test(enabled = false)"], ["@Test(enabled = true)"]),
    (".cs", "switches_off", ['[Fact(Skip = "x")]', '[Trait("a", "b"), Fact(Skip = "x")]'], ["[Fact] int Skip = 1;"]),
    (".js", "switches_off", ["it('a', {skip: true}, () => {", "test('it(', {todo: true})"], ["it('skip', () => {"]),
])
def test_the_lines_of_a_test_are_still_told_apart(language, what, right, wrong):
    assert session_tests._matching("\n".join([*right, *wrong]), f"tests/a{language}", what) == [" ".join(line.split()) for line in right]


def test_the_outline_of_rust_still_names_an_impl():
    pattern = re.compile(dict(next(one for one in session_tests.languages.ALL if one.name == "rust").outline)["impl"])
    assert [pattern.match(line)[2] for line in ("impl<T> Shape for Circle<T> {", "  impl Square", "unsafe impl Send for A {  ")] == [
        "Shape for Circle<T>", "Square", "Send for A"]
    assert not pattern.match("impl A { fn b() }")
    line = " impl" + " " * 390 + "{ x"
    for lines, most in ((1, 0.05), (1_000, 1)):
        quick(lambda lines=lines: [pattern.match(line) for _ in range(lines)], most)


@pytest.mark.parametrize("key, before, parts", [
    ("csharp", r"\b(?:class|record|struct)\s+\w+[^{;(]{0,200}\([^)]{0,2000}\bfoo\s*[,):=]",
     "record User(|int id, |string foo|foo|xfoo|)| {}|;|{|// class of |record in the table\n|/* struct with (|: B(|, |\n| = f(|class A|<T>|("),
    ("javascript", r"\b(?:const|let|var)\s*[\[{][^=]{0,500}\bfoo\b[^=]{0,500}[\]}]\s*=|\bmodule\.exports\s*=\s*\{[^}]{0,2000}\bfoo\s*[:,}]",
     "const {|let [|const {foo|foo} =|foo|, |a|}| =|]|// const {\n|// const \n|module.exports = {|module.exports =|: |f(|;|\n"),
    ("php", r"\b(?:public|private|protected|readonly)\b[^;(){}]*\$foo\b", "public |private |readonly |int |$foo|, |// public\n|;|(|)|{|\n|$fo"),
])
def test_what_gives_a_name_is_what_it_was(key, before, parts):
    now, was, seen = re.compile(queries.QUERIES[key].gives.replace("@", "foo"), re.MULTILINE), re.compile(before, re.MULTILINE), 0
    for text in _mixtures(parts):
        assert bool(now.search(text)) == bool(was.search(text)), repr(text)
        seen += bool(was.search(text))
    assert seen > 100


POM = """<project><!-- <parent><artifactId>no</artifactId></parent> -->
 <parent><groupId>g.h</groupId><artifactId>up</artifactId><version>1</version></parent>
 <artifactId>app</artifactId><modules><module> sub </module><module>other</module></modules>
 {}</project>"""
CHECKED = "<plugin><artifactId>maven-checkstyle-plugin</artifactId><configuration><configLocation>a.xml</configLocation></configuration></plugin>"


def test_a_normal_pom_is_read_as_before(tmp_path):
    pom = tmp_path / "pom.xml"
    for folder in ("sub", "other"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "pom.xml").write_text("<project/>", encoding="utf-8")
    pom.write_text(POM.format(f"<build>{CHECKED}</build>"), encoding="utf-8")
    assert predone_checks._module(tmp_path, "maven", "A.java")[1] == "app"
    assert predone_checks._poms(tmp_path) == [(tmp_path / one).resolve() for one in ("pom.xml", "other/pom.xml", "sub/pom.xml")]
    assert testrunners._not_a_module(tmp_path, "maven", "sub") is None
    assert "checkstyle (Maven)" in predone_checks.configured_linters(tmp_path)
    pom.write_text(POM.format(f"<reporting>{CHECKED}</reporting>"), encoding="utf-8")
    assert "checkstyle (Maven)" not in predone_checks.configured_linters(tmp_path)


def test_a_normal_project_of_net_is_read_as_before(tmp_path):
    (tmp_path / "obj").mkdir()
    # Longer than 400,000 characters.
    (tmp_path / "obj" / "project.assets.json").write_text('{"x": "' + "a" * LONG + '", "Here": {"version": "[1.2.0, )"}}', encoding="utf-8")
    project = tmp_path / "a.csproj"
    said = '<Project><!-- <PackageReference Include="No" /> --><ItemGroup Condition="a"><PackageReference Include="Either" /></ItemGroup>{}</Project>'
    project.write_text(said.format('<PackageReference Include="Here" Version="1.2" />'), encoding="utf-8")
    assert own_run._not_restored(tmp_path) == ""
    project.write_text(said.format('<PackageReference Include="Gone" Version="2.0.0" />'), encoding="utf-8")
    assert own_run._not_restored(tmp_path) == "Gone 2.0.0"


FAR = LONG + 100_000


def _long(folder, name: str, mark: str, end: str) -> str:
    """Writes a file of comments that is longer than *FAR* with *end* as its last line."""
    text = f"{mark} filler\n" * (FAR // (len(mark) + 8) + 1)
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text + end, encoding="utf-8", newline="\n")
    return text


def test_a_test_that_names_a_file_far_down_covers_it(tmp_path):
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop" / "cart.py").write_text("def total(): pass\n", encoding="utf-8")
    for last in ("from shop.cart import total\n", "from shop import (basket,  # why\n    cart)\n", "from shop import basket, cart\n",
                 "from shop import (\n    basket,  # from shop import basket\n    cart,\n)\n"):
        _long(tmp_path, "tests/test_money.py", "#", last)
        assert session_tests.covering_tests(tmp_path, ["shop/cart.py"]) == (["tests/test_money.py"], []), last
    _long(tmp_path, "tests/test_money.py", "#", "from shop import (basket)\ncart = 1\n")
    assert session_tests.covering_tests(tmp_path, ["shop/cart.py"]) == ([], ["shop/cart.py"])
    for part in ("from shop import (", "from shop import ", "from shop import" + " " * LONG, "from shop import (" + " " * LONG):
        for length, most in ((2_000, 0.3), (25_000, 0.5), (LONG, 1)):
            (tmp_path / "tests" / "test_money.py").write_text(many(part)[:length], encoding="utf-8")
            quick(lambda: session_tests.covering_tests(tmp_path, ["shop/cart.py"]), most)


def test_the_test_script_of_a_package_is_read_in_a_moment(tmp_path):
    for script, takes in (("node --import tsx --test", True), ("node a.js && node --test", True), ("node a.js", False)):
        (tmp_path / "package.json").write_text(f'{{"scripts": {{"test": "{script}"}}}}', encoding="utf-8")
        assert session_tests._takes_files(tmp_path) is takes, script
    for length, most in ((2_000, 0.3), (25_000, 0.5), (LONG, 1)):
        (tmp_path / "package.json").write_text(f'{{"scripts": {{"test": "{many("node ")[:length]}"}}}}', encoding="utf-8")
        quick(lambda: session_tests._takes_files(tmp_path), most)


def test_what_stands_far_down_in_a_long_file_counts(tmp_path):
    before = _long(tmp_path, "CMakeLists.txt", "#", "FetchContent_Declare(a URL https://a.b/c.zip)\nExternalProject_Add(d)\nadd_subdirectory(sub)\n")
    assert own_run.fetch_anew(tmp_path, ["CMakeLists.txt"], lambda file: before) == ["CMakeLists.txt"]
    assert own_run._fetches(tmp_path / "CMakeLists.txt")
    assert [path.name for path in testrunners._cmake_subdirs(tmp_path, tmp_path)] == ["sub"]
    listed = '{"dependencies": ["' + "a" * FAR + '"]}'
    (tmp_path / "vcpkg.json").write_text(listed, encoding="utf-8")
    assert own_run.fetch_anew(tmp_path, ["vcpkg.json"], lambda file: listed) == []
    _long(tmp_path, "a_test.go", "//", "func TestLate(t *testing.T) {}\n")
    assert [picks for _, _, picks in testrunners._go_packages(tmp_path, ["a_test.go"])] == ["-run ^(TestLate)$"]
    _long(tmp_path, "tests/late.rs", "//", "#[test]\nfn late() {}\n")
    assert own_run._names("tests/late.rs", testrunners._read(tmp_path / "tests/late.rs")) == {"late"}
    assert list(own_run.unproven("cargo", tmp_path, ["tests/late.rs"], "test other ... ok\n")) == ["tests/late.rs"]


def test_a_linter_set_up_far_down_in_a_long_file_counts(tmp_path):
    filler = f"<!-- {'a' * FAR} -->"
    (tmp_path / "pom.xml").write_text(f"<project>{filler}<build>{CHECKED}</build></project>", encoding="utf-8")
    (tmp_path / "package.json").write_text('{"x": "' + "a" * FAR + '", "prettier": {}}', encoding="utf-8")
    _long(tmp_path, "pyproject.toml", "#", "[tool.ruff]\nline-length = 100\n")
    assert {"checkstyle (Maven)", "prettier", "ruff"} <= set(predone_checks.configured_linters(tmp_path))


def test_docker_with_its_files_runs_no_tests():
    for command in ("docker compose -f test.yml up", "docker compose -f a.yml -f test.yaml down", "docker -D build", "podman-compose -f test.yml ps"):
        assert not testcalls.speaks_of_tests(command), command
    assert testcalls.speaks_of_tests("docker compose -f test.yml run app")
