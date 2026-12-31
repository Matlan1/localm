# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/affected_tests.py: the test files a change affects, computed from
the import graph and from the names (route paths, module names, file names)
a test spells out.

These tests pin each selection rule against a throwaway git checkout: a
changed test file, a direct import, an importer N hops away (only with
--depth), a route called by URL, a module named as a string, a script or a
non-Python file named by file name, a route that only the committed version
still registers, and the files that affect everything. A dependency change in
pyproject.toml and uv.lock is pinned against a small lock of its own: a locked
bump, a transitive bump, a requirement change, a reordered table, the changes
that still affect every test, a dev-only tool, and an installed distribution
imported under another name. A runtime dependency no module imports by name
selects the tests of the modules that spell it in a string literal or sit in
a plugin whose manifest requires an extra declaring it, through a removed or
a transitive package too, and the tests reading the dependency set when no
module uses it; a dependency most tests reach stays wide and is named. The
command line's output shape and its
wide-selection exit status are pinned too. The last section binds the selector
to the real tree: a change to the route whose dropped field motivated it
selects the test that reads that route, the real dependency files parse, and a
locked uvicorn bump selects the tests that reach it and stays targeted. A
change to localm/config.py that only adds DEFAULT_CONFIG keys selects the tests
that read the table and the ones naming a new key, and any other change to it,
a key addition beside a changed default included, selects every importer.
"""

import ast
import fnmatch
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import types

from tests import _text_answers

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "affected_tests.py"


def _load():
    spec = importlib.util.spec_from_file_location("affected_tests", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _text_answers.share(mod)


_GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True, env={**os.environ, **_GIT_ENV}).stdout


_FILES = {
    "localm/__init__.py": "",
    "localm/a.py": "from localm import b\n",
    "localm/b.py": "def func():\n    return 1\n",
    "localm/routes.py": (
        "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n"
        "@app.get('/api/thing/status')\n"
        "async def status():\n    return {'ok': True}\n\n\n"
        "@app.get('/api/things/{name}')\n"
        "async def one(name):\n    return {'name': name}\n"),
    "localm/static/index.html": "<html></html>\n",
    "scripts/tool.py": "print('tool')\n",
    "tests/conftest.py": "",
    "tests/_helper.py": "VALUE = 1\n",
    "tests/sub/conftest.py": "",
    "tests/sub/test_sub.py": "def test_sub():\n    assert True\n",
    "tests/test_helper_user.py": (
        "from _helper import VALUE\n\n\ndef test_helper():\n    assert VALUE == 1\n"),
    "tests/test_a.py": "import localm.a\n\n\ndef test_a():\n    assert localm.a\n",
    "tests/test_b.py": "from localm.b import func\n\n\ndef test_b():\n    assert func() == 1\n",
    "tests/test_url.py": (
        "def test_url(client):\n"
        "    assert client.get('/api/thing/status').json()['ok']\n"),
    "tests/test_param.py": (
        "def test_param(client):\n"
        "    assert client.get('/api/things/x').json()['name'] == 'x'\n"),
    "tests/test_patch.py": (
        "def test_patch(monkeypatch):\n"
        "    monkeypatch.setattr('localm.b.func', lambda: 2)\n"),
    "tests/test_html.py": (
        "def test_html():\n"
        "    assert 'index.html'\n"),
    "tests/test_tool.py": (
        "def test_tool():\n"
        "    assert 'tool.py'\n"),
    "tests/test_none.py": "def test_none():\n    assert True\n",
}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A committed throwaway checkout with the files above; the module's REPO
    points at it."""
    for rel, src in _FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    mod = _load()
    monkeypatch.setattr(mod, "REPO", tmp_path)
    return mod, tmp_path


def _select(mod, changed, depth=0, base_ref="HEAD"):
    return mod.select(changed, mod.Graph(), depth=depth, base_ref=base_ref)


def _by_file(mod, changed, depth=0, base_ref="HEAD"):
    """The first step of select(): by the changed files, before the definitions narrow it."""
    return mod._by_file(changed, mod.Graph(), depth=depth, base_ref=base_ref)


def test_a_second_depth_reads_the_changed_definitions_from_the_first(repo, monkeypatch):
    mod, root = repo
    readers = []
    monkeypatch.setattr(mod.code_units, "Reader", lambda *a, _real=mod.code_units.Reader, **k: readers.append(1) or _real(*a, **k))
    changed, graph = root / "localm/a.py", mod.Graph()
    changed.write_text(_FILES["localm/a.py"] + "\n\ndef added():\n    return 1\n", encoding="utf-8")
    first = [mod.select(["localm/a.py"], graph, depth=depth) for depth in (1, 0)]
    assert len(readers) == 1
    assert first == [_select(mod, ["localm/a.py"], depth=depth) for depth in (1, 0)]
    changed.write_text(_FILES["localm/a.py"] + "\n\ndef other():\n    return 2\n", encoding="utf-8")
    readers.clear()
    mod.select(["localm/a.py"], graph)
    assert len(readers) == 1


# --------------------------------------------------------------------------- #
#  The answers the copies of the script share                                 #
# --------------------------------------------------------------------------- #

def test_a_changed_text_never_gets_the_answer_of_the_old_one(repo):
    mod, root = repo
    assert "tests/test_a.py" not in _select(mod, ["localm/c.py"])
    (root / "localm" / "c.py").write_text("", encoding="utf-8")
    test = root / "tests" / "test_a.py"
    old = test.read_text(encoding="utf-8")
    test.write_text(old + "import localm.c\n", encoding="utf-8")
    assert "imports localm.c" in _select(mod, ["localm/c.py"])["tests/test_a.py"]
    test.write_text(old, encoding="utf-8")
    assert "tests/test_a.py" not in _select(mod, ["localm/c.py"])


def test_a_known_text_is_not_parsed_again_and_its_answer_cannot_be_changed(monkeypatch):
    first, second = _load(), _load()
    asked = [("imported_names", ("from . import x_known\n", "localm.pkg.m", False), {"localm.pkg", "localm.pkg.x_known"}),
             ("imported_names", ("from . import x_known\n", "localm.pkg", True), {"localm.pkg", "localm.pkg.x_known"}),
             ("imported_names", ("from . import x_known\n", "localm.pkg", False), {"localm", "localm.x_known"}),
             ("named_distributions", ("NEEDS = 'x-known>=1'\n",), {"x-known"}),
             ("route_prefixes", ("@r.get('/api/x_known')\ndef f(): pass\n",), {"/api/x_known"})]
    for name, args, expected in asked:
        assert getattr(first, name)(*args) == expected
        with pytest.raises(AttributeError):
            getattr(first, name)(*args).add("another")
    monkeypatch.setattr(second, "ast", None)
    for name, args, expected in asked:
        assert getattr(second, name)(*args) == expected
        with pytest.raises(AttributeError):
            getattr(second, name)("another = 'x-unknown'\n", *args[1:])


def test_a_replaced_part_of_the_script_gets_an_answer_of_its_own(monkeypatch):
    source = "@r.get('/api/x_const')\ndef f(): pass\n@r.other('/api/x_other')\ndef g(): pass\n"
    first, second = _load(), _load()
    assert first.route_prefixes(source) == {"/api/x_const"}
    monkeypatch.setattr(second, "_ROUTE_METHODS", {"other"})
    assert second.route_prefixes(source) == {"/api/x_other"}
    assert first.route_prefixes(source) == {"/api/x_const"}
    literal, long = "NEEDS = 'x-part'\n", "(?:" + "z|" * 200
    assert first.named_distributions(literal) == {"x-part"}
    monkeypatch.setattr(second, "_NAME_LITERAL", re.compile(long + "(x))"))
    assert second.named_distributions(literal) == {"x"}
    monkeypatch.setattr(second, "_NAME_LITERAL", re.compile(long + "(x-p))"))
    assert second.named_distributions(literal) == {"x-p"}
    monkeypatch.setattr(second, "dist_key", lambda name: "replaced")
    assert second.named_distributions(literal) == {"replaced"}
    assert first.imported_names("import x_one\n", "own", False) == {"x_one"}
    monkeypatch.setattr(second, "_import_statements", lambda tree: [])
    assert second.imported_names("import x_one\n", "own", False) == set()


def test_a_part_used_through_another_function_belongs_to_the_answer():
    script = types.SimpleNamespace(outer=lambda text: inner(text), inner=lambda text: _LIMIT, _LIMIT=1, other=2)  # noqa: F821
    assert _text_answers._parts(script, script.outer) == ["_LIMIT", "inner"]
    script.outer = lambda text: any(x in _LIMIT for x in text) or (lambda: other)  # noqa: F821
    assert _text_answers._parts(script, script.outer) == ["_LIMIT", "other"]


# --------------------------------------------------------------------------- #
#  The selection rules                                                        #
# --------------------------------------------------------------------------- #

def test_a_changed_test_file_selects_itself(repo):
    mod, _ = repo
    assert _select(mod, ["tests/test_none.py"]) == {"tests/test_none.py": ["changed"]}


def test_a_direct_importer_is_selected_and_a_transitive_one_only_with_depth(repo):
    mod, _ = repo
    at_zero = _select(mod, ["localm/b.py"])
    assert "tests/test_b.py" in at_zero and "imports localm.b" in at_zero["tests/test_b.py"]
    assert "tests/test_a.py" not in at_zero
    at_one = _select(mod, ["localm/b.py"], depth=1)
    assert at_one["tests/test_a.py"] == ["imports localm.a (1 hop(s) from a change)"]


def test_a_route_called_by_url_selects_the_test_without_an_import(repo):
    mod, _ = repo
    selected = _select(mod, ["localm/routes.py"])
    assert selected["tests/test_url.py"] == ["names route /api/thing/status"]
    assert selected["tests/test_param.py"] == ["names route /api/things/"]
    assert "tests/test_none.py" not in selected


def test_a_module_named_as_a_string_is_selected(repo):
    mod, _ = repo
    selected = _select(mod, ["localm/b.py"])
    assert selected["tests/test_patch.py"] == ["names localm.b"]


def test_a_tests_helper_module_selects_its_importers_and_a_sub_conftest_its_folder(repo):
    mod, _ = repo
    assert _select(mod, ["tests/_helper.py"]) == {
        "tests/test_helper_user.py": ["imports tests._helper"]}
    assert _select(mod, ["tests/sub/conftest.py"]) == {
        "tests/sub/test_sub.py": ["every test file under tests/sub/: its conftest.py changed"]}


def test_a_script_and_a_non_python_file_select_by_file_name(repo):
    mod, _ = repo
    assert _select(mod, ["scripts/tool.py"]) == {"tests/test_tool.py": ["names tool.py"]}
    assert _select(mod, ["localm/static/index.html"]) == {
        "tests/test_html.py": ["names index.html"]}


@pytest.mark.parametrize("spelled,named", [
    ('_load("tool")', True), ("_load('tool')", True), ('_load("tool.py")', True), ("import_module('tool')", True),
    ('_load("a tool")', False), ('_load("tools")', False), ("_load(tool)", False), ("""_load("tool')""", False)])
def test_a_script_loaded_by_its_name_without_the_ending_selects_its_test(repo, spelled, named):
    mod, root = repo
    (root / "tests" / "test_loads.py").write_text(spelled + "\n", encoding="utf-8")
    _git(root, "add", "-A")
    assert ("tests/test_loads.py" in _select(mod, ["scripts/tool.py"])) is named
    assert mod.tool_change(["tests/test_loads.py"], mod.Graph()) is named


@pytest.mark.parametrize("uses,linked", [
    ("import tool", True), ("from tool import x", True), ("P = HERE / 'tool.py'", True), ("P = HERE / 'scripts/tool.py'", True),
    ("NAMES = ['scripts/tool.py']", False), ("P = HERE / 'tool.toml'", False), ("# HERE / 'tool.py'", False)])
def test_the_tests_of_a_script_run_when_a_script_it_uses_changes(repo, uses, linked):
    mod, root = repo
    (root / "scripts" / "user.py").write_text(uses + "\n", encoding="utf-8")
    (root / "tests" / "test_user.py").write_text('_load("user")\n', encoding="utf-8")
    (root / "tests" / "test_word.py").write_text("NOTE = 'a user'\n", encoding="utf-8")
    _git(root, "add", "-A")
    selected = _select(mod, ["scripts/tool.py"], depth=1)
    assert selected.get("tests/test_user.py") == (["names user.py, which uses a changed script"] if linked else None)
    assert "tests/test_word.py" not in selected
    assert "tests/test_user.py" not in _select(mod, ["localm/a.py"], depth=1)


def test_the_scripts_check_pins_starts_are_the_ones_of_its_table():
    spec = importlib.util.spec_from_file_location("check_pins", REPO_ROOT / "scripts" / "check_pins.py")
    pins = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pins
    spec.loader.exec_module(pins)
    mod, started = _load(), tuple(row[2] for row in pins._LEGACY)
    assert mod._STARTED_FROM_A_TABLE == {"scripts/check_pins.py": started}
    reverse = mod.Graph().reverse
    assert started and all("scripts.check_pins" in reverse[mod.module_name(rel)] for rel in started)


def _code_words(rel: str) -> str:
    """What the program *rel* spells outside comments and docstrings."""
    text = (REPO_ROOT / rel).read_text(encoding="utf-8")
    if not rel.endswith((".py", ".pyw")):
        return "\n".join(ln for ln in text.splitlines() if not re.match(r"\s*(#|rem\b|::)", ln, re.I))
    tree = ast.parse(text)
    docs = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    return "\n".join([node.value for node in ast.walk(tree)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs])


def test_a_shipped_script_that_names_another_has_its_tests_run_when_the_other_changes():
    mod = _load()
    graph, words = mod.Graph(), {rel: _code_words(rel) for rel in mod.SHIPPED_SCRIPTS}
    named = sorted((rel, other) for rel, text in words.items() for other in mod.SHIPPED_SCRIPTS - {rel}
                   if re.search(rf"(?<![\w-]){Path(other).stem if other.endswith('.py') else re.escape(Path(other).name)}(?!\w)",
                                text))
    assert ("scripts/update_watchdog.py", "scripts/rollback_update.py") in named
    missed = {}
    for rel, other in named:
        its_own = {t for t in graph.test_files if mod._spelled(rel).search(mod._read(t))} - {"tests/test_affected_tests.py"}
        if left := sorted(its_own - set(mod.select([other], graph, depth=1))):
            missed[f"{rel} uses {other}"] = left
    assert missed == {}, "a change of the second script does not run these tests of the first"


@pytest.fixture
def lending_repo(repo):
    """The base checkout plus a test file that names a script of each kind, one that borrows
    from it, one that borrows from the borrower, and one that borrows from a test of localm."""
    mod, root = repo
    for rel, text in {
        "scripts/gate.sh": "exit 0\n",
        "tests/test_lender.py": "NAMES = ('gate.sh', 'tool.py')\nclass Install: pass\n",
        "tests/sub/test_borrower.py": "from tests.test_lender import Install\n",
        "tests/test_second.py": "from tests.sub.test_borrower import Install\n",
        "tests/test_bare.py": "import test_lender\n",
        "tests/test_from_b.py": "from tests.test_b import test_b as other\n",
    }.items():
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "lenders")
    return mod, root


def test_every_pattern_matches_where_its_plain_part_stands(repo, monkeypatch):
    mod, root = repo
    for rel, text in {
        "localm/api.py": "from fastapi import FastAPI\nfrom localm import b\n\napp = FastAPI()\n\n\n"
                         "@app.get('/api/other/state')\nasync def state():\n    return b.func()\n",
        "localm/bugreport/__init__.py": "from localm.bugreport.text import x\n", "localm/bugreport/text.py": "x = 1\n",
        "scripts/second.py": "import tool\n",
    }.items():
        (root / rel).parent.mkdir(exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "one file for each kind of pattern")
    real, needles = mod._Needle, []
    monkeypatch.setattr(mod, "_Needle", lambda *args: needles.append(real(*args)) or needles[-1])
    _select(mod, ["localm/b.py", "localm/routes.py", "localm/bugreport/text.py", "localm/static/index.html",
                  "scripts/tool.py"], depth=1)
    assert {"names localm.b", "names route /api/thing/status", "names tool.py", "names index.html",
            "names second.py, which uses a changed script", "names localm.bugreport",
            "names route /api/other/state of localm.api, which imports localm.b"} <= {n.label for n in needles}
    for needle in needles:
        match = needle.pattern.search(f'"{needle.part}"')
        assert match and needle.part in match[0], needle


def _searched(mod, monkeypatch, make):
    """The texts the patterns of the module's function *make* are asked to search."""
    real, texts = getattr(mod, make), []

    class Pattern:
        def __init__(self, name):
            self.found = real(name)

        def search(self, text):
            texts.append(text)
            return self.found.search(text)
    monkeypatch.setattr(mod, make, Pattern)
    return texts


@pytest.mark.parametrize("make,changed,name", [("_whole_file_name", "scripts/gate.sh", "gate.sh"),
                                               ("_spelled", "scripts/tool.py", "tool")])
def test_a_test_file_is_searched_with_a_pattern_only_when_it_has_the_name_somewhere(
        lending_repo, monkeypatch, make, changed, name):
    mod, _ = lending_repo
    texts = _searched(mod, monkeypatch, make)
    assert f"names {Path(changed).name}" in _select(mod, [changed])["tests/test_lender.py"]
    assert texts and all(name in text for text in texts)


_BORROWERS = {"tests/sub/test_borrower.py", "tests/test_second.py", "tests/test_bare.py"}


@pytest.mark.parametrize("changed", ["tests/test_lender.py", "scripts/gate.sh", "scripts/tool.py"])
def test_a_test_file_that_imports_an_affected_one_runs_too(lending_repo, changed):
    mod, _ = lending_repo
    selected = _select(mod, [changed], depth=1)
    how = "changed" if changed == "tests/test_lender.py" else "a change reaches"
    assert selected["tests/test_bare.py"] == [f"imports tests/test_lender.py, which {how}"]
    assert _BORROWERS <= selected.keys() and "tests/test_from_b.py" not in selected


def test_a_test_file_that_is_gone_still_selects_the_ones_that_import_it(lending_repo):
    mod, root = lending_repo
    _git(root, "rm", "-q", "tests/test_lender.py")
    assert _BORROWERS <= _select(mod, ["tests/test_lender.py"], depth=1).keys()


def test_a_change_of_localm_does_not_reach_a_test_through_another_test_file(lending_repo):
    mod, _ = lending_repo
    selected = _select(mod, ["localm/b.py"], depth=1)
    assert "tests/test_b.py" in selected and "tests/test_from_b.py" not in selected


def test_a_file_a_scan_and_an_import_select_is_no_mere_scan(lending_repo, monkeypatch):
    mod, _ = lending_repo
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {"tests/test_bare.py": (("scripts/*",), "reads all")})
    scanned: set[str] = set()
    mod.select(["scripts/gate.sh"], mod.Graph(), depth=1, scanned=scanned)
    assert scanned == set()


def test_the_name_of_a_module_of_localm_alone_selects_nothing(repo):
    mod, root = repo
    (root / "tests" / "test_word.py").write_text('KIND = "a"\n', encoding="utf-8")
    _git(root, "add", "-A")
    assert "tests/test_word.py" not in _select(mod, ["localm/a.py"])


def test_a_file_only_the_scanner_rule_selects_is_marked(repo, monkeypatch):
    mod, _ = repo
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {t: (("localm/*.py",), "reads all") for t in (
        "tests/test_none.py", "tests/test_b.py")})
    scanned: set[str] = set()
    selected = mod.select(["localm/b.py", "localm/a.py"], mod.Graph(), scanned=scanned)
    assert len(selected["tests/test_none.py"]) == 2 and "tests/test_b.py" in selected
    assert scanned == {"tests/test_none.py"}


@pytest.mark.parametrize(("changed", "tool"), [
    (["scripts/tool.py"], True), (["scripts/tool.py", "docs/a.md", "README.md", "CHANGELOG.md"], True),
    (["docs/a.md"], True), ([".github/workflows/ci.yml", "tests/shard_durations_linux.json"], True),
    (["scripts/tool.py", "tests/test_tool.py"], True), (["tests/test_tool.py"], True), (["tests/_shard.py"], True),
    (["scripts/tool.py", "tests/test_mixed.py"], True), (["tests/test_mixed.py"], False),
    (["scripts/tool.py", "localm/a.py"], False), (["docs/a.md", "localm/a.py"], False),
    (["scripts/report_issue.py"], False), (["scripts/report_issue.ps1"], False), (["scripts/update_gate.sh"], False),
    (["tests/test_none.py"], False), (["tests/test_a.py"], False), (["tests/_helper.py"], False),
    (["tests/conftest.py"], False), (["scripts/tool.py", "pyproject.toml"], False), (["setup.bat"], False),
    (["localm/plugins/gui/static/index.html", "tests-js/a.test.mjs", "docs/a.md"], True),
    (["localm/plugins/builtin/jobs/static/jobs.js"], True), (["localm/plugins/builtin/jobs/plugin.toml"], False),
    (["localm/plugins/gui/static/index.html", "tests/test_html.py"], True), (["tests/test_html.py"], False),
    (["localm/plugins/gui/static/index.html", "localm/a.py"], False),
    (["localm/README.md"], False), (["tools/bugreport-proxy/worker.js"], False), ([], False),
])
def test_what_counts_as_a_change_of_internal_tools(repo, changed, tool):
    mod, root = repo
    (root / "tests" / "test_mixed.py").write_text(
        "import localm.a\n\n\ndef test_m():\n    assert 'scripts/tool.py'\n", encoding="utf-8")
    assert mod.tool_change(changed, mod.Graph()) is tool


def test_a_change_of_words_selects_the_tests_that_read_those_words(repo, monkeypatch):
    """Not every test that names the file, and no scan of the folder."""
    mod, root = repo
    static = root / "localm" / "plugins" / "gui" / "static"
    english, german = static / "app" / "i18n-en.js", static / "i18n" / "de.json"
    for path, text in ((english, 'export const EN = {\n  "a.one": "First",\n  "a.two": "Second",\n};\n'),
                       (german, '{"a.one": "Erstens", "a.two": "Zweitens"}\n')):
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    for name, says in (("one", "'i18n-en.js', 'a.one'"), ("two", "'i18n-en.js', 'a.two'"), ("said", "'i18n-en.js', 'First'")):
        (root / "tests" / f"test_word_{name}.py").write_text(f"def test_w():\n    assert {says}\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "words")
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {"tests/test_none.py": ((mod._GUI_STATIC + "*",), "reads the page")})
    monkeypatch.setattr(mod.page_tests, "PYTHON_WORD_CHECKS", {"tests/test_b.py": "", "tests/test_a.py": "b."})
    rel, rel_de = english.relative_to(root).as_posix(), german.relative_to(root).as_posix()

    english.write_text(english.read_text(encoding="utf-8").replace("First", "Primary"), encoding="utf-8")
    assert sorted(_select(mod, [rel])) == ["tests/test_b.py", "tests/test_word_one.py", "tests/test_word_said.py"]
    german.write_text('{"a.one": "Erstens", "a.two": "Danach"}\n', encoding="utf-8")
    assert sorted(_select(mod, [rel_de])) == ["tests/test_b.py", "tests/test_word_two.py"]
    words = english.read_text(encoding="utf-8")
    english.write_text(words.replace('  "a.two"', '  // "a.two"'), encoding="utf-8")
    assert "tests/test_word_two.py" in _select(mod, [rel])
    english.write_text(words + "export const ON = 1;\n", encoding="utf-8")
    assert sorted(_select(mod, [rel])) == [
        "tests/test_none.py", "tests/test_word_one.py", "tests/test_word_said.py", "tests/test_word_two.py"]


def test_the_shipped_scripts_exist():
    mod = _load()
    assert sorted(rel for rel in mod.SHIPPED_SCRIPTS if not (REPO_ROOT / rel).is_file()) == []
    assert sorted(rel for rel in mod._TOOL_HELPERS if not (REPO_ROOT / rel).is_file()) == []


def test_the_scans_a_tool_change_keeps_read_the_scripts():
    mod = _load()
    assert "tests/test_tree_scanners_registered.py" in mod._TOOL_SCANS
    for test in mod._TOOL_SCANS:
        assert any(pattern.startswith("scripts/") for pattern in mod._TREE_SCANNERS[test][0]), test


def test_a_tool_change_selects_its_own_tests_and_runs_them_on_linux_only(repo, monkeypatch, capsys):
    """Of the scans stay the one of the scripts themselves and those of the folder of a changed page."""
    mod, _ = repo
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {
        "tests/test_none.py": (("scripts/*.py", "localm/*.py"), "reads all"), "tests/test_b.py": (("*",), "greps all"),
        "tests/test_html.py": (("docs/*",), "reads the pages")})
    monkeypatch.setattr(mod, "_TOOL_SCANS", frozenset())

    def chosen(*files):
        assert mod.main(["--files", *files, "--why", "--max-share", "1"]) == 0
        return dict(line.split("  # ", 1) for line in capsys.readouterr().out.splitlines() if "  # " in line)
    assert chosen("scripts/tool.py") == {"tests/test_tool.py": "[linux] names tool.py"}
    assert chosen("docs/a.md") == {
        "tests/test_html.py": "[linux] [scan] reads the pages under docs/*: docs/a.md changed"}
    monkeypatch.setattr(mod, "_TOOL_SCANS", frozenset({"tests/test_none.py"}))
    assert sorted(chosen("scripts/tool.py")) == ["tests/test_none.py", "tests/test_tool.py"]
    wide = chosen("scripts/tool.py", "localm/b.py")
    assert {"tests/test_none.py", "tests/test_b.py", "tests/test_tool.py"} <= set(wide)
    assert not any(why.startswith(mod.LINUX_ONLY) for why in wide.values())


@pytest.mark.parametrize("source", [
    "import a\nif x:\n    import b\nelse:\n    from c import d\n",
    "try:\n    import a\nexcept ImportError:\n    import b\nelse:\n    import c\nfinally:\n    import d\n",
    "def f():\n    with x:\n        import a\n    for i in y:\n        import b\n    while z:\n        from . import c\n",
    "class C:\n    async def f(self):\n        async with x:\n            import a\n        async for i in y:\n            import b\n",
    "match x:\n    case 1:\n        import a\n    case _:\n        import b\n",
    "try:\n    import a\nexcept* ValueError:\n    import b\n",
])
def test_every_place_of_an_import_statement_is_read(source):
    import ast
    mod = _load()
    every = {n for node in ast.walk(ast.parse(source)) if isinstance(node, (ast.Import, ast.ImportFrom))
             for n in ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [f"{node.module or 'localm.p'}.{a.name}" for a in node.names])}
    assert every and every <= mod.imported_names(source, "localm.p.m", False)


@pytest.mark.parametrize(("spelled", "named"), [
    ("'index.html'", True), ("'static/index.html'", True), (r"'static\\index.html'", True),
    (r"'a\nindex.html'", True), (r"'a\tindex.html'", True), ("f'{folder}index.html'", True),
    ("'min.index.html'", True), ("'see index.html.'", True), ("'index.html?v=1'", True),
    ("'reindex.html'", False), ("'my_index.html'", False), ("'my-index.html'", False),
    ("'index.html5'", False),
])
def test_a_file_name_counts_only_as_a_whole_name(repo, spelled, named):
    mod, root = repo
    (root / "tests" / "test_html.py").write_text(
        f"def test_html(folder=''):\n    assert {spelled}\n", encoding="utf-8")
    selected = _select(mod, ["localm/static/index.html"])
    assert selected == ({"tests/test_html.py": ["names index.html"]} if named else {})


def test_a_route_only_the_committed_version_registers_still_matches(repo):
    mod, root = repo
    (root / "localm" / "routes.py").write_text(
        "from fastapi import FastAPI\n\napp = FastAPI()\n", encoding="utf-8")
    selected = _select(mod, ["localm/routes.py"], base_ref="HEAD")
    assert "tests/test_url.py" in selected and "tests/test_param.py" in selected


def test_conftest_and_a_dependency_file_missing_on_either_side_affect_every_test(repo):
    mod, _ = repo
    for rel in ("tests/conftest.py", "pyproject.toml", "uv.lock"):
        selected = _select(mod, [rel])
        assert set(selected) == set(mod.Graph().test_files) and len(selected) == 10, rel
        why = ": the file is empty or missing on one side" if rel == "tests/conftest.py" else ""
        assert all(r == [f"every test file: {rel} changed{why}"] for r in selected.values())


def test_changed_files_reads_committed_staged_unstaged_and_untracked(repo):
    mod, root = repo
    _git(root, "checkout", "-qb", "topic")
    (root / "localm" / "b.py").write_text("def func():\n    return 2\n", encoding="utf-8")
    _git(root, "commit", "-qam", "change b")
    (root / "localm" / "a.py").write_text("from localm import b  # touched\n", encoding="utf-8")
    (root / "tests" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    _git(root, "branch", "-q", "main-copy", "HEAD~1")
    changed, base = mod.changed_files("main-copy")
    assert changed == ["localm/a.py", "localm/b.py", "tests/test_new.py"]
    assert base == _git(root, "rev-parse", "HEAD~1").strip()


def test_read_stays_inside_the_repository(repo, tmp_path):
    mod, root = repo
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        assert mod._read(f"../{outside.name}") == ""
        assert mod._read(str(outside)) == ""
        assert mod._read("localm/b.py") == "def func():\n    return 1\n"
        assert mod._read("localm/missing.py") == ""
    finally:
        outside.unlink()


def test_changed_files_falls_back_to_head_when_the_base_is_unknown(repo):
    mod, root = repo
    (root / "localm" / "a.py").write_text("# touched\n", encoding="utf-8")
    changed, base = mod.changed_files("no/such/ref")
    assert changed == ["localm/a.py"] and base == "HEAD"


# --------------------------------------------------------------------------- #
#  The command line                                                           #
# --------------------------------------------------------------------------- #

def _run_cli(root: Path, *args: str) -> subprocess.CompletedProcess:
    """The script's main() in a fresh interpreter with REPO pointed at *root*."""
    driver = ("import importlib.util, sys\n"
              f"spec = importlib.util.spec_from_file_location('m', {str(_SCRIPT)!r})\n"
              "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
              "from pathlib import Path\n"
              f"m.REPO = Path({str(root)!r})\n"
              "raise SystemExit(m.main(sys.argv[1:]))")
    return subprocess.run([sys.executable, "-c", driver, *args], capture_output=True,
                          text=True, env={**os.environ, **_GIT_ENV})


def test_cli_lists_paths_one_per_line_and_reasons_on_request(repo):
    _, root = repo
    out = _run_cli(root, "--files", "localm/routes.py", "--why")
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [
        "tests/test_param.py  # names route /api/things/",
        "tests/test_url.py  # names route /api/thing/status",
    ]
    assert "2 of 10 test files affected by 1 changed file(s)" in out.stderr


def test_cli_output_is_lf_terminated_and_never_empty(repo):
    _, root = repo
    out = subprocess.run(
        [sys.executable, "-c",
         "import importlib.util, sys\n"
         f"spec = importlib.util.spec_from_file_location('m', {str(_SCRIPT)!r})\n"
         "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
         "from pathlib import Path\n"
         f"m.REPO = Path({str(root)!r})\n"
         "raise SystemExit(m.main(sys.argv[1:]))",
         "--files", "localm/routes.py"],
        capture_output=True, env={**os.environ, **_GIT_ENV})
    assert out.returncode == 0
    assert out.stdout == b"tests/test_param.py\ntests/test_url.py\n"
    nothing = _run_cli(root, "--files", "README.md")
    assert nothing.returncode == 0
    assert nothing.stdout == "tests/NO_TEST_FILE_IS_AFFECTED\n"
    assert not (root / "tests" / "NO_TEST_FILE_IS_AFFECTED").exists()
    assert "0 of 10 test files affected" in nothing.stderr


def test_cli_prints_a_refusing_sentinel_and_exits_3_on_a_wide_selection(repo):
    _, root = repo
    out = _run_cli(root, "--files", "tests/conftest.py")
    assert out.returncode == 3, out.stderr
    assert out.stdout == "tests/SELECTION_TOO_WIDE_FOR_A_TARGETED_RUN_SEE_STDERR\n"
    assert "WIDE: 100% of the suite exceeds --max-share 25%" in out.stderr
    assert "--list-wide prints the selection" in out.stderr
    listed = _run_cli(root, "--files", "tests/conftest.py", "--list-wide")
    assert listed.returncode == 3
    assert len(listed.stdout.splitlines()) == 10
    assert "tests/NO_TEST_FILE_IS_AFFECTED" not in listed.stdout


def test_cli_prints_a_refusing_sentinel_and_exits_1_when_it_cannot_run(tmp_path):
    out = _run_cli(tmp_path / "not-a-checkout", "--files", "x.py")
    assert out.returncode == 1
    assert out.stdout == "tests/AFFECTED_TESTS_FAILED_SEE_STDERR\n"
    assert "Traceback" in out.stderr


def test_an_untracked_new_test_file_selects_itself(repo):
    mod, root = repo
    (root / "tests" / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    changed, _ = mod.changed_files("no/such/ref")
    assert "tests/test_new.py" in changed
    assert _select(mod, changed)["tests/test_new.py"] == ["changed"]


_FACADE_FILES = {
    "localm/__init__.py": "",
    "localm/setup_llama/__init__.py": "from localm.setup_llama.versions import pinned_tag\n",
    "localm/setup_llama/versions.py": (
        "from localm.pins import TAG\n\n\ndef pinned_tag():\n    return TAG\n"),
    "localm/pins.py": "TAG = None\n",
    "localm/updater.py": "from localm import setup_llama\n",
    "tests/conftest.py": "",
    "tests/test_facade_import.py": "import localm.setup_llama\n",
    "tests/test_facade_caller.py": "import localm.updater\n",
    "tests/test_facade_patch.py": (
        "def test_patch(monkeypatch):\n"
        "    monkeypatch.setattr('localm.setup_llama.pinned_tag', lambda: 'b1')\n"),
    "tests/test_none.py": "def test_none():\n    assert True\n",
}


@pytest.fixture
def facade_repo(tmp_path, monkeypatch):
    """A committed throwaway checkout holding a re-export facade package."""
    for rel, src in _FACADE_FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    mod = _load()
    monkeypatch.setattr(mod, "REPO", tmp_path)
    return mod, tmp_path


def test_a_change_inside_a_reexport_facade_counts_as_a_change_to_the_package(facade_repo):
    mod, _ = facade_repo
    at_zero = _select(mod, ["localm/setup_llama/versions.py"])
    assert "imports localm.setup_llama" in at_zero["tests/test_facade_import.py"]
    assert at_zero["tests/test_facade_patch.py"] == ["names localm.setup_llama"]
    assert "tests/test_facade_caller.py" not in at_zero
    at_one = _select(mod, ["localm/setup_llama/versions.py"], depth=1)
    assert at_one["tests/test_facade_caller.py"] == [
        "imports localm.updater (1 hop(s) from a change)"]
    assert "tests/test_none.py" not in at_one
    assert mod._REEXPORT_FACADES == (
        "localm.setup_llama", "localm.bugreport", "localm.plugins.coder.languages")


def test_a_reexport_facade_counts_as_importing_what_its_modules_import(facade_repo):
    mod, _ = facade_repo
    assert "tests/test_facade_import.py" not in _select(mod, ["localm/pins.py"])
    at_one = _select(mod, ["localm/pins.py"], depth=1)
    assert "imports localm.setup_llama (1 hop(s) from a change)" in \
        at_one["tests/test_facade_import.py"]
    assert "tests/test_facade_caller.py" not in at_one
    assert "tests/test_none.py" not in at_one


# --------------------------------------------------------------------------- #
#  Dependency changes: pyproject.toml and uv.lock                             #
# --------------------------------------------------------------------------- #

_PYPROJECT = """\
[project]
name = "demo"
version = "1.0"
dependencies = ["webkit-srv>=1.0", "runtimeonly>=1", "Fancy-Dist>=1"]

[project.optional-dependencies]
pdf = ["pdfkit2>=2"]
dev = ["devtool>=1"]

[tool.pytest.ini_options]
addopts = "-q"

[tool.ruff.lint]
select = ["F"]
"""

_LOCK = """\
version = 1
revision = 3
requires-python = ">=3.12"

[options.exclude-newer-package]
alpha = false
beta = false

[[package]]
name = "demo"
version = "1.0"
source = { editable = "." }
dependencies = [
    { name = "fancy-dist" },
    { name = "runtimeonly" },
    { name = "webkit-srv" },
]

[package.optional-dependencies]
dev = [
    { name = "devtool" },
]
pdf = [
    { name = "pdfkit2" },
]

[package.metadata]
requires-dist = [
    { name = "devtool", marker = "extra == 'dev'", specifier = ">=1" },
    { name = "fancy-dist", specifier = ">=1" },
    { name = "pdfkit2", marker = "extra == 'pdf'", specifier = ">=2" },
    { name = "runtimeonly", specifier = ">=1" },
    { name = "webkit-srv", specifier = ">=1.0" },
]
provides-extras = ["pdf", "dev"]

[[package]]
name = "devtool"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "fancy-dist"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "lowlevel"
version = "0.5.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "pdfkit2"
version = "2.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "runtimeonly"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "webkit-srv"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }
dependencies = [
    { name = "lowlevel" },
]
"""

_DEP_FILES = {
    "pyproject.toml": _PYPROJECT,
    "uv.lock": _LOCK,
    "localm/server.py": "import webkit_srv\n",
    "localm/app.py": "from localm import server\n",
    "localm/fancy.py": "import fancymod\n",
    "tests/test_server.py": "import localm.server\n\n\ndef test_server():\n    assert localm.server\n",
    "tests/test_app.py": "import localm.app\n\n\ndef test_app():\n    assert localm.app\n",
    "tests/test_fancy.py": "import localm.fancy\n\n\ndef test_fancy():\n    assert localm.fancy\n",
    "tests/test_pdf.py": "import pdfkit2\n\n\ndef test_pdf():\n    assert pdfkit2\n",
    "tests/test_pdf_skip.py": (
        "import pytest\n\n\ndef test_pdf_skip():\n    pytest.importorskip(\"pdfkit2\")\n"),
    "tests/test_reads_pyproject.py": "def test_reads():\n    assert 'pyproject.toml'\n",
}


@pytest.fixture
def dep_repo(repo, monkeypatch):
    """The throwaway checkout plus a pyproject.toml, a uv.lock, modules that
    import (fake) third-party packages and tests that reach them, committed;
    no installed distribution maps to an import name."""
    mod, root = repo
    for rel, src in _DEP_FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "dependencies")
    monkeypatch.setattr(mod, "_installed", lambda: {})
    return mod, root


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text(encoding="utf-8")
    assert text.count(old) == 1, (rel, old)
    p.write_text(text.replace(old, new), encoding="utf-8")


def _bump(root: Path, dist: str, old: str, new: str) -> None:
    _edit(root, "uv.lock", f'name = "{dist}"\nversion = "{old}"', f'name = "{dist}"\nversion = "{new}"')


def _everything(mod, selected, rel):
    return (len(selected) == len(mod.Graph().test_files) == 16
            and all(r == [f"every test file: {rel} changed"] for r in selected.values()))


def test_a_locked_version_bump_selects_the_tests_reaching_that_dependency(dep_repo):
    mod, root = dep_repo
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    assert _select(mod, ["uv.lock"]) == {"tests/test_server.py": [
        "imports localm.server, which imports webkit-srv: changed dependency webkit-srv"]}
    deeper = _select(mod, ["uv.lock"], depth=1)
    assert deeper["tests/test_app.py"] == [
        "imports localm.app (1 hop(s) from a module importing webkit-srv): "
        "changed dependency webkit-srv"]
    assert set(deeper) == {"tests/test_server.py", "tests/test_app.py"}


def test_a_transitive_bump_reaches_the_dependency_that_pulls_it_in(dep_repo):
    mod, root = dep_repo
    _bump(root, "lowlevel", "0.5.0", "0.6.0")
    assert _select(mod, ["uv.lock"]) == {"tests/test_server.py": [
        "imports localm.server, which imports webkit-srv: "
        "dependency webkit-srv (it depends on a changed package)"]}


def test_a_requirement_change_selects_its_dependency_and_the_tests_naming_pyproject(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", 'pdf = ["pdfkit2>=2"]', 'pdf = ["pdfkit2>=2,<4"]')
    _edit(root, "uv.lock", 'specifier = ">=2" }', 'specifier = ">=2,<4" }')
    assert _select(mod, ["pyproject.toml", "uv.lock"]) == {
        "tests/test_pdf.py": ["imports pdfkit2: changed dependency pdfkit2"],
        "tests/test_pdf_skip.py": ["names pdfkit2: changed dependency pdfkit2"],
        "tests/test_reads_pyproject.py": ["names pyproject.toml"],
    }


def test_reordering_a_lock_table_changes_no_dependency(dep_repo):
    mod, root = dep_repo
    _edit(root, "uv.lock", "alpha = false\nbeta = false", "beta = false\nalpha = false")
    assert _select(mod, ["uv.lock"]) == {}


def test_a_pyproject_change_outside_the_requirement_lists_affects_every_test(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", 'addopts = "-q"', 'addopts = "-q -x"')
    assert _everything(mod, _select(mod, ["pyproject.toml"]), "pyproject.toml")


def test_a_ruff_config_change_selects_only_the_tests_naming_pyproject(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", 'select = ["F"]', 'select = ["F", "B"]')
    assert _select(mod, ["pyproject.toml"]) == {
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


def test_a_basedpyright_config_change_selects_only_the_tests_naming_pyproject(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", "[tool.ruff.lint]",
          '[tool.basedpyright]\ntypeCheckingMode = "standard"\n\n[tool.ruff.lint]')
    assert _select(mod, ["pyproject.toml"]) == {
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


def test_a_uv_config_change_selects_only_the_tests_naming_pyproject(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", "[tool.ruff.lint]",
          "[tool.uv]\nenvironments = [\"sys_platform == 'linux'\"]\n\n[tool.ruff.lint]")
    assert _select(mod, ["pyproject.toml"]) == {
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


_MUTMUT_READERS = ("tests/test_check_mutation_floors.py", "tests/test_mutation_scope.py")


@pytest.fixture
def mutmut_repo(dep_repo):
    """dep_repo with a [tool.mutmut] table and the two tests that read it,
    committed."""
    mod, root = dep_repo
    _edit(root, "pyproject.toml", "[tool.ruff.lint]",
          '[tool.mutmut]\nonly_mutate = ["localm/a.py"]\n'
          'pytest_add_cli_args_test_selection = ["tests/test_pdf.py"]\n\n[tool.ruff.lint]')
    for rel in _MUTMUT_READERS:
        (root / rel).write_text("def test_it():\n    assert True\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "mutmut table")
    return mod, root


def test_a_mutmut_config_change_selects_the_tests_reading_it_not_every_test(mutmut_repo):
    mod, root = mutmut_repo
    _edit(root, "pyproject.toml", 'pytest_add_cli_args_test_selection = ["tests/test_pdf.py"]',
          'pytest_add_cli_args_test_selection = ["tests/test_pdf.py", "tests/test_app.py"]')
    selected = _select(mod, ["pyproject.toml"])
    assert not _everything(mod, selected, "pyproject.toml")
    assert selected == {
        "tests/test_check_mutation_floors.py": ["reads pyproject.toml [tool.mutmut]: it changed"],
        "tests/test_mutation_scope.py": ["reads pyproject.toml [tool.mutmut]: it changed"],
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


def test_an_unlisted_table_change_beside_a_mutmut_table_still_affects_every_test(mutmut_repo):
    mod, root = mutmut_repo
    _edit(root, "pyproject.toml", 'addopts = "-q"', 'addopts = "-q -x"')
    selected = _select(mod, ["pyproject.toml"])
    assert set(selected) == set(mod.Graph().test_files)
    assert all(r == ["every test file: pyproject.toml changed"] for r in selected.values())


def test_an_unchanged_mutmut_table_selects_none_of_its_readers(mutmut_repo):
    mod, root = mutmut_repo
    _edit(root, "pyproject.toml", 'select = ["F"]', 'select = ["F", "B"]')
    assert _select(mod, ["pyproject.toml"]) == {
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


def test_a_lock_fork_marker_change_selects_no_test_when_the_packages_are_unchanged(dep_repo):
    mod, root = dep_repo
    markers = "[\n    \"sys_platform == 'linux'\",\n]"
    _edit(root, "uv.lock", 'requires-python = ">=3.12"',
          f'requires-python = ">=3.12"\nresolution-markers = {markers}\nsupported-markers = {markers}')
    assert _select(mod, ["uv.lock"]) == {}


def test_a_uv_config_change_that_moves_a_locked_package_still_selects_its_tests(dep_repo):
    mod, root = dep_repo
    _edit(root, "pyproject.toml", "[tool.ruff.lint]",
          '[tool.uv]\noverride-dependencies = ["webkit-srv>=1.1"]\n\n[tool.ruff.lint]')
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    assert _select(mod, ["pyproject.toml", "uv.lock"]) == {
        "tests/test_server.py": [
            "imports localm.server, which imports webkit-srv: changed dependency webkit-srv"],
        "tests/test_reads_pyproject.py": ["names pyproject.toml"]}


def test_a_lock_change_outside_the_packages_affects_every_test(dep_repo):
    mod, root = dep_repo
    _edit(root, "uv.lock", 'requires-python = ">=3.12"', 'requires-python = ">=3.13"')
    assert _everything(mod, _select(mod, ["uv.lock"]), "uv.lock")


def test_the_projects_own_locked_entry_outside_its_declarations_affects_every_test(dep_repo):
    mod, root = dep_repo
    _edit(root, "uv.lock", 'source = { editable = "." }', 'source = { editable = "sub" }')
    assert _everything(mod, _select(mod, ["uv.lock"]), "uv.lock")


def test_an_unparsable_lock_affects_every_test(dep_repo):
    mod, root = dep_repo
    (root / "uv.lock").write_text("[[package\n", encoding="utf-8")
    assert _everything(mod, _select(mod, ["uv.lock"]), "uv.lock")


def test_a_runtime_dependency_nothing_uses_selects_the_tests_reading_the_dependency_set(dep_repo):
    mod, root = dep_repo
    _bump(root, "runtimeonly", "1.0.0", "1.0.1")
    assert _select(mod, ["uv.lock"]) == {"tests/test_reads_pyproject.py": [
        "names pyproject.toml, which declares or locks runtimeonly: no module a test reaches "
        "uses runtimeonly: changed dependency runtimeonly"]}


def test_a_runtime_dependency_nothing_uses_affects_every_test_when_no_test_reads_the_set(dep_repo):
    mod, root = dep_repo
    (root / "tests" / "test_reads_pyproject.py").unlink()
    _git(root, "commit", "-qam", "no test reads pyproject.toml")
    _bump(root, "runtimeonly", "1.0.0", "1.0.1")
    selected = _select(mod, ["uv.lock"])
    assert set(selected) == set(mod.Graph().test_files)
    assert all(r == ["every test file: uv.lock changed"] for r in selected.values())


def test_a_dev_only_dependency_nothing_imports_or_names_selects_no_test(dep_repo):
    mod, root = dep_repo
    _bump(root, "devtool", "1.0.0", "1.0.1")
    assert _select(mod, ["uv.lock"]) == {}


def test_a_committed_dependency_change_is_seen_from_its_base_not_from_head(dep_repo):
    mod, root = dep_repo
    base = _git(root, "rev-parse", "HEAD").strip()
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    _git(root, "commit", "-qam", "bump webkit-srv")
    assert _everything(mod, _select(mod, ["uv.lock"]), "uv.lock")
    assert set(_select(mod, ["uv.lock"], base_ref=base)) == {"tests/test_server.py"}
    out = _run_cli(root, "--files", "uv.lock")
    assert out.returncode == 3, out.stderr
    assert "16 of 16 test files affected" in out.stderr


def test_a_dependency_a_conftest_imports_selects_every_test_under_its_folder(dep_repo):
    mod, root = dep_repo
    (root / "tests" / "sub" / "conftest.py").write_text("import devtool\n", encoding="utf-8")
    _git(root, "commit", "-qam", "sub conftest imports devtool")
    _bump(root, "devtool", "1.0.0", "1.0.1")
    assert _select(mod, ["uv.lock"]) == {"tests/sub/test_sub.py": [
        "every test file under tests/sub/: its conftest.py imports devtool: "
        "changed dependency devtool"]}


def test_a_runtime_dependency_only_the_root_conftest_imports_reaches_every_test(dep_repo):
    mod, root = dep_repo
    (root / "tests" / "conftest.py").write_text("import runtimeonly\n", encoding="utf-8")
    _git(root, "commit", "-qam", "root conftest imports runtimeonly")
    _bump(root, "runtimeonly", "1.0.0", "1.0.1")
    selected = _select(mod, ["uv.lock"])
    assert len(selected) == len(mod.Graph().test_files) == 16
    assert all(r == ["every test file under tests/: its conftest.py imports runtimeonly: "
                     "changed dependency runtimeonly"] for r in selected.values())


def test_a_runtime_dependency_only_a_script_imports_selects_the_tests_naming_the_script(dep_repo):
    mod, root = dep_repo
    (root / "scripts" / "tool.py").write_text("import runtimeonly\nprint('tool')\n",
                                               encoding="utf-8")
    _git(root, "commit", "-qam", "tool imports runtimeonly")
    _bump(root, "runtimeonly", "1.0.0", "1.0.1")
    assert _select(mod, ["uv.lock"]) == {"tests/test_tool.py": [
        "names scripts.tool, which imports runtimeonly: changed dependency runtimeonly"]}


def test_an_installed_distributions_import_name_finds_its_importers(dep_repo, monkeypatch):
    mod, root = dep_repo
    _bump(root, "fancy-dist", "1.0.0", "2.0.0")
    assert set(_select(mod, ["uv.lock"])) == {"tests/test_reads_pyproject.py"}
    monkeypatch.setattr(mod, "_installed", lambda: {"fancymod": ["Fancy-Dist"], "other": ["x"]})
    assert _select(mod, ["uv.lock"]) == {"tests/test_fancy.py": [
        "imports localm.fancy, which imports fancy-dist: changed dependency fancy-dist"]}


def test_cli_a_locked_bump_is_a_targeted_selection(dep_repo):
    _, root = dep_repo
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    out = _run_cli(root, "--files", "uv.lock", "--why")
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [
        "tests/test_server.py  # imports localm.server, which imports webkit-srv: "
        "changed dependency webkit-srv"]
    assert "1 of 16 test files affected by 1 changed file(s)" in out.stderr


_LAZY_LOCK = """
[[package]]
name = "audiolib"
version = "3.1.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "librosa"
version = "0.11.0"
source = { registry = "https://pypi.org/simple" }
dependencies = [
    { name = "audiolib" },
]

[[package]]
name = "soundy"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "whisperish"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }
"""

_LAZY_FILES = {
    "localm/music.py": 'SHIPPED = ("librosa>=0.11", "numpyish")\n',
    "localm/audio.py": ('import importlib\n\n_MODULE = "soundy"\n\n\n'
                        "def load():\n    return importlib.import_module(_MODULE)\n"),
    "localm/plugins/builtin/voicey/plugin.toml": (
        '[plugin]\nname = "voicey"\nrequires_extras = ["voice"]\n'),
    "localm/plugins/builtin/voicey/plug.py": "def register():\n    return 'voicey'\n",
    "localm/coder.py": "def run():\n    return 'coder'\n",
    "tests/test_music.py": "import localm.music\n\n\ndef test_music():\n    assert localm.music\n",
    "tests/test_audio.py": "import localm.audio\n\n\ndef test_audio():\n    assert localm.audio\n",
    "tests/test_voicey.py": ("import localm.plugins.builtin.voicey.plug\n\n\n"
                             "def test_voicey():\n    assert localm.plugins.builtin.voicey.plug\n"),
    "tests/test_coder.py": "import localm.coder\n\n\ndef test_coder():\n    assert localm.coder\n",
}


@pytest.fixture
def lazy_repo(dep_repo):
    """dep_repo plus runtime dependencies no module imports by name: librosa
    (and audiolib under it), spelled in a requirement literal of
    localm/music.py; soundy, imported through a module-level string; and
    whisperish, declared by the voice extra a plugin manifest requires. A
    coder module and its test use none of them. Committed."""
    mod, root = dep_repo
    _edit(root, "pyproject.toml", 'pdf = ["pdfkit2>=2"]',
          'pdf = ["pdfkit2>=2"]\nhf = ["librosa>=0.11", "soundy>=1"]\nvoice = ["whisperish>=1"]')
    with (root / "uv.lock").open("a", encoding="utf-8") as fh:
        fh.write(_LAZY_LOCK)
    for rel, src in _LAZY_FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "lazily used dependencies")
    return mod, root


def test_a_lock_change_moving_only_a_package_spelled_in_a_string_selects_its_users_tests(lazy_repo):
    mod, root = lazy_repo
    _bump(root, "librosa", "0.11.0", "1.0.1")
    assert _select(mod, ["uv.lock"]) == {"tests/test_music.py": [
        "imports localm.music, which names librosa in a string literal: changed dependency librosa"]}
    assert "tests/test_coder.py" not in _select(mod, ["uv.lock"], depth=1)


def test_a_test_file_is_searched_for_a_package_only_when_it_has_the_name_somewhere(lazy_repo, monkeypatch):
    mod, root = lazy_repo
    (root / "tests" / "test_coder.py").write_text("NAME = 'LibRosa'\n", encoding="utf-8")
    _bump(root, "librosa", "0.11.0", "1.0.1")
    texts = _searched(mod, monkeypatch, "_names_in_a_string")
    assert _select(mod, ["uv.lock"])["tests/test_coder.py"] == ["names librosa: changed dependency librosa"]
    assert [text for text in texts if text] == ["NAME = 'LibRosa'\n"]


def test_a_removed_package_selects_the_tests_of_the_package_that_dropped_it(lazy_repo):
    mod, root = lazy_repo
    _edit(root, "uv.lock", '[[package]]\nname = "audiolib"\nversion = "3.1.0"\n'
          'source = { registry = "https://pypi.org/simple" }\n\n', "")
    _edit(root, "uv.lock", 'dependencies = [\n    { name = "audiolib" },\n]\n', "")
    _bump(root, "librosa", "0.11.0", "1.0.1")
    py = (root / "pyproject.toml").read_text(encoding="utf-8")
    changed, _, _ = mod.dependency_change(py, py, _git(root, "show", "HEAD:uv.lock"),
                                          (root / "uv.lock").read_text(encoding="utf-8"))
    assert changed == {"audiolib", "librosa"}
    assert _select(mod, ["uv.lock"]) == {"tests/test_music.py": [
        "imports localm.music, which names librosa in a string literal: changed dependency librosa"]}


def test_a_transitive_bump_selects_the_tests_of_the_lazily_used_package_above_it(lazy_repo):
    mod, root = lazy_repo
    _bump(root, "audiolib", "3.1.0", "3.2.0")
    assert _select(mod, ["uv.lock"]) == {"tests/test_music.py": [
        "imports localm.music, which names librosa in a string literal: "
        "dependency librosa (it depends on a changed package)"]}


def test_a_package_imported_through_a_string_selects_the_tests_of_its_importer(lazy_repo):
    mod, root = lazy_repo
    _bump(root, "soundy", "1.0.0", "1.1.0")
    assert _select(mod, ["uv.lock"]) == {"tests/test_audio.py": [
        "imports localm.audio, which names soundy in a string literal: changed dependency soundy"]}


def test_a_package_of_an_extra_a_plugin_manifest_requires_selects_the_plugins_tests(lazy_repo):
    mod, root = lazy_repo
    _bump(root, "whisperish", "1.0.0", "1.1.0")
    assert _select(mod, ["uv.lock"]) == {"tests/test_voicey.py": [
        "imports localm.plugins.builtin.voicey.plug, which is in a plugin that requires the voice "
        "extra, which declares whisperish: changed dependency whisperish"]}


def test_a_dependency_most_tests_reach_stays_wide_and_is_named(lazy_repo):
    mod, root = lazy_repo
    _edit(root, "pyproject.toml", '"Fancy-Dist>=1"]', '"Fancy-Dist>=1", "heavynum>=1"]')
    with (root / "uv.lock").open("a", encoding="utf-8") as fh:
        fh.write('\n[[package]]\nname = "heavynum"\nversion = "1.0.0"\n'
                 'source = { registry = "https://pypi.org/simple" }\n')
    (root / "localm" / "core.py").write_text("import heavynum\n", encoding="utf-8")
    for i in range(8):
        (root / "tests" / f"test_heavy_{i}.py").write_text(
            "import localm.core\n\n\ndef test_heavy():\n    assert localm.core\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a dependency most tests reach")
    _bump(root, "heavynum", "1.0.0", "2.0.0")
    selected = _select(mod, ["uv.lock"])
    assert set(selected) == {f"tests/test_heavy_{i}.py" for i in range(8)}
    out = _run_cli(root, "--files", "uv.lock")
    assert out.returncode == 3, out.stderr
    assert "8 of 28 test files affected" in out.stderr
    assert "dependency heavynum selects 8 of 28 test files" in out.stderr


def test_an_unparsable_lock_stays_wide_and_names_no_dependency(lazy_repo):
    mod, root = lazy_repo
    (root / "uv.lock").write_text("[[package\n", encoding="utf-8")
    selected = _select(mod, ["uv.lock"])
    assert set(selected) == set(mod.Graph().test_files)
    assert all(r == ["every test file: uv.lock changed"] for r in selected.values())
    out = _run_cli(root, "--files", "uv.lock")
    assert out.returncode == 3, out.stderr
    assert "20 of 20 test files affected" in out.stderr
    assert "dependency " not in out.stderr


@pytest.mark.parametrize("source, expected", [
    ('X = "librosa"', {"librosa"}),
    ('X = ("mir_eval; sys_platform != \'win32\'", "open-clip-torch>=3")', {"mir-eval", "open-clip-torch"}),
    ('X = "uv[tools]==0.9"', {"uv"}),
    ('X = "uv pip install"', set()),
    ('X = "Error: librosa"', set()),
    ('X = "localm.config"', {"localm-config"}),
    ("X = (", set()),
])
def test_named_distributions_reads_whole_names_and_requirements_only(source, expected):
    assert _load().named_distributions(source) == expected


# --------------------------------------------------------------------------- #
#  The real tree                                                              #
# --------------------------------------------------------------------------- #

def test_real_tree_change_to_the_motivating_route_selects_its_test():
    mod = _load()
    selected = mod.select(["localm/plugins/gui/routes/comfy.py"], mod.Graph())
    assert "names route /api/comfy/managed-status" in selected["tests/test_managed_comfy_s5_gui.py"]


def test_real_tree_changed_files_answers():
    mod = _load()
    changed, base = mod.changed_files("origin/master")
    assert isinstance(changed, list) and base


def test_real_tree_dependency_files_parse_and_the_dev_extra_is_not_runtime():
    mod = _load()
    py = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    changed, affected, runtime = mod.dependency_change(py, py, lock, lock)
    assert changed == set() and affected == set()
    assert {"uvicorn", "fastapi", "pypdf", "playwright"} <= runtime
    assert "ruff" not in runtime and "zizmor" not in runtime


def test_real_tree_a_locked_uvicorn_bump_is_a_targeted_selection(monkeypatch):
    mod = _load()
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    entry = re.search(r'name = "uvicorn"\nversion = "[^"]+"', lock).group(0)
    bumped = lock.replace(entry, 'name = "uvicorn"\nversion = "999.0.0"')
    real_read = mod._read
    monkeypatch.setattr(mod, "_read", lambda rel: bumped if rel == "uv.lock" else real_read(rel))
    monkeypatch.setattr(mod, "_read_at", lambda ref, rel: real_read(rel))
    graph = mod.Graph()
    selected = mod.select(["uv.lock"], graph)
    assert "imports localm.portmux, which imports uvicorn: changed dependency uvicorn" in \
        selected["tests/test_portmux_redirect.py"]
    assert len(selected) <= 0.25 * len(graph.test_files)


_MODULE_FACADE_FILES = {
    "localm/__init__.py": "",
    "localm/rag/__init__.py": "from localm.rag.store import Collection\n",
    "localm/rag/store.py": "from localm.rag._store.cache import Collection\n",
    "localm/rag/_store/__init__.py": "",
    "localm/rag/_store/cache.py": ("from localm.rag.chunk import chunk_text\n\n\n"
                                   "class Collection:\n    pass\n"),
    "localm/rag/chunk.py": "def chunk_text(text):\n    return [text]\n",
    "localm/plugins/__init__.py": "",
    "localm/plugins/rag.py": "from localm.rag import store\n",
    "tests/conftest.py": "",
    "tests/test_store_import.py": "import localm.rag.store\n",
    "tests/test_store_caller.py": "import localm.plugins.rag\n",
    "tests/test_store_patch.py": (
        "def test_patch(monkeypatch):\n"
        "    monkeypatch.setattr('localm.rag.store.Collection', object)\n"),
    "tests/test_none.py": "def test_none():\n    assert True\n",
}


@pytest.fixture
def module_facade_repo(tmp_path, monkeypatch):
    """A committed throwaway checkout holding a re-export facade module."""
    for rel, src in _MODULE_FACADE_FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    mod = _load()
    monkeypatch.setattr(mod, "REPO", tmp_path)
    return mod, tmp_path


def test_a_change_behind_a_reexport_module_counts_as_a_change_to_the_module(
        module_facade_repo):
    mod, _ = module_facade_repo
    at_zero = _select(mod, ["localm/rag/_store/cache.py"])
    assert "imports localm.rag.store" in at_zero["tests/test_store_import.py"]
    assert at_zero["tests/test_store_patch.py"] == ["names localm.rag.store"]
    assert "tests/test_store_caller.py" not in at_zero
    at_one = _select(mod, ["localm/rag/_store/cache.py"], depth=1)
    assert at_one["tests/test_store_caller.py"] == [
        "imports localm.plugins.rag (1 hop(s) from a change)"]
    assert "tests/test_none.py" not in at_one
    assert mod._REEXPORT_MODULE_FACADES == {"localm.rag.store": "localm.rag._store"}


def test_a_reexport_module_counts_as_importing_what_its_package_imports(
        module_facade_repo):
    mod, _ = module_facade_repo
    at_zero = _select(mod, ["localm/rag/chunk.py"])
    assert "tests/test_store_import.py" not in at_zero
    at_one = _select(mod, ["localm/rag/chunk.py"], depth=1)
    assert at_one["tests/test_store_import.py"] == [
        "imports localm.rag.store (1 hop(s) from a change)"]
    assert "tests/test_store_caller.py" not in at_one
    assert "tests/test_none.py" not in at_one


# --------------------------------------------------------------------------- #
#  Tests that read a whole source tree                                        #
# --------------------------------------------------------------------------- #

_SCANNER_BODY = "def test_it():\n    assert True\n"
_SCANNER_FILES = {
    "tests/test_check_pins.py": _SCANNER_BODY,
    "tests/test_native_fault_debug_log_hint.py": _SCANNER_BODY,
    "tests/test_debug_scrub.py": _SCANNER_BODY,
    "tests/test_ci_runner_files.py": _SCANNER_BODY,
    "tests/test_bugreport.py": _SCANNER_BODY,
    "tests/test_merge_policy.py": _SCANNER_BODY,
}


@pytest.fixture
def scanner_repo(repo):
    mod, root = repo
    for rel, src in _SCANNER_FILES.items():
        (root / rel).write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "scanners")
    return mod, root


def test_a_new_localm_module_selects_the_tests_that_read_every_localm_file(scanner_repo):
    mod, root = scanner_repo
    (root / "localm" / "x").mkdir()
    (root / "localm" / "x" / "y.py").write_text("PIN = 1\n", encoding="utf-8")
    selected = _select(mod, ["localm/x/y.py"])
    assert selected["tests/test_check_pins.py"] == [
        "greps every tracked localm/*.py for pin-shaped constants under localm/*.py: "
        "localm/x/y.py changed"]
    assert "tests/test_native_fault_debug_log_hint.py" not in selected
    assert "tests/test_debug_scrub.py" not in selected
    assert "tests/test_ci_runner_files.py" not in selected


def test_a_scanner_is_selected_by_the_folder_it_reads_and_by_nothing_else(scanner_repo):
    mod, _ = scanner_repo
    inference = _select(mod, ["localm/inference/z.py"])
    assert "tests/test_native_fault_debug_log_hint.py" in inference
    assert "tests/test_check_pins.py" in inference
    assert "tests/test_native_fault_debug_log_hint.py" not in _select(mod, ["localm/b.py"])
    assert "tests/test_debug_scrub.py" in _select(mod, ["tests/test_new_one.py"])
    assert "tests/test_ci_runner_files.py" in _select(mod, ["scripts/tool.py"])
    assert "tests/test_check_pins.py" not in _select(mod, ["localm/static/index.html"])


def test_a_scanner_of_a_non_python_folder_is_selected_by_a_new_file_there(scanner_repo):
    mod, _ = scanner_repo
    docs = _select(mod, ["docs/new-page.md"])
    assert docs["tests/test_bugreport.py"] == ["reads every docs page under docs/*: docs/new-page.md changed"]
    assert "tests/test_check_pins.py" not in docs
    assert "tests/test_bugreport.py" not in _select(mod, ["localm/docs.py"])


def test_a_scanner_of_every_file_is_selected_by_any_change(scanner_repo):
    mod, _ = scanner_repo
    for rel in ("README.md", "localm/x/y.py", ".github/workflows/ci.yml"):
        assert "tests/test_merge_policy.py" in _select(mod, [rel]), rel


def test_a_scanner_missing_from_the_checkout_is_not_invented(repo):
    mod, _ = repo
    assert set(_select(mod, ["localm/x/y.py"])).isdisjoint(mod._TREE_SCANNERS)


def test_real_tree_a_new_localm_module_selects_the_pin_scan_and_stays_targeted():
    mod = _load()
    graph = mod.Graph()
    selected = mod.select(["localm/media/native_workflows.py", "localm/media/comfy_import.py"], graph)
    assert "tests/test_check_pins.py" in selected
    assert len(selected) <= 0.25 * len(graph.test_files)


@pytest.mark.parametrize("changed", [
    "localm/rag/bm25.py", "localm/rag/_store/search.py", "localm/rag/rerank.py"])
def test_real_tree_a_change_to_the_search_selects_the_recorded_gates(changed):
    mod = _load()
    graph = mod.Graph()
    assert "tests/test_rag_rerank_replay.py" in mod.select([changed], graph)


def test_a_test_of_the_tools_is_selected_by_the_tools_alone(repo):
    """tests/test_merge_policy.py is one of TOOL_TESTS: localm's names in it are samples."""
    mod, root = repo
    (root / "tests/test_merge_policy.py").write_text(
        "import tool\n\n\ndef test_policy():\n    assert 'localm.b' and 'index.html'\n", encoding="utf-8")
    _git(root, "add", "-A")
    own = "tests/test_merge_policy.py"
    assert own in mod.TOOL_TESTS
    for changed in (["localm/b.py"], ["localm/static/index.html"]):
        assert own in _by_file(mod, changed) and own not in _select(mod, changed), changed
    for changed in (["scripts/tool.py"], ["localm/b.py", "scripts/tool.py"], [own]):
        assert own in _select(mod, changed), changed


def test_a_changed_tool_of_the_coder_selects_the_tests_that_call_it_by_name(repo):
    """The agent calls tool_find by "find", so its test imports nothing of the module; test_word only says find."""
    mod, root = repo
    tools = root / "localm/plugins/coder/tools/files.py"
    tools.parent.mkdir(parents=True)
    source = ("def _walk(folder):\n    return [folder]\n\n\ndef tool_find(folder):\n    return _walk(folder)\n\n\n"
              "def tool_show(file):\n    return file\n")
    tools.write_text(source, encoding="utf-8")
    for name, text in (("find", 'agent.call("find", {})'), ("show", "agent.call('show', {})"), ("word", "find = 'a find'")):
        (root / f"tests/test_{name}.py").write_text(f"def test_{name}(agent):\n    {text}\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "tools")
    for changed, tests in ((source.replace("return [folder]", "return [folder, folder]"), {"tests/test_find.py"}),
                           (source.replace("return file", "return [file]"), {"tests/test_show.py"})):
        tools.write_text(changed, encoding="utf-8")
        selected = _select(mod, ["localm/plugins/coder/tools/files.py"])
        assert {t for t in selected if t.endswith(("_find.py", "_show.py", "_word.py"))} == tests
        assert all(why[0].startswith("calls the coder's tool ") for t, why in selected.items() if t in tests)


def test_a_scan_is_what_is_left_when_the_definitions_drop_the_import(repo, monkeypatch):
    """test_b imports localm/b.py and looks through localm/: a new definition nothing uses leaves the scan."""
    mod, root = repo
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {"tests/test_b.py": (("localm/*.py",), "reads all")})
    changed = root / "localm/b.py"
    changed.write_text(_FILES["localm/b.py"] + "\n\ndef added():\n    return 2\n", encoding="utf-8")
    scanned = set()
    selected = mod.select(["localm/b.py"], mod.Graph(), scanned=scanned)
    assert scanned == {"tests/test_b.py"}
    assert selected["tests/test_b.py"] == ["reads all under localm/*.py: localm/b.py changed"]
    changed.write_text("def func():\n    return 3\n", encoding="utf-8")
    scanned = set()
    selected = mod.select(["localm/b.py"], mod.Graph(), scanned=scanned)
    assert not scanned and "imports localm.b" in selected["tests/test_b.py"]


@pytest.mark.parametrize("text,also,by_name", [
    ("def test_look():\n    assert 'b.py'\n", (), True),
    ("def test_look():\n    assert 'ab.py'\n", (), False),
    ("def test_look():\n    assert True\n", ("localm/b.py",), True),
    ("def test_look():\n    assert True\n", ("localm/a.py",), False)])
def test_a_scan_that_also_reads_the_changed_file_runs_whole(repo, monkeypatch, text, also, by_name):
    """tests/test_look.py names its judges. It is no mere scan for a file it spells or ALSO_READS gives it,
    whether the definitions of the change are read (one is added) or not (all of the module changes)."""
    mod, root = repo
    look = "tests/test_look.py"
    (root / look).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {look: (("localm/*.py",), "reads all")})
    monkeypatch.setattr(mod.judging_tests, "ALSO_READS", {look: also})
    whole = _FILES["localm/b.py"]
    for changed in (whole + "\n\ndef added():\n    return 2\n", "import os\nos.getcwd()\n" + whole):
        (root / "localm/b.py").write_text(changed, encoding="utf-8")
        for judges, found in (({look: ("test_look",)}, by_name), ({}, False)):
            monkeypatch.setattr(mod.judging_tests, "JUDGES", judges)
            selected = mod.select(["localm/b.py"], mod.Graph(), scanned=(scanned := set()))
            assert selected[look][0] == "reads all under localm/*.py: localm/b.py changed"
            assert selected[look][1:] == (["reads by its name localm/b.py, which changed"] if found else [])
            assert (look in scanned) is not found


def test_a_scan_that_spells_a_common_name_stays_a_scan(repo, monkeypatch):
    """README.md in a test is a sample more often than the file, unless ALSO_READS gives it."""
    mod, root = repo
    look = "tests/test_look.py"
    (root / look).write_text("def test_look():\n    assert 'README.md'\n", encoding="utf-8")
    _git(root, "add", "-A")
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {look: (("*",), "reads all")})
    monkeypatch.setattr(mod.judging_tests, "JUDGES", {look: ("test_look",)})
    for common, also, scan in (({"README.md": ()}, (), True), ({}, (), False), ({"README.md": ()}, ("README.md",), False)):
        monkeypatch.setattr(mod, "_READ_BY", common)
        monkeypatch.setattr(mod.judging_tests, "ALSO_READS", {look: also})
        selected = mod.select(["README.md"], mod.Graph(), scanned=(scanned := set()))
        assert look in selected and (look in scanned) is scan


def test_a_common_name_selects_only_the_tests_that_read_the_file(repo, monkeypatch):
    mod, root = repo
    (root / "tests/test_sample.py").write_text("def test_s():\n    assert 'README.md'\n", encoding="utf-8")
    _git(root, "add", "-A")
    monkeypatch.setattr(mod, "_READ_BY", {"README.md": ("tests/test_a.py", "tests/test_gone.py")})
    monkeypatch.setattr(mod, "_TREE_SCANNERS", {})
    assert _select(mod, ["README.md"]) == {"tests/test_a.py": ["reads README.md, which changed"]}
    assert "tests/test_sample.py" in _select(mod, ["docs/README.md"]), "another file of the name is looked for by it"


def test_every_test_that_names_a_common_file_in_the_checkout_is_listed():
    mod = _load()
    graph = mod.Graph()
    assert sorted({t for tests in mod._READ_BY.values() for t in tests} - set(graph.test_files)) == []
    missing = {}
    for rel, readers in mod._READ_BY.items():
        in_checkout = re.compile(r"(?:REPO\w*|_?ROOT|parents\[\d\]|parent)\)?\s*/\s*[\"']" + re.escape(rel) + r"[\"']")
        names = [t for t in graph.test_files if t not in readers and in_checkout.search(mod._read(t))
                 and not any(fnmatch.fnmatchcase(rel, p) for p in mod._TREE_SCANNERS.get(t, ((), ""))[0])]
        if names:
            missing[rel] = names
    assert missing == {}, "add them to _READ_BY in scripts/affected_tests.py"


@pytest.mark.parametrize("changed,most", [
    (["README.md"], 8), (["LICENSE"], 1), ([".github/dependabot.yml"], 2), (["docs/jobs.md"], 10), (["localm/textnorm.py"], 190),
    (["tests/test_textnorm.py"], 20)])
def test_real_tree_a_small_change_selects_few_test_files(changed, most):
    mod = _load()
    graph = mod.Graph()
    selected = mod.select(changed, graph, scanned=(scanned := set()))
    if mod.tool_change(changed, graph):
        selected = mod._without_scans(selected, scanned, changed)
    assert len(selected) <= most, sorted(selected)


def test_real_tree_every_declared_scanner_is_a_test_file():
    mod = _load()
    graph = mod.Graph()
    assert sorted(set(mod._TREE_SCANNERS) - set(graph.test_files)) == []


# --------------------------------------------------------------------------- #
#  Version bumps: VERSION, localm/__init__.py, pyproject.toml and uv.lock     #
# --------------------------------------------------------------------------- #

_VERSION_FILES = {
    "VERSION": "1.0\n",
    "localm/__init__.py": '"""Demo package."""\n__version__ = "1.0"\n',
    "tests/test_reads_version.py": (
        "from localm import __version__\n\n\ndef test_reads():\n    assert __version__\n"),
    "tests/test_names_version_file.py": "def test_names():\n    assert open('VERSION')\n",
    "tests/test_spells_version.py": "def test_spells():\n    assert '1.0' != ''\n",
    "tests/test_names_changelog.py": "def test_names():\n    assert 'CHANGELOG.md'\n",
}
_VERSION_READERS = {
    "tests/test_reads_version.py", "tests/test_names_version_file.py",
    "tests/test_spells_version.py", "tests/test_names_changelog.py",
    "tests/test_reads_pyproject.py",
}


@pytest.fixture
def version_repo(dep_repo):
    """The dependency checkout plus a VERSION file, a localm/__init__.py that
    sets __version__, and tests that read, name or spell the version."""
    mod, root = dep_repo
    for rel, src in _VERSION_FILES.items():
        (root / rel).write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "version")
    return mod, root


def _bump_all_version_files(root: Path, old: str = "1.0", new: str = "1.1") -> None:
    _edit(root, "VERSION", old, new)
    _edit(root, "localm/__init__.py", f'"{old}"', f'"{new}"')
    _edit(root, "pyproject.toml", f'version = "{old}"', f'version = "{new}"')
    _bump(root, "demo", old, new)


def _every_test(mod, selected):
    return len(selected) == len(mod.Graph().test_files)


def test_a_version_file_bump_selects_the_tests_reading_the_version_not_every_test(version_repo):
    mod, root = version_repo
    _edit(root, "VERSION", "1.0", "1.1")
    selected = _select(mod, ["VERSION"])
    assert set(selected) == _VERSION_READERS
    assert selected["tests/test_names_version_file.py"] == [
        "names VERSION: the project version changed"]
    assert selected["tests/test_spells_version.py"] == [
        "spells 1.0: the project version changed"]
    assert selected["tests/test_reads_version.py"] == [
        "reads __version__: the project version changed"]


def test_a_version_only_change_to_the_package_init_selects_the_version_readers(version_repo):
    mod, root = version_repo
    _edit(root, "localm/__init__.py", '"1.0"', '"1.1"')
    selected = _select(mod, ["localm/__init__.py"])
    assert set(selected) == _VERSION_READERS
    assert "tests/test_a.py" not in selected and "tests/test_b.py" not in selected


def test_any_other_change_to_the_package_init_still_selects_its_importers(version_repo):
    mod, root = version_repo
    _edit(root, "localm/__init__.py", '"1.0"', '"1.1"\nOTHER = 2')
    selected = _by_file(mod, ["localm/__init__.py"])
    assert "names localm" in selected["tests/test_a.py"]
    assert "tests/test_names_version_file.py" not in selected
    assert "tests/test_spells_version.py" not in selected
    assert not any("the project version changed" in why
                   for whys in selected.values() for why in whys)


def test_a_version_only_bump_of_pyproject_and_the_lock_selects_the_version_readers(version_repo):
    mod, root = version_repo
    _edit(root, "pyproject.toml", 'version = "1.0"', 'version = "1.1"')
    assert set(_select(mod, ["pyproject.toml"])) == _VERSION_READERS
    _bump(root, "demo", "1.0", "1.1")
    assert set(_select(mod, ["pyproject.toml", "uv.lock"])) == _VERSION_READERS
    assert set(_select(mod, ["uv.lock"])) == _VERSION_READERS


def test_every_file_of_a_release_bump_together_selects_the_version_readers(version_repo):
    mod, root = version_repo
    _bump_all_version_files(root)
    assert set(_select(mod, ["VERSION", "localm/__init__.py", "pyproject.toml", "uv.lock"])) \
        == _VERSION_READERS


def test_a_version_bump_beside_another_pyproject_change_affects_every_test(version_repo):
    mod, root = version_repo
    _bump_all_version_files(root)
    _edit(root, "pyproject.toml", 'addopts = "-q"', 'addopts = "-qq"')
    assert _every_test(mod, _select(mod, ["pyproject.toml", "uv.lock"]))


def test_a_version_bump_beside_another_lock_change_affects_every_test(version_repo):
    mod, root = version_repo
    _bump_all_version_files(root)
    _edit(root, "uv.lock", 'requires-python = ">=3.12"', 'requires-python = ">=3.13"')
    assert _every_test(mod, _select(mod, ["pyproject.toml", "uv.lock"]))


def test_a_version_bump_beside_a_locked_dependency_bump_keeps_the_dependency_selection(
        version_repo):
    mod, root = version_repo
    _bump_all_version_files(root)
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    selected = _select(mod, ["pyproject.toml", "uv.lock"])
    assert selected["tests/test_server.py"] == [
        "imports localm.server, which imports webkit-srv: changed dependency webkit-srv"]
    assert _VERSION_READERS <= set(selected)


def test_a_version_change_of_another_locked_package_is_still_a_dependency_change(version_repo):
    mod, root = version_repo
    _bump(root, "webkit-srv", "1.0.0", "1.1.0")
    selected = _select(mod, ["uv.lock"])
    assert set(selected) == {"tests/test_server.py"}


def test_a_locked_project_entry_that_is_not_the_editable_one_keeps_its_version_a_change(
        version_repo):
    mod, root = version_repo
    _edit(root, "uv.lock", 'source = { editable = "." }', 'source = { virtual = "." }')
    _git(root, "commit", "-qam", "virtual")
    _bump(root, "demo", "1.0", "1.1")
    assert _every_test(mod, _select(mod, ["uv.lock"]))


def test_a_pyproject_without_a_string_version_affects_every_test(version_repo):
    mod, root = version_repo
    _edit(root, "pyproject.toml", 'version = "1.0"\n', "")
    assert _every_test(mod, _select(mod, ["pyproject.toml"]))


def test_a_version_file_that_does_not_differ_from_the_base_keeps_the_name_match(version_repo):
    mod, _ = version_repo
    selected = _select(mod, ["VERSION"])
    assert selected["tests/test_names_version_file.py"] == ["names VERSION"]
    assert "tests/test_reads_version.py" not in selected


def test_a_package_init_that_does_not_differ_from_the_base_keeps_the_module_match(version_repo):
    mod, _ = version_repo
    selected = _select(mod, ["localm/__init__.py"])
    assert "names localm" in selected["tests/test_a.py"]


def test_a_version_bump_is_matched_with_its_tag_spelling_and_not_inside_longer_versions(
        version_repo):
    mod, root = version_repo
    (root / "tests/test_tag.py").write_text("def test_tag():\n    assert 'v1.0' != ''\n",
                                            encoding="utf-8")
    (root / "tests/test_longer.py").write_text(
        "def test_longer():\n    assert '1.0.5' + '11.0' + '1.0rc1' != ''\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "spellings")
    _bump_all_version_files(root)
    selected = _select(mod, ["VERSION"])
    assert "tests/test_tag.py" in selected
    assert "tests/test_longer.py" not in selected


@pytest.mark.parametrize(("old", "new", "expected"), [
    ('__version__ = "1.0"\n', '__version__ = "1.1"\n', ("1.0", "1.1")),
    ('"""Doc."""\n__version__ = "1.0"\nX = 1\n', '"""Doc."""\n__version__ = "2.0rc1"\nX = 1\n',
     ("1.0", "2.0rc1")),
    ('__version__ = "1.0"\n', '__version__ = "1.0"\n', None),
    ('__version__ = "1.0"\n', '__version__ = "1.1"\nX = 1\n', None),
    ('__version__ = "1.0"\nX = 1\n', '__version__ = "1.1"\nX = 2\n', None),
    ('__version__ = "1.0"\n', 'VERSION = "1.1"\n', None),
    ('__version__ = "1.0"\n', '__version__ = 11\n', None),
    ('__version__ = "1.0"\n', '__version__ = "1.1"\n__version__ = "1.2"\n', None),
    ('__version__ = "1.0"\n', '__version__ = (\n', None),
    ("", '__version__ = "1.1"\n', None),
    ('__version__: str = "1.0"\n', '__version__: str = "1.1"\n', None),
])
def test_init_version_change_reports_a_change_of_only_the_version_string(old, new, expected):
    assert _load().init_version_change(old, new) == expected


@pytest.mark.parametrize(("source", "expected"), [
    ("from localm import __version__\n", True),
    ("import localm\nprint(localm.__version__)\n", True),
    ("name = '__version__'\n", True),
    ("print(__version__)\n", True),
    ("x = 1\nprint(version)\n", False),
    ("def broken(:\n", False),
])
def test_references_version_finds_each_way_a_test_reads_the_version(source, expected):
    assert _load()._references_version(source) is expected


def test_a_lock_whose_project_version_is_not_a_string_affects_every_test(version_repo):
    mod, root = version_repo
    _edit(root, "uv.lock", 'name = "demo"\nversion = "1.0"', 'name = "demo"\nversion = 1')
    assert _every_test(mod, _select(mod, ["uv.lock"]))
    new_lock = _LOCK.replace('name = "demo"\nversion = "1.0"', 'name = "demo"\nversion = 1')
    assert mod.project_versions(_PYPROJECT, _PYPROJECT, _LOCK, new_lock) == set()


def test_project_versions_reports_each_side_that_changes_its_version():
    mod = _load()
    new_py = _PYPROJECT.replace('version = "1.0"', 'version = "1.1"')
    new_lock = _LOCK.replace('name = "demo"\nversion = "1.0"', 'name = "demo"\nversion = "1.1"')
    assert mod.project_versions(_PYPROJECT, new_py, _LOCK, _LOCK) == {"1.0", "1.1"}
    assert mod.project_versions(_PYPROJECT, _PYPROJECT, _LOCK, new_lock) == {"1.0", "1.1"}
    assert mod.project_versions(_PYPROJECT, _PYPROJECT, _LOCK, _LOCK) == set()
    assert mod.project_versions("", new_py, _LOCK, _LOCK) == set()
    assert mod.project_versions("[[", new_py, _LOCK, _LOCK) == set()


def test_real_tree_a_version_bump_is_a_targeted_selection(monkeypatch):
    mod = _load()
    real_read, real_read_at = mod._read, mod._read_at
    version = real_read("VERSION").strip()
    texts = {
        "VERSION": "999.0.0\n",
        "localm/__init__.py": real_read("localm/__init__.py").replace(version, "999.0.0"),
        "pyproject.toml": re.sub(r'(?m)^version = "[^"]+"', 'version = "999.0.0"',
                                 real_read("pyproject.toml"), count=1),
        "uv.lock": re.sub(r'(?m)(name = "localm"\nversion = )"[^"]+"', r'\1"999.0.0"',
                          real_read("uv.lock"), count=1),
    }
    monkeypatch.setattr(mod, "_read", lambda rel: texts.get(rel) or real_read(rel))
    monkeypatch.setattr(mod, "_read_at", lambda ref, rel: real_read_at("HEAD", rel))
    graph = mod.Graph()
    selected = mod.select(list(texts), graph)
    assert "tests/test_version.py" in selected
    assert "tests/test_updater.py" in selected
    assert "tests/test_changelog_endpoint.py" in selected
    assert 0 < len(selected) <= 0.25 * len(graph.test_files)


# --------------------------------------------------------------------------- #
#  localm/config.py: a change that only adds DEFAULT_CONFIG keys              #
# --------------------------------------------------------------------------- #

_CONFIG = (
    '"""Config."""\n'
    "import os\n\n"
    "DEFAULT_CONFIG: dict = {\n"
    "    # The first key.\n"
    '    "alpha": 1,\n'
    '    "beta": [\n'
    "        1,\n"
    "        2,\n"
    "    ],\n"
    '    "gamma": "x",\n'
    "}\n\n\n"
    "def load():\n"
    "    return dict(DEFAULT_CONFIG)\n")
_CONFIG_FILES = {
    "localm/config.py": _CONFIG,
    "localm/user.py": "from localm import config\n",
    "tests/test_config_table.py": "def test_table():\n    assert True\n",
    "tests/test_settings_form.py": "def test_form():\n    assert True\n",
    "tests/test_uses_validator.py": (
        "def test_validator(monkeypatch):\n"
        "    monkeypatch.setattr('localm.x.validate_update', None)\n"),
    "tests/test_names_schema.py": "def test_schema():\n    assert 'localm.settings_schema'\n",
    "tests/test_reads_defaults.py": (
        "from localm.config import DEFAULT_CONFIG\n\n\n"
        "def test_defaults():\n    assert DEFAULT_CONFIG\n"),
    "tests/test_names_new_key.py": "def test_key():\n    assert {'brand_new_key': 1}\n",
    "tests/test_names_longer_key.py": "def test_key():\n    assert {'brand_new_key_extra': 1}\n",
    "tests/test_imports_config.py": "import localm.config\n\n\ndef test_c():\n    assert localm.config\n",
    "tests/test_user.py": "import localm.user\n\n\ndef test_u():\n    assert localm.user\n",
}
_CONFIG_READERS = {
    "tests/test_config_table.py", "tests/test_settings_form.py", "tests/test_uses_validator.py",
    "tests/test_names_schema.py", "tests/test_reads_defaults.py",
}
_ADD_KEY = ('    "alpha": 1,\n', '    "alpha": 1,\n    # A new key.\n    "brand_new_key": True,\n')


@pytest.fixture
def config_repo(repo):
    """The base checkout plus a localm/config.py with a DEFAULT_CONFIG table, a
    module importing it, and tests that read the table, name a key, or only
    import the module."""
    mod, root = repo
    for rel, src in _CONFIG_FILES.items():
        (root / rel).write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "config")
    return mod, root


def _module_wide(selected):
    return ("imports localm.config" in selected.get("tests/test_imports_config.py", [])
            and not any("adds DEFAULT_CONFIG keys only" in why
                        for whys in selected.values() for why in whys))


def test_a_config_key_addition_selects_the_table_readers_and_the_tests_naming_the_key(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    for depth in (0, 1):
        selected = _select(mod, ["localm/config.py"], depth=depth)
        assert set(selected) == _CONFIG_READERS | {"tests/test_names_new_key.py"}, depth
    assert selected["tests/test_names_new_key.py"] == [
        "names the new key brand_new_key: localm/config.py adds DEFAULT_CONFIG keys only"]
    assert selected["tests/test_reads_defaults.py"] == [
        "names DEFAULT_CONFIG: localm/config.py adds DEFAULT_CONFIG keys only"]
    assert selected["tests/test_config_table.py"] == [
        "a config or settings test: localm/config.py adds DEFAULT_CONFIG keys only"]


def test_a_changed_config_default_selects_every_importer(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", '"alpha": 1,', '"alpha": 2,')
    selected = _by_file(mod, ["localm/config.py"], depth=1)
    assert _module_wide(selected)
    assert "tests/test_user.py" in selected


def test_a_changed_config_default_needs_the_tests_of_that_key_and_the_table_readers(config_repo):
    mod, root = config_repo
    (root / "tests/test_names_alpha.py").write_text("def test_a():\n    assert {'alpha': 1}\n", encoding="utf-8")
    (root / "localm/user.py").write_text("from localm import config\n\n\ndef first():\n    return config.load()['alpha']\n", encoding="utf-8")
    (root / "tests/test_first.py").write_text("from localm.user import first\n\n\ndef test_a():\n    assert first()\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "readers")
    _edit(root, "localm/config.py", '"alpha": 1,', '"alpha": 2,')
    selected = _select(mod, ["localm/config.py"], depth=1)
    assert "tests/test_first.py" in selected and "tests/test_imports_config.py" not in selected
    assert "tests/test_reads_defaults.py" in selected


def test_a_test_of_another_definition_of_the_module_is_not_needed(repo):
    mod, root = repo
    (root / "localm/b.py").write_text("def func():\n    return 1\n\n\ndef other():\n    return 2\n", encoding="utf-8")
    (root / "tests/test_other.py").write_text("from localm.b import other\n\n\ndef test_o():\n    assert other() == 2\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "two")
    (root / "localm/b.py").write_text("def func():\n    return 3\n\n\ndef other():\n    return 2\n", encoding="utf-8")
    selected = _select(mod, ["localm/b.py"])
    assert {"tests/test_b.py", "tests/test_patch.py"} <= set(selected) and "tests/test_other.py" not in selected
    assert "tests/test_other.py" in _by_file(mod, ["localm/b.py"])


def test_a_removed_config_key_selects_every_importer(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", '    "gamma": "x",\n', "")
    assert _module_wide(_by_file(mod, ["localm/config.py"]))
    _edit(root, "localm/config.py", *_ADD_KEY)
    assert _module_wide(_by_file(mod, ["localm/config.py"]))


def test_a_code_change_in_the_config_module_selects_every_importer(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", "return dict(DEFAULT_CONFIG)", "return DEFAULT_CONFIG")
    assert _module_wide(_by_file(mod, ["localm/config.py"]))
    _edit(root, "localm/config.py", *_ADD_KEY)
    assert _module_wide(_by_file(mod, ["localm/config.py"]))


def test_a_config_key_added_beside_a_changed_default_selects_every_importer(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    _edit(root, "localm/config.py", '"gamma": "x",', '"gamma": "y",')
    assert _module_wide(_by_file(mod, ["localm/config.py"]))


def test_a_config_key_addition_beside_another_change_keeps_that_changes_selection(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    _edit(root, "localm/b.py", "return 1", "return 2")
    selected = _select(mod, ["localm/config.py", "localm/b.py"])
    assert set(selected) == _CONFIG_READERS | {"tests/test_names_new_key.py", "tests/test_b.py",
                                               "tests/test_patch.py"}


def test_the_config_readers_never_make_max_share_leave_out_another_changes_importer(config_repo):
    mod, root = config_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    _edit(root, "localm/b.py", "return 1", "return 2")
    graph = mod.Graph()
    assert len(graph.test_files) == 19
    held = {}
    selected = mod._by_file(["localm/config.py", "localm/b.py"], graph, depth=1, max_share=0.45, held=held)
    assert selected["tests/test_a.py"] == ["imports localm.a (1 hop(s) from a change)"]
    assert held == {}
    assert _CONFIG_READERS <= set(selected)


def test_a_config_key_addition_already_committed_is_seen_from_its_base(config_repo):
    mod, root = config_repo
    base = _git(root, "rev-parse", "HEAD").strip()
    _edit(root, "localm/config.py", *_ADD_KEY)
    _git(root, "commit", "-qam", "key")
    selected = _select(mod, ["localm/config.py"], base_ref=base)
    assert "tests/test_names_new_key.py" in selected
    assert "tests/test_imports_config.py" not in selected
    assert _module_wide(_by_file(mod, ["localm/config.py"]))


_ADDED_INSIDE = _CONFIG.replace('    "gamma": "x",\n', '    "gamma": "x",\n    # New.\n    "delta": 0,\n')


@pytest.mark.parametrize(("old", "new", "expected"), [
    (_CONFIG, _ADDED_INSIDE, {"delta"}),
    (_CONFIG, _CONFIG.replace("    # The first key.\n", '    "zeta": None,\n    # The first key.\n'),
     {"zeta"}),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": 0,\n    "eps": {\n        "a": 1,\n    },\n}\n'),
     {"delta", "eps"}),
    (_CONFIG, _CONFIG, None),
    (_CONFIG, _CONFIG.replace("    # The first key.\n", "    # The first key.\n    # More.\n"), None),
    (_CONFIG, _CONFIG.replace("# The first key.", "# The first setting."), None),
    (_CONFIG, _CONFIG.replace('"""Config."""', '"""Config module."""'), None),
    (_CONFIG, _CONFIG.replace("import os\n", "import os\n# A comment.\n"), None),
    (_CONFIG, _ADDED_INSIDE.replace("import os\n", "import os\nimport re\n"), None),
    (_CONFIG, _ADDED_INSIDE.replace("# The first key.", "# The first setting."), None),
    (_CONFIG, _ADDED_INSIDE.replace("import os\n", "import os\n# A comment.\n"), None),
    (_CONFIG, _ADDED_INSIDE.replace("def load():", "def load():  # Reads the table."), None),
    (_CONFIG, _CONFIG.replace("        2,\n", "        2,\n        3,\n"), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "alpha": 5,\n}\n'), None),
    (_CONFIG, _CONFIG.replace('    "gamma": "x",\n', '    "delta": 0,\n    "gamma": "x",\n'), {"delta"}),
    (_CONFIG, _CONFIG.replace('    "alpha": 1,\n', "").replace('    "gamma": "x",\n',
                                                                '    "gamma": "x",\n    "alpha": 1,\n'),
     None),
    (_CONFIG, _CONFIG.replace("}\n", '    **OTHER,\n    "delta": 0,\n}\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": 0,\n}\nDEFAULT_CONFIG = {}\n'), None),
    (_CONFIG, _CONFIG.replace('    "gamma": "x",\n', '    "gamma": "x",\n    "delta": 0,\n}\nX = 1\nY = {\n'),
     None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": (\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": {"a": [1, -2.5, None, (True, "x")]},\n}\n'),
     {"delta"}),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": (OTHER := ()),\n}\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": os.getcwd(),\n}\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": OTHER,\n}\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": [OTHER],\n}\n'), None),
    (_CONFIG, _CONFIG.replace("}\n", '    "delta": lambda: 0,\n}\n'), None),
    ("", _ADDED_INSIDE, None),
    (_CONFIG.replace("DEFAULT_CONFIG: dict = {", "DEFAULT_CONFIG = dict({").replace("}\n\n\n", "})\n\n\n"),
     _ADDED_INSIDE.replace("DEFAULT_CONFIG: dict = {", "DEFAULT_CONFIG = dict({").replace("}\n\n\n", "})\n\n\n"),
     None),
])
def test_config_key_additions_reports_only_a_pure_key_addition(old, new, expected):
    assert _load().config_key_additions(old, new) == expected


def test_config_key_additions_reads_crlf_and_lf_texts_alike():
    crlf = _ADDED_INSIDE.replace("\n", "\r\n")
    assert _load().config_key_additions(_CONFIG, crlf) == {"delta"}


def test_real_tree_a_config_key_addition_is_a_targeted_selection(monkeypatch):
    mod = _load()
    real_read, real_read_at = mod._read, mod._read_at
    anchor = '    "plugins_enabled": [],\n'
    source = real_read("localm/config.py")
    assert source.count(anchor) == 1
    added = source.replace(anchor, anchor + "    # A new key.\n    \"selector_probe_key\": False,\n")
    monkeypatch.setattr(mod, "_read", lambda rel: added if rel == "localm/config.py" else real_read(rel))
    monkeypatch.setattr(mod, "_read_at", lambda ref, rel: real_read_at("HEAD", rel))
    graph = mod.Graph()
    selected = mod.select(["localm/config.py"], graph, depth=1, base_ref="HEAD", max_share=0.25)
    assert "tests/test_settings_schema.py" in selected
    assert "tests/test_config_validation.py" in selected
    assert "tests/test_config_schema_endpoint.py" in selected
    assert "tests/test_outbound_call_sites_contract.py" in selected
    assert "tests/test_check_hygiene.py" not in selected
    assert 0 < len(selected) <= 0.25 * len(graph.test_files)
    changed = source.replace('"plugins_enabled": [],', '"plugins_enabled": ["chat"],')
    monkeypatch.setattr(mod, "_read", lambda rel: changed if rel == "localm/config.py" else real_read(rel))
    every = mod._by_file(["localm/config.py"], graph, depth=1)
    assert len(every) > 0.25 * len(graph.test_files)
    url = source.replace('"bugreport_upload_url": "', '"bugreport_upload_url": "x', 1)
    assert url != source
    monkeypatch.setattr(mod, "_read", lambda rel: url if rel == "localm/config.py" else real_read(rel))
    selected = mod.select(["localm/config.py"], graph, depth=1)
    assert "tests/test_config_validation.py" in selected and len(selected) < 0.6 * len(every)


# --------------------------------------------------------------------------- #
#  A settings_schema.py change that only adds SettingField entries            #
# --------------------------------------------------------------------------- #

_SCHEMA = (
    '"""Schema."""\n'
    "from dataclasses import dataclass\n\n"
    'LEVELS = ["a", "b"]\n\n\n'
    "@dataclass\n"
    "class SettingField:\n"
    "    key: str\n"
    "    label: str = ''\n"
    "    options: list | None = None\n\n\n"
    "CORE_FIELDS: list = [\n"
    "    # The first entry.\n"
    '    SettingField("alpha", "Alpha", options=LEVELS),\n'
    "    SettingField(\n"
    '        "beta",\n'
    '        "Beta",\n'
    "    ),\n"
    "]\n\n\n"
    "def fields():\n"
    "    return list(CORE_FIELDS)\n")
_SCHEMA_FILES = {
    "localm/settings_schema.py": _SCHEMA,
    "localm/uses_schema.py": "from localm import settings_schema\n",
    "tests/test_imports_schema.py": (
        "from localm import uses_schema\n\n\ndef test_s():\n    assert uses_schema\n"),
    "tests/test_names_schema_key.py": "def test_key():\n    assert {'schema_probe_key': 1}\n",
}
_ADD_ENTRY = ('    SettingField("alpha", "Alpha", options=LEVELS),\n',
              '    SettingField("alpha", "Alpha", options=LEVELS),\n    # A new entry.\n'
              '    SettingField("schema_probe_key", "Probe", options=LEVELS),\n')
_SCHEMA_LABEL = "localm/settings_schema.py adds SettingField entries only"
_D5B_KEYS = ("coder_background_servers", "coder_background_jobs_per_run",
             "coder_background_jobs_per_server")


@pytest.fixture
def schema_repo(config_repo):
    """The config checkout plus a localm/settings_schema.py with a CORE_FIELDS
    list, a module importing it, and a test that only imports it and one that
    names a key."""
    mod, root = config_repo
    for rel, src in _SCHEMA_FILES.items():
        (root / rel).write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "schema")
    return mod, root


def _schema_wide(selected):
    return ("tests/test_imports_schema.py" in selected
            and not any(_SCHEMA_LABEL in why for whys in selected.values() for why in whys))


def test_a_settings_entry_addition_selects_the_table_readers_and_the_tests_naming_the_key(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", *_ADD_ENTRY)
    for depth in (0, 1):
        selected = _select(mod, ["localm/settings_schema.py"], depth=depth)
        assert set(selected) == _CONFIG_READERS | {"tests/test_names_schema_key.py"}, depth
    assert selected["tests/test_names_schema_key.py"] == [
        f"names the new key schema_probe_key: {_SCHEMA_LABEL}"]
    assert selected["tests/test_config_table.py"] == [f"a config or settings test: {_SCHEMA_LABEL}"]
    assert "tests/test_imports_schema.py" not in selected


def test_a_changed_settings_entry_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", '"Alpha", options', '"Alpha two", options')
    assert _schema_wide(_by_file(mod, ["localm/settings_schema.py"], depth=1))
    _edit(root, "localm/settings_schema.py", '    SettingField("alpha", "Alpha two", options=LEVELS),\n',
          '    SettingField("alpha", "Alpha two", options=LEVELS),\n'
          '    SettingField("schema_probe_key", "Probe", options=LEVELS),\n')
    assert _schema_wide(_by_file(mod, ["localm/settings_schema.py"], depth=1))


def test_a_settings_entry_added_beside_an_added_import_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", *_ADD_ENTRY)
    _edit(root, "localm/settings_schema.py", "from dataclasses import dataclass\n",
          "import os\nfrom dataclasses import dataclass\n")
    selected = _by_file(mod, ["localm/settings_schema.py"], depth=1)
    assert _schema_wide(selected)


def test_a_settings_entry_added_beside_a_function_change_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", *_ADD_ENTRY)
    _edit(root, "localm/settings_schema.py", "return list(CORE_FIELDS)", "return CORE_FIELDS")
    assert _schema_wide(_by_file(mod, ["localm/settings_schema.py"], depth=1))


def test_a_removed_settings_entry_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", '    SettingField("alpha", "Alpha", options=LEVELS),\n', "")
    assert _schema_wide(_by_file(mod, ["localm/settings_schema.py"], depth=1))


def test_an_unparseable_settings_schema_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/settings_schema.py", *_ADD_ENTRY)
    _edit(root, "localm/settings_schema.py", "return list(CORE_FIELDS)", "return list(CORE_FIELDS")
    assert _schema_wide(_by_file(mod, ["localm/settings_schema.py"], depth=1))


def test_a_config_key_and_a_settings_entry_addition_together_stay_targeted(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    _edit(root, "localm/settings_schema.py", *_ADD_ENTRY)
    selected = _select(mod, ["localm/config.py", "localm/settings_schema.py"], depth=1)
    assert set(selected) == _CONFIG_READERS | {"tests/test_names_new_key.py",
                                               "tests/test_names_schema_key.py"}
    assert "tests/test_imports_schema.py" not in selected
    assert "tests/test_imports_config.py" not in selected


def test_a_config_key_addition_beside_a_changed_settings_entry_selects_every_importer(schema_repo):
    mod, root = schema_repo
    _edit(root, "localm/config.py", *_ADD_KEY)
    _edit(root, "localm/settings_schema.py", '"Beta",', '"Beta two",')
    selected = _by_file(mod, ["localm/config.py", "localm/settings_schema.py"], depth=1)
    assert _schema_wide(selected)
    assert "tests/test_imports_config.py" not in selected


def test_the_coder_background_job_settings_shape_is_a_targeted_selection(schema_repo):
    mod, root = schema_repo
    (root / "tests/test_names_job_keys.py").write_text(
        f"def test_k():\n    assert {list(_D5B_KEYS)!r}\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "job keys test")
    entries = "".join(f'    SettingField("{k}", "Job {i}", options=LEVELS),\n'
                      for i, k in enumerate(_D5B_KEYS))
    keys = "".join(f'    "{k}": {i},\n' for i, k in enumerate(_D5B_KEYS))
    _edit(root, "localm/settings_schema.py", "]\n\n\ndef fields", entries + "]\n\n\ndef fields")
    _edit(root, "localm/config.py", '    "gamma": "x",\n', '    "gamma": "x",\n' + keys)
    for depth in (0, 1):
        selected = _select(mod, ["localm/config.py", "localm/settings_schema.py"], depth=depth)
        assert set(selected) == _CONFIG_READERS | {"tests/test_names_job_keys.py"}, depth
    assert len(selected["tests/test_names_job_keys.py"]) == 6
    assert _SCHEMA_LABEL in "".join(selected["tests/test_names_job_keys.py"])


_ADDED_ENTRY_SCHEMA = _SCHEMA.replace(*(_ADD_ENTRY[0], _ADD_ENTRY[1]))


@pytest.mark.parametrize(("old", "new", "expected"), [
    (_SCHEMA, _ADDED_ENTRY_SCHEMA, {"schema_probe_key"}),
    (_SCHEMA, _SCHEMA.replace("    # The first entry.\n", '    SettingField("zeta", "Z"),\n    # The first entry.\n'),
     {"zeta"}),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField(key="omega", label="O"),\n]\n\n\ndef'),
     {"omega"}),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField(\n        "m",\n        "M",\n    ),\n    SettingField("n", "N"),\n]\n\n\ndef'),
     {"m", "n"}),
    (_SCHEMA, _SCHEMA, None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace("# The first entry.", "# The first."), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace('"""Schema."""', '"""Schema module."""'), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace("LEVELS = [", "OTHER = 1\nLEVELS = ["), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace('["a", "b"]', '["a", "c"]'), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace("def fields():", "def fields(x=1):"), None),
    (_SCHEMA, _SCHEMA.replace('"Beta",', '"Beta two",'), None),
    (_SCHEMA, _SCHEMA.replace('"Alpha"', '"Alpha two"').replace(
        "]\n\n\ndef", '    SettingField("n", "N"),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace('    SettingField("alpha", "Alpha", options=LEVELS),\n', ""), None),
    (_SCHEMA, _SCHEMA.replace('    SettingField("alpha", "Alpha", options=LEVELS),\n', "").replace(
        "]\n\n\ndef", '    SettingField("alpha", "Alpha", options=LEVELS),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("alpha", "Again"),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField(KEY, "N"),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    OtherField("n", "N"),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    *MORE,\n    SettingField("n", "N"),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("n", "N", options=build()),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("n", "N", options=[x for x in LEVELS]),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("n", "N", options=lambda: 0),\n]\n\n\ndef'), None),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("n", "N", options=LEVELS + OTHER),\n]\n\n\ndef'),
     {"n"}),
    (_SCHEMA, _SCHEMA.replace("]\n\n\ndef", '    SettingField("n", "N"),\n]\nCORE_FIELDS = []\n\n\ndef'), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA.replace("CORE_FIELDS: list = [", "CORE_FIELDS: list = list(["
                                          ).replace("]\n\n\ndef", "])\n\n\ndef"), None),
    (_SCHEMA, _ADDED_ENTRY_SCHEMA[:-8], None),
    ("", _ADDED_ENTRY_SCHEMA, None),
    (_SCHEMA, "", None),
])
def test_schema_entry_additions_reports_only_a_pure_entry_addition(old, new, expected):
    assert _load().schema_entry_additions(old, new) == expected


def test_schema_entry_additions_reads_crlf_and_lf_texts_alike():
    crlf = _ADDED_ENTRY_SCHEMA.replace("\n", "\r\n")
    assert _load().schema_entry_additions(_SCHEMA, crlf) == {"schema_probe_key"}
    assert _load().schema_entry_additions(_SCHEMA.replace("\n", "\r\n"), crlf) == {"schema_probe_key"}


def test_real_tree_a_settings_entry_addition_is_a_targeted_selection(monkeypatch):
    mod = _load()
    real_read, real_read_at = mod._read, mod._read_at
    source = real_read("localm/settings_schema.py")
    anchor = "CORE_FIELDS: list = [\n"
    assert source.count(anchor) == 1
    entry = '    SettingField("selector_probe_entry", Widget.TOGGLE, "Probe"),\n'
    added = source.replace(anchor, anchor + entry)
    monkeypatch.setattr(mod, "_read", lambda rel: added if rel == "localm/settings_schema.py" else real_read(rel))
    monkeypatch.setattr(mod, "_read_at", lambda ref, rel: real_read_at("HEAD", rel))
    graph = mod.Graph()
    selected = mod.select(["localm/settings_schema.py"], graph, depth=1, base_ref="HEAD", max_share=0.25)
    assert "tests/test_settings_schema.py" in selected
    assert 0 < len(selected) <= 0.25 * len(graph.test_files)
    narrow = len(selected)
    changed = added.replace("MAX_CORS_ORIGINS = 500", "MAX_CORS_ORIGINS = 501")
    monkeypatch.setattr(mod, "_read",
                        lambda rel: changed if rel == "localm/settings_schema.py" else real_read(rel))
    assert len(mod._by_file(["localm/settings_schema.py"], graph, depth=1)) > narrow


def test_a_test_that_reaches_a_module_through_a_helper_of_the_tests_stays(repo):
    mod, root = repo
    (root / "tests/_maker.py").write_text("from localm.b import func\n\n\ndef made():\n    return func()\n", encoding="utf-8")
    (root / "tests/test_made.py").write_text("from tests._maker import made\n\n\ndef test_m():\n    assert made()\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "maker")
    _edit(root, "localm/b.py", "return 1", "return 2")
    assert "tests/test_made.py" in _select(mod, ["localm/b.py"], depth=1)
