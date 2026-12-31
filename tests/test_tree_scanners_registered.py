# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every test file that lists a folder of the checkout is known to the
targeted-test selector.

The selector reaches a test through its imports and the file names it spells.
A test that walks a folder (every localm/*.py, every docs page, every workflow)
also depends on files it never names, so a file added there must select it
through scripts/affected_tests.py `_TREE_SCANNERS`. A test file that walks the
checkout, or loads a script or helper that does, is either listed there or
listed in `_NOT_TREE_SCANNERS` with how its result does not depend on the
folder. The walks are found by tests/_tree_walks.py.

A file only the scan selects runs just its tests that judge the checkout
(scripts/judging_tests.py), or without an entry there those that can read it
(`reading_tests`), and on Linux alone when `_TEXT_SCANS` lists it, which it may
only when nothing those tests reach depends on the system (`system_signs`).
"""

from __future__ import annotations

import fnmatch
import importlib.util
import textwrap
from pathlib import Path

import pytest

from tests._one_scan import run_checks
from tests._tree_walks import reading_fixtures, reading_tests, script_names, system_signs, tree_walks, walking_tests

REPO_ROOT = Path(__file__).resolve().parents[1]
_SELECTOR = REPO_ROOT / "scripts" / "affected_tests.py"
_DELEGATION = "hands a checkout folder to "


def _selector():
    spec = importlib.util.spec_from_file_location("affected_tests_registry", _SELECTOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _judging_tests():
    spec = importlib.util.spec_from_file_location("judging_tests_registry", _SELECTOR.with_name("judging_tests.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _judges() -> dict[str, tuple[str, ...]]:
    return _judging_tests().JUDGES


@pytest.fixture(scope="module")
def selector():
    return _selector()


def _scan(graph) -> dict[str, str]:
    """{test file: how it walks the checkout} over the real tree."""
    def text(rel: str) -> str:
        return (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")

    walking: dict[str, str] = {}
    for mod, rel in graph.sources.items():
        if rel.startswith(("scripts/", "tests/")):
            direct = [w for w in tree_walks(text(rel)) if not w[1].startswith(_DELEGATION)]
            if direct:
                walking[mod] = f"{rel}:{direct[0][0]} ({direct[0][1]})"
    by_file = {Path(graph.sources[m]).name: m for m in walking if graph.sources[m].startswith("scripts/")}
    out: dict[str, str] = {}
    for rel in graph.test_files:
        source = text(rel)
        own = tree_walks(source)
        if own:
            out[rel] = f"line {own[0][0]}: {own[0][1]}"
            continue
        loaded = {m for m in graph.test_imports[rel] if m in walking}
        loaded |= {by_file[name] for name in script_names(source) if name in by_file}
        if loaded:
            mod = sorted(loaded)[0]
            out[rel] = f"loads {mod}, which walks at {walking[mod]}"
    return out


def test_the_registry_matches_the_walks_of_the_checkout(selector):
    """Every check that needs the scan of all test files, on one scan."""
    graph = selector.Graph()
    found = _scan(graph)

    def every_test_file_that_walks_the_checkout_is_known_to_the_selector():
        unknown = {t: why for t, why in found.items()
                   if t not in selector._TREE_SCANNERS and t not in selector._NOT_TREE_SCANNERS}
        assert unknown == {}, (
            "these test files walk a folder of the checkout but are in neither "
            "_TREE_SCANNERS (with the patterns of what they read) nor _NOT_TREE_SCANNERS "
            f"(with how their result does not depend on it) in scripts/affected_tests.py: {unknown}")

    def every_exempt_file_still_walks_the_checkout():
        assert sorted(set(selector._NOT_TREE_SCANNERS) - set(found)) == []

    def every_registered_scanner_is_found_by_the_detector():
        assert sorted(set(selector._TREE_SCANNERS) - set(found)) == []

    def every_exempt_file_is_a_test_file():
        assert sorted(set(selector._NOT_TREE_SCANNERS) - set(graph.test_files)) == []

    def the_scans_that_went_unselected_are_found():
        for rel in ("tests/test_outbound_call_sites_contract.py", "tests/test_one_server_switch_path.py"):
            assert found[rel].endswith(": rglob"), found.get(rel)

    def every_scanner_has_a_test_that_reads_the_checkout():
        assert [t for t in selector._TREE_SCANNERS
                if not reading_tests((REPO_ROOT / t).read_text(encoding="utf-8"))[0]] == []

    def no_conftest_fixture_reads_the_checkout():
        reads = {p.relative_to(REPO_ROOT).as_posix(): sorted(reading_fixtures(p.read_text(encoding="utf-8")))
                 for p in (REPO_ROOT / "tests").rglob("conftest.py")}
        assert {p: names for p, names in reads.items() if names} == {}, (
            "reading_tests() looks at the test file alone: a test that reads the checkout through "
            f"one of these fixtures would be left out when only the scan selects its file: {reads}")

    def every_text_scan_is_a_scanner_with_a_reason():
        assert sorted(set(selector._TEXT_SCANS) - set(selector._TREE_SCANNERS)) == []
        assert [t for t, reason in selector._TEXT_SCANS.items() if len(reason) < 20] == []

    def no_text_scan_depends_on_the_system():
        signs = {}
        for t in selector._TEXT_SCANS:
            source = (REPO_ROOT / t).read_text(encoding="utf-8")
            found_signs = system_signs(source, set(_judges().get(t, ())) or reading_tests(source)[0])
            if found_signs:
                signs[t] = sorted(found_signs)
        assert signs == {}, ("these files must run on both systems: take them out of _TEXT_SCANS in "
                             f"scripts/affected_tests.py, or take what is named out of the test: {signs}")

    run_checks(every_test_file_that_walks_the_checkout_is_known_to_the_selector,
               every_exempt_file_still_walks_the_checkout,
               every_registered_scanner_is_found_by_the_detector,
               every_exempt_file_is_a_test_file,
               the_scans_that_went_unselected_are_found,
               every_scanner_has_a_test_that_reads_the_checkout,
               no_conftest_fixture_reads_the_checkout,
               every_text_scan_is_a_scanner_with_a_reason,
               no_text_scan_depends_on_the_system)


def test_every_judging_test_exists_in_a_scanner(selector):
    judges = _judges()
    assert len(judges) >= 50 and sorted(set(judges) - set(selector._TREE_SCANNERS)) == []
    every = {t: reading_tests((REPO_ROOT / t).read_text(encoding="utf-8"))[1] for t in judges}
    assert {t: sorted(set(names) - every[t]) for t, names in judges.items() if set(names) - every[t]} == {}
    assert [t for t, names in judges.items() if not names or len(set(names)) != len(names)] == []


def test_every_file_a_judge_also_reads_is_one_its_scan_selects(selector):
    """An entry for another file would never be looked at."""
    mod = _judging_tests()
    assert mod.ALSO_READS and sorted(set(mod.ALSO_READS) - set(mod.JUDGES)) == []
    wrong = {t: [rel for rel in files if not (REPO_ROOT / rel).is_file()
                 or not any(fnmatch.fnmatchcase(rel, p) for p in selector._TREE_SCANNERS[t][0])]
             for t, files in mod.ALSO_READS.items()}
    assert {t: files for t, files in wrong.items() if files} == {}


def test_a_test_that_walks_the_checkout_itself_is_named_a_judge():
    """A walk in a test of a file that names its judges would else wait for the night."""
    unnamed = {t: sorted(walking_tests((REPO_ROOT / t).read_text(encoding="utf-8")) - set(names))
               for t, names in _judges().items()}
    assert {t: names for t, names in unnamed.items() if names} == {}, "add them to scripts/judging_tests.py"


def test_no_test_file_is_both_a_scanner_and_exempt(selector):
    assert sorted(set(selector._TREE_SCANNERS) & set(selector._NOT_TREE_SCANNERS)) == []


def _walks(source: str) -> list[str]:
    return [kind for _line, kind in tree_walks(textwrap.dedent(source))]


@pytest.mark.parametrize("source", [
    """
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[1]
    def test_x():
        for p in (ROOT / "localm").rglob("*.py"):
            pass
    """,
    """
    import pathlib, localm
    PKG = pathlib.Path(localm.__file__).parent
    def test_x():
        assert sorted(PKG.glob("*.py"))
    """,
    """
    import os
    from pathlib import Path
    def _scan(root):
        return [n for _d, _s, n in os.walk(root)]
    def test_x():
        _scan(Path(__file__).parent.parent / "docs")
    """,
    """
    import subprocess
    from pathlib import Path
    REPO = Path(__file__).parents[1]
    def test_x():
        subprocess.run(["git", "ls-files", "localm"], cwd=REPO)
    """,
    """
    from pathlib import Path
    class Scanner:
        def __init__(self, root):
            self.root = root
        def files(self):
            return list(self.root.iterdir())
    def test_x():
        Scanner(Path(__file__).parents[1]).files()
    """,
    """
    from pathlib import Path
    REPO = Path(__file__).resolve().parents[1]
    def test_x(mod):
        mod.Analyzer(REPO).findings()
    """,
], ids=["module-constant", "package-file", "helper-parameter", "git-ls-files", "self-attribute",
        "handed-to-a-script"])
def test_a_walk_of_the_checkout_is_found(source):
    assert _walks(source)


@pytest.mark.parametrize("source", [
    """
    def test_x(tmp_path):
        assert list(tmp_path.rglob("*")) == []
    """,
    """
    from pathlib import Path
    import requests
    def test_x():
        assert list(Path(requests.__file__).parent.rglob("*.py"))
    """,
    """
    import json
    from pathlib import Path
    ROOT = Path(__file__).parents[1]
    def test_x():
        data = json.loads((ROOT / "a.json").read_text())
        assert data.glob("x")
    """,
    """
    from pathlib import Path
    REPO = Path(__file__).resolve().parents[1]
    def test_x(mod):
        assert mod.read_pins(REPO / "localm" / "pins.py")
    """,
    """
    from pathlib import Path
    ROOT = Path(__file__).parents[1]
    def test_named(root=ROOT):
        assert (root / "x.txt").exists()
    def test_tmp(tmp_path):
        root = tmp_path
        assert list(root.iterdir()) == []
    """,
], ids=["tmp-path", "third-party-package", "value-read-from-a-file", "one-named-file",
        "same-name-in-another-scope"])
def test_a_walk_of_something_else_is_not_reported(source):
    assert _walks(source) == []


_READER = """
import os, subprocess
from pathlib import Path
import pytest
from tests._helper import scan
ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "localm").rglob("*.py"))
def _text():
    return [p.read_text(encoding="utf-8") for p in FILES]
@pytest.fixture
def tree():
    return _text()
def test_through_a_helper():
    assert _text()
def test_through_a_fixture(tree):
    pass
def test_through_a_constant():
    assert FILES
def test_through_a_tests_helper():
    assert scan()
class TestGroup:
    def test_in_a_class(self):
        assert _text()
    def test_beside_it(self, tmp_path):
        assert not list(tmp_path.iterdir())
def test_of_something_else(monkeypatch):
    subprocess.run(["x"]); assert os.name
"""


def test_the_tests_that_can_read_the_checkout_are_found():
    reading, every = reading_tests(_READER)
    assert reading == {"test_through_a_helper", "test_through_a_fixture", "test_through_a_constant",
                       "test_through_a_tests_helper", "TestGroup::test_in_a_class"}
    assert every - reading == {"TestGroup::test_beside_it", "test_of_something_else"}
    assert system_signs(_READER, reading) == {"the helper scan"}, "what only the other tests use does not count"


def test_a_fixture_that_reads_the_checkout_is_found():
    assert reading_fixtures(_READER) == {"tree"}


@pytest.mark.parametrize("source", [
    "class TestX:\n    def setup_method(self):\n        self.files = _read()\n    def test_x(self):\n        assert self.files\n",
    "@pytest.mark.usefixtures('_read')\nclass TestX:\n    def test_x(self):\n        pass\n",
    "@pytest.mark.parametrize('p', FILES)\nclass TestX:\n    def test_x(self, p):\n        pass\n",
    "pytestmark = pytest.mark.usefixtures('_read')\ndef test_x():\n    pass\n",
    "def test_x():\n    run([sys.executable, '-m', 'localm', 'gpus'])\n",
    "def test_x():\n    run(selfcmd.module_argv('localm'))\n",
    "if True:\n    def test_x():\n        pass\ndef test_y():\n    pass\n",
    "class Base:\n    def test_x(self):\n        pass\nclass TestX(Base):\n    pass\n",
])
def test_a_way_to_the_checkout_that_the_test_itself_does_not_name_counts(source):
    reading, every = reading_tests("FILES = sorted(Path(__file__).parent.rglob('*'))\ndef _read():\n"
                                   "    return FILES\n" + source)
    assert reading == every and every


def test_an_automatic_fixture_that_reads_makes_it_every_test():
    source = _READER.replace("@pytest.fixture\n", "@pytest.fixture(autouse=True)\n")
    reading, every = reading_tests(source)
    assert reading == every and len(every) == 7


@pytest.mark.parametrize(("line", "sign"), [
    ("ROOT.read_bytes()", "ROOT.read_bytes"), ("os.name == 'nt'", "os.name"),
    ("sys.platform == 'win32'", "sys.platform"), ("subprocess.run(['x'])", "subprocess"),
    ("ROOT.read_text()", "read_text() without an encoding"), ("open(ROOT)", "open() without an encoding"),
    ("open(ROOT, encoding='utf-8', newline='')", "newline="), ("os.stat(ROOT)", "os.stat"),
    ("os.access(ROOT, 4)", "os.access"), ("ROOT.is_symlink()", "ROOT.is_symlink"),
    ("ROOT.chmod(1)", "ROOT.chmod"), ("'a'.split('\\\\')", "a backslash"), ("os.sep in 'a'", "os.sep"),
    ("str(ROOT.relative_to(ROOT)) == 'a/b'", "str() of a relative path"),
    ("list(ROOT.rglob('*')) == ['a']", "the order of a folder listing"),
    ("[p for p in ROOT.glob('*')] == ['a']", "the order of a folder listing"),
    ("platform.system() == 'Windows'", "platform"), ("discover.list_gpus()", "a call of localm's list_gpus"),
    ("client.get('/v1/models')", "the helper client"),
])
def test_what_depends_on_the_system_is_named(line, sign):
    source = ("from localm import discover\nfrom tests.test_app import client\n"
              f"ROOT = Path(__file__)\ndef _read():\n    return {line}\ndef test_x():\n    assert _read()\n")
    assert system_signs(source, {"test_x"}) == {sign}


def test_what_applies_to_a_whole_class_or_module_depends_on_the_system_too():
    skip = "pytest.mark.skipif(sys.platform != 'win32', reason='x')"
    for source in (f"pytestmark = {skip}\ndef test_x():\n    pass\n",
                   f"@{skip}\nclass TestX:\n    def test_x(self):\n        pass\n"):
        assert system_signs(source, reading_tests(source)[1]) == {"sys.platform"}


@pytest.mark.parametrize("line", [
    "ROOT.read_text(encoding='utf-8')", "sorted(ROOT.rglob('*.py'))", "{p for p in ROOT.glob('*')}",
    "ROOT.relative_to(ROOT).as_posix()", "open(ROOT, encoding='utf-8')", "ROOT.name"])
def test_what_every_system_answers_alike_is_no_sign(line):
    assert system_signs(f"ROOT = Path(__file__)\ndef test_x():\n    assert {line}\n", {"test_x"}) == set()


def test_a_script_named_by_path_is_reported_as_loaded():
    assert script_names('P = ROOT / "scripts" / "check_hygiene.py"\nQ = "scripts/check_pins.py"\n') == {
        "check_hygiene.py", "check_pins.py"}


def test_unparsable_source_has_no_walks():
    assert tree_walks("def broken(:\n    ROOT.rglob('*')\n") == []
