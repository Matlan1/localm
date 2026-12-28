# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/code_units.py: which test files a change inside a module needs."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

STORE = '''"""The store."""
import json
from localm.paths import folder

LIMIT = 5


def _clean(text):
    return text.strip()


def save_note(text):
    """Save it."""
    return folder() / _clean(text)


class Store:
    def __init__(self, name):
        self.name = name

    def load(self, key):
        return _clean(key)


def _alone(value):
    return value
'''
SERVER = '''from fastapi import FastAPI
from localm import store
from localm.store import save_note


def build_server():
    app = FastAPI()

    def _guard(request):
        return request

    @app.get("/api/notes/{key}")
    def read_note(key):
        return store.Store("x").load(key)

    @app.post("/api/notes")
    def write_note(text):
        return save_note(_guard(text))
    return app
'''
OTHER = '''from localm import store


def _clean(text):
    return text


def unrelated(text):
    return _clean(text)
'''
SOURCES = {"localm.store": STORE, "localm.server": SERVER, "localm.other": OTHER, "localm.paths": "def folder():\n    return 1\n"}
TESTS = {
    "tests/test_save.py": "from localm.store import save_note\n\n\ndef test_a():\n    assert save_note('a')\n",
    "tests/test_load.py": "from localm.store import Store\n\n\ndef test_a():\n    assert Store('n').load('a')\n",
    "tests/test_words.py": "import localm.store\n\n\ndef test_a():\n    assert {'load': 1}['load']\n",
    "tests/test_route.py": "def test_a(client):\n    assert client.get('/api/notes/x').ok\n",
    "tests/test_post.py": "def test_a(client):\n    assert client.post('/api/notes', json={}).ok\n",
    "tests/test_other.py": "from localm.other import unrelated\n\n\ndef test_a():\n    assert unrelated('a')\n",
    "tests/test_own.py": "import localm.store\n\n\ndef save_note():\n    return 1\n\n\ndef test_a():\n    assert save_note()\n",
    "tests/test_limit.py": "from localm import store\n\n\ndef test_a(monkeypatch):\n    monkeypatch.setattr(store, 'LIMIT', 1)\n",
}


@pytest.fixture(scope="module")
def cu():
    spec = importlib.util.spec_from_file_location("code_units_under_test", REPO_ROOT / "scripts" / "code_units.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def needs(cu):
    def run(mod, before, after, tests=TESTS, sources=SOURCES, **settings):
        """The names of the test files the change of *before* to *after* in *mod* needs."""
        old, now = sources[mod], {**sources, mod: sources[mod].replace(before, after)}
        assert old.count(before) == 1
        changed = cu.changed_units(old, now[mod])
        paths = {name: name for name in now}
        imports = {test: {name for name in now if name in text or f"from localm import {name.split('.')[1]}" in text}
                   for test, text in tests.items()}
        importers = {name: {user for user, text in now.items() if user != name and
                            (name in text or f"from localm import {name.split('.')[1]}" in text)} for name in now}
        reader = cu.Reader(paths, now.__getitem__, lambda name: importers[name],
                           cu.Tests(list(tests), tests.__getitem__, imports), {mod: old}, **settings)
        return {Path(test).stem.removeprefix("test_") for unit in changed for test in reader.reach(mod, unit)}
    return run


@pytest.mark.parametrize("before,after,changed", [
    ('"""Save it."""', '"""Save the note."""', {"save_note"}),
    ("LIMIT = 5", "LIMIT = 5  # five", set()),
    ("LIMIT = 5", "LIMIT = 6", {"LIMIT"}),
    ("return text.strip()", "return text", {"_clean"}),
    ("self.name = name", "self.name = str(name)", {"Store.__init__"}),
    ("def _alone(value):", "def _single(value):", {"_alone", "_single"}),
    ("from localm.paths import folder", "from localm.files import folder", {"save_note", "import folder"}),
    ("import json\n", "", {"import json"}),
    ("import json\n", "import json\nimport os\n", set()),
    ("LIMIT = 5", "LIMIT = 5\nprint(LIMIT)", None),
    ("import json\n", "import json\nfrom os import *\n", None),
    ("return text.strip()", "return text.strip(", None),
])
def test_the_definitions_a_change_touches(cu, before, after, changed):
    assert STORE.count(before) == 1
    assert cu.changed_units(STORE, STORE.replace(before, after)) == changed


def test_a_new_or_a_gone_module_is_read_as_a_whole(cu):
    assert cu.changed_units("", STORE) is None and cu.changed_units(STORE, "") is None


def test_a_function_inside_a_function_is_a_definition_of_its_own(cu):
    changed = SERVER.replace("return request", "return request or 1")
    assert cu.changed_units(SERVER, changed) == {"build_server._guard"}


def test_a_change_needs_the_tests_that_name_the_definition_and_those_of_its_users(needs):
    """The route test asks an address below the one that saves."""
    assert needs("localm.store", "folder() / _clean(text)", "folder() / text") == {"save", "post", "route"}
    assert needs("localm.store", "folder() / _clean(text)", "folder() / text", extra=0) == {"save"}


def test_a_helper_no_test_names_needs_the_tests_of_its_users(needs):
    """Not those of another module's helper with the same name."""
    assert needs("localm.store", "return text.strip()", "return text") == {"save", "load", "route", "post"}


def test_a_method_needs_the_tests_that_call_it_not_those_that_spell_the_word(needs):
    assert needs("localm.store", "return _clean(key)", "return key") == {"load", "route"}


def test_a_route_needs_the_tests_that_ask_it(needs):
    assert needs("localm.server", 'return store.Store("x").load(key)', "return key") == {"route"}


def test_a_function_inside_a_function_needs_the_tests_of_what_uses_it(needs):
    assert needs("localm.server", "return request", "return request or 1") == {"post", "route"}


def test_a_constant_a_test_sets_by_name_is_found(needs):
    assert needs("localm.store", "LIMIT = 5", "LIMIT = 6") == {"limit"}


def test_a_definition_nothing_uses_falls_back_to_the_tests_of_its_module(needs):
    assert needs("localm.store", "    return value", "    return [value]") == {"save", "load", "words", "own", "limit"}


def test_an_import_that_is_gone_needs_the_tests_that_reach_it_through_the_module(needs):
    tests = {**TESTS, "tests/test_json.py": "def test_a(monkeypatch):\n    monkeypatch.setattr('localm.store.json', None)\n"}
    assert needs("localm.store", "import json\n", "", tests) == {"json"}


def test_of_a_name_many_tests_spell_count_those_that_spell_a_word_of_the_change(needs, cu, monkeypatch):
    monkeypatch.setattr(cu, "HUB", 3)
    tests = {f"tests/test_{n}.py": f"from localm.store import save_note\n\n\ndef test_a():\n    assert save_note('a{n}')\n" for n in range(8)}
    tests["tests/test_3.py"] += "    assert 'umlaut'\n"
    assert needs("localm.store", "folder() / _clean(text)", 'folder() / _clean(text, "umlaut")', tests) == {"3"}


def test_the_users_of_a_tool_of_the_whole_program_are_not_followed(needs, cu, monkeypatch):
    monkeypatch.setattr(cu, "USERS", 1)
    assert needs("localm.store", "return text.strip()", "return text") == {"save", "load", "words", "own", "limit"}


TABLES = {
    "localm.config": 'DEFAULTS: dict = {\n    "gpu_layers": 1,\n    "mode": "a",\n    "last_port": 3,\n}\n\n\ndef load():\n    return dict(DEFAULTS)\n',
    "localm.engine": "def layers(settings):\n    return settings.get('gpu_layers')\n",
    "localm.words": "def spoken():\n    return {'mode': 1}\n",
    "localm.commands": 'def _list():\n    return 1\n\n\ndef _stop():\n    return 2\n\n\nHANDLERS = {"list": _list, "stop": _stop}\n\n\ndef run(name):\n    return HANDLERS[name]()\n',
}
TABLE_TESTS = {
    "tests/test_engine.py": "from localm.engine import layers\n\n\ndef test_a():\n    assert layers({}) is None\n",
    "tests/test_key.py": "def test_a(home):\n    home.write({'gpu_layers': 5})\n",
    "tests/test_config_load.py": "from localm.config import load\n\n\ndef test_a():\n    assert load()\n",
    "tests/test_words.py": "from localm.words import spoken\n\n\ndef test_a():\n    assert spoken()\n",
    "tests/test_run.py": "from localm.commands import run\n\n\ndef test_a():\n    assert run('list')\n",
}


def test_an_entry_of_a_table_needs_the_tests_of_what_reads_that_entry(needs):
    assert needs("localm.config", '"gpu_layers": 1', '"gpu_layers": 2', TABLE_TESTS, TABLES) == {"engine", "key"}


def test_a_short_key_counts_only_near_its_table(needs):
    """``mode`` stands in many modules that have nothing to do with the settings."""
    assert needs("localm.config", '"mode": "a"', '"mode": "b"', TABLE_TESTS, TABLES) == {"config_load"}


def test_a_function_in_a_table_needs_the_tests_of_what_uses_the_table(needs):
    assert needs("localm.commands", "return 1", "return 3", TABLE_TESTS, TABLES) == {"run"}


def test_a_new_entry_does_not_change_its_table(cu):
    before = TABLES["localm.config"]
    assert cu.changed_units(before, before.replace('"mode": "a",\n', '"mode": "a",\n    "new_key": 1,\n')) == {'DEFAULTS["new_key"]'}
    listed = 'FIELDS = [\n    Field("one", 1),\n    Field(key="two", label=2),\n]\n'
    assert cu.changed_units(listed, listed.replace("label=2", "label=3")) == {'FIELDS["two"]'}
    mixed = "SIZES = [1, 2, 3]\n"
    assert cu.changed_units(mixed, "SIZES = [1, 2, 4]\n") == {"SIZES"}


COMMANDS = {"localm.keys": '''import click


@click.group()
def main():
    pass


@main.group("key")
def key_group():
    pass


@key_group.command("list")
def key_list():
    return _rows()


@main.command()
def show_ports():
    return 1


def _rows():
    return []
'''}
COMMAND_TESTS = {
    "tests/test_key_list.py": "def test_a(runner, main):\n    assert runner.invoke(main, ['key', 'list'])\n",
    "tests/test_list.py": "def test_a(runner, main):\n    assert runner.invoke(main, ['rag', 'list'])\n",
    "tests/test_ports.py": "def test_a(run):\n    assert run([PYTHON, '-m', 'localm', 'show-ports'])\n",
    "tests/test_word.py": "def test_a():\n    assert {'key': 'list'}\n",
}


def test_a_command_needs_the_tests_that_call_it_in_the_terminals_words(needs):
    assert needs("localm.keys", "return []", "return [1]", COMMAND_TESTS, COMMANDS) == {"key_list"}
    assert needs("localm.keys", "return 1", "return 2", COMMAND_TESTS, COMMANDS) == {"ports"}


@pytest.mark.parametrize("before,after,changed", [
    ("def f():\n    return 1\n\n\nf = wrap(f)\n", "def f():\n    return 2\n\n\nf = wrap(f)\n", {"f"}),
    ("X = {1}\nX |= {2}\n", "X = {3}\nX |= {2}\n", {"X"}),
    ('F = [S("a", 1), S("b", 2), S("a", 3)]\n', 'F = [S("a", 9), S("b", 2), S("a", 3)]\n', {'F["a"]'}),
    ('T = {"a": 1, "b": 2}\n', 'T = {"b": 2, "a": 1}\n', {"T"}),
    ("if A:\n    def f():\n        return 1\n", "if A:\n    def f():\n        return 2\n", None),
])
def test_what_is_written_twice_reordered_or_inside_a_condition_counts(cu, before, after, changed):
    assert cu.changed_units(before, after) == changed


PASSED_ON = {
    "localm.pack": "from localm.pack.deep import helper\n",
    "localm.pack.deep": "def helper():\n    return 1\n",
    "localm.user": "from localm.pack import helper\n\n\ndef consume():\n    return helper()\n",
}
PASSED_ON_TESTS = {
    "tests/test_consume.py": "from localm.user import consume\n\n\ndef test_a():\n    assert consume()\n",
    "tests/test_front.py": "from localm.pack import helper\n\n\ndef test_a():\n    assert helper()\n",
    "tests/test_nothing.py": "import localm.pack\n\n\ndef test_a():\n    assert localm.pack\n",
}


def test_a_name_passed_on_by_another_module_is_followed_through_it(needs):
    assert needs("localm.pack.deep", "return 1", "return 2", PASSED_ON_TESTS, PASSED_ON) == {"consume", "front"}
    assert needs("localm.pack", "from localm.pack.deep import helper", "from localm.pack.other import helper",
                 PASSED_ON_TESTS, PASSED_ON) == {"consume", "front"}
    assert needs("localm.pack", "from localm.pack.deep import helper\n", "HERE = 1\n", PASSED_ON_TESTS, PASSED_ON) == {"consume", "front"}


BUILT_ON = {
    "localm.base": "class Base:\n    def run_it(self):\n        return 1\n\n\ndef drive(x):\n    return x.run_it()\n",
    "localm.child": "from localm.base import Base\n\n\nclass Child(Base):\n    pass\n",
}


def test_a_method_needs_the_tests_of_the_classes_built_on_its_class(needs):
    tests = {"tests/test_drive.py": "from localm.base import drive\n\n\ndef test_a():\n    assert drive(1)\n",
             "tests/test_child.py": "from localm.child import Child\n\n\ndef test_a():\n    assert Child()\n"}
    assert needs("localm.base", "return 1", "return 2", tests, BUILT_ON) == {"drive", "child"}


def test_a_widely_used_name_keeps_its_tests_when_no_word_of_the_change_tells_them_apart(needs, cu, monkeypatch):
    monkeypatch.setattr(cu, "HUB", 3)
    tests = {f"tests/test_{n}.py": "from localm.store import save_note\n\n\ndef test_a():\n    assert save_note('a')\n" for n in range(5)}
    assert needs("localm.store", "folder() / _clean(text)", "folder() / (brandnew := _clean(text))", tests) == set("01234")
