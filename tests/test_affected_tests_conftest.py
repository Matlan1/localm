# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/affected_tests.py reads a change to tests/conftest.py by top-level
definition instead of taking it as every test file.

Each rule is pinned on a small throwaway checkout whose conftest.py is edited
after the base commit:
  - a definition that is not an automatic fixture selects the test files that
    name it or name a definition using it;
  - an automatic fixture that only imports, patches and calls modules of the
    checkout counts as a change to those modules (same depth and share limit);
  - comments, docstrings and blank lines select only the files that name
    conftest.py;
  - everything else stays every test file, and the reason names the
    definition.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = REPO_ROOT / "scripts" / "affected_tests.py"
_GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}

_BASE = '''import pytest

LIMIT = 10


def helper(x):
    return x


@pytest.fixture
def widget():
    """A widget."""
    return helper(LIMIT)


@pytest.fixture(autouse=True)
def _reset_a():
    from localm import mod_a
    mod_a.reset()
    yield
    mod_a.reset()
'''

_FILES = {
    "localm/__init__.py": "",
    "localm/mod_a.py": "import os\n\n\ndef reset():\n    return os.sep and 1\n",
    "localm/pkg/__init__.py": "",
    "localm/pkg/inner.py": "def reset():\n    return 3\n",
    "localm/uses_inner.py": "import localm.pkg.inner\n",
    "tests/test_uses_inner.py": "import localm.uses_inner\n\n\ndef test_uses_inner():\n    assert localm.uses_inner\n",
    "tests/test_inner.py": "import localm.pkg.inner\n\n\ndef test_inner():\n    assert localm.pkg.inner\n",
    "localm/mod_b.py": "def reset():\n    return 2\n",
    "localm/mod_c.py": "from localm import mod_a\n",
    "tests/conftest.py": _BASE,
    "tests/_helper.py": "VALUE = 1\n",
    "tests/helper_user.py": "from tests import conftest\n\nX = conftest.helper\n",
    "tests/sub/conftest.py": "import pytest\n\n\n@pytest.fixture\ndef sub(widget):\n    return widget\n",
    "tests/sub/test_sub.py": "def test_sub(sub):\n    assert sub\n",
    "tests/test_a.py": "import localm.mod_a\n\n\ndef test_a():\n    assert localm.mod_a\n",
    "tests/test_b.py": "import localm.mod_b\n\n\ndef test_b():\n    assert localm.mod_b\n",
    "tests/test_c.py": "import localm.mod_c\n\n\ndef test_c():\n    assert localm.mod_c\n",
    "tests/test_widget.py": "def test_widget(widget):\n    assert widget\n",
    "tests/test_helper.py": "from tests.conftest import helper\n\n\ndef test_helper():\n    assert helper(1)\n",
    "tests/test_limit.py": "def test_limit():\n    assert 'LIMIT'\n",
    "tests/test_reads.py": "def test_reads():\n    assert 'conftest.py'\n",
    "tests/test_none.py": "def test_none():\n    assert True\n",
    "tests/test_mentions.py": (
        '"""Uses the fixtures of conftest.py."""\n# see tests/conftest.py\n\n\n'
        "def test_mentions():\n    \"\"\"Reads conftest.py's fixtures.\"\"\"\n    assert True\n"),
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True, env={**os.environ, **_GIT_ENV}).stdout


def _load():
    spec = importlib.util.spec_from_file_location("affected_tests_conftest", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def repo(tmp_path, monkeypatch):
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


def _edit(repo, new_source, depth=0, **kw):
    mod, root = repo
    (root / "tests" / "conftest.py").write_text(new_source, encoding="utf-8")
    forced: list[str] = []
    selected = mod.select(["tests/conftest.py"], mod.Graph(), depth=depth, base_ref="HEAD",
                          forced=forced, **kw)
    return selected, forced


def _names(selected):
    return {Path(t).name for t in selected}


READS = {"test_reads.py"}


# --- rule 3: only comments, docstrings and blank lines ------------------------

@pytest.mark.parametrize("new", [
    _BASE.replace("LIMIT = 10\n", "# the limit\nLIMIT = 10\n"),
    _BASE.replace('"""A widget."""', '"""A different widget."""'),
    _BASE.replace("LIMIT = 10\n", "LIMIT = 10\n\n\n\n"),
    _BASE.replace("    mod_a.reset()\n    yield", "    mod_a.reset()  # before\n    yield"),
], ids=["comment", "docstring", "blank lines", "trailing comment"])
def test_comments_docstrings_and_blank_lines_select_only_the_files_naming_conftest(repo, new):
    selected, forced = _edit(repo, new)
    assert _names(selected) == READS and forced == []
    assert selected["tests/test_reads.py"] == ["names conftest.py, which changed"]


# --- rule 1: a definition that is not an automatic fixture --------------------

def test_a_changed_fixture_selects_the_files_that_name_it(repo):
    selected, forced = _edit(repo, _BASE.replace("return helper(LIMIT)", "return helper(LIMIT + 1)"))
    assert _names(selected) == READS | {"test_widget.py", "test_sub.py"} and forced == []
    assert selected["tests/test_widget.py"] == ["names widget, which tests/conftest.py changed"]
    assert selected["tests/sub/test_sub.py"] == [
        "every test file under tests/sub/: its conftest.py names widget, which tests/conftest.py changed"]


def test_a_changed_helper_selects_the_files_naming_it_and_the_fixtures_using_it(repo):
    selected, forced = _edit(repo, _BASE.replace("    return x\n", "    return x + 0\n"))
    assert _names(selected) == READS | {"test_helper.py", "test_widget.py", "test_sub.py"}
    assert forced == []
    assert selected["tests/test_widget.py"] == ["names widget, which uses helper"]


def test_a_changed_constant_reaches_the_files_through_the_helper_and_fixture_using_it(repo):
    selected, _ = _edit(repo, _BASE.replace("LIMIT = 10", "LIMIT = 11"))
    assert _names(selected) == READS | {"test_widget.py", "test_sub.py", "test_limit.py"}


def test_a_test_helper_module_naming_a_changed_definition_counts_as_a_changed_module(repo):
    selected, _ = _edit(repo, _BASE.replace("    return x\n", "    return x + 0\n"))
    assert "tests/test_helper.py" in selected
    mod, root = repo
    (root / "tests" / "test_viahelper.py").write_text(
        "from tests import helper_user\n\n\ndef test_x():\n    assert helper_user\n", encoding="utf-8")
    selected, _ = _edit(repo, _BASE.replace("    return x\n", "    return x + 0\n"))
    assert selected["tests/test_viahelper.py"] == ["imports tests.helper_user"]


def test_an_added_fixture_selects_the_files_naming_it(repo):
    mod, root = repo
    (root / "tests" / "test_new.py").write_text("def test_new(brand_new):\n    assert brand_new\n",
                                                encoding="utf-8")
    selected, forced = _edit(repo, _BASE + "\n\n@pytest.fixture\ndef brand_new():\n    return 1\n")
    assert _names(selected) == READS | {"test_new.py"} and forced == []


def test_a_removed_fixture_selects_the_files_naming_it(repo):
    selected, forced = _edit(repo, _BASE.split("@pytest.fixture\ndef widget")[0]
                             + "@pytest.fixture(autouse=True)" + _BASE.split("@pytest.fixture(autouse=True)")[1])
    assert "tests/test_widget.py" in selected and forced == []


# --- rule 2: an automatic fixture counts as a change to the modules it touches

def test_an_automatic_fixture_counts_as_a_change_to_the_module_it_touches(repo):
    selected, forced = _edit(repo, _BASE.replace("    yield\n    mod_a.reset()", "    yield\n    mod_a.reset()\n    mod_a.reset()"))
    assert _names(selected) == READS | {"test_a.py"} and forced == []
    assert "imports localm.mod_a" in selected["tests/test_a.py"]


def test_an_added_automatic_fixture_that_patches_a_module_selects_its_importers(repo):
    selected, forced = _edit(repo, _BASE + '''

@pytest.fixture(autouse=True)
def _no_b(monkeypatch):
    from localm import mod_b
    monkeypatch.setattr(mod_b, "reset", lambda *a, **k: [])
    mod_b.reset()
    yield
''')
    assert _names(selected) == READS | {"test_b.py"} and forced == []


def test_the_depth_of_the_run_follows_the_importers_of_the_touched_module(repo):
    new = _BASE.replace("    mod_a.reset()\n    yield", "    mod_a.reset()\n    mod_a.reset()\n    yield")
    assert "test_c.py" not in _names(_edit(repo, new)[0])
    deeper = _names(_edit(repo, new, depth=1)[0])
    assert deeper == READS | {"test_a.py", "test_c.py", "test_helper.py"}


def test_the_share_limit_leaves_out_a_hub_importer_like_for_any_changed_module(tmp_path, monkeypatch):
    files = {"localm/__init__.py": "", "localm/mod_a.py": "def reset():\n    return 1\n",
             "localm/hub.py": "from localm import mod_a\n",
             "tests/conftest.py": _BASE.replace("LIMIT", "LIMIT"),
             "tests/test_a.py": "import localm.mod_a\n\n\ndef test_a():\n    assert localm.mod_a\n"}
    for i in range(8):
        files[f"tests/test_hub{i}.py"] = f"import localm.hub\n\n\ndef test_h{i}():\n    assert localm.hub\n"
    for rel, src in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src, encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "base")
    mod = _load()
    monkeypatch.setattr(mod, "REPO", tmp_path)
    new = _BASE.replace("    mod_a.reset()\n    yield", "    mod_a.reset()\n    mod_a.reset()\n    yield")
    (tmp_path / "tests" / "conftest.py").write_text(new, encoding="utf-8")
    held: dict[str, float] = {}
    selected = mod.select(["tests/conftest.py"], mod.Graph(), depth=1, base_ref="HEAD",
                          max_share=0.25, held=held)
    assert set(selected) == {"tests/test_a.py"} and set(held) == {"localm.hub"}
    wide = mod.select(["tests/conftest.py"], mod.Graph(), depth=1, base_ref="HEAD")
    assert len(wide) == 9


# --- rule 4: everything else stays every test file, named ---------------------

def _every(repo, new, *needles):
    mod, _ = repo
    selected, forced = _edit(repo, new)
    assert set(selected) == set(mod.Graph().test_files), forced
    assert len(forced) == 1 and all(n in forced[0] for n in needles), forced
    assert all(r == [f"every test file: {forced[0]}"] for r in selected.values())


_AUTO = '\n\n@pytest.fixture(autouse=True)\ndef _probe({params}):\n{body}\n    yield\n'


@pytest.mark.parametrize("new, needles", [
    (_BASE + "\n\ndef pytest_collection_modifyitems(items):\n    pass\n",
     ("pytest_collection_modifyitems", "hook")),
    (_BASE + '\npytest_plugins = ["x"]\n', ("pytest_plugins", "plugin")),
    (_BASE.replace("import pytest\n", "import os\nimport pytest\n"), ("module-level code", "import os")),
    (_BASE + "\nCONFIG = dict(a=helper(1))\n", ("module-level code", "CONFIG")),
    (_BASE + "\nif LIMIT:\n    LIMIT2 = 1\n", ("module-level code",)),
    (_BASE + '\n\n@pytest.fixture(scope="session")\ndef big():\n    return 1\n', ("big", "scope")),
    (_BASE + '\n\n@pytest.fixture(scope="module")\ndef big():\n    return 1\n', ("big", "scope")),
    (_BASE + '\n\n@pytest.fixture(params=[1])\ndef big(request):\n    return 1\n', ("big", "params")),
    (_BASE + "\n\n@functools.cache\ndef cached():\n    return 1\n", ("cached", "decorated")),
    (_BASE + "\n\ndef tmp_path():\n    return 1\n", ("tmp_path", "replaces")),
    (_BASE + "\n\ndef widget():\n    return 1\n", ("widget", "defined twice")),
    (_BASE + _AUTO.format(params="", body="    import os\n    os.environ.pop('X', None)"), ("_probe", "os")),
    (_BASE + _AUTO.format(params="", body="    import sys\n    sys.modules.clear()"), ("_probe", "sys")),
    (_BASE + _AUTO.format(params="", body="    import socket\n    socket.socket()"), ("_probe", "socket")),
    (_BASE + _AUTO.format(params="", body="    import threading\n    threading.Thread()"),
     ("_probe", "threading")),
    (_BASE + _AUTO.format(params="", body="    import time\n    time.sleep(0)"), ("_probe", "time")),
    (_BASE + _AUTO.format(params="tmp_path", body="    tmp_path.touch()"), ("_probe", "tmp_path")),
    (_BASE + _AUTO.format(params="", body="    open('f', 'w')"), ("_probe", "open")),
    (_BASE + _AUTO.format(params="request", body="    request.addfinalizer(print)"), ("_probe", "request")),
    (_BASE + _AUTO.format(params="", body="    helper(1)"), ("_probe", "helper")),
    (_BASE + _AUTO.format(params="monkeypatch", body="    monkeypatch.setenv('A', 'b')"),
     ("_probe", "monkeypatch.setenv")),
    (_BASE + _AUTO.format(params="monkeypatch", body="    monkeypatch.setattr('localm.mod_a.reset', None)"),
     ("_probe", "monkeypatch.setattr")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    if mod_a:\n        mod_a.reset()"),
     ("_probe", "If")),
    (_BASE + _AUTO.format(params="", body="    from localm import nothing_here\n    nothing_here.x()"),
     ("_probe", "localm.nothing_here")),
    (_BASE + _AUTO.format(params="", body="    import requests\n    requests.get('x')"),
     ("_probe", "requests")),
    (_BASE + _AUTO.format(params="monkeypatch", body="    from localm import mod_a\n"
                          "    monkeypatch.setitem(mod_a, 'k', 1)"),
     ("_probe", "monkeypatch.setitem")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    mod_a.reset(*[1])"),
     ("_probe", "unpacked")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    mod_a.reset(open('x'))"),
     ("_probe", "open")),
    (_BASE + _AUTO.format(params="monkeypatch", body="    from localm import mod_a\n"
                          "    monkeypatch.setattr(mod_a, 'reset', lambda: open('x'))"),
     ("_probe", "lambda")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    thing.attr = mod_a"),
     ("_probe", "assigns thing.attr")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    mod_a.reset(1 if LIMIT else 2)"),
     ("_probe", "evaluates")),
    (_BASE.replace("    mod_a.reset()\n    yield", "    mod_a.reset()\n    helper(2)\n    yield"),
     ("_reset_a", "helper")),
    (_BASE.replace("    return x\n", "    return x + 0\n").replace(
        "    mod_a.reset()\n    yield", "    mod_a.reset()\n    helper(2)\n    yield"),
     ("_reset_a", "helper")),
    (_BASE.replace("@pytest.fixture(autouse=True)\ndef _reset_a", "@pytest.fixture(autouse=True, scope='session')\ndef _reset_a"),
     ("_reset_a", "scope")),
    (_BASE + "\n\n@pytest.fixture(autouse=True)\nasync def _async_probe():\n    yield\n",
     ("_async_probe", "async")),
    (_BASE + "\n\n@pytest.fixture\ndef anyio_backend():\n    return 'trio'\n",
     ("anyio_backend", "no test file")),
    (_BASE + "\ncollect_ignore = ['test_a.py']\n", ("collect_ignore", "pytest reads")),
    (_BASE + _AUTO.format(params="", body="    import localm.mod_a\n    localm.mod_a.reset()"),
     ("_probe", "without a name")),
    (_BASE + _AUTO.format(params="", body="    from localm import mod_a\n    mod_a.os.environ.clear()"),
     ("_probe", "reaches os")),
    (_BASE + _AUTO.format(params="monkeypatch", body="    from localm import mod_a\n"
                          "    target = 'os.path.exists'\n"
                          "    monkeypatch.setattr(target, lambda *a, **k: True)"),
     ("_probe", "monkeypatch.setattr")),
    (_BASE + "\nX = " + " + ".join(["1"] * 1200) + "\n", ("nests deeper",)),
    (_BASE + "\n\ndef bump():\n    global LIMIT\n    LIMIT += 1\n", ("bump", "global")),
    (_BASE + "\nCOUNT = [0]\n\n\ndef bump():\n    COUNT[0] += 1\n", ("bump", "mutable constant")),
    ("def broken(:\n", ("does not parse",)),
], ids=lambda v: v[0].strip().splitlines()[-1][:40] if isinstance(v, str) else "")
def test_everything_else_stays_every_test_file_and_names_the_definition(repo, new, needles):
    _every(repo, new, *needles)


def _commit_base(repo, source):
    _, root = repo
    (root / "tests" / "conftest.py").write_text(source, encoding="utf-8")
    _git(root, "commit", "-qam", "variant base")


@pytest.mark.parametrize("extra, user", [
    ("\n\ndef pytest_runtest_setup(item):\n    print(LIMIT)\n", "pytest_runtest_setup"),
    ("\nprint(LIMIT)\n", "module-level code"),
    ("\n\n@pytest.fixture(autouse=True)\ndef _watch():\n    print(LIMIT)\n    yield\n", "_watch"),
], ids=["hook", "module-level code", "automatic fixture"])
def test_a_changed_definition_used_by_a_hook_module_code_or_an_automatic_fixture_is_every_test_file(
        repo, extra, user):
    _commit_base(repo, _BASE + extra)
    _every(repo, (_BASE + extra).replace("LIMIT = 10", "LIMIT = 11"), "LIMIT", user)


def test_a_change_to_the_module_docstring_selects_only_the_files_naming_conftest(repo):
    _commit_base(repo, '"""Doc."""\n' + _BASE)
    selected, forced = _edit(repo, '"""A different doc."""\n' + _BASE)
    assert _names(selected) == READS and forced == []


def test_an_attribute_chain_down_to_a_submodule_counts_as_a_change_to_it(repo):
    selected, forced = _edit(repo, _BASE + '''

@pytest.fixture(autouse=True)
def _reset_inner():
    from localm import pkg
    pkg.inner.reset()
    yield
''', depth=1)
    assert _names(selected) == READS | {"test_inner.py", "test_uses_inner.py", "test_helper.py"}
    assert forced == []
    assert selected["tests/test_uses_inner.py"] == ["imports localm.uses_inner (1 hop(s) from a change)"]


def test_a_conftest_that_does_not_parse_on_the_base_side_is_every_test_file(repo):
    mod, root = repo
    (root / "tests" / "conftest.py").write_text("def broken(:\n", encoding="utf-8")
    _git(root, "commit", "-qam", "broken")
    _every(repo, _BASE, "does not parse")


def test_an_unchanged_text_cannot_be_read_and_is_every_test_file(repo):
    _every(repo, _BASE, "does not differ from the base")


def test_a_missing_file_is_every_test_file(repo):
    mod, root = repo
    (root / "tests" / "conftest.py").unlink()
    selected = mod.select(["tests/conftest.py"], mod.Graph(), depth=0, base_ref="HEAD")
    assert set(selected) == set(mod.Graph().test_files)
    assert all("empty or missing on one side" in r[0] for r in selected.values())


def test_a_sub_conftest_change_still_selects_the_files_under_its_folder(repo):
    mod, root = repo
    (root / "tests" / "sub" / "conftest.py").write_text("X = 1\n", encoding="utf-8")
    selected = mod.select(["tests/sub/conftest.py"], mod.Graph(), depth=0, base_ref="HEAD")
    assert selected == {"tests/sub/test_sub.py": ["every test file under tests/sub/: its conftest.py changed"]}


def test_the_command_line_names_the_definition_that_forces_every_test_file(repo):
    mod, root = repo
    (root / "tests" / "conftest.py").write_text(
        _BASE + "\n\ndef pytest_configure(config):\n    pass\n", encoding="utf-8")
    driver = ("import importlib.util, sys\n"
              f"spec = importlib.util.spec_from_file_location('m', {str(_SCRIPT)!r})\n"
              "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
              "from pathlib import Path\n"
              f"m.REPO = Path({str(root)!r})\n"
              "raise SystemExit(m.main(sys.argv[1:]))")
    out = subprocess.run([sys.executable, "-c", driver, "--files", "tests/conftest.py"],
                         capture_output=True, text=True, env={**os.environ, **_GIT_ENV})
    assert out.returncode == 3
    assert ("every test file: tests/conftest.py changed: pytest_configure: it is a pytest hook"
            in out.stderr), out.stderr


# ------------------------------------------------- a guard that only refuses

_GUARD = '''

def _installs_into_this_interpreter(cmd):
    return "pip" in cmd


def _arm_installer_guard():
    return _installs_into_this_interpreter


_arm_installer_guard()
'''

_GUARD_FILES = {
    "tests/test_conftest_installer_guard.py": "def test_guard():\n    assert True\n",
    "tests/test_runs_pip.py": "def test_runs_pip():\n    assert ['-m', 'pip', 'install']\n",
    "tests/test_makes_venv.py": "def test_makes_venv():\n    assert 'venv'\n",
}


@pytest.fixture
def guarded(repo):
    mod, root = repo
    for rel, src in {**_GUARD_FILES, "tests/conftest.py": _BASE + _GUARD}.items():
        (root / rel).write_text(src, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a guard")
    return repo


def _selected(guarded, old: str, new: str):
    mod, root = guarded
    source = _BASE + _GUARD
    assert source.count(old) == 1
    (root / "tests" / "conftest.py").write_text(source.replace(old, new), encoding="utf-8")
    forced: list[str] = []
    selected = mod.select(["tests/conftest.py"], mod.Graph(), depth=0, base_ref="HEAD",
                          forced=forced)
    return selected, forced


def test_a_change_inside_a_refusing_guard_selects_its_proof_and_the_tests_that_spell_it(guarded):
    selected, forced = _selected(guarded, 'return "pip" in cmd', 'return "uv" in cmd')
    assert forced == []
    assert set(selected) == {"tests/test_conftest_installer_guard.py", "tests/test_runs_pip.py",
                             "tests/test_makes_venv.py", "tests/test_reads.py"}


@pytest.mark.parametrize("old,new", [
    ("return _installs_into_this_interpreter\n", "return None\n"),
    ("\n_arm_installer_guard()\n", "\n_arm_installer_guard()\n_arm_installer_guard()\n"),
])
def test_a_change_to_the_arming_still_selects_every_test(guarded, old, new):
    selected, forced = _selected(guarded, old, new)
    assert forced and "tests/test_none.py" in selected


def test_another_user_of_a_guard_definition_is_still_followed(guarded):
    mod, root = guarded
    source = _BASE + _GUARD + (
        "\n\n@pytest.fixture\ndef judged():\n    return _installs_into_this_interpreter\n")
    (root / "tests" / "conftest.py").write_text(source, encoding="utf-8")
    (root / "tests" / "test_judged.py").write_text(
        "def test_judged(judged):\n    assert judged\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a second user")
    (root / "tests" / "conftest.py").write_text(
        source.replace('return "pip" in cmd', 'return "uv" in cmd'), encoding="utf-8")
    selected = mod.select(["tests/conftest.py"], mod.Graph(), depth=0, base_ref="HEAD", forced=[])
    assert "tests/test_judged.py" in selected and "tests/test_none.py" not in selected


def test_every_listed_guard_is_in_the_shipped_conftest():
    mod = _load()
    source = (REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    units, _code = mod._conftest_parts(source)
    for guard in mod._REFUSING_GUARDS.values():
        assert guard.definitions | {guard.armed_by} <= units.keys()
        assert all((REPO_ROOT / rel).is_file() for rel in guard.proved_by)
