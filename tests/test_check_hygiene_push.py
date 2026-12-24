# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/check_hygiene.py --push and the pre-push hook --install-hook writes.

Every test works in a small repository of its own that holds a copy of the script. The
measure for --push is the run without options in a folder that equals the uploaded commit:
both must name the same problems whenever origin/master is clean. Only an import circle is
named by the full run alone; there --push names the import that goes up. Only --push looks into
earlier commits and into messages.
"""

import importlib.util
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_hygiene.py"
DASH = chr(0x2014)
TOKEN = "ghp_" + "a1B2" * 6
ZERO = "0" * 40

ROUTES = '''
from localm.core import value


def _extra():
    return {"left": 1}


@router.get("/v1/size")
def size():
    return {"width": value, "height": 2}


@router.get("/v1/more")
def more():
    return _extra()
'''
ROUTE_TEST = '''
def test_size(client):
    body = client.get("/v1/size").json()
    assert body["width"] and body["height"]
'''
TREE = {
    ".gitignore": "ghost.py\nscripts/check_manifest.py\n__pycache__/\n",
    "VERSION": "1.1.0\n",
    "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n- draft\n\n## [1.0.0] - 2026-01-01\n### Added\n- first\n- second\n",
    "README.md": "Text.\n",
    "docs/layering.toml": "".join(
        f'[[tier]]\nname = "{name}"\nrole = "r"\nunits = {json.dumps(units)}\n' for name, units in
        (("top", ["app"]), ("middle", ["core", "plugins", "voice", "procs", "_mp_spawn", "textnorm", "inference", "discover",
                    "model_manager", "model_meta", "gpu_usage", "config", "vram"]), ("low", ["util", "base", "debuglog"]))),
    ".github/hygiene-import-baseline.json": json.dumps(
        {"deferred_up_imports": {"base -> core": 1, "util -> core": 1},
         "builtin_plugin_imports": {"localm/app/start.py -> chat": 1}}),
    "localm/__init__.py": "from localm import debuglog\n",
    "localm/app/__init__.py": "",
    "localm/app/start.py": "from localm.core import value\nimport localm.plugins.builtin.chat\n",
    "localm/app/routes.py": ROUTES,
    "localm/core/__init__.py": "from localm.util import low\nvalue = 1\n",
    "localm/util.py": "low = 1\n\n\ndef late():\n    from localm.core import value\n    return value\n",
    "localm/base/one.py": "def late():\n    import localm.core\n",
    "localm/base/two.py": "two = 2\n",
    "localm/debuglog.py": "import logging\n",
    "localm/procs.py": "from localm.util import low\n",
    "localm/voice.py": "def say():\n    return 1\n",
    "localm/plugins/__init__.py": "",
    "localm/plugins/builtin/chat/__init__.py": "chat = 1\n",
    "localm/plugins/coder/pycheck.py": 'def run(exe, code):\n    return [exe, "-c", code]\n',
    "localm/plugins/gui/static/sw.js": 'const CACHE = "x";\nconst SHELL = [ "/app/main.js" ];\n',
    "localm/plugins/gui/static/app/main.js": "export {};\n",
    "tests/test_routes.py": ROUTE_TEST,
    "tests/test_files.py": "def test_small(tmp_path):\n    (tmp_path / 'a').write_bytes(b'x' * 10)\n",
}
_listed = importlib.util.spec_from_file_location("ch_listed", SCRIPT)
LISTED = importlib.util.module_from_spec(_listed)
_listed.loader.exec_module(LISTED)
TREE = {rel: "" for rel in LISTED._CHILD_PROCESS_MODULES} | TREE


class Repo:
    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True)
        self.git("init", "-q", "-b", "master")
        for key, value in (("user.email", "t@example.invalid"), ("user.name", "t"),
                           ("core.autocrlf", "false"), ("commit.gpgsign", "false"),
                           ("tag.gpgsign", "false"), ("tag.forceSignAnnotated", "false"),
                           ("core.hooksPath", str(path / ".git" / "hooks"))):
            self.git("config", key, value)
        self.write(TREE)
        self.write({"scripts/check_hygiene.py": SCRIPT.read_text(encoding="utf-8")})
        self.publish(self.commit("base"))
        spec = importlib.util.spec_from_file_location("ch_push", path / "scripts/check_hygiene.py")
        self.ch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ch)
        self.git("switch", "-qc", "work")

    def git(self, *args: str, ok: bool = True) -> str:
        r = subprocess.run(["git", *args], cwd=self.path, capture_output=True, encoding="utf-8")
        assert not ok or r.returncode == 0, r.stderr
        return r.stdout.strip()

    def write(self, files: dict) -> None:
        """Write each text; None deletes the file."""
        for rel, text in files.items():
            path = self.path / rel
            if text is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(text if isinstance(text, bytes) else text.encode())

    def commit(self, message: str = "x") -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--no-verify", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def publish(self, commit: str) -> None:
        self.git("update-ref", "refs/remotes/origin/master", commit)

    def upload(self, capsys, commit: str | None = None) -> tuple[int, list[str], str]:
        """(exit code, problems, everything on stderr) of --push for *commit*, HEAD without one."""
        lines = f"refs/heads/work {commit or self.git('rev-parse', 'HEAD')} refs/heads/work {ZERO}\n"
        return self._problems(capsys, lambda: self.ch._check_upload(lines, 1, False))

    def everything(self, capsys) -> tuple[int, list[str], str]:
        """The same for a run without options over the folder, without the circles."""
        self.ch._BASELINE_REF_CACHE.clear()
        code, found, err = self._problems(capsys, lambda: self.ch.main([]))
        return code, [f for f in found if "import cycle between" not in f], err

    @staticmethod
    def _problems(capsys, run) -> tuple[int, list[str], str]:
        capsys.readouterr()
        code = run()
        err = capsys.readouterr().err
        _, failed, listed = err.partition("Hygiene check FAILED:\n\n")
        found = re.split(r"\n(?=  \S)", listed.rpartition("\n\n")[0]) if failed else []
        return code, sorted({f.strip() for f in found}), err


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "check_manifest", None)
    return Repo(tmp_path / "r")


def edited(rel: str, old: str, new: str) -> dict:
    assert old in TREE[rel]
    return {rel: TREE[rel].replace(old, new)}


MISTAKES = {
    "dash": {"README.md": f"a {DASH} b\n"},
    "dash in a new file": {"docs/new.md": f"a {DASH} b\n"},
    "secret": {"README.md": f"key {TOKEN}\n"},
    "absolute path": {"localm/util.py": TREE["localm/util.py"] + 'home = "/home/someone/x"\n'},  # hygiene-ok
    "internal file": {"AGENTS.md": "x\n"},
    "published changelog line gone": edited("CHANGELOG.md", "- second\n", ""),
    "single-resource call": {"localm/core/gpu.py": "from localm.discover import vram_info\nvram_info()\n"},
    "large test write": {"tests/test_files.py": "def test_big(fh):\n    fh.truncate(9_000_000_000)\n"},
    "page not precached": {"localm/plugins/gui/static/app/other.js": "export {};\n"},
    "precached page deleted": {"localm/plugins/gui/static/app/main.js": None},
    "service worker deleted": {"localm/plugins/gui/static/sw.js": None},
    "import circle": {"localm/util.py": "import localm.core\n"},
    "import between peers": {"localm/voice.py": "import localm.core\n"},
    "unit without a tier": {"localm/fresh.py": "x = 1\n"},
    "tier without its unit": {"localm/voice.py": None},
    "map changed": {"docs/layering.toml": TREE["docs/layering.toml"].replace('"voice"', '"voices"')},
    "late import upwards": edited("localm/util.py", "return value", "import localm.app\n    return value"),
    "late import gone, count kept": edited("localm/util.py", "    from localm.core import value\n", ""),
    "plugin import moved to another file": edited("localm/app/start.py", "import localm.plugins.builtin.chat\n", "")
    | {"localm/app/later.py": "import localm.plugins.builtin.chat\n"},
    "file with a counted import deleted": {"localm/base/one.py": None},
    "map and imports changed": {"docs/layering.toml": TREE["docs/layering.toml"].replace('"util", ', "").replace(
        '"core", ', '"core", "util", ')},
    "map makes a count wrong": {"docs/layering.toml": TREE["docs/layering.toml"].replace('"base", ', "").replace(
        '["app"]', '["app", "base"]')},
    "root imports more": {"localm/__init__.py": "from localm import debuglog, util\n"},
    "root imports what imports more": {"localm/__init__.py": "from localm import debuglog, procs\n"},
    "what the root imports imports": {"localm/debuglog.py": "from localm.util import low\n"},
    "count changed alone": edited(".github/hygiene-import-baseline.json", '"util -> core": 1', '"util -> core": 2'),
    "plugin imported from outside": {"localm/core/more.py": "import localm.plugins.builtin.chat\n"},
    "print in a child process": {"localm/voice.py": "def say():\n    console.print(1)\n"},
    "module of a child process renamed": {"localm/inference/embedder.py": None, "localm/inference/embed.py": ""},
    "secret in a vendored file": {"docs/vendor/a.js": f"x\n{TOKEN}\n"},
    "secret in a folder named lib": {"lib/a.txt": f"{TOKEN} {DASH}\n"},
    "secret in a picture": {"docs/a.png": b"\x89PNG\r\n\x00\xfftEXtComment\x00" + f"{TOKEN}\n".encode()},
    "secret in a file that is not UTF-8": {"docs/latin.txt": b"caf\xe9 " + f"{DASH}\n{TOKEN}\n".encode()},
    "test reads a field that is not there": edited("tests/test_routes.py", '"height"]', '"depth"]'),
    "field taken from a route": edited("localm/app/routes.py", ', "height": 2', ""),
    "relative barrier import": {"localm/core/reg.py": "from ..config import load_registry\nload_registry()\n"},
    "python start without -P": {"localm/core/run.py": 'def go(python):\n    return [python, "-m", "pip"]\n'},
    "pinned python start gone": {"localm/plugins/coder/pycheck.py": "x = 1\n"},
    "file that does not parse": {"localm/core/bad.py": "def (:\n"},
    "imports break off": {"localm/core/__init__.py": "from localm.util import (\n"},
}


@pytest.mark.parametrize("name", MISTAKES)
def test_a_mistake_is_refused_with_the_line_of_the_full_check(repo, capsys, name):
    repo.write(MISTAKES[name])
    repo.commit()
    code, found, err = repo.upload(capsys)
    assert code == 1 and "whole tree" not in err
    of_commits = [f for f in found if f.startswith("commit ")]
    assert bool(of_commits) == (name.startswith("secret") or name == "internal file")
    assert [f for f in found if f not in of_commits] == repo.everything(capsys)[1] != []


HARMLESS = [
    {"README.md": "Other text.\n"},
    {"localm/core/__init__.py": "from localm.util import late, low\nvalue = 2\n"},
    {"localm/core/part.py": "from localm.util import low\n"},
    {"tests/test_files.py": None},
    {"tests/test_more.py": ROUTE_TEST.replace('"height"', '"width"')},
    {"localm/base/one.py": "one = 1\n", "localm/base/two.py": "def late():\n    import localm.core\n"},
    {"localm/app/routes.py": ROUTES.replace('"left": 1', '"left": 1, "new": 2')},
    {"localm/app/routes.py": ROUTES.replace("value, ", "value,\n            ")},
    {"CHANGELOG.md": TREE["CHANGELOG.md"].replace("- draft", "- draft\n- another")},
    {"docs/latin.txt": b"caf\xe9\r\n"},
    {"docs/caf\u00e9.md": "x\r\ny\r\n"},
    edited("localm/plugins/gui/static/sw.js", '"/app/main.js"', '"/app/main.js", "/app/two.js"')
    | {"localm/plugins/gui/static/app/two.js": ""},
]
MOVES = [("localm/voice.py", "localm/core/voice.py"), ("localm/app/routes.py", "localm/core/routes.py"),
         ("tests/test_routes.py", "tests/sub/test_routes.py"), ("README.md", "docs/README.md"),
         ("localm/base/one.py", "localm/base/renamed.py"), ("localm/base/one.py", "localm/core/one.py")]


def deck(seed: int):
    """Every mistake in turn, in one mixed order; each *seed* starts seven further on."""
    names = random.Random(1).sample(list(MISTAKES), len(MISTAKES))
    return itertools.cycle(names[seed * 7 % len(names):] + names[:seed * 7 % len(names)])


def change(repo: Repo, pick: random.Random, mistakes: list[str]) -> None:
    """One commit with two harmless changes, the *mistakes* and sometimes a rename."""
    for files in pick.sample(HARMLESS, 2) + [MISTAKES[name] for name in mistakes]:
        repo.write({rel: text for rel, text in files.items()
                    if text is not None or (repo.path / rel).exists()})
    old, new = pick.choice(MOVES)
    if pick.random() < 0.4 and (repo.path / old).exists():
        repo.write({new: (repo.path / old).read_bytes(), old: None})
    repo.commit()


@pytest.mark.parametrize("seed", range(6))
def test_random_changes_get_the_verdict_of_the_full_check(repo, capsys, seed):
    pick, mistakes = random.Random(seed), deck(seed)
    refused = 0
    for step in range(8):
        repo.git("switch", "-qC", "work", "origin/master")
        for _ in range(pick.randint(2, 3)):
            change(repo, pick, [next(mistakes)] if step % 2 else [])
        if pick.random() < 0.5:
            repo.git("switch", "-qC", "side", "origin/master")
            repo.write({"docs/side.md": f"{step}\n", "localm/core/side.py": "from localm.util import low\n"})
            repo.publish(repo.commit("master goes on"))
            repo.git("switch", "-q", "work")
            repo.git("merge", "-q", "--no-verify", "-m", "m", "origin/master")
        code, found, err = repo.upload(capsys)
        full = repo.everything(capsys)
        assert "whole tree" not in err
        assert [f for f in found if not f.startswith("commit ")] == full[1]
        assert code == (1 if found else 0)
        refused += full[0]
    assert 0 < refused < 8, refused


@pytest.mark.parametrize("seed", range(4))
def test_on_a_master_with_mistakes_only_new_ones_are_refused(repo, capsys, seed):
    pick, mistakes = random.Random(100 + seed), deck(seed)
    for _ in range(6):
        repo.git("switch", "-qC", "work", "origin/master")
        change(repo, pick, [next(mistakes)])
        repo.git("update-ref", "refs/remotes/origin/work", "HEAD")
        there = set(repo.everything(capsys)[1])
        before = repo.git("rev-parse", "origin/master")
        repo.publish(repo.git("rev-parse", "HEAD"))
        change(repo, pick, [next(mistakes)] if pick.random() < 0.5 else [])
        found = {f for f in repo.upload(capsys)[1] if not f.startswith("commit ")}
        full = set(repo.everything(capsys)[1])
        assert found <= full
        assert full - there <= found
        repo.publish(before)


def read_by_upload(repo, capsys, monkeypatch) -> tuple[int, set[str]]:
    """(exit code, the files of the commit and of its start that --push read as a whole)."""
    seen = set()
    real = repo.ch._CommitFiles.read
    monkeypatch.setattr(repo.ch._CommitFiles, "read",
                        lambda self, rel, *a: seen.add(rel) or real(self, rel, *a))
    return repo.upload(capsys)[0], seen


def test_only_what_changed_is_read(repo, capsys, monkeypatch):
    repo.write({"README.md": "Other.\n", "localm/voice.py": "def say():\n    return 2\n",
                "tests/test_files.py": "def test_none():\n    pass\n"})
    repo.commit()
    code, seen = read_by_upload(repo, capsys, monkeypatch)
    assert code == 0
    assert seen == {"localm/voice.py", "tests/test_files.py", repo.ch._LAYERING_MAP, repo.ch._IMPORT_BASELINE}


def test_a_changed_test_is_read_with_the_routes_and_no_other_test(repo, capsys, monkeypatch):
    repo.write({"tests/test_two.py": ROUTE_TEST})
    repo.publish(repo.commit("two tests"))
    repo.write({"tests/test_two.py": ROUTE_TEST + "\n"})
    repo.commit()
    code, seen = read_by_upload(repo, capsys, monkeypatch)
    assert code == 0 and seen == {"tests/test_two.py", "localm/app/routes.py"}


def test_every_check_has_a_result_at_an_upload(repo, monkeypatch):
    commit = repo.ch._CommitFiles("HEAD")
    monkeypatch.setattr(repo.ch, "_COMMIT", commit)
    assert list(repo.ch._check_changes(commit)) == list(repo.ch._CHECK_ORDER)


def test_an_unchanged_test_is_refused_when_a_route_changes_its_helper(repo, capsys):
    reader = ('def test_more(client, monkeypatch):\n    monkeypatch.setattr("localm.app.routes._extra", 1)\n'
              '    assert client.get("/v1/more").json()["right"]\n')
    repo.write({"tests/test_more.py": reader})
    repo.publish(repo.commit("reads a key a patched helper gives"))
    assert repo.everything(capsys)[0] == 0
    repo.write(edited("localm/app/routes.py", "return _extra()", 'return {"left": 1}'))
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and "'right'" in found[0] and found == repo.everything(capsys)[1]


def test_an_unchanged_test_is_refused_when_one_of_two_matching_routes_goes(repo, capsys):
    second = '\n\n@router.get("/v1/{name}")\ndef named(name):\n    return {"depth": 1}\n'
    repo.write({"localm/app/named.py": second,
                "tests/test_named.py": 'def test_n(client):\n    assert client.get("/v1/size").json()["depth"]\n'})
    repo.publish(repo.commit("two routes for one path"))
    assert repo.everything(capsys)[0] == 0
    repo.write({"localm/app/named.py": None})
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and "'depth'" in found[0] and found == repo.everything(capsys)[1]


def test_a_module_that_was_not_added_is_refused_where_it_is_imported(repo, capsys):
    repo.write({"localm/ghost.py": "x = 1\n", "localm/core/more.py": "from localm import ghost\n"})
    repo.commit()
    assert "localm/ghost.py" not in repo.git("ls-files")
    code, found, _ = repo.upload(capsys)
    assert code == 1 and "ghost" in found[0] and found == repo.everything(capsys)[1]


def test_a_changelog_line_lost_against_a_newer_master_is_refused(repo, capsys):
    before = repo.git("rev-parse", "HEAD")
    release = TREE["CHANGELOG.md"].replace("## [1.0.0]", "## [1.0.5] - 2026-02-02\n- fifth\n\n## [1.0.0]")
    repo.write({"CHANGELOG.md": release})
    repo.publish(repo.commit("release"))
    repo.write({"CHANGELOG.md": TREE["CHANGELOG.md"]})
    repo.commit("the branch's own copy")
    lost = repo.git("rev-parse", "HEAD")
    repo.git("switch", "-q", "--detach", before)
    code, found, _ = repo.upload(capsys, lost)
    assert code == 1 and "fifth" in found[0]
    assert repo.upload(capsys, before)[0] == 0


def test_a_wrong_count_on_master_does_not_refuse_its_repair(repo, capsys):
    baseline = ".github/hygiene-import-baseline.json"
    repo.write(edited(baseline, '"util -> core": 1', '"util -> core": 2'))
    repo.publish(repo.commit("wrong"))
    repo.write({baseline: TREE[baseline]})
    repo.commit("right")
    assert repo.upload(capsys)[0] == 0


@pytest.mark.parametrize("rel,text,named", [
    ("README.md", f"key {TOKEN}\n", "README.md: disclosure"),
    ("docs/new.md", f"x\nkey {TOKEN}\n", "docs/new.md: disclosure"),
    ("AGENTS.md", "x\n", "AGENTS.md: internal file"),
    ("scripts/codeql/a.txt", "", "scripts/codeql/a.txt: internal file"),
    ("docs/caf\u00e9 one.md", f"x\n{TOKEN}\n", "docs/caf\u00e9 one.md: disclosure"),
    ("docs/plus.md", f"++ b/{TOKEN} x\n-- a/x\n", "docs/plus.md: disclosure"),
    ("docs/latin.txt", f"{TOKEN} caf".encode() + b"\xe9\r\n", "docs/latin.txt: disclosure"),
    ("docs/zero.txt", f"{TOKEN}\0\n", "docs/zero.txt: disclosure"),
], ids=["changed file", "new file", "internal", "internal and empty", "letters in the name", "like a diff", "latin", "zero byte"])
def test_what_a_later_commit_takes_out_again_is_refused(repo, capsys, rel, text, named):
    repo.write({rel: text})
    bad = repo.commit("in")
    repo.write({rel: TREE.get(rel)})
    repo.commit("out")
    assert repo.everything(capsys)[0] == 0
    code, found, _ = repo.upload(capsys)
    assert code == 1 and len(found) == 1 and f"commit {bad[:9]}: {named}" in found[0]
    assert f"git reset --soft {bad[:9]}~1" in found[0]
    repo.git("update-ref", "refs/remotes/origin/work", bad)
    assert repo.upload(capsys)[0] == 0


def test_vendored_files_are_searched_for_secrets_only(repo, capsys):
    repo.write({"docs/vendor/a.js": f"// {DASH}\nconst home = '/home/someone/x';\n"})  # hygiene-ok
    repo.commit()
    assert repo.upload(capsys)[:2] == (0, []) == repo.everything(capsys)[:2]


def test_a_secret_in_the_message_of_a_commit_is_refused(repo, capsys):
    bad = repo.commit(f"first\n\nkey {TOKEN}")
    repo.write({"README.md": "Other.\n"})
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and len(found) == 1 and f"commit {bad[:9]}: its message: disclosure" in found[0]


@pytest.mark.parametrize("new_commit", [False, True])
def test_a_secret_in_the_message_of_a_tag_is_refused(repo, capsys, new_commit):
    if new_commit:
        repo.write({"README.md": "Other.\n"})
        repo.commit()
    repo.git("tag", "-a", "v1", "-m", f"key {TOKEN}")
    repo.git("tag", "-a", "v2", "-m", "clean, on a tag", "v1")
    for tag in ("v1", "v2"):
        code, found, _ = repo.upload(capsys, repo.git("rev-parse", tag))
        assert code == 1 and len(found) == 1
        assert found[0].startswith("tag v1: its message: disclosure")
        assert f"git tag -a v1 {repo.git('rev-parse', 'HEAD')[:9]}." in found[0]
    repo.git("tag", "-a", "v3", "-m", "clean")
    assert repo.upload(capsys, repo.git("rev-parse", "v3"))[0] == 0


def test_a_secret_that_only_a_merge_brought_in_is_refused(repo, capsys):
    repo.write({"README.md": "ours\n"})
    repo.commit()
    repo.git("switch", "-qc", "side", "origin/master")
    repo.write({"README.md": "theirs\n"})
    repo.commit()
    repo.git("switch", "-q", "work")
    repo.git("merge", "side", ok=False)
    repo.write({"README.md": f"{TOKEN}\n"})
    merge = repo.commit("solved")
    repo.write({"README.md": "clean\n"})
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and len(found) == 1 and f"commit {merge[:9]}: README.md: disclosure" in found[0]


@pytest.mark.parametrize("key,value", [
    ("diff.noprefix", "true"), ("color.ui", "always"), ("GIT_EXTERNAL_DIFF", "true"), ("core.quotePath", "false")])
def test_settings_of_git_change_nothing(repo, capsys, monkeypatch, key, value):
    if key.isupper():
        monkeypatch.setenv(key, value)
    else:
        repo.git("config", key, value)
    repo.write({"docs/caf\u00e9.md": f"{TOKEN}\n"})
    repo.commit()
    repo.write({"docs/caf\u00e9.md": None, "docs/b.md": f"{DASH}\n", "tests/test_routes.py": MISTAKES[
        "test reads a field that is not there"]["tests/test_routes.py"]})
    repo.commit()
    found = repo.upload(capsys)[1]
    assert len(found) == 3 and "caf\u00e9.md: disclosure" in found[0] and "docs/b.md:1" in found[1]


def test_the_commit_counts_and_not_the_folder(repo, capsys):
    clean = repo.git("rev-parse", "HEAD")
    repo.write({"README.md": f"{DASH}\n", "localm/voice.py": "import localm.core\n",
                "localm/plugins/gui/static/app/loose.js": ""})
    assert repo.upload(capsys)[0] == 0
    repo.commit()
    repo.write({"README.md": "Text.\n", "localm/voice.py": TREE["localm/voice.py"],
                "localm/plugins/gui/static/app/loose.js": None})
    assert len(repo.upload(capsys)[1]) == 3
    repo.git("checkout", "-q", "-f", clean)
    assert len(repo.upload(capsys, repo.git("rev-parse", "work"))[1]) == 3


def test_the_release_manifest_is_judged_by_the_commit(repo, capsys):
    repo.write({"scripts/check_manifest.py":
                "tracked_files = _read_member = lambda repo: 1 / 0\n"
                "def check_manifest():\n"
                "    read = _read_member(None)\n"
                "    return [f'{n}: {read(n).strip()}' for n in tracked_files(None) if n.endswith('loose.md')]\n"})
    repo.write({"loose.md": "committed\n"})
    repo.commit()
    repo.write({"loose.md": "folder\n"})
    sys.modules.pop("check_manifest", None)
    try:
        code, found, _ = repo.upload(capsys)
        assert code == 1 and found == ["loose.md: committed"]
        with pytest.raises(ZeroDivisionError):
            sys.modules["check_manifest"].tracked_files(None)
    finally:
        sys.modules.pop("check_manifest", None)
        sys.path.remove(str(repo.path / "scripts"))


@pytest.mark.parametrize("rel,asked", [("docs/a.MD", True), (".gitignore", True), ("docs/a.txt", False)])
def test_the_release_manifest_is_asked_when_a_change_can_matter_to_it(repo, capsys, monkeypatch, rel, asked):
    repo.write({rel: "one\n"})
    repo.publish(repo.commit())
    monkeypatch.setattr(repo.ch, "_release_manifest_gate", lambda: (
        ["from the manifest"] if "two" in repo.ch._read(repo.ch.REPO / rel) else [], []))
    repo.write({rel: "two\n"})
    repo.commit()
    assert repo.upload(capsys)[1] == (["from the manifest"] if asked else [])


@pytest.mark.parametrize("whole", [False, True])
def test_a_manifest_ahead_of_the_branch_stops_no_upload(repo, capsys, monkeypatch, whole):
    monkeypatch.setattr(repo.ch, "_release_manifest_gate", lambda: (
        ["page: not there"] + [f"{n}: not listed" for n in repo.ch._tracked_names() if "loose" in n], []))
    repo.write({"docs/new.md": "x\n"} | ({"scripts/check_hygiene.py": "x = 1\n"} if whole else {}))
    repo.commit()
    code, found, err = repo.upload(capsys)
    assert code == 0 and found == [] and ("whole tree" in err) == whole
    repo.write({"docs/loose.md": "x\n"})
    repo.commit()
    assert repo.upload(capsys)[1] == ["docs/loose.md: not listed"]


@pytest.mark.parametrize("why", ["the branch changes the check", "no common start with origin/master"])
def test_everything_is_checked_when_there_is_nothing_to_compare_with(repo, capsys, why):
    repo.write({"README.md": f"{DASH}\n"})
    repo.publish(repo.commit("a mistake that is on master already"))
    repo.write({"docs/new.md": "x\n"})
    script = repo.path / "scripts" / "check_hygiene.py"
    if "changes the check" in why:
        script.write_bytes(script.read_bytes() + b"# more\n")
    repo.commit()
    if "origin/master" in why:
        repo.git("update-ref", "-d", "refs/remotes/origin/master")
    code, found, err = repo.upload(capsys)
    assert code == 1 and "whole tree" in err and why in err and "README.md:1" in found[0]


def test_an_older_branch_is_checked_for_what_it_changes(repo, capsys):
    repo.write({"scripts/check_hygiene.py": "print('old')\n", "docs/there.md": f"{DASH}\n"})
    repo.publish(repo.commit("an older check and a mistake on master"))
    repo.write({"README.md": "Other.\n"})
    repo.commit()
    code, found, err = repo.upload(capsys)
    assert code == 0 and found == [] and "whole tree" not in err
    for name, files in MISTAKES.items():
        repo.git("switch", "-qfC", "work", "origin/master")
        repo.write(files)
        repo.commit()
        code, found, err = repo.upload(capsys)
        assert code == 1 and found and "whole tree" not in err, name
        full = set(repo.everything(capsys)[1])
        assert full - {f for f in found} == {"docs/there.md:1: em-dash (U+2014) not allowed"}, name


def test_the_whole_tree_of_a_commit_is_checked_in_workers_too(repo, capsys):
    repo.write({"README.md": f"{DASH}\n"})
    commit = repo.commit()
    repo.write({"README.md": "Text.\n"})
    repo.git("update-ref", "-d", "refs/remotes/origin/master")
    r = subprocess.run([sys.executable, "scripts/check_hygiene.py", "--push", "--jobs", "2"], cwd=repo.path,
                       input=f"refs/heads/work {commit} refs/heads/work {ZERO}\n",
                       capture_output=True, encoding="utf-8")
    assert r.returncode == 1 and "README.md:1: em-dash" in r.stderr and "1 hygiene issue(s)" in r.stderr


def test_workers_do_not_share_the_reader_of_their_parent(repo, monkeypatch):
    monkeypatch.setattr(repo.ch, "_COMMIT", repo.ch._CommitFiles("HEAD"))
    commit = repo.ch._COMMIT
    blob = commit.blobs["README.md"][1]
    assert commit.read_blob(blob) == b"Text.\n"
    of_parent = commit._reader
    monkeypatch.setattr(repo.ch.os, "getpid", lambda: -1)
    assert commit.read_blob(blob) == b"Text.\n"
    assert commit._reader is not of_parent and of_parent.poll() is None
    commit.close()
    of_parent.stdin.close()
    of_parent.stdout.close()
    of_parent.wait()


def test_a_secret_in_a_merge_of_a_file_git_calls_binary_is_refused(repo, capsys):
    for branch, text in (("side", "\0\nb\n"), ("work", "a\n")):
        repo.git("switch", "-qC", branch, "origin/master")
        repo.write({"d.txt": text})
        repo.commit()
    repo.git("merge", "side", ok=False)
    repo.write({"d.txt": f"{TOKEN}\n"})
    merge = repo.commit("solved")
    repo.write({"d.txt": "a\n"})
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and len(found) == 1 and f"commit {merge[:9]}: d.txt: disclosure" in found[0]


@pytest.mark.parametrize("text", ["x\n" * 5000 + f"\0 {TOKEN}\n", f"\0 {TOKEN}\n"], ids=["far in", "at the start"])
def test_a_secret_after_a_zero_byte_that_a_merge_adds_is_refused(repo, capsys, text):
    repo.write({".gitattributes": "*.pdf diff\n"})
    repo.commit()
    repo.git("switch", "-qc", "side", "origin/master")
    repo.write({"docs/side.md": "x\n"})
    repo.commit()
    repo.git("switch", "-q", "work")
    repo.git("merge", "-q", "--no-commit", "--no-ff", "side")
    repo.write({"doc.pdf": text})
    merge = repo.commit("merged")
    repo.write({"doc.pdf": None})
    repo.commit()
    code, found, _ = repo.upload(capsys)
    assert code == 1 and len(found) == 1 and f"commit {merge[:9]}: doc.pdf: disclosure" in found[0]


def test_a_symbolic_link_is_read_as_git_stores_it(repo, capsys):
    try:
        os.symlink(f"../{TOKEN}", repo.path / "docs" / "link")
    except OSError:
        pytest.skip("this account may not make symbolic links")
    repo.git("config", "core.symlinks", "true")
    repo.commit()
    found = [f for f in repo.upload(capsys)[1] if not f.startswith("commit ")]
    assert len(found) == 1 and found == repo.everything(capsys)[1]


def test_a_merge_that_drops_a_binary_file_is_uploaded(repo, capsys):
    repo.write({"d.txt": "\0\n"})
    repo.publish(repo.commit("both have it"))
    for branch, text in (("side", "\0\nb\n"), ("work", "\0\nc\n")):
        repo.git("switch", "-qC", branch, "origin/master")
        repo.write({"d.txt": text})
        repo.commit()
    repo.git("merge", "side", ok=False)
    repo.write({"d.txt": None})
    repo.commit("solved")
    assert repo.upload(capsys)[0] == 0


def test_a_file_that_is_no_text_is_skipped_as_in_the_full_run(repo, capsys):
    repo.write({"tests/a.wav": b"RIFF\x00\xff\n" + DASH.encode() + b"\n", "docs/.bin": f"x\f\n{DASH}\n"})
    repo.commit()
    found = repo.upload(capsys)[1]
    assert found == ["docs/.bin:3: em-dash (U+2014) not allowed"] == repo.everything(capsys)[1]


def test_a_reader_that_does_not_start_once_is_no_missing_file(repo, capsys, monkeypatch):
    repo.write({"README.md": "Other.\n"})
    repo.commit()
    repo.git("update-ref", "-d", "refs/remotes/origin/master")
    real, failed = subprocess.Popen, []

    def popen(cmd, *a, **k):
        if "cat-file" in cmd and not failed:
            failed.append(cmd)
            raise OSError("no memory")
        return real(cmd, *a, **k)
    monkeypatch.setattr(repo.ch.subprocess, "Popen", popen)
    code, _, err = repo.upload(capsys)
    assert failed and code == 1 and "could not check" in err and "no memory" in err
    assert repo.upload(capsys)[0] == 0


def test_a_commit_origin_has_already_is_not_checked_again(repo, capsys):
    repo.write({"README.md": f"{DASH}\n"})
    repo.commit()
    assert repo.upload(capsys)[0] == 1
    repo.git("update-ref", "refs/remotes/origin/work", "HEAD")
    assert repo.upload(capsys)[0] == 0


def test_a_replaced_commit_does_not_hide_a_secret(repo, capsys):
    repo.write({"docs/a.md": f"{TOKEN}\n"})
    bad = repo.commit("in")
    repo.write({"docs/a.md": None})
    repo.commit("out")
    repo.git("replace", bad, "origin/master")
    code, found, _ = repo.upload(capsys)
    assert code == 1 and "docs/a.md: disclosure" in found[0]


def test_an_upload_git_cannot_answer_for_is_refused(repo, capsys):
    code, _, err = repo.upload(capsys, "1" * 40)
    assert code == 1 and "could not check" in err
    repo.write({"README.md": "Other.\n"})
    commit = repo.commit()
    blob = repo.git("rev-parse", "HEAD:README.md")
    repo.write({"README.md": "Text.\n"})
    lost = repo.path / ".git" / "objects" / blob[:2] / blob[2:]
    lost.chmod(0o600)
    lost.unlink()
    code, _, err = repo.upload(capsys, commit)
    assert code == 1 and "could not check" in err


def test_nothing_to_upload_and_deletions_need_no_check(repo, capsys):
    assert repo.ch._check_upload("", 1, False) == 0
    assert repo.ch._check_upload(f"(delete) {ZERO} refs/heads/x {'1' * 40}\n", 1, False) == 0
    assert "passed" not in capsys.readouterr().out


# ---- the hook --------------------------------------------------------------

OLD_HOOK = ('#!/bin/sh\nexec python "$root/scripts/check_hygiene.py" --jobs 2\n'
            'echo "Run setup, or reinstall the hook with:  <venv-python> scripts/check_hygiene.py --install-hook" >&2\n')


def installed(repo: Repo) -> Path:
    """The repository with the hook, an interpreter for it and an empty origin."""
    python = repo.path / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    python.chmod(0o755)
    (repo.path / ".git" / "info" / "exclude").write_text(".venv\n", encoding="utf-8")
    origin = repo.path.parent / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    repo.git("remote", "add", "origin", str(origin))
    assert repo.ch._install_hook() == 0
    return origin


def push(repo: Repo, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "push", *args], cwd=cwd or repo.path, capture_output=True, encoding="utf-8")


def test_real_uploads_through_the_hook(repo):
    origin = installed(repo)
    there = lambda ref: subprocess.run(["git", "rev-parse", "-q", "--verify", ref], cwd=origin,  # noqa: E731
                                       capture_output=True, encoding="utf-8").stdout.strip()
    assert push(repo, "origin", "master").returncode == 0
    repo.write({"README.md": f"{DASH}\n"})
    repo.commit()
    r = push(repo, "origin", "work")
    assert r.returncode != 0 and "README.md:1: em-dash" in r.stderr and not there("work")
    repo.write({"README.md": "Other.\n"})
    repo.commit()
    r = push(repo, "origin", "work")
    assert r.returncode == 0 and there("work") == repo.git("rev-parse", "HEAD")
    assert "Hygiene check passed." in r.stdout + r.stderr
    r = push(repo, "origin", "work")
    assert r.returncode == 0 and "Hygiene" not in r.stdout + r.stderr
    repo.git("tag", "-a", "v9", "-m", "x")
    assert push(repo, "origin", "v9").returncode == 0 and there("v9")

    other = repo.path.parent / "w"
    repo.git("worktree", "add", "-q", "-b", "other", str(other), "origin/master")
    (other / "bad.md").write_text(f"{DASH}\n", encoding="utf-8")
    for args in (("add", "-A"), ("commit", "-qm", "bad")):
        subprocess.run(["git", *args], cwd=other, check=True)
    r = push(repo, "origin", "other", cwd=other)
    assert r.returncode != 0 and "bad.md:1: em-dash" in r.stderr
    repo.write({"README.md": "Third.\n"})
    repo.commit()
    r = push(repo, "origin", "work:again", "other")
    assert r.returncode != 0 and "bad.md:1: em-dash" in r.stderr and not there("again")
    assert "Hygiene: refs/heads/work" in r.stdout + r.stderr and "Hygiene: refs/heads/other" in r.stdout + r.stderr
    r = push(repo, "origin", "--delete", "work")
    assert r.returncode == 0 and "Hygiene" not in r.stdout + r.stderr and not there("work")


def test_the_hook_runs_a_script_that_does_not_know_uploads(repo):
    origin = installed(repo)
    for code in (1, 0):
        repo.write({"scripts/check_hygiene.py": f"import sys\nprint('old', sys.argv[1:])\nsys.exit({code})\n"})
        repo.commit()
        r = push(repo, "origin", "work")
        assert "old ['--jobs', '2', '--push']" in r.stdout + r.stderr
        assert bool(r.returncode) == bool(code)
    assert os.listdir(origin / "refs" / "heads") == ["work"]
    for args in (("work",), ("--delete", "work")):
        r = push(repo, "origin", *args)
        assert r.returncode == 0 and "old" not in r.stdout + r.stderr


def test_an_older_branch_is_checked_by_the_script_of_the_main_checkout(repo):
    installed(repo)
    other = repo.path.parent / "w"
    repo.git("worktree", "add", "-q", "-b", "older", str(other), "origin/master")

    def commit(files: dict) -> None:
        for rel, text in files.items():
            (other / rel).write_text(text, encoding="utf-8")
        for args in (("add", "-A"), ("commit", "-qm", "x")):
            subprocess.run(["git", *args], cwd=other, check=True)
    commit({"scripts/check_hygiene.py": "print('old')\n"})
    repo.publish(repo.git("rev-parse", "older"))
    commit({"README.md": "Other.\n"})
    r = push(repo, "origin", "older", cwd=other)
    assert r.returncode == 0 and "Hygiene check passed." in r.stdout + r.stderr
    assert "whole tree" not in r.stderr
    commit({"docs/a.md": f"{TOKEN}\n"})
    commit({"docs/a.md": "clean\n"})
    r = push(repo, "origin", "older", cwd=other)
    assert r.returncode != 0 and "docs/a.md: disclosure" in r.stderr


def test_installing_takes_the_old_commit_hook_away(repo, capsys):
    hooks = repo.path / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    old = hooks / "pre-commit"
    old.write_text(OLD_HOOK, encoding="utf-8")
    assert repo.ch._install_hook() == 0
    assert not old.exists() and (hooks / "pre-push").is_file()
    assert (hooks / "pre-commit.old").read_text(encoding="utf-8") == OLD_HOOK
    old.write_text("make lint\npython scripts/check_hygiene.py\n", encoding="utf-8")
    assert repo.ch._install_hook() == 0
    assert old.read_text(encoding="utf-8").startswith("make lint\n")


def test_installing_overwrites_no_hook_set_aside_before(repo, capsys):
    hooks = repo.path / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / "pre-commit").write_text(OLD_HOOK, encoding="utf-8")
    (hooks / "pre-commit.old").write_text("mine\n", encoding="utf-8")
    assert repo.ch._install_hook() == 0
    assert (hooks / "pre-commit.old").read_text(encoding="utf-8") == "mine\n"


def test_installing_says_when_git_looks_for_hooks_elsewhere(repo, capsys):
    repo.git("config", "core.hooksPath", str(repo.path.parent / "shared"))
    assert repo.ch._install_hook() == 1
    assert "core.hooksPath" in capsys.readouterr().err
    assert not (repo.path / ".git" / "hooks" / "pre-push").exists()


def test_installing_leaves_another_upload_hook_alone(repo, capsys):
    hooks = repo.path / ".git" / "hooks"
    shutil.rmtree(hooks, ignore_errors=True)
    hooks.mkdir()
    for name, text in (("pre-push", "git lfs pre-push\n"), ("pre-commit", OLD_HOOK)):
        (hooks / name).write_text(text, encoding="utf-8")
    assert repo.ch._install_hook() == 1
    assert "not this project's" in capsys.readouterr().err
    assert (hooks / "pre-push").read_text(encoding="utf-8") == "git lfs pre-push\n"
    assert (hooks / "pre-commit").exists()
