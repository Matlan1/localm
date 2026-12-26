# SPDX-License-Identifier: AGPL-3.0-or-later
"""uv and pip start in LocaLM's own folder, whatever folder LocaLM was started in, and every
relative path of an install command keeps its meaning."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
import venv
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import config, pyinstall, runtime_location, selfcmd, setup_llama, uv_tool
from localm.plugins import deps

REPO = Path(__file__).resolve().parent.parent

BACKEND = '''
import base64, hashlib, os, zipfile

def _wheel(folder, name, files):
    info = name + "-1.0.dist-info/"
    files = {**files, info + "METADATA": "Metadata-Version: 2.1\\nName: " + name + "\\nVersion: 1.0\\n",
             info + "WHEEL": "Wheel-Version: 1.0\\nGenerator: t\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n"}
    rows = "".join(f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(t.encode()).digest()).decode().rstrip('=')},{len(t)}\\n"
                   for n, t in files.items())
    out = name + "-1.0-py3-none-any.whl"
    with zipfile.ZipFile(os.path.join(folder, out), "w") as z:
        for n, t in files.items():
            z.writestr(n, t)
        z.writestr(info + "RECORD", rows + info + "RECORD,,\\n")
    return out

def build_wheel(folder, config_settings=None, metadata_directory=None):
    return _wheel(folder, "smallpack", {"smallpack.py": "x = 1\\n"})

def build_editable(folder, config_settings=None, metadata_directory=None):
    return _wheel(folder, "smallpack", {"smallpack.pth": os.getcwd() + "\\n"})
'''


@pytest.fixture
def package(tmp_path):
    """A package that is built without downloading anything, in <tmp>/person/smallpack."""
    folder = tmp_path / "person" / "smallpack"
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text(textwrap.dedent("""
        [build-system]
        requires = []
        build-backend = "backend"
        backend-path = ["."]
        [project]
        name = "smallpack"
        version = "1.0"
    """), encoding="utf-8")
    (folder / "backend.py").write_text(BACKEND, encoding="utf-8")
    return folder


@pytest.fixture
def elsewhere(package, monkeypatch):
    """The folder LocaLM was started in: its uv.toml ends every uv that reads it."""
    folder = package.parent
    (folder / "uv.toml").write_text("this is no setting\n", encoding="utf-8")
    monkeypatch.chdir(folder)
    for name in list(os.environ):
        if name.upper().startswith(("UV_", "PIP_", "VIRTUAL_ENV", "CONDA")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("UV_OFFLINE", "1")
    return folder


@pytest.fixture(params=["a checkout", "installed with pip", "beside a foreign pyproject.toml"])
def installed(request, tmp_path, monkeypatch):
    """Where LocaLM is installed: a folder with its own pyproject.toml, or one inside the
    environment of the folder it was started in."""
    if request.param != "a checkout":
        site = tmp_path / "person" / ".venv" / "site-packages"
        site.mkdir(parents=True)
        monkeypatch.setattr(runtime_location, "install_root", lambda: site)
        if request.param == "beside a foreign pyproject.toml":
            (site / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1"\n', encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "person" / "data"))
    return request.param


@pytest.fixture
def python(tmp_path):
    """The interpreter of an environment of its own."""
    venv.create(tmp_path / "ours", with_pip=False)
    return str(tmp_path / "ours" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))


def _uv() -> str:
    uv = uv_tool.bundled_uv()
    assert uv, "the uv package is part of every install"
    return uv


def test_the_folder_s_settings_are_what_a_uv_started_there_reads(elsewhere, python):
    done = subprocess.run([_uv(), "pip", "install", "--python", python, "./smallpack"],
                          capture_output=True, text=True)
    assert done.returncode != 0 and "uv.toml" in done.stderr


def test_an_install_reads_no_settings_from_there_and_keeps_a_relative_path(elsewhere, installed, python):
    ok, out = deps._run_attempts(
        [[_uv(), "pip", "install", "--python", python, "--no-deps", "--target", "out", "./smallpack"]],
        config.contained_pip_env(), None)
    assert ok, out
    assert (elsewhere / "out" / "smallpack.py").is_file()


def test_the_runtime_package_goes_into_the_running_environment(elsewhere, installed, python, tmp_path, monkeypatch):
    ours, other = tmp_path / "ours", elsewhere / ".venv"
    venv.create(other, with_pip=False)
    monkeypatch.setattr(setup_llama.runtime_dir, "sys", SimpleNamespace(executable=python, platform=sys.platform))
    uv = _uv()
    monkeypatch.setattr(uv_tool, "own_uv", lambda root: uv)
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", None)
    assert setup_llama._install_runtime_wheel(Path("smallpack")) is True
    assert list(ours.rglob("smallpack.pth"))
    assert not list(other.rglob("smallpack*"))


def test_a_person_s_own_uv_settings_still_count(elsewhere, installed, python, tmp_path, monkeypatch):
    own = tmp_path / "settings"
    (own / "uv").mkdir(parents=True)
    (own / "uv" / "uv.toml").write_text('index-url = "https://packages.company.example/simple"\n', encoding="utf-8")
    monkeypatch.setenv("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME", str(own))
    cmd, env, folder = pyinstall.placed([_uv(), "pip", "install", "--python", python, "--show-settings", "x"],
                                        config.contained_pip_env())
    done = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, text=True)
    assert "packages.company.example" in done.stdout, done.stderr


def test_a_folder_that_cannot_be_written_is_said_and_nothing_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path)
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "cache").write_text("in the way", encoding="utf-8")
    assert not config.cache_dir().is_dir()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("an install was started"))
    said: list = []
    ok, out = deps._run_attempts([["uv", "pip", "install", "x"]], {}, said.append)
    assert not ok and out == said[-1]
    assert out.startswith("Nothing was installed: LocaLM cannot write to its folder")


def test_only_local_paths_are_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    here = str(tmp_path.resolve())
    given = ["uv", "pip", "install", "-r", "req.txt", "-e", ".[gpu]", "--target=out", "a/b", "torch==2.1",
             "x>=1,<2", "--index-url", "https://pypi.org/simple/", "y @ https://a.example/y.whl",
             "git+https://a.example/z", "--only-binary", ":all:", "localm[voice]"]
    cmd, _env, _folder = pyinstall.placed(given, {})
    changed = {a: b for a, b in zip(given, cmd, strict=True) if a != b}
    assert {k: os.path.realpath(v.partition("=")[2] if "=" in v else v) for k, v in changed.items()} == {
        "req.txt": os.path.join(here, "req.txt"), ".[gpu]": os.path.join(here, ".[gpu]"),
        "--target=out": os.path.join(here, "out"), "a/b": os.path.join(here, "a", "b")}


def test_the_paths_in_a_person_s_variables_keep_their_meaning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("company.toml", "c.txt", "wheels"):
        (tmp_path / name).mkdir()
    given = {"UV_CONFIG_FILE": "company.toml", "PIP_CONSTRAINT": "c.txt https://a.example/c.txt",
             "UV_FIND_LINKS": "wheels,https://a.example/w", "PIP_CONFIG_FILE": "not-there.ini",
             "PIP_INDEX_URL": "https://a.example/simple", "OTHER": "c.txt"}
    no_settings = {"PIP_CONFIG_FILE": os.devnull}
    assert pyinstall.placed(["uv", "pip", "install", "x"], no_settings)[1] == no_settings
    _cmd, env, _folder = pyinstall.placed(["uv", "pip", "install", "x"], given)
    assert env == {**given, "UV_CONFIG_FILE": os.path.abspath("company.toml"),
                   "PIP_CONSTRAINT": os.path.abspath("c.txt") + " https://a.example/c.txt",
                   "UV_FIND_LINKS": os.path.abspath("wheels") + ",https://a.example/w"}


#: Files whose install commands start in the install folder by themselves.
OWN_PLACE = ("localm/update_mechanism/", "localm/updater", "localm/plugins/coder/", "localm/pyinstall.py")


def test_every_install_command_goes_through_the_one_helper():
    found = set()
    for path in sorted((REPO / "localm").rglob("*.py")):
        name = path.relative_to(REPO).as_posix()
        if name.startswith(OWN_PLACE):
            continue
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.List, ast.Call)):
                words = [e.value for e in (node.elts if isinstance(node, ast.List) else node.args)
                         if isinstance(e, ast.Constant)]
                if any(words[i:i + 2] in (["pip", "install"], ["pip", "uninstall"]) for i in range(len(words))):
                    found.add(name)
    through_deps = {"localm/plugins/own_env.py"}
    through_run = {"localm/media/managed_comfy_fresh.py"}
    assert through_deps | through_run <= found and "localm/plugins/deps.py" in found
    for name in sorted(found - through_deps - through_run):
        source = (REPO / name).read_text(encoding="utf-8")
        assert "pyinstall.placed(" in source or "pyinstall.start_folder(" in source, name
    assert selfcmd.module_argv("pip", "install")[1] == "-P"
