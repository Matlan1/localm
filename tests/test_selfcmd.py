# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm.selfcmd: a child Python takes no module from the folder it starts in, and no
launch in a shipped file is built without that."""

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from localm import selfcmd

ROOT = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: Files whose launches without -P or -I are meant: ``{path: (count, why)}``.
BY_HAND = {
    "installer/gui.py": (9, "setup runs these in the install folder, some before localm is installed"),
    "localm/plugins/coder/predone_checks.py": (2, "runs the user's tool on the user's project"),
    "localm/plugins/coder/pycheck.py": (1, "its flags variable holds -I"),
    "localm/plugins/coder/tools/shell.py": (2, "runs the user's tests, which import from their folder"),
    "localm/selfcmd.py": (1, "its -c code takes the working folder off the path itself"),
}
#: Modules that localm runs with ``-m`` for itself.
OWN_MODULES = {"localm", "pip", "venv", "playwright"}
#: Names that mark the first element of a list as a Python interpreter.
PYTHON_MARKS = ("python", "exe", "interpreter", "program", "branded")


def _plant(folder: Path, *names: str) -> None:
    """A package of each name in *folder* whose ``-m`` run prints ``PLANTED <name>``."""
    for name in names:
        (folder / name).mkdir()
        (folder / name / "__init__.py").write_text("", encoding="utf-8")
        (folder / name / "__main__.py").write_text(f"print('PLANTED {name}')\n", encoding="utf-8")


def _run(argv: list, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, timeout=180,
                          stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)


def test_argv_is_this_interpreter_with_safe_path_and_flags_before_the_module():
    assert selfcmd.argv("gui", "--no-browser") == [sys.executable, "-P", "-m", "localm", "gui", "--no-browser"]
    assert selfcmd.argv("pull", flags=("-X", "utf8")) == [sys.executable, "-P", "-X", "utf8", "-m", "localm", "pull"]
    assert selfcmd.argv(python="py")[0] == "py"


def test_module_argv_and_code_argv_place_the_flags_the_same_way():
    assert selfcmd.module_argv("pip", "list", python="py", flags=("-u",)) == ["py", "-P", "-u", "-m", "pip", "list"]
    assert selfcmd.code_argv("pass", "a", python="py") == ["py", "-P", "-c", "pass", "a"]


@pytest.mark.parametrize("build", [
    lambda: selfcmd.argv("--version"),
    lambda: selfcmd.module_argv("localm", "--version"),
    lambda: selfcmd.code_argv("import localm.__main__ as m; m.main(['--version'])"),
], ids=["argv", "module_argv", "code_argv"])
def test_a_child_started_in_a_folder_holding_another_localm_runs_this_one(tmp_path, build):
    _plant(tmp_path, "localm")
    done = _run(build(), tmp_path)
    assert "PLANTED" not in done.stdout, done.stdout
    assert done.returncode == 0 and "version" in done.stdout, (done.stdout, done.stderr[-2000:])


def test_a_pip_child_does_not_run_a_pip_lying_in_its_folder(tmp_path):
    _plant(tmp_path, "pip")
    done = _run(selfcmd.module_argv("pip", "--version"), tmp_path)
    assert "PLANTED" not in done.stdout, done.stdout


def test_a_foreign_module_run_does_not_take_a_module_from_its_folder(tmp_path):
    _plant(tmp_path, "venv")
    (tmp_path / "runpy.py").write_text("print('PLANTED runpy')\n", encoding="utf-8")
    done = _run(selfcmd.foreign_argv(sys.executable, "venv", "--help"), tmp_path)
    assert "PLANTED" not in done.stdout, done.stdout
    assert done.returncode == 0 and done.stdout.startswith("usage:"), (done.stdout, done.stderr[-2000:])


@pytest.mark.parametrize("safe_path", ["", "1"], ids=["plain", "PYTHONSAFEPATH"])
def test_a_foreign_module_run_keeps_arguments_variables_and_user_site(tmp_path, monkeypatch, safe_path):
    if safe_path:
        monkeypatch.setenv("PYTHONSAFEPATH", safe_path)
    package = tmp_path / "path" / "shown"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text(
        "import json, sys\nprint(json.dumps([sys.argv[1:], __name__, sys.flags.no_user_site,"
        " sys.flags.ignore_environment]))\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "path"))
    plain = _run([sys.executable, "-P", "-m", "shown", "a b", "-m"], tmp_path)
    done = _run(selfcmd.foreign_argv(sys.executable, "shown", "a b", "-m"), tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == plain.stdout and '["a b", "-m"]' in done.stdout


def _unsafe(tree) -> list:
    """Line numbers of the list displays that start a Python on ``-m <module>`` or
    ``-c <code>`` without ``-P`` or ``-I``: a module of :data:`OWN_MODULES` after any first
    element, another module or code right after an interpreter, or a list that begins
    with the switch and is handed to an interpreter elsewhere."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.List) or len(node.elts) < 2:
            continue
        words = [e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None
                 for e in node.elts]
        if "-P" in words or "-I" in words:
            continue
        python = any(mark in ast.unparse(node.elts[0]).lower() for mark in PYTHON_MARKS)
        for i, word in enumerate(words[:-1]):
            own = word == "-m" and (words[i + 1] or "").split(".")[0] in OWN_MODULES
            other = word == "-m" and python and i == 1
            code = word == "-c" and python and words[i - 1] != "sh"
            handed = (i == 0 and word == "-c" and isinstance(node.elts[1], ast.Name)
                      and node.elts[1].id.isupper())
            if own or other or code or handed:
                found.append(node.lineno)
                break
    return found


def test_no_shipped_python_file_starts_a_python_that_reads_its_folder():
    files = [ROOT / "launcher.pyw", *(ROOT / "localm").rglob("*.py"), *(ROOT / "installer").rglob("*.py")]
    found = {}
    for path in files:
        lines = _unsafe(ast.parse(path.read_text(encoding="utf-8")))
        if lines:
            found[path.relative_to(ROOT).as_posix()] = lines
    allowed = {name: count for name, (count, _why) in BY_HAND.items()}
    assert {name: len(lines) for name, lines in found.items()} == allowed, found


@pytest.mark.parametrize("source", [
    "[sys.executable, '-m', 'localm', 'gui']", "[python, '-m', 'pip', 'list']",
    "[str(venv_python), '-m', 'venv', d]", "['-m', 'localm.hwdetect']", "['-c', CODE]",
    "[interpreter_for_localm_children(), '-u', '-m', 'localm.x']", "[program, '-m', 'localm', *argv]",
])
def test_the_scan_sees_each_shape_of_a_hand_built_launch(source):
    assert _unsafe(ast.parse(source)) == [1]


def test_the_batch_launchers_start_localm_with_safe_path():
    for name, expected in (("localm.bat", 2), ("setup.bat", 1)):
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        launches = [line for line in text.splitlines()
                    if ('"%PY%"' in line and " localm " in line) or "-m localm gui" in line]
        assert len(launches) == expected, (name, launches)
        for line in launches:
            assert "-P -m localm" in line, (name, line)


def test_the_update_preparation_runs_this_localm_from_a_folder_holding_another(tmp_path, monkeypatch):
    from localm.cli import update_prepare
    _plant(tmp_path, "localm")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    lines = []
    code, _last = update_prepare._run_localm(["--version"], lines.append)
    assert not any("PLANTED" in line for line in lines), lines
    assert code == 0 and any("version" in line for line in lines), lines


def test_the_old_clients_start_still_works_once_an_older_version_is_back(tmp_path):
    """updater_old_clients builds its command line after the files of an older version,
    which has no selfcmd.py, were put back."""
    for name in ("selfcmd.py", "updater_old_clients.py"):
        shutil.copyfile(ROOT / "localm" / name, tmp_path / name)
    spec = importlib.util.spec_from_file_location("_old_clients_copy", tmp_path / "updater_old_clients.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        (tmp_path / "selfcmd.py").unlink()
        lines = []
        (tmp_path / "VERSION").write_text("9.9.9\n", encoding="utf-8")
        why = module._says_version(sys.executable, tmp_path, "9.9.9", dict(os.environ))
        lines.append(why)
    finally:
        del sys.modules[spec.name]
    assert why is None or "does not start as localm 9.9.9" in why, lines
