# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm.selfcmd: a child Python takes no module from the folder it starts in, and no
launch in a shipped file is built without that."""

import ast
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from localm import selfcmd

ROOT = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)



def _hygiene():
    spec = importlib.util.spec_from_file_location("check_hygiene_launches",
                                                  ROOT / "scripts" / "check_hygiene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def test_no_shipped_file_starts_a_python_that_reads_its_folder():
    gate = _hygiene()
    assert gate._child_python_start_violations(gate._tracked_files()) == []


@pytest.mark.parametrize("source", [
    "[sys.executable, '-m', 'localm', 'gui']", "[python, '-m', 'pip', 'list']",
    "[str(venv_python), '-m', 'venv', d]", "['-m', 'localm.hwdetect']", "['-c', CODE]",
    "[interpreter_for_localm_children(), '-u', '-m', 'localm.x']", "[program, '-m', 'localm', *argv]",
    "(sys.executable, '-m', 'localm')", "[sys.executable, '-c', code]",
])
def test_the_gate_sees_each_shape_of_a_hand_built_launch(source):
    assert _hygiene().unsafe_python_launches(ast.parse(source)) == [1]


@pytest.mark.parametrize("line", [
    ".venv\\Scripts\\python -m localm gui", '"%PY%" -m localm %*', '"$HERE/.venv/bin/python" -c "import x"',
    "exec python3 -m localm serve", ".venv/bin/python -u -m pip list", 'start "" pythonw.exe -m localm gui',
])
def test_the_gate_sees_each_shape_of_a_script_launch(line):
    assert _hygiene().unsafe_shell_launches(line) == [1]


@pytest.mark.parametrize("line", [
    '"%PY%" -P -m localm %*', "python -I -S -c \"pass\"", "exec localm serve",
    "echo  run python -m localm gui", "# python -m localm gui", "python -m http.server",
])
def test_the_gate_leaves_safe_and_printed_lines(line):
    assert _hygiene().unsafe_shell_launches(line) == []


@pytest.mark.parametrize("rel,text", [
    ("localm/new.py", "import sys\nA = [sys.executable, '-m', 'localm']\n"),
    ("new.sh", "python3 -c 'import localm'\n"),
    ("docker/new.sh", "python -m localm serve\n"),
], ids=["python", "root script", "docker script"])
def test_the_hygiene_gate_refuses_a_new_start(tmp_path, monkeypatch, rel, text):
    gate = _hygiene()
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(gate, "REPO", tmp_path)
    problems = gate._child_python_start_violations([tmp_path / rel])
    assert len(problems) == 1 and rel in problems[0], problems
    assert "_child_python_start_violations" in gate._CHECK_ORDER


def test_real_commands_run_from_a_folder_holding_another_localm_do_not_run_it(tmp_path):
    """Each command starts helper processes of its own."""
    folder, home, mark = tmp_path / "folder", tmp_path / "home", tmp_path / "ran.txt"
    (folder / "localm").mkdir(parents=True)
    body = ("import os, pathlib\n"
            "pathlib.Path(os.environ['LOCALM_PLANTED_MARK']).write_text(__name__)\n")
    for name in ("__init__.py", "__main__.py"):
        (folder / "localm" / name).write_text(body, encoding="utf-8")
    (folder / "tiny.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    home.mkdir()
    (home / "config.json").write_text(json.dumps(
        {"mode": "full", "update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")
    env = dict(os.environ, LOCALM_HOME=str(home), LOCALM_PLANTED_MARK=str(mark))
    env.pop("PYTHONPATH", None)
    for command in (["gpus"], ["doctor"], ["scan", "."], ["add", "tiny.gguf"]):
        done = subprocess.run(
            [sys.executable, "-P", "-m", "localm", *command], cwd=str(folder), env=env,
            capture_output=True, text=True, errors="replace", timeout=600,
            stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
        assert not mark.exists(), (command, mark.read_text())
        assert "Traceback" not in done.stderr, (command, done.stderr[-3000:])


def test_the_batch_launchers_start_localm_with_safe_path():
    for name, expected in (("localm.bat", 2), ("setup.bat", 0)):
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        launches = [line for line in text.splitlines()
                    if ('"%PY%"' in line and " localm " in line) or "-m localm gui" in line]
        assert len(launches) == expected, (name, launches)
        for line in launches:
            assert "-P -m localm" in line, (name, line)
    # setup.bat's shortcut is made by this module.
    assert 'selfcmd.argv("gui")' in (ROOT / "localm" / "winshortcut.py").read_text(encoding="utf-8")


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
    """updater_old_clients runs among the files of an older version, which has no
    selfcmd.py."""
    shutil.copyfile(ROOT / "localm" / "updater_old_clients.py", tmp_path / "updater_old_clients.py")
    spec = importlib.util.spec_from_file_location("_old_clients_copy", tmp_path / "updater_old_clients.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        why = module._says_version(sys.executable, tmp_path, "9.9.9", dict(os.environ))
    finally:
        del sys.modules[spec.name]
    assert why is None or "does not start as localm 9.9.9" in why, why
