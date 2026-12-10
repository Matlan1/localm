# SPDX-License-Identifier: AGPL-3.0-or-later
"""selfcmd.argv: a child localm imports this interpreter's localm, wherever it starts."""

import ast
import subprocess
import sys
from pathlib import Path

from localm import selfcmd

ROOT = Path(__file__).resolve().parent.parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Spawns of the update path and of older releases, which run with the install root as cwd.
BY_HAND = {
    "localm/_apply_update.py", "localm/_update_parent.py",
    "localm/setup_llama/repair.py",
    "localm/setup_spec.py", "localm/updater_components.py", "localm/updater_old_clients.py",
    "localm/updater_runtime.py",
}


def test_argv_is_this_interpreter_with_safe_path_and_flags_before_the_module():
    assert selfcmd.argv("gui", "--no-browser") == [sys.executable, "-P", "-m", "localm", "gui", "--no-browser"]
    assert selfcmd.argv("pull", flags=("-X", "utf8")) == [sys.executable, "-P", "-X", "utf8", "-m", "localm", "pull"]
    assert selfcmd.argv(python="py")[0] == "py"


def test_a_child_started_in_a_folder_holding_another_localm_runs_this_one(tmp_path):
    (tmp_path / "localm").mkdir()
    (tmp_path / "localm" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "localm" / "__main__.py").write_text("print('the other localm')\n", encoding="utf-8")
    done = subprocess.run(selfcmd.argv("--version"), cwd=str(tmp_path), capture_output=True, text=True,
                          timeout=120, stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    assert "the other localm" not in done.stdout
    assert done.returncode == 0 and "version" in done.stdout, (done.stdout, done.stderr[-2000:])


def _hand_built(tree) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.List) and node.elts and ast.unparse(node.elts[0]) == "sys.executable":
            words = [e.value if isinstance(e, ast.Constant) else None for e in node.elts]
            count += sum(1 for i in range(len(words) - 1) if words[i] == "-m" and words[i + 1] == "localm")
    return count


def test_no_spawn_outside_the_update_path_builds_dash_m_localm_by_hand():
    found = {}
    for path in (ROOT / "localm").rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel in BY_HAND or rel.startswith("localm/update_mechanism/"):
            continue
        n = _hand_built(ast.parse(path.read_text(encoding="utf-8")))
        if n:
            found[rel] = n
    assert found == {}


def test_the_update_preparation_runs_this_localm_from_a_folder_holding_another(tmp_path, monkeypatch):
    from localm.cli import update_prepare
    (tmp_path / "localm").mkdir()
    (tmp_path / "localm" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "localm" / "__main__.py").write_text("print('the other localm')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    lines = []
    code, _last = update_prepare._run_localm(["--version"], lines.append)
    assert not any("the other localm" in line for line in lines), lines
    assert code == 0 and any("version" in line for line in lines), lines
