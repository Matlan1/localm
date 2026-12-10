# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every localm process runs at very low memory priority: the CLI entry and
every worker localm spawns call _mp_spawn.lower_and_report_memory_priority,
which sets MEMORY_PRIORITY_VERY_LOW, reads it back and logs it once."""

import ast
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import localm

ROOT = Path(localm.__file__).parent
HELPER = "lower_and_report_memory_priority"


def _modules():
    out = {}
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT.parent).with_suffix("")
        name = ".".join(rel.parts)
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")]
        out[name] = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    return out


MODULES = _modules()


def _functions(tree):
    """Function definitions by name, a module-level one over a nested one."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.setdefault(n.name, n)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[n.name] = n
    return out


def _imported(tree, module_name):
    """Names a module imports from another localm module: name -> module."""
    out = {}
    package = module_name.rsplit(".", 1)[0]
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            if n.level:
                base = module_name.split(".")
                base = base[: len(base) - n.level]
                src = ".".join(base + ([n.module] if n.module else []))
            else:
                src = n.module or ""
            for alias in n.names:
                out[alias.asname or alias.name] = src
    return out


def _resolve(module_name, func_name):
    tree = MODULES.get(module_name)
    if tree is None:
        return None
    funcs = _functions(tree)
    if func_name in funcs:
        return module_name, funcs[func_name]
    src = _imported(tree, module_name).get(func_name)
    if src and src in MODULES:
        return _resolve(src, func_name)
    return None


def _reaches_helper(module_name, func, depth=4, seen=None):
    seen = seen or set()
    key = (module_name, func.name)
    if key in seen:
        return False
    seen.add(key)
    for n in ast.walk(func):
        if isinstance(n, ast.Call):
            name = (n.func.id if isinstance(n.func, ast.Name)
                    else n.func.attr if isinstance(n.func, ast.Attribute) else None)
            if name == HELPER:
                return True
            if name and depth > 0:
                hit = _resolve(module_name, name)
                if hit and _reaches_helper(hit[0], hit[1], depth - 1, seen):
                    return True
    return False


def _is_spawn(node):
    """Whether *node* is a ``<x>.Process(...)`` call that starts a process:
    any but ``psutil.Process``, which looks one up."""
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Process"
            and not (isinstance(node.func.value, ast.Name) and node.func.value.id == "psutil"))


def _process_targets():
    """(module, target name) of every ``*.Process(target=<name>)`` in localm."""
    found = []
    for module_name, tree in MODULES.items():
        for n in ast.walk(tree):
            if _is_spawn(n):
                for kw in n.keywords:
                    if kw.arg == "target" and isinstance(kw.value, ast.Name):
                        found.append((module_name, kw.value.id))
    return sorted(found)


def test_every_process_call_names_its_target_as_a_plain_function():
    odd = []
    for module_name, tree in MODULES.items():
        for n in ast.walk(tree):
            if _is_spawn(n):
                targets = [kw.value for kw in n.keywords if kw.arg == "target"]
                if n.args or len(targets) != 1 or not isinstance(targets[0], ast.Name):
                    odd.append(f"{module_name}:{n.lineno}")
    assert odd == [], "a Process(...) this test cannot follow to its target"


def test_the_enumeration_finds_the_known_workers():
    targets = {t for _m, t in _process_targets()}
    assert {"_runner_entry", "_runner_main", "worker_main", "_worker_main",
            "_worker_spawn_probe", "_hf_backend_probe"} <= targets
    assert len(_process_targets()) >= 8


@pytest.mark.parametrize("module_name, target", _process_targets())
def test_every_spawned_worker_lowers_its_memory_priority(module_name, target):
    hit = _resolve(module_name, target)
    assert hit is not None, f"cannot find {target} from {module_name}"
    assert _reaches_helper(*hit), f"{module_name}.{target} never calls {HELPER}"


def test_the_cli_entry_lowers_its_memory_priority():
    hit = _resolve("localm.cli._core", "main")
    assert hit is not None and _reaches_helper(*hit, depth=0)


@pytest.mark.skipif(sys.platform != "win32", reason="memory priority is a Windows setting")
def test_the_helper_sets_very_low_reads_it_back_and_children_inherit_it():
    code = (
        "import subprocess, sys\n"
        "from localm._mp_spawn import lower_and_report_memory_priority, memory_priority\n"
        "before = memory_priority()\n"
        "after = lower_and_report_memory_priority('test')\n"
        "child = subprocess.run([sys.executable, '-c', 'from localm._mp_spawn import "
        "memory_priority; print(memory_priority())'], capture_output=True, text=True,"
        " creationflags=0x08000000).stdout.strip()\n"
        "print(before, after, child)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, creationflags=0x08000000)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["5", "1", "1"]


def test_off_windows_nothing_is_set(monkeypatch):
    import localm._mp_spawn as spawn
    monkeypatch.setattr(spawn, "_memory_priority_lowered", False)
    monkeypatch.setattr(spawn.sys, "platform", "linux")
    assert spawn.lower_memory_priority() is False
    assert spawn.memory_priority() is None
    assert spawn._memory_priority_lowered is False


@pytest.mark.parametrize("platform, lowered, read_back, level", [
    ("win32", True, 1, logging.INFO),
    ("win32", True, 5, logging.WARNING),
    ("win32", False, 5, logging.WARNING),
    ("win32", False, None, logging.WARNING),
    ("linux", False, None, logging.DEBUG),
])
def test_the_outcome_is_logged_once_at_its_level(monkeypatch, caplog, platform, lowered,
                                                 read_back, level):
    import localm._mp_spawn as spawn
    monkeypatch.setattr(spawn.sys, "platform", platform)
    monkeypatch.setattr(spawn, "lower_memory_priority", lambda: lowered)
    monkeypatch.setattr(spawn, "memory_priority", lambda: read_back)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert spawn.lower_and_report_memory_priority("w") == read_back
    records = [r for r in caplog.records if r.name == "localm"]
    assert [r.levelno for r in records] == [level]
    assert records[0].getMessage().startswith("w: ")
