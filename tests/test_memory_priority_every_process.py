# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every localm process runs at very low memory priority: the CLI entry and
every worker localm spawns call _mp_spawn.prepare_localm_process, which sets
MEMORY_PRIORITY_VERY_LOW, reads it back, logs it once, and makes os.utime let
other threads run (tests/test_filetimes.py)."""

import ast
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import localm

ROOT = Path(localm.__file__).parent
HELPER = "prepare_localm_process"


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


def test_the_localcoder_command_lowers_its_memory_priority():
    hit = _resolve("localm.plugins.coder.cli._main", "console_main")
    assert hit is not None and _reaches_helper(*hit, depth=0)


@pytest.mark.skipif(sys.platform != "win32", reason="memory priority is a Windows setting")
def test_the_helper_sets_very_low_reads_it_back_and_children_inherit_it():
    code = (
        "import subprocess, sys\n"
        "import ctypes\n"
        "from localm._mp_spawn import memory_priority, prepare_localm_process\n"
        "from localm.procs import _set_memory_priority\n"
        "_set_memory_priority(ctypes.windll.kernel32.GetCurrentProcess(), 5)\n"
        "before = memory_priority()\n"
        "after = prepare_localm_process('test')\n"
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


# --------------------------------------------------------------------------- #
#  programs opened for the user start at normal memory priority                #
# --------------------------------------------------------------------------- #

_READ_PRIORITY = (
    "import sys; sys.path.insert(0, {root!r}); "
    "from localm._mp_spawn import memory_priority; "
    "open({out!r}, 'w').write(str(memory_priority()))"
)


@pytest.mark.skipif(sys.platform != "win32", reason="memory priority is a Windows setting")
def test_a_program_started_for_the_user_and_its_children_run_at_normal_priority(tmp_path):
    out = str(tmp_path / "prio.txt")
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(_READ_PRIORITY.format(root=str(ROOT.parent), out=out))
    child = tmp_path / "child.py"
    child.write_text("import subprocess, sys\n"
                     f"subprocess.run([sys.executable, {str(grandchild)!r}], creationflags=0x08000000)\n")
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT.parent)!r})\n"
        "from localm._mp_spawn import lower_memory_priority, memory_priority\n"
        "from localm.procs import start_at_normal_memory_priority\n"
        "lower_memory_priority()\n"
        f"proc = start_at_normal_memory_priority([sys.executable, {str(child)!r}])\n"
        "print(memory_priority(), proc.wait(60))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, creationflags=0x08000000)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split() == ["1", "0"]
    assert Path(out).read_text() == "5"


@pytest.mark.skipif(sys.platform != "win32", reason="memory priority is a Windows setting")
def test_the_browser_a_very_low_localm_opens_runs_at_normal_priority(tmp_path):
    out = str(tmp_path / "prio.txt")
    script = tmp_path / "browser.py"
    script.write_text(_READ_PRIORITY.format(root=str(ROOT.parent), out=out))
    browser = f'"{sys.executable}" "{script}" %s'.replace("\\", "/")
    code = (
        "import sys, webbrowser\n"
        f"sys.path.insert(0, {str(ROOT.parent)!r})\n"
        "from localm._mp_spawn import lower_memory_priority, memory_priority\n"
        "from localm import procs\n"
        "lower_memory_priority()\n"
        "print(memory_priority(), procs.open_for_user(webbrowser.open, 'http://127.0.0.1:9/'))\n"
    )
    import os
    env = dict(os.environ, BROWSER=browser)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120, env=env, creationflags=0x08000000)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split() == ["1", "True"]
    import time
    deadline = time.monotonic() + 30
    while not Path(out).exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert Path(out).read_text() == "5"


def _fake_startfile():
    """A stand-in for ``os.startfile`` with its module and name."""
    def startfile(*args, **kwargs):
        return None
    startfile.__module__ = "nt"
    return startfile


def _fake_browser(name):
    """A stand-in for ``webbrowser.<name>`` with its module and name."""
    def opener(*args, **kwargs):
        return True
    opener.__module__, opener.__name__ = "webbrowser", name
    return opener


@pytest.mark.parametrize("call_name, arg, kind", [
    ("startfile", "C:/x.txt", "startfile"),
    ("open", "http://127.0.0.1:1/", "browser"),
    ("open_new_tab", "http://127.0.0.1:1/", "browser"),
])
def test_open_for_user_opens_through_the_normal_priority_trampoline(monkeypatch, call_name, arg,
                                                                    kind):
    import os
    from localm import procs
    monkeypatch.setattr(procs.sys, "platform", "win32")
    if call_name == "startfile":
        monkeypatch.setattr(os, "startfile", _fake_startfile(), raising=False)
        call = os.startfile  # type: ignore[attr-defined]
    else:
        call = _fake_browser(call_name)
    started = []

    class _Proc:
        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(procs, "start_at_normal_memory_priority",
                        lambda argv: started.append(argv) or _Proc())
    monkeypatch.setattr(procs, "_own_children", lambda: set())
    procs.open_for_user(call, arg)
    assert len(started) == 1
    assert started[0][-1] == arg and started[0][-2] == procs._TRAMPOLINE_CODE[kind]


def test_other_calls_and_platforms_are_called_directly(monkeypatch):
    import webbrowser
    from localm import procs
    calls = []
    monkeypatch.setattr(procs, "start_at_normal_memory_priority",
                        lambda argv: pytest.fail("trampoline used"))
    monkeypatch.setattr(procs, "_own_children", lambda: set())
    monkeypatch.setattr(procs.sys, "platform", "win32")
    procs.open_for_user(lambda *a: calls.append(a), ["xdg-open", "f"])
    monkeypatch.setattr(procs.sys, "platform", "linux")
    monkeypatch.setattr(webbrowser, "open", lambda url: calls.append(url) or True)
    procs.open_for_user(webbrowser.open, "http://x/")
    assert calls == [(["xdg-open", "f"],), "http://x/"]


def test_a_failed_startfile_trampoline_raises(monkeypatch):
    import os
    from localm import procs
    monkeypatch.setattr(procs.sys, "platform", "win32")
    monkeypatch.setattr(os, "startfile", _fake_startfile(), raising=False)

    class _Proc:
        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(procs, "start_at_normal_memory_priority", lambda argv: _Proc())
    monkeypatch.setattr(procs, "_own_children", lambda: set())
    with pytest.raises(OSError, match="could not open"):
        procs.open_for_user(os.startfile, "C:/missing.txt")  # type: ignore[attr-defined]


def test_a_browser_trampoline_that_cannot_start_returns_false(monkeypatch, caplog):
    from localm import procs
    monkeypatch.setattr(procs.sys, "platform", "win32")

    def _fail(argv):
        raise OSError("no interpreter")

    monkeypatch.setattr(procs, "start_at_normal_memory_priority", _fail)
    monkeypatch.setattr(procs, "_own_children", lambda: set())
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert procs.open_for_user(_fake_browser("open"), "http://127.0.0.1:1/") is False
    assert any("opening the browser failed: no interpreter" in r.getMessage()
               for r in caplog.records)
