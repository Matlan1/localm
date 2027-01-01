# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commands for other programs that are put together or taken apart by hand, searched for in all
product and script code: a shell program's argument list with a part that is not fixed text, a
``cmd /c`` line built as one text, a split whose quoting rules depend on the platform, and a
command run through a shell.

A place that may stand as it is has a mark below with what makes it so."""
from __future__ import annotations

import ast
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("localm", "installer", "scripts", "docker", "launcher.pyw", "localm.py", "hatch_build.py")

_SHELLS = {"cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "sh", "bash"}
_RUN_TEXT = {"/c", "/k", "-c", "-command", "-encodedcommand"}
# Run text in a shell whatever the program in front of it is called.
_ALWAYS = {"-command", "-encodedcommand"}
# A call that hands its text to a shell.
_SHELL_CALLS = {"os.system", "os.popen", "subprocess.getoutput", "subprocess.getstatusoutput",
                "asyncio.create_subprocess_shell"}
# The start of a command line for cmd inside a text that is put together: the program by
# name, or a quoted part that is filled in, then its switches up to /c.
_CMD_LINE = re.compile(r"(?:\bcmd(?:\.exe)?[\"']?|\{\}\")(?:\s+/[a-z](?::[a-z]+)?)*\s+/[ck]\b", re.I)

SAY = ("puts a command together or takes one apart by hand: a space, a quote or an & in a name or in "
       "what a person typed then changes what runs. Hand the program a list of arguments without a "
       "shell; give a PowerShell or cmd text its values in environment variables; for a Windows command "
       "line use localm.cmdline (windows_line for a line a person typed, split_windows_rules to split "
       "one). Or mark the place here with what makes it safe.")

# File and function: (how many such places it holds, what makes them harmless or why they stand).
MARKS = {
    "installer/gui.py find_venv_lockers":
        (1, "The PowerShell text is fixed; the folder reaches it in an environment variable."),
    "installer/gui.py _own_process_tree":
        (1, "The PowerShell text is fixed; the process number reaches it in an environment variable."),
    "launcher.pyw terminal_command":
        (1, "The sh line is made by _posix_hold_script with shlex.join, which quotes every part."),
    "localm/hwdetect.py _win_driverless":
        (1, "The PowerShell text is a constant of the module; nothing is put into it."),
    "localm/winshortcut.py link_path":
        (1, "The PowerShell text is put together from constants of the module only."),
    "localm/winshortcut.py make":
        (1, "The text holds constants and field names only; every value reaches it in an environment "
            "variable."),
    "localm/plugins/coder/agent/execution.py _shell_paths_outside_scope":
        (1, "Splits only to warn about paths outside the folder; nothing runs from the parts."),
    "localm/plugins/coder/verify.py _missing_program":
        (1, "Splits only to read the first word, the program's name, to say that it is missing."),
    "launcher.pyw _windows_command_line":
        (1, "Every argument is quoted by _quote_arg_for_cmd, which refuses one it cannot quote."),
    "localm/media/comfy_client.py _launch_and_wait":
        (1, "The line is the launch command the owner typed, handed to cmd as localm.cmdline gives it."),
    "localm/plugins/coder/syntaxcheck.py _powershell_errors":
        (1, "The PowerShell text is a constant of the module; the file's text reaches it on standard input."),
    "localm/plugins/coder/script_tests.py pester_plan":
        (1, "The PowerShell text is fixed; every file and value after it is in single quotes with each kind of single "
            "quote doubled (_quoted), and the only other words are option names from a fixed list."),
    "localm/plugins/coder/mcp_launch.py batch_command_line":
        (1, "Every argument is quoted by _quoted, and % in the script's path is escaped."),
    "localm/plugins/coder/tools/base.py platform_shell":
        (2, "The caller's whole command line is handed to the shell as it is; nothing is put into it."),
    "localm/plugins/coder/verify.py run_verify":
        (1, "Splits only to read the program's name (and for Deno whether task is one of the words); "
            "what runs is the text as typed, with fixed offline options added for a command localm "
            "found itself, never the parts."),
}


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def _is_true(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _shell(node) -> str:
    """The name of the shell *node* stands for: a text naming one, by path or not, or a call
    that looks one up; "" for anything else."""
    if isinstance(node, ast.Call) and len(node.args) == 1:
        node = node.args[0]
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value.replace("\\", "/").rsplit("/", 1)[-1].lower()
        return name if name in _SHELLS else ""
    return ""


def _built(node) -> str:
    """The fixed parts of a text that is put together, "" for any other node."""
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        sides = [n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else _built(n) or "{}"
                 for n in (node.left, node.right)]
        return "".join(sides) if sides != ["{}", "{}"] else ""
    return ""


def _glued(node) -> bool:
    if isinstance(node, (ast.List, ast.Tuple)):
        words = {e.value.lower() for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        shell = any(_shell(e) for e in node.elts)
        runs_text = bool(words & _ALWAYS or (shell and words & _RUN_TEXT))
        # The program itself may be looked up; what stands after it is what counts.
        return runs_text and any(not isinstance(e, ast.Constant) and not _shell(e) for e in node.elts[1:])
    if isinstance(node, ast.BinOp) and isinstance(node.left, (ast.List, ast.Tuple)):
        # A shell's argument list with something added to it.
        return _glued(ast.List(elts=[*node.left.elts, node.right]))
    if isinstance(node, (ast.JoinedStr, ast.BinOp)):
        return bool(_CMD_LINE.search(_built(node)))
    if not isinstance(node, ast.Call):
        return False
    name = _dotted(node.func)
    if name in _SHELL_CALLS or any(k.arg == "shell" and _is_true(k.value) for k in node.keywords):
        return True
    return name == "shlex.split" and any(k.arg == "posix" and not _is_true(k.value) for k in node.keywords)


def commands(source: str) -> list:
    """``(function, line)`` of every such place in *source*."""
    found = []

    def walk(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if _glued(node) and (function, node.lineno) not in found:
            found.append((function, node.lineno))
        for child in ast.iter_child_nodes(node):
            walk(child, function)

    walk(ast.parse(source), "<module>")
    return found


def _files() -> list:
    """The Python files of FOLDERS that git tracks; without a git checkout, every one."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", *FOLDERS], cwd=ROOT, capture_output=True,
                            text=True, encoding="utf-8")
    if listed.returncode == 0:
        paths = [ROOT / name for name in listed.stdout.split("\0") if name]
    else:
        paths = [p for name in FOLDERS for p in ([ROOT / name] if "." in name else (ROOT / name).rglob("*.py*"))]
    return sorted(p for p in paths if p.suffix in (".py", ".pyw") and p.is_file())


def test_no_command_is_glued_or_split_by_hand():
    files = _files()
    assert {"cmdline.py", "launcher.pyw"} <= {p.name for p in files}, "the search reads no product code"
    found = Counter()
    for path in files:
        where = path.relative_to(ROOT).as_posix()
        for function, _line in commands(path.read_text(encoding="utf-8")):
            found[f"{where} {function}"] += 1
    new = sorted(site for site, count in found.items() if count > MARKS.get(site, (0, ""))[0])
    gone = sorted(site for site, (count, _) in MARKS.items() if found.get(site, 0) < count)
    assert not new and not gone, "\n".join(
        [*(f"{site}\n    {SAY}" for site in new),
         *(f"{site}\n    This mark matches nothing any more: remove it." for site in gone)])


@pytest.mark.parametrize("source, count", [
    ('def f(p):\n    run(["cmd", "/c", p])\n', 1),
    ('def f(p):\n    run(["cmd.exe", "/d", "/s", "/c", f"\\"{p}\\" --x"])\n', 1),
    ('def f(s):\n    run([exe, "-NoProfile", "-Command", s])\n', 1),
    ('def f(n):\n    run(["powershell", "-Command", "Get-Process " + n])\n', 1),
    ('def f(s):\n    run(["sh", "-c", s])\n', 1),
    ('def f(c):\n    os.system(c)\n', 1),
    ('def f(c):\n    subprocess.getoutput("dir " + c)\n', 1),
    ('def f(c):\n    asyncio.create_subprocess_shell(c)\n', 1),
    ('def f(c):\n    run(["/bin/sh", "-c", c])\n', 1),
    ('def f(c):\n    run([find("cmd"), "/c", c])\n', 1),
    ('def f(c):\n    run(["cmd", "/c"] + [c])\n', 1),
    ('def f(c):\n    run(("cmd", "/c", c))\n', 1),
    ('def f(c):\n    run(f\'cmd /d /s /c "{c}"\')\n', 1),
    ('def f(c):\n    run("cmd.exe /S /C \\"" + c + "\\"")\n', 1),
    ('def f(exe, c):\n    run(f\'"{exe}" /e:ON /v:OFF /d /c ""{c}""\')\n', 1),
    ('def f(c):\n    say("run cmd /c yourself")\n    say(f"cmd says {c}")\n', 0),
    ('def f():\n    run([find("powershell"), "-NoProfile", "-Command", "Get-Date"])\n', 0),
    ('def f(c):\n    subprocess.run(c, shell=True)\n', 1),
    ('def f(c):\n    shlex.split(c, posix=sys.platform != "win32")\n', 1),
    ('def f(c):\n    shlex.split(c, posix=False)\n', 1),
    ('def f(c):\n    shlex.split(c, posix=True)\n    shlex.split(c)\n', 0),
    ('def f():\n    run(["cmd", "/c", "ver"])\n', 0),
    ('def f(code):\n    run([sys.executable, "-c", code])\n', 0),
    ('def f(p):\n    run(["git", "-C", p, "status"])\n', 0),
])
def test_the_search_finds_these_shapes(source, count):
    assert len(commands(source)) == count


@pytest.mark.parametrize("command", [r'"C:\Program Files\x\y.exe" --opt', r'"C:\Program Files\x\y.exe" --opt="a b"'])
def test_the_coders_check_reads_only_the_program_from_its_split(tmp_path, monkeypatch, command):
    """What the two marks of verify.py rest on, with Windows' rule for the split."""
    from localm.plugins.coder import own_run, verify

    asked = []

    def stop(_root, _tool, program, _changed=()):
        asked.append(program)
        return "stopped by the test"

    monkeypatch.setattr(own_run, "cannot_start", stop)
    monkeypatch.setattr(verify.sys, "platform", "win32")

    verify.run_verify(verify.FoundCommand(command), tmp_path)

    assert asked == [r"C:\Program Files\x\y.exe"]
    assert verify._missing_program(command, tmp_path) is None
