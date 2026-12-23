# SPDX-License-Identifier: AGPL-3.0-or-later
"""A failed build can print very long lines: every pattern that reads a setup
step's output finishes quickly on 200,000 hostile characters. Each case runs in
its own process, so a pattern that never ends fails instead of hanging."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
N = 200_000
LIMIT_S = 5.0


def _fill(unit: str, head: str = "", size: int = N) -> str:
    return (head + unit * (size // len(unit) + 1))[:size]


# name: (script, function or pattern, hostile text)
CASES = {
    "extended length prefix": ("report_issue", "_VERBATIM_RE", _fill("\\")),
    "bare path, spaces": ("report_issue", "_BARE_PATH_RE", _fill("a ", "C:/")),
    "bare path, many starts": ("report_issue", "_BARE_PATH_RE", _fill(" /a/ ")),
    "folder names": ("report_issue", "_BARE_PATH_RE", _fill("a/", "C:/")),
    "quoted path": ("report_issue", "_QUOTED_PATH_RE", _fill("'C:/")),
    "user at server": ("report_issue", "_SCP_RE", _fill("a.", "a@")),
    "named server": ("report_issue", "_NAMED_SERVER_RE", _fill("a.", "tcp connect error: ")),
    "lone server": ("report_issue", "_LONE_SERVER_RE", _fill(" ", "tcp connect error:") + "a b"),
    "server words": ("report_issue", "_WORD_RE", _fill("a.")),
    "address": ("report_issue", "_ADDRESS_RE", _fill("a:", "[")),
    "bare ipv6": ("report_issue", "_IPV6_RUN_RE", _fill("a:")),
    "bare ipv6, known server": ("report_issue", "clean_setup_output", "http://[fd00::1]/ " + _fill("fd00:")),
    "address in a url": ("report_issue", "_URL_RE", _fill("http://a")),
    "file address": ("report_issue", "_FILE_URL_RE", _fill("/", "file:")),
    "wrapped lines": ("report_issue", "_join_wrapped", _fill("   x\n", "error: a\n")),
    "trailing punctuation": ("report_issue", "_short_path", "C:/x" + "." * (5 * N)),
    "many servers": ("report_issue", "clean_setup_output",
                     "".join(f"http://h{i}.corp.example/ " for i in range(8000))),
    "everything at once": ("report_issue", "clean_setup_output", _fill("\\/:'\"@. -a")),
    "terminal codes": ("setup_failure", "_ANSI", _fill("\x1b]")),
    "uv lines": ("setup_failure", "uv_lines", _fill("   x\n", "error: a\n")),
    "build failure": ("setup_failure", "classify", "error: Call to `" + _fill("build")),
    "rename target": ("setup_failure", "_error_path", _fill(" to x", "rename file from ")),
}

CHILD = r'''
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("m", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
target, text = sys.argv[2], sys.stdin.buffer.read().decode("utf-8")
thing = getattr(module, target)
start = time.perf_counter()
if hasattr(thing, "sub"):
    thing.sub("x", text)
elif target == "classify":
    thing(text, 1, "linux")
else:
    thing(text)
print(time.perf_counter() - start)
'''


@pytest.mark.parametrize("name", list(CASES))
def test_a_pattern_finishes_quickly_on_hostile_text(name):
    script, target, text = CASES[name]
    done = subprocess.run([sys.executable, "-c", CHILD, str(ROOT / "scripts" / f"{script}.py"), target],
                          input=text.encode("utf-8"), capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")[-600:]
    assert float(done.stdout) < LIMIT_S


# name: a PowerShell expression building the hostile text in $text
PS_CASES = {
    "extended length prefix": "$text = '\\' * 200000",
    "bare path, spaces": "$text = 'C:/' + ('a ' * 100000)",
    "bare path, many starts": "$text = ' /a/ ' * 40000",
    "quoted path": "$text = \"'C:/\" * 50000",
    "user at server": "$text = 'a@' + ('a.' * 100000)",
    "named server": "$text = 'tcp connect error: ' + ('a.' * 100000)",
    "lone server": "$text = 'tcp connect error:' + (' ' * 200000) + 'a b'",
    "address": "$text = '[' + ('a:' * 100000)",
    "bare ipv6": "$text = 'http://[fd00::1]/ ' + ('a:' * 100000)",
    "wrapped lines": "$text = \"error: a`n\" + (\"   x`n\" * 40000)",
    "many servers": "$text = -join (0..8000 | ForEach-Object { \"http://h$_.corp.example/ \" })",
}


@pytest.mark.parametrize("name", list(PS_CASES))
def test_the_no_python_reporter_finishes_quickly_on_hostile_text(tmp_path, name):
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell")
    source = (ROOT / "scripts" / "report_issue.ps1").read_text(encoding="utf-8")
    start = source.index("function Shorten-SetupOutput")
    function = source[start:source.index("\n}\n", start) + 3]
    script = tmp_path / "run.ps1"
    script.write_text(function + PS_CASES[name] + "\n"
                      "$clock = [System.Diagnostics.Stopwatch]::StartNew()\n"
                      "$null = Shorten-SetupOutput $text 'C:\\nowhere-x'\n"
                      "$clock.Elapsed.TotalSeconds.ToString([Globalization.CultureInfo]::InvariantCulture)\n",
                      encoding="utf-8")
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                          capture_output=True, text=True, errors="replace", timeout=90,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    assert done.returncode == 0 and done.stdout.strip(), done.stderr[-600:]
    assert float(done.stdout.split()[-1]) < 2 * LIMIT_S
