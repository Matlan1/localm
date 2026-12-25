# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which entries of a shell's history start the coder and leave it in privacy mode, in
files the real shells wrote where one is installed; every other byte stays."""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from localm.plugins.coder import privacy
from localm.plugins.coder.privacy import _scrub_history_file, _starts_coder

TASK = "first line of the SECRET\nsecond 'line' SECRET\n\nlast SECRET"
OURS = [
    'localm coder "T"', 'localcoder "T"', './localm.sh coder "T"', 'localm.exe coder "T"',
    'python -m localm coder "T"', 'python3.12 -m localm --debug coder "T"',
    'LOCALM_MODE=privacy localm coder "T"', 'localm --debug coder "T"', '  localm coder "T"',
    'sudo A=1 /opt/localm/localm coder "T"', 'cd x && localm coder "T"', "cd x; localcoder 'T'",
    'echo T | localcoder', '(cd x; localm coder T)', '"/my dir/localm" coder "T"', "localm coder 'open",
    "py -3 -m localm coder T", "python -u -m localm coder T", "sudo -E localm coder T",
    "localcoder>log", "localm coder T # it's", 'localm coder "$(cat <<EOF\nT\nEOF\n)"',
]
OTHERS = [
    "localm gui", "localm run coder", 'git commit -m "localm coder"', 'echo "a; localm coder b"',
    "localcoderlib", "notlocalcoder", "localm coderfoo", "cat localm coder", "pip install localcoder",
    "python -m localmx coder", "python -m http.server coder", "echo don't; ls", "A=localcoder",
    "ls # then: cd x && localm coder", "make # x; localcoder", "echo T > localcoder",
    "cat > r.sh <<EOF\nlocalm coder x\nEOF", "$t = @'\nit's\nlocalcoder\n'@",
]


@pytest.mark.parametrize("command", OURS)
def test_a_command_that_starts_the_coder(command):
    assert _starts_coder(command, "localcoder")


@pytest.mark.parametrize("command", OTHERS)
def test_a_command_that_does_not(command):
    assert not _starts_coder(command, "localcoder")


def test_powershell_spellings_and_lines(tmp_path):
    path = tmp_path / "ConsoleHost_history.txt"
    ours = [r'.\localm.bat coder "T"', r'& "C:\Program Files\localm\localm.exe" coder "a `"T`" b"',
            '$env:LOCALM_MODE="privacy"; localm coder "T"', "localm coder 'a`\nlocalm gui`\n`\nb'"]
    kept = ["Get-ChildItem `\n  -Force", 'git commit -m "localm coder"', r"cd C:\localcoder"]
    lines = [x for pair in zip(ours, [*kept, "exit"], strict=True) for x in pair]
    path.write_bytes("".join(f"{x}\n" for x in lines).replace("\n", "\r\n").encode())
    assert _scrub_history_file(path)
    assert path.read_bytes() == "".join(f"{x}\n" for x in [*kept, "exit"]).replace("\n", "\r\n").encode()


def test_every_other_byte_stays(tmp_path):
    path = tmp_path / ".bash_history"
    rest = b"caf\xe9 \xff\x0c form feed\x85\r\nno end \xe2\x80\xa8 here\r\x1c\nlast without end"
    path.write_bytes(b"localm coder T\n" + rest)
    assert _scrub_history_file(path) and path.read_bytes() == rest


def test_bash_without_times_takes_only_the_lines_of_this_task(tmp_path):
    path = tmp_path / ".bash_history"
    path.write_text(f'ls\nlocalm coder "{TASK}" --mode privacy\npwd\n'
                    'localm coder "another task\nunknown line\nend"\necho "x"\n', encoding="utf-8")
    assert _scrub_history_file(path, TASK)
    assert path.read_text(encoding="utf-8") == 'ls\npwd\nunknown line\nend"\necho "x"\n'


@pytest.mark.parametrize("content, left", [
    ("#1700000000\nlocalm coder T # don't\nrm a\ncd b\n", "rm a\ncd b\n"),
    ("cat > r.sh <<EOF\nlocalm coder x\nEOF\nlocalm coder T\nls\n",
     "cat > r.sh <<EOF\nlocalm coder x\nEOF\nls\n"),
    ("#1700000000\ncat <<'E'\nlocalcoder\nE\n#1700000001\nlocalcoder\n",
     "#1700000000\ncat <<'E'\nlocalcoder\nE\n"),
    ("echo $((1<<n))\nls\nlocalcoder 'x'\nn\n", "echo $((1<<n))\nls\nn\n"),
    ("echo $((a<<b))\nlocalcoder 'x'\npwd\n", "echo $((a<<b))\npwd\n"),
    ("python3 -c 'print(1<<k)'\nlocalm coder 'x'\npwd\n", "python3 -c 'print(1<<k)'\npwd\n"),
    ("cat <<EOF\nls\nlocalcoder 'no end below'\n", "cat <<EOF\nls\n"),
    ("#1700000000\necho $((a<<b))\n#1700000001\nlocalcoder 'x'\n", "#1700000000\necho $((a<<b))\n"),
    ("ls\n: 1:0;x\ndir c:\\\nlocalm coder T\n", "ls\n: 1:0;x\ndir c:\\\n"),
])
def test_nothing_of_another_bash_command_goes(tmp_path, content, left):
    path = tmp_path / ".bash_history"
    path.write_bytes(content.encode())
    assert _scrub_history_file(path) and path.read_bytes().decode() == left


def test_a_shift_in_a_zsh_command_hides_no_coder_behind_it(tmp_path):
    path = tmp_path / ".zsh_history"
    path.write_bytes(b"echo $((a<<b))\\\nlocalcoder 'x'\nls\n")
    assert _scrub_history_file(path) and path.read_bytes() == b"ls\n"


@pytest.mark.parametrize("first, last", [
    ("echo $((a<<b))\n", ""), ("#1700000001\necho 'x\n", "'\n#1700000002\n"), ("localcoder 'x'\n" * 9, "")])
def test_a_long_file_takes_time_by_its_length(tmp_path, first, last):
    import time
    path = tmp_path / ".bash_history"
    rest = "ls -la some/folder/with/a/name\n" * 100_000
    path.write_text(first + rest + last + "localcoder 'x'\n", encoding="utf-8", newline="\n")
    began = time.monotonic()
    assert _scrub_history_file(path)
    assert time.monotonic() - began < 60
    left = path.read_bytes()
    assert b"coder" not in left and left.count(b"ls -la") == 100_000


def test_a_command_whose_end_is_not_known_is_said(tmp_path, capsys):
    path = tmp_path / ".bash_history"
    path.write_bytes(b'localm coder "one\nSECRET of an earlier session"\nls\n')
    assert _scrub_history_file(path, "another task")
    said = capsys.readouterr()
    assert "may still stand" in said.err.replace("\n", " ") and not said.out


def test_a_time_line_ends_a_bash_entry_whose_quote_never_closes(tmp_path):
    path = tmp_path / ".bash_history"
    path.write_text("#1700000001\nlocalm coder 'open\nmore\n#1700000002\nls\npwd\n", encoding="utf-8")
    assert _scrub_history_file(path)
    assert path.read_text(encoding="utf-8") == "#1700000002\nls\npwd\n"


def test_a_shell_that_writes_meanwhile_loses_nothing(tmp_path, monkeypatch):
    from pathlib import Path
    path = tmp_path / ".bash_history"
    path.write_bytes(b"localm coder T\nls\n")
    real, typed = Path.open, []

    def opened(self, mode="r", *args, **kwargs):
        if mode == "r+b" and not typed:
            typed.append(1)
            with open(path, "ab") as f:
                f.write(b"typed meanwhile\n")
        return real(self, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", opened)
    assert _scrub_history_file(path)
    monkeypatch.undo()
    assert path.read_bytes() == b"ls\ntyped meanwhile\n"


@pytest.mark.parametrize("left, task, named", [
    ('lc "fix the login page"', "fix the login page", True),
    ("lc fix\\ the\\ login\\ page", "fix the login page", True),
    ('git commit -m "fix the login"', "fix the login page", False),
    ("lc 'fix'", "fix", True), ("lc fixture", "fix", False),
    ('lc "short\nthe second line"', "short\nthe second line", True),
])
def test_a_task_that_stays_is_said_and_nothing_is_deleted(tmp_path, capsys, left, task, named):
    path = tmp_path / ".bash_history"
    path.write_text(f"ls\n{left}\npwd\n", encoding="utf-8")
    assert not _scrub_history_file(path, task)
    assert path.read_text(encoding="utf-8") == f"ls\n{left}\npwd\n"
    assert ("may still stand" in capsys.readouterr().err.replace("\n", " ")) is named


def test_the_file_of_fish_is_named_and_not_changed(tmp_path, monkeypatch, capsys):
    path = tmp_path / "fish_history"
    text = '- cmd: localm coder "fix the login page"\n  when: 1700000000\n'
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(privacy, "_unparsed_history_paths", lambda: [path, tmp_path / "none"])
    assert privacy.clear_shell_history_traces(task="fix the login page") == 0
    assert "may still stand" in capsys.readouterr().err.replace("\n", " ")
    assert path.read_text(encoding="utf-8") == text


def _shell(name: str) -> str:
    found = shutil.which(name)
    if not found or "system32" in found.lower() and name == "bash":
        pytest.skip(f"no {name} here")
    return found


COMMANDS = ["ls -l", f'localm coder "{TASK}"', "echo 'two\nlines'", "echo käse \\\\",
            "localcoder käse", 'git commit -m "localm coder"', "pwd"]


@pytest.mark.parametrize("name, times", [("bash", False), ("bash", True), ("zsh", False), ("zsh", True)])
def test_files_the_real_shell_wrote(tmp_path, name, times):
    shell = _shell(name)

    def written(commands, path):
        env = {**os.environ, "HISTFILE": path.as_posix(), "LC_ALL": "C.UTF-8"}
        if name == "bash":
            head = "set -o history; HISTCONTROL=; unset HISTTIMEFORMAT\nhistory -c\n"
            head = "HISTTIMEFORMAT='%s '\n" + head.replace("; unset HISTTIMEFORMAT", "") if times else head
            script = head + 'for c in "$@"; do history -s -- "$c"; done\nhistory -w "$HISTFILE"\n'
            argv = [shell, "--norc", "--noprofile", "-c", script, "bash", *commands]
        else:
            script = ("SAVEHIST=100 HISTSIZE=100\n" + ("setopt extended_history\n" if times else "")
                      + 'for c in "$@"; do print -rs -- "$c"; done\nfc -W "$HISTFILE"\n')
            argv = [shell, "-f", "-i", "-c", script, "zsh", *commands]
        subprocess.run(argv, env=env, check=True, timeout=60, stdin=subprocess.DEVNULL)
        return path.read_bytes()

    def without_times(data: bytes) -> bytes:
        import re
        return re.sub(rb"(?m)^: \d+:\d+;|^#\d+$", b"", data)
    path = tmp_path / f".{name}_history"
    before = written(COMMANDS, path)
    assert b"SECRET" in before
    assert _scrub_history_file(path, TASK), before
    after = path.read_bytes()
    kept = [c for c in COMMANDS if "SECRET" not in c and not c.startswith("localcoder")]
    assert without_times(after) == without_times(written(kept, tmp_path / f"{name}-kept_history")), before


@pytest.mark.skipif(os.name != "nt", reason="PowerShell's file is cleaned on Windows")
@pytest.mark.parametrize("name", ["powershell", "pwsh"])
def test_a_file_powershell_wrote(tmp_path, name):
    shell = _shell(name)
    path, script = tmp_path / "ConsoleHost_history.txt", tmp_path / "write.ps1"
    # PowerShell saves no line with the word "secret" in it.
    task = TASK.replace("SECRET", "HIDDEN")
    commands = ["Get-Date", f'localm coder "{task}"', "echo 'two\nlines'", "pwd"]
    script.write_text(
        "Import-Module PSReadLine\n"
        f"Set-PSReadLineOption -HistorySavePath '{path}' -HistorySaveStyle SaveIncrementally\n"
        "$ErrorActionPreference = 'Stop'\n"
        "$type = [Microsoft.PowerShell.PSConsoleReadLine]\n"
        "$one = $type.GetField('_singleton', [Reflection.BindingFlags]'NonPublic,Static').GetValue($null)\n"
        "$type.GetMethod('DelayedOneTimeInitialize', [Reflection.BindingFlags]'NonPublic,Instance').Invoke($one, @())\n"
        + "".join("[Microsoft.PowerShell.PSConsoleReadLine]::AddToHistory(@'\n" + c + "\n'@.Replace(\"`r\", ''))\n"
                  for c in commands), encoding="utf-8-sig")
    done = subprocess.run([shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                          capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert path.is_file(), done.stdout + done.stderr
    before = path.read_bytes()
    assert b"last HIDDEN" in before and _scrub_history_file(path)
    assert path.read_text("utf-8").split() == ["Get-Date", "echo", "'two`", "lines'", "pwd"], before
