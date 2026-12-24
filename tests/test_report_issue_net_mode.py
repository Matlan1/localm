# SPDX-License-Identifier: AGPL-3.0-or-later
"""The standalone reporters (scripts/report_issue.py, scripts/report_issue.ps1 and
the curl fallback in report-issue.sh) follow localm's Network access setting: off
sends nothing and says how to turn it on; a setting that cannot be read asks before
anything is sent; ask and allow send as before."""

from __future__ import annotations

import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from tests._bash import bash_env, bash_has, find_bash

from localm import config

_REPO = Path(__file__).resolve().parents[1]
_MOD_PATH = _REPO / "scripts" / "report_issue.py"
_spec = importlib.util.spec_from_file_location("report_issue_net_mode", _MOD_PATH)
ri = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ri)

REFUSAL = config.net_off_refusal("the report was not sent")


def test_the_reporters_copy_the_net_off_remedy():
    assert ri.NET_OFF_REMEDY == config.NET_OFF_REMEDY
    assert ri.NET_OFF_REFUSAL == REFUSAL
    ps1 = (_REPO / "scripts" / "report_issue.ps1").read_text(encoding="utf-8")
    assert f"$netOffRemedy = '{config.NET_OFF_REMEDY}'" in ps1
    assert ("Network access is off (net_mode=off), so the report was not sent. "
            "$netOffRemedy.") in ps1
    sh = (_REPO / "report-issue.sh").read_text(encoding="utf-8")
    assert f'net_off_remedy="{config.NET_OFF_REMEDY}"' in sh
    assert ("Network access is off (net_mode=off), so the report was not sent. "
            "${net_off_remedy}.") in sh


# ------------------- every reporter reads the setting as localm does ------- #

_DEEP = b'{"net_mode": "ask", "x": ' + b"[" * 5000 + b"]" * 5000 + b"}"
CORPUS = {
    "off": {"config.json": b'{"net_mode": "off"}'},
    "ask": {"config.json": b'{"net_mode": "ask"}'},
    "allow": {"config.json": b'{"net_mode": "allow"}'},
    "padded-upper": {"config.json": b'{"net_mode": " OFF "}'},
    "no-key": {"config.json": b'{"mode": "full"}'},
    "unknown-value": {"config.json": b'{"net_mode": "sometimes"}'},
    "null-value": {"config.json": b'{"net_mode": null}'},
    "other-case-key": {"config.json": b'{"NET_MODE": "off"}'},
    "list": {"config.json": b"[]"},
    "scalar": {"config.json": b"5"},
    "empty-file": {"config.json": b""},
    "bom-ask": {"config.json": b'\xef\xbb\xbf{"net_mode": "ask"}'},
    "bom-off": {"config.json": b'\xef\xbb\xbf{"net_mode": "off"}'},
    "bad-utf8": {"config.json": b'{"p": "caf\xe9", "net_mode": "ask"}'},
    "single-quotes": {"config.json": b"{'net_mode': 'ask'}"},
    "bare-key": {"config.json": b'{net_mode: "ask"}'},
    "trailing-comma": {"config.json": b'{"net_mode": "ask",}'},
    "line-comment": {"config.json": b'{"net_mode": "ask" // on\n}'},
    "block-comment": {"config.json": b'{/* x */ "net_mode": "ask"}'},
    "nan": {"config.json": b'{"net_mode": "ask", "x": NaN}'},
    "raw-tab-in-string": {"config.json": b'{"net_mode": "a\tsk"}'},
    "duplicate-key": {"config.json": b'{"net_mode": "ask", "net_mode": "off"}'},
    "deep": {"config.json": _DEEP},
    "deep-700": {"config.json": b'{"net_mode": "ask", "x": ' + b"[" * 700 + b"]" * 700 + b"}"},
    "bak-only-off": {"config.json.bak": b'{"net_mode": "off"}'},
    "bak-only-ask": {"config.json.bak": b'{"net_mode": "ask"}'},
    "corrupt-with-bak": {"config.json": b"{not json", "config.json.bak": b'{"net_mode": "ask"}'},
    "nothing": {},
}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("netmode-corpus")
    dirs = {}
    for name, files in CORPUS.items():
        d = root / name
        d.mkdir()
        for fname, data in files.items():
            (d / fname).write_bytes(data)
        dirs[name] = d
    return dirs


def _localm_reads(d, monkeypatch):
    """What localm decides for data dir *d*: its mode when it can read the
    setting, "unknown" when it cannot (it then turns network access off) or when
    there is no config at all (the reporters ask then)."""
    if not any((d / n).is_file() for n in ("config.json", "config.json.bak")):
        return "unknown"
    monkeypatch.setattr(config, "CONFIG_FILE", d / "config.json")
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    try:
        _cfg, ok = config.load_config_checked()
    except Exception:
        return "unknown"
    return config.network_mode() if ok else "unknown"


def _agrees(got, want):
    return got == want or (got == "unknown" and want in ("ask", "allow"))


def test_the_corpus_covers_what_localm_cannot_read(corpus, monkeypatch):
    seen = {_localm_reads(d, monkeypatch) for d in corpus.values()}
    assert {"off", "ask", "allow", "unknown"} <= seen


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_the_python_reporter_reads_the_setting_as_localm(corpus, monkeypatch, name):
    want = _localm_reads(corpus[name], monkeypatch)
    monkeypatch.setenv("LOCALM_HOME", str(corpus[name]))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    mode, _why = ri.network_mode()
    got = mode or "unknown"
    assert _agrees(got, want), (name, got, want)


_PS_DRIVER = r"""param([string]$Target, [string]$List)
$ast = [System.Management.Automation.Language.Parser]::ParseFile($Target, [ref]$null, [ref]$null)
foreach ($n in @('Expand-Home', 'Get-LocalmHome', 'Test-StrictJson', 'Read-HomeConfig', 'Get-NetMode')) {
  $fn = $ast.FindAll({ param($x) $x -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $x.Name -eq $n }, $true)
  if ($fn.Count -ne 1) { Write-Output "MISSING $n"; exit 1 }
  Invoke-Expression $fn[0].Extent.Text
}
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $List
Remove-Item Env:LOCALM_NET_MODE -ErrorAction SilentlyContinue
foreach ($line in Get-Content -LiteralPath $List) {
  $name, $dir = $line -split "`t", 2
  $env:LOCALM_HOME = $dir
  $r = Get-NetMode
  Write-Output "$name`t$($r[0])"
}
"""


@pytest.fixture(scope="module")
def powershell_reads(corpus, tmp_path_factory):
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        pytest.skip("no PowerShell interpreter on PATH")
    work = tmp_path_factory.mktemp("ps-netmode")
    (work / "drive.ps1").write_text(_PS_DRIVER, encoding="utf-8")
    listing = work / "dirs.txt"
    listing.write_text("".join(f"{n}\t{d}\n" for n, d in corpus.items()), encoding="utf-8")
    proc = subprocess.run(
        [pwsh, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
         str(work / "drive.ps1"), "-Target", str(_REPO / "scripts" / "report_issue.ps1"),
         "-List", str(listing)],
        capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return dict(line.split("\t", 1) for line in proc.stdout.splitlines() if "\t" in line)


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_the_powershell_reporter_reads_the_setting_as_localm(corpus, powershell_reads,
                                                              monkeypatch, name):
    want = _localm_reads(corpus[name], monkeypatch)
    got = powershell_reads.get(name)
    assert _agrees(got, want), (name, got, want)


@pytest.fixture(scope="module")
def bash_reads(corpus, tmp_path_factory):
    bash = find_bash()
    if not bash or not bash_has("perl"):
        pytest.skip("needs bash with perl (on Windows, Git for Windows' bash)")
    text = (_REPO / "report-issue.sh").read_text(encoding="utf-8")
    home_start = text.index("ri_home_cfg() {")
    home_cfg = text[home_start:text.index("\n}\n", home_start) + 3]
    start = text.index("ri_cfg_string() {")
    mode_start = text.index("ri_net_mode() {")
    func = home_cfg + text[start:text.index("\n}\n", mode_start) + 3]
    work = tmp_path_factory.mktemp("sh-netmode")
    lines = ["unset LOCALM_NET_MODE", func]
    for name, d in corpus.items():
        p = d.as_posix()
        lines.append(
            f"LOCALM_HOME=\"$(cygpath -u '{p}' 2>/dev/null || printf %s '{p}')\"; "
            f"export LOCALM_HOME; printf '%s\\t%s\\n' '{name}' \"$(ri_net_mode | cut -f1)\"")
    (work / "drive.sh").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run([bash, (work / "drive.sh").as_posix()], cwd=work,
                          capture_output=True, text=True, timeout=300, env=bash_env())
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return dict(line.split("\t", 1) for line in proc.stdout.splitlines() if "\t" in line)


@pytest.mark.parametrize("name", sorted(CORPUS))
def test_the_bash_fallback_reads_the_setting_as_localm(corpus, bash_reads, monkeypatch,
                                                        name):
    want = _localm_reads(corpus[name], monkeypatch)
    got = bash_reads.get(name)
    assert _agrees(got, want), (name, got, want)


# ----------------------------- the Python reporter ------------------------ #

@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "data"
    h.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(ri, "REPO_ROOT", tmp_path)
    return h


@pytest.mark.parametrize("text, mode", [
    ('{"net_mode": "off"}', "off"),
    ('\ufeff{"net_mode": "off"}', "off"),
    ('{"net_mode": " OFF "}', "off"),
    ('{"net_mode": "allow"}', "allow"),
    ('{"net_mode": "ask"}', "ask"),
    ('{}', "ask"),
    ('{"net_mode": "sometimes"}', "ask"),
    ("[]", "ask"),
])
def test_the_setting_is_read_from_config_json(home, text, mode):
    (home / "config.json").write_text(text, encoding="utf-8")
    assert ri.network_mode() == (mode, "")


@pytest.mark.parametrize("text, why", [
    (None, "does not exist"),
    ("{not json", "could not be read (JSONDecodeError)"),
])
def test_a_missing_or_unreadable_setting_is_unknown(home, text, why):
    if text is not None:
        (home / "config.json").write_text(text, encoding="utf-8")
    mode, reason = ri.network_mode()
    assert mode is None
    assert why in reason


def test_the_environment_wins_over_config_json(home, monkeypatch):
    (home / "config.json").write_text('{"net_mode": "allow"}', encoding="utf-8")
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    assert ri.network_mode() == ("off", "")


def test_the_data_dir_comes_from_localm_home_cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(ri, "REPO_ROOT", tmp_path)
    data = tmp_path / "elsewhere"
    data.mkdir()
    (data / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    (tmp_path / "localm-home.cfg").write_text(f"\n{data}\n", encoding="utf-8")
    _with_home_cfg_reader(tmp_path)
    (tmp_path / "home").mkdir()
    assert ri.network_mode()[0] is None
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    assert ri.network_mode() == ("off", "")
    (tmp_path / "localm-home.cfg").unlink()
    (tmp_path / "home" / "config.json").write_text('{"net_mode": "allow"}',
                                                   encoding="utf-8")
    assert ri.network_mode() == ("allow", "")


def _with_home_cfg_reader(clone):
    (clone / "localm").mkdir()
    shutil.copy(_REPO / "localm" / "_home_cfg.py", clone / "localm" / "_home_cfg.py")


def test_a_relative_localm_home_cfg_line_is_relative_to_the_clone(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    clone = tmp_path / "clone"
    monkeypatch.setattr(ri, "REPO_ROOT", clone)
    monkeypatch.chdir(tmp_path)
    (clone / "data").mkdir(parents=True)
    (clone / "pyproject.toml").write_text("", encoding="utf-8")
    (clone / "localm-home.cfg").write_text("data\n", encoding="utf-8")
    _with_home_cfg_reader(clone)
    (clone / "data" / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    assert ri.localm_home() == clone / "data"
    assert ri.network_mode() == ("off", "")


def test_a_cfg_whose_reader_cannot_be_loaded_is_an_unknown_setting(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCALM_HOME", raising=False)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(ri, "REPO_ROOT", tmp_path)
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    (tmp_path / "localm-home.cfg").write_text("data\n", encoding="utf-8")
    mode, why = ri.network_mode()
    assert mode is None
    assert "_home_cfg.py could not be loaded" in why


def _tty(monkeypatch, interactive, answers=()):
    monkeypatch.setattr(ri, "stdin_is_interactive", lambda: interactive)
    asked = []
    pending = list(answers)

    def _input(prompt=""):
        asked.append(prompt)
        return pending.pop(0) if pending else ""
    monkeypatch.setattr("builtins.input", _input)
    return asked


def _sends(monkeypatch):
    sent = []
    monkeypatch.setattr(ri, "read_proxy", lambda: ("https://proxy.invalid/r", None))
    monkeypatch.setattr(ri, "post_report",
                        lambda *a, **k: sent.append(a) or {"url": "https://x/1"})
    return sent


def test_off_sends_nothing_and_says_how_to_turn_it_on(home, monkeypatch, capsys):
    (home / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    asked = _tty(monkeypatch, True)
    sent = _sends(monkeypatch)
    rc = ri.main(["--yes", "--summary", "x", "--detail", "d"])
    out = capsys.readouterr().out
    assert sent == []
    assert rc == 1
    assert REFUSAL in out
    assert "--send-anyway" in out
    assert asked == []
    assert list((ri.REPO_ROOT / "home" / "bug-reports").glob("bug-*.md"))


@pytest.mark.parametrize("answer, sends", [("y", True), ("yes", True), ("", False),
                                           ("n", False)])
def test_off_at_a_terminal_asks_to_send_anyway_and_defaults_to_no(
        home, monkeypatch, capsys, answer, sends):
    (home / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    asked = _tty(monkeypatch, True, [answer])
    sent = _sends(monkeypatch)
    rc = ri.main(["--summary", "x", "--detail", "d"])
    out = capsys.readouterr().out
    assert len(sent) == (1 if sends else 0)
    assert rc == 0
    assert REFUSAL in out
    assert ri.SEND_ANYWAY_EFFECT in out
    assert asked == ["  Send this one report anyway? [y/N]: "]
    assert json.loads((home / "config.json").read_text(encoding="utf-8")) == {
        "net_mode": "off"}


def test_off_with_send_anyway_sends_once_without_asking(home, monkeypatch, capsys):
    (home / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    asked = _tty(monkeypatch, False)
    sent = _sends(monkeypatch)
    rc = ri.main(["--send-anyway", "--summary", "x"])
    out = capsys.readouterr().out
    assert len(sent) == 1
    assert rc == 0
    assert asked == []
    assert "Sent to the maintainer" in out
    assert (home / "config.json").read_text(encoding="utf-8") == '{"net_mode": "off"}'


def test_send_saved_with_network_off_exits_net_off_unless_send_anyway(
        home, monkeypatch, tmp_path):
    (home / "config.json").write_text('{"net_mode": "off"}', encoding="utf-8")
    sent = _sends(monkeypatch)
    saved = tmp_path / "bug-1.md"
    saved.write_text("# localm bug report: x\n", encoding="utf-8")
    assert ri.main(["--send-saved", str(saved)]) == ri.NET_OFF_EXIT
    assert sent == []
    assert ri.main(["--send-saved", str(saved), "--send-anyway"]) == 0
    assert len(sent) == 1


@pytest.mark.parametrize("mode", ["ask", "allow"])
def test_ask_and_allow_send_as_before(home, monkeypatch, capsys, mode):
    (home / "config.json").write_text(json.dumps({"net_mode": mode}), encoding="utf-8")
    _tty(monkeypatch, False)
    sent = _sends(monkeypatch)
    assert ri.main(["--yes", "--summary", "x"]) == 0
    assert len(sent) == 1
    assert "Sent to the maintainer" in capsys.readouterr().out


def test_an_unreadable_setting_with_no_one_to_ask_sends_nothing(home, monkeypatch, capsys):
    (home / "config.json").write_text("{not json", encoding="utf-8")
    _tty(monkeypatch, False)
    sent = _sends(monkeypatch)
    rc = ri.main(["--yes", "--summary", "x"])
    out = capsys.readouterr().out
    assert sent == []
    assert rc == 1
    assert "could not be read (JSONDecodeError)" in out
    assert "nothing was sent" in out


@pytest.mark.parametrize("answer, sends", [("y", True), ("yes", True), ("", False),
                                           ("n", False)])
def test_an_unreadable_setting_asks_once_and_defaults_to_no(home, monkeypatch, capsys,
                                                             answer, sends):
    (home / "config.json").write_text("{not json", encoding="utf-8")
    asked = _tty(monkeypatch, True, ["x", "", answer])
    sent = _sends(monkeypatch)
    rc = ri.main(["--yes"])
    out = capsys.readouterr().out
    assert len(sent) == (1 if sends else 0)
    assert rc == 0
    assert "Network access setting could not be read" in out
    assert [a for a in asked if "anyway" in a] == ["  Send it anyway? [y/N]: "]
    assert PUBLIC in out
    assert not [a for a in asked if "Type y to send" in a]


# ------------------------ the PowerShell and bash reporters ---------------- #

class _Recorder(http.server.BaseHTTPRequestHandler):
    hits: list = []

    def do_POST(self):
        n = int(self.headers.get("content-length") or 0)
        self.rfile.read(n)
        type(self).hits.append(self.path)
        body = b'{"url": "https://example.invalid/1"}'
        self.send_response(201)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def recorder():
    _Recorder.hits = []
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/report", _Recorder.hits
    finally:
        srv.shutdown()
        srv.server_close()


def _clean_env(tmp_path, url, data):
    env = {k: v for k, v in os.environ.items()
           if k not in ("LOCALM_NET_MODE", "LOCALM_BUGREPORT_TOKEN")}
    env.update(LOCALM_BUGREPORT_URL=url, LOCALM_HOME=str(data))
    return env


def _ps1_case(tmp_path, recorder, config_text, *args, answers=None):
    """Run report_issue.ps1. With *answers* it takes them from the pipe as if they were
    typed at a terminal."""
    pwsh = shutil.which("pwsh") or shutil.which("powershell")
    if not pwsh:
        pytest.skip("no PowerShell interpreter on PATH")
    url, hits = recorder
    (tmp_path / "scripts").mkdir(exist_ok=True)
    script = tmp_path / "scripts" / "report_issue.ps1"
    shutil.copy(_REPO / "scripts" / "report_issue.ps1", script)
    if answers is not None:
        raw = script.read_bytes()
        gate = b"$interactive = -not [Console]::IsInputRedirected"
        assert raw.count(gate) == 1
        script.write_bytes(raw.replace(gate, b"$interactive = $true"))
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    if config_text is not None:
        (data / "config.json").write_text(config_text, encoding="utf-8")
    proc = subprocess.run(
        [pwsh, "-NoProfile", *([] if answers else ["-NonInteractive"]), "-ExecutionPolicy",
         "Bypass", "-File", str(script), "--summary", "x", *args],
        **({"input": "".join(a + "\n" for a in answers)} if answers
           else {"stdin": subprocess.DEVNULL}), capture_output=True, text=True, timeout=180,
        env=_clean_env(tmp_path, url, data))
    return proc.returncode, " ".join((proc.stdout + proc.stderr).split()), hits


def test_powershell_off_sends_nothing(tmp_path, recorder):
    rc, out, hits = _ps1_case(tmp_path, recorder, '{"net_mode": "off"}', "--yes")
    assert hits == []
    assert rc == 1, out
    assert REFUSAL in out
    assert "--send-anyway" in out


def test_powershell_off_with_send_anyway_sends_once(tmp_path, recorder):
    rc, out, hits = _ps1_case(tmp_path, recorder, '{"net_mode": "off"}', "--send-anyway")
    assert hits == ["/report"], out
    assert rc == 0, out
    assert "Sent to the maintainer" in out
    assert (tmp_path / "data" / "config.json").read_text(encoding="utf-8") == (
        '{"net_mode": "off"}')


@pytest.mark.parametrize("config_text", [None, "{not json"])
def test_powershell_unreadable_setting_with_no_one_to_ask_sends_nothing(
        tmp_path, recorder, config_text):
    rc, out, hits = _ps1_case(tmp_path, recorder, config_text, "--yes")
    assert hits == []
    assert rc == 1, out
    assert "Network access setting could not be read" in out
    assert "nothing was sent" in out


@pytest.mark.parametrize("mode", ["ask", "allow"])
def test_powershell_ask_and_allow_send(tmp_path, recorder, mode):
    rc, out, hits = _ps1_case(tmp_path, recorder, json.dumps({"net_mode": mode}), "--yes")
    assert hits == ["/report"], out
    assert rc == 0, out
    assert "Sent to the maintainer" in out


def _sh_case(tmp_path, config_text, answers, *args):
    """Run report-issue.sh's curl fallback (its terminal check dropped) with a fake
    curl that records a call, typing *answers*, passing *args*."""
    bash = find_bash()
    if not bash or not bash_has("perl"):
        pytest.skip("needs bash with perl (on Windows, Git for Windows' bash)")
    text = (_REPO / "report-issue.sh").read_text(encoding="utf-8")
    fallback = text[text.index("# --- No Python at all"):]
    assert fallback.count("if [ ! -t 0 ]; then") == 1
    fallback = fallback.replace("if [ ! -t 0 ]; then", "if false; then")
    work = tmp_path / "clone"
    fake = work / "bin"
    fake.mkdir(parents=True)
    (work / "fallback.sh").write_text(fallback, encoding="utf-8", newline="\n")
    sink = work / "curl_called"
    (fake / "curl").write_text('#!/bin/sh\ntouch "' + sink.as_posix() + '"\necho 201\n',
                               encoding="utf-8", newline="\n")
    (fake / "curl").chmod(0o755)
    data = tmp_path / "data"
    data.mkdir()
    if config_text is not None:
        (data / "config.json").write_text(config_text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "LOCALM_NET_MODE"}
    env["LOCALM_BUGREPORT_URL"] = "http://127.0.0.1:9/report"
    proc = subprocess.run(
        [bash, "-c",
         'p="$(cygpath -u "$1" 2>/dev/null || printf %s "$1")"; '
         'export LOCALM_HOME="$(cygpath -u "$3" 2>/dev/null || printf %s "$3")"; '
         'PATH="$p:$PATH"; w="$2"; shift 3; cd "$w" && bash fallback.sh "$@"',
         "_", fake.as_posix(), work.as_posix(), data.as_posix(), *args],
        input="".join(a + "\n" for a in answers), capture_output=True, text=True,
        timeout=120, env=bash_env(env))
    return proc.returncode, " ".join((proc.stdout + proc.stderr).split()), sink.exists()


@pytest.mark.parametrize("answer, sends", [("y", True), ("", False), ("n", False)])
def test_bash_fallback_off_asks_to_send_anyway_and_defaults_to_no(tmp_path, answer,
                                                                   sends):
    rc, out, sent = _sh_case(tmp_path, '{"net_mode": "off"}', ["x", answer])
    assert sent is sends, out
    assert rc == 0, out
    assert REFUSAL in out
    assert f"{PUBLIC} Send this one report anyway? [y/N]" in out
    assert "Type y to send" not in out


def test_bash_fallback_off_with_send_anyway_sends_without_asking(tmp_path):
    rc, out, sent = _sh_case(tmp_path, '{"net_mode": "off"}', ["x"], "--send-anyway")
    assert sent, out
    assert rc == 0, out
    assert "Send this one report anyway?" not in out
    assert "Type y to send" not in out


@pytest.mark.parametrize("answer, sends", [("y", True), ("", False), ("n", False)])
def test_bash_fallback_unreadable_setting_asks_and_defaults_to_no(tmp_path, answer, sends):
    rc, out, sent = _sh_case(tmp_path, "{not json", ["x", answer])
    assert sent is sends, out
    assert "Network access setting could not be read" in out
    assert f"{PUBLIC} Send it anyway? [y/N]" in out
    assert "Type y to send" not in out


@pytest.mark.parametrize("mode", ["ask", "allow"])
def test_bash_fallback_ask_and_allow_send_after_the_usual_confirm(tmp_path, mode):
    rc, out, sent = _sh_case(tmp_path, json.dumps({"net_mode": mode}), ["x", "y"])
    assert sent, out
    assert rc == 0, out
    assert QUESTION in out
    assert "Sent to the maintainer" in out


# ------------------------ only a yes sends --------------------------------- #

PUBLIC = "It will be public: anyone can read it on GitHub."
QUESTION = ("Send this report so the problem can be fixed? " + PUBLIC
            + " Type y to send, or press Enter to only save it. [y/N]")
_ANSWERS = [("y", True), ("Y", True), ("yes", True), (" y ", True),
            ("", False), ("n", False), (" n", False), ("cancel", False), ("quit", False),
            ("yes please", False), ("ja", False)]


@pytest.mark.parametrize("answer, sends", _ANSWERS)
def test_only_a_yes_sends(home, monkeypatch, capsys, answer, sends):
    (home / "config.json").write_text('{"net_mode": "ask"}', encoding="utf-8")
    asked = _tty(monkeypatch, True, ["x", "", answer])
    sent = _sends(monkeypatch)
    assert ri.main([]) == 0
    out = capsys.readouterr().out
    assert len(sent) == (1 if sends else 0)
    said = " ".join((out[:out.index(PUBLIC)] + PUBLIC).split()) + " " + asked[-1].strip()
    assert said.rstrip(":").endswith(QUESTION)
    assert ("Not sent. Saved at" in out) is not sends


@pytest.mark.parametrize("answer, sends", _ANSWERS)
def test_only_a_yes_sends_from_the_bash_fallback(tmp_path, answer, sends):
    rc, out, sent = _sh_case(tmp_path, '{"net_mode": "ask"}', ["it broke", answer])
    assert sent is sends, out
    assert rc == 0, out
    assert QUESTION in out
    saved = list((tmp_path / "clone" / "home" / "bug-reports").glob("bug-*.md"))
    assert len(saved) == (0 if sends else 1), out
    if saved:
        assert "it broke" in saved[0].read_text(encoding="utf-8")
        assert "Not sent. Saved at" in out and saved[0].name in out


@pytest.mark.parametrize("answer, sends", [("y", True), ("", False)])
@pytest.mark.parametrize("argv", [[], ["--yes"]])
def test_a_new_install_without_settings_is_asked_the_usual_question(home, monkeypatch, capsys,
                                                                    argv, answer, sends):
    """Setup failed before localm wrote its config.json."""
    asked = _tty(monkeypatch, True, ["x", "", answer])
    sent = _sends(monkeypatch)
    assert ri.main(argv) == 0
    out = capsys.readouterr().out
    assert len(sent) == (1 if sends else 0)
    assert PUBLIC in out and asked[-1].startswith("  Type y to send")
    assert "could not be read" not in out


@pytest.mark.parametrize("answer, sends", [("y", True), ("", False)])
def test_the_other_reporters_ask_the_usual_question_without_settings(tmp_path, recorder,
                                                                     answer, sends):
    _rc, out, hits = _ps1_case(tmp_path, recorder, None, "--detail", "d", "--yes",
                               answers=[answer])
    assert hits == (["/report"] if sends else []), out
    assert "so the problem can be fixed? " + PUBLIC in out and "could not be read" not in out
    (tmp_path / "sh").mkdir()
    _rc, out, sent = _sh_case(tmp_path / "sh", None, ["it broke", answer])
    assert sent is sends, out
    assert QUESTION in out and "could not be read" not in out


def test_powershell_keeps_its_question_for_a_damaged_setting(tmp_path, recorder):
    _rc, out, hits = _ps1_case(tmp_path, recorder, "{not json", "--detail", "d", answers=[""])
    assert hits == [] and "Network access setting could not be read" in out
    assert PUBLIC in out and "so the problem can be fixed?" not in out


def test_the_bash_fallback_says_when_it_could_not_save(tmp_path):
    (tmp_path / "clone").mkdir()
    (tmp_path / "clone" / "home").write_text("a file, not a folder", encoding="utf-8")
    rc, out, sent = _sh_case(tmp_path, '{"net_mode": "ask"}', ["it broke", ""])
    assert not sent and rc == 0, out
    assert "the report could not be saved" in out and "Saved at" not in out


@pytest.mark.parametrize("answer, sends", _ANSWERS)
def test_only_a_yes_sends_from_powershell(tmp_path, recorder, answer, sends):
    rc, out, hits = _ps1_case(tmp_path, recorder, '{"net_mode": "ask"}', "--detail", "d",
                              answers=[answer])
    assert hits == (["/report"] if sends else []), out
    assert rc == 0, out
    # PowerShell prints the prompt of Read-Host only at a real terminal.
    said, typed = QUESTION.split(" Type y ")
    assert said in out
    assert f"Read-Host '  Type y {typed}'" in (
        _REPO / "scripts" / "report_issue.ps1").read_text(encoding="utf-8")
    assert ("Not sent. Saved at" in out) is not sends


def test_every_place_that_can_send_says_it_is_public_and_defaults_to_no():
    for name in ("scripts/report_issue.py", "scripts/report_issue.ps1", "report-issue.sh"):
        text = (_REPO / name).read_text(encoding="utf-8")
        assert text.count(PUBLIC) == 1, name
        uses = text.count("{PUBLIC}") + text.count("$becomesPublic\"") + text.count("${public}")
        assert uses == 3, f"{name}: every question says it"
        assert "[Y/n]" not in text, name
        assert text.count("[y/N]") == 3, name
    window = " ".join((_REPO / "installer" / "gui.py").read_text(encoding="utf-8").split())
    assert ('"Send this report so the problem can be fixed? It will be public: " '
            '"anyone can read it on GitHub.", False, ("Send", "Only save")') in window
