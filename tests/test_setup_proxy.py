# SPDX-License-Identifier: AGPL-3.0-or-later
"""Setup hands the proxy of the system's settings to the programs it starts, before
LocaLM's own Python is there: scripts/system_proxy.sh and scripts/system_proxy.ps1."""

import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
POSIX = pytest.mark.skipif(sys.platform == "win32", reason="setup.sh runs on macOS and Linux")
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="setup.bat runs on Windows")
CLEAN = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}


def _shell(code, **env):
    ran = subprocess.run([shutil.which("bash"), "-c", "set -euo pipefail\n. ./scripts/system_proxy.sh\n" + code],
                         cwd=ROOT, env={**CLEAN, **env}, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr
    return ran.stdout


SHOW = '\nuse_system_proxy\necho "[${HTTPS_PROXY:-}|${HTTP_PROXY:-}|${NO_PROXY:-}|${LOCALM_SETUP_PROXY:-}]"'


def _answers(text):
    return f"linux_proxies() {{ printf '{text}'; }}\nmac_proxies() {{ linux_proxies; }}\n" + SHOW


@POSIX
def test_the_proxy_of_the_settings_is_handed_on():
    said = _shell(_answers("github.com http://p:1\\npypi.org direct://\\nx.org http://q:2\\n"))
    assert said.splitlines() == ["  Downloading through the proxy of this computer: http://p:1",
                                 "[http://p:1|http://p:1|localhost,127.0.0.1,::1,pypi.org|1]"]


@POSIX
@pytest.mark.parametrize("answer", [
    "", "github.com direct\\n", "github.com http://p:1;touch\\n", "github.com ftp://p:1\\n", "nonsense"])
def test_without_a_usable_proxy_setup_goes_on_as_before(answer):
    assert _shell(_answers(answer)) == "[|||]\n"


@POSIX
@pytest.mark.parametrize("name", ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "http_proxy"])
def test_a_variable_of_the_person_is_left_alone(name):
    said = _shell(_answers("github.com http://p:1\\n") + f'\necho "${name}"', **{name: "http://mine:9"})
    assert "http://p:1" not in said and said.endswith("http://mine:9\n")


@POSIX
@pytest.mark.parametrize("answer, shown", [
    ("http://ann:pw@p:1", "http://p:1"), ("http://ann:p@w@p:1", "http://p:1"), ("http://[::1]:3", "http://[::1]:3"),
    ("socks://s:2", "socks5h://s:2"), ("socks5://s:2", "socks5h://s:2"), ("socks4://s:2", "socks4://s:2")])
def test_what_is_shown_of_a_proxy(answer, shown):
    said = _shell(_answers(f"github.com {answer}\\n")).splitlines()
    assert said[0] == f"  Downloading through the proxy of this computer: {shown}"


@POSIX
def test_the_exceptions_of_the_person_come_first():
    said = _shell(_answers("github.com http://p:1\\npypi.org direct\\n") + '\necho "$no_proxy|$LOCALM_SETUP_DIRECT"',
                  NO_PROXY="intranet.corp", no_proxy="old.corp").splitlines()
    ours = "localhost,127.0.0.1,::1,pypi.org"
    assert said[1:] == [f"[http://p:1|http://p:1|intranet.corp,{ours}|1]", f"old.corp,{ours}|{ours}"]


def _stubs(tmp_path, **programs):
    for name, text in programs.items():
        path = tmp_path / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("#!/bin/bash\n" + text, encoding="utf-8")
        path.chmod(0o755)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    return {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(tmp_path / "tmp")}


@POSIX
def test_a_script_of_a_mac_is_fetched_and_evaluated(tmp_path):
    env = _stubs(tmp_path, uname="echo Darwin", osascript="""
if [ -z "$4" ]; then echo "script http://ann:pw@pac/p.pac"; else echo "github.com http://$(cat "$4"):1"; fi""", curl=f"""
echo "$*" >> {tmp_path}/args; cat > {tmp_path}/input
while [ $# -gt 0 ]; do [ "$1" = -o ] && printf fromscript > "$2"; shift; done""")
    assert "computer: http://fromscript:1" in _shell("use_system_proxy", **env)
    assert (tmp_path / "input").read_text() == 'url = "http://ann:pw@pac/p.pac"\n'
    assert "pw" not in (tmp_path / "args").read_text()
    assert list((tmp_path / "tmp").iterdir()) == []


@POSIX
def test_a_mac_that_hangs_leaves_nothing_behind(tmp_path):
    env = _stubs(tmp_path, osascript="echo $$ > " + str(tmp_path / "pid") + "; exec sleep 50")
    assert _shell('echo "[$(within_limit 1 mac_proxies)]"', **env) == "[]\n"
    assert list((tmp_path / "tmp").iterdir()) == []
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


@POSIX
def test_gjs_and_python_are_asked_for_the_proxy_of_the_desktop(tmp_path):
    env = _stubs(tmp_path, uname="echo Linux", gjs='shift 2; for h in "$@"; do echo "$h http://g:1"; done')
    assert "computer: http://g:1" in _shell("use_system_proxy", **env)


@POSIX
def test_the_value_of_a_variable_is_taken_out_of_an_error():
    said = _shell("echo \"curl: (5) Unsupported proxy syntax in 'http://ann:S#c@h:1' x\" | without_proxy_values",
                  HTTPS_PROXY="http://ann:S#c@h:1")
    assert said == "curl: (5) Unsupported proxy syntax in '...' x\n"


@POSIX
def test_a_system_that_does_not_answer_is_left_behind():
    said = _shell("slow() { sleep 30; echo late; }\nquick() { echo here; }\nbroken() { return 3; }\n"
                  'echo "[$(within_limit 1 slow)][$(within_limit 5 quick)][$(within_limit 5 broken)]"\n'
                  '[ "$SECONDS" -lt 20 ] && echo "in time"')
    assert said == "[][here][]\nin time\n"


@POSIX
@pytest.mark.parametrize("name, variable, says", [
    ("setup.sh", "", "The proxy asks for a name and password."),
    ("setup.sh", "http://ann:pw@p:1", "The proxy did not accept the name and password in the proxy variable."),
    ("setup-gui.sh", "", "The proxy asks for a name and password."),
    ("setup-gui.sh", "http://ann:pw@p:1", "The proxy did not accept the name and password in the proxy variable.")])
def test_a_proxy_that_wants_a_sign_in_is_named(tmp_path, name, variable, says):
    text = (ROOT / name).read_text(encoding="utf-8")
    fetch = re.search(r"^fetch_uv_installer\(\) \{.*?^\}", text, re.M | re.S).group(0)
    code = ("say() { printf '%s\\n' \"$1\"; }\nUV_INSTALLER_VERSION=1\ncurl() { printf 407; echo no >&2; return 56; }\n"
            f"{fetch}\nfetch_uv_installer '{tmp_path}/u.sh' 2>/dev/null || true")
    said = _shell(code, **({"HTTPS_PROXY": variable} if variable else {}))
    assert says in said and "pw" not in said.replace("password", "")


def _powershell(tmp_path, settings, limit="15000", **env):
    text = (ROOT / "scripts" / "system_proxy.ps1").read_text(encoding="utf-8")
    asked = "[Net.WebRequest]::GetSystemWebProxy()"
    assert text.count(asked) == 1 and text.count("15000") == 1
    script = tmp_path / "p.ps1"
    script.write_text(text.replace(asked, settings).replace("15000", limit), encoding="utf-8")
    ran = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                         env={**CLEAN, **env}, capture_output=True, text=True, timeout=60,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert ran.returncode == 0
    return ran.stdout.splitlines()


FIXED = "(New-Object Net.WebProxy('http://p:8080', $true, @('pypi\\.org')))"


@WINDOWS
def test_windows_names_its_proxy_and_the_hosts_left_out(tmp_path):
    ours = "localhost,127.0.0.1,::1,pypi.org"
    assert _powershell(tmp_path, FIXED) == ["HTTPS_PROXY=http://p:8080", "HTTP_PROXY=http://p:8080",
                                            f"LOCALM_SETUP_DIRECT={ours}", f"NO_PROXY={ours}"]


@WINDOWS
@pytest.mark.parametrize("settings, limit, env", [
    ("$null", "15000", {}), (FIXED + "; Start-Sleep 50", "1000", {}), (FIXED, "15000", {"HTTPS_PROXY": "http://mine:9"})])
def test_windows_without_an_answer_or_with_a_variable_says_nothing(tmp_path, settings, limit, env):
    assert _powershell(tmp_path, settings, limit, **env) == []


@pytest.mark.parametrize("name, asks, first", [
    ("setup.bat", "scripts\\system_proxy.ps1", "Invoke-WebRequest"), ("setup-gui.bat", "scripts\\system_proxy.ps1", "Invoke-WebRequest"),
    ("setup.sh", "&& use_system_proxy", 'fetch_uv_installer "'), ("setup-gui.sh", "&& use_system_proxy", "    run_uv_installer\n")])
def test_every_start_asks_before_its_first_download(name, asks, first):
    text = (ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n")
    assert 0 < text.index(asks) < text.index(first)


def _batch(tmp_path, name, part, tail, **env):
    """Run *part* (first words, last words) of the batch file *name* in a folder with an awkward name."""
    folder = tmp_path / "a folder & more"
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    (folder / ".localm-setup-tmp").mkdir(exist_ok=True)
    helper = (ROOT / "scripts" / "system_proxy.ps1").read_text(encoding="utf-8")
    (folder / "scripts" / "system_proxy.ps1").write_text(
        helper.replace("[Net.WebRequest]::GetSystemWebProxy()", FIXED), encoding="utf-8")
    text = (ROOT / name).read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index(part[0])
    part = text[start:text.index(part[1], start)]
    script = folder / "part.bat"
    script.write_bytes(("@echo off\ncd /d \"%~dp0\"\nsetlocal EnableDelayedExpansion\nset \"STMP=.localm-setup-tmp\"\n"
                        "set \"UV_INSTALLER_VERSION=0.0.0\"\nset \"UV_INSTALLER_SHA256=00\"\n" + part + tail + "\n")
                       .replace("\n", "\r\n").encode())
    ran = subprocess.run(f'cmd /d /s /c ""{script}""', env={**CLEAN, **env}, capture_output=True, text=True, timeout=90,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return ran.stdout + ran.stderr


BATCH = pytest.mark.parametrize("name", ["setup.bat", "setup-gui.bat"])


@WINDOWS
@BATCH
@pytest.mark.parametrize("env, expected", [
    ({}, "[http://p:8080][localhost,127.0.0.1,::1,pypi.org]"),
    ({"NO_PROXY": "mine.corp"}, "[http://p:8080][mine.corp,localhost,127.0.0.1,::1,pypi.org]"),
    ({"HTTPS_PROXY": "http://mine:9"}, "[http://mine:9][]")])
def test_the_batch_files_take_the_proxy_over(tmp_path, name, env, expected):
    said = _batch(tmp_path, name, ("rem  The proxy of the Windows settings", "if defined LOCALM_SETUP_PROXY echo"),
                  "echo [!HTTPS_PROXY!][!NO_PROXY!]", **env)
    assert said.strip().replace("!", "") == expected


@pytest.fixture
def refusing_proxy():
    """The port of a proxy that wants a sign-in, and what it was asked."""
    import socket
    import threading
    listener, asked = socket.create_server(("127.0.0.1", 0)), []

    def serve():
        while True:
            try:
                peer, _ = listener.accept()
            except OSError:
                return
            asked.append(peer.recv(4096).decode("latin-1"))
            peer.sendall(b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"x\"\r\n"
                         b"Content-Length: 0\r\nConnection: close\r\n\r\n")
            peer.close()
    threading.Thread(target=serve, daemon=True).start()
    yield listener.getsockname()[1], asked
    listener.close()


@WINDOWS
@BATCH
@pytest.mark.parametrize("value, pair, says", [
    ("http://ann:Se#c/r%3At@127.0.0.1:{}", "ann:Se#c/r:t", "did not accept the name and password"),
    ("CORP\\ann:Sec@127.0.0.1:{}/", None, "did not accept the name and password"),
    ("127.0.0.1:{}", None, "asks for a name and password")])
def test_the_first_download_of_windows_follows_a_proxy_variable(tmp_path, refusing_proxy, name, value, pair, says):
    import base64
    port, asked = refusing_proxy
    said = _batch(tmp_path, name, ("powershell -NoProfile -ExecutionPolicy Bypass -Command \"$ProgressPreference", 'if "%UVRC%"=="62" echo'),
                  "type .localm-setup-tmp\\uv-download-error.txt", HTTPS_PROXY=value.format(port))
    assert asked[0].startswith("CONNECT github.com:443 ") and says in said and "(407)" in said
    assert "Se#c" not in said and "ann" not in said
    if pair:
        assert "Basic " + base64.b64encode(pair.encode()).decode() in asked[-1]


@WINDOWS
@pytest.mark.parametrize("value, left_out, way", [
    ("http://p:1", "", "http://p:1/"), ("http://p:1", "a.corp, .github.com", ""), ("http://p:1", "*", ""),
    ("http://p:1", "hub.com", "http://p:1/"), ("socks5h://p:1", "", ""), ("https://p:1", "", ""),
    ("http://ann:x@p:y", "", "")])
def test_a_variable_windows_cannot_follow_changes_nothing(tmp_path, value, left_out, way):
    script = tmp_path / "use.ps1"
    script.write_text(f"[Net.WebRequest]::DefaultWebProxy = $null\n. '{ROOT / 'scripts' / 'system_proxy.ps1'}' -Use\n"
                      "'[' + [Net.WebRequest]::DefaultWebProxy.Address + ']'\n", encoding="utf-8")
    ran = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                         env={**CLEAN, "HTTPS_PROXY": value, "NO_PROXY": left_out}, capture_output=True, text=True, timeout=60,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (ran.stdout.strip(), ran.stderr) == (f"[{way}]", "")


@pytest.mark.parametrize("name", ["setup.bat", "setup-gui.bat"])
def test_the_value_of_a_proxy_variable_stands_on_no_command_line(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    shown = [line for line in text.splitlines() if re.search(r"[%!](HTTPS?|ALL)_PROXY[%!]", line)]
    assert len(shown) == 1 and shown[0].lstrip().startswith("if defined LOCALM_SETUP_PROXY echo ") and "|" not in shown[0]


@pytest.mark.parametrize("env, expected", [
    ({"LOCALM_SETUP_PROXY": "1", "HTTPS_PROXY": "http://p:1", "HTTP_PROXY": "http://p:1", "NO_PROXY": "localhost,x.org",
      "LOCALM_SETUP_DIRECT": "localhost,x.org"}, {}),
    ({"LOCALM_SETUP_PROXY": "1", "HTTPS_PROXY": "http://p:1", "NO_PROXY": "mine.corp,localhost",
      "LOCALM_SETUP_DIRECT": "localhost"}, {"NO_PROXY": "mine.corp"}),
    ({"HTTPS_PROXY": "http://mine:9", "NO_PROXY": "a"}, {"HTTPS_PROXY": "http://mine:9", "NO_PROXY": "a"})])
def test_localm_gets_only_the_variables_of_the_person_from_the_window(monkeypatch, env, expected):
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("setup_window", ROOT / "installer" / "gui.py")
    window = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "setup_window", window)
    spec.loader.exec_module(window)
    started = []
    monkeypatch.setattr(window.os, "environ", {"LOCALM_SETUP": "1", "UV_SYSTEM_CERTS": "1", "KEPT": "yes", **env})
    monkeypatch.setattr(window.subprocess, "Popen", lambda *_a, **k: started.append(k["env"]))
    window.Wizard._launch(types.SimpleNamespace(root=types.SimpleNamespace(destroy=lambda: None)))
    assert started == [{"KEPT": "yes", **expected}]
