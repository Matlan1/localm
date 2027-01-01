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
def test_a_name_and_password_are_not_shown():
    said = _shell(_answers("github.com http://ann:pw@p:1\\n")).splitlines()
    assert said[0] == "  Downloading through the proxy of this computer: http://p:1"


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
    assert _powershell(tmp_path, FIXED) == ["HTTPS_PROXY=http://p:8080", "HTTP_PROXY=http://p:8080",
                                            "NO_PROXY=localhost,127.0.0.1,::1,pypi.org"]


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


@pytest.mark.parametrize("name", ["setup.bat", "setup-gui.bat"])
def test_the_value_of_a_proxy_variable_stands_on_no_command_line(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    shown = [line for line in text.splitlines() if re.search(r"[%!](HTTPS?|ALL)_PROXY[%!]", line)]
    assert len(shown) == 1 and shown[0].lstrip().startswith("if defined LOCALM_SETUP_PROXY echo ") and "|" not in shown[0]


@pytest.mark.parametrize("mark, kept", [("1", False), ("", True)])
def test_the_window_gives_localm_only_the_variables_of_the_person(monkeypatch, mark, kept):
    import importlib.util
    spec = importlib.util.spec_from_file_location("setup_window", ROOT / "installer" / "gui.py")
    window = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "setup_window", window)
    spec.loader.exec_module(window)
    monkeypatch.setenv("LOCALM_SETUP_PROXY", mark)
    assert ("HTTPS_PROXY" not in window._setup_proxy()) is kept
