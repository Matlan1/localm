# SPDX-License-Identifier: AGPL-3.0-or-later
"""The problem report after a failed setup step: what it holds, what is removed
from it, and that the window's "yes, send it" sends on a new install."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path, monkeypatch):
    spec_ = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec_)
    monkeypatch.setitem(sys.modules, name, module)
    spec_.loader.exec_module(module)
    return module


@pytest.fixture
def reporter(monkeypatch):
    return _load("report_issue_setup_failure", ROOT / "scripts" / "report_issue.py", monkeypatch)


def test_nothing_private_is_left_in_what_a_step_printed(reporter, monkeypatch, tmp_path):
    monkeypatch.setenv("UV_INDEX_URL", "https://packages.corp.example/tok3n-in-path/simple")
    text = ("error: Failed to install\n"
            "  cause: failed to remove file `D:\\ClientName\\My Project\\lib\\x.pyd`: Access is denied.\n"
            "  cause: Failed to fetch: https://packages.corp.example/tok3n-in-path/simple/torch/\n"
            "  cause: https://user:p@ss@mirror.internal/secret-path/pkg.whl\n"
            "  cause: https://files.pythonhosted.org/packages/aa/pkg.whl?token=abc123456789\n"
            "  cause: permission denied at path \"/srv/customer-x/venv/lib\"\n"
            f"  cause: in {reporter.REPO_ROOT / '.venv' / 'Lib'}\n"
            "error: failed to remove file `C:\\Users\\Wrapped\n         Surname\\x.pyd`: denied\n"
            "OSError: 'D:\\\\Repr Client\\\\repr folder\\\\x.txt'\n"
            "  D:\\Anna's Files\\apostrophe folder\\y.txt\n"
            "  cause: file://fileserver1/share/unc-folder/wheels\n"
            "  cause: \\\\?\\D:\\verbatim folder\\z.txt\n"
            "  link /LIBPATH:D:\\flag-folder\\lib\n"
            "  at \\\\fileserver2\\users$\\jsmith\\cache\n")
    cleaned = reporter.clean_setup_output(text)
    for private in ("ClientName", "My Project", "tok3n-in-path", "secret-path", "p@ss", "customer-x",
                    "abc123456789", str(reporter.REPO_ROOT), "Wrapped", "Surname", "Repr Client",
                    "repr folder", "Anna", "apostrophe folder", "fileserver1", "unc-folder",
                    "verbatim folder", "flag-folder", "fileserver2", "jsmith"):
        assert private not in cleaned, (private, cleaned)
    assert "x.pyd" in cleaned
    assert "https://files.pythonhosted.org/packages/aa/pkg.whl" in cleaned
    assert "<localm>" in cleaned


def test_a_file_address_without_spaces_gets_no_extra_quotes(reporter):
    said = reporter.clean_setup_output("x `localm @ file:///D:/Work/clone` y")
    assert said == "x `localm @ <folder>/clone` y"


def test_what_setup_passed_as_detail_is_cleaned_too(reporter, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("UV_INDEX_URL", "https://packages.corp.example/tok3n-in-path/simple")
    log = tmp_path / ".localm-setup-failure.log"
    log.write_text("=== setup step: x\n", encoding="utf-8")
    digest = reporter._load_log_digest()
    monkeypatch.setattr(reporter, "_load_log_digest", lambda: digest)
    monkeypatch.setattr(reporter, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(reporter, "SETUP_FAILURE_LOG", log)
    detail = ("Installing LocaLM: https://packages.corp.example/tok3n-in-path/simple/torch/ "
              "Setup may not write to D:\\Clients\\Acme Corp\\venv.")
    assert reporter.main(["--summary", "s", "--detail", detail, "--save-only"]) == 0
    shown = capsys.readouterr().out
    assert "Installing LocaLM" in shown
    assert "tok3n-in-path" not in shown and "Acme" not in shown
    saved = list((tmp_path / "home" / "bug-reports").glob("bug-*.md"))
    assert len(saved) == 1
    assert "Acme" not in saved[0].read_text(encoding="utf-8")


def test_the_no_python_reporter_cleans_the_same_paths(tmp_path):
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell")
    source = (ROOT / "scripts" / "report_issue.ps1").read_text(encoding="utf-8")
    start = source.index("function Shorten-SetupOutput")
    function = source[start:source.index("\n}\n", start) + 3]
    planted = tmp_path / "planted.txt"
    planted.write_text("error: remove `C:\\Users\\Wrapped\n         Surname\\x.pyd`\n"
                       "  cause: failed `D:\\Clients\\Second\n      Third Part\n      Builds\\x\\y.txt`\n"
                       "  'D:\\\\Repr Client\\\\repr folder\\\\x.txt'\n"
                       "  D:\\Anna's Files\\apostrophe folder\\y.txt\n"
                       "  file://fileserver1/share/unc-folder/wheels\n"
                       "  \\\\?\\D:\\verbatim folder\\z.txt\n"
                       "  `\\\\fileserver2\\users$\\jsmith\\cache`\n", encoding="utf-8")
    script = tmp_path / "run.ps1"
    script.write_text(function + "Shorten-SetupOutput (Get-Content -Raw -LiteralPath $args[0]) 'C:\\nowhere-x'\n",
                      encoding="utf-8")
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                           str(planted)], capture_output=True, text=True, errors="replace", timeout=120,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    assert "x.pyd" in done.stdout and "cache" in done.stdout, done.stderr
    for private in ("Wrapped", "Surname", "Repr Client", "repr folder", "Anna", "apostrophe folder",
                    "fileserver1", "unc-folder", "verbatim folder", "fileserver2", "jsmith", "Second",
                    "Third", "Builds"):
        assert private not in done.stdout, (private, done.stdout)


# One table of printed lines: what each must no longer hold, and what it must keep.
# Both reporters are run over every row.
TABLE = json.loads((ROOT / "tests" / "fixtures" / "setup_report_cases.json").read_text(encoding="utf-8"))


def _assert_row(name: str, said: str) -> None:
    for private in TABLE["private"]:
        assert private not in said.lower(), (name, private, said)
    for kept in TABLE["cases"][name]["kept"]:
        assert kept in said, (name, kept, said)


@pytest.mark.parametrize("name", list(TABLE["cases"]))
def test_a_reported_line_holds_nothing_private(reporter, monkeypatch, name):
    for key, value in TABLE["settings"].items():
        monkeypatch.setenv(key, value)
    _assert_row(name, reporter.clean_setup_output(TABLE["cases"][name]["text"]))


@pytest.fixture(scope="module")
def no_python_said(tmp_path_factory):
    """Every row of the table through the PowerShell reporter, in one process."""
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell")
    folder = tmp_path_factory.mktemp("ps")
    source = (ROOT / "scripts" / "report_issue.ps1").read_text(encoding="utf-8")
    start = source.index("function Shorten-SetupOutput")
    function = source[start:source.index("\n}\n", start) + 3]
    script = folder / "run.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n" + function + "$table = Get-Content -Raw -Encoding UTF8 -LiteralPath $args[0] | ConvertFrom-Json\n"
        "$said = @{}\n"
        "foreach ($row in $table.cases.PSObject.Properties) {\n"
        "  $said[$row.Name] = [string](Shorten-SetupOutput $row.Value.text 'C:\\nowhere-x')\n"
        "}\n"
        "[IO.File]::WriteAllText($args[1], (ConvertTo-Json $said), (New-Object Text.UTF8Encoding $false))\n",
        encoding="utf-8")
    out = folder / "said.json"
    done = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
         str(ROOT / "tests" / "fixtures" / "setup_report_cases.json"), str(out)],
        capture_output=True, text=True, errors="replace", timeout=120, env={**os.environ, **TABLE["settings"]},
        creationflags=subprocess.CREATE_NO_WINDOW)
    assert out.is_file(), (done.stdout, done.stderr)
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(TABLE["cases"]))
def test_the_no_python_reporter_holds_nothing_private(no_python_said, name):
    _assert_row(name, no_python_said[name])


def test_a_server_named_only_in_the_record_is_hidden_in_the_detail(reporter):
    record = "  cause: Failed to fetch: https://intranet.acme-corp.example/simple/x/"
    said = reporter.clean_setup_output("Setup cannot find Intranet.acme-corp.example. proxy ok", record)
    assert said == "Setup cannot find <other server>. proxy ok"


def test_the_no_python_reporter_cleans_the_title_too(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "report_issue.ps1", tmp_path / "scripts")
    (tmp_path / ".localm-setup-failure.log").write_text(
        "=== setup step: x\n  cause: https://nexus.acme-corp.example/simple/ refused\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setenv("LOCALM_BUGREPORT_URL", "http://127.0.0.1:9/report")
    done = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(tmp_path / "scripts" / "report_issue.ps1"), "--summary", "cannot reach nexus.acme-corp.example"],
        capture_output=True, text=True, errors="replace", timeout=120, stdin=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW)
    assert "# localm bug report: cannot reach <other server>" in done.stdout, (done.stdout, done.stderr)
    assert "acme" not in done.stdout.lower()


@pytest.mark.parametrize("age, attached", [(-3600, False), (3600, True)])
def test_a_log_is_attached_only_when_newer_than_the_failed_step(reporter, monkeypatch, tmp_path,
                                                                capsys, age, attached):
    log = tmp_path / ".localm-setup-failure.log"
    log.write_text("=== setup step: Installing localm\nexit code: 2\n\nerror: Request failed\n",
                   encoding="utf-8")
    logs = tmp_path / "home" / "logs"
    logs.mkdir(parents=True)
    other = logs / "localm.log"
    other.write_text("2026-01-01 00:00:00,000 ERROR x: some other failure\n", encoding="utf-8")
    when = log.stat().st_mtime + age
    os.utime(other, (when, when))
    digest = reporter._load_log_digest()
    monkeypatch.setattr(reporter, "_load_log_digest", lambda: digest)
    monkeypatch.setattr(reporter, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(reporter, "SETUP_FAILURE_LOG", log)
    assert reporter.main(["--summary", "s", "--detail", "d", "--save-only"]) == 0
    shown = capsys.readouterr().out
    assert "## What the failed step printed" in shown
    assert "error: Request failed" in shown
    assert ("some other failure" in shown) is attached


def test_a_record_that_cannot_be_cleaned_is_left_out(reporter, monkeypatch, tmp_path):
    log = tmp_path / "setup-failure.log"
    log.write_text("secret", encoding="utf-8")
    monkeypatch.setattr(reporter, "SETUP_FAILURE_LOG", log)

    def broken(text):
        raise ValueError("no")

    monkeypatch.setattr(reporter, "clean_setup_output", broken)
    said = reporter.setup_failure_text(5000)
    assert "could not be cleaned" in said and "secret" not in said


# --------------------------------------------------------------------------- #
# The window's "yes, send it" on a new install
# --------------------------------------------------------------------------- #

@pytest.fixture
def server():
    received: list = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append(json.loads(body))
            reply = json.dumps({"url": "https://example.invalid/1"}).encode()
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/report", received
    httpd.shutdown()
    httpd.server_close()


def _window_report(tmp_path, monkeypatch, url, *, net_mode=None):
    """The window's report flow in a new clone with an empty data folder, every
    question answered yes except sending with network access off."""
    clone = tmp_path / "clone"
    (clone / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "report_issue.py", clone / "scripts")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setenv("LOCALM_BUGREPORT_URL", url)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    if net_mode:
        monkeypatch.setenv("LOCALM_NET_MODE", net_mode)
    gui = _load("gui_report_send", ROOT / "installer" / "gui.py", monkeypatch)
    monkeypatch.setattr(gui, "ROOT", clone)
    shown: list = []
    code = gui.report_problem("localm setup could not finish", "Installing LocaLM: failed",
                              lambda text, default, buttons=(): not text.startswith("Network access is off"),
                              shown.append)
    return code, "\n".join(shown)


def test_yes_send_it_sends_on_a_new_install(tmp_path, monkeypatch, server):
    url, received = server
    code, shown = _window_report(tmp_path, monkeypatch, url)
    assert [r["title"] for r in received] == ["localm setup could not finish"], shown
    assert code == 0


def test_network_access_off_is_respected_after_a_yes(tmp_path, monkeypatch, server):
    url, received = server
    code, shown = _window_report(tmp_path, monkeypatch, url, net_mode="off")
    assert received == [], shown
    assert code == 3


def test_a_yes_does_not_send_past_a_settings_file_that_cannot_be_read(reporter, monkeypatch,
                                                                     tmp_path, server):
    url, received = server
    saved = tmp_path / "bug.md"
    saved.write_text("# localm bug report: x\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "config.json").write_text('{"net_mode": "off",}', encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setenv("LOCALM_BUGREPORT_URL", url)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    assert reporter.main(["--send-saved", str(saved), "--confirmed"]) == reporter.NET_OFF_EXIT
    assert received == []


def test_without_the_yes_an_unreadable_setting_still_sends_nothing(reporter, monkeypatch, tmp_path,
                                                                   server):
    url, received = server
    saved = tmp_path / "bug.md"
    saved.write_text("# localm bug report: x\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setenv("LOCALM_BUGREPORT_URL", url)
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    assert reporter.main(["--send-saved", str(saved)]) == 1
    assert received == []
