# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/setup_failure.py: the cause of a failed uv step, what setup says about
it, and the record kept for the report."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._max_path import max_path  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "setup_failure.py"
CASES = json.loads((ROOT / "tests" / "fixtures" / "setup_failures.json").read_text(encoding="utf-8"))


def _load():
    spec = importlib.util.spec_from_file_location("setup_failure_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sf = _load()


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_recorded_uv_failure_is_named(case):
    assert sf.classify(case["output"], case["code"], case["platform"]) == case["cause"]


def test_a_build_backends_own_output_decides_nothing():
    text = ("error: Failed to build `noisy==1.0`\n"
            "  cause: The build backend returned an error\n"
            "  cause: Call to `b.build_wheel` failed (exit status: 1)\n\n"
            "         [stderr]\n"
            "         OSError: [Errno 28] No space left on device (os error 28)\n"
            "         invalid peer certificate: UnknownIssuer\n")
    assert sf.classify(text, 1, "linux") == "build"
    other = ("error: Failed to run the hook\n\n"
             "      OSError: [Errno 28] No space left on device (os error 28)\n"
             "      invalid peer certificate: UnknownIssuer\n")
    assert sf.classify(other, 1, "linux") == "unknown"


def test_a_line_uv_broke_over_two_lines_is_read_as_one():
    text = ("error: Request failed after 3 retries\n"
            "  cause: No connection could be made because the target machine actively refused it. (os error\n"
            "         10061)\n")
    assert sf.classify(text, 2, "win32") == "server_unreachable"


@pytest.mark.parametrize("platform,number,cause", [
    ("win32", 112, "no_space"), ("win32", 39, "no_space"), ("linux", 39, "unknown"),
    ("darwin", 28, "no_space"), ("darwin", 61, "server_unreachable"), ("linux", 61, "unknown"),
])
def test_error_numbers_are_read_per_platform(platform, number, cause):
    text = f"error: Failed to install\n  cause: something (os error {number})\n"
    assert sf.classify(text, 2, platform) == cause


@pytest.mark.parametrize("code", [130, -2, 0xC000013A, 0xC000013A - (1 << 32)])
def test_a_person_stopping_it_is_no_failure(code):
    assert sf.classify("error: anything", code) == "stop"
    assert sf.action("stop") == sf.EXIT_STOP
    assert sf.describe("stop", "") == ""


def test_only_a_broken_download_and_an_unanswered_server_are_tried_without_asking():
    causes = {c["cause"] for c in CASES} | {"file_missing", "unknown"}
    assert {c for c in causes if sf.action(c) == sf.EXIT_AUTO} == {"download_broke", "server_no_answer"}
    assert sf.action("download_broke", again=True) == sf.EXIT_ASK_YES
    assert sf.action("cert_unknown_issuer") == sf.EXIT_CERT
    assert sf.action("cert_unknown_issuer", again=True) == sf.EXIT_ASK_NO
    assert sf.action("unknown") == sf.EXIT_ASK_NO


def _case(name):
    return next(c for c in CASES if c["name"] == name)


def _said(name, **kwargs):
    case = _case(name)
    return sf.describe(case["cause"], case["output"], platform=case["platform"], **kwargs)


def test_the_words_for_a_server_that_cannot_be_reached():
    assert _said("win-net_refused") == ("Setup cannot reach 127.0.0.1. Check your internet connection, "
                                        "VPN or proxy, then press Enter to go on.")


def test_the_words_for_a_download_that_broke_off():
    assert _said("win-late_truncated") == ("The download broke off. Trying once more; finished packages "
                                           "are kept.")
    assert _said("win-late_truncated", again=True) == "The download broke off again."


def test_the_words_name_the_file_and_fall_back_to_a_program(monkeypatch):
    monkeypatch.setattr(sf, "_holders", lambda path: [])
    assert _said("win-use_loaded_pyd") == "A program is holding _ext.pyd. Close it, then press Enter to go on."
    monkeypatch.setattr(sf, "_holders", lambda path: ["python.exe"])
    assert _said("win-use_loaded_pyd").startswith("python.exe is holding _ext.pyd.")


def test_the_words_for_a_package_that_does_not_build_name_the_right_way_to_report():
    offered = _said("win-build_sdist")
    assert offered.startswith("failbuild could not be built.")
    assert offered.endswith("answer y. If not, please send the report that setup offers next, "
                            "it helps us fix this.")
    assert _said("win-build_sdist", offer=False).endswith(
        "please send a report with report-issue.bat, it helps us fix this.")
    unattended = _said("linux-build_sdist", yes=True, offer=False)
    assert "answer y" not in unattended
    assert unattended.endswith("please send a report with report-issue.sh, it helps us fix this.")
    assert _said("linux-build_sdist", yes=True).endswith("fix that and run setup again.")


def test_the_words_for_no_version_and_an_unknown_error():
    assert _said("win-fit_version").startswith("The package server has no version of aaa for this system. "
                                               "Please send the report that setup offers next")
    unknown = sf.describe("unknown", "error: something new\n  cause: never seen before\n")
    assert unknown.splitlines()[0] == "Setup does not recognise this error. This is the error:"
    assert "never seen before" in unknown


def test_nothing_the_words_say_names_the_maintainer():
    for case in CASES:
        said = sf.describe(case["cause"], case["output"], platform=case["platform"])
        assert "maintainer" not in said.lower(), case["name"]


def test_clean_text_keeps_the_last_drawing_of_a_redrawn_line():
    assert sf.clean_text("\x1b[1m10%\r100%\x1b[0m\n\x1b[2K\x1b[31merror\x1b[0m: x\n") == "100%\nerror: x"


def test_rows_already_on_screen_are_left_out():
    def rows(*texts):
        return [(text, False) for text in texts]

    before = rows("Setup", "", "Installing localm ...", "")
    after = before[:3] + rows("error: x", "  cause: y")
    assert sf.since(before, after) == (rows("error: x", "  cause: y"), False)
    assert sf.since(before, rows("only the end")) == (rows("only the end"), True)
    full = [("Setup", False), ("x" * 80, True)]
    assert sf.since(full, full + rows("error: x")) == (rows("error: x"), False)
    assert sf.join_rows(full + rows("error: x")) == "Setup\n" + "x" * 80 + "error: x"


def test_a_rename_onto_a_file_in_use_is_named_with_that_file(monkeypatch):
    text = ("error: Failed to install: numpy-2.5.4.whl (numpy==2.5.4)\n"
            "  cause: failed to rename file from D:\\v\\numpy\\.tmpHK2 to "
            "D:\\v\\numpy\\_multiarray_umath.pyd: Access is denied. (os error 5)\n")
    assert sf.classify(text, 2, "win32") == "file_in_use"
    monkeypatch.setattr(sf, "_holders", lambda path: ["Python"])
    assert sf.describe("file_in_use", text, platform="win32").startswith(
        "Python is holding _multiarray_umath.pyd.")


def test_a_line_uv_broke_is_recorded_whole(tmp_path):
    log = tmp_path / "failed.log"
    sf.record(log, "s", 2, "unknown", "error: failed to remove file `C:\\Users\\John\n"
                                      "         Smith\\x.pyd`: denied")
    assert "`C:\\Users\\John Smith\\x.pyd`" in log.read_text(encoding="utf-8")


def _package(root, name, version="1.0", files=None, record=None):
    site = root / ".venv" / "Lib" / "site-packages"
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
    rows = []
    for file, (content, listed) in (files or {}).items():
        if content is not None:
            (site / file).write_bytes(content)
        rows.append(f"{file},,{listed}")
    if record is not False:
        (info / "RECORD").write_text("\n".join(rows or [f"{info.name}/METADATA,,7"]), encoding="utf-8")


def test_only_partly_installed_packages_are_reinstalled(tmp_path):
    _package(tmp_path, "whole", files={"whole.py": (b"abc", 3)})
    _package(tmp_path, "shorter", files={"shorter.pth": (b"ab", 30)})     # an editable install
    _package(tmp_path, "gone", files={"gone.py": (None, 3)})
    _package(tmp_path, "emptied", files={"emptied.py": (b"", 3)})
    _package(tmp_path, "no_record", record=False)
    _package(tmp_path, "torch", "2.0+cu126", files={"torch.py": (None, 3)})
    _package(tmp_path, "rocm_sdk", files={"rocm.py": (None, 3)})
    found = sorted(sf.repair_args(["uv", "pip", "install", "-p", ".venv", "x"], tmp_path))
    assert found == [f"--reinstall-package={n}"
                     for n in ("emptied", "gone", "no-record", "rocm-sdk", "torch")]
    assert sorted(sf.repair_args(["uv", "sync", "--frozen"], tmp_path)) == found
    assert sf.repair_args(["uv", "venv", ".venv"], tmp_path) == []
    pins = tmp_path / "pins.txt"
    pins.write_text("gone==1.0\n", encoding="utf-8")
    constrained = sf.repair_args(["uv", "pip", "install", "x", "-c", str(pins)], tmp_path)
    assert sorted(constrained) == ["--reinstall-package=emptied", "--reinstall-package=no-record"]


def test_a_package_without_record_is_reinstalled_and_removed_only_beside_a_whole_copy(tmp_path):
    _package(tmp_path, "alone", record=False)
    _package(tmp_path, "twice", "1.0", record=False)
    _package(tmp_path, "twice", "2.0", files={"twice.py": (b"abc", 3)})
    _package(tmp_path, "zeroed", record=False)
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    (site / "zeroed-1.0.dist-info" / "RECORD").write_bytes(b"\0" * 64)
    assert sorted(sf.repair_args(["uv", "sync"], tmp_path)) == [
        "--reinstall-package=alone", "--reinstall-package=zeroed"]
    assert (site / "alone-1.0.dist-info").exists()
    # uv refuses to replace a package whose RECORD says nothing.
    assert (site / "zeroed-1.0.dist-info").exists() and not (site / "zeroed-1.0.dist-info" / "RECORD").exists()
    assert not (site / "twice-1.0.dist-info").exists() and (site / "twice-2.0.dist-info").exists()


def test_a_description_or_a_list_that_says_nothing_is_a_broken_package(tmp_path):
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    for name, file, content in [("empty", "METADATA", b""), ("zeroed", "METADATA", b"\0" * 64),
                                ("nameless", "METADATA", b"Metadata-Version: 2.1\nVersion: 1.0\n"),
                                ("garbled", "RECORD", b"\xff\xfe\x00garbled.py,,3\n")]:
        _package(tmp_path, name, files={f"{name}.py": (b"abc", 3)})
        (site / f"{name}-1.0.dist-info" / file).write_bytes(content)
    assert sf.repair_args(["uv", "sync"], tmp_path) == [
        f"--reinstall-package={name}" for name in ("empty", "garbled", "nameless", "zeroed")]
    assert [p.name for p in site.glob("*.dist-info")] == ["garbled-1.0.dist-info"]


def test_a_record_that_cannot_be_read_now_changes_nothing(tmp_path):
    _package(tmp_path, "locked", record=False)
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    (site / "locked-1.0.dist-info" / "RECORD").mkdir()     # opening it fails, not as "absent"
    assert sf.repair_args(["uv", "sync"], tmp_path) == []
    assert (site / "locked-1.0.dist-info" / "METADATA").exists()


@pytest.mark.usefixtures("max_path")
def test_a_healthy_package_with_very_long_paths_is_left_alone(tmp_path):
    deep = "/".join(["d" * 40] * 6)
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    _package(tmp_path, "deep", record=False)
    os.makedirs(sf._extended(site / deep))
    with open(sf._extended(site / deep / "file.h"), "w", encoding="utf-8") as out:
        out.write("abc")
    (site / "deep-1.0.dist-info" / "RECORD").write_text(f"{deep}/file.h,,3", encoding="utf-8")
    assert len(str(site / deep / "file.h")) >= 260
    assert sf.repair_args(["uv", "sync"], tmp_path) == []


def test_missing_compiled_python_files_are_not_a_broken_package(tmp_path):
    _package(tmp_path, "cleaned", files={"cleaned.py": (b"abc", 3),
                                         "__pycache__/cleaned.cpython-312.pyc": (None, 9)})
    assert sf.repair_args(["uv", "sync"], tmp_path) == []


@pytest.mark.parametrize("sentence, package", [
    ("Because only demo==1.0 is available and you require demo>99, we can conclude that your "
     "requirements are unsatisfiable.", "demo"),
    ("Because demo has no wheels with a matching platform tag and you require demo==1.0, we can "
     "conclude that your requirements are unsatisfiable.", "demo"),
    ("Because the current Python version does not satisfy Python>=3.99 and your project depends on "
     "other-demo, we can conclude that your project's requirements are unsatisfiable.", "other-demo"),
    ("Because the current Python version (3.12.1) does not satisfy Python>=3.13 and demo==1.0 "
     "depends on Python>=3.13, we can conclude that demo==1.0 cannot be used. And because you "
     "require demo, your requirements are unsatisfiable.", "demo"),
])
def test_no_version_names_the_package_uv_names(sentence, package):
    text = f"error: No solution found when resolving dependencies:\n  cause: {sentence}\n"
    assert sf.classify(text, 1, "linux") == "no_version"
    assert f"has no version of {package} for this system" in sf.describe("no_version", text)


@pytest.mark.parametrize("damage", ["The wheel `demo-1.0-py3-none-any.whl` has an invalid package format",
                                    "Failed to read from zip file"])
def test_a_damaged_download_is_not_called_a_missing_version(damage):
    text = ("error: No solution found when resolving dependencies:\n"
            f"  cause: {damage}\n")
    assert sf.classify(text, 1, "linux") == "unknown"


def test_a_leftover_metadata_folder_is_removed_and_a_pinned_one_kept(tmp_path):
    site = tmp_path / ".venv" / "Lib" / "site-packages"
    leftover = site / "numpy-2.2.6.dist-info"
    pinned = site / "torch-2.0+cu126.dist-info"
    leftover.mkdir(parents=True)
    pinned.mkdir()
    pins = tmp_path / "pins.txt"
    pins.write_text("torch==2.0+cu126\n", encoding="utf-8")
    assert sf.repair_args(["uv", "pip", "install", "x", "-c", str(pins)], tmp_path) == ["--reinstall-package=numpy"]
    assert not leftover.exists() and pinned.exists()


def _helper(*args, env=None):
    return subprocess.run([sys.executable, "-I", "-S", str(SCRIPT), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=120, env=env)


def _fails(message, code=2):
    return [sys.executable, "-c",
            f"import sys; sys.stderr.write({message!r}); sys.exit({code})"]


REFUSED = ("error: Request failed after 3 retries\n  cause: Failed to fetch: http://127.0.0.1:9/simple/x/\n"
           "  cause: client error (Connect)\n")


def test_probe_starts():
    assert _helper("probe").returncode == 0


def test_a_command_that_works_says_nothing_and_writes_nothing(tmp_path):
    log = tmp_path / "home" / "bug-reports" / "setup-failure.log"
    result = _helper("run", "--log", str(log), "--step", "Installing", "--",
                     sys.executable, "-c", "print('done')")
    assert (result.returncode, result.stdout.strip(), log.exists()) == (0, "done", False)


def test_a_failed_command_is_named_recorded_and_still_shown(tmp_path):
    log = tmp_path / "home" / "bug-reports" / "setup-failure.log"
    result = _helper("run", "--log", str(log), "--step", "Installing localm", "--", *_fails(REFUSED))
    assert result.returncode == sf.EXIT_ASK_YES, result.stderr
    assert "client error (Connect)" in result.stderr
    assert "Setup cannot reach 127.0.0.1." in result.stdout
    written = log.read_text(encoding="utf-8")
    assert "=== setup step: Installing localm" in written
    assert "exit code: 2" in written and "cause: server_unreachable" in written
    assert "http://127.0.0.1:9/simple/x/" in written


def test_each_failed_step_is_added_to_the_record(tmp_path):
    log = tmp_path / "log"
    for step in ("one", "two"):
        _helper("run", "--log", str(log), "--step", step, "--", *_fails(REFUSED))
    written = log.read_text(encoding="utf-8")
    assert written.index("=== setup step: one") < written.index("=== setup step: two")


def test_a_quiet_step_shows_nothing_until_it_fails(tmp_path):
    log = tmp_path / "log"
    worked = _helper("run", "--log", str(log), "--step", "s", "--quiet", "--",
                     sys.executable, "-c", "import sys; print('out'); sys.stderr.write('err')")
    assert (worked.returncode, worked.stdout, worked.stderr) == (0, "", "")
    failed = _helper("run", "--log", str(log), "--step", "s", "--quiet", "--", *_fails(REFUSED))
    assert failed.returncode == sf.EXIT_ASK_YES
    assert "client error (Connect)" in failed.stderr


def test_a_log_that_cannot_be_written_is_said_and_the_command_still_ran(tmp_path):
    blocked = tmp_path / "a-file"
    blocked.write_text("x", encoding="utf-8")
    result = _helper("run", "--log", str(blocked / "log"), "--step", "s", "--", *_fails(REFUSED))
    assert result.returncode == sf.EXIT_ASK_YES
    assert sf.NOT_RECORDED in result.stdout
    assert "client error (Connect)" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="a pseudo-terminal is the Linux and macOS path")
def test_relay_under_a_terminal(tmp_path):
    import pty

    log = tmp_path / "log"
    child = [sys.executable, "-c",
             "import os, sys; sys.stderr.write('tty %s\\n' % os.isatty(2)); "
             "sys.stderr.write('error: x\\n  cause: client error (Connect)\\n'); sys.exit(2)"]
    master, slave = pty.openpty()
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", str(SCRIPT), "run", "--log", str(log), "--step", "s",
             "--", *child], stdin=slave, stdout=slave, stderr=slave, close_fds=True)
        os.close(slave)
        slave = -1
        shown = b""
        while True:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            shown += chunk
        assert process.wait(timeout=60) == sf.EXIT_ASK_YES
    finally:
        os.close(master)
        if slave >= 0:
            os.close(slave)
    assert b"tty True" in shown
    assert "tty True" in log.read_text(encoding="utf-8")
    assert "cause: server_unreachable" in log.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Restart Manager")
def test_the_program_holding_a_file_is_named(tmp_path):
    held = tmp_path / "held.bin"
    held.write_bytes(b"x")
    with open(held, "rb"):
        assert sf._holders(str(held)), "Restart Manager named no holder"
        assert sf._holders(str(tmp_path)), "no holder found for a folder holding it"
    assert sf._holders(str(held)) == []


@pytest.mark.parametrize("cause_text, cause", [
    ("error: Call to `hatchling.build.build_wheel` failed\n", "build"),
    ("error: No solution found when resolving dependencies:\n  cause: demo was not found\n", "no_version")])
def test_a_step_that_offers_the_report_asks_for_none_itself_under_yes(cause_text, cause):
    assert sf.classify(cause_text, 2) == cause
    said = sf.describe(cause, cause_text, offer=True, yes=True)
    assert "report" not in said and not said.endswith(("If not,", " ")), said
    unasked = sf.describe(cause, cause_text, offer=False, yes=True)
    assert "please send a report with report-issue" in unasked.lower(), unasked
