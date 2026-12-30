# SPDX-License-Identifier: AGPL-3.0-or-later
"""The real server, frozen in three ways: its freeze helper is there, each
freeze is named, and the files it writes make a report that names it."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    sys.platform not in ("win32", "linux"), reason="no helper on this system")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    home = tmp_path_factory.mktemp("freeze-server")
    (home / "config.json").write_text(json.dumps({
        "mode": "full", "keep_diagnostics": True, "update_url": "",
        "bugreport_upload_url": ""}), encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("LOCALM_") and k != "PYTEST_CURRENT_TEST"}
    env.update(LOCALM_HOME=str(home), LOCALM_HANG_WATCHDOG_SECS="2",
               LOCALM_CRASH_WATCHDOG="off", LOCALM_PEER_DETECTION="off",
               LOCALM_HANG_RECOVERY="surface")
    out = subprocess.run([sys.executable, str(ROOT / "tests" / "_freeze_server.py"), str(port)],
                         cwd=home, env=env, capture_output=True, text=True, timeout=240,
                         encoding="utf-8", errors="replace")
    said = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
    assert said, (out.returncode, out.stdout[-1500:], out.stderr[-3000:])
    return home, said, out


def _records(said, name):
    return [row for row in said if row.get("freeze") == name]


def test_a_started_server_has_a_working_freeze_helper(run):
    _home, said, _out = run
    assert said[0]["ready"], said[0]["note"]


def test_a_thread_that_holds_python_in_c_is_named(run):
    _home, said, _out = run
    recs = _records(said, "c")
    assert len(recs) == 1, recs
    rec = recs[0]
    assert (rec["kind"], rec["cause"], rec["source"]) == ("gil", "blocked-native", "helper"), rec
    assert "in hold_gil_in_a_c_call" in rec["frames"][0]
    assert "held Python without using the CPU" in rec["where"]


@pytest.mark.parametrize("name, func", [
    ("loop", "block_the_event_loop"), ("python", "loop_in_python")])
def test_a_blocked_event_loop_is_named(run, name, func):
    _home, said, _out = run
    recs = _records(said, name)
    assert len(recs) == 1, recs
    assert recs[0]["kind"] == "loop"
    assert f"in {func}" in recs[0]["frames"][0], recs[0]
    assert "idle wait" not in recs[0]["where"], recs[0]["where"]


def test_the_helper_is_gone_with_its_server(run):
    from localm.instances import pid_alive
    _home, said, _out = run
    end = time.monotonic() + 10
    while pid_alive(said[0]["helper"]) and time.monotonic() < end:
        time.sleep(0.1)
    assert not pid_alive(said[0]["helper"])


def test_the_files_of_the_run_make_a_report_that_names_each_freeze(run):
    """The newest freeze whole, the C call's one among the earlier ones."""
    from localm.bugreport.logs import run_freezes
    home, said, _out = run
    files = sorted((home / "logs").glob("hang_*.log"))
    pid = int(files[0].stem.rsplit("_", 1)[1])
    found = run_freezes(home, pid=pid, since=0)
    assert not any(f.open_end for f in found), (
        (home / "helper-messages.txt").read_text("utf-8"), [f.began for f in found])
    held = next(f for f in found if _records(said, "c")[0]["id"] in f.ids)
    assert {b.kind for b in held.blocks} >= {"FREEZE SNAPSHOT", "STALL WATCH"}
    assert "hold_gil_in_a_c_call" in "\n".join(b.text for b in held.blocks)
    assert "loop_in_python" in "\n".join(b.text for b in found[-1].blocks)


def test_the_report_of_the_run_names_all_three_places(run):
    from localm.bugreport.logs import _recent_hang_traces
    home, _said, _out = run
    files = sorted((home / "logs").glob("hang_*.log"))
    before = [f.read_bytes() for f in files]
    text = _recent_hang_traces(home, pid=int(files[0].stem.rsplit("_", 1)[1]), since=0)
    for func in ("hold_gil_in_a_c_call", "block_the_event_loop", "loop_in_python"):
        assert f"in {func}" in text, (func, text)
    assert [f.read_bytes() for f in files] == before


def test_a_switch_to_privacy_mode_stops_the_freeze_trace_of_a_running_server(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "mode": "log", "keep_diagnostics": False, "update_url": "",
        "bugreport_upload_url": ""}), encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("LOCALM_") and k != "PYTEST_CURRENT_TEST"}
    env.update(LOCALM_HOME=str(tmp_path), LOCALM_HANG_WATCHDOG_SECS="2",
               LOCALM_CRASH_WATCHDOG="off", LOCALM_PEER_DETECTION="off",
               LOCALM_HANG_RECOVERY="surface")
    out = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "_freeze_server.py"), str(port), "switch"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240,
        encoding="utf-8", errors="replace")
    said = {row["mode"]: row for row in (
        json.loads(line) for line in out.stdout.splitlines() if line.startswith("{"))}
    assert set(said) == {"privacy", "log"}, (out.returncode, out.stdout[-1500:], out.stderr[-3000:])
    assert said["privacy"]["recorded"] and said["log"]["recorded"], said
    assert said["privacy"]["written"] == [], said["privacy"]["written"]
    assert said["log"]["written"], said
