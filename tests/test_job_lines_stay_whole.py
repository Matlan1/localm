# SPDX-License-Identifier: AGPL-3.0-or-later
"""A job the page starts gets each message of the program as one line, however long it is."""

import json
import sys
import time

from localm import jobmanager
from localm.config import net_off_download_refusal


def _lines(args):
    """What the job of *args* printed, once it has ended."""
    job = jobmanager.JobManager().start_cli("pull", args, extra_env={"LOCALM_PROGRESS_JSON": "1"})
    deadline = time.monotonic() + 120
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert job.status != "running"
    return [e["text"] for e in list(job._history) if e.get("type") == "line"]


def test_a_refused_download_says_its_whole_sentence_in_one_line(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"net_mode": "off"}), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("COLUMNS", "80")
    lines = _lines(["pull", "--", "owner/repo"])
    assert net_off_download_refusal("nothing was pulled") in lines, lines


def test_a_frame_in_the_output_of_a_job_stays_small(monkeypatch):
    draws = ("from rich.panel import Panel; from localm.console import console; "
             "console.print(Panel('a frame'))")
    monkeypatch.setattr(jobmanager.selfcmd, "argv", lambda *a, **k: [sys.executable, "-X", "utf8", "-c", draws])
    lines = _lines(["pull"])
    assert len(lines) == 3, lines
    assert sum(len(line.encode("utf-8")) for line in lines) < 20_000
