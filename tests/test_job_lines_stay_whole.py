# SPDX-License-Identifier: AGPL-3.0-or-later
"""A job the page starts gets each message of the program as one line, however long it is."""

import json
import time

from localm.config import net_off_download_refusal
from localm.jobmanager import JobManager


def test_a_refused_download_says_its_whole_sentence_in_one_line(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"net_mode": "off"}), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("COLUMNS", "80")
    job = JobManager().start_cli("pull", ["pull", "--", "owner/repo"], extra_env={"LOCALM_PROGRESS_JSON": "1"})
    deadline = time.monotonic() + 120
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert job.status == "failed"
    lines = [e.get("text") for e in list(job._history) if e.get("type") == "line"]
    assert net_off_download_refusal("nothing was pulled") in lines, lines
