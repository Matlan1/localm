# SPDX-License-Identifier: AGPL-3.0-or-later
"""The port sampler: which ports a coder background job listens on.

A real ``python -m http.server`` on a free port, read with psutil (proven) and
without it (its output plus a loopback connect, not proven). A port counts
after two samples in a row, so a port open for one sample says nothing.
"""

from __future__ import annotations

import socket
import sys
import time

import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl
from localm.plugins.coder import ports


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    yield
    bg.reset_registry()


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _wait(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


@pytest.fixture
def http_job(tmp_path):
    made = []

    def _start():
        port = _free_port()
        job = jobctl.start([sys.executable, "-u", "-m", "http.server", str(port),
                            "--bind", "127.0.0.1"], tmp_path, owner="run-a")
        made.append(job)
        assert _wait(lambda: ports.loopback_answers(port)), "http.server did not come up"
        return job, port

    yield _start
    for job in made:
        job.kill()


@pytest.fixture
def events():
    seen: list[dict] = []

    def _listen(job, event):
        seen.append(event)

    ports.add_listener(_listen)
    yield seen
    ports.remove_listener(_listen)


def test_psutil_reads_the_jobs_listening_port_as_proven(http_job, events):
    job, port = http_job()
    found = ports.psutil_listening(job.pid)
    assert ("127.0.0.1", port) in found
    ports.sample_now(job)
    ports.sample_now(job)
    assert {"port": port, "host": "127.0.0.1", "url": f"http://localhost:{port}",
            "proven": True} in job.ports
    opened = [e for e in events if e["job_id"] == job.id and e["open"]]
    assert [e["port"] for e in opened] == [port]


def test_without_psutil_the_port_comes_from_the_output_and_is_not_proven(
        http_job, events, monkeypatch):
    job, port = http_job()
    assert _wait(lambda: str(port) in "".join(job.output()[:2])), \
        "http.server printed no address"
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert ports.psutil_listening(job.pid) is None
    ports.sample_now(job)
    ports.sample_now(job)
    assert [p for p in job.ports if p["port"] == port] == [
        {"port": port, "host": "127.0.0.1", "url": f"http://localhost:{port}",
         "proven": False}]


def test_a_port_open_for_one_sample_only_says_nothing(tmp_path, events, monkeypatch):
    job = bg.get_registry().submit(
        lambda: bg.ShellJob([sys.executable, "-c", "import time; time.sleep(60)"],
                            tmp_path, label="quiet", owner="run-a"), kind="shell")
    try:
        monkeypatch.setattr(ports, "SCHEDULE_S", (3600.0,))
        answers = iter([{5173: ("127.0.0.1", True)}, {}, {}, {}])
        monkeypatch.setattr(ports, "observe", lambda _job: next(answers))
        for _ in range(4):
            ports.sample_now(job)
        assert events == []
        assert job.ports == []
    finally:
        job.kill()


def test_fires_control_two_samples_in_a_row_count_and_two_misses_drop_it(
        tmp_path, events, monkeypatch):
    job = bg.get_registry().submit(
        lambda: bg.ShellJob([sys.executable, "-c", "import time; time.sleep(60)"],
                            tmp_path, label="dev", owner="run-a"), kind="shell")
    try:
        seen = {5173: ("127.0.0.1", True)}
        monkeypatch.setattr(ports, "SCHEDULE_S", (3600.0,))
        answers = iter([seen, seen, {}, {}])
        monkeypatch.setattr(ports, "observe", lambda _job: next(answers))
        ports.sample_now(job)
        ports.sample_now(job)
        assert [e["open"] for e in events] == [True]
        assert [p["port"] for p in job.ports] == [5173]
        ports.sample_now(job)
        ports.sample_now(job)
        assert [e["open"] for e in events] == [True, False]
        assert job.ports == []
    finally:
        job.kill()


def test_the_schedule_finds_the_port_without_being_asked(http_job, events):
    job, port = http_job()
    assert _wait(lambda: any(p["port"] == port for p in job.ports), 15), (
        "the sampler's schedule never counted the port")


@pytest.mark.parametrize("text,expected", [
    ("Serving HTTP on :: port 8000 (http://[::]:8000/) ...", {("::", 8000), ("", 8000)}),
    ("  Local:   http://localhost:5173/", {("localhost", 5173)}),
    ("listening at 127.0.0.1:3000", {("127.0.0.1", 3000)}),
    ("port 99999 is not a port", set()),
    ("https://example.com:8443 is not local", set()),
])
def test_ports_in_output(text, expected):
    assert ports.ports_in_output(text) == expected
