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
    assert {"port": port, "host": "127.0.0.1", "url": f"http://127.0.0.1:{port}",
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
        {"port": port, "host": "127.0.0.1", "url": f"http://127.0.0.1:{port}",
         "proven": False}]


def test_a_port_open_for_one_sample_only_says_nothing(tmp_path, events, monkeypatch):
    job = bg.get_registry().submit(
        lambda: bg.ShellJob([sys.executable, "-c", "import time; time.sleep(60)"],
                            tmp_path, label="quiet", owner="run-a"), kind="shell")
    try:
        monkeypatch.setattr(ports, "SCHEDULE_S", (3600.0,))
        answers = iter([{5173: ("127.0.0.1", True)}, {}, {}, {}])
        monkeypatch.setattr(ports, "observe", lambda _job, _closed=None: next(answers))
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
        monkeypatch.setattr(ports, "observe", lambda _job, _closed=None: next(answers))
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


def test_many_printed_ports_are_probed_within_a_bound(monkeypatch):
    """A job that prints fifty closed loopback ports costs one sample at most
    MAX_PROBES real connects inside the time budget; the next sample probes
    the next ones and leaves the closed ones alone."""
    from types import SimpleNamespace
    closed_ports = []
    for _ in range(50):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        closed_ports.append(s.getsockname()[1])
        s.close()
    text = "\n".join(f"listening at 127.0.0.1:{p}" for p in closed_ports)
    job = SimpleNamespace(pid=0, output=lambda: (text, "", 0))
    monkeypatch.setattr(ports, "psutil_listening", lambda pid: set())
    probed: list[int] = []
    real = ports.loopback_answers

    def _counting(port, timeout=ports._CONNECT_TIMEOUT_S):
        probed.append(port)
        return real(port, timeout)

    monkeypatch.setattr(ports, "loopback_answers", _counting)
    closed: dict = {}
    began = time.monotonic()
    assert ports.observe(job, closed) == {}
    took = time.monotonic() - began
    first = list(probed)
    assert 0 < len(first) <= ports.MAX_PROBES
    assert took <= ports.PROBE_BUDGET_S + 2 * ports._CONNECT_TIMEOUT_S + 0.5, took
    probed.clear()
    ports.observe(job, closed)
    assert probed and not set(probed) & set(first), (
        "a port found closed was probed again in the next sample")


def test_every_printed_port_is_reached_over_the_samples(monkeypatch):
    """Twelve printed ports that answer: the first sample probes eight, the
    next probes the other four and counts the first eight from the last
    answers, so all twelve are seen."""
    from types import SimpleNamespace
    servers = []
    try:
        for _ in range(12):
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            s.listen(8)
            servers.append(s)
        numbers = sorted(s.getsockname()[1] for s in servers)
        text = "\n".join(f"listening at 127.0.0.1:{p}" for p in numbers)
        job = SimpleNamespace(pid=0, output=lambda: (text, "", 0))
        monkeypatch.setattr(ports, "psutil_listening", lambda pid: set())
        memo: dict = {}
        first = ports.observe(job, memo)
        assert len(first) == ports.MAX_PROBES
        second = ports.observe(job, memo)
        assert sorted(second) == numbers, "a printed port was never probed"
    finally:
        for s in servers:
            s.close()


@pytest.mark.parametrize("text,expected", [
    ("Serving HTTP on :: port 8000 (http://[::]:8000/) ...", {("::", 8000), ("", 8000)}),
    ("  Local:   http://localhost:5173/", {("localhost", 5173)}),
    ("listening at 127.0.0.1:3000", {("127.0.0.1", 3000)}),
    ("port 99999 is not a port", set()),
    ("https://example.com:8443 is not local", set()),
])
def test_ports_in_output(text, expected):
    assert ports.ports_in_output(text) == expected


@pytest.mark.parametrize("bound,url", [
    ("127.0.0.1", "http://127.0.0.1:4000"),
    ("0.0.0.0", "http://127.0.0.1:4000"),
    ("::1", "http://[::1]:4000"),
    ("::", "http://[::1]:4000"),
    ("localhost", "http://127.0.0.1:4000"),
    ("", "http://127.0.0.1:4000"),
    ("192.0.2.7", "http://192.0.2.7:4000"),
    ("2001:db8::7", "http://[2001:db8::7]:4000"),
])
def test_a_job_url_names_the_address_the_server_is_bound_to(bound, url):
    assert ports.url_for(bound, 4000) == url
    assert "localhost" not in url


def test_a_printed_localhost_is_named_by_the_loopback_address_that_answers(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(ports, "psutil_listening", lambda pid: set())
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(4)
    port = s.getsockname()[1]
    try:
        job = SimpleNamespace(pid=0, output=lambda: (f"Local: http://localhost:{port}/", "", 0))
        seen = ports.observe(job, {})
        assert seen == {port: ("127.0.0.1", False)}
        assert ports.url_for(seen[port][0], port) == f"http://127.0.0.1:{port}"
        again = ports.observe(job, {port: ("127.0.0.1", time.monotonic())})
        assert again == seen, "a remembered answer lost its host"
    finally:
        s.close()


def test_a_job_listening_on_ipv6_loopback_is_named_with_it(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(ports, "psutil_listening", lambda pid: set())
    try:
        s = socket.socket(socket.AF_INET6)
        s.bind(("::1", 0))
    except OSError:
        pytest.skip("this box has no IPv6 loopback")
    s.listen(4)
    port = s.getsockname()[1]
    try:
        assert ports.loopback_answers(port) == "::1"
        job = SimpleNamespace(pid=0, output=lambda: (f"Local: http://[::1]:{port}/", "", 0))
        seen = ports.observe(job, {})
        assert seen == {port: ("::1", False)}
        assert ports.url_for("::1", port) == f"http://[::1]:{port}"
    finally:
        s.close()
