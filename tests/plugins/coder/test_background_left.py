# SPDX-License-Identifier: AGPL-3.0-or-later
"""A background command that ends and leaves a program running: the job says so, the
program is stopped with it, and nothing else is."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl, jobs_remote, jobs_run, ports
from localm.plugins.coder.cli import jobs_cli
from localm.plugins.coder.tools.shell import tool_check_shell_job

QUIET = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
# Starts argv[3:] through argv[1] more starters, waits argv[2] seconds and ends.
STARTER = """import subprocess, sys, time
more, wait, rest = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
argv = [sys.executable, __file__, str(more - 1), "0", *rest] if more else [sys.executable, *rest]
subprocess.Popen(argv, creationflags=%d, stdin=-3, **({} if rest[-1] == "shared" else {"stdout": -3, "stderr": -3}))
time.sleep(float(wait)); print("started", flush=True)
""" % QUIET
# Writes its number into argv[1] and runs on.
PROGRAM = "import os, sys, time; open(sys.argv[1], 'a').write(f'{os.getpid()} '); time.sleep(120)"
# The same, but after two seconds another one takes its place, through a starter that is gone at once.
SHORT = """import os, subprocess, sys, time
open(sys.argv[1], "a").write(f"{os.getpid()} "); time.sleep(2)
subprocess.Popen([sys.executable, "-c", %r, sys.argv[1]], creationflags=%d); time.sleep(0.2)
""" % ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r, sys.argv[1]], creationflags=%d)"
       % (PROGRAM, QUIET), QUIET)


def of_another_job() -> bool:
    """Whether the thread that asks follows a job or an ended command, perhaps of another test."""
    return threading.current_thread().name.startswith(("bgjob-", "coder-leftovers"))


def as_another_job(ask) -> None:
    """Call *ask* on such a thread and wait for it."""
    thread = threading.Thread(target=ask, name="bgjob-other")
    thread.start()
    thread.join()


def on_another_thread(ask) -> None:
    """Call *ask* on a thread with no name of its own and wait for it."""
    thread = threading.Thread(target=ask)
    thread.start()
    thread.join()


def _until(ask, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        got = ask()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"waited {timeout:g} s in vain")


def _alive(pid: int) -> bool:
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.fixture(autouse=True)
def _clean():
    bg.reset_registry()
    yield
    bg.reset_registry()


@pytest.fixture
def leave(tmp_path):
    """``leave()`` runs a command that ends and leaves a program: ``(job, its numbers)``."""
    script = tmp_path / "start.py"
    script.write_text(STARTER, encoding="utf-8")
    count = iter(range(99))

    def _leave(code=PROGRAM, *, starters=0, wait=0.1, wait_end=True, shared="", **job):
        noted = tmp_path / f"pids{next(count)}"
        argv = [sys.executable, str(script), str(starters), str(wait), "-c", code, str(noted)]
        made = bg.get_registry().submit(lambda: bg.ShellJob(
            [*argv, *([shared] if shared else [])], tmp_path, label="start the server", **job), "shell")
        numbers = lambda: [int(n) for n in noted.read_text().split()] if noted.exists() else []  # noqa: E731
        if wait_end:
            _until(lambda: made.state != "running" and numbers())
        return made, numbers

    return _leave


@pytest.mark.parametrize("starters,wait", [(0, 0), (0, 1.5), (1, 0)])
def test_what_a_command_leaves_is_counted_and_stopped(leave, starters, wait):
    job, numbers = leave(starters=starters, wait=wait)
    st = job.status()
    assert (st["state"], st["result"]) == ("done", {"exit_code": 0}), "the command is through"
    assert st["left"] >= 1 and job.active
    assert job.output()[0].strip() == "started"
    assert job.kill() == "killed"
    assert not _alive(numbers()[0])
    assert (job.status()["state"], job.status()["left"], job.active) == ("killed", 0, False)


def test_a_program_that_holds_the_output_delays_nothing_and_is_no_problem(leave):
    job, _ = leave(shared="shared")
    assert (job.state, job.warnings) == ("done", [])
    assert job.finished_at - job.started_at < 10
    assert job.output()[0].strip() == "started"


def test_a_command_that_leaves_nothing_is_through(tmp_path):
    job = bg.get_registry().submit(lambda: bg.ShellJob(
        [sys.executable, "-c", "print(1)"], tmp_path, label="build"), "shell")
    _until(lambda: job.state != "running")
    assert (job.status()["state"], job.status()["left"], job.active) == ("done", 0, False)
    assert job.kill() == "already done"
    _until(lambda: job._tree.closed)


# Writes its numbers into argv[2] + "-", waits until argv[2] exists, then starts PROGRAM, in a session of its own when
# argv[3] says so, and ends. On Windows the starter of an environment's Python is a program of its own.
MIDDLE = """import os, subprocess, sys, time
with open(sys.argv[2] + "+", "w") as own: own.write(f"{os.getpid()} {os.getppid() if sys.platform == 'win32' else ''}")
os.replace(sys.argv[2] + "+", sys.argv[2] + "-")
while not os.path.exists(sys.argv[2]): time.sleep(0.02)
subprocess.Popen([sys.executable, "-c", %r, sys.argv[1]], creationflags=%d, stdin=-3, stdout=-3, stderr=-3,
                 start_new_session=sys.argv[3] == "apart")
""" % (PROGRAM, QUIET)


class _Late:
    """A command that starts MIDDLE, waits until it runs, and ends, or runs on; ``go()`` lets MIDDLE start its program and end."""

    def __init__(self, tmp_path, apart, stay=False):
        self.noted, self.sign, self.asked = tmp_path / "pid", tmp_path / "go", 0
        first = ("import os, subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', *sys.argv[1:]], creationflags=%d, "
                 "stdin=-3, stdout=-3, stderr=-3)\nwhile not os.path.exists(sys.argv[3] + '-'): time.sleep(0.02)\n"
                 "print('started', flush=True); time.sleep(%d)" % (QUIET, 120 * stay))
        self.job = bg.get_registry().submit(lambda: bg.ShellJob(
            [sys.executable, "-c", first, MIDDLE, str(self.noted), str(self.sign), "apart" if apart else ""],
            tmp_path, label="start the server"), "shell")

    def go(self, found):
        """Once, when a look has *found* MIDDLE: it starts the program and is gone."""
        own = self.sign.with_name("go-")
        middle = [int(n) for n in own.read_text().split()]
        if self.asked or not {entry[0] for entry in found or []} & {*middle}:
            return
        self.asked = 1
        self.sign.write_text("")
        _until(self.pid)
        _until(lambda: not any(map(_alive, middle)))

    def pid(self):
        return self.noted.exists() and int(self.noted.read_text() or 0)


@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("when", ["in the look", "after it"])
def test_a_program_whose_starter_ends_during_a_look_is_counted_and_stopped(tmp_path, monkeypatch, when, apart):
    from localm import procs
    late: list = []
    look, doomed = bg.ShellJob._find_left, procs.Descendants.doomed

    def find(self, *args):
        found = look(self, *args)
        if when == "after it":
            _until(lambda: late)[0].go(found)
        return found

    def running(self):
        if when == "in the look":
            _until(lambda: late)[0].go([key for key in self.members if key != self.root])
        return doomed(self)
    monkeypatch.setattr(bg.ShellJob, "_find_left", find)
    monkeypatch.setattr(procs.Descendants, "doomed", running)
    late.append(_Late(tmp_path, apart))
    job = late[0].job
    _until(lambda: job.state != "running")
    assert late[0].asked and job.state == "done" and job.left >= 1 and job.active
    time.sleep(1.5 * bg._LEFT_INTERVAL)
    assert job.active and _alive(late[0].pid())
    assert job.kill() == "killed"
    assert not _alive(late[0].pid())


@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("stay", [False, True])
def test_a_stop_ends_what_a_starter_started_meanwhile(tmp_path, monkeypatch, stay, apart):
    late = _Late(tmp_path, apart, stay)
    job, look = late.job, bg.ShellJob._find_left
    _until(lambda: job.output()[0].strip() == "started")
    if not stay:
        _until(lambda: job.state == "done" and job.left)

    def find(self, *args):
        found = look(self, *args)
        if threading.current_thread() is not self._watcher:
            late.go(found)
        return found
    monkeypatch.setattr(bg.ShellJob, "_find_left", find)
    assert job.kill() == "killed"
    assert late.asked and not _alive(late.pid())
    assert (job.state, job.left) == ("killed", 0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the list of Linux")
@pytest.mark.parametrize("still_listed", [False, True])
def test_the_list_holds_what_one_that_ended_meanwhile_started(monkeypatch, still_listed):
    import os

    from localm import procs
    ended = subprocess.Popen([sys.executable, "-c", ""])
    gone = str(ended.pid) if still_listed else "999999999"
    _until(lambda: not _alive(ended.pid))
    late = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        real, asked = os.listdir, []

        def names(path):
            asked.append(path)
            return [n for n in real(path) if n != str(late.pid)] + [gone] if len(asked) == 1 else real(path)
        monkeypatch.setattr(procs.os, "listdir", names)
        assert late.pid in procs._linux_table()
    finally:
        late.kill()
        late.wait()
        ended.wait()


def test_a_list_that_loses_one_on_every_pass_ends_and_is_not_trusted(monkeypatch):
    import os

    from localm import procs
    asked: list = []

    def pids():
        asked.append(1)
        return [os.getpid(), 999000000 + len(asked)]
    own = procs.key_of(os.getpid())
    table = procs._read_table(pids, lambda pid: (0, procs._number(own[1]), "") if pid == os.getpid() else None)
    assert len(asked) == procs._LISTINGS and list(table) == [os.getpid()] and not table.whole
    asked.clear()
    calm = procs._read_table(lambda: asked.append(1) or [os.getpid(), *([999000000] if len(asked) == 1 else [])],
                             lambda pid: (0, procs._number(own[1]), "") if pid == os.getpid() else None)
    assert len(asked) == 2 and calm.whole
    monkeypatch.setattr(procs, "_table", lambda: table)
    tree = procs.Descendants(own)
    tree.refresh()
    assert procs.any_ended(tree.starters()), "such a look says that nothing runs"
    assert procs.find_labelled({procs.new_label(): own[1]}, (), 0.05)[1]
    monkeypatch.setattr(procs, "_table", lambda: calm)
    tree.refresh()
    assert not procs.any_ended(tree.starters())
    tree.close()


def test_a_label_is_found_on_what_one_that_ended_meanwhile_started(monkeypatch):
    import os

    from localm import procs
    label, env = procs.new_label(), dict(os.environ)
    procs.add_label(env, label)
    # Its starter has ended, as that of a program that was left has.
    pid = int(subprocess.run([sys.executable, "-c", (
        "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], creationflags=%d, "
        "stdin=-3, stdout=-3, stderr=-3).pid)" % QUIET)], env=env, creationflags=QUIET, capture_output=True, text=True, check=True).stdout)
    try:
        real, asked, here = procs._table, [], threading.current_thread()

        def table():
            if threading.current_thread() is not here:
                return real()
            asked.append(1)
            rows = real()
            if len(asked) == 1:
                rows[999999996] = rows.pop(pid)
            return rows
        key = procs.key_of(pid)
        monkeypatch.setattr(procs, "_table", table)
        assert key in procs.find_labelled({label: key[1]}, ())[0][label]
        asked.clear()
        above: dict = {}
        procs.find_labelled({label: key[1]}, (), above=above)
        assert pid in above
        asked.clear()
        on_another_thread(procs._table)
        found, unread = procs.find_labelled({label: key[1]}, (), 0)
        assert not found and 999999996 in dict(unread), "one it had no time for is said"
    finally:
        import psutil
        for one in [*psutil.Process(pid).children(), psutil.Process(pid)]:
            one.kill()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a program that has ended stays listed there")
def test_one_that_has_ended_and_is_still_listed_has_the_labels_read_again(monkeypatch):
    import os

    from localm import procs
    ended = subprocess.Popen([sys.executable, "-c", ""])
    own = procs.key_of(ended.pid) or procs.key_of(os.getpid())
    _until(lambda: not _alive(ended.pid))
    try:
        real, asked, here = procs._table, [], threading.current_thread()

        def table():
            if threading.current_thread() is not here:
                return real()
            asked.append(1)
            rows = real()
            for pid in [p for p in rows if p != os.getpid()]:       # other programs may end meanwhile
                del rows[pid]
            rows.whole = True
            if len(asked) == 1:
                rows[ended.pid] = (os.getpid(), procs._number(own[1]), "")
            return rows
        monkeypatch.setattr(procs, "_table", table)
        on_another_thread(lambda: (procs._table(), procs._table()))
        procs.find_labelled({procs.new_label(): own[1]}, ())
        assert len(asked) == 2
    finally:
        ended.wait()


def test_a_program_that_ends_before_it_is_taken_in_makes_the_look_outdated():
    import os

    from localm import procs
    tree = procs.Descendants(procs.key_of(os.getpid()))
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], creationflags=QUIET)
    try:
        key = _until(lambda: procs.key_of(other.pid))
        tree.adopt([key])
        assert key in tree.starters() and not procs.any_ended([key])
        other.kill()
        other.wait()
        assert procs.any_ended([key])
        tree.refresh()
        tree.adopt([])
        assert key not in tree.starters(), "the list holds what it started"
        tree.refresh()
        tree.adopt([key])
        assert key in tree.starters(), "it ended before the processes were listed"
        tree.refresh()
        assert key not in tree.starters()
    finally:
        other.kill()
        other.wait()
        tree.close()


@pytest.mark.skipif(sys.platform == "darwin", reason="a window is known by its session there")
def test_what_a_program_opened_for_the_user_starts_makes_no_look_outdated(tmp_path, monkeypatch):
    import os

    import psutil

    from localm import procs
    noted = tmp_path / "pid"
    app = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; subprocess.run([sys.executable, '-c', %r, sys.argv[1]], "
                            "creationflags=%d)" % (PROGRAM, QUIET), str(noted)], creationflags=QUIET)
    tree = procs.Descendants(procs.key_of(os.getpid()))
    try:
        helper = int(_until(lambda: noted.exists() and noted.read_text()))
        shown: set = set()
        monkeypatch.setattr(procs, *(("_win_windows", lambda: shown) if sys.platform == "win32" else ("_displayed", lambda pids: shown)))
        tree.refresh()
        tree.doomed()
        assert {app.pid, helper} <= {pid for pid, _ in tree.starters()}
        shown.add(app.pid)
        assert not {app.pid, helper} & {pid for pid, _ in tree.doomed()}
        psutil.Process(helper).kill()
        assert not {app.pid, helper} & {pid for pid, _ in tree.starters()}
    finally:
        tree.close()
        app.kill()
        app.wait()


def test_one_look_at_a_time(leave, monkeypatch):
    from localm import procs
    job, _ = leave()
    real, inside, most = procs.Descendants.doomed, [], []

    def doomed(self):
        if self is not job._tree:
            return real(self)
        inside.append(1)
        most.append(len(inside))
        time.sleep(0.1)
        inside.pop()
        return real(self)
    monkeypatch.setattr(procs.Descendants, "doomed", doomed)
    looks = [threading.Thread(target=job._find_left) for _ in range(4)]
    for look in looks:
        look.start()
    for look in looks:
        look.join(60)
    assert len(most) >= 4 and max(most) == 1


def test_the_end_of_a_run_and_of_localm_stops_what_was_left_and_nothing_else(leave):
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], creationflags=QUIET)
    try:
        ends, ends_pid = leave(owner="run1")
        kept, kept_pid = leave(owner="run1")
        other, other_pid = leave(owner="run2")
        bg.get_registry().set_disposition(kept.id, "keep")
        budget = bg.exit_budget_s()
        assert budget >= 3 * 2 * bg._KILL_GRACE, "what was left takes its time at the exit, too"
        assert jobctl.release("run1") == [(ends.id, "killed")]
        assert [_alive(p()[0]) for p in (ends_pid, kept_pid, other_pid)] == [False, True, True]
        assert bg.terminate_all_for_exit() == 2
        assert [_alive(p()[0]) for p in (kept_pid, other_pid)] == [False, False]
        assert stranger.poll() is None, "a program that is not of the coder was ended"
    finally:
        stranger.kill()
        stranger.wait()


def test_a_revoked_key_stops_what_its_command_left(leave):
    job, numbers = leave()
    job.key_hash = "h1"
    assert jobctl.end_key_jobs("h2") == []
    assert jobctl.end_key_jobs("h1") == [(job.id, "killed")]
    assert not _alive(numbers()[0])


def test_a_key_that_ends_elsewhere_stops_what_its_command_left(leave, monkeypatch):
    from localm import auth
    live = [True]
    asked = []
    monkeypatch.setattr(auth, "key_hash_live_checked", lambda h, cuts=None: asked.append(h) or live[0])
    job, numbers = leave()
    job.key_hash = "h1"
    jobctl.KeyWatch(interval=0.05).ensure()
    _until(lambda: len(asked) > 3)
    assert job.active, "a key that still counts stopped the server"
    live[0] = False
    _until(lambda: job.state == "killed")
    assert not _alive(numbers()[0])


def test_a_program_that_ends_by_itself_ends_the_job_and_that_is_told(leave):
    import psutil
    told = []
    listener = lambda job: told.append((job.state, job.left))  # noqa: E731
    bg.add_change_listener(listener)
    try:
        job, numbers = leave()
        _until(lambda: told)
        assert told[0][0] == "done" and told[0][1] >= 1
        psutil.Process(numbers()[0]).kill()
        _until(lambda: told[-1] == ("done", 0))
        assert (job.state, job.active) == ("done", False)
    finally:
        bg.remove_change_listener(listener)


def test_a_program_that_took_the_place_of_the_first_still_counts(leave):
    job, numbers = leave(SHORT)
    first, second = _until(lambda: len(numbers()) == 2 and numbers())
    _until(lambda: not _alive(first))
    time.sleep(2.5 * bg._LEFT_INTERVAL)
    assert job.active, "the second program runs"
    assert job.kill() == "killed"
    assert not _alive(second)


def test_a_stop_while_localm_looks_leaves_nothing(leave, monkeypatch):
    real, looking, go_on = bg.ShellJob._find_left, threading.Event(), threading.Event()

    def slow(self, *args):
        found = real(self, *args)
        if threading.current_thread() is self._watcher:
            looking.set()
            go_on.wait(30)
        return found

    monkeypatch.setattr(bg.ShellJob, "_find_left", slow)
    job, numbers = leave(wait_end=False)
    assert looking.wait(30)
    pid = _until(numbers)[0]
    assert (job.state, job.kill()) == ("running", "killed")
    go_on.set()
    job._watcher.join(30)
    assert not job._watcher.is_alive()
    assert (job.state, job.left, _alive(pid)) == ("killed", 0, False)


def test_a_look_that_fails_is_said_and_the_command_is_through(leave, monkeypatch):
    from localm import procs

    def broken(self):
        raise RuntimeError("no table")

    monkeypatch.setattr(procs.Descendants, "refresh", broken)
    job, numbers = leave()
    try:
        assert (job.status()["state"], job.status()["left"]) == ("done", None)
        assert "RuntimeError" in job._tree_unverified_reason
    finally:
        import psutil
        psutil.Process(numbers()[0]).kill()


def test_a_stop_needs_one_look_and_one_that_cannot_look_says_so(leave, monkeypatch):
    from localm import procs
    job, _ = leave()
    looks, real = [], bg.ShellJob._find_left
    monkeypatch.setattr(bg.ShellJob, "_find_left", lambda self, *args: looks.append(threading.current_thread()) or real(self, *args))
    assert job.kill() == "killed"
    assert looks.count(threading.current_thread()) == 2, "one before the stop and one after it"
    other, numbers = leave()
    import psutil
    monkeypatch.setattr(procs.Descendants, "refresh", lambda self: 1 / 0)
    psutil.Process(numbers()[0]).kill()
    _until(lambda: not _alive(numbers()[0]))
    said = other.kill()
    assert "; its descendants could not be checked (the processes could not be read" in said and other.left is None


def test_a_stop_whose_last_look_fails_says_so(leave, monkeypatch):
    from localm import procs
    job, numbers = leave()
    ended, table = bg.ShellJob._verify_tree_gone, procs.Descendants.refresh

    def verify(self):
        note = ended(self)
        monkeypatch.setattr(procs.Descendants, "refresh", lambda self: 1 / 0)
        return note
    monkeypatch.setattr(bg.ShellJob, "_verify_tree_gone", verify)
    assert "could not be checked (the processes could not be read: ZeroDivisionError)" in job.kill()
    assert job.left is None and not _alive(numbers()[0])
    monkeypatch.setattr(procs.Descendants, "refresh", table)


@pytest.mark.parametrize("opened", ["before the first look", "after it, then a stop", "after it, then a wait"])
def test_a_window_opened_for_the_user_is_not_the_jobs_and_stays(leave, monkeypatch, opened):
    from localm import procs
    if opened == "before the first look":
        monkeypatch.setattr(procs.Descendants, "doomed", lambda self: [])
    job, numbers = leave()
    try:
        if opened != "before the first look":
            assert job.left
            monkeypatch.setattr(procs.Descendants, "doomed", lambda self: [])
        if opened == "after it, then a stop":
            assert job.kill() == "already done"
        _until(lambda: not job.active)
        assert (job.state, job.left, _alive(numbers()[0])) == ("done", 0, True)
    finally:
        import psutil
        psutil.Process(numbers()[0]).kill()


def test_a_command_that_is_through_takes_no_place_and_runs_again(leave, tmp_path):
    first, _ = leave(owner="run1")
    reg = bg.get_registry()
    reg.keep_finished = 0
    assert reg.running("shell") == []
    assert jobctl._same_command(reg, "run1", None, str(tmp_path), "start the server") == (None, False)
    reg.submit(lambda: bg.ShellJob([sys.executable, "-c", ""], tmp_path, label="x"), "shell")
    assert reg.get(first.id) is first, "a job that left something is not dropped from the list"
    assert reg.remove_finished(lambda job: job is first) == []


def test_the_port_of_a_server_that_was_left_is_the_jobs(leave):
    code = ("import os, socket, sys, time; s = socket.create_server(('127.0.0.1', 0)); "
            "open(sys.argv[1], 'a').write(f'{s.getsockname()[1]} '); time.sleep(120)")
    job, numbers = leave(code)
    assert ports.observe(job) == {numbers()[0]: ("127.0.0.1", True)}
    try:
        ports.sample_now(job)
        assert [p["port"] for p in ports.sample_now(job)] == numbers()
        time.sleep(0.5)
        assert job.id in ports.get_sampler().watched(), "nobody looks at its ports any more"
        job.ports = []
        jobctl.LocalJobs().get(job.id, sample_ports=True)
        assert [p["port"] for p in job.ports] == numbers()
        out = tool_check_shell_job(None, job.id)
        assert out.ok and "<state>done</state>" in out.output and "<exit_code>0</exit_code>" in out.output
        assert "a program it started still runs" in out.output
        assert f"http://127.0.0.1:{numbers()[0]}" in out.output and "<lifetime>stops when" in out.output
    finally:
        job.kill()
    assert job.pids == [] and "still runs" not in tool_check_shell_job(None, job.id).output


def test_the_number_follows_what_still_runs(leave):
    import psutil
    job, numbers = leave("import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r, sys.argv[1]], "
                         "creationflags=%d); exec(%r)" % (PROGRAM, QUIET, PROGRAM))
    _until(lambda: len(numbers()) == 2)
    both = _until(lambda: job.left if job.left and job.left > 1 else 0)
    psutil.Process(numbers()[1]).kill()
    _until(lambda: job.left < both)
    assert job.active


def test_a_command_that_is_through_has_no_ports_of_others(tmp_path):
    job = bg.get_registry().submit(lambda: bg.ShellJob([sys.executable, "-c", ""], tmp_path, label="x"), "shell")
    _until(lambda: job.state != "running")
    asked = []
    real, ports.psutil_listening = ports.psutil_listening, lambda pid: asked.append(pid) or {("127.0.0.1", 1)}
    try:
        assert ports.observe(job) == {}
    finally:
        ports.psutil_listening = real
    assert asked == [], "its number may be another program's by now"


def test_the_terminal_calls_it_running(capsys):
    rec = {"id": "job_1", "kind": "shell", "label": "start", "state": "done", "left": 1, "started_at": time.time() - 9,
           "finished_at": time.time() - 8, "result": {"exit_code": 0}, "disposition": "with_run"}
    ended = {**rec, "left": 0}
    assert [jobs_run.runs(r) for r in (rec, ended, {**rec, "left": None}, {"state": "running"})] == [True, False, False, True]
    assert [jobs_cli._state(r) for r in (rec, {**rec, "disposition": "keep"}, ended)] == ["running", "kept", "exited 0"]
    assert [jobs_cli._age(r) for r in (rec, ended)] == ["9s", "1s"]
    assert jobs_cli._order(rec)[0] < jobs_cli._order(ended)[0]
    assert jobs_remote.RemoteJob(rec, None).status()["left"] == 1


def test_bg_lists_it_under_running(leave, capsys):
    from localm.plugins.coder.cli.repl import _handle_command_extended
    leave()
    _handle_command_extended("bg", "", None)
    out = capsys.readouterr().out
    assert "Running" in out and "Finished" not in out


def test_the_watcher_of_a_job_stopped_meanwhile_does_not_look_again(monkeypatch):
    job, looks = bg.BackgroundJob("left"), []
    job.state, job.left = "done", 1
    job._find_left = lambda search=True: looks.append(search) or []
    monkeypatch.setattr(bg, "time", SimpleNamespace(sleep=lambda _seconds: setattr(job, "left", 0), monotonic=time.monotonic))
    job._watch()
    assert looks == []


def test_the_watcher_goes_on_when_a_stop_finds_something_at_last(monkeypatch):
    """While a stop looks, nothing may count as left for a moment: the watcher waits for its end."""
    job, looks, asleep = bg.BackgroundJob("left"), [], threading.Event()
    job.state, job.left = "done", 1
    job._find_left = lambda search=True: looks.append(search) or setattr(job, "left", 0) or []
    monkeypatch.setattr(bg, "time", SimpleNamespace(sleep=lambda _seconds: asleep.set() or time.sleep(0.05), monotonic=time.monotonic))
    watcher = threading.Thread(target=job._watch)
    with job._lock:
        job.left = 0
        watcher.start()
        time.sleep(0.2)
        job.left = 1
    watcher.join(10)
    assert asleep.is_set() and looks and not watcher.is_alive()
