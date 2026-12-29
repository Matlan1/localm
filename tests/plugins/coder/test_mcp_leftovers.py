# SPDX-License-Identifier: AGPL-3.0-or-later
"""
What an MCP server left behind: a program whose starter has gone, found by the
label the server was started with (localm.procs.find_labelled) and ended when
the coder ends. Every process is real and started without a window.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time

import pytest

from localm import procs
from localm.plugins.coder import mcp as mcp_mod
from localm.plugins.coder.mcp import MCPServer, register_mcp_tools
from localm.plugins.coder.tools.registry import TOOL_REGISTRY
from tests.plugins.coder.test_background_left import as_another_job, of_another_job

psutil = pytest.importorskip("psutil")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# The interpreter itself, without a venv launcher in front of it.
_PYTHON = getattr(sys, "_base_executable", None) or sys.executable
_QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}

# argv: the file to write its pid to [, the display socket to connect to].
SLEEPER = textwrap.dedent("""\
    import os, pathlib, socket, sys, time

    if len(sys.argv) > 2:
        display = socket.socket(socket.AF_UNIX)
        display.connect(sys.argv[2])
        display.recv(1)                  # the connection is accepted
    pathlib.Path(sys.argv[1] + ".new").write_text(str(os.getpid()), encoding="utf-8")
    os.replace(sys.argv[1] + ".new", sys.argv[1])
    time.sleep(120)
""")

# argv: the sleeper, then its arguments. Starts it and ends.
BETWEEN = textwrap.dedent("""\
    import os, subprocess, sys

    kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    elif sys.platform == "darwin" and "OWN_SESSION" not in os.environ:
        kwargs["process_group"] = 0          # its own group, the server's session
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, *sys.argv[1:]], **kwargs)
""")

# argv: mode, state folder. A tool call leaves a program behind through a
# go-between that ends at once; "idle" does that a second after the call.
SERVER = textwrap.dedent("""\
    import json, os, pathlib, subprocess, sys, threading, time

    mode, state = sys.argv[1], pathlib.Path(sys.argv[2])
    with open(state / "starts", "a", encoding="utf-8") as f:
        f.write("x\\n")
    first = len((state / "starts").read_text(encoding="utf-8").splitlines()) == 1

    def leave():
        kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL)
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        python = getattr(sys, "_base_executable", None) or sys.executable
        subprocess.run([python, str(state / "between.py"), str(state / "sleeper.py"),
                        str(state / "left")], check=True, **kwargs)

    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        if mid is None:
            continue
        if method == "tools/call" and mode != "idle":
            leave()
            if mode == "crash" and first:
                os._exit(3)
        result = ({"tools": [{"name": "go", "description": "go", "inputSchema": {}}]}
                  if method == "tools/list"
                  else {"content": [{"type": "text", "text": "ok"}]}
                  if method == "tools/call" else {})
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}) + "\\n")
        sys.stdout.flush()
        if method == "tools/call" and mode == "idle":
            threading.Timer(1.0, leave).start()
""")


@pytest.fixture(autouse=True)
def _clean():
    yield
    mcp_mod.stop_pooled_servers()
    for name in ("mcp_s_go", "mcp_t_go"):
        TOOL_REGISTRY.pop(name, None)


def _write_scripts(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in (("server.py", SERVER), ("between.py", BETWEEN), ("sleeper.py", SLEEPER)):
        (folder / name).write_text(text, encoding="utf-8")


def _spec(folder, mode="shell"):
    _write_scripts(folder)
    return {"command": sys.executable, "args": [str(folder / "server.py"), mode, str(folder)]}


def _wait_for(path, seconds=60):
    deadline = time.monotonic() + seconds
    while True:
        try:
            return path.read_text(encoding="utf-8")
        except (FileNotFoundError, PermissionError) as e:
            assert time.monotonic() < deadline, f"{path.name} could not be read: {e}"
        time.sleep(0.05)


def test_wait_for_reads_again_while_the_file_cannot_be_opened(tmp_path, monkeypatch):
    path = tmp_path / "pid"
    path.write_text("7", encoding="utf-8")
    refusals = [PermissionError(13, "in use"), FileNotFoundError(2, "gone")]
    real = type(path).read_text

    def read(self, *args, **kw):
        if refusals:
            raise refusals.pop()
        return real(self, *args, **kw)
    monkeypatch.setattr(type(path), "read_text", read)
    assert _wait_for(path, seconds=10) == "7" and not refusals


def _wait_until_unlisted(pid, seconds=30):
    """Wait until the system no longer lists the ended process *pid*."""
    deadline = time.monotonic() + seconds
    while pid in procs._table():
        assert time.monotonic() < deadline, f"the ended process {pid} is still listed"
        time.sleep(0.02)


def _left(folder):
    """The key of the program a server left behind, once its starter is gone."""
    key = procs.key_of(int(_wait_for(folder / "left")))
    assert key is not None, "the program the server left is not running"
    if sys.platform == "win32":
        _wait_until_unlisted(procs._table()[key[0]][0])
    return key


def _record_nothing(monkeypatch, server):
    """Keep what *server* starts from now on unknown to its process tree."""
    monkeypatch.setattr(server, "_record_descendants", lambda: None)


def _gone(key, seconds=10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        now = procs.key_of(key[0])
        if now != key:
            return True
        try:
            if psutil.Process(key[0]).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def _kill(key):
    if key and procs.key_of(key[0]) == key:
        try:
            psutil.Process(key[0]).kill()
        except psutil.NoSuchProcess:
            pass


class _Orphan:
    """A sleeper whose starter has ended: ``root`` is the starter's key, ``key``
    the sleeper's."""

    def __init__(self, folder, label=None, display=None):
        _write_scripts(folder)
        env = dict(os.environ)
        env.pop(procs.LABEL_ENV, None)
        for each in [label] if isinstance(label, str) else label or []:
            procs.add_label(env, each)
        out = folder / "orphan"
        out.unlink(missing_ok=True)
        extra = [str(display)] if display else []
        # The starter waits on its input, so its key can be read while it runs.
        go = subprocess.Popen(
            [_PYTHON, "-c", BETWEEN + "sys.stdin.read()\n", str(folder / "sleeper.py"),
             str(out), *extra],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            env=env, creationflags=_NO_WINDOW)
        try:
            pid = int(_wait_for(out))
            self.root = procs.key_of(go.pid)
            self.key = procs.key_of(pid)
        finally:
            go.stdin.close()
            go.wait(timeout=30)
        _wait_until_unlisted(go.pid)
        assert self.root and self.key


@pytest.fixture
def orphans(tmp_path):
    made = []

    def make(label=None, display=None, folder="o"):
        made.append(_Orphan(tmp_path / f"{folder}{len(made)}", label, display))
        return made[-1]

    yield make
    for orphan in made:
        _kill(orphan.key)


def _found(roots, limit=30.0):
    found, unread = procs.find_labelled(
        {label: key[1] for label, key in roots.items()}, set(), limit)
    return {label: sorted(keys) for label, keys in found.items()}, unread


def _expect(found, programs):
    """*found* names, for each label of *programs*, its program and besides it only
    that program's own children (on Windows its console host)."""
    assert set(found) == set(programs), found
    for label, orphan in programs.items():
        assert orphan.key in found[label], found
        for pid, _ in set(found[label]) - {orphan.key}:
            child = psutil.Process(pid)
            assert child.ppid() == orphan.key[0], (child.name(), pid, found)


# ------------------------------------------------------------------ #
#  Reading the labels                                                 #
# ------------------------------------------------------------------ #

def test_a_labelled_program_is_found(orphans):
    label = procs.new_label()
    orphan = orphans(label)
    _expect(_found({label: orphan.root})[0], {label: orphan})


def test_an_unlabelled_program_is_not(orphans):
    orphan = orphans()
    assert _found({procs.new_label(): orphan.root})[0] == {}


def _count_reads(monkeypatch):
    read = []
    real = psutil.Process.environ

    def environ(self):
        read.append(self.pid)
        return real(self)

    monkeypatch.setattr(psutil.Process, "environ", environ)
    return read


def test_a_program_older_than_the_server_is_never_read(orphans, monkeypatch):
    label = procs.new_label()
    older = orphans(label)
    newer = orphans(label)
    read = _count_reads(monkeypatch)
    found, _ = _found({label: newer.root})
    assert older.key[0] not in read and older.key not in found[label]
    _expect(found, {label: newer})


def test_a_program_of_another_user_is_never_read(orphans, monkeypatch):
    label = procs.new_label()
    orphan = orphans(label)
    real = psutil.Process.username
    monkeypatch.setattr(
        psutil.Process, "username",
        lambda self: "someone else" if self.pid == orphan.key[0] else real(self))
    read = _count_reads(monkeypatch)
    found, _ = _found({label: orphan.root})
    assert orphan.key not in found.get(label, [])
    assert orphan.key[0] not in read


def test_a_pid_taken_over_during_the_read_is_not_returned(orphans, monkeypatch):
    label = procs.new_label()
    orphan = orphans(label)
    with monkeypatch.context() as patched:
        patched.setattr(procs, "key_of", lambda pid: (pid, "another start"))
        assert _found({label: orphan.root})[0] == {}


def test_one_pass_finds_the_programs_of_two_servers(orphans):
    one, two = procs.new_label(), procs.new_label()
    first, second = orphans(one), orphans(two)
    found, _ = _found({one: first.root, two: second.root})
    _expect(found, {one: first, two: second})


def test_an_inner_label_keeps_the_outer_one(orphans):
    outer, inner = procs.new_label(), procs.new_label()
    orphan = orphans([outer, inner])
    _expect(_found({outer: orphan.root})[0], {outer: orphan})
    _expect(_found({inner: orphan.root})[0], {inner: orphan})


def test_the_limit_names_what_was_not_read(orphans):
    label = procs.new_label()
    orphan = orphans(label)
    found, unread = _found({label: orphan.root}, limit=0)
    assert found == {} and orphan.key[0] in [pid for pid, _ in unread]


def test_without_psutil_nothing_is_found_and_it_is_said_once(orphans, monkeypatch, caplog):
    label = procs.new_label()
    orphan = orphans(label)
    monkeypatch.setattr(procs, "_SAID_NO_PSUTIL", False)
    with monkeypatch.context() as patched, caplog.at_level("WARNING", logger="localm"):
        patched.setitem(sys.modules, "psutil", None)
        for _ in range(2):
            assert procs.find_labelled({label: orphan.root[1]}, set()) == ({}, [])
    assert caplog.text.count("psutil cannot be used") == 1


# ------------------------------------------------------------------ #
#  What was opened for the user, on Linux                             #
# ------------------------------------------------------------------ #

linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="the display check is Linux only")


@pytest.fixture
def display(monkeypatch):
    """A socket that stands for a Wayland display, accepting as a compositor does."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    made = []

    def serve(server):
        while True:
            try:
                connection, _ = server.accept()
                made.append(connection)
                connection.sendall(b"x")
            except OSError:
                return

    def make(name="wayland-test"):
        path = os.path.join(tempfile.mkdtemp(prefix="lm"), name)
        server = socket.socket(socket.AF_UNIX)
        server.bind(path)
        server.listen(8)
        made.append(server)
        threading.Thread(target=serve, args=(server,), daemon=True).start()
        return path

    yield make
    for made_socket in made:
        made_socket.close()


def _doomed(orphan):
    tree = procs.Descendants(orphan.root, session=0)
    tree.adopt([orphan.key])
    try:
        return [key for key in tree.doomed() if key == orphan.key]
    finally:
        tree.close()


@linux_only
def test_a_program_connected_to_the_display_stays(orphans, display):
    assert _doomed(orphans(display=display())) == []


@linux_only
def test_a_detached_program_without_a_display_is_ended(orphans, display):
    display()
    orphan = orphans()
    assert _doomed(orphan) == [orphan.key]


@linux_only
def test_a_custom_wayland_socket_name_counts(orphans, display, monkeypatch):
    path = display("compositor-7")
    monkeypatch.setenv("WAYLAND_DISPLAY", path)
    assert _doomed(orphans(display=path)) == []


@linux_only
def test_with_a_forwarded_display_a_program_in_its_own_session_stays(orphans, display,
                                                                     monkeypatch):
    display()
    orphan = orphans()
    monkeypatch.setenv("DISPLAY", "localhost:10.0")
    tree = procs.Descendants(orphan.root, session=os.getsid(0))
    tree.adopt([orphan.key])
    assert orphan.key not in tree.doomed()


@linux_only
def test_without_the_kernel_answer_a_program_in_its_own_session_stays(orphans, monkeypatch):
    orphan = orphans()
    monkeypatch.setattr(procs, "_displayed", lambda pids: None)
    tree = procs.Descendants(orphan.root, session=os.getsid(0))
    tree.adopt([orphan.key])
    assert orphan.key not in tree.doomed()


# ------------------------------------------------------------------ #
#  Servers                                                            #
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("mode", ["shell", "idle"])
def test_stop_ends_what_a_shell_left_behind(tmp_path, mode):
    server = MCPServer.from_spec("s", _spec(tmp_path, mode), tmp_path)
    server.start()
    left = None
    try:
        assert server.call_tool("go", {}).ok
        left = _left(tmp_path)
        server.stop()
        assert _gone(left), "what the server left behind outlived stop()"
    finally:
        server.stop()
        _kill(left)


def test_a_windowed_leftover_stays(tmp_path, monkeypatch):
    server = MCPServer.from_spec("s", _spec(tmp_path), tmp_path)
    server.start()
    left = None
    try:
        assert server.call_tool("go", {}).ok
        left = _left(tmp_path)
        if sys.platform == "win32":
            monkeypatch.setattr(procs, "_win_windows", lambda: {left[0]})
        elif sys.platform == "darwin":
            pytest.skip("on macOS a window is not what keeps a program")
        else:
            monkeypatch.setattr(procs, "_displayed", lambda pids: {left[0]} & set(pids))
        server.stop()
        assert procs.key_of(left[0]) == left, "a program opened for the user was ended"
    finally:
        server.stop()
        _kill(left)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no sessions of this kind")
def test_where_sessions_decide_a_program_in_a_session_of_its_own_stays(tmp_path, monkeypatch):
    monkeypatch.setattr(procs, "_displayed", lambda pids: None)
    spec = {**_spec(tmp_path), "env": {"OWN_SESSION": "1"}}
    server = MCPServer.from_spec("s", spec, tmp_path)
    server.start()
    left = None
    try:
        assert server.call_tool("go", {}).ok
        left = _left(tmp_path)
        server.stop()
        assert procs.key_of(left[0]) == left, "a program in its own session was ended"
    finally:
        server.stop()
        _kill(left)


def test_a_restart_reads_nothing_and_keeps_what_was_left(tmp_path, monkeypatch):
    server = MCPServer.from_spec("s", _spec(tmp_path, "crash"), tmp_path)
    server.start()
    _record_nothing(monkeypatch, server)
    left = None
    try:
        assert not server.call_tool("go", {}).ok
        left = _left(tmp_path)
        read = []
        real = procs.find_labelled
        monkeypatch.setattr(procs, "find_labelled",
                            lambda *a, **k: (None if of_another_job() else read.append(1)) or real(*a, **k))
        as_another_job(lambda: procs.find_labelled({}, ()))
        (tmp_path / "left").unlink()
        assert server.call_tool("go", {}).ok
        second = _left(tmp_path)
        assert not read and procs.key_of(left[0]) == left, "a restart ended what was left"
        server.stop()
        assert _gone(left) and _gone(second), "what an earlier run left outlived stop()"
    finally:
        server.stop()
        _kill(left)


def test_an_exit_reads_once_for_all_servers(tmp_path, monkeypatch):
    calls = []
    real = procs.end_labelled
    monkeypatch.setattr(procs, "end_labelled",
                        lambda roots, limit=procs.SCAN_LIMIT_S:
                        (None if of_another_job() else calls.append(len(roots))) or real(roots, limit))
    as_another_job(lambda: procs.end_labelled({}))
    servers = {name: _spec(tmp_path / name) for name in ("s", "t")}
    names, warnings = register_mcp_tools(tmp_path, servers=servers)
    assert sorted(names) == ["mcp_s_go", "mcp_t_go"] and not warnings
    left = []
    try:
        for name in ("s", "t"):
            assert TOOL_REGISTRY[f"mcp_{name}_go"].fn(tmp_path).ok
            left.append(_left(tmp_path / name))
        mcp_mod.stop_pooled_servers()
        assert calls == [2]
        assert all(_gone(k) for k in left)
    finally:
        for key in left:
            _kill(key)


def test_stop_names_what_it_could_not_read_and_the_log_does_not(tmp_path, monkeypatch,
                                                                capsys, caplog):
    server = MCPServer.from_spec("s", _spec(tmp_path), tmp_path)
    server.start()
    _record_nothing(monkeypatch, server)
    left = None
    try:
        assert server.call_tool("go", {}).ok
        left = _left(tmp_path)
        monkeypatch.setattr(procs, "SCAN_LIMIT_S", 0.0)
        monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
        with caplog.at_level("DEBUG", logger="localm"):
            server.stop()
        said = capsys.readouterr().err
        assert "Not checked within 0 s: " in said and f"(pid {left[0]})" in said
        assert str(left[0]) not in caplog.text
    finally:
        _kill(left)


def test_names_are_printed_only_to_a_terminal(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False, raising=False)
    mcp_mod._say("Still running: {}", [(4321, "program.exe")])
    assert capsys.readouterr().err == "Still running: 1 program(s)\n"
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True, raising=False)
    mcp_mod._say("Still running: {}", [(4321, "program.exe")])
    assert capsys.readouterr().err == "Still running: program.exe (pid 4321)\n"


CODER = textwrap.dedent("""\
    import json, os, pathlib, sys, time
    from localm import procs
    from localm.plugins.coder.mcp import pooled_server

    state = pathlib.Path(sys.argv[2])
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert pooled_server("s", spec, state).call_tool("go", {}).ok
    while not any(e.purpose == procs.WATCHER_MODULE
                  for e in procs.descendants(procs.current())):
        time.sleep(0.05)
    (state / "ready.new").write_text(str(os.getpid()), encoding="utf-8")
    os.replace(state / "ready.new", state / "ready")
    time.sleep(120)
""")

# What an update runs, limited to the processes named on the command line.
ENDER = textwrap.dedent("""\
    import sys
    from localm import procs

    targets = {int(p) for p in sys.argv[1].split(",")}
    procs.end_others(timeout=20.0,
                     spare=lambda entries: [e for e in entries if e.pid not in targets])
""")


def _start_coder(tmp_path):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_spec(tmp_path)), encoding="utf-8")
    with open(tmp_path / "coder.log", "wb") as log:
        return subprocess.Popen(
            [sys.executable, "-P", "-c", CODER, str(spec_file), str(tmp_path)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, creationflags=_NO_WINDOW)


def test_a_coder_that_exits_ends_what_was_left(tmp_path):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_spec(tmp_path)), encoding="utf-8")
    # Calls the tool, waits until what was left behind has said who it is, then ends.
    # The watcher is not told the label, so only the coder's own exit can end it.
    code = ("from localm.plugins.coder import mcp\n"
            "mcp.WATCHER.label = lambda *a: None\n"
            + CODER.split("while not any")[0]
            + 'while not (state / "left").exists():\n    time.sleep(0.05)\n')
    left = None
    try:
        with open(tmp_path / "coder.log", "wb") as log:
            done = subprocess.run(
                [sys.executable, "-P", "-c", code, str(spec_file), str(tmp_path)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=90,
                creationflags=_NO_WINDOW)
        assert done.returncode == 0, (tmp_path / "coder.log").read_text(errors="replace")
        left = procs.key_of(int(_wait_for(tmp_path / "left")))
        assert left is None or _gone(left, seconds=40), "what was left outlived the coder"
    finally:
        _kill(left)


def test_a_killed_coder_ends_what_was_left(tmp_path):
    coder = _start_coder(tmp_path)
    left = None
    try:
        pid = int(_wait_for(tmp_path / "ready"))
        left = _left(tmp_path)
        psutil.Process(pid).kill()
        coder.wait(timeout=30)
        assert _gone(left, seconds=40), "what was left outlived a killed coder"
    finally:
        coder.kill()
        coder.wait(timeout=10)
        _kill(left)


def test_an_update_ends_what_was_left_through_the_watcher(tmp_path):
    ender = tmp_path / "ender.py"
    ender.write_text(ENDER, encoding="utf-8")
    coder = _start_coder(tmp_path)
    left, tree = None, []
    try:
        pid = int(_wait_for(tmp_path / "ready"))
        left = _left(tmp_path)
        tree = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
        targets = ",".join(str(t) for t in {coder.pid, *(p.pid for p in tree)})
        done = subprocess.run([sys.executable, str(ender), targets], stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=90,
                              creationflags=_NO_WINDOW)
        assert done.returncode == 0, done.stdout + done.stderr
        assert _gone(left, seconds=20), "what was left outlived the update"
    finally:
        coder.kill()
        coder.wait(timeout=10)
        for process in tree:
            if process.is_running():
                process.kill()
        _kill(left)


def test_the_label_is_set_only_on_what_a_server_starts(tmp_path, monkeypatch):
    from localm.config import user_command_env
    monkeypatch.delenv(procs.LABEL_ENV, raising=False)
    started = []
    server = MCPServer.from_spec("s", _spec(tmp_path), tmp_path)
    server.start()
    try:
        started = psutil.Process().children(recursive=True)
        labelled = []
        for process in started:
            try:
                if server._label in process.environ().get(procs.LABEL_ENV, ""):
                    labelled.append(" ".join(process.cmdline()))
            except psutil.Error:
                continue
        assert labelled and not any(procs.WATCHER_MODULE in line for line in labelled)
        assert procs.LABEL_ENV not in os.environ
        assert procs.LABEL_ENV not in user_command_env()
    finally:
        server.stop()


def test_the_limits_stay_in_order():
    from localm.update_mechanism import applier
    ending = 1.0      # the grace Descendants.end gives, before and after the reading
    assert ending + procs.SCAN_LIMIT_S + ending < procs._WATCHER_GRACE_S
    assert procs._WATCHER_GRACE_S <= 0.7 * applier.END_S
    assert mcp_mod._STOP_BUDGET >= mcp_mod._STOP_GRACE + procs.SCAN_LIMIT_S
