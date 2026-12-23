# SPDX-License-Identifier: AGPL-3.0-or-later
"""
The time limits, crash handling and process-tree end of the coder's MCP servers,
with real stand-in servers as child processes. No child opens a window.
"""

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from localm import procs
from localm.plugins.coder import mcp as mcp_mod
from localm.plugins.coder.mcp import MCPError, MCPServer, register_mcp_tools
from localm.plugins.coder.tools import TOOL_REGISTRY

from .mcp_terminal import Terminal

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# argv: mode, state folder. The folder takes "starts" (one line per start) and
# "child" (the pid of the process the server started).
SERVER = textwrap.dedent("""\
    import json, os, pathlib, subprocess, sys, time

    mode, state = sys.argv[1], pathlib.Path(sys.argv[2])
    if sys.platform != "win32":
        import signal
        signal.signal(signal.SIGHUP, signal.SIG_IGN)   # inherited by the child
    with open(state / "starts", "a", encoding="utf-8") as f:
        f.write("x\\n")
    first = len((state / "starts").read_text(encoding="utf-8").splitlines()) == 1

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    def start_child(detached):
        kwargs = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                  "stderr": subprocess.DEVNULL}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | (
                subprocess.CREATE_NEW_PROCESS_GROUP if detached else 0)
        elif detached == "session":
            kwargs["start_new_session"] = True
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                 **kwargs)
        (state / "child").write_text(str(child.pid), encoding="utf-8")

    (state / "server").write_text(str(os.getpid()), encoding="utf-8")
    second_delay = 1.0 if mode == "crash_once_slow" and not first else 0

    def seen(method):
        with open(state / "methods", "a", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {method}\\n")

    if mode == "hang_start:stays":
        start_child(False)

    if mode == "exit_at_start":
        sys.stderr.write("no licence\\n")
        sys.exit(4)

    for line in sys.stdin:
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        seen(method)
        if mode in ("silent_start", "hang_start:stays"):
            continue
        if method == "initialize":
            time.sleep(second_delay)
            if mode.startswith("child"):
                start_child({"child": False, "child_detached": True,
                             "child_session": "session"}[mode.split(":")[0]])
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
                {"name": "go", "description": "go", "inputSchema": {}}]}})
            if mode == "stops_reading":
                start_child(False)
                time.sleep(120)
            if mode == "exit_idle" and first:
                time.sleep(0.5)
                os._exit(5)
        elif method == "tools/call":
            if mode == "crash_with_child" and first:
                start_child(False)
                os._exit(3)
            if mode == "crash_once_slow" and first:
                os._exit(3)
            if mode == "close_output" and first:
                os.close(1)
                time.sleep(120)
            if mode == "crash_once" and first:
                sys.stderr.write("segfault in plugin\\n")
                sys.stderr.flush()
                os._exit(3)
            if mode == "crash_output_held" and first:
                held = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(15)"],
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                (state / "child").write_text(str(held.pid), encoding="utf-8")
                os._exit(3)
            if mode == "slow_call":
                time.sleep(30)
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "went"}], "isError": False}})
    if mode.endswith(":stays"):
        time.sleep(120)
""")


@pytest.fixture(autouse=True)
def _no_pool_left():
    mcp_mod.stop_pooled_servers()
    yield
    mcp_mod.stop_pooled_servers()
    TOOL_REGISTRY.pop("mcp_s_go", None)


def _spec(tmp_path, mode, **limits):
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    return {"command": sys.executable, "args": [str(script), mode, str(tmp_path)],
            **limits}


def _starts(tmp_path):
    return len((tmp_path / "starts").read_text(encoding="utf-8").splitlines())


def _child_key(tmp_path):
    key = procs.key_of(int(_wait_for(tmp_path / "child")))
    assert key is not None, "the stand-in server's child is not running"
    return key


def _gone(key, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if procs.key_of(key[0]) != key:
            return True
        time.sleep(0.05)
    return False


def _end(key):
    if procs.key_of(key[0]) == key:
        procs._end(procs.Entry(*key, "tool"), True)


# ------------------------------------------------------------------ #
#  Limits                                                             #
# ------------------------------------------------------------------ #

def test_the_start_limit_is_named_with_the_key_that_raises_it(tmp_path):
    server = MCPServer.from_spec("s", _spec(tmp_path, "silent_start", startup_timeout=1),
                                 tmp_path)
    started = time.monotonic()
    with pytest.raises(MCPError) as exc:
        server.start()
    assert time.monotonic() - started < 15
    text = str(exc.value)
    assert "start limit of 1s" in text and "startup_timeout = <seconds>" in text
    assert "[mcp.servers.s]" in text
    assert not server.alive


def test_the_tool_limit_is_named_with_the_key_that_raises_it(tmp_path):
    server = MCPServer.from_spec("s", _spec(tmp_path, "slow_call", tool_timeout=1), tmp_path)
    server.start()
    try:
        res = server.call_tool("go", {})
    finally:
        server.stop()
    assert not res.ok
    assert "tool limit of 1s" in res.output and "tool_timeout = <seconds>" in res.output


@pytest.mark.parametrize("key", ["startup_timeout", "tool_timeout"])
@pytest.mark.parametrize("value", ["90", 0, -5, True, float("inf"), [1]])
def test_a_limit_that_is_not_a_positive_number_starts_nothing(tmp_path, key, value):
    server = MCPServer.from_spec("s", _spec(tmp_path, "ok", **{key: value}), tmp_path)
    with pytest.raises(MCPError, match=key):
        server.start()
    assert not (tmp_path / "starts").exists()


def test_the_limits_are_part_of_the_pool_key(tmp_path):
    base = {"command": "c"}
    keys = {mcp_mod._spec_key("s", spec, tmp_path) for spec in (
        base, {**base, "startup_timeout": 5}, {**base, "tool_timeout": 5})}
    assert len(keys) == 3


# ------------------------------------------------------------------ #
#  A server that exits                                                #
# ------------------------------------------------------------------ #

def _register(tmp_path, mode, **kwargs):
    names, warnings = register_mcp_tools(tmp_path, servers={"s": _spec(tmp_path, mode)},
                                         **kwargs)
    assert (names, warnings) == (["mcp_s_go"], [])
    return TOOL_REGISTRY["mcp_s_go"]


@pytest.mark.parametrize("mode", ["crash_once", "crash_output_held"])
def test_a_crash_is_reported_at_once_and_the_next_call_starts_the_server(tmp_path, mode):
    tool = _register(tmp_path, mode)
    started = time.monotonic()
    crashed = tool.fn(tmp_path)
    assert time.monotonic() - started < 10, "the crash waited out a limit"
    assert not crashed.ok and "exited with code 3" in crashed.output
    if mode == "crash_once":
        assert "segfault in plugin" in crashed.output
    again = tool.fn(tmp_path)
    assert again.ok and again.output == "went", again.output
    assert _starts(tmp_path) == 2


def test_a_later_session_keeps_the_tools_of_a_server_that_exited(tmp_path):
    tool = _register(tmp_path, "crash_once")
    assert not tool.fn(tmp_path).ok
    assert _register(tmp_path, "crash_once") is tool
    assert tool.fn(tmp_path).ok


def test_a_server_that_exits_during_start_says_so_at_once(tmp_path):
    server = MCPServer.from_spec("s", _spec(tmp_path, "exit_at_start"), tmp_path)
    started = time.monotonic()
    with pytest.raises(MCPError) as exc:
        server.start()
    assert time.monotonic() - started < 10
    assert "exited with code 4" in str(exc.value) and "no licence" in str(exc.value)


class _Heard:
    def __init__(self):
        self.messages = []

    def hear(self, message):
        self.messages.append(message)


def test_an_exit_between_calls_is_reported_when_it_happens(tmp_path):
    heard = _Heard()
    tool = _register(tmp_path, "exit_idle", on_exit=heard.hear)
    deadline = time.monotonic() + 20
    while not heard.messages and time.monotonic() < deadline:
        time.sleep(0.05)
    assert heard.messages and "exited on its own (exit code 5)" in heard.messages[0]
    assert tool.fn(tmp_path).ok


def test_a_server_the_coder_stops_is_not_reported_as_exited(tmp_path):
    heard = _Heard()
    _register(tmp_path, "ok", on_exit=heard.hear)
    mcp_mod.stop_pooled_servers()
    time.sleep(0.5)
    assert heard.messages == []


# ------------------------------------------------------------------ #
#  What a server started                                              #
# ------------------------------------------------------------------ #

@pytest.mark.parametrize("mode", ["child", "child:stays", "child_detached"])
def test_stop_ends_what_the_server_started(tmp_path, mode):
    server = MCPServer.from_spec("s", _spec(tmp_path, mode), tmp_path)
    server.start()
    child = _child_key(tmp_path)
    try:
        server.stop()
        assert _gone(child), "the server's child outlived stop()"
    finally:
        _end(child)


def test_stop_leaves_a_program_opened_for_the_user(tmp_path, monkeypatch):
    mode = "child" if sys.platform == "win32" else "child_session"
    server = MCPServer.from_spec("s", _spec(tmp_path, mode), tmp_path)
    server.start()
    child = _child_key(tmp_path)
    try:
        if sys.platform == "win32":
            monkeypatch.setattr(procs, "_win_windows", lambda: {child[0]})
        elif sys.platform.startswith("linux"):
            monkeypatch.setattr(procs, "_displayed", lambda pids: {child[0]} & set(pids))
        server.stop()
        assert not _gone(child, seconds=2), "a program that shows a window was ended"
    finally:
        _end(child)


# The coder here is a process of its own that starts the server and then waits
# to be killed or to have its terminal closed. It runs no code of its own at
# either. The server ignores the closing of its input.
CODER = textwrap.dedent("""\
    import json, os, pathlib, sys, time
    from localm.plugins.coder.mcp import pooled_server

    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    server = pooled_server("s", spec, pathlib.Path(sys.argv[2]))
    ready = pathlib.Path(sys.argv[3])
    ready.with_suffix(".new").write_text(str(server._proc.pid), encoding="utf-8")
    os.replace(ready.with_suffix(".new"), ready)
    time.sleep(120)
""")


def _coder_argv(tmp_path):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_spec(tmp_path, "child:stays")), encoding="utf-8")
    return [sys.executable, "-P", "-c", CODER, str(spec_file), str(tmp_path),
            str(tmp_path / "ready")]


def _server_and_child(tmp_path, running):
    deadline = time.monotonic() + 60
    ready = tmp_path / "ready"
    while not ready.exists():
        assert running() and time.monotonic() < deadline, "the coder did not get ready"
        time.sleep(0.1)
    keys = [procs.key_of(int(ready.read_text(encoding="utf-8"))), _child_key(tmp_path)]
    assert all(keys)
    return keys


def test_a_killed_coder_leaves_nothing_behind(tmp_path):
    with open(tmp_path / "coder.log", "wb") as log:
        coder = subprocess.Popen(_coder_argv(tmp_path), stdout=log, stderr=log,
                                 creationflags=_NO_WINDOW)
    keys = []
    try:
        keys = _server_and_child(tmp_path, lambda: coder.poll() is None)
        coder.kill()
        coder.wait(timeout=10)
        assert all(_gone(k, seconds=40) for k in keys), "a process outlived the killed coder"
    finally:
        coder.kill()
        coder.wait(timeout=10)
        for key in keys:
            if key:
                _end(key)


def test_closing_the_terminal_leaves_nothing_behind(tmp_path):
    """The user closes the terminal window `localm coder` runs in."""
    coder = Terminal(_coder_argv(tmp_path))
    keys = []
    try:
        keys = _server_and_child(tmp_path, lambda: not coder.ended(0))
        coder.close()
        assert coder.ended(30), "the program outlived its terminal"
        assert all(_gone(k, seconds=40) for k in keys), "a process outlived the terminal"
    finally:
        coder.kill()
        for key in keys:
            if key:
                _end(key)


def test_stopping_does_not_wait_for_a_server_that_is_still_starting(tmp_path):
    import threading
    spec = _spec(tmp_path, "silent_start", startup_timeout=60)
    failures = []

    def start():
        try:
            mcp_mod.pooled_server("s", spec, tmp_path)
        except MCPError as e:
            failures.append(str(e))

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not (tmp_path / "starts").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    began = time.monotonic()
    mcp_mod.stop_pooled_servers()
    thread.join(20)
    assert time.monotonic() - began < 20 and not thread.is_alive()
    assert failures


def test_the_server_exit_path_stops_the_pooled_servers(monkeypatch):
    from localm.plugins.coder import sessions
    calls = []
    monkeypatch.setattr(mcp_mod, "stop_pooled_servers", lambda: calls.append(1))
    sessions.close_all_for_exit(timeout_s=1, lesson_timeout_s=0)
    assert calls == [1]


# ------------------------------------------------------------------ #
#  Starts, stops and calls that overlap                               #
# ------------------------------------------------------------------ #

CODER_STARTING = textwrap.dedent("""\
    import json, pathlib, sys
    from localm.plugins.coder.mcp import pooled_server

    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    pooled_server("s", spec, pathlib.Path(sys.argv[2]))
""")


def _wait_for(path, seconds=60):
    deadline = time.monotonic() + seconds
    while not (path.exists() and path.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, f"{path.name} never appeared"
        time.sleep(0.05)
    return path.read_text(encoding="utf-8")


def test_a_coder_killed_while_a_server_is_starting_leaves_nothing_behind(tmp_path):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_spec(tmp_path, "hang_start:stays")), encoding="utf-8")
    with open(tmp_path / "coder.log", "wb") as log:
        coder = subprocess.Popen(
            [sys.executable, "-P", "-c", CODER_STARTING, str(spec_file), str(tmp_path)],
            stdout=log, stderr=log, creationflags=_NO_WINDOW)
    keys = []
    try:
        _wait_for(tmp_path / "child")
        keys = [procs.key_of(int(_wait_for(tmp_path / "server"))), _child_key(tmp_path)]
        assert all(keys)
        coder.kill()
        coder.wait(timeout=10)
        assert all(_gone(k, seconds=40) for k in keys), "a process outlived the killed coder"
    finally:
        coder.kill()
        coder.wait(timeout=10)
        for key in keys:
            if key:
                _end(key)


def test_stop_ends_a_server_that_no_longer_reads_a_large_call(tmp_path):
    import threading
    server = MCPServer.from_spec("s", _spec(tmp_path, "stops_reading"), tmp_path)
    server.start()
    child = _child_key(tmp_path)
    results = []
    caller = threading.Thread(
        target=lambda: results.append(server.call_tool("go", {"text": "x" * 4_000_000})),
        daemon=True)
    try:
        caller.start()
        time.sleep(1)
        began = time.monotonic()
        server.stop()
        assert time.monotonic() - began < 10, "stop() waited on the blocked write"
        assert _gone(child)
        caller.join(20)
        assert results and not results[0].ok
    finally:
        _end(child)


def test_a_call_made_while_the_server_is_restarting_waits_for_it(tmp_path):
    import threading
    tool = _register(tmp_path, "crash_once_slow")
    assert not tool.fn(tmp_path).ok
    results = []
    threads = [threading.Thread(target=lambda: results.append(tool.fn(tmp_path)), daemon=True)
               for _ in range(2)]
    threads[0].start()
    time.sleep(0.3)
    threads[1].start()
    for thread in threads:
        thread.join(30)
    assert [r.output for r in results] == ["went", "went"], [r.output for r in results]
    lines = (tmp_path / "methods").read_text(encoding="utf-8").split("\n")
    second = [line.split()[1] for line in lines
              if line and line.split()[0] != lines[0].split()[0]]
    assert second[:3] == ["initialize", "notifications/initialized", "tools/list"], second
    assert _starts(tmp_path) == 2


def test_a_stopped_server_is_not_started_again_by_a_waiting_call(tmp_path):
    server = MCPServer.from_spec("s", _spec(tmp_path, "ok"), tmp_path)
    server.start()
    server.stop()
    with pytest.raises(MCPError, match="was stopped"):
        server.ensure_started(revive=False)
    assert _starts(tmp_path) == 1


def test_a_registration_under_way_starts_nothing_after_the_pool_is_stopped(tmp_path):
    import threading
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    servers = {"a": _spec(first, "silent_start"), "b": _spec(second, "ok")}
    done = []
    thread = threading.Thread(
        target=lambda: done.append(register_mcp_tools(tmp_path, servers=servers)), daemon=True)
    thread.start()
    _wait_for(first / "methods")
    mcp_mod.stop_pooled_servers()
    thread.join(30)
    assert done and done[0][0] == []
    assert not (second / "starts").exists() and mcp_mod._POOL == {}


@pytest.mark.parametrize("mode", ["crash_with_child", "crash_output_held"])
def test_what_a_crashed_server_left_behind_is_ended(tmp_path, mode):
    server = MCPServer.from_spec("s", _spec(tmp_path, mode), tmp_path)
    server.start()
    child = None
    try:
        assert not server.call_tool("go", {}).ok
        _wait_for(tmp_path / "child")
        child = procs.key_of(int((tmp_path / "child").read_text(encoding="utf-8")))
        assert child is not None, "the child did not outlive the crash"
        server.stop()
        assert _gone(child), "what the crashed server started outlived stop()"
    finally:
        server.stop()
        if child:
            _end(child)


def test_a_server_that_closes_its_output_is_started_again(tmp_path):
    spec = _spec(tmp_path, "close_output")
    # Without a venv launcher, which holds the pipe open too.
    spec["command"] = getattr(sys, "_base_executable", sys.executable)
    server = MCPServer.from_spec("s", spec, tmp_path)
    server.start()
    try:
        began = time.monotonic()
        assert not server.call_tool("go", {}).ok
        assert server.call_tool("go", {}).ok
        assert time.monotonic() - began < 30
    finally:
        server.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="batch files are Windows only")
def test_a_batch_file_server_answers_a_call(tmp_path):
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    batch = tmp_path / "q dir (x86)" / "srv.cmd"
    batch.parent.mkdir()
    batch.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n',
                     encoding="utf-8", newline="")
    server = MCPServer("s", str(batch), ["ok", str(tmp_path)], cwd=tmp_path)
    server.start()
    try:
        assert server.call_tool("go", {}).output == "went"
    finally:
        server.stop()


class _Pipe:
    def __init__(self):
        self.lines = []

    def write(self, text):
        self.lines.append(text.strip())

    def flush(self):
        pass


class _FakeWatcher:
    def __init__(self, *args, **kwargs):
        self.stdin, self.stderr, self.dead = _Pipe(), None, False
        made.append(self)

    def poll(self):
        return 1 if self.dead else None


made: list = []


def test_a_watcher_that_died_is_replaced_and_told_everything_again(monkeypatch):
    from localm.plugins.coder import mcp_watch
    made.clear()
    monkeypatch.setattr(mcp_watch.subprocess, "Popen", _FakeWatcher)
    watcher = mcp_watch.Watcher()
    one = procs.Descendants((1111, "10"), session=0)
    two = procs.Descendants((2222, "20"), session=0)
    one.members.add((1112, "11"))
    watcher.report(one)
    watcher.report(two)
    made[0].dead = True
    watcher.report(two)
    assert len(made) == 2
    assert made[1].stdin.lines == [
        "root 1111 10 0", "member 1111 1112 11", "root 2222 20 0"]
    made[1].dead = True
    watcher.forget(2222)
    assert len(made) == 3
    assert made[2].stdin.lines == ["root 1111 10 0", "member 1111 1112 11"]


# ------------------------------------------------------------------ #
#  The update program ends a coder that has a server                 #
# ------------------------------------------------------------------ #

CODER_WITH_A_CRASHED_SERVER = textwrap.dedent("""\
    import json, os, pathlib, sys, time
    from localm import procs
    from localm.plugins.coder.mcp import pooled_server

    state = pathlib.Path(sys.argv[2])
    spec = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert not pooled_server("s", spec, state).call_tool("go", {}).ok
    while not any(e.purpose == procs.WATCHER_MODULE
                  for e in procs.descendants(procs.current())):
        time.sleep(0.05)
    (state / "ready").write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(120)
""")

# What an update runs, limited to the processes named on the command line.
UPDATE_ENDER = textwrap.dedent("""\
    import json, sys
    from localm import procs

    targets = {int(p) for p in sys.argv[1].split(",")}
    ended, real = [], procs._end
    procs._end = lambda entry, force: (ended.append(entry.pid), real(entry, force))
    left = procs.end_others(
        timeout=20.0, spare=lambda entries: [e for e in entries if e.pid not in targets])
    print(json.dumps({"left": [e.pid for e in left if e.pid in targets], "ended": ended}))
""")


def test_an_update_lets_the_watcher_end_what_a_crashed_server_left(tmp_path):
    psutil = pytest.importorskip("psutil")
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(_spec(tmp_path, "crash_with_child")), encoding="utf-8")
    ender_file = tmp_path / "ender.py"
    ender_file.write_text(UPDATE_ENDER, encoding="utf-8")
    with open(tmp_path / "coder.log", "wb") as log:
        coder = subprocess.Popen(
            [sys.executable, "-P", "-c", CODER_WITH_A_CRASHED_SERVER,
             str(spec_file), str(tmp_path)],
            stdout=log, stderr=log, creationflags=_NO_WINDOW)
    child, tree = None, []
    try:
        pid = int(_wait_for(tmp_path / "ready"))
        child = _child_key(tmp_path)
        tree = [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]
        watchers = {p.pid for p in tree if procs.WATCHER_MODULE in p.cmdline()}
        assert watchers, "no watcher below the coder"
        done = subprocess.run(
            [sys.executable, str(ender_file),
             ",".join(str(t) for t in {coder.pid, *(p.pid for p in tree)})],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=90,
            creationflags=_NO_WINDOW)
        assert done.returncode == 0, done.stdout + done.stderr
        said = json.loads(done.stdout.strip().splitlines()[-1])
        assert said["left"] == []
        assert not watchers & set(said["ended"]), "the watcher was ended, not left to finish"
        assert _gone(child), "what the crashed server left outlived the update"
        assert not psutil.wait_procs(tree, timeout=10)[1], "a process of the coder still runs"
    finally:
        coder.kill()
        coder.wait(timeout=10)
        for p in tree:
            if p.is_running():
                p.kill()
        if child:
            _end(child)


def test_a_call_to_a_server_that_stopped_reading_ends_at_the_tool_limit(tmp_path):
    server = MCPServer.from_spec(
        "s", _spec(tmp_path, "stops_reading", tool_timeout=3), tmp_path)
    server.start()
    child = _child_key(tmp_path)
    try:
        began = time.monotonic()
        result = server.call_tool("go", {"text": "x" * 4_000_000})
        assert time.monotonic() - began < 20, "the limit did not hold during the write"
        assert not result.ok and "tool_timeout" in result.output, result.output
        assert _gone(child)
    finally:
        server.stop()
        _end(child)


def test_restarts_that_cannot_start_do_not_disable_the_server(tmp_path):
    server = MCPServer.from_spec("s", _spec(tmp_path, "crash_once"), tmp_path)
    server.start()
    try:
        assert not server.call_tool("go", {}).ok
        command, server.command = server.command, "localm-no-such-program"
        for _ in range(2):
            assert "could not be started" in server.call_tool("go", {}).output
        server.command = command
        assert server.call_tool("go", {}).output == "went"
    finally:
        server.stop()


def test_a_start_waiting_behind_another_starts_nothing_once_the_pool_is_stopped(tmp_path):
    import threading
    spec = _spec(tmp_path, "silent_start")
    errors = []

    def register():
        try:
            mcp_mod.pooled_server("s", spec, tmp_path)
        except MCPError as e:
            errors.append(str(e))

    threads = [threading.Thread(target=register, daemon=True) for _ in range(2)]
    threads[0].start()
    _wait_for(tmp_path / "methods")
    threads[1].start()
    time.sleep(0.5)
    mcp_mod.stop_pooled_servers()
    for thread in threads:
        thread.join(30)
    assert len(errors) == 2, errors
    assert _starts(tmp_path) == 1, "a server was started after the pool was stopped"


def test_stop_while_the_processes_are_being_followed_ends_what_the_server_started(
        tmp_path, monkeypatch):
    import threading
    real = MCPServer._tree_of

    def slow(self, proc):
        _wait_for(tmp_path / "child")
        time.sleep(1)
        return real(self, proc)

    monkeypatch.setattr(MCPServer, "_tree_of", slow)
    server = MCPServer.from_spec("s", _spec(tmp_path, "hang_start:stays"), tmp_path)
    errors = []

    def start():
        try:
            server.start()
        except MCPError as e:
            errors.append(str(e))

    thread = threading.Thread(target=start, daemon=True)
    thread.start()
    _wait_for(tmp_path / "child")
    child = _child_key(tmp_path)
    try:
        server.stop()
        thread.join(30)
        assert errors and "stopped" in errors[0], errors
        assert _gone(child), "what the server started outlived stop()"
    finally:
        _end(child)


def test_a_closed_tree_is_not_given_back_to_the_watcher(monkeypatch):
    from localm.plugins.coder import mcp_watch
    made.clear()
    monkeypatch.setattr(mcp_watch.subprocess, "Popen", _FakeWatcher)
    tree = procs.Descendants((_NOBODY, "10"), session=0)
    tree.close()
    mcp_watch.Watcher().report(tree)
    assert made == []
    assert not tree.add((_NOBODY + 4, "11"))


# Process ids no system hands out.
_NOBODY = 2_000_000_000


def _table_of(monkeypatch, *rows):
    """Have the process table hold *rows* of (pid, parent, start)."""
    table = {pid: (parent, start, "") for pid, parent, start in rows}
    monkeypatch.setattr(procs, "_table", lambda: table)
    return table


def test_a_member_that_has_ended_is_dropped_once_looked_at(monkeypatch):
    root = (_NOBODY, procs._text(10))
    gone = (_NOBODY + 4, procs._text(11))
    tree = procs.Descendants(root, session=0)
    tree.add(gone)
    _table_of(monkeypatch, (_NOBODY, 0, 10))
    monkeypatch.setattr(procs, "_process", lambda pid, table=None: None)
    tree.refresh()
    assert tree.members == {root}


def test_the_group_of_a_reused_pid_is_left_alone(monkeypatch):
    root = (_NOBODY, procs._text(10))
    tree = procs.Descendants(root, session=0)
    tree.group = True
    _table_of(monkeypatch, (_NOBODY, 1, 50), (_NOBODY + 4, 1, 60))
    monkeypatch.setattr(procs, "_process", lambda pid, table=None: None)
    monkeypatch.setattr(os, "getpgid", lambda pid: _NOBODY, raising=False)
    tree.refresh()
    assert tree.members == {root}


def test_the_update_knows_the_watcher_by_its_module_name():
    from localm.plugins.coder import mcp_watch
    assert procs.WATCHER_MODULE == mcp_watch.__name__
