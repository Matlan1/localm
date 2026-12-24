# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Minimal MCP (Model Context Protocol) client - stdio transport, stdlib only.

Lets the coder agent use tools from any MCP server. Servers are declared in
``.localcoder/config.toml``:

    [mcp.servers.weather]
    command = "python"
    args = ["path/to/weather_server.py"]

    [mcp.servers.db]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-sqlite", "app.db"]
    trusted = true          # skip the destructive-tool confirmation
    startup_timeout = 180   # seconds, default 60
    tool_timeout = 600      # seconds, default 120

No server is started until the user has trusted the project config's commands
(hook_trust.py), the same trust that lets its tool hooks run; ``trusted = true``
only skips the per-call confirmation once the server runs.

Each server is spawned as a child process speaking JSON-RPC 2.0 over
newline-delimited JSON on stdin/stdout (the MCP stdio transport). Its tools
are registered into TOOL_REGISTRY as ``mcp_<server>_<tool>`` so the agent
can call them like any built-in tool. Everything is local and offline -
whether a given server talks to the network is up to that server. On Windows
a ``.cmd`` or ``.bat`` command is started through cmd.exe (mcp_launch.py).

``stop()`` ends the server and every process it started, except a program it
opened for the user; a killed coder leaves that to the watcher process
(mcp_watch.py). A server that exits on its own is started again by the next
call to one of its tools.

Servers are pooled per declared spec (name, command, args, env, trusted, time
limits) for the life of the process: a second registration of the same spec, by a later
one-shot run or a second session on the same project, reuses the live server
and its registry bindings instead of spawning another child. A registration
whose spec differs from the live binding under the same tool name is refused
with a warning, and the agent that was refused does not get that tool.
"""

from __future__ import annotations

import atexit
import json
import math
import queue
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Callable, Optional

from localm import __version__ as _LOCALM_VERSION, procs
from localm.debuglog import logger

from . import mcp_launch
from .mcp_watch import WATCHER
from .proc_tail import StderrTail
from .provenance import neutralise
from .tool_registration import register_foreign_tool
from .tools import ToolResult

PROTOCOL_VERSION = "2025-03-26"

_START_TIMEOUT = 60     # default seconds for initialize + tools/list together
_TOOL_TIMEOUT = 120     # default seconds for a tool call
_STOP_GRACE = 2.0       # seconds a server has to exit once its input is closed
_POLL = 0.2             # seconds between looks at whether a waited-on server exited
_EXIT_DRAIN = 0.5       # seconds an exited server's last lines are still read
_RECORD_EVERY = 1.0     # seconds between records of a waited-on server's processes
# Seconds stopping the pooled servers is given: ending them, and what they left behind.
_ENDING = _STOP_GRACE + 3.0
_STOP_BUDGET = _ENDING + procs.SCAN_LIMIT_S

# Servers by spec key, shared by every registration in this process. The pool
# lock guards the map alone and is never held while a server starts or stops.
_POOL: dict[tuple, MCPServer] = {}
_POOL_LOCK = threading.Lock()
# How often the pool has been stopped. A registration under way when it is
# stopped starts nothing more.
_POOL_STOPS = 0


class MCPError(Exception):
    """Raised when an MCP server misbehaves or a request fails."""


class MCPServer:
    """One MCP server process and its JSON-RPC session.

    The object outlives its process: a server that exited is started again on
    the same object, so the tools registered for it stay bound. Lock order:
    ``_life`` (starting and restarting) is taken before ``_lock`` (one request
    in flight); ``_proc_lock`` is held only to swap the process and is never
    held while taking another lock. ``stop()`` takes neither of the first two,
    so it never waits for a start or a call."""

    def __init__(self, name: str, command: str, args: Optional[list[str]] = None,
                 env: Optional[dict[str, str]] = None, trusted: bool = False,
                 cwd: Optional[Path] = None, startup_timeout=None,
                 tool_timeout=None) -> None:
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env
        # Whether the provider keys of this process are left out of its
        # environment (config.withheld_owner_keys); set by the pool.
        self.provider_env_withheld = False
        self.cwd = cwd
        self.trusted = trusted
        self.startup_timeout = startup_timeout
        self.tool_timeout = tool_timeout
        self.tools: list[dict] = []
        self.warnings: list[str] = []
        self._proc: Optional[subprocess.Popen] = None
        self._stderr: Optional[StderrTail] = None
        self._tree: Optional[procs.Descendants] = None
        self._responses: queue.Queue[Optional[dict]] = queue.Queue()
        self._next_id = 0
        self._life = threading.Lock()
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._stops = 0
        self._stopped = False
        self._ready = False
        # What every process of this server carries, and (pid, start, session) of
        # the first one.
        self._label = procs.new_label()
        self._root: Optional[tuple] = None
        self._ending: Optional[subprocess.Popen] = None
        self._listeners: list[weakref.WeakMethod] = []

    @classmethod
    def from_spec(cls, name: str, spec: dict, cwd: Optional[Path] = None) -> MCPServer:
        """The server a ``[mcp.servers.<name>]`` table *spec* declares, not
        started."""
        return cls(name=name, command=spec["command"], args=spec.get("args", []),
                   env=spec.get("env"), trusted=bool(spec.get("trusted", False)),
                   cwd=cwd, startup_timeout=spec.get("startup_timeout"),
                   tool_timeout=spec.get("tool_timeout"))

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #

    def _config_table(self) -> str:
        """Where this server is declared, for a message."""
        from .project_config import find_project_config
        path = find_project_config(self.cwd) if self.cwd is not None else None
        return f"[mcp.servers.{self.name}] in {path or '.localcoder/config.toml'}"

    def _limit(self, key: str, default: float) -> float:
        """The server's *key* limit in seconds, *default* when unset. Raises
        MCPError when the value is not a positive number."""
        value = getattr(self, key)
        if value is None:
            return float(default)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0):
            raise MCPError(
                f"MCP server '{self.name}': {key} must be a number of seconds above 0, "
                f"not {value!r}. Set it under {self._config_table()}.")
        return float(value)

    def ensure_started(self, revive: bool = True,
                       cancelled: Callable[[], bool] = lambda: False) -> None:
        """Start the server unless it has started and runs. With *revive*
        False, a server ``stop()`` was called on stays stopped. *cancelled* is
        asked once no other start is under way; True starts nothing. Raises
        MCPError."""
        with self._life:
            if self.alive and self._ready:
                return
            stops = self._stops
            if cancelled():
                raise MCPError(f"MCP server '{self.name}' was not started: the MCP "
                               "servers are being stopped")
            if self._stopped and not revive:
                raise MCPError(f"MCP server '{self.name}' was stopped")
            self._end_process()
            self.start(stops)

    def start(self, stops: Optional[int] = None) -> None:
        """Spawn the server in ``cwd`` (the project folder, so a relative script
        path in its args resolves there; None = this process's working folder),
        run the MCP handshake, and fetch its tool list, all within the start
        limit. Raises MCPError; no process is left behind then. A ``stop()``
        since *stops* (the stop count, default now) starts nothing."""
        import os
        from localm.config import user_command_env, withheld_owner_keys
        startup = self._limit("startup_timeout", _START_TIMEOUT)
        self._limit("tool_timeout", _TOOL_TIMEOUT)
        if stops is None:
            stops = self._stops
        with withheld_owner_keys(self.provider_env_withheld):
            full_env = user_command_env(
                {**os.environ, **self.env} if self.env else None, keep_localm=True)
        procs.add_label(full_env, self._label)
        try:
            command, warning = mcp_launch.launch(self.command, self.args, full_env, self.cwd)
        except mcp_launch.LaunchError as e:
            raise MCPError(f"MCP server '{self.name}': {e}") from e
        self.warnings = [f"MCP server '{self.name}': {warning}"] if warning else []
        try:
            proc = procs.start(
                command,
                purpose="mcp server",
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,   # drained by StderrTail, never DEVNULL
                text=True,
                encoding="utf-8",
                errors="replace",
                env=full_env,
                cwd=str(self.cwd) if self.cwd is not None else None,
                **({"creationflags": subprocess.CREATE_NO_WINDOW}
                   if sys.platform == "win32" else {"process_group": 0}),
            )
        except FileNotFoundError as e:
            from localm import sysprog
            hint = sysprog.folder_hint([self.command], self.cwd or os.getcwd())
            raise MCPError(f"MCP server '{self.name}': command not found: {self.command}"
                           f"{'; ' + hint if hint else ''}") from e
        except OSError as e:
            raise MCPError(
                f"MCP server '{self.name}': {self.command} could not be started: {e}") from e
        responses: queue.Queue[Optional[dict]] = queue.Queue()
        tree = self._tree_of(proc)
        with self._proc_lock:
            stopped_meanwhile = stops != self._stops
            if not stopped_meanwhile:
                self._proc, self._responses, self._stopped = proc, responses, False
                self._ready = False
                self._stderr = StderrTail(proc)
                self._tree = tree
        if stopped_meanwhile:
            if tree is not None:
                self._end_tree(tree)
            proc.kill()
            proc.wait(timeout=5)
            raise MCPError(f"MCP server '{self.name}' was stopped while it was starting")
        threading.Thread(target=self._read_loop, args=(proc, responses), daemon=True).start()
        try:
            self._record_descendants()   # the watcher knows it before it is waited on
            self._handshake(startup)
        except BaseException:
            self._end_process()
            raise
        self._record_descendants()
        self._ready = True
        threading.Thread(target=self._watch_exit, args=(proc, self._stderr),
                         daemon=True).start()

    def _handshake(self, startup: float) -> None:
        deadline = time.monotonic() + startup

        def ask(method: str, params: dict) -> dict:
            return self._request(
                method, params, timeout=deadline - time.monotonic(),
                limit=(f"did not answer {method} within its start limit of {startup:g}s. "
                       "A first npx run downloads the package, which can take longer. Set "
                       f"startup_timeout = <seconds> under {self._config_table()}."))

        init = ask("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "localcoder", "version": _LOCALM_VERSION},
        })
        if "error" in init:
            raise MCPError(self._with_tail(
                f"MCP server '{self.name}' rejected initialize: {init['error']}"))

        self._notify("notifications/initialized")

        listed = ask("tools/list", {})
        if "error" in listed:
            raise MCPError(self._with_tail(
                f"MCP server '{self.name}' tools/list failed: {listed['error']}"))
        self.tools = listed.get("result", {}).get("tools", [])

    def _tree_of(self, proc: subprocess.Popen) -> Optional[procs.Descendants]:
        try:
            key = procs.key_of(proc.pid)
            if key is None:
                return None
            tree = procs.Descendants(key, label=self._label)
            self._root = self._root or (*key, tree.session)
            WATCHER.label(self._label, self._root)
            return tree
        except (OSError, TypeError) as e:
            logger.warning("coder: the processes of MCP server %s cannot be followed, so "
                           "only the server itself is ended: %s", self.name, e)
            return None

    def _record_descendants(self) -> None:
        """Remember what runs below the server now, here and in the watcher."""
        tree = self._tree
        if tree is None:
            return
        try:
            tree.refresh()
        except OSError as e:
            logger.warning("coder: cannot list the processes of MCP server %s: %s",
                           self.name, e)
        WATCHER.report(tree)

    def add_exit_listener(self, method) -> None:
        """Call the bound method *method* with a message when the server exits
        on its own. It is held weakly."""
        ref = weakref.WeakMethod(method)
        if ref not in self._listeners:
            self._listeners.append(ref)

    def _watch_exit(self, proc: subprocess.Popen, stderr: StderrTail) -> None:
        """Report *proc* ending without this object having ended it."""
        code = proc.wait()
        if proc is self._ending or proc is not self._proc:
            return
        self._record_descendants()   # what it leaves behind
        stderr.join(1.0)
        message = (f"MCP server '{self.name}' exited on its own (exit code {code}). The "
                   "next call to one of its tools starts it again.")
        tail = stderr.tail()
        if tail:
            message += f"\n{tail}"
        logger.warning("coder: %s", message)
        for ref in list(self._listeners):
            listener = ref()
            if listener is None:
                self._listeners.remove(ref)
                continue
            try:
                listener(message)
            except Exception:
                logger.warning("coder: reporting an MCP server's exit failed", exc_info=True)

    def _with_tail(self, msg: str) -> str:
        """*msg* plus the server's captured stderr tail, if it wrote anything."""
        tail = self._stderr.tail() if self._stderr else ""
        return f"{msg}:\n{tail}" if tail else msg

    def stop(self, leftovers: bool = True) -> None:
        """End the server and what it started, except a program it opened for
        the user. A stopped server is not started again by a tool call. With
        *leftovers* False, programs whose starter is gone are not looked for:
        the caller does that with :func:`_end_leftovers`."""
        with self._proc_lock:
            self._stops += 1
            self._stopped = True
        self._end_process()
        if leftovers:
            _end_leftovers([self])

    def _end_process(self) -> None:
        """Close the process's input, give it ``_STOP_GRACE`` seconds, then end
        what is left of it and of its descendants."""
        with self._proc_lock:
            proc, tree = self._proc, self._tree
            self._proc = self._tree = None
            self._ready = False
            if proc is not None:
                self._ending = proc
        if proc is None:
            return
        listed = True
        try:
            if tree is not None:
                tree.refresh()
        except OSError as e:
            listed = False
            logger.warning("coder: cannot list the processes of MCP server %s: %s",
                           self.name, e)
        if proc.poll() is None:
            # Closed on its own thread: close() waits for a write in progress.
            threading.Thread(target=self._close_input, args=(proc,), daemon=True).start()
            try:
                proc.wait(timeout=_STOP_GRACE)
            except subprocess.TimeoutExpired:
                logger.debug("coder: MCP server %s did not exit on its own", self.name)
        if tree is not None:
            self._end_tree(tree, listed)
        if proc.poll() is None:
            # A killed child stays in the process table until it is waited on,
            # and a zombie answers os.kill(pid, 0), so it is waited on here.
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as e:
                logger.warning("coder: MCP server %s (pid %s) did not end: %s",
                               self.name, proc.pid, e)

    def _end_tree(self, tree: procs.Descendants, listed: bool = True) -> None:
        """End what is in *tree* and have the watcher forget it. With *listed*
        False the processes of this system are not looked at again."""
        ended = False
        try:
            if listed:
                tree.refresh()
            tree.end()
            ended = True
        except OSError as e:
            logger.warning("coder: processes of MCP server %s may still run: %s",
                           self.name, e)
        tree.close()
        if ended:
            WATCHER.forget(tree.root[0])

    def _close_input(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, ValueError):
            logger.debug("coder: closing the input of MCP server %s failed", self.name,
                         exc_info=True)

    @property
    def alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    # ------------------------------------------------------------------ #
    #  JSON-RPC plumbing (newline-delimited JSON over stdio)              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _read_loop(proc: subprocess.Popen, responses: queue.Queue) -> None:
        """Background reader: queue every response object *proc* emits, and None
        at the end of its output."""
        try:
            for line in proc.stdout or ():
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except (ValueError, RecursionError):
                    continue   # servers may log junk to stdout - skip it
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    responses.put(msg)
                # Server-initiated requests/notifications are ignored - this
                # client offers no capabilities for the server to call back on.
        except (OSError, ValueError):
            logger.debug("coder: reading from an MCP server failed", exc_info=True)
        finally:
            responses.put(None)

    def _exited(self, method: str, proc: subprocess.Popen) -> MCPError:
        try:
            code = proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            code = None
        if self._stderr:
            self._stderr.join(1.0)
        what = ("closed its output" if code is None else f"exited with code {code}")
        error = MCPError(self._with_tail(
            f"MCP server '{self.name}' {what} before answering {method}"))
        if code is None:
            self._end_process()   # nothing more can be read from it
        else:
            self._record_descendants()
        return error

    def _request(self, method: str, params: dict, timeout: float, limit: str) -> dict:
        """The response to *method*, waited for at most *timeout* seconds.
        Raises MCPError with *limit* when that runs out, and at once when the
        server exits."""
        with self._lock:
            proc, responses = self._proc, self._responses
            self._next_id += 1
            req_id = self._next_id
            deadline = time.monotonic() + timeout
            if not self._send({"jsonrpc": "2.0", "id": req_id, "method": method,
                               "params": params}, timeout):
                # It stopped reading: ending it is what ends the write.
                error = MCPError(self._with_tail(f"MCP server '{self.name}' {limit}"))
                self._end_process()
                raise error
            assert proc is not None   # _send raised otherwise
            # One request in flight at a time - wait for OUR id
            exited_at = None
            record_at = time.monotonic() + _RECORD_EVERY
            while True:
                if time.monotonic() >= record_at:
                    self._record_descendants()
                    record_at = time.monotonic() + _RECORD_EVERY
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MCPError(self._with_tail(f"MCP server '{self.name}' {limit}"))
                try:
                    msg = responses.get(timeout=min(remaining, _POLL))
                except queue.Empty:
                    # A child of the server can hold its output open after it.
                    if proc.poll() is not None:
                        exited_at = exited_at or time.monotonic()
                        if time.monotonic() - exited_at >= _EXIT_DRAIN:
                            raise self._exited(method, proc) from None
                    continue
                if msg is None:
                    raise self._exited(method, proc)
                if msg.get("id") == req_id:
                    return msg
                # Stale response from an earlier timed-out call - drop it

    def _notify(self, method: str, params: Optional[dict] = None) -> None:
        body: dict = {"jsonrpc": "2.0", "method": method}
        if params:
            body["params"] = params
        self._send(body)

    def _send(self, obj: dict, timeout: Optional[float] = None) -> bool:
        """Write *obj* to the server. With *timeout*, False when the write has
        not finished after that many seconds (it goes on until the server ends).
        Raises MCPError when the server is not running or its input is closed."""
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise MCPError(f"MCP server '{self.name}' is not running")
        if proc.poll() is not None:
            raise self._exited(str(obj.get("method")), proc)
        line = json.dumps(obj, ensure_ascii=False) + "\n"
        stdin = proc.stdin
        failed: list = []

        def write() -> None:
            try:
                stdin.write(line)
                stdin.flush()
            except (OSError, ValueError) as e:
                failed.append(e)

        if timeout is None:
            write()
        else:
            writer = threading.Thread(target=write, daemon=True)
            writer.start()
            writer.join(max(timeout, 0))
            if writer.is_alive():
                return False
        if failed:
            raise self._exited(str(obj.get("method")), proc) from failed[0]
        return True

    # ------------------------------------------------------------------ #
    #  Tool calls                                                          #
    # ------------------------------------------------------------------ #

    def call_tool(self, tool_name: str, arguments: dict) -> ToolResult:
        """Invoke one of this server's tools and convert the reply. A server
        that exited on its own is started again first."""
        if not (self.alive and self._ready):
            if self._stopped or (self._ending is None and self._proc is None):
                return ToolResult.error(
                    f"MCP server '{self.name}' has exited - tool unavailable")
            try:
                self.ensure_started(revive=False)
            except MCPError as e:
                return ToolResult.error(
                    f"MCP server '{self.name}' had exited and could not be started "
                    f"again: {e}")
        try:
            limit = self._limit("tool_timeout", _TOOL_TIMEOUT)
            resp = self._request(
                "tools/call", {"name": tool_name, "arguments": arguments}, timeout=limit,
                limit=(f"did not answer the tool call within its tool limit of {limit:g}s. "
                       f"Set tool_timeout = <seconds> under {self._config_table()}."))
        except MCPError as e:
            return ToolResult.error(str(e))
        finally:
            self._record_descendants()

        if "error" in resp:
            err = resp["error"]
            return ToolResult.error(
                f"MCP error {err.get('code')}: {err.get('message')}")

        result = resp.get("result", {})
        parts = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(f"[{item.get('type', 'unknown')} content omitted]")
        text = "\n".join(parts) or "(empty result)"

        if result.get("isError"):
            return ToolResult.error(text)
        return ToolResult.success(
            text, summary=f"mcp:{self.name}/{tool_name} ok")


# ---------------------------------------------------------------------------
#  Registry integration
# ---------------------------------------------------------------------------

_JSON_TO_PARAM_TYPE = {
    "integer": "int", "number": "float", "boolean": "bool", "array": "array",
}


def _schema_to_params(schema: dict) -> dict:
    """Convert an MCP inputSchema (JSON Schema) to our ToolDef params format."""
    props = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = set(schema.get("required", []) or [])
    params = {}
    for pname, meta in props.items():
        # Param names and descriptions are server-controlled and land in the
        # system prompt, so neutralise() them. Membership in *required* is
        # checked on the original name.
        params[neutralise(str(pname))] = {
            "type": _JSON_TO_PARAM_TYPE.get(meta.get("type", "string"), "string"),
            "description": neutralise(str(meta.get("description", ""))),
            "required": pname in required,
        }
    return params


def _make_tool_fn(server: MCPServer, tool_name: str, spec: Optional[dict] = None,
                  cwd: Optional[Path] = None):
    """Wrap an MCP tool as a registry-compatible fn(cwd, **args). The function
    carries the server it calls (``_mcp_server``) so a later registration of
    the same spec can recognise its own binding.

    With *spec*, a call made while the provider keys are withheld differently
    from how *server* was started goes to the pooled server that matches."""
    def _fn(cwd_: Path, **args) -> ToolResult:
        from localm.config import provider_env_withheld
        target = server
        if spec is not None and provider_env_withheld() != server.provider_env_withheld:
            target = pooled_server(server.name, spec, cwd)
        return target.call_tool(tool_name, args)
    _fn._mcp_server = server
    _fn.__dict__["_mcp_spec_key"] = (None if spec is None
                                     else _spec_key(server.name, spec, cwd)[:-1])
    return _fn


def _spec_key(name: str, spec: dict, cwd: Optional[Path] = None) -> tuple:
    env = spec.get("env") or {}
    env_items: tuple = ()
    if isinstance(env, dict):
        env_items = tuple(sorted((str(k), str(v)) for k, v in env.items()))
    return (name, spec["command"], tuple(str(a) for a in spec.get("args", [])),
            env_items, bool(spec.get("trusted", False)),
            str(cwd) if cwd is not None else None,
            repr(spec.get("startup_timeout")), repr(spec.get("tool_timeout")),
            _withheld_now())


def _withheld_now() -> bool:
    from localm.config import provider_env_withheld
    return provider_env_withheld()


def pooled_server(name: str, spec: dict, cwd: Optional[Path] = None,
                  stops: Optional[int] = None) -> MCPServer:
    """The server for *spec* started in *cwd*: started on first use, reused
    while it runs, and started again on the same object when it has exited.
    Raises MCPError when a start fails, or when the pool has been stopped since
    *stops* (its stop count, default now). The pool is process-wide and its
    entries stop at exit."""
    key = _spec_key(name, spec, cwd)
    stopped = f"MCP server '{name}' was not started: the MCP servers are being stopped"
    with _POOL_LOCK:
        if stops is None:
            stops = _POOL_STOPS
        server = _POOL.get(key)
        new = server is None
        if server is None:
            server = _POOL[key] = MCPServer.from_spec(name, spec, cwd)
            server.provider_env_withheld = key[-1]
    try:
        server.ensure_started(cancelled=lambda: stops != _POOL_STOPS)
    except BaseException:
        with _POOL_LOCK:
            if new and _POOL.get(key) is server and not server.alive:
                del _POOL[key]
        raise
    with _POOL_LOCK:
        pooled = _POOL.setdefault(key, server) if stops == _POOL_STOPS else None
    if pooled is None:
        server.stop()
        raise MCPError(stopped)
    if pooled is not server:
        server.stop()
        pooled.ensure_started()
        server = pooled
    return server


def _named(programs: list) -> str:
    """Up to 10 of *programs* ``(pid, name)``, for the console."""
    shown = ", ".join(f"{name} (pid {pid})" for pid, name in programs[:10])
    return shown + (f" and {len(programs) - 10} more" if len(programs) > 10 else "")


def _say(line: str, programs: list) -> None:
    """Print *line* to the console, ``{}`` standing for the *programs*: their names
    to a terminal, else their number. Names are never logged."""
    if sys.stderr is None:
        return
    try:
        who = _named(programs) if sys.stderr.isatty() else f"{len(programs)} program(s)"
        print(line.format(who), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        logger.debug("coder: the console is gone", exc_info=True)


def _end_leftovers(servers: list) -> None:
    """End what the *servers*, ended by now, left behind, and say what may still run."""
    roots = {s._label: s._root for s in servers if s._root is not None}
    if not roots:
        return
    try:
        unread, running = procs.end_labelled(roots, procs.SCAN_LIMIT_S)
    except OSError as e:
        logger.warning("coder: cannot look for what MCP servers left behind: %s", e)
        return
    if unread:
        _say(f"Not checked within {procs.SCAN_LIMIT_S:g} s: {{}}. Something an MCP server "
             "started may still be running.", unread)
    if running:
        _say("Still running, could not be ended: {}", running)
    for label in roots:
        WATCHER.done(label)


def stop_budget_s() -> float:
    """The seconds an exit should allow for stop_pooled_servers()."""
    with _POOL_LOCK:
        return _STOP_BUDGET if _POOL else 0.0


def stop_pooled_servers() -> None:
    """Stop and forget every pooled server, all at once, end what they left
    behind, and end the watcher."""
    global _POOL_STOPS
    with _POOL_LOCK:
        _POOL_STOPS += 1
        servers = list(_POOL.values())
        _POOL.clear()

    def _stop(server: MCPServer) -> None:
        try:
            server.stop(leftovers=False)
        except Exception:
            logger.warning("coder: stopping MCP server %s failed", server.name,
                           exc_info=True)

    threads = [threading.Thread(target=_stop, args=(s,), daemon=True) for s in servers]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + _ENDING + 5.0
    for thread in threads:
        thread.join(max(deadline - time.monotonic(), 0))
    _end_leftovers(servers)
    WATCHER.close()


atexit.register(stop_pooled_servers)


def mcp_servers_from(raw: dict) -> dict[str, dict]:
    """The [mcp.servers.*] tables of a parsed project config *raw* that have a
    string ``command``, by server name. Empty when there are none."""
    mcp_table = raw.get("mcp", {})
    servers = mcp_table.get("servers", {}) if isinstance(mcp_table, dict) else {}
    if not isinstance(servers, dict):
        return {}
    out = {}
    for name, spec in servers.items():
        if isinstance(spec, dict) and isinstance(spec.get("command"), str):
            out[name] = spec
    return out


def mcp_argv(spec: dict) -> list[str]:
    """The command line a server *spec* declares, as strings. An ``args``
    value that is not a list, tuple or string counts as one argument."""
    args = spec.get("args") or []
    items = list(args) if isinstance(args, (list, tuple, str)) else [args]
    return [str(spec.get("command", "")), *(str(a) for a in items)]


def load_mcp_config(cwd: Path) -> dict[str, dict]:
    """Read the [mcp.servers.*] tables from the nearest project config.

    Returns an empty dict when there is no project config or it declares no
    servers. Raises ProjectConfigUnreadable when the config file exists but
    cannot be read or parsed. Says nothing about whether they are trusted."""
    from .project_config import find_project_config, read_project_config_file
    path = find_project_config(cwd)
    if path is None:
        return {}
    return mcp_servers_from(read_project_config_file(path))


def untrusted_servers_message(config_path: Path, names) -> str:
    """The notice that the MCP servers *names* in *config_path* were not
    started because they are not trusted."""
    listed = ", ".join(f"'{n}'" for n in names)
    return (f"MCP servers {listed} in {config_path} are not trusted, so none were "
            "started. Review them and trust them with /hooks trust or --trust-hooks "
            "(or the coder's hooks button in the GUI), or remove them from the file.")


def load_trusted_mcp_config(cwd: Path) -> tuple[dict[str, dict], list[str]]:
    """The MCP servers of the project config nearest *cwd* when the trust store
    trusts that config as it is now, else none and a warning naming them.

    The servers returned come from the same read the digest was taken of.
    Raises ProjectConfigUnreadable like load_mcp_config."""
    from .hook_trust import commands_digest, is_trusted
    from .project_config import find_project_config, read_project_config_file
    path = find_project_config(cwd)
    if path is None:
        return {}, []
    raw = read_project_config_file(path)
    servers = mcp_servers_from(raw)
    if not servers or is_trusted(path, commands_digest(raw)):
        return servers, []
    return {}, [untrusted_servers_message(path, servers)]


def _same_binding(fn, server: MCPServer, spec_key: tuple) -> bool:
    """True when the registered *fn* already calls *server*, or the same spec's
    server started with the provider keys withheld the other way."""
    bound = getattr(fn, "_mcp_server", None)
    if bound is server:
        return True
    return (bound is not None and getattr(fn, "_mcp_spec_key", None) == spec_key
            and bound.provider_env_withheld != server.provider_env_withheld)


def register_mcp_tools(cwd: Path, servers: Optional[dict[str, dict]] = None,
                       on_exit=None) -> tuple[list[str], list[str]]:
    """
    Start MCP servers and register their tools.

    *servers* are started as given; the caller has established that the user
    trusts them. Without *servers*, the servers of the project config nearest
    *cwd* are started only when the trust store trusts that config as it is now
    (load_trusted_mcp_config); otherwise none start and the warnings say so.

    *on_exit*, a bound method, is called with a message when one of the servers
    exits on its own.

    Returns (registered_tool_names, warnings). A failing server produces a
    warning, never an exception - MCP problems must not break the agent.
    """
    from .project_config import ProjectConfigUnreadable

    registered: list[str] = []
    warnings: list[str] = []

    if servers is not None:
        configured = servers
    else:
        try:
            configured, warnings = load_trusted_mcp_config(cwd)
        except ProjectConfigUnreadable as e:
            return registered, [f"MCP servers not loaded: project config unreadable ({e})"]

    stops = _POOL_STOPS
    for name, spec in configured.items():
        try:
            server = pooled_server(name, spec, cwd, stops)
        except MCPError as e:
            warnings.append(str(e))
            continue
        except Exception as e:
            warnings.append(f"MCP server '{name}' failed to start: {e}")
            continue

        warnings.extend(server.warnings)
        if on_exit is not None:
            server.add_exit_listener(on_exit)

        spec_key = _spec_key(name, spec, cwd)[:-1]
        for tool in server.tools:
            tool_name = tool.get("name", "")
            if not tool_name:
                continue
            # The server fully controls its tool names and descriptions, and
            # both end up in the system prompt. Defang any chat-template control
            # token / frame marker in them. The registered name uses the
            # neutralised form (a no-op for ordinary names); the ACTUAL call
            # keeps the original tool_name via the closure.
            reg_name = f"mcp_{name}_{neutralise(tool_name)}"
            register_foreign_tool(
                reg_name,
                fn=_make_tool_fn(server, tool_name, spec, cwd),
                description=f"[MCP:{name}] {tool.get('description', '')}",
                params=_schema_to_params(tool.get("inputSchema", {})),
                # External code - confirm unless the config marks it trusted
                destructive=not server.trusted,
                executes_project_code=not server.trusted,
                confirm_always=not server.trusted,
                source_label="MCP",
                registered=registered,
                warnings=warnings,
                reuse_if_already_ours=(
                    lambda td, s=server, k=spec_key: _same_binding(td.fn, s, k)),
            )

    return registered, warnings
